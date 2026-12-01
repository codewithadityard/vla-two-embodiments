"""Two ways to train/use the same expert: L1 regression (config C) and flow matching (configs A, B).

Flow matching follows SmolVLA (modeling_smolvla.py at the pinned LeRobot commit):
noise at t = 1, x_t = t * eps + (1 - t) * a, target velocity u = eps - a, MSE loss,
t ~ Beta(1.5, 1) * 0.999 + 0.001, and Euler integration from t = 1 to t = 0 at inference.
Losses are averaged over real (non-padded) action steps only.
"""
import torch


def masked_mean(err, pad, dims=None):
    """Mean of err [B, chunk, A] over steps where pad [B, chunk] is False and, if given, over the action dims where
    dims [B, A] is True (joint models: a robot's padded action dims are left out)."""
    keep = (~pad).unsqueeze(-1).to(err.dtype)
    if dims is None:
        return (err * keep).sum() / (keep.sum() * err.shape[-1])
    keep = keep * dims.unsqueeze(1).to(err.dtype)
    return (err * keep).sum() / keep.sum()


def robot(emb):
    """Extra expert argument for joint models (robot id per row); nothing for single-robot models."""
    return {} if emb is None else {"emb": emb}


class RegressionHead:
    def loss(self, expert, feats, mask, state, actions, pad, dims=None, emb=None):
        return masked_mean((expert(feats, mask, state, **robot(emb)).float() - actions).abs(), pad, dims)

    @torch.no_grad()
    def predict(self, expert, feats, mask, state, generator=None, emb=None, dims=None):
        return expert(feats, mask, state, **robot(emb)).float()


class FlowMatchingHead:
    def __init__(self, steps=10, beta_a=1.5, beta_b=1.0):
        self.steps = steps
        self.beta = torch.distributions.Beta(beta_a, beta_b)

    def sample_time(self, n, device):
        return self.beta.sample((n,)).to(device) * 0.999 + 0.001

    def loss(self, expert, feats, mask, state, actions, pad, dims=None, emb=None, noise=None, t=None):
        """noise / t can be given (fixed) for diagnostics; by default they are drawn fresh.
        Joint models: emb [B] is each row's robot id; dims [B, A] marks the real action dims: the padded dims of the
        noisy input x_t are exactly 0 (as at inference) and are left out of the loss."""
        noise = torch.randn_like(actions) if noise is None else noise
        t = self.sample_time(actions.shape[0], actions.device) if t is None else t
        tt = t[:, None, None]
        x_t = zero_padded_dims(tt * noise + (1 - tt) * actions, dims)
        u = noise - actions
        v = expert(feats, mask, state, x_t, t, **robot(emb)).float()
        return masked_mean((v - u) ** 2, pad, dims)

    @torch.no_grad()
    def predict(self, expert, feats, mask, state, generator=None, steps=None, emb=None, dims=None):
        """Euler from pure noise at t = 1 to t = 0 in `steps` steps (default: self.steps). generator fixes the noise.
        Joint models: padded action dims (dims False) are exactly 0 at the start and after every Euler step."""
        b = feats.shape[0]
        x = torch.randn(b, expert.chunk, expert.act_dim, device=feats.device, generator=generator)
        return euler(lambda x, t: expert(feats, mask, state, x, t, **robot(emb)).float(), zero_padded_dims(x, dims),
                     steps or self.steps, dims)


def zero_padded_dims(x, dims):
    """x [B, chunk, A] with the action dims where dims [B, A] is False set to exactly 0 (dims None: x unchanged)."""
    return x if dims is None else x.masked_fill(~dims[:, None, :], 0.0)


def euler(velocity, x, steps, dims=None):
    """Integrate dx/dt = velocity(x, t) from t = 1 to t = 0 with `steps` equal Euler steps.
    dims (joint models): padded action dims are put back to exactly 0 after every step."""
    dt = -1.0 / steps
    t = torch.ones(x.shape[0], device=x.device)
    for _ in range(steps):
        x = zero_padded_dims(x + dt * velocity(x, t), dims)
        t = t + dt
    return x
