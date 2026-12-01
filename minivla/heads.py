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
    def predict(self, expert, feats, mask, state, generator=None, emb=None):
        return expert(feats, mask, state, **robot(emb)).float()


class FlowMatchingHead:
    def __init__(self, steps=10, beta_a=1.5, beta_b=1.0):
        self.steps = steps
        self.beta = torch.distributions.Beta(beta_a, beta_b)

    def sample_time(self, n, device):
        return self.beta.sample((n,)).to(device) * 0.999 + 0.001

    def loss(self, expert, feats, mask, state, actions, pad, dims=None, emb=None, noise=None, t=None):
        """noise / t can be given (fixed) for diagnostics; by default they are drawn fresh.
        Joint models: dims [B, A] leaves padded action dims out of the loss, emb [B] is each row's robot id."""
        noise = torch.randn_like(actions) if noise is None else noise
        t = self.sample_time(actions.shape[0], actions.device) if t is None else t
        tt = t[:, None, None]
        x_t = tt * noise + (1 - tt) * actions
        u = noise - actions
        v = expert(feats, mask, state, x_t, t, **robot(emb)).float()
        return masked_mean((v - u) ** 2, pad, dims)

    @torch.no_grad()
    def predict(self, expert, feats, mask, state, generator=None, steps=None, emb=None):
        """Euler from pure noise at t = 1 to t = 0 in `steps` steps (default: self.steps). generator fixes the noise."""
        b = feats.shape[0]
        x = torch.randn(b, expert.chunk, expert.act_dim, device=feats.device, generator=generator)
        return euler(lambda x, t: expert(feats, mask, state, x, t, **robot(emb)).float(), x, steps or self.steps)


def euler(velocity, x, steps):
    """Integrate dx/dt = velocity(x, t) from t = 1 to t = 0 with `steps` equal Euler steps."""
    dt = -1.0 / steps
    t = torch.ones(x.shape[0], device=x.device)
    for _ in range(steps):
        x = x + dt * velocity(x, t)
        t = t + dt
    return x
