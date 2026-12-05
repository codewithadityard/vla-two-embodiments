"""Experiment W (branch exp/world-loss, docs/world_loss_plan.md): config A + an auxiliary world-model loss.

Training only: 32 learned world queries predict the pooled backbone image tokens of frame min(t + K, episode end),
conditioned on the observation memory, the action queries and the clean action chunk (extra memory tokens).
Action queries see neither the world queries nor the clean-action tokens, so without the clean chunk (eval, Policy)
WorldExpert computes actions exactly as ActionExpert (config A) does.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from minivla import data
from minivla.expert import ActionExpert
from minivla.heads import FlowMatchingHead, masked_mean
from minivla.train import CachedData

# Positions of the 64 image tokens of each camera in the 134-token cache prefix: main, then wrist.
# Each camera: <fake_token_around_image> <global-img> 64 x <image> <fake_token_around_image>. Checked in tests (T6).
IMAGE_POS = (np.arange(2, 66), np.arange(69, 133))
IMAGE_TOKENS = np.concatenate(IMAGE_POS)
GRID = 8  # 64 tokens per image = 8 x 8 grid, row-major (pixel shuffle of 32 x 32 SigLIP patches; checked in T6)


def n_targets(pool):
    """Pooled target tokens per sample: 2 cameras x (8 / pool)^2."""
    return 2 * (GRID // pool) ** 2


def pool_targets(image_tokens, pool):
    """[B, 128, D] image tokens (main then wrist, each an 8 x 8 row-major grid) -> [B, n_targets, D] in float32:
    mean over pool x pool cells, then LayerNorm over D without learnable parameters. Never carries a gradient."""
    b, _, dim = image_tokens.shape
    x = image_tokens.detach().float().reshape(b * 2, GRID, GRID, dim).permute(0, 3, 1, 2)  # [2B, D, 8, 8]
    x = F.avg_pool2d(x, pool)                                                                 # [2B, D, 8/p, 8/p]
    x = x.flatten(2).transpose(1, 2).reshape(b, -1, dim)                                      # main cells, then wrist
    return F.layer_norm(x, (dim,))


class WorldExpert(ActionExpert):
    """ActionExpert + world queries, clean-action memory tokens and a world head (created after A's parameters,
    so the same seed gives A's initial weights for everything A has)."""

    def __init__(self, feat_dim, n_feat_tokens, n_world=32, target_dim=960, **kw):
        super().__init__(feat_dim, n_feat_tokens, **kw)
        d, chunk = self.d, self.chunk
        self.world_query = nn.Parameter(torch.randn(1, n_world, d) * 0.02)
        self.clean_act_in = nn.Linear(self.act_dim, d)
        self.clean_act_pos = nn.Parameter(torch.randn(1, chunk, d) * 0.02)
        self.world_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, target_dim))
        n_q, n_mem = chunk + n_world, n_feat_tokens + 1 + chunk
        # Self-attention (float, -inf = blocked): action rows = A's causal mask, blocked from world columns;
        # world rows see all queries.
        tgt = torch.zeros(n_q, n_q)
        tgt[:chunk, :chunk] = self.causal
        tgt[:chunk, chunk:] = float("-inf")
        # Cross-attention (bool, True = blocked): action rows blocked from the clean-action memory tokens.
        mem = torch.zeros(n_q, n_mem, dtype=torch.bool)
        mem[:chunk, n_feat_tokens + 1:] = True
        self.register_buffer("world_tgt_mask", tgt, persistent=False)
        self.register_buffer("world_mem_mask", mem, persistent=False)

    def forward(self, feats, feat_mask, state, x_t=None, t=None, clean=None, clean_pad=None):
        """Without clean: exactly ActionExpert.forward (eval). With the clean normalised chunk clean [B, chunk, A] and
        its pad mask clean_pad [B, chunk] (training): returns (actions or velocity [B, chunk, A], world [B, n_world, D])."""
        if clean is None:
            return super().forward(feats, feat_mask, state, x_t, t)
        b = feats.shape[0]
        memory, memory_pad = self.memory(feats, feat_mask, state)
        memory = torch.cat([memory, self.clean_act_in(clean) + self.clean_act_pos], dim=1)
        memory_pad = torch.cat([memory_pad, clean_pad], dim=1)  # padded steps (past the episode end) are left out
        q = torch.cat([self.queries(b, x_t, t), self.world_query.expand(b, -1, -1)], dim=1)
        h = self.decoder(q, memory, tgt_mask=self.world_tgt_mask, tgt_is_causal=False,
                         memory_mask=self.world_mem_mask, memory_key_padding_mask=memory_pad)
        return self.out(h[:, :self.chunk]), self.world_out(h[:, self.chunk:])


class WorldFlowHead(FlowMatchingHead):
    """Flow matching (as config A) + lam * world MSE. predict() is FlowMatchingHead's: no world parts at eval."""

    def __init__(self, lam, steps=10, beta_a=1.5, beta_b=1.0):
        super().__init__(steps, beta_a, beta_b)
        self.lam = lam

    def loss(self, expert, feats, mask, state, actions, pad, target=None, noise=None, t=None):
        """target None: FlowMatchingHead.loss (world parts off). Otherwise returns (total, flow loss, world MSE);
        noise / t as in FlowMatchingHead.loss (drawn in the same order)."""
        if target is None:
            return super().loss(expert, feats, mask, state, actions, pad, noise=noise, t=t)
        noise = torch.randn_like(actions) if noise is None else noise
        t = self.sample_time(actions.shape[0], actions.device) if t is None else t
        tt = t[:, None, None]
        v, world = expert(feats, mask, state, tt * noise + (1 - tt) * actions, t, clean=actions, clean_pad=pad)
        flow = masked_mean((v.float() - (noise - actions)) ** 2, pad)
        world_mse = ((world.float() - target) ** 2).mean()
        return flow + self.lam * world_mse, flow, world_mse


class WorldData(CachedData):
    """CachedData + world targets. batch() is unchanged (A's tensors); train_batch() adds the targets [B, 32, 960]
    of frame min(t + horizon, episode end). clamped[i] = True where frame i's t + horizon is past its episode end."""

    def __init__(self, cache_dir, frames, stats, use_language, chunk, device, horizon, pool, warm=True):
        super().__init__(cache_dir, frames, stats, use_language, chunk, device, warm)
        self.future, self.clamped = data.future_index(frames, horizon)
        self.pool = pool

    def train_batch(self, rows):
        rows = np.sort(np.asarray(rows))  # batch() sorts too: targets stay aligned with the other tensors
        future = np.ascontiguousarray(self.prefix[self.future[rows]][:, IMAGE_TOKENS])
        return (*self.batch(rows), pool_targets(torch.from_numpy(future).to(self.device), self.pool))


@torch.no_grad()
def val_world(expert, d, rows, noise_seed, beta_a=1.5, beta_b=1.0, batch=256):
    """Per-row world MSE on fixed sorted rows -> (prediction MSE [n], "nothing moves" MSE [n]). "Nothing moves" uses
    the current frame's pooled, LayerNorm-ed tokens as the prediction. Flow noise and t (Beta as in training) come
    from generators seeded with noise_seed, so the result is repeatable."""
    expert.eval()
    g = torch.Generator(device=d.device).manual_seed(noise_seed)
    t_all = np.random.default_rng(noise_seed).beta(beta_a, beta_b, len(rows)) * 0.999 + 0.001
    image = torch.as_tensor(IMAGE_TOKENS, device=d.device)
    world, static = [], []
    for s in range(0, len(rows), batch):
        feats, mask, state, actions, pad, target = d.train_batch(rows[s:s + batch])
        noise = torch.randn(actions.shape, device=d.device, generator=g)
        t = torch.as_tensor(t_all[s:s + batch], dtype=torch.float32, device=d.device)
        tt = t[:, None, None]
        with torch.autocast("cuda", dtype=torch.float16):
            _, pred = expert(feats, mask, state, tt * noise + (1 - tt) * actions, t, clean=actions, clean_pad=pad)
        world.append(((pred.float() - target) ** 2).mean((1, 2)).cpu())
        static.append(((pool_targets(feats[:, image], d.pool) - target) ** 2).mean((1, 2)).cpu())
    expert.train()
    return torch.cat(world).numpy(), torch.cat(static).numpy()
