"""P3-3: data and policy for one expert on two robots: LIBERO-Goal (Franka, 8-D state, 7-D action) and Meta-World
MT10 (Sawyer, 4-D state, 4-D action). The expert is minivla.expert.JointExpert.

Common token layout: the full 134-token prefix + 9 text tokens for both robots. The MT10 cache stores 70 of the 134
prefix tokens (the black wrist image's 64 are left out); they go back to their own positions, and the left-out
positions are zero and masked, so every memory position means the same patch / text slot for both robots.
State and actions are normalized with each robot's own train stats, then zero-padded to 8 / 7 dims (padding after
normalizing, so padded dims are exactly 0, in training and at eval). Padded action dims of the flow's noisy input are
exactly 0 too (minivla/heads.py).
"""
import numpy as np
import torch
import torch.nn.functional as F

from minivla import data
from minivla.eval_libero import Policy
from minivla.train import prepare, prepare_mw

LIBERO, MT10 = 0, 1  # robot ids (emb); also the order of joint.state_dims / act_dims in the configs


def to_full_layout(feats, mask, keep, n_full):
    """feats [B, len(keep) + n_text, F] with prefix positions `keep` only -> [B, n_full + n_text, F]: each stored
    token at its own position; the left-out positions are zero and masked (mask False)."""
    n_keep = len(keep)
    out = feats.new_zeros(feats.shape[0], n_full + feats.shape[1] - n_keep, feats.shape[2])
    m = mask.new_zeros(out.shape[:2])
    out[:, keep], m[:, keep] = feats[:, :n_keep], mask[:, :n_keep]
    out[:, n_full:], m[:, n_full:] = feats[:, n_keep:], mask[:, n_keep:]
    return out, m


def pad_last(x, n):
    """Zero-pad the last dim of x to n."""
    return F.pad(x, (0, n - x.shape[-1]))


def half_half(rng, rows, n_l, n):
    """n training rows: the first n // 2 from LIBERO (rows < n_l), the rest from MT10 (plan P3-3)."""
    rows = np.asarray(rows)
    return np.concatenate([rng.choice(rows[rows < n_l], n // 2), rng.choice(rows[rows >= n_l], n - n // 2)])


class JointData:
    """Both caches behind one row index: rows 0..n_l-1 are LIBERO, n_l.. are MT10 (row - n_l in its cache).
    batch() returns CachedData.batch's tensors in the common layout, plus dims [B, 7] (True = a real action dim of
    that row's robot) and emb [B] (robot id); LIBERO rows come first."""

    def __init__(self, dl, dm, state_dim, act_dim):
        if (dl.n_text, dl.dim, dl.n_prefix) != (dm.n_text, dm.dim, dm.meta["full_prefix_len"]):
            raise ValueError("LIBERO and MT10 caches do not share one token layout")
        self.parts, self.n_l = [dl, dm], len(dl.state)
        self.keep_m = torch.as_tensor(dm.meta["prefix_keep_positions"], dtype=torch.long, device=dl.device)
        self.n_prefix, self.n_text, self.dim, self.device = dl.n_prefix, dl.n_text, dl.dim, dl.device
        self.state_dim, self.act_dim = state_dim, act_dim
        self.files = dl.files + dm.files

    def sample(self, rng, rows, n):
        return half_half(rng, rows, self.n_l, n)

    def batch(self, rows):
        rows = np.sort(np.asarray(rows))
        parts = []
        for e, r in [(LIBERO, rows[rows < self.n_l]), (MT10, rows[rows >= self.n_l] - self.n_l)]:
            if len(r) == 0:
                continue
            feats, mask, state, actions, pad = self.parts[e].batch(r)
            if e == MT10:
                feats, mask = to_full_layout(feats, mask, self.keep_m, self.n_prefix)
            dims = torch.zeros(len(r), self.act_dim, dtype=torch.bool, device=self.device)
            dims[:, :actions.shape[-1]] = True
            emb = torch.full((len(r),), e, dtype=torch.long, device=self.device)
            parts.append((feats, mask, pad_last(state, self.state_dim), pad_last(actions, self.act_dim), pad, dims, emb))
        return tuple(torch.cat(x) for x in zip(*parts))

    def describe(self):
        return " / ".join(f"{name}: {d.describe()}" for name, d in zip(["LIBERO", "MT10"], self.parts))


def prepare_joint(cfg, device="cuda"):
    """Both robots' inputs on Kaggle, each exactly as its single-robot model has them (LIBERO as A: split, train
    stats, fixed val subset; MT10 as M: P3-0b split and stats), both caches memory-mapped; not read here (run_pair
    warms them once into the page cache that both jobs share).
    Returns (data, train_rows, {"libero": val_rows, "mt10": val_rows}, [stats LIBERO, stats MT10])."""
    dl, train_l, val_l, stats_l = prepare(cfg, device, warm=False)
    dm, train_m, val_m, stats_m = prepare_mw({**cfg, "data": cfg["data_mw"]}, device=device)
    j = cfg["joint"]
    d = JointData(dl, dm, max(j["state_dims"]), max(j["act_dims"]))
    train_rows = np.concatenate([train_l, train_m + d.n_l])
    return d, train_rows, {"libero": val_l, "mt10": val_m + d.n_l}, [stats_l, stats_m]


class JointPolicy(Policy):
    """One robot's observation -> its action chunk (unnormalized), with the joint expert. Same online path as
    Policy; MT10's left-out wrist positions are zeroed and masked (as in JointData) instead of cut."""

    def __init__(self, cfg, expert, head, backbone, n_text, stats, robot, drop=()):
        super().__init__(cfg, expert, head, backbone, n_text, stats)
        self.robot, self.drop = robot, torch.as_tensor(list(drop), dtype=torch.long)

    @torch.no_grad()
    def features(self, main, wrist, instruction):
        feats, fmask = super().features(main, wrist, instruction)
        if len(self.drop):
            drop = self.drop.to(feats.device)
            feats[:, drop], fmask[:, drop] = 0, False
        return feats, fmask

    @torch.no_grad()
    def chunk(self, main, wrist, state, instruction, generator):
        feats, fmask = self.features(main, wrist, instruction)
        s = data.normalize(np.asarray(state, np.float32)[None], self.stats["state"])
        s = pad_last(torch.from_numpy(s).to(feats.device), max(self.expert.state_dims))
        emb = torch.full((1,), self.robot, dtype=torch.long, device=feats.device)
        dims = torch.arange(self.expert.act_dim, device=feats.device)[None] < self.expert.act_dims[self.robot]
        with torch.autocast("cuda", dtype=torch.float16):
            a = self.head.predict(self.expert, feats, fmask, s, generator=generator, emb=emb, dims=dims)
        a = a[0, :, :self.expert.act_dims[self.robot]]  # this robot's real action dims
        return data.unnormalize(a.float().cpu().numpy(), self.stats["action"])
