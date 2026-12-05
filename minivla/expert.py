"""Action expert: a small transformer decoder that turns backbone tokens + state into an action chunk.

Memory (keys/values for cross-attention): backbone tokens -> LayerNorm + Linear(960 -> d), plus one
state token Linear(8 -> d), plus a learned embedding per memory position (the token layout is fixed,
so each position always means the same camera patch or text slot).
Queries: one per action step (50), with a learned position embedding. The flow head also feeds the
noisy action x_t and the time t into the queries, as SmolVLA does (action_time_mlp).
Self-attention between action tokens is causal, as in SmolVLA.
"""
import math

import torch
import torch.nn as nn


def sinusoidal(t, dim, min_period=4e-3, max_period=4.0):
    """Sine-cosine embedding of t in [0, 1] -> [B, dim], periods as in SmolVLA (min 0.004, max 4.0)."""
    fraction = torch.linspace(0.0, 1.0, dim // 2, device=t.device, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    angle = (2 * math.pi / period)[None, :] * t.float()[:, None]
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)


class ActionExpert(nn.Module):
    def __init__(self, feat_dim, n_feat_tokens, state_dim=8, act_dim=7, chunk=50,
                 d=512, layers=6, heads=8, ffn=2048, dropout=0.1, flow=False):
        super().__init__()
        self.chunk, self.flow, self.d, self.act_dim = chunk, flow, d, act_dim
        self.feat_in = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        self.state_in = nn.Linear(state_dim, d)
        self.mem_pos = nn.Parameter(torch.randn(1, n_feat_tokens + 1, d) * 0.02)
        self.query_pos = nn.Parameter(torch.randn(1, chunk, d) * 0.02)
        if flow:
            self.act_in = nn.Linear(act_dim, d)
            self.time_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerDecoderLayer(d, heads, ffn, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d))
        self.out = nn.Linear(d, act_dim)
        self.register_buffer("causal", nn.Transformer.generate_square_subsequent_mask(chunk), persistent=False)

    def forward(self, feats, feat_mask, state, x_t=None, t=None):
        """feats [B, T, F], feat_mask [B, T] (True = real token), state [B, S]; flow: x_t [B, chunk, A], t [B].
        Returns [B, chunk, A] (actions for regression, velocity for flow)."""
        memory, memory_pad = self.memory(feats, feat_mask, state)
        q = self.queries(feats.shape[0], x_t, t)
        h = self.decoder(q, memory, tgt_mask=self.causal, tgt_is_causal=True, memory_key_padding_mask=memory_pad)
        return self.out(h)

    def memory(self, feats, feat_mask, state):
        """-> memory [B, T + 1, d] (backbone tokens + state token) and its padding mask [B, T + 1] (True = padding)."""
        b = feats.shape[0]
        memory = torch.cat([self.feat_in(feats), self.state_in(state)[:, None]], dim=1) + self.mem_pos
        return memory, ~torch.cat([feat_mask, feat_mask.new_ones(b, 1)], dim=1)

    def queries(self, b, x_t=None, t=None):
        """-> the 50 action queries [B, chunk, d] (flow: with x_t and t added)."""
        q = self.query_pos.expand(b, -1, -1)
        if self.flow:
            time = sinusoidal(t, self.d).to(q.dtype)[:, None].expand(-1, self.chunk, -1)
            q = q + self.time_mlp(torch.cat([self.act_in(x_t), time], dim=-1))
        return q


class JointExpert(ActionExpert):
    """One expert for two robots (P3-3). Inputs are padded to the largest dims (state 8, action 7); emb [B] holds
    each row's robot id (0 = LIBERO, 1 = MT10, the order of state_dims / act_dims).

    design "shared": ActionExpert's layers on the padded inputs, plus a learned embodiment token in the memory,
      right after the state token (it gets its own memory position).
    design "sep": per-robot state_in, act_in and out layers on each robot's real dims; no embodiment token.
      Output dims past a robot's act dim are 0 (the loss leaves them out).
    Everything else (memory projection, queries, decoder) is shared and the same as ActionExpert."""

    def __init__(self, feat_dim, n_feat_tokens, design, state_dims, act_dims, **kw):
        if design not in ("shared", "sep"):
            raise ValueError(f"unknown design {design}")
        shared = design == "shared"
        super().__init__(feat_dim, n_feat_tokens + shared, state_dim=max(state_dims), act_dim=max(act_dims), **kw)
        self.design, self.state_dims, self.act_dims = design, list(state_dims), list(act_dims)
        if shared:
            self.robot_token = nn.Embedding(len(state_dims), self.d)
        else:  # replace the single layers by one per robot
            self.state_in = nn.ModuleList(nn.Linear(s, self.d) for s in state_dims)
            self.out = nn.ModuleList(nn.Linear(self.d, a) for a in act_dims)
            if self.flow:
                self.act_in = nn.ModuleList(nn.Linear(a, self.d) for a in act_dims)

    def per_robot(self, layer, x, emb, in_dims, out_dim):
        """Shared design: the one layer on the padded input. Separate design: robot e's layer on robot e's rows
        (first in_dims[e] input dims, or all if in_dims is None); results are zero-padded to out_dim."""
        if not isinstance(layer, nn.ModuleList):
            return layer(x)
        outs = [lin(x[emb == e] if in_dims is None else x[emb == e][..., :in_dims[e]]) for e, lin in enumerate(layer)]
        y = outs[0].new_zeros(x.shape[:-1] + (out_dim,))
        for e, o in enumerate(outs):
            y[emb == e, ..., :o.shape[-1]] = o
        return y

    def forward(self, feats, feat_mask, state, x_t=None, t=None, emb=None):
        """As ActionExpert.forward, with emb [B] (robot id per row). Returns [B, chunk, max act dim]."""
        b = feats.shape[0]
        tokens = [self.feat_in(feats), self.per_robot(self.state_in, state, emb, self.state_dims, self.d)[:, None]]
        if self.design == "shared":
            tokens.append(self.robot_token(emb)[:, None])
        memory = torch.cat(tokens, dim=1) + self.mem_pos
        memory_pad = ~torch.cat([feat_mask, feat_mask.new_ones(b, len(tokens) - 1)], dim=1)
        q = self.query_pos.expand(b, -1, -1)
        if self.flow:
            time = sinusoidal(t, self.d).to(q.dtype)[:, None].expand(-1, self.chunk, -1)
            a = self.per_robot(self.act_in, x_t, emb, self.act_dims, self.d)
            q = q + self.time_mlp(torch.cat([a, time], dim=-1))
        h = self.decoder(q, memory, tgt_mask=self.causal, tgt_is_causal=True, memory_key_padding_mask=memory_pad)
        return self.per_robot(self.out, h, emb, None, self.act_dim)
