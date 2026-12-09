"""Experiment WS (branch exp/wm-select, docs/wm_select_plan.md): the NumPy parts, testable on the laptop.

Which frames make the goal (last frames of training episodes), the selection rule, the control's random pick, and
the candidate-spread measure. The torch parts (goal features, the selection policy) are in minivla/wm_policy.py.
"""
import numpy as np
import yaml


def load_task_names(path):
    """configs/libero_goal_tasks.yaml -> {dataset task_index: instruction}."""
    return {int(k): str(v) for k, v in yaml.safe_load(open(path)).items()}


def last_frames(frames, episodes):
    """{task_index: global row indices of the last frame of each given episode of that task}, rows sorted."""
    ep, task = frames["episode_index"], frames["task_index"]
    keep = np.isin(ep, list(episodes))
    is_last = np.r_[ep[1:] != ep[:-1], True]  # frames are sorted by index with contiguous episodes
    rows = np.flatnonzero(keep & is_last)
    return {int(t): rows[task[rows] == t] for t in np.unique(task[rows])}


def select(scores, rule, rng=None):
    """Index of the executed candidate. "min": lowest score; ties -> lowest index (np.argmin returns the first).
    "random" (control R8): uniform draw from rng, scores ignored."""
    if rule == "min":
        return int(np.argmin(scores))
    if rule == "random":
        return int(rng.integers(len(scores)))
    raise ValueError(f"unknown rule {rule}")


def pick_rng(pick_seed, seed, task):
    """Control R8's generator for one episode (eval seed = 1000 + e, env task id)."""
    return np.random.default_rng([pick_seed, seed, task])


def pairwise_ms(x):
    """Mean over pairs i < j of mean((x_i - x_j)^2), x [N, ...]; NaN for N < 2.
    Uses sum_{i<j} |x_i - x_j|^2 = N * sum_i |x_i - mean|^2 (no N x N array)."""
    x = np.asarray(x, np.float64).reshape(len(x), -1)
    n, dim = x.shape
    if n < 2:
        return float("nan")
    return float(n * ((x - x.mean(0)) ** 2).sum() / (n * (n - 1) / 2 * dim))


# Every config setting the eval path reads: Policy.features (use_language), evaluate (eval.*, env.suite),
# make_expert_and_head (head, model.*, flow.*, world.*), Backbone (backbone.*). The policy takes all of them from the
# checkpoint's own config; the WS config adds only `select`. (Stats and n_text also come from the checkpoint.)
EVAL_KEYS = ["use_language", "head", "model.chunk", "model.d_model", "model.layers", "model.heads", "model.ffn",
             "model.dropout", "flow.steps", "flow.beta_a", "flow.beta_b", "world.queries", "world.pool",
             "world.lambda", "eval.episodes_per_task", "eval.eval_seed", "eval.n_action_steps", "env.suite",
             "backbone.name", "backbone.revision", "backbone.num_layers"]
MISSING = "(missing)"


def lookup(cfg, key):
    """cfg["a"]["b"] for key "a.b", or MISSING."""
    for k in key.split("."):
        if not isinstance(cfg, dict) or k not in cfg:
            return MISSING
        cfg = cfg[k]
    return cfg


def settings_check(ck_cfg, ws_cfg):
    """[(key, checkpoint value, WS value, ok)] for EVAL_KEYS. ok: the checkpoint's config has the key, and the WS
    config either does not set it (it adds only `select`) or sets the same value."""
    out = []
    for k in EVAL_KEYS:
        a, b = lookup(ck_cfg, k), lookup(ws_cfg, k)
        out.append((k, a, b, a != MISSING and (b == MISSING or b == a)))
    return out


def policy_config(ck_cfg, ws_cfg):
    """The config the policy and the eval use: the checkpoint's own config + the WS run's selection settings."""
    return {**ck_cfg, "select": ws_cfg["select"]}
