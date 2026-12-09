"""Experiment WS (branch exp/wm-select, docs/wm_select_plan.md): "imagine before acting" with W's world head.

At every replanning step: N candidate chunks from W's flow head (one batched pass, noise from the eval's own
generator, so N = 1 is exactly W's eval); W's world head predicts the pooled image tokens of the frame 50 steps
ahead for each candidate (candidate = clean chunk; flow query at t = score_t with one noise draw shared by all
candidates); score = MSE to the task's goal features; execute the lowest score ("min") or a random one ("random",
control R8). Every replanning step is logged (scores, spreads, predicted vs realised).
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch

from minivla import data
from minivla.eval_libero import Policy
from minivla.wm_select import pairwise_ms, pick_rng, select
from minivla.world import IMAGE_TOKENS, pool_targets

STEP_COLUMNS = ["run", "env_task", "episode", "replan", "n", "chosen", "chosen_score", "chosen_main", "chosen_wrist",
                "score_min", "score_max", "score_std", "cand_ms", "cand_ms_10", "pred_ms", "now_goal",
                "prev_pred_score", "prev_pred_err", "sec_sample", "sec_score", "scores"]


def goal_features(prefix, rows_by_task, pool):
    """{task_index: [n_targets, D] float32 CPU tensor} = mean over the task's rows of pool_targets(image tokens).
    prefix: the cache's prefix memmap [rows, 134, D]; each frame is pooled + LayerNorm-ed first, then averaged."""
    out = {}
    for task, rows in rows_by_task.items():
        tokens = torch.from_numpy(np.ascontiguousarray(prefix[np.sort(rows)][:, IMAGE_TOKENS]))
        out[task] = pool_targets(tokens, pool).mean(0)
    return out


def mse(a, b, dims):
    return ((a - b) ** 2).mean(dims)


class SelectPolicy(Policy):
    """Policy (W's eval) + candidate selection. goals: {instruction: [n_targets, D] tensor}."""

    def __init__(self, cfg, expert, head, backbone, n_text, stats, goals, pool, n, rule, score_t, score_seed,
                 pick_seed, run_name, steps_csv=None):
        super().__init__(cfg, expert, head, backbone, n_text, stats)
        self.goals, self.pool, self.n, self.rule = goals, pool, n, rule
        self.score_t, self.score_seed, self.pick_seed, self.run_name = score_t, score_seed, pick_seed, run_name
        self.steps_csv, self.log, self.last = steps_csv, [], None
        if steps_csv is not None:
            Path(steps_csv).parent.mkdir(parents=True, exist_ok=True)
            with open(steps_csv, "w", newline="") as f:
                csv.writer(f).writerow(STEP_COLUMNS)
        self.start_episode(0, 0, 0)

    def start_episode(self, task, ep, seed):
        """Per-episode generators from the config seeds: shared world-query noise and the control's pick."""
        self.task, self.ep, self.replan, self.prev = task, ep, 0, None
        self.score_gen_seed = self.score_seed * 1_000_000 + seed * 100 + task
        self.score_gen = None  # made on the features' device at the first replanning step
        self.rng = pick_rng(self.pick_seed, seed, task)

    def end_episode(self, success, steps):
        """Append this episode's step rows to the step log (the last chunk has no realised frame)."""
        if self.steps_csv is not None:
            with open(self.steps_csv, "a", newline="") as f:
                csv.writer(f).writerows(self.log)
        self.log = []

    def candidates(self, feats, fmask, s, generator):
        """[N, chunk, A] normalised chunks: W's sampler on the observation repeated N times (N = 1: W's exact call)."""
        n = self.n
        with torch.autocast("cuda", dtype=torch.float16):
            return self.head.predict(self.expert, feats.expand(n, -1, -1), fmask.expand(n, -1), s.expand(n, -1),
                                     generator=generator).float()

    def predict(self, feats, fmask, s, cands):
        """World head prediction [N, n_targets, D] for each candidate as the clean chunk; flow query x_t = score_t * eps
        + (1 - score_t) * candidate with one eps shared by all candidates, t = score_t; no padded steps."""
        n, chunk, act = cands.shape
        if self.score_gen is None:
            self.score_gen = torch.Generator(device=feats.device).manual_seed(self.score_gen_seed)
        eps = torch.randn(1, chunk, act, device=feats.device, generator=self.score_gen).expand(n, -1, -1)
        t = torch.full((n,), float(self.score_t), device=feats.device)
        x_t = self.score_t * eps + (1 - self.score_t) * cands
        pad = torch.zeros(n, chunk, dtype=torch.bool, device=feats.device)
        with torch.autocast("cuda", dtype=torch.float16):
            _, world = self.expert(feats.expand(n, -1, -1), fmask.expand(n, -1), s.expand(n, -1), x_t, t,
                                   clean=cands, clean_pad=pad)
        return world.float()

    @torch.no_grad()
    def chunk(self, main, wrist, state, instruction, generator):
        feats, fmask = self.features(main, wrist, instruction)
        s = torch.from_numpy(data.normalize(np.asarray(state, np.float32)[None], self.stats["state"])).to(feats.device)
        goal = self.goals[instruction].to(feats.device)
        now = pool_targets(feats[:, torch.as_tensor(IMAGE_TOKENS, device=feats.device)], self.pool)[0]
        sync = torch.cuda.synchronize if feats.is_cuda else (lambda: None)
        sync()
        t0 = time.time()
        cands = self.candidates(feats, fmask, s, generator)
        sync()
        t1 = time.time()
        pred = self.predict(feats, fmask, s, cands)
        scores = mse(pred, goal, (1, 2))
        sync()
        t2 = time.time()
        sc = scores.cpu().numpy()
        i = select(sc, self.rule, self.rng)
        half = pred.shape[1] // 2  # main tokens, then wrist
        prev_score = prev_err = ""
        if self.prev is not None:  # the chunk executed since the last replanning step: predicted vs realised
            prev_score, prev_err = self.prev[1], mse(self.prev[0], now, (0, 1)).item()
        self.log.append([self.run_name, self.task, self.ep, self.replan, self.n, i, sc[i],
                         mse(pred[i, :half], goal[:half], (0, 1)).item(), mse(pred[i, half:], goal[half:], (0, 1)).item(),
                         sc.min(), sc.max(), sc.std(), pairwise_ms(cands.cpu()), pairwise_ms(cands[:, :10].cpu()),
                         pairwise_ms(pred.cpu()), mse(now, goal, (0, 1)).item(), prev_score, prev_err,
                         round(t1 - t0, 4), round(t2 - t1, 4), ";".join(f"{x:.6g}" for x in sc)])
        self.last = {"cands": cands, "pred": pred, "scores": scores, "chosen": i}
        self.prev, self.replan = (pred[i], float(sc[i])), self.replan + 1
        return data.unnormalize(cands[i].cpu().numpy(), self.stats["action"])
