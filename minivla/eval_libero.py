"""Closed-loop evaluation on LIBERO-Goal with LeRobot's env (pinned commit). Kaggle only.

Same semantics as lerobot-eval: LeRobot's LiberoEnv (300-step limit for libero_goal, 10 no-op steps
after reset, success = env check_success), observations through LeRobot's canonical_observation
(180-degree image flip, 8-D state). Episode e of every task uses init state e and seed eval_seed + e,
so every model sees exactly the same starts. The policy is our cached-feature pipeline run online:
same processor + 16-layer backbone, then the expert; it executes the whole 50-step chunk, then replans.
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from minivla import data
from minivla.stats import wilson


def to_hwc_uint8(x):
    x = np.asarray(x).squeeze()
    if x.shape[0] == 3:
        x = x.transpose(1, 2, 0)
    return x if x.dtype == np.uint8 else np.clip(x * (255 if x.max() <= 1 else 1), 0, 255).astype(np.uint8)


class Policy:
    """Observation -> 50-step action chunk (unnormalized), using the online backbone + trained expert."""

    def __init__(self, cfg, expert, head, backbone, n_text, stats, prefix_keep=None):
        self.cfg, self.expert, self.head, self.bb = cfg, expert.eval(), head, backbone
        self.n_text, self.stats = n_text, stats
        # prefix positions the cache stores (Meta-World: all but the black wrist image's tokens); None = all
        self.prefix_keep = None if prefix_keep is None else torch.as_tensor(prefix_keep, dtype=torch.long)

    @torch.no_grad()
    def features(self, main, wrist, instruction):
        """Online backbone -> (feats [1, T, F], mask [1, T]) with the cache's token layout."""
        pre, txt, mask = self.bb.encode([main], [wrist], [instruction])
        if self.prefix_keep is not None:  # same tokens as in the cache
            pre = pre[:, self.prefix_keep.to(pre.device)]
        b, t, dim = txt.shape
        text = torch.zeros(b, self.n_text, dim, dtype=txt.dtype, device=txt.device)
        text_mask = torch.zeros(b, self.n_text, dtype=torch.bool, device=txt.device)
        if self.cfg["use_language"]:  # config B: text masked out, as in training
            text[:, :t], text_mask[:, :t] = txt, mask
        feats = torch.cat([pre, text], dim=1)
        fmask = torch.cat([torch.ones(b, pre.shape[1], dtype=torch.bool, device=pre.device), text_mask], dim=1)
        return feats, fmask

    @torch.no_grad()
    def chunk(self, main, wrist, state, instruction, generator):
        feats, fmask = self.features(main, wrist, instruction)
        s = torch.from_numpy(data.normalize(np.asarray(state, np.float32)[None], self.stats["state"])).to(feats.device)
        with torch.autocast("cuda", dtype=torch.float16):
            a = self.head.predict(self.expert, feats, fmask, s, generator=generator)
        return data.unnormalize(a[0].float().cpu().numpy(), self.stats["action"])


def save_gif(frames, path, every=2, size=128):
    imgs = [Image.fromarray(f).resize((size, size)) for f in frames[::every]]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=100, loop=0)


def read_rows(csv_path):
    """Rows of an eval CSV written by evaluate() (to resume): numbers back to int / float."""
    with open(csv_path) as f:
        rows = list(csv.reader(f))[1:]
    return [[run, int(task) if task.isdigit() else task, instr, int(ep), int(seed), int(ok), int(steps), float(sec)]
            for run, task, instr, ep, seed, ok, steps, sec in rows]


def skip_episode(done, task, ep, deadline, w, rows):
    """Resume / time limit: an episode in `done` (earlier session) is copied, not run again; after `deadline`
    (time.time() value) no new episode starts. Returns True if the episode is not to be run now."""
    if (task, ep) in done:
        w.writerow(done[(task, ep)])
        rows.append(done[(task, ep)])
        return True
    return deadline is not None and time.time() > deadline


def evaluate(cfg, policy, run_name, csv_path, video_dir, tasks=None, episodes=None, done=(), deadline=None):
    """Run every task x episodes 0..episodes_per_task-1, or only the given task / episode lists (smoke tests,
    top-ups). Episode e always uses init state e and seed eval_seed + e, so any subset gives the same episodes.
    Writes one CSV row per episode (flushed as it goes). Returns rows.
    done: rows of episodes already run in an earlier session (kept, not rerun); deadline: no new episode after it."""
    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation

    ecfg = cfg["eval"]
    suite_name = cfg["env"]["suite"]
    suite = benchmark.get_benchmark_dict()[suite_name]()
    video_dir.mkdir(parents=True, exist_ok=True)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    rows, done = [], {(r[1], r[3]): r for r in done}
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "env_task", "instruction", "episode", "seed", "success", "steps", "seconds"])
        for task in (range(suite.n_tasks) if tasks is None else tasks):
            for ep in (range(ecfg["episodes_per_task"]) if episodes is None else episodes):
                if skip_episode(done, task, ep, deadline, w, rows):
                    continue
                seed = ecfg["eval_seed"] + ep
                t0 = time.time()
                env = LiberoEnv(task_suite=suite, task_id=task, task_suite_name=suite_name,
                                obs_type="pixels_agent_pos", init_states=True, episode_index=ep)
                obs = canonical_observation(env.reset(seed=seed)[0])
                instruction = env.task_description
                g = torch.Generator(device="cuda").manual_seed(seed * 100 + task)
                if hasattr(policy, "start_episode"):  # experiment WS: per-episode seeds and step log
                    policy.start_episode(task, ep, seed)
                queue, frames, success, steps = [], [], False, 0
                for steps in range(1, env._max_episode_steps + 1):
                    main = to_hwc_uint8(obs["observation.images.image"])
                    frames.append(main)
                    if not queue:
                        chunk = policy.chunk(main, to_hwc_uint8(obs["observation.images.image2"]),
                                             obs["observation.state"], instruction, g)
                        queue = list(chunk[:ecfg["n_action_steps"]])
                    raw, _, terminated, truncated, info = env.step(queue.pop(0))
                    obs = canonical_observation(raw)
                    if info.get("is_success"):
                        success = True
                        break
                    if terminated or truncated:
                        break
                env.close()
                if hasattr(policy, "end_episode"):
                    policy.end_episode(success, steps)
                sec = time.time() - t0
                save_gif(frames, video_dir / f"task{task}_ep{ep}_{'success' if success else 'fail'}.gif")
                row = [run_name, task, instruction, ep, seed, int(success), steps, round(sec, 1)]
                w.writerow(row)
                f.flush()
                rows.append(row)
                print(f"task {task} ep {ep}: {'SUCCESS' if success else 'fail'} in {steps} steps, {sec:.0f} s", flush=True)
    return rows


def summary_lines(rows):
    """Markdown: per-task successes, overall rate with Wilson 95 % CI, seconds per episode."""
    k, n = sum(r[5] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    sec = np.array([r[7] for r in rows])
    succ = np.array([r[5] for r in rows], bool)
    L = ["| Env task | Instruction | Successes |", "|---|---|---|"]
    for task in sorted({r[1] for r in rows}):
        rr = [r for r in rows if r[1] == task]
        L.append(f"| {task} | {rr[0][2]} | {sum(r[5] for r in rr)}/{len(rr)} |")
    L += ["", f"**Overall: {k}/{n} = {100 * k / n:.1f} % (Wilson 95 % CI {100 * lo:.1f}–{100 * hi:.1f} %).**", "",
          f"Seconds per episode: mean {sec.mean():.1f} (successes {sec[succ].mean() if succ.any() else float('nan'):.1f}, "
          f"failures {sec[~succ].mean() if (~succ).any() else float('nan'):.1f}); total {sec.sum() / 60:.1f} min."]
    return L
