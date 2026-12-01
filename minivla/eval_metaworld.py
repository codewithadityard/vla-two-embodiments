"""Closed-loop evaluation on Meta-World MT10 with LeRobot's eval wrapper (pinned commit). Kaggle only.

Same semantics as lerobot-eval with --env.type=metaworld (as in P3-0c): LeRobot's MetaworldEnv (camera corner2,
480 x 480, flipped as the dataset; 4-D agent_pos; 500-step limit; success = the env's success flag, which ends the
episode). Episode e of every task uses reset seed eval_seed + e, so every model sees the same starts. The policy is
our cached-feature pipeline run online: same processor + 16-layer backbone with the Meta-World image as the main
image and a black wrist image (as in the cache), the wrist tokens masked as in training; it executes n_action_steps
of each chunk, then replans.
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch

from minivla.eval_libero import save_gif, skip_episode

# LeRobot's difficulty lists (metaworld_config.json at the pinned commit), MT10 tasks only
EASY = ["button-press-topdown-v3", "door-open-v3", "drawer-close-v3", "drawer-open-v3", "reach-v3",
        "window-close-v3", "window-open-v3"]


def evaluate(cfg, policy, run_name, csv_path, video_dir, mt10, episodes=None, done=(), deadline=None):
    """Every MT10 task x episodes 0..episodes_per_task-1 (or the given episode list). One CSV row per episode.
    done: rows of episodes already run in an earlier session (kept, not rerun); deadline: no new episode after it."""
    from lerobot.sim.integrations.metaworld import MetaworldEnv

    ecfg = cfg["eval"]
    video_dir.mkdir(parents=True, exist_ok=True)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    rows, done = [], {(r[1], r[3]): r for r in done}
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "env_task", "instruction", "episode", "seed", "success", "steps", "seconds"])
        for t, name in enumerate(mt10):
            env = MetaworldEnv(task=name, obs_type="pixels_agent_pos")
            for ep in (range(ecfg["episodes_per_task"]) if episodes is None else episodes):
                if skip_episode(done, name, ep, deadline, w, rows):
                    continue
                seed = ecfg["eval_seed"] + ep
                t0 = time.time()
                obs, _ = env.reset(seed=seed)
                instruction = env.task_description
                g = torch.Generator(device="cuda").manual_seed(seed * 100 + t)
                queue, frames, success, steps = [], [], False, 0
                for steps in range(1, env._max_episode_steps + 1):
                    main = obs["pixels"]
                    frames.append(main)
                    if not queue:
                        chunk = policy.chunk(main, np.zeros_like(main), obs["agent_pos"], instruction, g)
                        queue = list(chunk[:ecfg["n_action_steps"]])
                    obs, _, terminated, truncated, info = env.step(np.asarray(queue.pop(0), np.float32))
                    if info.get("is_success"):
                        success = True
                        break
                    if terminated or truncated:
                        break
                sec = time.time() - t0
                save_gif(frames, video_dir / f"{name}_ep{ep}_{'success' if success else 'fail'}.gif")
                row = [run_name, name, instruction, ep, seed, int(success), steps, round(sec, 1)]
                w.writerow(row)
                f.flush()
                rows.append(row)
                print(f"{name} ep {ep}: {'SUCCESS' if success else 'fail'} in {steps} steps, {sec:.0f} s", flush=True)
            env.close()
    return rows


def gate(rows, min_episodes, min_tasks):
    """P3 baseline gate: easy tasks with >= min_episodes successes. Returns (ok, {task: successes})."""
    per = {t: sum(r[5] for r in rows if r[1] == t) for t in EASY}
    return sum(k >= min_episodes for k in per.values()) >= min_tasks, per
