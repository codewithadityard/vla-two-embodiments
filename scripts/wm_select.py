"""Experiment WS (Kaggle, GPU; docs/wm_select_plan.md): evaluate W's final checkpoint with candidate selection.

  python -m scripts.run_pair --module scripts.wm_select configs/runs/WS8_s0.yaml configs/runs/WS8_s1.yaml

No training. Needs attached: the vla-w-pair output (outputs/W_s{0,1}/final.pt), the LIBERO cache and
libero-goal-lowdim. Goal features: mean pooled image tokens of the last frames of the training episodes.
Writes results/eval/<name>.csv (same format as every eval), results/wm_select/<name>_steps.csv (one row per
replanning step) and results/runs/<name>.md. Exits 1 if any check fails.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from minivla import cache, data
from minivla.backbone import Backbone
from minivla.config import load_config, seed_everything
from minivla.eval_libero import evaluate, summary_lines
from minivla.train import check_cache_meta, find_cache, find_input, make_expert_and_head, setup_determinism
from minivla.wm_policy import STEP_COLUMNS, SelectPolicy, goal_features
from minivla.wm_select import last_frames, load_task_names, policy_config, settings_check
from minivla.world import IMAGE_TOKENS, pool_targets


def template_check(prefix, frames, val_eps, goals_by_task, pool):
    """Report only: for each val episode's last frame, is the nearest goal template its own task's?
    -> (correct, n, mean distance to own template, mean distance to the nearest other template)."""
    tasks = sorted(goals_by_task)
    G = torch.stack([goals_by_task[t] for t in tasks])
    correct, own, other = 0, [], []
    for t, rows in last_frames(frames, val_eps).items():
        x = pool_targets(torch.from_numpy(np.ascontiguousarray(prefix[rows][:, IMAGE_TOKENS])), pool)
        d = ((x[:, None] - G[None]) ** 2).mean((2, 3))  # [episodes, tasks]
        k = tasks.index(t)
        correct += int((d.argmin(1) == k).sum())
        own += d[:, k].tolist()
        other += torch.cat([d[:, :k], d[:, k + 1:]], 1).min(1).values.tolist()
    return correct, len(own), float(np.mean(own)), float(np.mean(other))


def setup(cfg, check):
    """Load W's checkpoint and build the goals. Returns (checkpoint, policy/eval config (the checkpoint's own + the
    WS selection settings), expert, head, goals {instruction: tensor}, report lines)."""
    from libero.libero import benchmark
    ck_path = find_input(f"{cfg['checkpoint']}/final.pt")
    ck = torch.load(ck_path, map_location="cuda", weights_only=False)  # our own file: holds numpy stats
    wc = ck["cfg"]
    check("checkpoint is W's final one (step == S, name, world head present)",
          ck["step"] == wc["train"]["steps"] and wc["name"] == cfg["checkpoint"] and "world" in wc,
          f"{ck_path}, step {ck['step']}")
    settings = settings_check(wc, cfg)
    check("eval settings: every key the eval reads is in the checkpoint's config; the WS config sets none differently",
          all(ok for *_, ok in settings),
          "; ".join(f"{k}: checkpoint {a}, WS {b}" for k, a, b, ok in settings if not ok))
    pcfg = policy_config(wc, cfg)
    meta = ck["cache_meta"]
    expert, head = make_expert_and_head(wc, meta["n_prefix"] + meta["n_text"], meta["dim"])
    expert.load_state_dict(ck["expert"])
    expert = expert.to("cuda").eval()

    frames = data.load_frames(find_input("libero_goal_lowdim.parquet"))
    train_eps, val_eps = data.split_episodes(data.episode_tasks(frames), wc["split"]["split_seed"],
                                             wc["split"]["val_fraction"])
    stats = data.train_stats(frames, train_eps)
    check("checkpoint stats == train-split stats (same split as training)",
          all(np.allclose(stats[k][m], ck["stats"][k][m], rtol=0, atol=1e-6) for k in stats for m in ("mean", "std")))
    rows = last_frames(frames, train_eps)
    used = np.concatenate(list(rows.values()))
    ep_used = frames["episode_index"][used]
    check("goal frames: the last frame of every training episode, none from val",
          len(used) == len(train_eps) and set(ep_used.tolist()) == set(train_eps) and not np.isin(ep_used, val_eps).any(),
          f"{len(used)} frames from {len(train_eps)} train episodes")
    cache_meta, c = cache.open_cache(find_cache(wc["data"]["revision"]))
    check_cache_meta(cache_meta, wc)
    pool = wc["world"]["pool"]
    by_task = goal_features(c["prefix"], rows, pool)
    names = load_task_names(cfg["select"]["tasks_file"])
    goals = {names[t]: g for t, g in by_task.items()}
    suite = benchmark.get_benchmark_dict()[pcfg["env"]["suite"]]()
    env_instr = [suite.get_task(i).language for i in range(suite.n_tasks)]
    check("every env instruction has exactly one goal", sorted(env_instr) == sorted(goals), f"{len(goals)} goals")
    ok, n, own, other = template_check(c["prefix"], frames, val_eps, by_task, pool)
    L = ["", "## Eval settings (from the checkpoint's config; WS adds only `select`)", "",
         "| Key | Checkpoint | WS config | OK |", "|---|---|---|---|"]
    L += [f"| {k} | {a} | {b} | {'yes' if ok else '**NO**'} |" for k, a, b, ok in settings]
    L += ["", "## Goal features", "",
         f"- Mean of pooled + LayerNorm-ed image tokens (pool {pool}) of the last frame of each training episode "
         f"({len(used)} frames, {min(len(r) for r in rows.values())}-{max(len(r) for r in rows.values())} per task); "
         f"shape {tuple(next(iter(goals.values())).shape)}",
         f"- Report-only check on the {n} val episodes' last frames: nearest template is the own task's for "
         f"{ok}/{n} (chance 10 %); mean MSE to the own template {own:.4f}, to the nearest other template {other:.4f}"]
    return ck, pcfg, expert, head, goals, L


def make_policy(cfg, ck, expert, head, bb, goals, n, rule, run_name, steps_csv):
    """cfg: the WS run config; the policy gets the checkpoint's own config + cfg's selection settings."""
    s = cfg["select"]
    return SelectPolicy(policy_config(ck["cfg"], cfg), expert, head, bb, ck["cache_meta"]["n_text"], ck["stats"], goals,
                        ck["cfg"]["world"]["pool"], n, rule, s["score_t"], s["score_seed"], s["pick_seed"], run_name, steps_csv)


def step_summary(steps_csv):
    """Means over replanning steps of the main logged quantities (report lines)."""
    import csv
    rows = list(csv.DictReader(open(steps_csv)))
    mean = lambda k: np.mean([float(r[k]) for r in rows if r[k] != ""]) if any(r[k] != "" for r in rows) else float("nan")
    L = ["", "## Replanning steps (means; full log in the step CSV)", "", f"{len(rows)} replanning steps.", "",
         "| Quantity | Mean |", "|---|---|"]
    return L + [f"| {k} | {mean(k):.4g} |" for k in STEP_COLUMNS[6:-1]]


def main(run_path):
    setup_determinism()
    cfg = load_config(run_path)
    name, s = cfg["name"], cfg["select"]
    seed_everything(cfg["seed"])
    checks = []

    def check(n, ok, detail=""):
        checks.append((n, bool(ok), detail))
        print("PASS" if ok else "FAIL", n, detail, flush=True)

    ck, pcfg, expert, head, goals, goal_lines = setup(cfg, check)
    bb = Backbone(pcfg["backbone"]["name"], pcfg["backbone"]["revision"], pcfg["backbone"]["num_layers"])
    check("online backbone prefix length == cache prefix length", bb.prefix_len == ck["cache_meta"]["n_prefix"])
    if any(not ok for _, ok, _ in checks):
        sys.exit("a setup check failed: stopped before the eval")
    steps_csv = Path("results/wm_select") / f"{name}_steps.csv"
    policy = make_policy(cfg, ck, expert, head, bb, goals, s["n"], s["rule"], name, steps_csv)
    rows = evaluate(pcfg, policy, name, Path("results/eval") / f"{name}.csv", Path("outputs") / name / "videos")
    n_expected = 10 * pcfg["eval"]["episodes_per_task"]
    check("every eval episode ran", len(rows) == n_expected, f"{len(rows)} / {n_expected}")

    L = [f"# Run {name} (experiment WS)", "", f"Generated by `python -m scripts.wm_select {run_path}`. Every number is "
         "measured in this run. Plan: `docs/wm_select_plan.md`.", "",
         f"- Policy: {cfg['checkpoint']} final checkpoint (no training); GPU {torch.cuda.get_device_name()}",
         f"- Selection: N = {s['n']}, rule `{s['rule']}`, world query t = {s['score_t']} (shared noise, score_seed "
         f"{s['score_seed']}), pick_seed {s['pick_seed']}",
         f"- Eval (checkpoint's config): {pcfg['eval']['episodes_per_task']} episodes per task, eval_seed "
         f"{pcfg['eval']['eval_seed']}, n_action_steps {pcfg['eval']['n_action_steps']}", "", "## Checks", "",
         "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {n} | {'PASS' if ok else '**FAIL**'} | {dt} |" for n, ok, dt in checks]
    L += goal_lines + step_summary(steps_csv)
    L += ["", "## Closed-loop eval", ""] + summary_lines(rows)
    Path("results/runs").mkdir(parents=True, exist_ok=True)
    Path(f"results/runs/{name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(1 if any(not ok for _, ok, _ in checks) else 0)


if __name__ == "__main__":
    main(sys.argv[1])
