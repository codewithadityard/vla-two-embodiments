"""P3-3: one joint model end to end (Kaggle, GPU). Train on LIBERO-Goal + MT10 (half of each batch from each robot)
for S steps, save the final checkpoint before any eval, then evaluate that final checkpoint closed-loop on MT10 (as M)
and on LIBERO-Goal (as Project 1's A_s0 / A_s1). No checkpoint is ever chosen by eval results.

  python -m scripts.run_pair --module scripts.train_eval_joint configs/runs/J_shared_s0.yaml configs/runs/J_sep_s0.yaml

Inputs (attached, nothing is downloaded): the LIBERO cache (notebook7b470429e6) + libero-goal-lowdim, vla-p3-1-data
(MT10 table, offline backbone) and vla-p3-1-cache (MT10 cache). Both caches are memory-mapped; run_pair warms them
once into the OS page cache before the jobs start (outputs/warm.json), so both jobs share one copy.

Resume: if an earlier session's output of this run is attached (<name>/final.pt), training is skipped and eval
continues from that checkpoint, keeping the episodes already in its eval CSVs (same seeds, so the same episodes).
No new episode starts after eval.stop_after_hours from the session start (Kaggle's 12-hour limit): everything so far stays in outputs/<name>/
and the run exits 3 ("eval incomplete, resume"). Exits 1 if a check fails.
"""
import sys

from minivla.offline import use_attached_hub_cache

use_attached_hub_cache("p3_1_data/hf_cache.tar")  # before transformers is imported

import glob  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from minivla import eval_libero, eval_metaworld  # noqa: E402
from minivla.backbone import Backbone  # noqa: E402
from minivla.config import load_config, seed_everything  # noqa: E402
from minivla.joint import LIBERO, MT10, JointPolicy, prepare_joint  # noqa: E402
from minivla.train import (make_expert_and_head, meminfo_gb, proc_status_gb, setup_determinism, train,  # noqa: E402
                           val_l1, zero_baseline_l1)

SPLIT = Path("results/p3_mt10_split_stats.json")


def preflight_envs(cfg, mw_task):
    """One reset + one zero-action step in each simulator, offline, before training: a broken eval setup fails in
    minutes, not after two hours of training."""
    from libero.libero import benchmark
    from lerobot.sim.integrations.libero import LiberoEnv
    from lerobot.sim.integrations.metaworld import MetaworldEnv
    suite = benchmark.get_benchmark_dict()[cfg["env"]["suite"]]()
    env = LiberoEnv(task_suite=suite, task_id=0, task_suite_name=cfg["env"]["suite"], obs_type="pixels_agent_pos",
                    init_states=True, episode_index=0)
    env.reset(seed=0)
    env.step(np.zeros(7, np.float32))
    env.close()
    env = MetaworldEnv(task=mw_task, obs_type="pixels_agent_pos")
    env.reset(seed=0)
    env.step(np.zeros(4, np.float32))
    env.close()


def earlier_session(name):
    """Output folder of an earlier session of this run, if attached (resume), else None."""
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}/final.pt", recursive=True))
    return Path(hits[0]).parent if hits else None


def main(run_path):
    setup_determinism()
    t_start = time.time()
    cfg = load_config(run_path)
    name, steps = cfg["name"], cfg["train"]["steps"]
    seed_everything(cfg["seed"])
    session_start = float(os.environ.get("MINIVLA_SESSION_START", t_start))  # set by run_pair (sequential jobs)
    deadline = session_start + cfg["eval"]["stop_after_hours"] * 3600
    out = Path("outputs") / name
    out.mkdir(parents=True, exist_ok=True)
    mt10 = sorted(json.loads(SPLIT.read_text())["mt10"])
    checks = []

    def check(n, ok, detail=""):
        checks.append((n, bool(ok), detail))
        print("PASS" if ok else "FAIL", n, detail, flush=True)

    # inputs + preflight
    d, train_rows, val, stats = prepare_joint(cfg)
    drop = d.parts[MT10].meta["dropped_positions"]
    bb = Backbone(cfg["backbone"]["name"], cfg["backbone"]["revision"], cfg["backbone"]["num_layers"])
    check("online backbone prefix length == LIBERO cache prefix == MT10 full prefix (common layout)",
          bb.prefix_len == d.n_prefix == d.parts[MT10].meta["full_prefix_len"], f"{bb.prefix_len} vs {d.n_prefix}")
    wf = Path("outputs/warm.json")
    warm = json.loads(wf.read_text()) if wf.exists() else None
    check("both caches memory-mapped (no copy per process), warmed once into the shared page cache by run_pair",
          warm is not None and sorted(warm["files"]) == sorted(map(str, d.files)) and not any(p.warm for p in d.parts),
          f"{warm['cache_gb']:.1f} GB in {warm['warm_min']:.1f} min; free after warming {warm['free_after_warm_gb']:.1f} "
          f"GB (needed {warm['min_free_gb']:.0f}); jobs run {warm['mode']}" if warm else "outputs/warm.json missing")
    preflight_envs(cfg, mt10[0])
    af = Path("outputs/libero_assets.json")
    assets = json.loads(af.read_text()) if af.exists() else None
    check("preflight: offline backbone + one step in LIBERO and in MetaworldEnv", True,
          f"LIBERO assets downloaded once by run_pair: {assets['revision'][:7]}, {assets['on_disk_gb']:.3f} GB, "
          f"{assets['minutes']:.2f} min" if assets else "")
    baselines = {k: zero_baseline_l1(d, v) for k, v in val.items()}

    # train, or resume from an earlier session's final checkpoint
    prev = earlier_session(name)
    mem = {"min_available_gb": meminfo_gb("MemAvailable"), "max_page_cache_gb": meminfo_gb("Cached")}

    def sample_memory(step):
        mem["min_available_gb"] = min(mem["min_available_gb"], meminfo_gb("MemAvailable"))
        mem["max_page_cache_gb"] = max(mem["max_page_cache_gb"], meminfo_gb("Cached"))

    if prev is None:
        t0 = time.time()
        expert, head, hist = train(cfg, d, train_rows, np.concatenate(list(val.values())), steps, out / "metrics.csv",
                                   seed=cfg["seed"], max_minutes=cfg["train"]["max_minutes"], on_log=sample_memory)
        mem.update(train_min=(time.time() - t0) / 60, sec_per_step=hist[-1][4], peak_rss_gb=proc_status_gb("VmHWM"),
                   ram_total_gb=meminfo_gb("MemTotal"))
        check("trained exactly S steps; final checkpoint is the one evaluated", hist[-1][0] == steps, f"S = {steps}")
        torch.save({"expert": expert.state_dict(), "stats": stats, "cfg": cfg, "step": steps, "memory": mem},
                   out / "final.pt")  # saved before any eval (resume point)
        resumed = ""
    else:
        ck = torch.load(prev / "final.pt", map_location="cuda", weights_only=False)
        check("resumed checkpoint: same config, S steps", ck["cfg"] == cfg and ck["step"] == steps, str(prev))
        expert, head = make_expert_and_head(cfg, d.n_prefix + d.n_text, d.dim)
        expert.load_state_dict(ck["expert"])
        expert = expert.cuda()
        mem = ck["memory"]  # the training session's numbers
        for f in ["final.pt", "metrics.csv"]:
            shutil.copy(prev / f, out / f)  # so a later resume finds them in this session's output too
        resumed = f"Resumed from an earlier session's final checkpoint ({prev}); training not repeated. "
    final_val = {k: val_l1(expert, head, d, v, cfg["split"]["split_seed"]) for k, v in val.items()}
    for k in val:
        check(f"{k}: final val L1 < mean-chunk baseline", final_val[k] < baselines[k],
              f"{final_val[k]:.4f} vs {baselines[k]:.4f}")
    n_text = d.n_text
    del d

    # evaluate the final checkpoint: MT10 (as M), then LIBERO-Goal (as A); resumable
    expert.eval()
    done = {s: eval_libero.read_rows(prev / f"eval_{s}.csv") if prev and (prev / f"eval_{s}.csv").exists() else []
            for s in ["mt10", "libero"]}
    pol_m = JointPolicy(cfg, expert, head, bb, n_text, stats[MT10], MT10, drop)
    rows_m = eval_metaworld.evaluate(cfg, pol_m, name, out / "eval_mt10.csv", out / "videos_mt10", mt10,
                                     done=done["mt10"], deadline=deadline)
    pol_l = JointPolicy(cfg, expert, head, bb, n_text, stats[LIBERO], LIBERO)
    rows_l = eval_libero.evaluate(cfg, pol_l, name, out / "eval_libero.csv", out / "videos_libero",
                                  done=done["libero"], deadline=deadline)
    n_exp = 10 * cfg["eval"]["episodes_per_task"]
    complete = len(rows_m) == n_exp and len(rows_l) == n_exp
    if complete:
        Path("results/eval").mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "eval_mt10.csv", f"results/eval/{name}_mt10.csv")
        shutil.copy(out / "eval_libero.csv", f"results/eval/{name}_libero.csv")

    # report
    j = cfg["joint"]
    L = [f"# Run {name} (joint: LIBERO-Goal + Meta-World MT10, design `{j['design']}`)", "",
         f"Generated by `python -m scripts.train_eval_joint {run_path}`. Every number is measured in this run"
         f"{' (training numbers: the session that trained it)' if prev else ''}.", "",
         *([f"**EVAL INCOMPLETE** (stopped at the {cfg['eval']['stop_after_hours']} h limit): MT10 {len(rows_m)}/"
            f"{n_exp}, LIBERO {len(rows_l)}/{n_exp} episodes. Resume with this output attached.", ""]
           if not complete else []),
         f"- {resumed}Config: head `{cfg['head']}`, language {cfg['use_language']}, seed {cfg['seed']}, S = {steps} "
         f"steps, batch {cfg['train']['batch']} (half per robot), state/action dims {j['state_dims']}/{j['act_dims']} "
         f"[LIBERO, MT10]; GPU {torch.cuda.get_device_name()}",
         f"- Training: {mem['train_min']:.1f} min ({mem['sec_per_step']:.4f} s/step without validation)",
         *([f"- Caches warmed once into the shared page cache before the jobs: {warm['cache_gb']:.1f} GB in "
            f"{warm['warm_min']:.1f} min; free memory after warming {warm['free_after_warm_gb']:.1f} GB (MemAvailable "
            f"{warm['mem_available_gb']:.1f} GB minus the caches; MemFree {warm['mem_free_gb']:.1f} GB); needed "
            f"{warm['min_free_gb']:.0f} GB to run both jobs at once; **jobs ran {warm['mode']}**"] if warm else []),
         f"- Memory during training (this process): peak resident set (VmHWM, memmap pages included) {mem['peak_rss_gb']:.2f} GB; "
         f"lowest free system memory (MemAvailable) {mem['min_available_gb']:.1f} GB; max page cache "
         f"{mem['max_page_cache_gb']:.1f} GB of {mem['ram_total_gb']:.1f} GB RAM",
         f"- Val L1 (normalized, fixed subsets, final checkpoint): LIBERO {final_val['libero']:.4f} (baseline "
         f"{baselines['libero']:.4f}), MT10 {final_val['mt10']:.4f} (baseline {baselines['mt10']:.4f})",
         f"- Eval: {cfg['eval']['episodes_per_task']} episodes per task on each robot, reset seed "
         f"{cfg['eval']['eval_seed']} + episode, n_action_steps {cfg['eval']['n_action_steps']}, final checkpoint only",
         "", "## Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {n} | {'PASS' if ok else '**FAIL**'} | {dt} |" for n, ok, dt in checks]
    L += ["", "## Closed-loop eval: Meta-World MT10 (final checkpoint)", ""]
    L += eval_libero.summary_lines(rows_m) if rows_m else ["(no episodes)"]
    L += ["", "## Closed-loop eval: LIBERO-Goal (final checkpoint)", ""]
    L += eval_libero.summary_lines(rows_l) if rows_l else ["(no episodes)"]
    Path("results/runs").mkdir(parents=True, exist_ok=True)
    Path(f"results/runs/{name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if any(not ok for _, ok, _ in checks):
        sys.exit(1)
    sys.exit(0 if complete else 3)


if __name__ == "__main__":
    main(sys.argv[1])
