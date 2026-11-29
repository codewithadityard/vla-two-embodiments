"""P3-2: the Meta-World-only baseline end to end (Kaggle, GPU): train for the fixed step count S on the MT10 cache,
save the final checkpoint, evaluate that final checkpoint closed-loop on MT10, read the baseline gate.
No checkpoint is ever chosen by eval results. Same recipe as scripts/train_eval.py (LIBERO).

  python -m scripts.train_eval_mw configs/runs/M_s0.yaml

Needs the outputs of vla-p3-1-data (low-dim table, offline backbone) and vla-p3-1-cache (MT10 cache) attached;
downloads nothing. Writes results/eval/<name>.csv and results/runs/<name>.md; checkpoint + GIFs go to
outputs/<name>/. Exits 1 if any check fails or the gate fails.
"""
import sys

from minivla.offline import use_attached_hub_cache

use_attached_hub_cache("p3_1_data/hf_cache.tar")  # before transformers is imported

import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from minivla.backbone import Backbone  # noqa: E402
from minivla.config import load_config, seed_everything  # noqa: E402
from minivla.eval_libero import Policy, summary_lines  # noqa: E402
from minivla.eval_metaworld import EASY, evaluate, gate  # noqa: E402
from minivla.train import (meminfo_gb, prepare_mw, proc_status_gb, setup_determinism, step_time, train,  # noqa: E402
                           warm_page_cache, zero_baseline_l1)

SPLIT = Path("results/p3_mt10_split_stats.json")


def main(run_path):
    setup_determinism()
    cfg = load_config(run_path)
    name, steps = cfg["name"], cfg["train"]["steps"]
    seed_everything(cfg["seed"])
    out = Path("outputs") / name
    mt10 = sorted(json.loads(SPLIT.read_text())["mt10"])
    checks = []

    def check(n, ok, detail=""):
        checks.append((n, bool(ok), detail))
        print("PASS" if ok else "FAIL", n, detail, flush=True)

    # train
    d, train_rows, val_rows, stats = prepare_mw(cfg)
    check("cache holds no wrist-image tokens (64 left out at build time)",
          d.meta["full_prefix_len"] - d.n_prefix == 64 == len(d.meta["dropped_positions"]),
          f"{d.n_prefix} of {d.meta['full_prefix_len']} prefix tokens stored")
    baseline = zero_baseline_l1(d, val_rows)
    mem = {"min_available_gb": meminfo_gb("MemAvailable"), "max_page_cache_gb": meminfo_gb("Cached")}

    def sample_memory(step):
        mem["min_available_gb"] = min(mem["min_available_gb"], meminfo_gb("MemAvailable"))
        mem["max_page_cache_gb"] = max(mem["max_page_cache_gb"], meminfo_gb("Cached"))

    t0 = time.time()
    expert, head, hist = train(cfg, d, train_rows, val_rows, steps, out / "metrics.csv", seed=cfg["seed"],
                               max_minutes=cfg["train"]["max_minutes"], on_log=sample_memory)
    train_min = (time.time() - t0) / 60
    mem.update(peak_rss_gb=proc_status_gb("VmHWM"), rss_anon_gb=proc_status_gb("RssAnon"),
               rss_file_gb=proc_status_gb("RssFile"), ram_total_gb=meminfo_gb("MemTotal"))

    # speed: training read rows from the memmap per batch; compare with the same steps on a warmed cache
    warm_page_cache(d.files)
    warm_sps = step_time(cfg, d, train_rows, cfg["train"]["speed_check_steps"], seed=cfg["seed"])
    train_sps, first_sps = hist[-1][4], hist[0][4]
    check("memmap training speed within 20 % of a warmed cache (s/step, validation excluded)",
          train_sps <= 1.2 * warm_sps, f"{train_sps:.4f} vs {warm_sps:.4f} s/step ({train_sps / warm_sps:.2f}x); "
          f"first {hist[0][0]} steps {first_sps:.4f} s/step")
    check("trained exactly S steps; final checkpoint is the one evaluated", hist[-1][0] == steps, f"S = {steps}")
    check("final val L1 < mean-chunk baseline", hist[-1][2] < baseline, f"{hist[-1][2]:.4f} vs {baseline:.4f}")
    torch.save({"expert": expert.state_dict(), "stats": stats, "cfg": cfg, "cache_meta": d.meta, "step": steps,
                "prefix_keep": d.meta["prefix_keep_positions"]}, out / "final.pt")
    n_prefix, n_text, keep, cache_info = d.n_prefix, d.n_text, d.meta["prefix_keep_positions"], d.describe()
    full_prefix = d.meta["full_prefix_len"]
    del d
    gc.collect()

    # evaluate the final checkpoint
    bb = Backbone(cfg["backbone"]["name"], cfg["backbone"]["revision"], cfg["backbone"]["num_layers"])
    check("online backbone prefix length == the cache's full prefix length", bb.prefix_len == full_prefix,
          f"{bb.prefix_len} vs {full_prefix} (of which {n_prefix} stored)")
    rows = evaluate(cfg, Policy(cfg, expert, head, bb, n_text, stats, keep), name,
                    Path("results/eval") / f"{name}.csv", out / "videos", mt10)
    n_expected = len(mt10) * cfg["eval"]["episodes_per_task"]
    check("every eval episode ran", len(rows) == n_expected, f"{len(rows)} / {n_expected}")
    gate_ok, per_easy = gate(rows, cfg["gate"]["min_episodes"], cfg["gate"]["min_easy_tasks"])
    n_easy_ok = sum(k >= cfg["gate"]["min_episodes"] for k in per_easy.values())

    # report
    L = [f"# Run {name} (Meta-World MT10 baseline)", "",
         f"Generated by `python -m scripts.train_eval_mw {run_path}`. Every number is measured in this run.", "",
         f"- Config: head `{cfg['head']}`, language {cfg['use_language']}, seed {cfg['seed']}, S = {steps} steps, "
         f"batch {cfg['train']['batch']}, state/action dims {cfg['model']['state_dim']}/{cfg['model']['act_dim']}; "
         f"GPU {torch.cuda.get_device_name()}",
         f"- Data: MT10 cache (wrist-image tokens not stored), P3-0b split ({len(train_rows)} train rows) and stats "
         f"(actions clipped to the env bounds)",
         f"- Training: {train_min:.1f} min ({hist[-1][4]:.4f} s/step without validation); {cache_info}",
         f"- Memory during training: peak resident set (VmHWM, memmap pages included) {mem['peak_rss_gb']:.2f} GB; "
         f"at the end anonymous {mem['rss_anon_gb']:.2f} GB, file-backed {mem['rss_file_gb']:.2f} GB; "
         f"system: min MemAvailable {mem['min_available_gb']:.1f} GB, max page cache {mem['max_page_cache_gb']:.1f} GB "
         f"of {mem['ram_total_gb']:.1f} GB RAM",
         f"- Speed: memmap training {train_sps:.4f} s/step vs warmed cache {warm_sps:.4f} s/step "
         f"({cfg['train']['speed_check_steps']}-step benchmark after training), ratio {train_sps / warm_sps:.2f}",
         f"- Val L1 (normalized, fixed subset) at the final step: {hist[-1][2]:.4f}; mean-chunk baseline {baseline:.4f}",
         f"- Eval: LeRobot's MetaworldEnv, {cfg['eval']['episodes_per_task']} episodes per task, reset seed "
         f"{cfg['eval']['eval_seed']} + episode, n_action_steps {cfg['eval']['n_action_steps']}, final checkpoint only",
         "", "## Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {n} | {'PASS' if ok else '**FAIL**'} | {dt} |" for n, ok, dt in checks]
    L += ["", "## Baseline gate (rule in docs/p3_metaworld_plan.md, written before P3-1)", "",
          f"Joint models only if >= {cfg['gate']['min_episodes']}/{cfg['eval']['episodes_per_task']} successes on at "
          f"least {cfg['gate']['min_easy_tasks']} of the 7 easy MT10 tasks.", "",
          "| Easy task | Successes |", "|---|---|"]
    L += [f"| {t} | {per_easy[t]}/{cfg['eval']['episodes_per_task']} |" for t in EASY]
    L += ["", f"**Gate: {'PASS' if gate_ok else 'FAIL'}** ({n_easy_ok} of 7 easy tasks at >= "
              f"{cfg['gate']['min_episodes']}/{cfg['eval']['episodes_per_task']}).", ""]
    L += ["## Validation L1 during training", "", "| Step | Val L1 |", "|---|---|"]
    L += [f"| {r[0]} | {r[2]:.4f} |" for r in hist if r[2] != ""]
    L += ["", "## Closed-loop eval (final checkpoint)", ""] + summary_lines(rows)
    Path("results/runs").mkdir(parents=True, exist_ok=True)
    Path(f"results/runs/{name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    failed = [n for n, ok, _ in checks if not ok]
    sys.exit(1 if failed or not gate_ok else 0)


if __name__ == "__main__":
    main(sys.argv[1])
