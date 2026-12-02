"""Two jobs at once on Kaggle's T4 x2: each gets its own GPU (MINIVLA_GPU -> torch.cuda.set_device),
so its numbers are the same as if it ran alone.

  python -m scripts.run_pair configs/runs/B_s0.yaml configs/runs/A_s1.yaml                 # train + eval
  python -m scripts.run_pair --module scripts.eval_topup configs/runs/A_s0.yaml configs/runs/C_s0.yaml

For training, the feature cache is read once here, before the jobs start, so both share one copy in the OS
page cache (two jobs reading it cold at the same time took 16.7 min in vla-pair-s0; alone it takes ~1 min).
Joint runs (scripts.train_eval_joint): both caches (LIBERO + MT10) are warmed the same way, once, here; each job
memory-maps them, so the two jobs share that one page-cache copy (no in-memory copy per process). If the free memory
left after warming is below MIN_FREE_GB, the jobs run one after the other instead of at once (outputs/warm.json).
Exits 1 if either job fails.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from minivla.config import load_config
from minivla.parallel import run_mode, run_parallel
from minivla.train import find_cache, find_input, meminfo_gb, warm_page_cache

MIN_FREE_GB = 6.0  # joint runs: free memory needed after warming to run both jobs at once (decided 2026-12-02)


def warm_joint_caches(cfg):
    """Warm the LIBERO and MT10 caches once; decide parallel / sequential; write outputs/warm.json for the jobs."""
    files = [find_cache(cfg[k]["revision"]) / f for k in ("data", "data_mw") for f in ("prefix.npy", "text.npy")]
    t = time.time()
    warm_page_cache(files)
    gb = sum(f.stat().st_size for f in files) / 1e9
    w = {"files": [str(f) for f in files], "cache_gb": gb, "warm_min": (time.time() - t) / 60,
         "mem_available_gb": meminfo_gb("MemAvailable"), "mem_free_gb": meminfo_gb("MemFree"),
         "page_cache_gb": meminfo_gb("Cached"), "ram_total_gb": meminfo_gb("MemTotal"), "min_free_gb": MIN_FREE_GB}
    w["free_after_warm_gb"] = w["mem_available_gb"] - gb
    w["mode"] = run_mode(w["mem_available_gb"], gb, MIN_FREE_GB)
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/warm.json").write_text(json.dumps(w, indent=1))
    print(f"joint caches warmed once for both jobs: {gb:.1f} GB in {w['warm_min']:.1f} min; free after warming "
          f"{w['free_after_warm_gb']:.1f} GB (MemAvailable {w['mem_available_gb']:.1f} - caches); jobs run {w['mode']}",
          flush=True)
    return w["mode"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="+")
    p.add_argument("--module", default="scripts.train_eval")
    a = p.parse_args()
    os.environ["MINIVLA_SESSION_START"] = str(time.time())  # jobs time eval.stop_after_hours from the session start
    mode = "parallel"
    if a.module == "scripts.train_eval_joint":
        mode = warm_joint_caches(load_config(a.configs[0]))
    elif a.module == "scripts.train_eval":
        cache_dir = Path(find_input("prefix.npy")).parent
        t = time.time()
        warm_page_cache([cache_dir / "prefix.npy", cache_dir / "text.npy"])
        print(f"cache warmed once for both jobs in {(time.time() - t) / 60:.1f} min", flush=True)
    jobs = [(path.split("/")[-1].removesuffix(".yaml"), gpu, [a.module, path]) for gpu, path in enumerate(a.configs)]
    if mode == "parallel":
        codes = run_parallel(jobs)
    else:
        codes = {}
        for job in jobs:
            codes.update(run_parallel([job]))
    print("exit codes:", codes, flush=True)
    sys.exit(1 if any(codes.values()) else 0)


if __name__ == "__main__":
    main()
