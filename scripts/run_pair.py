"""Two jobs at once on Kaggle's T4 x2: each gets its own GPU (MINIVLA_GPU -> torch.cuda.set_device),
so its numbers are the same as if it ran alone.

  python -m scripts.run_pair configs/runs/B_s0.yaml configs/runs/A_s1.yaml                 # train + eval
  python -m scripts.run_pair --module scripts.eval_topup configs/runs/A_s0.yaml configs/runs/C_s0.yaml

For training, the feature cache is read once here, before the jobs start, so both share one copy in the OS
page cache (two jobs reading it cold at the same time took 16.7 min in vla-pair-s0; alone it takes ~1 min).
Joint runs (scripts.train_eval_joint): both caches (LIBERO + MT10) are warmed the same way, once, here; each job
memory-maps them, so the two jobs share that one page-cache copy (no in-memory copy per process). If the free memory
left after warming is below MIN_FREE_GB, the jobs run one after the other instead of at once (outputs/warm.json).
Before that, the LIBERO scene/object assets are downloaded once, online, at a pinned revision (the jobs run with
HF_HUB_OFFLINE=1 and LiberoEnv cannot fetch them; rule exception of 2026-12-02, docs/deviations.md).
Exits 1 if either job fails.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from minivla.config import load_config
from minivla.parallel import gpu_plan, run_jobs, run_mode
from minivla.train import find_cache, find_input, meminfo_gb, warm_page_cache

MIN_FREE_GB = 6.0  # joint runs: free memory needed after warming to run both jobs at once (decided 2026-12-02)
LIBERO_ASSETS = ("lerobot/libero-assets", "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6")  # HF dataset repo, pinned
MAX_ASSETS_GB, MAX_ASSETS_MIN = 1.0, 5.0  # above either: stop, fall back to a CPU-run download (option A)


def fetch_libero_assets():
    """Download LIBERO's assets once into LIBERO's assets folder, before the jobs go offline. Stops (exit 1) if the
    pinned snapshot lists more than MAX_ASSETS_GB, the download takes more than MAX_ASSETS_MIN, or the scene file
    LiberoEnv needs is missing afterwards. Writes outputs/libero_assets.json."""
    from huggingface_hub import HfApi
    from libero.libero import get_libero_path
    repo, rev = LIBERO_ASSETS
    dest = Path(get_libero_path("assets"))
    listed_gb = sum(s.size or 0 for s in HfApi().dataset_info(repo, revision=rev, files_metadata=True).siblings) / 1e9
    if listed_gb > MAX_ASSETS_GB:
        sys.exit(f"STOP: {repo}@{rev[:7]} lists {listed_gb:.2f} GB > {MAX_ASSETS_GB} GB; fall back to option A")
    code = (f"from huggingface_hub import snapshot_download; snapshot_download({repo!r}, repo_type='dataset', "
            f"revision={rev!r}, local_dir={str(dest)!r})")
    t = time.time()
    try:
        subprocess.run([sys.executable, "-c", code], check=True, timeout=MAX_ASSETS_MIN * 60)
    except subprocess.TimeoutExpired:
        sys.exit(f"STOP: LIBERO assets download took more than {MAX_ASSETS_MIN} min; fall back to option A")
    minutes = (time.time() - t) / 60
    scene = dest / "scenes" / "libero_tabletop_base_style.xml"
    disk_gb = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 1e9
    info = {"repo": repo, "revision": rev, "listed_gb": listed_gb, "on_disk_gb": disk_gb, "minutes": minutes,
            "dest": str(dest), "scene_file_exists": scene.exists()}
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/libero_assets.json").write_text(json.dumps(info, indent=1))
    print(f"LIBERO assets {repo}@{rev[:7]}: {listed_gb:.3f} GB listed, {disk_gb:.3f} GB on disk, {minutes:.2f} min; "
          f"{scene.name} {'found' if scene.exists() else 'MISSING'}", flush=True)
    if not scene.exists():
        sys.exit(f"STOP: {scene} missing after the download")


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
        fetch_libero_assets()
        mode = warm_joint_caches(load_config(a.configs[0]))
    elif a.module in ("scripts.train_eval", "scripts.world_probe"):  # world_probe: experiment W
        cache_dir = Path(find_input("prefix.npy")).parent
        t = time.time()
        warm_page_cache([cache_dir / "prefix.npy", cache_dir / "text.npy"])
        print(f"cache warmed once for both jobs in {(time.time() - t) / 60:.1f} min", flush=True)
    n_gpus = torch.cuda.device_count()
    mode, gpus = gpu_plan(len(a.configs), n_gpus, mode)
    print(f"{n_gpus} GPU(s) visible: jobs run {mode} on GPU(s) {gpus}", flush=True)
    jobs = [(path.split("/")[-1].removesuffix(".yaml"), gpu, [a.module, path]) for gpu, path in zip(gpus, a.configs)]
    codes = run_jobs(jobs, mode)
    print("exit codes:", codes, f"| mode: {mode}, {n_gpus} GPU(s) visible", flush=True)
    sys.exit(1 if any(codes.values()) else 0)


if __name__ == "__main__":
    main()
