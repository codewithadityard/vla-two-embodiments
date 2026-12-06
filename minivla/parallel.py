"""Run several Python modules at once, one per GPU (Kaggle's T4 x2), with tagged live output.

Each child gets MINIVLA_GPU=<index>; setup_determinism() then calls torch.cuda.set_device, so "cuda" means that
GPU for all of its tensors. Not CUDA_VISIBLE_DEVICES: robosuite's EGL renderer then asks for EGL device <index>
while only one device is visible, and crashes (M3+M4 rerun 2). MuJoCo renders on GPU 0 for both runs.
"""
import os
import subprocess
import sys
import threading


def run_mode(mem_available_gb, cache_gb, min_free_gb):
    """Joint runs (decided 2026-12-02): "parallel" if the free system memory after warming the caches is at least
    min_free_gb, else "sequential" (one job after the other). MemAvailable counts the warmed page cache as free, so
    the caches' size is subtracted: the memory left for the processes without evicting the caches."""
    return "parallel" if mem_available_gb - cache_gb >= min_free_gb else "sequential"


def answer_libero_question():
    """LIBERO asks a yes/no question on its first import. Import it here once (the runner answers on our
    stdin), so the config file exists and the children, whose stdin is closed, never ask."""
    from libero.libero import benchmark  # noqa: F401


def run_parallel(jobs):
    """jobs: list of (tag, gpu, [module, *args]). Starts all, streams "[tag] line", waits. Returns {tag: exit code}."""
    answer_libero_question()
    procs, threads = {}, []
    for tag, gpu, argv in jobs:
        env = {**os.environ, "MINIVLA_GPU": str(gpu), "PYTHONUNBUFFERED": "1"}
        p = subprocess.Popen([sys.executable, "-m", *argv], env=env, text=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        procs[tag] = p

        def pump(p=p, tag=tag):
            for line in p.stdout:
                print(f"[{tag}] {line}", end="", flush=True)

        th = threading.Thread(target=pump)
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    return {tag: p.wait() for tag, p in procs.items()}


ONE_GPU = "sequential (one GPU)"


def gpu_plan(n_jobs, n_gpus, mode):
    """(mode, [GPU per job]). Job i gets GPU i if there is one GPU per job. Otherwise the jobs run one after the other
    on GPU 0, each alone on it as in a parallel run (Kaggle once gave T4 x1 for a T4 request: vla-wms-ws8, 2026-12-06)."""
    if n_gpus >= n_jobs:
        return mode, list(range(n_jobs))
    return ONE_GPU, [0] * n_jobs


def run_jobs(jobs, mode):
    """All jobs at once ("parallel") or one after the other (any other mode). Returns {tag: exit code}."""
    if mode == "parallel":
        return run_parallel(jobs)
    codes = {}
    for job in jobs:
        codes.update(run_parallel([job]))
    return codes
