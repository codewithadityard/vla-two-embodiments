import json

import pytest

from minivla import parallel
from minivla.parallel import ONE_GPU, gpu_plan, run_jobs, run_mode

JOB = """import json, os, sys, time
t0 = time.time(); time.sleep(0.5)
json.dump({"gpu": os.environ["MINIVLA_GPU"], "start": t0, "end": time.time()}, open(sys.argv[1], "w"))
"""


def test_run_mode_subtracts_the_warmed_caches_from_available_memory():
    assert run_mode(mem_available_gb=27.0, cache_gb=20.6, min_free_gb=6.0) == "parallel"     # 6.4 GB left
    assert run_mode(mem_available_gb=26.0, cache_gb=20.6, min_free_gb=6.0) == "sequential"   # 5.4 GB left
    assert run_mode(mem_available_gb=26.6, cache_gb=20.6, min_free_gb=6.0) == "parallel"     # exactly 6 GB


def test_gpu_plan_one_gpu_per_job_or_one_after_the_other_on_gpu_0():
    assert gpu_plan(2, 2, "parallel") == ("parallel", [0, 1])
    assert gpu_plan(2, 2, "sequential") == ("sequential", [0, 1])  # joint runs, low memory: unchanged
    assert gpu_plan(2, 1, "parallel") == (ONE_GPU, [0, 0])          # Kaggle gave T4 x1 (vla-wms-ws8)
    assert gpu_plan(1, 1, "parallel") == ("parallel", [0])


@pytest.mark.parametrize("n_gpus", [2, 1])
def test_run_jobs_two_gpus_at_once_or_one_gpu_one_after_the_other(n_gpus, tmp_path, monkeypatch):
    """Two dummy jobs through gpu_plan + run_jobs (as run_pair): with 2 GPUs they overlap on GPUs 0 and 1; with 1
    GPU they both use GPU 0 and the second starts after the first has ended."""
    (tmp_path / "dummy_job.py").write_text(JOB)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(parallel, "answer_libero_question", lambda: None)  # no LIBERO import in this test
    mode, gpus = gpu_plan(2, n_gpus, "parallel")
    jobs = [(f"j{i}", g, ["dummy_job", str(tmp_path / f"j{i}.json")]) for i, g in enumerate(gpus)]
    assert run_jobs(jobs, mode) == {"j0": 0, "j1": 0}
    a, b = (json.load(open(tmp_path / f"j{i}.json")) for i in range(2))
    if n_gpus == 2:
        assert mode == "parallel" and (a["gpu"], b["gpu"]) == ("0", "1") and b["start"] < a["end"]
    else:
        assert mode == ONE_GPU and (a["gpu"], b["gpu"]) == ("0", "0") and b["start"] >= a["end"]
