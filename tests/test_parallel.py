from minivla.parallel import run_mode


def test_run_mode_subtracts_the_warmed_caches_from_available_memory():
    assert run_mode(mem_available_gb=27.0, cache_gb=20.6, min_free_gb=6.0) == "parallel"     # 6.4 GB left
    assert run_mode(mem_available_gb=26.0, cache_gb=20.6, min_free_gb=6.0) == "sequential"   # 5.4 GB left
    assert run_mode(mem_available_gb=26.6, cache_gb=20.6, min_free_gb=6.0) == "parallel"     # exactly 6 GB
