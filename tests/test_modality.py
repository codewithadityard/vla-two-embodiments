"""Post-hoc modality check: alignment, EM and the pre-registered rule on synthetic demos (no real data)."""
import numpy as np
import pytest

from minivla import modality as M
from minivla.config import load_config

CFG = load_config("configs/modality_check.yaml")["modality"]


def test_arc_length_ignores_speed_and_pauses():
    # The same L-shaped path (10 cm along x, then 10 cm along y), traced at two speeds, one with a pause.
    a = np.r_[np.c_[np.linspace(0, 10, 11), np.zeros(11)], np.c_[np.full(10, 10.0), np.linspace(1, 10, 10)]]
    b = np.r_[np.c_[np.linspace(0, 10, 51), np.zeros(51)], np.c_[np.full(30, 10.0), np.zeros(30)],
              np.c_[np.full(5, 10.0), np.linspace(2, 10, 5)]]
    s = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    pa, _ = M.arc_length_resample(a, s)
    pb, _ = M.arc_length_resample(b, s)
    expected = np.array([[0, 0], [5, 0], [10, 0], [10, 5], [10, 10]], float)
    assert np.allclose(pa, expected) and np.allclose(pb, expected)


def test_first_frame_at_or_after_s():
    path = np.c_[np.arange(5.0), np.zeros(5)]          # s = 0, .25, .5, .75, 1
    _, first = M.arc_length_resample(path, np.array([0.0, 0.3, 0.5, 1.0]))
    assert first.tolist() == [0, 2, 2, 4]


def test_em_recovers_two_separated_gaussians():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal([0, 0, 0], 1, (30, 3)), rng.normal([20, 0, 0], 1, (10, 3))]
    g = M.fit_gmm2(x, rng, reg=1.0, restarts=10, max_iter=500, tol=1e-6)
    mus = sorted(g["mu"].tolist())
    assert np.allclose(mus[0], [0, 0, 0], atol=1.0) and np.allclose(mus[1], [20, 0, 0], atol=1.5)
    assert sorted(np.bincount(g["label"]).tolist()) == [10, 30]
    st = M.point_stats(x, rng, CFG["gmm"])
    assert st["bic2"] < st["bic1"] and st["D"] > 2


def test_em_one_gaussian_prefers_one_component():
    rng = np.random.default_rng(1)
    st = M.point_stats(rng.normal(0, 3, (40, 3)), rng, CFG["gmm"])
    assert st["bic1"] < st["bic2"]


def test_em_is_deterministic_for_a_seed():
    x = np.random.default_rng(2).normal(0, 1, (40, 3))
    a = M.point_stats(x, np.random.default_rng(5), CFG["gmm"])
    b = M.point_stats(x, np.random.default_rng(5), CFG["gmm"])
    assert a == b


def test_longest_run():
    assert M.longest_run([1, 1, 0, 1, 1, 1, 0]) == 3 and M.longest_run([0, 0]) == 0


def _synthetic_verdict(kind, frac_left, case):
    rng = np.random.default_rng([CFG["seed"], case])
    demos = M.synthetic_demos(kind, CFG["synthetic_demos"], rng, frac_left)
    stats = M.task_stats(demos, np.array(CFG["s_points"]), rng, CFG["gmm"])
    return M.verdict(stats, CFG["rule"])[0]


@pytest.mark.parametrize("frac_left,case", [(0.5, 0), (0.75, 1)])
def test_s1_two_routes_is_multimodal(frac_left, case):
    assert _synthetic_verdict("two_routes", frac_left, case) == "MULTIMODAL"


def test_s2_one_route_varying_speeds_is_unimodal():
    assert _synthetic_verdict("one_route_speeds", 0.5, 2) == "UNIMODAL"


def test_s3_one_route_wide_offset_is_unimodal():
    assert _synthetic_verdict("one_route_offset", 0.5, 3) == "UNIMODAL"


# ---------- task 5 route check (post-hoc, added after seeing the data) ----------

def test_route_check_same_route_with_end_lift_is_artifact():
    rng = np.random.default_rng([CFG["seed"], 10])
    demos = M.synthetic_demos("two_routes", 40, rng, frac_left=1.0)   # all on one route
    labels = np.zeros(40, int)
    for i in range(8):                                                # 20 %: lift 6 cm and back down at the end
        end, up = demos[i][-1], np.r_[np.linspace(0, 6, 15), np.linspace(6, 0, 15)]
        demos[i] = np.r_[demos[i], end + np.c_[np.zeros((30, 2)), up]]
        labels[i] = 1
    assert M.route_check(demos, labels, 0.45, 0.85, 5.0, 200)["verdict"] == "ALIGNMENT ARTIFACT"


def test_route_check_two_routes():
    rng = np.random.default_rng([CFG["seed"], 11])
    demos = M.synthetic_demos("two_routes", 40, rng, frac_left=0.8)
    labels = np.r_[np.zeros(32, int), np.ones(8, int)]                # first round(0.8 n) demos are route 1
    assert M.route_check(demos, labels, 0.45, 0.85, 5.0, 200)["verdict"] == "TWO ROUTES"


def test_segment_and_nearest_on_route():
    path = np.c_[np.arange(11.0), np.zeros(11)]                       # 10 cm straight line
    assert np.allclose(M.segment(path, 0.45, 0.85)[:, 0], [5, 6, 7, 8])
    d, prog = M.nearest_on_route(np.array([[3.0, 2.0]]), path)
    assert np.allclose(d, 2.0) and np.allclose(prog, 0.3)
