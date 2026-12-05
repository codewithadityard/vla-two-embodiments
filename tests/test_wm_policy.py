"""Experiment WS torch tests (docs/wm_select_plan.md, T1-T3 + goal features). Kaggle CPU session; skipped on the
laptop (no torch). A tiny random WorldExpert and a stub backbone stand in for the real ones."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from minivla import data  # noqa: E402
from minivla.eval_libero import Policy  # noqa: E402
from minivla.heads import FlowMatchingHead  # noqa: E402
from minivla.wm_policy import SelectPolicy, goal_features  # noqa: E402
from minivla.world import IMAGE_TOKENS, WorldExpert, pool_targets  # noqa: E402

P, NT, F = 134, 5, 16  # prefix tokens (real layout), text slots, feature dim (= world target dim here)
CFG = {"use_language": True}
STATS = {"state": {"mean": [0.1] * 8, "std": [2.0] * 8}, "action": {"mean": [0.2] * 7, "std": [0.5] * 7}}


class StubBackbone:
    """encode() -> features that depend on the images, like the real backbone (fixed random projection)."""

    def encode(self, main, wrist, instructions):
        g = torch.Generator().manual_seed(int(main[0].sum() + wrist[0].sum()))
        return torch.randn(1, P, F, generator=g), torch.randn(1, 3, F, generator=g), torch.ones(1, 3, dtype=torch.bool)


def expert():
    torch.manual_seed(0)
    return WorldExpert(F, P + NT, n_world=32, target_dim=F, chunk=50, d=32, layers=2, heads=4, ffn=64, dropout=0.1,
                       flow=True).eval()


def goals():
    g = torch.Generator().manual_seed(5)
    return {"task a": torch.nn.functional.layer_norm(torch.randn(32, F, generator=g), (F,))}


def obs(i):
    rng = np.random.default_rng(i)
    return (rng.integers(0, 255, (8, 8, 3), dtype=np.uint8), rng.integers(0, 255, (8, 8, 3), dtype=np.uint8),
            rng.normal(size=8).astype(np.float32))


def select_policy(e, n, rule="min", score_seed=7):
    return SelectPolicy(CFG, e, FlowMatchingHead(), StubBackbone(), NT, STATS, goals(), 2, n, rule, 1.0, score_seed,
                        11, "test")


def test_n1_actions_equal_W_eval():
    """T1: N = 1 gives bit-identical actions to W's Policy for the same generator, over several replanning steps."""
    e = expert()
    w, ws = Policy(CFG, e, FlowMatchingHead(), StubBackbone(), NT, STATS), select_policy(e, 1)
    ws.start_episode(0, 0, 1000)
    g1, g2 = torch.Generator().manual_seed(100000), torch.Generator().manual_seed(100000)
    for i in range(3):
        main, wrist, state = obs(i)
        assert np.array_equal(w.chunk(main, wrist, state, "task a", g1), ws.chunk(main, wrist, state, "task a", g2))


def record_world_calls(e):
    """Wrap e.forward to keep the arguments of world-head calls (those with a clean chunk)."""
    calls, fwd = [], e.forward

    def spy(*a, **kw):
        if kw.get("clean") is not None:
            calls.append((a, kw))
        return fwd(*a, **kw)
    e.forward = spy
    return calls


def test_clean_chunk_is_the_normalised_candidate():
    """T2: the world head gets the candidates in the units it was trained on (actions normalised with the train
    stats), the executed raw chunk normalises back to the chosen candidate, and no step is padded."""
    e = expert()
    calls = record_world_calls(e)
    ws = select_policy(e, 4)
    ws.start_episode(2, 1, 1001)
    main, wrist, state = obs(0)
    raw = ws.chunk(main, wrist, state, "task a", torch.Generator().manual_seed(3))
    (a, kw), = calls
    assert torch.equal(kw["clean"], ws.last["cands"]) and not kw["clean_pad"].any()
    np.testing.assert_allclose(data.normalize(raw, STATS["action"]), ws.last["cands"][ws.last["chosen"]].numpy(),
                               rtol=0, atol=1e-5)
    np.testing.assert_allclose(a[2][0].numpy(), data.normalize(state[None], STATS["state"])[0], rtol=0, atol=0)


def test_scores_shared_query_and_selection():
    """T3: scores = MSE to the goal; all candidates share x_t and t = score_t; the lowest score is executed;
    the world-query noise does not touch candidate generation."""
    e = expert()
    calls = record_world_calls(e)
    out = {}
    for seed in (7, 8):
        ws = select_policy(e, 6, score_seed=seed)
        ws.start_episode(0, 0, 1000)
        main, wrist, state = obs(0)
        ws.chunk(main, wrist, state, "task a", torch.Generator().manual_seed(9))
        out[seed] = ws.last
        a, kw = calls[-1]
        x_t, t = a[3], a[4]
        assert torch.all(t == 1.0) and torch.equal(x_t, x_t[:1].expand_as(x_t))
        want = ((ws.last["pred"] - goals()["task a"]) ** 2).mean((1, 2))
        torch.testing.assert_close(ws.last["scores"], want, rtol=0, atol=0)
        assert ws.last["chosen"] == int(torch.argmin(want))
        assert ws.log[-1][5] == ws.last["chosen"]
    assert torch.equal(out[7]["cands"], out[8]["cands"]) and not torch.equal(out[7]["pred"], out[8]["pred"])


def test_random_rule_ignores_scores_and_repeats():
    e = expert()
    picks = []
    for _ in range(2):
        ws = select_policy(e, 8, rule="random")
        ws.start_episode(1, 2, 1002)
        main, wrist, state = obs(0)
        ws.chunk(main, wrist, state, "task a", torch.Generator().manual_seed(9))
        picks.append(ws.last["chosen"])
    assert picks[0] == picks[1]


def test_goal_features_mean_of_pooled_frames():
    prefix = np.random.default_rng(0).normal(size=(10, P, F)).astype(np.float16)
    rows = {3: np.array([7, 2]), 4: np.array([5])}
    got = goal_features(prefix, rows, 2)
    one = lambda r: pool_targets(torch.from_numpy(prefix[[r]][:, IMAGE_TOKENS]), 2)[0]
    torch.testing.assert_close(got[3], (one(2) + one(7)) / 2)
    torch.testing.assert_close(got[4], one(5))
    assert got[3].shape == (32, F)


def test_make_policy_uses_the_checkpoint_config():
    """Probe crash (KeyError 'use_language'): make_policy must give the policy the checkpoint's own config + the WS
    selection settings. Fake checkpoint; the WS config has no use_language, like the real one."""
    from scripts.wm_select import make_policy
    ck_cfg = {"use_language": True, "world": {"pool": 2}, "eval": {"n_action_steps": 50}}
    ws_cfg = {"select": {"score_t": 1.0, "score_seed": 7, "pick_seed": 11}, "eval": {"n_action_steps": 50}}
    ck = {"cfg": ck_cfg, "cache_meta": {"n_text": NT}, "stats": STATS}
    e = expert()
    ws = make_policy(ws_cfg, ck, e, FlowMatchingHead(), StubBackbone(), goals(), 1, "min", "test", None)
    assert ws.cfg == {**ck_cfg, "select": ws_cfg["select"]} and ws.n_text == NT and ws.stats is STATS and ws.pool == 2
    ws.start_episode(0, 0, 1000)
    w = Policy(ck_cfg, e, FlowMatchingHead(), StubBackbone(), NT, STATS)
    main, wrist, state = obs(0)
    g1, g2 = torch.Generator().manual_seed(100000), torch.Generator().manual_seed(100000)
    assert np.array_equal(w.chunk(main, wrist, state, "task a", g1), ws.chunk(main, wrist, state, "task a", g2))
    off = make_policy(ws_cfg, {**ck, "cfg": {**ck_cfg, "use_language": False}}, e, FlowMatchingHead(), StubBackbone(),
                      goals(), 1, "min", "test", None)
    assert ws.features(main, wrist, "task a")[1][:, P:].any()  # text tokens kept (checkpoint: use_language true)
    assert not off.features(main, wrist, "task a")[1][:, P:].any()  # text masked out when the checkpoint says false
