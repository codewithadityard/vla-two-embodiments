"""Reference row tests (docs/smolvla_ref_plan.md). The report tests run on the laptop (NumPy); the wrapper tests need
torch + LeRobot and download the pinned checkpoint, so they run in a Kaggle CPU session (skipped elsewhere)."""
import numpy as np
import pytest

from scripts.make_smolvla_ref_report import REF, groups, per_task, protocol_errors


def toy_rows(run, seed_shift=0, drop=0, success=1):
    return [{"run": run, "env_task": str(t), "instruction": f"task {t}", "episode": str(e),
             "seed": str(1000 + e + seed_shift * (t == 3 and e == 4)), "success": success}
            for t in range(10) for e in range(10)][drop:]


def test_protocol_errors_pass_on_identical_episodes():
    assert protocol_errors(toy_rows(REF) + toy_rows("A_s0") + toy_rows("W_s1")) == []


def test_protocol_errors_catch_changed_seed_and_missing_episode():
    assert len(protocol_errors(toy_rows(REF) + toy_rows("A_s0", seed_shift=1))) == 1
    assert len(protocol_errors(toy_rows(REF) + toy_rows("B_s1", drop=1))) == 1
    assert protocol_errors(toy_rows(REF, drop=1))  # the reference itself must have 100 episodes


def test_per_task_counts():
    rows = toy_rows(REF) + toy_rows("A_s0", success=0) + toy_rows("A_s1")
    lines = per_task(groups(rows))
    assert len(lines) == 10
    assert lines[0].startswith("| 0: task 0 | 10/10 | 10/20 | 0/0 |")


# ---- torch + LeRobot (Kaggle CPU) ----

@pytest.fixture(scope="module")
def ref_policy():
    pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from minivla.config import load_config
    from minivla.smolvla_ref import SmolVLAPolicy, load_reference
    cfg = load_config("configs/smolvla_ref.yaml")
    return SmolVLAPolicy(load_reference(cfg["reference"], "cpu"), cfg["eval"]["n_action_steps"])


def fake_obs():
    rng = np.random.default_rng(0)
    return (rng.integers(0, 256, (256, 256, 3), dtype=np.uint8), rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
            rng.normal(size=8).astype(np.float32), "put the bowl on the stove")


def gen(seed):
    import torch
    return torch.Generator().manual_seed(seed)


def test_noise_shape(ref_policy):
    from minivla.smolvla_ref import draw_noise
    assert tuple(draw_noise(ref_policy.policy, gen(0)).shape) == (1, 50, 32)


def test_chunk_shape_and_seeding(ref_policy):
    a = ref_policy.chunk(*fake_obs(), gen(1))
    assert a.shape == (50, 7)
    assert np.array_equal(a, ref_policy.chunk(*fake_obs(), gen(1)))      # same seed: identical
    assert not np.array_equal(a, ref_policy.chunk(*fake_obs(), gen(2)))  # other seed: different


def test_chunk_equals_lerobot_per_step_loop(ref_policy):
    """The wrapper's chunk == 50 steps of rollout()'s body (fresh preprocessing each step, select_action,
    post-processing) on the same observation, with the same noise."""
    import torch
    from minivla.smolvla_ref import draw_noise, lerobot_batch, to_env_action
    p = ref_policy
    main, wrist, state, instr = fake_obs()
    chunk = p.chunk(main, wrist, state, instr, gen(3))
    g = gen(3)
    p.policy.reset()
    steps = []
    for _ in range(50):
        obs = {"observation.images.image": main[None], "observation.images.image2": wrist[None],
               "observation.state": state[None]}
        batch = lerobot_batch(obs, instr, p.env_pre, p.pre)
        noise = draw_noise(p.policy, g) if p.policy._check_get_actions_condition() else None
        with torch.inference_mode():
            steps.append(to_env_action(p.policy.select_action(batch, noise=noise), p.post, p.env_post)[0])
    assert np.array_equal(chunk, np.stack(steps))
