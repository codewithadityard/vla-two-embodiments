"""Experiment WS, NumPy tests (laptop): task names, goal frames (training episodes only), selection rule, spreads."""
import csv
from pathlib import Path

import numpy as np
import pytest

from minivla import data
from minivla.config import load_config
import copy

from minivla.wm_select import (EVAL_KEYS, MISSING, last_frames, load_task_names, pairwise_ms, pick_rng,
                                policy_config, select, settings_check)

CFG = load_config("configs/runs/WS8_s0.yaml")
TASKS = CFG["select"]["tasks_file"]


@pytest.mark.skipif(not Path(CFG["data"]["meta_dir"], "meta/tasks.parquet").exists(), reason="meta not fetched")
def test_task_file_equals_tasks_parquet():
    assert load_task_names(TASKS) == data.load_tasks(CFG["data"]["meta_dir"])


def test_every_env_instruction_has_exactly_one_task():
    """Env instructions as logged by W's eval (env.task_description), env task ids 0-9."""
    env = {int(r["env_task"]): r["instruction"] for r in csv.DictReader(open("results/eval/W_s0.csv"))}
    names = list(load_task_names(TASKS).values())
    assert len(env) == 10 and all(names.count(s) == 1 for s in env.values())


def toy_frames():
    ep = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3])
    return {"index": np.arange(len(ep)), "episode_index": ep, "task_index": np.array([5, 5, 5, 7, 7, 5, 5, 5, 7])}


def test_last_frames_toy():
    rows = last_frames(toy_frames(), [0, 2, 3])  # episode 1 (task 7) left out
    assert {k: v.tolist() for k, v in rows.items()} == {5: [2, 7], 7: [8]}


@pytest.mark.skipif(not Path(CFG["data"]["lowdim_path"]).exists(), reason="lowdim data not fetched")
def test_goal_frames_are_training_episodes_only():
    frames = data.load_frames(CFG["data"]["lowdim_path"])
    train, val = data.split_episodes(data.episode_tasks(frames), CFG["split"]["split_seed"], CFG["split"]["val_fraction"])
    rows = last_frames(frames, train)
    used = np.concatenate(list(rows.values()))
    ep = frames["episode_index"]
    assert len(used) == len(train) and sorted(ep[used].tolist()) == sorted(train)  # one frame per train episode
    assert not np.isin(ep[used], val).any()
    for t, r in rows.items():  # each is its episode's last frame, grouped by the right task
        assert np.all(frames["task_index"][r] == t)
        assert all(r_i == np.flatnonzero(ep == ep[r_i]).max() for r_i in r)


def test_select_min_and_ties():
    assert select(np.array([0.3, 0.1, 0.2]), "min") == 1
    assert select(np.array([0.2, 0.1, 0.1, 0.1]), "min") == 1  # tie -> lowest index
    assert select(np.array([0.5]), "min") == 0


def test_random_pick_repeatable_and_in_range():
    picks = lambda: [select(np.zeros(8), "random", r) for r in [pick_rng(11, 1003, 4)] for _ in range(50)]
    a, b = picks(), picks()
    assert a == b and min(a) >= 0 and max(a) <= 7 and len(set(a)) > 1
    assert a != [select(np.zeros(8), "random", r) for r in [pick_rng(11, 1004, 4)] for _ in range(50)]
    with pytest.raises(ValueError):
        select(np.zeros(2), "max")


def test_pairwise_ms_matches_brute_force():
    x = np.random.default_rng(0).normal(size=(5, 4, 3))
    brute = np.mean([np.mean((x[i] - x[j]) ** 2) for i in range(5) for j in range(i + 1, 5)])
    assert np.isclose(pairwise_ms(x), brute) and np.isnan(pairwise_ms(x[:1]))


@pytest.mark.parametrize("run", ["WS8", "R8", "WS32"])
@pytest.mark.parametrize("seed", [0, 1])
def test_eval_settings_match_W(run, seed):
    """W's run config (what its checkpoint stores) has every key the eval reads; the WS configs set none differently."""
    w, ws = load_config(f"configs/runs/W_s{seed}.yaml"), load_config(f"configs/runs/{run}_s{seed}.yaml")
    rows = settings_check(w, ws)
    assert [r[0] for r in rows] == EVAL_KEYS and all(r[3] for r in rows)
    assert dict((k, a) for k, a, _, _ in rows)["use_language"] is True


def test_eval_settings_check_fails_on_missing_or_different():
    w, ws = load_config("configs/runs/W_s0.yaml"), load_config("configs/runs/WS8_s0.yaml")
    bad_ws = copy.deepcopy(ws)
    bad_ws["flow"]["steps"] = 5
    assert [r[0] for r in settings_check(w, bad_ws) if not r[3]] == ["flow.steps"]
    bad_w = copy.deepcopy(w)
    del bad_w["use_language"]
    assert [(r[0], r[1]) for r in settings_check(bad_w, ws) if not r[3]] == [("use_language", MISSING)]


def test_policy_config_is_checkpoint_config_plus_select():
    w, ws = load_config("configs/runs/W_s0.yaml"), load_config("configs/runs/WS8_s0.yaml")
    assert policy_config(w, ws) == {**w, "select": ws["select"]}
