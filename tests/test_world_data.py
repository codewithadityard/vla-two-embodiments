"""Experiment W, T1 (NumPy, laptop): the world target's frame index never crosses an episode end."""
from pathlib import Path

import numpy as np
import pytest

from minivla import data
from minivla.config import load_config

CFG = load_config("configs/runs/W_s0.yaml")


def check_future(frames, k):
    """Target frame = min(t + k, last frame of t's episode), in t's episode, never before t."""
    ep = frames["episode_index"]
    fut, clamped = data.future_index(frames, k)
    last = np.array([np.flatnonzero(ep == e).max() for e in ep])
    t = np.arange(len(ep))
    assert np.array_equal(fut, np.minimum(t + k, last))
    assert np.array_equal(ep[fut], ep) and np.all(fut >= t)
    assert np.array_equal(clamped, t + k > last)
    return clamped


def test_future_index_toy():
    frames = {"index": np.arange(7), "episode_index": np.array([0, 0, 0, 1, 1, 2, 2])}
    fut, clamped = data.future_index(frames, 2)
    assert fut.tolist() == [2, 2, 2, 4, 4, 6, 6]
    assert clamped.tolist() == [False, True, True, True, True, True, True]
    check_future(frames, 2)
    check_future(frames, 0)  # k = 0: the frame itself, never clamped


@pytest.mark.skipif(not Path(CFG["data"]["lowdim_path"]).exists(), reason="lowdim data not fetched")
def test_future_index_real_data():
    frames = data.load_frames(CFG["data"]["lowdim_path"])
    clamped = check_future(frames, CFG["world"]["horizon"])
    print(f"clamped fraction (t + {CFG['world']['horizon']} past the episode end): {clamped.mean():.4f}")
