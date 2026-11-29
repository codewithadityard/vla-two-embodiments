"""M1 tests: split rules and stats on toy data; integrity on the real dataset if it is downloaded."""
from pathlib import Path

import numpy as np
import pytest

from minivla import data
from minivla.config import load_config

# Toy table: 3 tasks with 10, 20 and 3 episodes.
TOY_EP_TASK = {ep: (0 if ep < 10 else 1 if ep < 30 else 2) for ep in range(33)}


def test_split_disjoint_and_complete():
    train, val = data.split_episodes(TOY_EP_TASK, seed=0, val_fraction=0.1)
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(TOY_EP_TASK)


def test_split_every_task_in_val_with_expected_count():
    _, val = data.split_episodes(TOY_EP_TASK, seed=0, val_fraction=0.1)
    per_task = np.bincount([TOY_EP_TASK[e] for e in val], minlength=3)
    # max(1, round(0.1 * n)) for n = 10, 20, 3
    assert per_task.tolist() == [1, 2, 1]


def test_split_seed_determinism():
    assert data.split_episodes(TOY_EP_TASK, 0, 0.1) == data.split_episodes(TOY_EP_TASK, 0, 0.1)
    assert data.split_episodes(TOY_EP_TASK, 0, 0.1) != data.split_episodes(TOY_EP_TASK, 1, 0.1)


def test_norm_stats_known_values():
    x = np.array([[0.0, 1.0], [2.0, 1.0]])
    s = data.norm_stats(x)
    assert s["mean"] == [1.0, 1.0]
    assert s["std"] == [1.0, 0.0]
    assert s["min"] == [0.0, 1.0] and s["max"] == [2.0, 1.0]


def test_train_stats_ignore_val_frames():
    frames = {
        "episode_index": np.array([0, 0, 1, 1]),
        "state": np.array([[1.0], [3.0], [100.0], [200.0]]),
        "action": np.array([[0.0], [2.0], [-50.0], [50.0]]),
    }
    stats = data.train_stats(frames, train_eps=[0])
    assert stats["state"]["mean"] == [2.0]
    assert stats["action"]["mean"] == [1.0]


def test_inherit_merges_nested(tmp_path):
    (tmp_path / "base.yaml").write_text("a: {x: 1, y: 2}\nb: 3\n")
    (tmp_path / "run.yaml").write_text("inherit: base.yaml\na: {y: 5}\n")
    assert load_config(tmp_path / "run.yaml") == {"a": {"x": 1, "y": 5}, "b": 3}


# --- real data (skipped until `python -m scripts.data_report` has fetched the laptop copies) ---
CFG = load_config("configs/base.yaml")["data"]
needs_data = pytest.mark.skipif(not Path(CFG["lowdim_path"]).exists(), reason="lowdim data not fetched")
needs_sample = pytest.mark.skipif(not Path(CFG["sample_path"]).exists(), reason="image sample not fetched")


@pytest.fixture(scope="module")
def frames():
    return data.load_frames(CFG["lowdim_path"])


@needs_data
def test_real_totals(frames):
    info = data.load_info(CFG["meta_dir"])
    assert len(frames["index"]) == info["total_frames"] == 52042
    assert len(np.unique(frames["episode_index"])) == info["total_episodes"] == 428
    assert len(data.load_tasks(CFG["meta_dir"])) == info["total_tasks"] == 10


@needs_data
def test_real_shapes_and_finite(frames):
    assert frames["state"].shape == (52042, 8)
    assert frames["action"].shape == (52042, 7)
    assert np.isfinite(frames["state"]).all() and np.isfinite(frames["action"]).all()


@needs_data
def test_real_split_every_task_has_val(frames):
    ep_task = data.episode_tasks(frames)
    split = load_config("configs/base.yaml")["split"]
    _, val = data.split_episodes(ep_task, split["split_seed"], split["val_fraction"])
    assert {ep_task[e] for e in val} == set(range(10))


@needs_sample
def test_sample_images_decode():
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(CFG["sample_path"])
    assert sorted(set(table["episode_index"].to_pylist())) == sorted(CFG["sample_episodes"])
    for key in ["observation.images.image", "observation.images.wrist_image"]:
        cell = table[key][0].as_py()
        assert np.array(Image.open(io.BytesIO(cell["bytes"]))).shape == (256, 256, 3)


def test_chunk_indices_stay_in_episode():
    frames = {"index": np.arange(7), "episode_index": np.array([0, 0, 0, 1, 1, 2, 2])}
    idx, pad = data.chunk_indices(frames, chunk=3)
    assert idx[0].tolist() == [0, 1, 2] and pad[0].tolist() == [False, False, False]
    assert idx[1].tolist() == [1, 2, 2] and pad[1].tolist() == [False, False, True]  # episode 0 ends at 2
    assert idx[3].tolist() == [3, 4, 4] and pad[3].tolist() == [False, False, True]
    assert idx[6].tolist() == [6, 6, 6] and pad[6].tolist() == [False, True, True]


def test_normalize_round_trip():
    stats = {"mean": [1.0, -2.0], "std": [2.0, 0.0]}
    x = np.array([[3.0, -2.0], [1.0, 5.0]], dtype=np.float32)
    np.testing.assert_allclose(data.unnormalize(data.normalize(x, stats), stats), x, atol=1e-6)


def test_chunk_pad_marks_steps_past_episode_end():
    """Like SmolVLA's action_is_pad: a chunk never crosses into the next episode; steps past the end are pad."""
    ep = np.array([0, 0, 0, 1, 1])  # episode 0 has 3 frames, episode 1 has 2
    frames = {"index": np.arange(5), "episode_index": ep}
    idx, pad = data.chunk_indices(frames, chunk=4)
    assert idx.tolist() == [[0, 1, 2, 2], [1, 2, 2, 2], [2, 2, 2, 2], [3, 4, 4, 4], [4, 4, 4, 4]]
    assert pad.tolist() == [[False, False, False, True], [False, False, True, True], [False, True, True, True],
                            [False, False, True, True], [False, True, True, True]]


def test_to_local_rows_reindexes_a_subset():
    import pyarrow as pa
    # episodes 7 (global 10-12) and 3 (global 4-5), stored out of order
    t = pa.table({"index": [11, 4, 10, 12, 5], "episode_index": [7, 3, 7, 7, 3]})
    out = data.to_local_rows(t)
    assert out["index"].to_pylist() == [0, 1, 2, 3, 4]
    assert out["dataset_index"].to_pylist() == [4, 5, 10, 11, 12]
    assert out["episode_index"].to_pylist() == [3, 3, 7, 7, 7]


def test_to_local_rows_rejects_a_gap_inside_an_episode():
    import pyarrow as pa
    with pytest.raises(ValueError):
        data.to_local_rows(pa.table({"index": [0, 1, 3], "episode_index": [0, 0, 0]}))
