"""P3-0c inputs, Kaggle CPU session (data rule: the GPU run downloads nothing).

Writes to outputs/p3_0c_data/ (saved as this notebook version's output, attached to the GPU run):
  static_data.npz  dataset side of the static-background check: per-pixel median and static mask over the first and
                   last frame of every MT10 episode, plus the global frame indices used.
  hf_cache.tar     a Hugging Face hub cache holding lerobot/smolvla_metaworld (pinned revision) and the
                   SmolVLM2-500M tokenizer/processor/weights that lerobot loads by name. A tar keeps the cache's
                   symlinks; the GPU run unpacks it and runs lerobot-eval with HF_HUB_OFFLINE=1.
No metaworld, LeRobot or MuJoCo import: the MT10 task indices come from results/p3_mt10_split_stats.json (P3-0b).
"""
import json
import os
import tarfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from minivla import data
from minivla.config import load_config
from scripts.p3_0b_probe import IMG_KEY, decode, read_rows

CONFIG = Path("configs/metaworld.yaml")
SPLIT = Path("results/p3_mt10_split_stats.json")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def size_gb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9


def main():
    cfg = load_config(CONFIG)
    dcfg, ccfg, rcfg = cfg["data"], cfg["p3_0c"], cfg["reference_policy"]
    repo, rev, meta = dcfg["repo_id"], dcfg["revision"], dcfg["meta_dir"]
    out = Path(ccfg["data_out"])
    out.mkdir(parents=True, exist_ok=True)

    # --- MT10 episodes and their first/last global frame index, from meta/episodes ---
    if not Path(meta, "meta/info.json").exists():
        data.fetch_meta(repo, rev, meta)
    meta_eps = pa.concat_tables([pq.read_table(p) for p in sorted(Path(meta, "meta/episodes").glob("*/*.parquet"))]).to_pandas()
    mt10_tasks = set(json.loads(SPLIT.read_text())["mt10"].values())
    sel = meta_eps[meta_eps["tasks"].map(lambda t: t[0]).isin(set(data.load_tasks(meta)[i] for i in mt10_tasks))]
    episodes = sorted(sel["episode_index"].astype(int).tolist())
    idx = read_rows(repo, rev, meta_eps, episodes, ["index", "episode_index"])  # cheap columns only
    ep, ix = idx.column("episode_index").to_numpy(), idx.column("index").to_numpy()
    keep = sorted({int(ix[ep == e].min()) for e in episodes} | {int(ix[ep == e].max()) for e in episodes})
    if len(episodes) != 500 or len(set(keep)) != 1000:
        raise SystemExit(f"expected 500 MT10 episodes and 1000 frames, got {len(episodes)} and {len(set(keep))}")
    log(f"reading {len(keep)} frames of {len(episodes)} MT10 episodes")

    # --- dataset side of the static-background check ---
    t = read_rows(repo, rev, meta_eps, episodes, ["index", "episode_index", IMG_KEY], keep_index=keep)
    if sorted(t.column("index").to_pylist()) != keep:
        raise SystemExit("frames read != frames requested")
    imgs = np.stack([decode(c) for c in t.column(IMG_KEY).to_pylist()])  # [1000, H, W, 3] uint8
    rng = (imgs.max(0).astype(np.int16) - imgs.min(0)).max(-1)           # [H, W], max over channels
    median = np.median(imgs, axis=0).round().astype(np.uint8)
    static = rng <= ccfg["static_range_max"]
    np.savez_compressed(out / "static_data.npz", median=median, static=static, frame_index=np.array(keep))
    log(f"static_data.npz: images {imgs.shape}, static share {static.mean():.4f}")

    # --- Hugging Face cache for the offline GPU run ---
    from huggingface_hub import snapshot_download
    cache = Path("/tmp/hf_cache")
    pol = snapshot_download(rcfg["repo_id"], revision=rcfg["revision"], cache_dir=cache)
    vlm_name = json.loads(Path(pol, "config.json").read_text())["vlm_model_name"]
    vlm = snapshot_download(vlm_name, revision=ccfg["vlm_revision"], cache_dir=cache,
                            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])  # no onnx exports
    with tarfile.open(out / "hf_cache.tar", "w") as tar:
        tar.add(cache, arcname="hf_cache")
    info = {"policy": rcfg["repo_id"], "policy_revision": Path(pol).name, "vlm": vlm_name,
            "vlm_revision_requested": ccfg["vlm_revision"], "vlm_revision_resolved": Path(vlm).name,
            "hf_cache_tar_gb": round((out / "hf_cache.tar").stat().st_size / 1e9, 3),
            "static_share": round(float(static.mean()), 4), "n_frames": len(keep)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    log(f"info: {info}")
    log(f"output folder {out}: {size_gb(out):.3f} GB (Kaggle limit 20 GB)")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    main()
