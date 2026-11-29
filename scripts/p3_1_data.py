"""P3-1 inputs, Kaggle CPU session (data rule: the GPU cache build downloads nothing).

Writes to outputs/p3_1_data/ (this notebook version's output, attached to the GPU run):
  images/part-CCC-FFF.parquet  MT10 rows of dataset file CCC/FFF: global index + PNG bytes (unchanged)
  mt10_lowdim.parquet          MT10 non-image columns, rows 0..N-1 (minivla.data.to_local_rows; `dataset_index`
                               keeps the global index, so cache row i == this table's row i)
  mt10_tasks.json              task_index -> instruction (dataset meta/tasks.parquet)
  hf_cache.tar                 hub cache with the backbone at its pinned revision (offline GPU run)
No metaworld, LeRobot or MuJoCo import: the MT10 task indices come from results/p3_mt10_split_stats.json (P3-0b).
"""
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from minivla import data
from minivla.config import load_config
from scripts.p3_0b_probe import IMG_KEY

CONFIG = Path("configs/metaworld.yaml")
SPLIT = Path("results/p3_mt10_split_stats.json")
LOWDIM_COLS = data.SCALAR_COLS + list(data.VECTOR_COLS)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def size_gb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9


def main():
    cfg = load_config(CONFIG)
    base = load_config("configs/base.yaml")["backbone"]
    dcfg, pcfg = cfg["data"], cfg["p3_1"]
    repo, rev, meta = dcfg["repo_id"], dcfg["revision"], dcfg["meta_dir"]
    out = Path(pcfg["data_out"])
    (out / "images").mkdir(parents=True, exist_ok=True)

    if not Path(meta, "meta/info.json").exists():
        data.fetch_meta(repo, rev, meta)
    tasks = data.load_tasks(meta)
    meta_eps = pa.concat_tables([pq.read_table(p) for p in sorted(Path(meta, "meta/episodes").glob("*/*.parquet"))]).to_pandas()
    mt10_tasks = sorted(set(json.loads(SPLIT.read_text())["mt10"].values()))
    texts = {tasks[t] for t in mt10_tasks}
    sel = meta_eps[meta_eps["tasks"].map(lambda t: t[0]).isin(texts)]
    episodes = sorted(sel["episode_index"].astype(int).tolist())
    log(f"{len(episodes)} MT10 episodes in {sel.groupby(['data/chunk_index', 'data/file_index']).ngroups} data files")

    # one dataset file at a time: images go straight to disk, only the low-dim columns stay in memory
    fs, _ = data._hub_data_files(repo, rev)
    lowdim = []
    for (chunk, file), _ in sel.groupby(["data/chunk_index", "data/file_index"]):
        path = f"datasets/{repo}@{rev}/data/chunk-{chunk:03d}/file-{file:03d}.parquet"
        t = data._read_remote(fs, path, LOWDIM_COLS + [IMG_KEY])
        t = t.filter(pc.is_in(t["episode_index"], pa.array(episodes)))
        pq.write_table(t.select(["index", IMG_KEY]), out / "images" / f"part-{chunk:03d}-{file:03d}.parquet")
        lowdim.append(t.select(LOWDIM_COLS))
        log(f"file {chunk:03d}/{file:03d}: {len(t)} MT10 rows; output so far {size_gb(out):.2f} GB")
        if size_gb(out) > pcfg["max_output_gb"]:
            raise SystemExit(f"output over {pcfg['max_output_gb']} GB: stop before Kaggle's 20 GB limit")

    table = data.to_local_rows(pa.concat_tables(lowdim))
    frames = data.table_to_frames(table)
    n_meta = int(sel["length"].sum())
    if not (len(table) == n_meta == pcfg["n_frames"]):
        raise SystemExit(f"MT10 frames: read {len(table)}, meta {n_meta}, config {pcfg['n_frames']}")
    if sorted(np.unique(frames["episode_index"]).tolist()) != episodes:
        raise SystemExit("episodes read != MT10 episodes in meta")
    pq.write_table(table, out / "mt10_lowdim.parquet")
    (out / "mt10_tasks.json").write_text(json.dumps({str(t): tasks[t] for t in mt10_tasks}, indent=1))
    n_img = sum(pq.ParquetFile(p).metadata.num_rows for p in (out / "images").glob("*.parquet"))
    if n_img != len(table):
        raise SystemExit(f"image rows {n_img} != low-dim rows {len(table)}")
    log(f"low-dim table: {len(table)} rows, {len(episodes)} episodes; image rows {n_img}")

    from huggingface_hub import snapshot_download
    cache = Path("/tmp/hf_cache")
    snap = snapshot_download(base["name"], revision=base["revision"], cache_dir=cache,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])  # no onnx exports
    with tarfile.open(out / "hf_cache.tar", "w") as tar:
        tar.add(cache, arcname="hf_cache")
    info = {"n_frames": len(table), "n_episodes": len(episodes), "image_parts": len(list((out / "images").glob("*.parquet"))),
            "images_gb": round(size_gb(out / "images"), 3), "backbone": base["name"], "backbone_revision": Path(snap).name,
            "hf_cache_tar_gb": round((out / "hf_cache.tar").stat().st_size / 1e9, 3), "output_gb": round(size_gb(out), 3)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    if info["output_gb"] > pcfg["max_output_gb"]:
        raise SystemExit(f"output {info['output_gb']} GB over {pcfg['max_output_gb']} GB")


if __name__ == "__main__":
    main()
