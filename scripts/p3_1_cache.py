"""P3-1 (Kaggle, GPU T4 x2): MT10 feature cache, same format and checks as LIBERO's M2 cache (scripts/build_cache.py).

Needs the output of the CPU run scripts/p3_1_data.py attached (kaggle_run.py --kernel-source); downloads nothing
(the backbone loads offline from its hf_cache.tar). One camera: the Meta-World image is the main image and the
wrist image is black (zeros, same size). The forward pass is the same as LIBERO's; the black wrist image's 64 tokens
are then left out before saving (the model excludes them anyway). Cache row i is row i
of mt10_lowdim.parquet; frame_index holds the global dataset index.

  python -m scripts.p3_1_cache            # parent: layout, two shards (one per GPU), checks, report
  python -m scripts.p3_1_cache --shard K  # child (started by the parent): fills its share of the rows

Writes the cache to outputs/mt10_cache/ (saved as the version's output) and results/p3_1_cache.md. Exits 1 if any
check fails.
"""
from pathlib import Path

from minivla.offline import use_attached_hub_cache

use_attached_hub_cache("p3_1_data/hf_cache.tar")  # before transformers is imported

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, IterableDataset, get_worker_info  # noqa: E402

from minivla import cache, data  # noqa: E402
from minivla.backbone import Backbone, make_processor, tokenize  # noqa: E402
from minivla.config import load_config, seed_everything  # noqa: E402
from minivla.parallel import run_parallel  # noqa: E402
from minivla.train import find_input, setup_determinism  # noqa: E402
from scripts.build_cache import BATCH, N_CHECK, compare, decode, pad_text  # noqa: E402

CONFIG = Path("configs/metaworld.yaml")
REPORT = Path("results/p3_1_cache.md")
IMG_KEY = "observation.image"


def load_inputs():
    """-> (folder, low-dim table, dataset_index [N], task_index [N], {task_index: instruction}, image part files)."""
    root = Path(find_input("p3_1_data/mt10_lowdim.parquet")).parent
    table = pq.read_table(root / "mt10_lowdim.parquet")
    tasks = {int(k): v for k, v in json.loads((root / "mt10_tasks.json").read_text()).items()}
    parts = sorted((root / "images").glob("part-*.parquet"))
    return root, table, table["dataset_index"].to_numpy(), table["task_index"].to_numpy(), tasks, parts


class FrameBatches(IterableDataset):
    """Yields (cache rows, processor batch). Each DataLoader worker reads its own share of the image part files."""

    def __init__(self, files, dataset_index, task_index, tasks, name, revision):
        self.files, self.dataset_index, self.task_index = files, dataset_index, task_index
        self.tasks, self.name, self.revision = tasks, name, revision

    def __iter__(self):
        w = get_worker_info()
        files = self.files if w is None else self.files[w.id::w.num_workers]
        processor = make_processor(self.name, self.revision)
        for f in files:
            t = pq.read_table(f, columns=["index", IMG_KEY])
            rows = np.searchsorted(self.dataset_index, t["index"].to_numpy())
            cells = t[IMG_KEY].to_pylist()
            for s in range(0, len(rows), BATCH):
                main = [decode(c) for c in cells[s:s + BATCH]]
                batch = tokenize(processor, main, [np.zeros_like(m) for m in main],
                                 [self.tasks[int(self.task_index[r])] for r in rows[s:s + BATCH]])
                yield rows[s:s + BATCH], dict(batch)


def build_shard(k, cfg):
    """Child process k (GPU k): encode the frames of image part files k, k + n, ... into the shared memmaps."""
    setup_determinism()  # MINIVLA_GPU -> torch.cuda.set_device
    bcfg, n = cfg["backbone"], cfg["p3_1"]["shards"]
    _, _, dataset_index, task_index, tasks, parts = load_inputs()
    out_dir = Path(cfg["p3_1"]["cache_dir"])
    arrays = {name: np.load(out_dir / f"{name}.npy", mmap_mode="r+") for name in cache.SPECS}
    keep = json.loads((out_dir / "meta.json").read_text())["prefix_keep_positions"]
    bb = Backbone(bcfg["name"], bcfg["revision"], bcfg["num_layers"])
    loader = DataLoader(FrameBatches(parts[k::n], dataset_index, task_index, tasks, bcfg["name"], bcfg["revision"]),
                        batch_size=None, num_workers=max(1, os.cpu_count() // n), prefetch_factor=4)
    t0, done, total = time.time(), 0, None
    for i, (rows, batch) in enumerate(loader):
        rows = np.asarray(rows)
        pre, txt, mask = bb.split(bb.forward(batch), batch)
        cache.write_rows(arrays, rows, pre.cpu().numpy(), txt.cpu().numpy(), mask.cpu().numpy(), dataset_index[rows],
                         keep=keep)  # full forward as for LIBERO; the black wrist image's tokens are not stored
        done += len(rows)
        if i % 100 == 0:
            print(f"{done} frames, {done / (time.time() - t0):.1f} frames/s", flush=True)
    for a in arrays.values():
        a.flush()
    print(f"shard {k}: {done} frames in {(time.time() - t0) / 60:.1f} min", flush=True)


def read_frames(parts, wanted):
    """Main images of the wanted global indices, from the image part files."""
    found = {}
    for f in parts:
        t = pq.read_table(f, columns=["index", IMG_KEY])
        idx = t["index"].to_numpy()
        for j in np.flatnonzero(np.isin(idx, wanted)):
            found[int(idx[j])] = decode(t[IMG_KEY][int(j)].as_py())
    return [found[int(i)] for i in wanted]


def main():
    cfg = load_config(CONFIG)
    cfg["backbone"] = load_config("configs/base.yaml")["backbone"]
    a = argparse.ArgumentParser()
    a.add_argument("--shard", type=int)
    shard = a.parse_args().shard
    if shard is not None:
        return build_shard(shard, cfg)
    seed_everything(load_config("configs/base.yaml")["seed"])
    if torch.cuda.device_count() < cfg["p3_1"]["shards"]:
        sys.exit(f"p3_1_cache needs {cfg['p3_1']['shards']} GPUs (T4 x2).")
    dcfg, bcfg, pcfg = cfg["data"], cfg["backbone"], cfg["p3_1"]
    max_gb = load_config("configs/base.yaml")["cache"]["max_gb"]
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    root, table, dataset_index, task_index, tasks, parts = load_inputs()
    n_frames = len(table)
    check("input rows == MT10 frames (config, from P3-0a)", n_frames == pcfg["n_frames"], f"{n_frames}")

    # layout (as build_cache: blank images, every task's instruction)
    bb = Backbone(bcfg["name"], bcfg["revision"], bcfg["num_layers"])
    P, dim = bb.prefix_len, bb.vlm.config.text_config.hidden_size
    blank = np.zeros((256, 256, 3), dtype=np.uint8)
    task_ids = sorted(tasks)
    lay = bb.tokenize([blank] * len(task_ids), [blank] * len(task_ids), [tasks[t] for t in task_ids])
    text_len = dict(zip(task_ids, lay["attention_mask"][:, P:].sum(1).tolist()))
    img_pos = np.flatnonzero(lay["input_ids"][0, :P].numpy() == bb.image_token_id)  # main image first, then wrist
    check("128 image tokens in the prefix (2 x 64), the same positions for every task",
          len(img_pos) == 128 and all(np.array_equal(np.flatnonzero(r[:P].numpy() == bb.image_token_id), img_pos)
                                      for r in lay["input_ids"]), f"{len(img_pos)}")
    n_text = max(text_len.values())
    wrist_pos = img_pos[64:]
    keep = np.setdiff1d(np.arange(P), wrist_pos)  # sorted prefix positions that are stored
    need_gb = cache.size_gb(n_frames, len(keep) + n_text, dim)
    out_dir = Path(pcfg["cache_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir.resolve()).free / 1e9
    if need_gb > max_gb or free_gb < need_gb + 1:
        sys.exit(f"Not enough room: cache needs {need_gb:.2f} GB (limit {max_gb}), free {free_gb:.1f} GB.")
    del bb
    torch.cuda.empty_cache()

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {"dataset": dcfg["repo_id"], "dataset_revision": dcfg["revision"], "subset": "MT10 (P3-0b task indices)",
            "backbone": bcfg["name"], "backbone_revision": bcfg["revision"], "num_layers": bcfg["num_layers"],
            "prompt": "<image><image>{instruction}", "wrist": "black (zeros, same size as the main image)",
            "rows": "row i == mt10_lowdim.parquet row i; frame_index = global dataset index",
            "dtype": "float16", "code_commit": commit, "text_len_by_task": text_len,
            "full_prefix_len": int(P), "dropped_positions": wrist_pos.tolist(),  # the black wrist image's tokens
            "prefix_keep_positions": keep.tolist()}  # stored prefix token j = full prefix position keep[j]
    arrays = cache.create(out_dir, n_frames, len(keep), n_text, dim, meta)
    for x in arrays.values():
        x.flush()
    del arrays

    t1 = time.time()
    codes = run_parallel([(f"shard{k}", k, ["scripts.p3_1_cache", "--shard", str(k)]) for k in range(pcfg["shards"])])
    build_min = (time.time() - t1) / 60
    check("every shard exited 0", not any(codes.values()), str(codes))

    # checks on the cache as read back from disk
    _, c = cache.open_cache(out_dir)
    check("every row written, row i holds the frame of low-dim row i", np.array_equal(c["frame_index"], dataset_index))
    expected = np.array([text_len[int(k)] for k in task_index])
    check("text mask length == instruction token count of the row's task (all rows)",
          np.array_equal(c["text_mask"].sum(1), expected))
    finite = all(np.isfinite(c[k][s:s + 2048]).all() for k in ["prefix", "text"] for s in range(0, n_frames, 2048))
    check("no NaN/Inf anywhere in the cache", finite)

    # cached == online (M2 rule: fp16 cos >= 0.9999; exact math in fp32 <= 1e-4)
    bb = Backbone(bcfg["name"], bcfg["revision"], bcfg["num_layers"])
    rng = np.random.default_rng(load_config("configs/base.yaml")["seed"])
    rows = np.sort(rng.choice(n_frames, N_CHECK, replace=False))
    mains = read_frames(parts, dataset_index[rows])
    wrists = [np.zeros_like(m) for m in mains]
    instr = [tasks[int(task_index[r])] for r in rows]
    pre_on, txt_on, mask_on = bb.encode(mains, wrists, instr)
    txt_on, mask_on = pad_text(txt_on, mask_on, n_text)
    pre_c = torch.from_numpy(np.array(c["prefix"][rows])).cuda()
    txt_c = torch.from_numpy(np.array(c["text"][rows])).cuda()
    mask_c = torch.from_numpy(np.array(c["text_mask"][rows])).cuda()
    check(f"cached text masks == online text masks ({N_CHECK} frames)", torch.equal(mask_c, mask_on))
    check("stored prefix tokens = full prefix minus the 64 wrist-image tokens",
          pre_c.shape[1] == len(keep) == P - 64, f"{pre_c.shape[1]} of {P}")
    pre_on = pre_on[:, torch.as_tensor(keep, device=pre_on.device)]  # compare at the kept positions
    p_abs, p_cos = compare(pre_c, pre_on)
    t_abs, t_cos = compare(txt_c, txt_on, mask_c)
    scale = pre_on.float().abs().max().item()
    check(f"fp16: cached == online full output at the kept positions, prefix tokens, min cos >= 0.9999 "
          f"({N_CHECK} frames)", p_cos >= 0.9999,
          f"max abs {p_abs:.2e} (largest |feature| {scale:.1f}), min cos {p_cos:.6f}")
    check(f"fp16: cached == online, text tokens, min cos >= 0.9999 ({N_CHECK} frames)", t_cos >= 0.9999,
          f"max abs {t_abs:.2e}, min cos {t_cos:.6f}")
    del bb
    torch.cuda.empty_cache()
    bb32 = Backbone(bcfg["name"], bcfg["revision"], bcfg["num_layers"], dtype=torch.float32)
    alone = bb32.encode(mains[:2], wrists[:2], instr[:2])
    batched = bb32.encode(mains, wrists, instr)
    a_txt, a_mask = pad_text(alone[1], alone[2], n_text)
    b_txt, b_mask = pad_text(batched[1][:2], batched[2][:2], n_text)
    b_abs = max(compare(alone[0], batched[0][:2])[0], compare(a_txt, b_txt, a_mask & b_mask)[0])
    check("fp32: same frames alone vs inside the 10-frame batch, max abs <= 1e-4 (2 frames)", b_abs <= 1e-4,
          f"max abs {b_abs:.2e}")

    # report
    on_disk = sum(p.stat().st_size for p in out_dir.glob("*.npy")) / 1e9
    L = ["# P3-1: MT10 feature cache", "",
         "Generated on Kaggle by `python -m scripts.p3_1_cache` (inputs from the CPU run `vla-p3-1-data`, attached; "
         "backbone loaded offline). Every number is measured in this run.", "", "## Checks", "",
         "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {n} | {'PASS' if ok else '**FAIL**'} | {d} |" for n, ok, d in checks]
    L += ["", "## Cache", "", "| Item | Value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in [
        ("Location in the version output", f"`/kaggle/working/{out_dir}/`"),
        ("Rows (frames)", n_frames), ("Prefix tokens stored / full", f"{len(keep)} / {P}"),
        ("Text tokens (padded)", n_text), ("Dim", dim),
        ("Wrist image", f"{meta['wrist']}; its 64 tokens computed, not stored (positions {wrist_pos[0]}-{wrist_pos[-1]})"), ("Size on disk", f"{on_disk:.2f} GB"), ("Code commit", f"`{commit[:12]}`"),
        ("Build minutes (both shards)", f"{build_min:.1f}"), ("Frames per second", f"{n_frames / (build_min * 60):.1f}"),
        ("Shards (one per GPU) / DataLoader workers each", f"{pcfg['shards']} / {max(1, os.cpu_count() // pcfg['shards'])}"),
        ("GPU", f"{torch.cuda.get_device_name(0)} x {torch.cuda.device_count()}")]]
    L += ["", f"Text tokens per task: {text_len}", ""]
    REPORT.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    failed = [n for n, ok, _ in checks if not ok]
    print(f"Checks: {len(checks) - len(failed)}/{len(checks)} PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
