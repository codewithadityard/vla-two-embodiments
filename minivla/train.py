"""Train the action expert on cached backbone features (Kaggle, GPU). Used by scripts/train_eval.py and m34_checks.py."""
import csv
import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from minivla import cache, data
from minivla.expert import ActionExpert, JointExpert
from minivla.heads import FlowMatchingHead, RegressionHead, masked_mean


def setup_determinism():
    """Same seed -> same result on the same GPU. Call before any CUDA work.
    MINIVLA_GPU (set by minivla/parallel.py) picks the GPU this process uses."""
    if os.environ.get("MINIVLA_GPU") is not None:
        torch.cuda.set_device(int(os.environ["MINIVLA_GPU"]))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)  # warn (in the log) instead of crashing a long run
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)  # the math attention kernel is deterministic
    torch.backends.cuda.enable_mem_efficient_sdp(False)


def find_input(pattern):
    """First file under /kaggle/input matching a glob pattern (attached Kaggle datasets)."""
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"no /kaggle/input/**/{pattern}: is the dataset attached?")
    return hits[0]


def find_cache(revision):
    """Folder of the attached feature cache built from this dataset revision. The joint runs attach the LIBERO and
    the MT10 cache, so "the first prefix.npy" is not enough."""
    dirs = [Path(p).parent for p in sorted(glob.glob("/kaggle/input/**/prefix.npy", recursive=True))
            if json.loads((Path(p).parent / "meta.json").read_text()).get("dataset_revision") == revision]
    if len(dirs) != 1:
        raise FileNotFoundError(f"{len(dirs)} attached caches for dataset revision {revision}, need exactly 1")
    return dirs[0]


def check_cache_meta(meta, cfg):
    """The cache must come from the pinned dataset, backbone and layer count."""
    want = {"dataset_revision": cfg["data"]["revision"], "backbone_revision": cfg["backbone"]["revision"],
            "num_layers": cfg["backbone"]["num_layers"]}
    bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    if bad:
        raise ValueError(f"cache does not match config: {bad}")


def meminfo_gb(key):
    """A /proc/meminfo field in GB (e.g. "Cached" = OS page cache, "MemTotal")."""
    for line in open("/proc/meminfo"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1e6
    return float("nan")


def warm_page_cache(paths, block=64 << 20):
    """Read files once, sequentially, so the OS keeps them in RAM (page cache).
    Every process that memory-maps them afterwards (two runs at once included) shares that one copy;
    without this, the first random reads of a memmap go to disk (13.5 s/step in the first M3+M4 run)."""
    for p in paths:
        with open(p, "rb", buffering=0) as f:
            while f.read(block):
                pass


class CachedData:
    """Cached features (memory-mapped) + normalized state/action chunks.

    warm=True (LIBERO runs): read the files once so the OS page cache holds them before training.
    warm=False (P3, decided 2026-11-29 for joint-training memory): no warm-up; each batch reads its rows from the
    memmap, and the OS keeps in the page cache whatever RAM allows."""

    def __init__(self, cache_dir, frames, stats, use_language, chunk, device, warm=True):
        self.meta, c = cache.open_cache(cache_dir)
        self.use_language, self.device, self.warm = use_language, device, warm
        files = [Path(cache_dir) / "prefix.npy"] + ([Path(cache_dir) / "text.npy"] if use_language else [])
        self.files = files
        self.need_gb = sum(f.stat().st_size for f in files) / 1e9
        t = time.time()
        if warm:
            warm_page_cache(files)
        self.load_min = (time.time() - t) / 60
        self.ram_gb, self.page_cache_gb = meminfo_gb("MemTotal"), meminfo_gb("Cached")
        self.prefix = c["prefix"]
        self.text = c["text"] if use_language else None
        self.text_mask = np.asarray(c["text_mask"])
        self.n_prefix, self.n_text, self.dim = self.meta["n_prefix"], self.meta["n_text"], self.meta["dim"]
        self.state = data.normalize(frames["state"], stats["state"]).astype(np.float32)
        self.actions = data.normalize(frames["action"], stats["action"]).astype(np.float32)
        self.chunk_idx, self.pad = data.chunk_indices(frames, chunk)
        print(f"cache: {self.need_gb:.1f} GB, {'warmed in %.1f min' % self.load_min if warm else 'not warmed'}; "
              f"page cache {self.page_cache_gb:.1f} GB of {self.ram_gb:.1f} GB RAM", flush=True)

    def describe(self):
        if not self.warm:
            return f"cache memory-mapped ({self.need_gb:.1f} GB), not warmed: rows read from disk per batch"
        return (f"cache memory-mapped, warmed into the page cache ({self.need_gb:.1f} GB read in {self.load_min:.1f} min; "
                f"page cache {self.page_cache_gb:.1f} GB of {self.ram_gb:.1f} GB RAM after warming)")

    def sample(self, rng, rows, n):
        """n training rows drawn uniformly (with replacement) from rows."""
        return rng.choice(rows, n)

    def batch(self, rows):
        rows = np.sort(np.asarray(rows))
        b = len(rows)
        prefix = self.prefix[rows]
        if self.use_language:
            text, text_mask = self.text[rows], self.text_mask[rows]
        else:  # config B: instruction tokens masked out (equals an empty instruction, checked in M2)
            text = np.zeros((b, self.n_text, self.dim), np.float16)
            text_mask = np.zeros((b, self.n_text), bool)
        to = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(self.device, non_blocking=True)
        feats = to(np.concatenate([prefix, text], axis=1))
        mask = to(np.concatenate([np.ones((b, self.n_prefix), bool), text_mask], axis=1))
        return feats, mask, to(self.state[rows]), to(self.actions[self.chunk_idx[rows]]), to(self.pad[rows])


def make_expert_and_head(cfg, n_feat_tokens, feat_dim):
    m, flow = cfg["model"], cfg["head"] == "flow"
    size = dict(chunk=m["chunk"], d=m["d_model"], layers=m["layers"], heads=m["heads"], ffn=m["ffn"],
                dropout=m["dropout"], flow=flow)
    if "world" in cfg:  # experiment W (branch exp/world-loss): A + world-model loss
        from minivla.world import WorldExpert, WorldFlowHead, n_targets
        w, f = cfg["world"], cfg["flow"]
        if not flow or w["queries"] != n_targets(w["pool"]):
            raise ValueError("world loss needs the flow head and one query per pooled target token")
        expert = WorldExpert(feat_dim, n_feat_tokens, n_world=w["queries"], target_dim=feat_dim, **size)
        return expert, WorldFlowHead(w["lambda"], f["steps"], f["beta_a"], f["beta_b"])
    if "joint" in cfg:  # P3-3: two robots, one expert
        j = cfg["joint"]
        expert = JointExpert(feat_dim, n_feat_tokens, j["design"], j["state_dims"], j["act_dims"], **size)
    else:
        expert = ActionExpert(feat_dim, n_feat_tokens, state_dim=m.get("state_dim", 8), act_dim=m.get("act_dim", 7),
                              **size)
    head = FlowMatchingHead(cfg["flow"]["steps"], cfg["flow"]["beta_a"], cfg["flow"]["beta_b"]) if flow else RegressionHead()
    return expert, head


def lr_factor(step, warmup, total, peak, final):
    """Linear warm-up, then cosine decay from peak to final (as LeRobot's CosineDecayWithWarmup)."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return (final + (peak - final) * 0.5 * (1 + math.cos(math.pi * progress))) / peak


@torch.no_grad()
def val_l1(expert, head, d, rows, noise_seed, batch=256):
    """Masked L1 (normalized units) of predicted chunks on fixed rows; flow noise fixed by noise_seed."""
    expert.eval()
    g = torch.Generator(device=d.device).manual_seed(noise_seed)
    total, n = 0.0, 0
    for s in range(0, len(rows), batch):
        feats, mask, state, actions, pad, *joint = d.batch(rows[s:s + batch])  # joint data adds dims, emb
        dims, emb = joint or (None, None)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = head.predict(expert, feats, mask, state, generator=g, emb=emb, dims=dims)
        keep = n_kept(pad, actions, dims)
        total += masked_mean((pred - actions).abs(), pad, dims).item() * keep
        n += keep
    expert.train()
    return total / n


@torch.no_grad()
def zero_baseline_l1(d, rows, batch=256):
    """L1 of always predicting the mean chunk (0 in normalized units)."""
    total, n = 0.0, 0
    for s in range(0, len(rows), batch):
        _, _, _, actions, pad, *joint = d.batch(rows[s:s + batch])
        dims = joint[0] if joint else None
        keep = n_kept(pad, actions, dims)
        total += masked_mean(actions.abs(), pad, dims).item() * keep
        n += keep
    return total / n


def n_kept(pad, actions, dims=None):
    """Number of action values a masked mean averages over (real steps x real dims)."""
    if dims is None:
        return (~pad).sum().item() * actions.shape[-1]
    return ((~pad)[:, :, None] & dims[:, None, :]).sum().item()


def proc_status_gb(key):
    """A /proc/self/status field in GB: VmHWM = peak resident set (anonymous + file-backed pages, memmaps included),
    VmRSS / RssAnon / RssFile = current."""
    for line in open("/proc/self/status"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1e6
    return float("nan")


def train(cfg, d, train_rows, val_rows, steps, log_path, seed, log_every=250, max_minutes=None, on_log=None):
    """Train for exactly `steps` steps. Returns (expert, head, history rows).
    Experiment W (cfg["world"]): rows also hold the mean flow loss, world MSE and the val world MSE (prediction).
    sec_per_step excludes the time spent in validation. max_minutes: stop with an error if training takes longer
    (protects the GPU quota); on_log(step) is called at every log row (e.g. to sample memory)."""
    tr = cfg["train"]
    torch.manual_seed(seed)
    expert, head = make_expert_and_head(cfg, d.n_prefix + d.n_text, d.dim)
    expert = expert.to(d.device).train()
    opt = torch.optim.AdamW(expert.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]), eps=1e-8,
                            weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, tr["warmup"], steps, tr["lr"], tr["final_lr"]))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(seed)
    world = "world" in cfg
    get_batch = getattr(d, "train_batch", d.batch)  # WorldData.train_batch adds the world targets
    history, running, parts, t0, val_sec = [], [], [], time.time(), 0.0
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "train_loss", "val_l1", "lr", "sec_per_step"] +
                   (["flow_loss", "world_mse", "val_world_mse"] if world else []))
        for step in range(1, steps + 1):
            batch = get_batch(d.sample(rng, train_rows, tr["batch"]))  # joint data: half of each batch per robot
            with torch.autocast("cuda", dtype=torch.float16):
                loss = head.loss(expert, *batch)
            if world:  # (total, flow loss, world MSE)
                loss, flow_loss, world_mse = loss
                parts.append((flow_loss.item(), world_mse.item()))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(expert.parameters(), tr["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            running.append(loss.item())
            if max_minutes is not None and (time.time() - t0) / 60 > max_minutes:
                raise RuntimeError(f"training over {max_minutes} min at step {step}: stopped to protect the quota")
            if step % log_every == 0 or step == steps:
                tv = time.time()
                val_now = step % tr["val_every"] == 0 or step == steps
                v = val_l1(expert, head, d, val_rows, cfg["split"]["split_seed"]) if val_now else ""
                if world:
                    from minivla.world import val_world
                    vw = float(val_world(expert, d, val_rows, cfg["split"]["split_seed"], cfg["flow"]["beta_a"],
                                         cfg["flow"]["beta_b"])[0].mean()) if val_now else ""
                val_sec += time.time() - tv
                row = [step, float(np.mean(running)), v, sched.get_last_lr()[0], (time.time() - t0 - val_sec) / step]
                if world:
                    row += [*np.mean(parts, axis=0).tolist(), vw]
                    parts = []
                if on_log is not None:
                    on_log(step)
                w.writerow(row)
                f.flush()
                history.append(row)
                print(f"step {step}/{steps} loss {row[1]:.4f} val_l1 {v} lr {row[3]:.2e} {row[4]:.3f}s/step", flush=True)
                running = []
    return expert, head, history


def step_time(cfg, d, rows, n, seed):
    """Mean seconds per training step (data + forward + backward + update) of a throwaway expert, over n steps after
    10 warm-up steps; the same work as one step of train(). Used to compare memmap reads with a warmed cache."""
    tr = cfg["train"]
    torch.manual_seed(seed)
    expert, head = make_expert_and_head(cfg, d.n_prefix + d.n_text, d.dim)
    expert = expert.to(d.device).train()
    opt = torch.optim.AdamW(expert.parameters(), lr=tr["lr"])
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(seed)
    for i in range(n + 10):
        if i == 10:
            torch.cuda.synchronize()
            t0 = time.time()
        batch = d.batch(d.sample(rng, rows, tr["batch"]))
        with torch.autocast("cuda", dtype=torch.float16):
            loss = head.loss(expert, *batch)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    return (time.time() - t0) / n


def prepare(cfg, device="cuda", warm=True):
    """Load inputs on Kaggle: cache + lowdim table; split; train-only stats. Returns (data, train_rows, val_rows, stats).
    warm=False: memory-mapped without a warm-up (joint runs, both caches)."""
    cache_dir = find_cache(cfg["data"]["revision"])
    frames = data.load_frames(find_input("libero_goal_lowdim.parquet"))
    ep_task = data.episode_tasks(frames)
    train_eps, val_eps = data.split_episodes(ep_task, cfg["split"]["split_seed"], cfg["split"]["val_fraction"])
    stats = data.train_stats(frames, train_eps)
    args = (cache_dir, frames, stats, cfg["use_language"], cfg["model"]["chunk"], device)
    if "world" in cfg:  # experiment W: same cache and inputs + world targets
        from minivla.world import WorldData
        d = WorldData(*args, horizon=cfg["world"]["horizon"], pool=cfg["world"]["pool"], warm=warm)
    else:
        d = CachedData(*args, warm=warm)
    check_cache_meta(d.meta, cfg)
    train_rows = np.flatnonzero(np.isin(frames["episode_index"], train_eps))
    val_all = np.flatnonzero(np.isin(frames["episode_index"], val_eps))
    # same fixed val subset for every run (depends only on split_seed)
    val_rows = np.sort(np.random.default_rng(cfg["split"]["split_seed"]).choice(
        val_all, min(cfg["train"]["val_samples"], len(val_all)), replace=False))
    return d, train_rows, val_rows, stats


def prepare_mw(cfg, split_path="results/p3_mt10_split_stats.json", device="cuda"):
    """Meta-World MT10 inputs on Kaggle: MT10 cache + its low-dim table; the split and the train stats fixed in P3-0b
    (never-successful demos excluded; actions clipped to the env bounds for the stats and the training targets).
    The cache holds no wrist-image tokens (left out at build time) and is memory-mapped without a warm-up.
    Returns (data, train_rows, val_rows, stats)."""
    import json
    split = json.loads(Path(split_path).read_text())
    cache_dir = find_cache(cfg["data"]["revision"])
    frames = data.load_frames(find_input("p3_1_data/mt10_lowdim.parquet"))
    if split["actions_clipped_to_env_bounds"]:
        frames["action"] = np.clip(frames["action"], split["action_low"], split["action_high"]).astype(np.float32)
    stats = split["stats"]
    again = data.train_stats(frames, split["train"])  # the frozen stats must be what these frames give
    for name in stats:
        for k in ["mean", "std"]:
            if not np.allclose(again[name][k], stats[name][k], rtol=0, atol=1e-6):
                raise ValueError(f"{name} {k}: frames give {again[name][k]}, P3-0b split file has {stats[name][k]}")
    d = CachedData(cache_dir, frames, stats, cfg["use_language"], cfg["model"]["chunk"], device, warm=False)
    if d.n_prefix != len(d.meta["prefix_keep_positions"]):
        raise ValueError("cache prefix length != number of kept prefix positions in its meta")
    check_cache_meta(d.meta, cfg)
    train_rows = np.flatnonzero(np.isin(frames["episode_index"], split["train"]))
    val_all = np.flatnonzero(np.isin(frames["episode_index"], split["val"]))
    val_rows = np.sort(np.random.default_rng(cfg["split"]["split_seed"]).choice(
        val_all, min(cfg["train"]["val_samples"], len(val_all)), replace=False))
    return d, train_rows, val_rows, stats
