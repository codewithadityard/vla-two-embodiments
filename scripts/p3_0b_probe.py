"""P3-0b (Kaggle, GPU T4): Meta-World simulator checks before any cache or training. Same role as R1
(scripts/m2_probe.py) for LIBERO. Writes results/p3_0b_probe.md and results/p3_mt10_split_stats.json.

Run from the repo root:  python -m scripts.p3_0b_probe
Exits with code 1 if any check fails (both files are still written).

Uses LeRobot's own eval wrapper (lerobot.sim.integrations.metaworld.MetaworldEnv, pinned commit), so the images,
state and actions checked here are the ones our eval will see. Checks (pass rules in configs/metaworld.yaml, p3_0b):
  (d) MT10 = metaworld's MT10_V3; env name -> dataset task by exact instruction text (LeRobot's TASK_DESCRIPTIONS).
  (a) env action bounds; does the env clip? (same reset, step with 1 vs. 10 per axis). If it clips x/y/z, dataset
      actions are clipped to the env bounds for the normalization stats and the training targets.
  (c) state: wrapper agent_pos == raw obs[:4]; dataset state == observation.environment_state[:, :4].
  (b) images: find the reset seed whose 39-D env state equals each episode's frame 0, render that scene through the
      wrapper and compare it with the dataset PNG (orientation and view). A replay of the episode is reported.
Also: the MT10 split with never-successful demos excluded, train stats, one scripted-expert rollout per task (time),
max episode steps, MuJoCo version, the reference policy's n_action_steps.
"""
import importlib.metadata as md
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from minivla import data
from minivla.config import load_config
from scripts.data_report import fmt, git_commit, table
from scripts.data_report_mw import flat

CONFIG = Path("configs/metaworld.yaml")
REPORT = Path("results/p3_0b_probe.md")
STATS = Path("results/p3_mt10_split_stats.json")
OUT = Path("outputs/p3_0b")  # side-by-side images (not committed)
LOWDIM_COLS = data.SCALAR_COLS + list(data.VECTOR_COLS) + ["next.success", "observation.environment_state"]
IMG_KEY = "observation.image"


# ---------- data: read only the files that hold the episodes we need ----------

def read_rows(repo, rev, meta_eps, episodes, columns, keep_index=None):
    """Rows of `episodes` (only `columns`; optionally only global indices in keep_index)."""
    fs, _ = data._hub_data_files(repo, rev)
    sel = meta_eps[meta_eps["episode_index"].isin(episodes)]
    parts = []
    for (chunk, file), _ in sel.groupby(["data/chunk_index", "data/file_index"]):
        t = data._read_remote(fs, f"datasets/{repo}@{rev}/data/chunk-{chunk:03d}/file-{file:03d}.parquet", columns)
        mask = pc.is_in(t["episode_index"], pa.array(episodes))
        if keep_index is not None:
            mask = pc.and_(mask, pc.is_in(t["index"], pa.array(keep_index)))
        parts.append(t.filter(mask))
    return pa.concat_tables(parts)


def decode(cell):
    return np.array(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))


def gray_corr(a, b):
    return float(np.corrcoef(a.astype(np.float64).mean(-1).ravel(), b.astype(np.float64).mean(-1).ravel())[0, 1])


# ---------- env (LeRobot's eval wrapper) ----------

def make_env(name):
    from lerobot.sim.integrations.metaworld import MetaworldEnv
    return MetaworldEnv(task=name, obs_type="pixels_agent_pos")


def reset_raw(w, seed):
    """39-D env state after w.reset(seed=seed), without rendering: the same two calls MetaworldEnv.reset makes."""
    w._ensure_env()
    w._env.seed(seed)
    raw, _ = w._env.reset(seed=seed)
    return raw


def main():
    cfg = load_config(CONFIG)
    dcfg, pcfg, rcfg, scfg = cfg["data"], cfg["p3_0b"], cfg["reference_policy"], cfg["split"]
    if os.environ.get("MUJOCO_GL") != "egl":
        sys.exit("p3_0b_probe needs a GPU session (MuJoCo renders with EGL).")
    repo, rev, meta = dcfg["repo_id"], dcfg["revision"], dcfg["meta_dir"]
    OUT.mkdir(parents=True, exist_ok=True)
    checks, L = [], []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # --- versions and the reference policy's settings ---
    from huggingface_hub import hf_hub_download
    versions = {p: md.version(p) for p in ["lerobot", "metaworld", "mujoco", "gymnasium"]}
    check("MuJoCo 3.8.1 (as in all Project 1 runs)", versions["mujoco"] == "3.8.1", versions["mujoco"])
    ref = {n: json.loads(Path(hf_hub_download(rcfg["repo_id"], n, revision=rcfg["revision"])).read_text())
           for n in ["config.json", "train_config.json"]}
    nas = ref["config.json"]["n_action_steps"]
    check("smolvla_metaworld n_action_steps at the pinned revision == configs/metaworld.yaml", nas == rcfg["n_action_steps"],
          f"{nas} vs {rcfg['n_action_steps']}")

    # --- (d) MT10 mapping by instruction text ---
    from metaworld.env_dict import MT10_V3
    from lerobot.sim.integrations.metaworld import TASK_DESCRIPTIONS
    if not Path(meta, "meta/info.json").exists():
        data.fetch_meta(repo, rev, meta)
    tasks = data.load_tasks(meta)
    meta_eps = pa.concat_tables([pq.read_table(p) for p in sorted(Path(meta, "meta/episodes").glob("*/*.parquet"))]).to_pandas()
    text_to_task = {text: t for t, text in tasks.items()}
    check("dataset instructions are unique", len(text_to_task) == len(tasks), f"{len(text_to_task)} / {len(tasks)}")
    mt10 = sorted(MT10_V3)
    task_of = {name: text_to_task.get(TASK_DESCRIPTIONS.get(name)) for name in mt10}
    check("MT10_V3 has 10 env names, each matching one dataset instruction exactly",
          len(mt10) == 10 and None not in task_of.values() and len(set(task_of.values())) == 10,
          f"unmatched: {[n for n, t in task_of.items() if t is None]}")
    envs = {name: make_env(name) for name in mt10}
    check("eval wrapper task_description == dataset instruction (all MT10)",
          all(envs[n].task_description == tasks.get(task_of[n]) for n in mt10))
    mt10_texts = {tasks[t]: n for n, t in task_of.items() if t is not None}
    ep_text = meta_eps["tasks"].map(lambda t: t[0])
    episodes = sorted(meta_eps["episode_index"][ep_text.isin(mt10_texts)].astype(int).tolist())
    log(f"MT10 mapping done; reading non-image columns of {len(episodes)} episodes")

    # --- MT10 rows (non-image columns) ---
    if not Path(pcfg["lowdim_path"]).exists():
        Path(pcfg["lowdim_path"]).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(read_rows(repo, rev, meta_eps, episodes, LOWDIM_COLS), pcfg["lowdim_path"])
    tab = pq.read_table(pcfg["lowdim_path"])
    frames = data.table_to_frames(tab)
    order = np.argsort(tab.column("index").to_numpy(), kind="stable")
    succ = flat(tab.column("next.success"))[order].astype(bool)
    env_state = data._vector(tab.column("observation.environment_state"))[order]
    ep_task = data.episode_tasks(frames)
    lengths = {e: int(n) for e, n in zip(*np.unique(frames["episode_index"], return_counts=True))}
    meta_len = dict(zip(meta_eps["episode_index"], meta_eps["length"]))
    check("MT10 rows read == meta/episodes (episodes and lengths)",
          sorted(ep_task) == episodes and all(lengths[e] == meta_len[e] for e in episodes), f"{len(ep_task)} episodes")
    check("task_index of every MT10 episode == the text mapping",
          all(ep_task[e] == text_to_task[ep_text[meta_eps["episode_index"] == e].iloc[0]] for e in episodes))
    log("MT10 rows read")

    # --- (c) state meaning ---
    st_vs_env = float(np.abs(frames["state"] - env_state[:, :4]).max())
    check("dataset state == observation.environment_state[:, :4] (all MT10 frames, max abs <= 1e-6)", st_vs_env <= 1e-6,
          f"max abs {st_vs_env:.2e}")
    w0 = envs[mt10[0]]
    obs0, _ = w0.reset(seed=pcfg["seed"])
    raw0 = reset_raw(w0, pcfg["seed"])
    check("wrapper agent_pos == raw env obs[:4] after the same reset", np.abs(obs0["agent_pos"] - raw0[:4]).max() <= 1e-12)

    # --- (a) action bounds and clipping ---
    lo, hi = w0.action_space.low, w0.action_space.high
    lo_env, hi_env = w0._env.action_space.low, w0._env.action_space.high
    clip_rows, xyz_clips = [], True
    for axis in range(4):
        for sign in [1, -1]:
            a = np.zeros(4, np.float32)
            a[axis] = sign
            base = reset_raw(w0, pcfg["seed"])
            one = w0._env.step(a)[0]
            reset_raw(w0, pcfg["seed"])
            ten = w0._env.step(10 * a)[0]
            same = float(np.abs(one[:4] - ten[:4]).max())
            moved = float(np.abs(one[:4] - base[:4]).max())
            if axis < 3:
                xyz_clips &= same <= 1e-12 and moved > 0
            clip_rows.append([["x", "y", "z", "gripper"][axis], f"{sign:+d}", f"{moved:.2e}", f"{same:.2e}"])
    clip = bool(xyz_clips and np.array_equal(lo, lo_env) and np.array_equal(hi, hi_env))
    act = frames["action"]
    outside = [float(np.mean((act[:, i] < lo[i]) | (act[:, i] > hi[i]))) for i in range(4)]
    act_used = np.clip(act, lo, hi) if clip else act
    log(f"clip test done: env clips x/y/z = {xyz_clips}")

    # --- (b) seed search: which reset seed gives each episode's frame-0 env state ---
    first = frames["frame_index"] == 0
    f0_state = {int(e): s for e, s in zip(frames["episode_index"][first], env_state[first])}
    match, search_rows, repro_ok = {}, [], True
    for name in mt10:
        w, t = envs[name], task_of[name]
        R = np.stack([reset_raw(w, s) for s in range(pcfg["seed_search"])])
        repro_ok &= np.array_equal(reset_raw(w, 0), R[0])
        eps = [e for e in episodes if ep_task[e] == t]
        for e in eps:
            d = np.abs(R - f0_state[e]).max(1)
            if d.min() <= pcfg["match_tol"]:
                match[e] = int(d.argmin())
        m = [e for e in eps if e in match]
        search_rows.append([name, t, f"{len(m)}/{len(eps)}",
                            f"{min(match[e] for e in m)}–{max(match[e] for e in m)}" if m else "–"])
        log(f"seed search {name}: {len(m)}/{len(eps)} matched")
    check("reset(seed) is reproducible (seed 0 again after 0..N-1)", repro_ok)
    check(f"every MT10 task has an episode whose frame-0 env state matches a reset seed in 0..{pcfg['seed_search'] - 1}",
          all(r[2].split("/")[0] != "0" for r in search_rows), f"tol {pcfg['match_tol']}")

    # --- (b) images: env render vs dataset, frame 0 (exact scene where a seed matched) and replay ---
    pick = {}
    for name in mt10:
        eps = [e for e in episodes if ep_task[e] == task_of[name]]
        m = [e for e in eps if e in match]
        pick[name] = (m[0], match[m[0]], True) if m else (eps[0], pcfg["seed"], False)
    start = {int(e): int(i) for e, i in zip(frames["episode_index"][first], frames["index"][first])}
    keep = [start[e] + k for e, _, _ in pick.values() for k in (0, lengths[e] - 1)]
    if not Path(pcfg["images_path"]).exists():
        pq.write_table(read_rows(repo, rev, meta_eps, [e for e, _, _ in pick.values()], ["index", "episode_index", IMG_KEY],
                                 keep_index=keep), pcfg["images_path"])
    img_tab = pq.read_table(pcfg["images_path"])
    imgs = {int(i): decode(c) for i, c in zip(img_tab.column("index").to_pylist(), img_tab.column(IMG_KEY).to_pylist())}
    row_of = {int(i): k for k, i in enumerate(frames["index"])}
    img_rows, img_ok, replay_rows = [], True, []
    for name in mt10:
        e, seed, exact = pick[name]
        w = envs[name]
        obs, _ = w.reset(seed=seed)
        env_img, d_img = obs["pixels"], imgs[start[e]]
        same_shape = env_img.shape == d_img.shape
        corr = [gray_corr(env_img, d_img), gray_corr(env_img[::-1], d_img), gray_corr(env_img[:, ::-1], d_img),
                gray_corr(env_img[::-1, ::-1], d_img)] if same_shape else [float("nan")] * 4
        diff = np.abs(env_img.astype(np.int16) - d_img.astype(np.int16)) if same_shape else None
        mean_abs = float(diff.mean()) if same_shape else float("inf")
        ok = exact and same_shape and corr[0] > max(corr[1:]) and mean_abs <= pcfg["image_mean_abs_max"]
        img_ok &= ok
        if same_shape:
            side = np.concatenate([env_img, d_img, np.clip(diff * 10, 0, 255).astype(np.uint8)], axis=1)
            Image.fromarray(side).resize((side.shape[1] // 2, side.shape[0] // 2)).save(OUT / f"{name}_env_data_diffx10.png")
        img_rows.append([name, e, seed, "yes" if exact else "no", f"{env_img.shape} / {d_img.shape}",
                         *(fmt(c) for c in corr), fmt(mean_abs, 3), int(diff.max()) if same_shape else "–",
                         fmt(float(np.mean(diff.max(-1) == 0)), 4) if same_shape else "–", "PASS" if ok else "**FAIL**"])

        # replay the episode's actions (info): states after each step vs the dataset; clipped vs raw actions
        rows = [row_of[start[e] + k] for k in range(lengths[e])]
        traj = {}
        for kind, acts in [("raw", act[rows]), ("clipped", np.clip(act[rows], lo, hi))]:
            w.reset(seed=seed)
            states, info = [], {}
            for k, a in enumerate(acts):
                ob, _, _, _, info = w.step(a.astype(np.float32))
                states.append(ob["agent_pos"])
                if kind == "raw" and k == len(acts) - 2:
                    last_img = ob["pixels"]
            traj[kind] = (np.array(states), bool(info.get("is_success")))
        st_err = float(np.abs(traj["raw"][0][:-1] - frames["state"][rows[1:]]).max()) if len(rows) > 1 else 0.0
        last_diff = float(np.abs(last_img.astype(np.int16) - imgs[start[e] + lengths[e] - 1].astype(np.int16)).mean()) \
            if len(rows) > 1 else float("nan")
        replay_rows.append([name, e, lengths[e], f"{st_err:.2e}", fmt(last_diff, 3),
                            f"{traj['raw'][1]} / {bool(succ[rows[-1]])}",
                            f"{float(np.abs(traj['raw'][0] - traj['clipped'][0]).max()):.2e}"])
    check("env render (eval wrapper) == dataset frame 0 for every MT10 task: exact scene (seed match), same shape, "
          f"unflipped orientation correlates best, mean abs pixel diff <= {pcfg['image_mean_abs_max']}", img_ok)
    log("image checks and replays done")

    # --- scripted-expert rollout per task (eval-path cost: step + render every step) ---
    roll_rows = []
    for name in mt10:
        w = envs[name]
        raw = reset_raw(w, pcfg["seed"])
        t0, steps, success = time.time(), 0, False
        while steps < w._max_episode_steps and not success:
            raw, _, _, _, info = w._env.step(w.expert_policy.get_action(raw))
            w.render()
            steps += 1
            success = bool(info.get("success", 0))
        roll_rows.append([name, steps, success, fmt(time.time() - t0, 2), fmt((time.time() - t0) / steps * 1000, 2)])
    log("expert rollouts done")

    # --- MT10 split (never-successful demos excluded) and train stats ---
    succ_any = {e: bool(succ[frames["episode_index"] == e].any()) for e in episodes}
    excluded = sorted(e for e in episodes if not succ_any[e])
    kept = {e: t for e, t in ep_task.items() if succ_any[e]}
    train, val = data.split_episodes(kept, scfg["split_seed"], scfg["val_fraction"])
    stats = data.train_stats({"episode_index": frames["episode_index"], "state": frames["state"], "action": act_used}, train)
    STATS.write_text(json.dumps({
        "mt10": {n: task_of[n] for n in mt10}, "excluded_never_successful": excluded,
        "excluded_per_task": {n: sum(ep_task[e] == task_of[n] for e in excluded) for n in mt10},
        "actions_clipped_to_env_bounds": clip, "action_low": lo.tolist(), "action_high": hi.tolist(),
        "split_seed": scfg["split_seed"], "val_fraction": scfg["val_fraction"], "train": train, "val": val,
        "val_hash": data.split_hash(val), "stats": stats}, indent=1))
    check("split: train/val disjoint, cover all kept MT10 episodes, every task in val",
          not set(train) & set(val) and set(train) | set(val) == set(kept) and {kept[e] for e in val} == set(kept.values()))

    # --- report ---
    L = ["# P3-0b: Meta-World simulator checks (Kaggle T4)", "",
         "Generated by `python -m scripts.p3_0b_probe`. Every number is computed in the run; the env is LeRobot's eval "
         "wrapper `MetaworldEnv` (camera corner2, LeRobot's camera position and flip), so images, state and actions are "
         "the ones our eval will see.", "", "## Source", ""]
    L += table(["Item", "Value"], [["Versions", ", ".join(f"{k} {v}" for k, v in versions.items())],
                                   ["Code commit", f"`{git_commit()}`"], ["Config", f"`{CONFIG}`"],
                                   ["Dataset", f"`{repo}` @ `{rev}`"]])
    L += ["", "## Checks", ""]
    L += table(["Check", "Result", "Detail"], [[c, "PASS" if ok else "**FAIL**", d] for c, ok, d in checks])
    L += ["", "## (d) MT10 tasks", ""]
    L += table(["Env name", "Task index", "Instruction", "Episodes", "Never successful (excluded)", "Train / val"],
               [[n, task_of[n], tasks[task_of[n]], sum(ep_task[e] == task_of[n] for e in episodes),
                 sum(ep_task[e] == task_of[n] for e in excluded),
                 f"{sum(kept[e] == task_of[n] for e in train)} / {sum(kept[e] == task_of[n] for e in val)}"] for n in mt10])
    L += ["", "## (a) Actions", ""]
    L += table(["Item", "Value"], [
        ["Wrapper action_space", f"low {lo.tolist()}, high {hi.tolist()}"],
        ["metaworld env action_space", f"low {lo_env.tolist()}, high {hi_env.tolist()}"],
        ["env clips x/y/z (step with 1 and 10 give the same next state)", xyz_clips],
        ["Share of MT10 dataset action values outside the bounds (x, y, z, gripper)", ", ".join(fmt(o) for o in outside)],
        ["Rule applied: actions clipped to the env bounds for the stats and the training targets", clip]])
    L += ["", f"Clip test from reset seed {pcfg['seed']} ({mt10[0]}): one step per axis and sign.", ""]
    L += table(["Axis", "Sign", "max abs change of obs[:4] after action 1", "max abs diff, action 10 vs 1"], clip_rows)
    L += ["", "## (c) State", "",
          f"Dataset `observation.state` vs `observation.environment_state[:, :4]` over all MT10 frames: max abs {st_vs_env:.2e}. "
          "LeRobot's wrapper returns `agent_pos = raw_obs[:4]`; its `conventions()` names these eef.x, eef.y, eef.z, "
          "gripper.opening."]
    L += ["", "## (b) Seed search (frame-0 env state)", ""]
    L += table(["Env name", "Task index", "Episodes matched", "Matched seeds (min–max)"], search_rows)
    L += ["", "## (b) Images: eval-wrapper render vs dataset frame 0", "",
          "Correlations are grayscale Pearson correlations of the env image, as is and flipped, with the dataset image. "
          "Side-by-side images (env | dataset | 10 x abs diff) are in `outputs/p3_0b/` (not committed).", ""]
    L += table(["Env name", "Episode", "Seed", "Exact scene", "Shape env / data", "corr as is", "corr flip rows",
                "corr flip cols", "corr flip both", "Mean abs diff", "Max abs diff", "Identical pixels", "Result"], img_rows)
    L += ["", "## (b) Replay of that episode (information, not a check)", ""]
    L += table(["Env name", "Episode", "Frames", "Max abs state error (all steps)", "Mean abs pixel diff, last frame",
                "Success env / dataset", "Max abs state diff, raw vs clipped actions"], replay_rows)
    L += ["", "## Scripted-expert rollout (eval cost)", "",
          f"LeRobot's per-task expert policy from reset seed {pcfg['seed']}, step + render every step, up to "
          f"`_max_episode_steps` = {w0._max_episode_steps}; smolvla_metaworld train_config env.episode_length = "
          f"{ref['train_config.json'].get('env', {}).get('episode_length')}.", ""]
    L += table(["Env name", "Steps", "Success", "Seconds", "ms per step"], roll_rows)
    L += ["", "## Split and stats", "",
          f"Never-successful demos excluded before the split: {len(excluded)} episodes. Split as for LIBERO (seed "
          f"{scfg['split_seed']}, val {scfg['val_fraction']} per task): {len(train)} train / {len(val)} val episodes, "
          f"val hash `{data.split_hash(val)}`. Stats (actions {'clipped' if clip else 'not clipped'}) are in `{STATS}`."]

    REPORT.write_text("\n".join(L) + "\n")
    failed = [c for c, ok, _ in checks if not ok]
    print("\n".join(L))
    print(f"Wrote {REPORT} and {STATS}. Checks: {len(checks) - len(failed)}/{len(checks)} PASS.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
