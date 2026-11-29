"""P3-0c, Kaggle GPU session: reference sanity eval + static-background check. Rules: results/p3_0c.md (written
before the run) and configs/metaworld.yaml `p3_0c`.

Needs the output of the CPU run scripts/p3_0c_data.py attached (kaggle_run.py --kernel-source); downloads nothing:
lerobot-eval runs with HF_HUB_OFFLINE=1 on the unpacked hub cache.
Appends its results to results/p3_0c.md below the marker line; the rules above it are kept as they are.
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from minivla.config import load_config
from minivla.stats import wilson
from minivla.train import find_input
from scripts.data_report import fmt, git_commit, table

CONFIG = Path("configs/metaworld.yaml")
SPLIT = Path("results/p3_mt10_split_stats.json")
REPORT = Path("results/p3_0c.md")
FIGURE = Path("results/p3_0c_static.png")
MARKER = "<!-- Everything below is written by"
EVAL_DIR = Path("outputs/p3_0c/eval")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def static_check(ccfg, mt10):
    """Env renders vs the dataset on pixels static in both. Returns (ok, rows of (item, value))."""
    from lerobot.sim.integrations.metaworld import MetaworldEnv
    d = np.load(find_input("p3_0c_data/static_data.npz"))
    d_med, d_static = d["median"], d["static"]
    renders = []
    for name in mt10:
        env = MetaworldEnv(task=name, obs_type="pixels_agent_pos")
        renders += [env.reset(seed=s)[0]["pixels"] for s in range(ccfg["render_seeds"])]
        env.close()
    e = np.stack(renders)
    e_static = (e.max(0).astype(np.int16) - e.min(0)).max(-1) <= ccfg["static_range_max"]
    e_med = np.median(e, axis=0).round().astype(np.uint8)
    mask = d_static & e_static
    diff = np.abs(e_med.astype(np.int16) - d_med.astype(np.int16))  # [H, W, 3]
    frac = float(mask.mean())
    mean_abs = float(diff[mask].mean()) if mask.any() else float("inf")
    ok = frac >= ccfg["static_min_fraction"] and mean_abs <= ccfg["static_mean_abs_max"]

    # information: best whole-pixel shift of the env median (a camera offset shows as a non-zero best shift)
    inner = mask.copy()
    inner[:3], inner[-3:], inner[:, :3], inner[:, -3:] = False, False, False, False
    shifts = {(dy, dx): float(np.abs(np.roll(e_med, (dy, dx), (0, 1)).astype(np.int16) - d_med)[inner].mean())
              for dy in range(-3, 4) for dx in range(-3, 4)} if inner.any() else {(0, 0): float("inf")}
    best = min(shifts, key=lambda d: (shifts[d], abs(d[0]) + abs(d[1])))  # ties -> the smallest shift

    m3 = np.repeat(mask[..., None], 3, -1)
    side = np.concatenate([d_med, e_med, (m3 * 255).astype(np.uint8),
                           np.clip(diff * 10 * m3, 0, 255).astype(np.uint8)], axis=1)
    Image.fromarray(side).resize((side.shape[1] // 2, side.shape[0] // 2)).save(FIGURE)
    rows = [["Frames (dataset / env)", f"{len(d['frame_index'])} / {len(e)}"],
            ["Static share: dataset / env / both", f"{d_static.mean():.4f} / {e_static.mean():.4f} / {frac:.4f}"],
            ["Mean abs diff on static pixels (0-255)", fmt(mean_abs, 3)],
            ["Max abs diff on static pixels", int(diff[mask].max()) if mask.any() else "–"],
            ["Share of static pixels identical in all channels", fmt(float((diff.max(-1) == 0)[mask].mean()), 4) if mask.any() else "–"],
            ["Best shift (dy, dx) of the env median, mean abs diff there / at (0, 0)",
             f"{best}, {fmt(shifts[best], 3)} / {fmt(shifts.get((0, 0), float('nan')), 3)}"]]
    return ok, rows


def reference_eval(ccfg, rcfg, mt10):
    """lerobot-eval of the reference policy on MT10, offline. Returns (returncode, eval_info or None, seconds)."""
    with tarfile.open(find_input("p3_0c_data/hf_cache.tar")) as tar:
        tar.extractall("/tmp")  # -> /tmp/hf_cache
    env = dict(os.environ, HF_HUB_CACHE="/tmp/hf_cache", HF_HUB_OFFLINE="1")
    shutil.rmtree(EVAL_DIR, ignore_errors=True)  # only our own previous output
    exe = shutil.which("lerobot-eval", path=f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    cmd = [exe,
           f"--policy.path={rcfg['repo_id']}",
           f"--policy.pretrained_revision={rcfg['revision']}",
           "--policy.device=cuda",
           "--rename_map=" + json.dumps({"observation.image": "observation.images.camera1"}),  # as in its train_config
           "--env.type=metaworld",
           "--env.task=" + ",".join(mt10),
           "--eval.batch_size=1",
           f"--eval.n_episodes={ccfg['n_episodes']}",
           f"--seed={ccfg['seed']}",
           f"--output_dir={EVAL_DIR}"]
    log(" ".join(cmd))
    t0 = time.time()
    rc = subprocess.run(cmd, env=env, input="N\n", text=True).returncode
    info_path = EVAL_DIR / "eval_info.json"
    return rc, json.loads(info_path.read_text()) if info_path.exists() else None, time.time() - t0


def main():
    cfg = load_config(CONFIG)
    ccfg, rcfg = cfg["p3_0c"], cfg["reference_policy"]
    if os.environ.get("MUJOCO_GL") != "egl":
        sys.exit("p3_0c_check needs a GPU session (MuJoCo renders with EGL).")
    head = REPORT.read_text()
    if MARKER not in head:
        sys.exit(f"{REPORT} has no marker line: the rules must be written before the run")
    head = head[:head.index(MARKER)]
    mt10 = sorted(json.loads(SPLIT.read_text())["mt10"])

    log("static-background check")
    static_ok, static_rows = static_check(ccfg, mt10)
    log(f"static check {'PASS' if static_ok else 'FAIL'}")

    log("reference eval")
    rc, info, secs = reference_eval(ccfg, rcfg, mt10)
    L = []
    if info is None:
        ref_ok, k, n, note = False, 0, 0, f"lerobot-eval exit code {rc}, no eval_info.json"
    else:
        k, n = int(info["overall"]["n_success"]), int(info["overall"]["n_episodes"])
        ref_ok = rc == 0 and n == 10 * ccfg["n_episodes"] and k >= ccfg["pass_min_successes"]
        note = "higher than expected" if k > ccfg["expected_max_successes"] else ""
    lo, hi = wilson(k, n) if n else (float("nan"), float("nan"))

    L += [MARKER + " `python -m scripts.p3_0c_check`; the rules above are not changed by the run. -->", "",
          "## Results", ""]
    L += table(["Item", "Value"], [["Code commit", f"`{git_commit()}`"],
                                   ["Inputs", "CPU run `vla-p3-0c-data` output (`p3_0c_data/`), attached"],
                                   ["lerobot-eval exit code / wall time", f"{rc} / {secs / 60:.1f} min"]])
    L += ["", "| Check | Result | Detail |", "|---|---|---|",
          f"| Reference sanity eval: >= {ccfg['pass_min_successes']}/30 successes | {'PASS' if ref_ok else '**FAIL**'} | "
          f"{k}/{n} = {100 * k / n if n else float('nan'):.1f} % (Wilson 95 % CI {100 * lo:.1f}–{100 * hi:.1f}); "
          f"reference {ccfg['reference_pct']} %{'; ' + note if note else ''} |",
          f"| Static-background check | {'PASS' if static_ok else '**FAIL**'} | see below |", ""]
    if info is not None:
        L += ["### Reference eval per task", ""]
        L += table(["Task group", "Task id", "Successes", "Seeds"],
                   [[t["task_group"], t["task_id"], f"{t['n_success']}/{t['n_episodes']}",
                     ", ".join(str(e.get("seed")) for e in info.get("per_episode", [])
                               if e.get("task_group") == t["task_group"] and e.get("task_id") == t["task_id"]) or "–"]
                    for t in info.get("per_task", [])])
        L += ["", f"Overall from `eval_info.json`: {fmt(info['overall'].get('pc_success'), 1)} % success, "
                  f"{fmt(info['overall'].get('eval_ep_s'), 1)} s per episode.", ""]
    L += ["### Static-background check", ""]
    L += table(["Item", "Value"], static_rows)
    L += ["", f"`{FIGURE}`: dataset median | env median | static mask | 10 x abs diff on static pixels (half size).", ""]

    REPORT.write_text(head + "\n".join(L))
    print(head + "\n".join(L))
    print(f"Checks: reference {'PASS' if ref_ok else 'FAIL'}, static {'PASS' if static_ok else 'FAIL'}")
    sys.exit(0 if ref_ok and static_ok else 1)


if __name__ == "__main__":
    main()
