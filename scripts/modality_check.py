"""Post-hoc modality check of the LIBERO-Goal demos (docs/modality_check_plan.md). CPU, low-dim columns only.

Order: synthetic sanity cases (stop if any is wrong) -> download guard -> fetch -> real data -> report, figures.

  python -m scripts.modality_check   -> results/modality_check.md, results/modality/*.png; exit 1 on failure

The report's text below the HAND_WRITTEN marker is kept when the script is re-run.
"""
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from minivla import data  # noqa: E402
from minivla import modality as M  # noqa: E402
from minivla.config import load_config  # noqa: E402

CONFIG = "configs/modality_check.yaml"
REPORT = Path("results/modality_check.md")
FIG_DIR = Path("results/modality")
HAND_WRITTEN = "<!-- Everything below this line is hand-written and kept when the script is re-run. -->"
LOWDIM_COLS = {"index", "episode_index", "frame_index", "task_index", "timestamp", "observation.state", "action"}
ACTION_DIMS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
SYNTHETIC = [  # (name, kind, share of demos on route 1, expected verdict)
    ("S1a: two routes, 50/50", "two_routes", 0.5, "MULTIMODAL"),
    ("S1b: two routes, 75/25", "two_routes", 0.75, "MULTIMODAL"),
    ("S2: one route, varying speeds + pauses", "one_route_speeds", 0.5, "UNIMODAL"),
    ("S3: one route, ±6 cm continuous offset", "one_route_offset", 0.5, "UNIMODAL"),
]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def git_commit():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


# ---------- data ----------

def remote_lowdim_mb(repo_id, revision):
    """Compressed size of the needed columns, summed from the parquet footers (no data is read)."""
    import pyarrow.parquet as pq
    fs, files = data._hub_data_files(repo_id, revision)
    total = 0
    for path in files:
        with fs.open(path, cache_type="none") as f:
            md = pq.ParquetFile(f).metadata
        for rg in range(md.num_row_groups):
            for c in range(md.num_columns):
                col = md.row_group(rg).column(c)
                if col.path_in_schema.split(".list")[0] in LOWDIM_COLS:
                    total += col.total_compressed_size
    return total / 1e6


def fetch(cfg):
    d = cfg["data"]
    if not Path(d["lowdim_path"]).exists():
        mb = remote_lowdim_mb(d["repo_id"], d["revision"])
        print(f"low-dim columns to download: {mb:.2f} MB", flush=True)
        if mb > cfg["modality"]["max_download_mb"]:
            sys.exit(f"STOP: download would be {mb:.1f} MB > {cfg['modality']['max_download_mb']} MB")
        data.fetch_lowdim(d["repo_id"], d["revision"], d["lowdim_path"])
    if not Path(d["meta_dir"], "meta", "tasks.parquet").exists():
        data.fetch_meta(d["repo_id"], d["revision"], d["meta_dir"])


def ablation_per_task(path="results/ablation_table.md"):
    """instruction -> (A, C) successes from the 'Per task' table of the Project 1 results."""
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\| \d+: (.+?) \| (\d+/\d+) \| \d+/\d+ \| (\d+/\d+) \|$", line)
        if m:
            out[m.group(1)] = (m.group(2), m.group(3))
    return out


# ---------- analysis ----------

def analyse(paths, mcfg, rng):
    """Per-point stats, the pre-registered verdict and the descriptive variants for one task's demos."""
    rule = mcfg["rule"]
    stats = M.task_stats(paths, np.array(mcfg["s_points"]), rng, mcfg["gmm"])
    v4, run4, flags4 = M.verdict(stats, rule)
    v3, run3, flags3 = M.verdict(stats, rule, use_d=False)
    most = int(np.argmax([st["bic1"] - st["bic2"] for st in stats]))  # most-split point: largest BIC1 - BIC2
    sens = {x: M.verdict(stats, rule, min_dist=x)[0] for x in mcfg["sensitivity_dist"]}
    return {"stats": stats, "v4": v4, "run4": run4, "flags4": flags4, "v3": v3, "run3": run3,
            "flags3": flags3, "most": most, "sens": sens}


def sanity(mcfg):
    rows, ok = [], True
    for case, (name, kind, frac, expected) in enumerate(SYNTHETIC):
        rng = np.random.default_rng([mcfg["seed"], case])
        demos = M.synthetic_demos(kind, mcfg["synthetic_demos"], rng, frac)
        r = analyse(demos, mcfg, rng)
        passed = r["v4"] == expected
        ok &= passed
        rows.append([name, expected, r["v4"], r["run4"], r["v3"], "PASS" if passed else "FAIL"])
        print(name, r["v4"], "PASS" if passed else "FAIL", flush=True)
    return ok, rows


def action_spread(acts, firsts, all_std):
    """Median over matched points of the across-demo std, per action dim; and that / the dim's overall std."""
    at = np.stack([a[f] for a, f in zip(acts, firsts)], 1)      # [K, n_demos, 7]
    med = np.median(at.std(1), axis=0)
    return med, med / all_std


# ---------- figures ----------

def draw_paths(ax, paths, labels, dims, res):
    for p, lab in zip(paths, labels):
        ax.plot(p[:, dims[0]], p[:, dims[1]], lw=0.8, alpha=0.5, color=ORANGE if lab == 1 else BLUE)
        ax.plot(p[0, dims[0]], p[0, dims[1]], "o", ms=2.5, color=MUTED)
    means = res["pos"].mean(1)
    for k, m in enumerate(means):
        ax.plot(m[dims[0]], m[dims[1]], "D", ms=5, mec=INK, mew=1, mfc=INK if res["flags4"][k] else "white")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=7)
    for side in ax.spines.values():
        side.set_color(GRID)


def labels_for(res, n):
    """Colour demos by cluster at the most-split point only for MULTIMODAL tasks (pre-registered verdict)."""
    return res["cluster_labels"] if res["v4"] == "MULTIMODAL" else np.zeros(n, int)


def task_figure(task, instr, paths, res, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    lab = labels_for(res, len(paths))
    draw_paths(axes[0], paths, lab, (0, 1), res)
    draw_paths(axes[1], paths, lab, (0, 2), res)
    axes[0].set(xlabel="x (cm)", ylabel="y (cm)", title="top view (x–y)")
    axes[1].set(xlabel="x (cm)", ylabel="z (cm)", title="side view (x–z)")
    for ax in axes:
        ax.title.set_size(9), ax.xaxis.label.set_size(8), ax.yaxis.label.set_size(8)
    fig.suptitle(f"Task {task}: {instr}  ({len(paths)} demos, {res['v4']})", fontsize=10, color=INK)
    fig.text(0.5, 0.005, "Post-hoc analysis. Diamonds: mean hand position at the 10 matched path points "
             "(filled = split under the pre-registered rule). Grey dots: starts.", ha="center", fontsize=7,
             color=MUTED)
    if res["v4"] == "MULTIMODAL":
        axes[0].plot([], [], color=BLUE, label="cluster 0"), axes[0].plot([], [], color=ORANGE, label="cluster 1")
        axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=100)
    plt.close(fig)


def overview_figure(tasks, out):
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for ax, (task, instr, paths, res) in zip(axes.flat, tasks):
        draw_paths(ax, paths, labels_for(res, len(paths)), (0, 1), res)
        ax.set_title(f"{task}: {instr}\n{res['v4']}", fontsize=8, color=INK)
    fig.suptitle("LIBERO-Goal demo hand paths, top view (x–y, cm). Post-hoc analysis, not a headline result.",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


# ---------- report ----------

def f1(x):
    return f"{x:.1f}"


def write_report(cfg, sanity_rows, tasks, spreads, all_std, ac):
    mcfg, rule = cfg["modality"], cfg["modality"]["rule"]
    n_multi = sum(r["v4"] == "MULTIMODAL" for *_, r in tasks)
    n_multi3 = sum(r["v3"] == "MULTIMODAL" for *_, r in tasks)
    L = ["# Modality check: are the LIBERO-Goal demos unimodal? (post-hoc analysis)", "",
         "**Post-hoc analysis.** It explains an existing result (Project 1: A, flow matching, vs C, L1 regression; "
         "`results/ablation_table.md`) and is **not a new headline number**. Plan: `docs/modality_check_plan.md` "
         "(approved 2026-12-08; rule fixed before the real data was loaded).", "",
         f"Generated by `python -m scripts.modality_check` (code commit `{git_commit()}`, config `{CONFIG}`). "
         "Every number below is computed by the script.", "",
         "## Overall", "",
         f"**{n_multi} of 10 tasks are MULTIMODAL under the pre-registered rule** (4 conditions, X = "
         f"{rule['min_dist']:g} cm). Without condition 4 (Ashman's D, descriptive only): {n_multi3} of 10.", "",
         "## Source", ""]
    L += table(["Item", "Value"], [
        ["Dataset", f"`{cfg['data']['repo_id']}` @ `{cfg['data']['revision']}`"],
        ["Columns", "`observation.state` dims 0–2 (end-effector x, y, z; m → cm) and `action` (7-D); no images"],
        ["Demos", f"{sum(len(p) for _, _, p, _ in tasks)} (all episodes, train and val)"],
        ["Alignment", "normalized arc length of the hand path; matched points s = "
         + ", ".join(f"{s:g}" for s in mcfg["s_points"])],
        ["Rule (per point)", f"BIC₂ < BIC₁; centre distance > {rule['min_dist']:g} cm; each cluster ≥ "
         f"{rule['min_frac']:.0%} of demos; Ashman's D > {rule['min_d']:g}"],
        ["Rule (per task)", f"MULTIMODAL if ≥ {rule['min_run']} consecutive points are split"],
        ["GMM", f"full covariance, numpy EM, {mcfg['gmm']['restarts']} k-means++ restarts, "
         f"+{mcfg['gmm']['reg']:g} cm² on the diagonal, seed {mcfg['seed']}"],
    ])
    L += ["", "## Sanity test (synthetic, run first)", "",
          f"{mcfg['synthetic_demos']} synthetic demos per case (cm). The real data is loaded only if every case "
          "passes.", ""]
    L += table(["Case", "Expected", "Verdict (4 conditions)", "Longest split run", "Verdict (conditions 1–3)",
                "Check"], sanity_rows)
    L += ["", "## Per-task verdicts (pre-registered rule)", "",
          "Most-split point = the point with the largest BIC₁ − BIC₂. Distance, share and D are from the 2-component "
          "fit at that point. A and C: Project 1 successes per task (n = 20 each, seeds pooled; too few to resolve "
          "per-task differences).", ""]
    rows = []
    for task, instr, paths, r in tasks:
        st = r["stats"][r["most"]]
        n_bic = sum(s["bic2"] < s["bic1"] for s in r["stats"])
        a, c = ac.get(instr, ("–", "–"))
        rows.append([task, instr, len(paths), f"**{r['v4']}**", r["run4"], n_bic,
                     f"{mcfg['s_points'][r['most']]:g}", f1(st["dist"]), f"{st['min_frac']:.0%}", f"{st['D']:.2f}",
                     a, c])
    L += table(["Task", "Instruction", "Demos", "Verdict", "Longest split run", "Points with BIC₂ < BIC₁",
                "Most-split s", "Centre distance (cm)", "Smaller cluster", "Ashman's D", "A", "C"], rows)
    L += ["", "## Without condition 4, and threshold sensitivity (descriptive only)", "",
          "Condition 4 makes the rule stricter, i.e. biased toward UNIMODAL, the answer the hypothesis wants. "
          "These columns are descriptive; the pre-registered verdict is the table above.", ""]
    sens_x = mcfg["sensitivity_dist"]
    rows = [[t, r["v3"], r["run3"], f"{r['stats'][r['most']]['D']:.2f}"] + [r["sens"][x] for x in sens_x]
            for t, _, _, r in tasks]
    L += table(["Task", "Verdict, conditions 1–3", "Longest run, 1–3", "D at most-split point"]
               + [f"Verdict, 4 conditions, X = {x:g} cm" for x in sens_x], rows)
    L += ["", "## Action spread across demos at matched points (descriptive only)", "",
          "Per task and action dim: median over the 10 matched points of the std across demos of the action at the "
          "first frame with s ≥ s_k. In brackets: divided by that dim's std over all frames of all demos. Actions are "
          "normalized controller commands (no units). The gripper is ±1, so its spread mostly reflects demos at "
          "different grasp phases.", ""]
    rows = [[t] + [f"{m:.3f} ({q:.2f})" for m, q in zip(*spreads[t])] for t, *_ in tasks]
    rows.append(["all frames, std"] + [f"{s:.3f}" for s in all_std])
    L += table(["Task"] + ACTION_DIMS, rows)
    L += ["", "## Figures", "",
          "`results/modality/task{0..9}.png` (top and side views, all demos) and `results/modality/overview.png`.", ""]
    L += ["## Appendix: per-point statistics", "",
          "ΔBIC = BIC₁ − BIC₂ (> 0: 2 components preferred). Split = all 4 conditions.", ""]
    for task, instr, _, r in tasks:
        L += [f"**Task {task}: {instr}**", ""]
        L += table(["s", "ΔBIC", "Centre distance (cm)", "Smaller cluster", "D", "Split (1–3)", "Split (1–4)"],
                   [[f"{s:g}", f1(st["bic1"] - st["bic2"]), f1(st["dist"]), f"{st['min_frac']:.0%}",
                     f"{st['D']:.2f}", "yes" if a3 else "", "yes" if a4 else ""]
                    for s, st, a3, a4 in zip(mcfg["s_points"], r["stats"], r["flags3"], r["flags4"])])
        L.append("")
    old = REPORT.read_text() if REPORT.exists() else ""
    kept = old.split(HAND_WRITTEN, 1)[1] if HAND_WRITTEN in old else "\n\n(discussion to be written)\n"
    REPORT.write_text("\n".join(L) + "\n" + HAND_WRITTEN + kept)


def main():
    cfg = load_config(CONFIG)
    mcfg = cfg["modality"]
    ok, sanity_rows = sanity(mcfg)
    if not ok:
        sys.exit("STOP: a synthetic sanity case gave the wrong verdict; real data not loaded")
    fetch(cfg)
    frames = data.load_frames(cfg["data"]["lowdim_path"])
    instr = data.load_tasks(cfg["data"]["meta_dir"])
    all_std = frames["action"].std(0)
    s_points = np.array(mcfg["s_points"])
    ep = frames["episode_index"]
    starts = np.r_[0, np.flatnonzero(np.diff(ep)) + 1, len(ep)]
    tasks, spreads = [], {}
    for task in sorted(instr):
        paths, acts = [], []
        for a, b in zip(starts[:-1], starts[1:]):
            if frames["task_index"][a] == task:
                paths.append(frames["state"][a:b, :3].astype(np.float64) * 100)  # m -> cm
                acts.append(frames["action"][a:b])
        rng = np.random.default_rng([mcfg["seed"], 100 + task])
        r = analyse(paths, mcfg, rng)
        resampled = [M.arc_length_resample(p, s_points) for p in paths]
        r["pos"] = np.stack([pos for pos, _ in resampled], 1)
        r["cluster_labels"] = np.array(r["stats"][r["most"]]["label"])  # colours the figure only
        spreads[task] = action_spread(acts, [f for _, f in resampled], all_std)
        tasks.append((task, instr[task], paths, r))
        print(f"task {task}: {len(paths)} demos, {r['v4']} (run {r['run4']}); conditions 1-3: {r['v3']}", flush=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for task, ins, paths, r in tasks:
        task_figure(task, ins, paths, r, FIG_DIR / f"task{task}.png")
    overview_figure(tasks, FIG_DIR / "overview.png")
    write_report(cfg, sanity_rows, tasks, spreads, all_std, ablation_per_task())
    print(f"wrote {REPORT} and {FIG_DIR}/")


if __name__ == "__main__":
    main()
