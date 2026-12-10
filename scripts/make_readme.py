"""M7: fill the generated blocks of README.md from results/ (numbers are never typed by hand). Laptop, no torch.

  python -m scripts.make_readme

A block is the text between `<!-- BEGIN name -->` and `<!-- END name -->`; everything else in README.md is prose.
"""
import re
from pathlib import Path

from minivla.stats import wilson
from scripts.make_results_table import EVAL_DIR, load_rows, read_rows

README = Path("README.md")
TABLE = Path("results/ablation_table.md")
M_REPORT = Path("results/runs/M_s0.md")
WORLD = Path("results/world_loss.md")  # experiment W report (scripts/make_world_loss_report.py)
MODALITY = Path("results/modality_check.md")  # post-hoc modality check (scripts/modality_check.py)
WS = Path("results/wm_select.md")  # experiment WS report (scripts/make_wm_select_report.py)
SMOLVLA = Path("results/smolvla_ref.md")  # reference row report (scripts/make_smolvla_ref_report.py)
PUBLISHED = "Published vs measured (an estimate of the setup effect, not a measurement)"  # section of SMOLVLA
JOINT = ["J_shared_s0", "J_sep_s0"]
DESIGN = {"J_shared_s0": "shared padded head + embodiment token", "J_sep_s0": "separate heads"}
SUMMARY_NAME = {"J_shared_s0": "Joint, shared head (1 seed)", "J_sep_s0": "Joint, separate heads (1 seed)"}


def section(text, title):
    """Body of the '## title' section of a markdown file (up to the next '## ' heading)."""
    m = re.search(rf"^## {re.escape(title)}\n\n(.*?)(?=\n## |\Z)", text, re.S | re.M)
    if not m:
        raise ValueError(f"section '{title}' not found")
    return m.group(1).strip()


def stat(rows):
    """-> (successes, episodes, rate %, Wilson 95 % CI low %, high %)."""
    k, n = sum(r["success"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    return k, n, 100 * k / n, 100 * lo, 100 * hi


def pooled(rows, configs):
    return stat([r for r in rows if r["run"][0] in configs])


def fmt(p):
    k, n, rate, lo, hi = p
    return f"{k}/{n} = {rate:.1f} % (95 % CI {lo:.1f}–{hi:.1f})"


def headline(rows):
    lang, nolang = pooled(rows, "AC"), pooled(rows, "B")
    a, c = pooled(rows, "A"), pooled(rows, "C")
    overlap = a[3] <= c[4] and c[3] <= a[4]
    return "\n".join([
        f"- **Language is what makes the policy work.** With the instruction (A and C pooled): {fmt(lang)}. "
        f"Without it (B, flow matching): {fmt(nolang)}.",
        f"- **Flow matching vs. L1 regression: no resolvable difference.** A (flow): {fmt(a)}; C (L1): {fmt(c)}. "
        f"Difference {a[2] - c[2]:+.1f} points; the CIs {'overlap' if overlap else 'do not overlap'}. With 200 "
        "episodes per config, differences of this size cannot be separated from noise.",
    ])


def overlap(a, b):
    return a[3] <= b[4] and b[3] <= a[4]


def stat_table(named, label="Model"):
    """named: {name: rows} -> markdown table of successes, rate and Wilson CI."""
    L = [f"| {label} | Successes | Rate (%) | Wilson 95 % CI (%) |", "|---|---|---|---|"]
    for name, rows in named.items():
        k, n, rate, lo, hi = stat(rows)
        L.append(f"| {name} | {k}/{n} | {rate:.1f} | {lo:.1f}–{hi:.1f} |")
    return L


def per_task_table(named, key=lambda t: t):
    """named: {column: rows} -> successes per task and column (tasks sorted by key)."""
    tasks = {r["env_task"]: r["instruction"] for rows in named.values() for r in rows}
    L = ["| Task | " + " | ".join(named) + " |", "|---|" + "---|" * len(named)]
    for t in sorted(tasks, key=key):
        cells = [f"{sum(r['success'] for r in rows if r['env_task'] == t)}/{sum(r['env_task'] == t for r in rows)}"
                 for rows in named.values()]
        L.append(f"| {t}: {tasks[t]} | " + " | ".join(cells) + " |")
    return L


def compare(name, j, ref_name, ref):
    """One generated sentence: difference in points and whether the Wilson CIs overlap (Project 1's reading)."""
    d = j[2] - ref[2]
    if overlap(j, ref):
        verdict = "the CIs overlap: no resolvable difference"
    else:
        verdict = f"the CIs do not overlap: {name} is resolvably {'higher' if d > 0 else 'lower'}"
    return f"{name} vs. {ref_name}: {d:+.1f} points; {verdict}."


def mw_baseline_block(eval_dir=EVAL_DIR, report=M_REPORT):
    m = read_rows(eval_dir / "M_s0.csv")
    return "\n".join([
        f"**M_s0 (MT10 only, config A's recipe), final checkpoint: {fmt(stat(m))}.** Report with all checks: "
        f"[{report}]({report}).", "",
        section(report.read_text(), "Baseline gate (rule in docs/p3_metaworld_plan.md, written before P3-1)")])


def joint_files(eval_dir, name):
    return eval_dir / f"{name}_mt10.csv", eval_dir / f"{name}_libero.csv"


def joint_block(eval_dir=EVAL_DIR):
    """Filled once both joint runs have complete evals (train_eval_joint copies its CSVs to results/eval/ only then)."""
    if not all(f.exists() for name in JOINT for f in joint_files(eval_dir, name)):
        return ("_Joint runs J_shared_s0 and J_sep_s0 (`vla-p3-3-joint`) have not finished. This block is filled by "
                "`python -m scripts.make_readme` from `results/eval/J_*_s0_mt10.csv` and `results/eval/J_*_s0_libero.csv`, "
                "which the run writes only when its eval is complete._")
    mt = {"M_s0": read_rows(eval_dir / "M_s0.csv")}
    mt.update({n: read_rows(joint_files(eval_dir, n)[0]) for n in JOINT})
    a = load_rows(eval_dir)
    lib = {"A_s0": [r for r in a if r["run"] == "A_s0"], "A_s1": [r for r in a if r["run"] == "A_s1"]}
    lib["A (A_s0 + A_s1)"] = lib["A_s0"] + lib["A_s1"]
    lib.update({n: read_rows(joint_files(eval_dir, n)[1]) for n in JOINT})
    s_mt = {k: stat(v) for k, v in mt.items()}
    s_lib = {k: stat(v) for k, v in lib.items()}
    cell = lambda p: f"**{p[2]:.1f}%** ({p[3]:.1f}–{p[4]:.1f})"  # bold rate, Wilson 95 % CI in brackets
    L = ["Both robots, final checkpoints. Success rate with 95% confidence interval in brackets:", "",
         "| Model | Trained on | LIBERO-Goal (Franka, 7-D) | MT10 (Sawyer, 4-D) |", "|---|---|---|---|",
         f"| A (2 seeds, pooled) | LIBERO only | {cell(s_lib['A (A_s0 + A_s1)'])} | – |",
         f"| M (1 seed) | MT10 only | – | {cell(s_mt['M_s0'])} |"]
    L += [f"| {SUMMARY_NAME[n]} | both | {cell(s_lib[n])} | {cell(s_mt[n])} |" for n in JOINT]
    L += ["", "Each model is compared only with the single-robot model on the same robot; the two columns are "
          "different tasks and are not averaged.", ""]
    L += ["Meta-World MT10 (final checkpoints):", ""] + stat_table(mt)
    L += ["", "LIBERO-Goal (final checkpoints; A from Project 1, same eval protocol and episodes):", ""]
    L += stat_table(lib)
    L += ["", "Comparisons fixed in the plan before any eval, read as in Project 1 (a difference counts only if the "
          "Wilson 95 % CIs do not overlap):", ""]
    for n in JOINT:
        L.append(f"- **{n} ({DESIGN[n]})**")
        L.append(f"  - MT10, transfer or interference: {compare(n, s_mt[n], 'M_s0', s_mt['M_s0'])}")
        L.append(f"  - LIBERO, transfer or interference: {compare(n, s_lib[n], 'A (two seeds pooled)', s_lib['A (A_s0 + A_s1)'])}")
    L.append(f"- **Head design**: MT10: {compare(JOINT[0], s_mt[JOINT[0]], JOINT[1], s_mt[JOINT[1]])} "
             f"LIBERO: {compare(JOINT[0], s_lib[JOINT[0]], JOINT[1], s_lib[JOINT[1]])}")
    L.append(f"- Seed spread for scale: A_s0 vs. A_s1 differ by {s_lib['A_s0'][2] - s_lib['A_s1'][2]:+.1f} points. "
             "The joint models have one seed each.")
    L += ["", "Per task, MT10:", ""] + per_task_table(mt)
    L += ["", "Per task, LIBERO-Goal (A: two seeds pooled):", ""]
    L += per_task_table({"A": lib["A (A_s0 + A_s1)"], **{n: lib[n] for n in JOINT}}, key=int)
    reports = [Path(f"results/runs/{n}.md") for n in JOINT]
    if all(r.exists() for r in reports):
        L += ["", "Run reports (checks, training time, memory, LIBERO asset download): "
              + ", ".join(f"[{r}]({r})" for r in reports) + "."]
    return "\n".join(L)


def world_numbers(report=WORLD):
    """From results/world_loss.md: {config letter: (rate %, CI low, CI high)} for A and W, the world-head ratio
    vs. "nothing moves" (mean of the seeds) for all val rows and for rows with t+50 inside the episode, and the
    training-time ratio W / A (mean s/step of each config's two runs)."""
    text = report.read_text()
    rates = {}
    for line in section(text, "Result (seeds pooled, 200 episodes each)").splitlines():
        m = re.match(r"\| ([AW]): .*?\| \d+/\d+ \| ([\d.]+) \| ([\d.]+)–([\d.]+) \|", line)
        if m:
            rates[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    ratio = {"all": [], "t+50 inside the episode": []}
    for seed in ("W_s0", "W_s1"):
        for line in section(text, f"World head sanity check: {seed}").splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells[0] in ratio:
                ratio[cells[0]].append(float(cells[-1]))
    sps = {"A": [], "W": []}
    for line in section(text, "Training").splitlines():
        m = re.match(r"\| ([AW])_s\d \| .*\(([\d.]+) s/step\)", line)
        if m:
            sps[m.group(1)].append(float(m.group(2)))
    mean = lambda xs: sum(xs) / len(xs)
    return (rates, mean(ratio["all"]), mean(ratio["t+50 inside the episode"]), mean(sps["W"]) / mean(sps["A"]))


def world_block(report=WORLD):
    """Experiment W section: the W vs. A table and verdict, the world-head sanity check and the training cost."""
    _, all_rows, inside, cost = world_numbers(report)
    return "\n".join([
        section(report.read_text(), "Result (seeds pooled, 200 episodes each)"), "",
        f"- **The world head did learn:** on the fixed val subset its error is {all_rows:.2f}x that of \"nothing "
        f"moves\" (the current frame as the prediction), {inside:.2f}x on rows where t+50 is inside the episode "
        "(mean of the two seeds).",
        f"- **Cost:** {cost:.1f}x A's training time per step; eval cost unchanged.",
        "- Full report: [results/world_loss.md](results/world_loss.md)."])


def modality_block(report=MODALITY):
    """Post-hoc modality check: the two lines of the report's Overall section (headline, then the route check)."""
    headline_line, route_line = section(report.read_text(), "Overall").split("\n\n")
    return "\n".join([
        "**Why flow matching ≈ L1 here (post-hoc analysis, added after the results; not a headline result).** "
        "Flow matching should beat L1 regression when the demos contain several distinct ways of doing a task. "
        "We aligned each task's demos by normalized path length and, at 10 matched points, fitted 1 vs. 2 clusters "
        "to the hand positions, under a rule fixed before looking at the data (2 clusters must win on BIC, be far "
        "apart, each hold a real share of the demos and be clearly separated, at 3 or more consecutive points).", "",
        headline_line, "",
        route_line, "",
        "So in hand position no task shows two distinct routes, which is consistent with A and C not being "
        "resolvably different. Limits: hand position only (modes in wrist rotation or gripper timing would not be "
        "detected); the thresholds are choices; this explains why a large A–C gap was not expected, not that the "
        "gap is zero. Details: [results/modality_check.md](results/modality_check.md)."])


def rate_row(line):
    """'| label | k/n | rate | lo–hi |' -> (label, (k, n, rate %, CI low %, CI high %)), or None for other lines."""
    m = re.match(r"\| ([^|]+?) \| (\d+)/(\d+) \| ([\d.]+) \| ([\d.]+)–([\d.]+) \|", line)
    return m and (m.group(1), (int(m.group(2)), int(m.group(3)), *map(float, m.groups()[3:])))


def ws_numbers(report=WS):
    """From results/wm_select.md: {arm: stat tuple} for W, WS8, R8, WS32 (seeds pooled); WS8's mean predicted-future
    spread across candidates (pairwise MSE); the world head's val MSE of W_s0 and W_s1."""
    text = report.read_text()
    rows = [rate_row(l) for l in section(text, "Result (seeds pooled, 200 episodes each)").splitlines()]
    arms = {label.split(":")[0]: p for label, p in filter(None, rows)}
    spread = float(re.search(r"^\| Predicted-future spread, pairwise MSE \| ([\d.]+)", text, re.M).group(1))
    val = [float(x) for x in re.search(r"world head val MSE [^:]*: ([\d.]+) / ([\d.]+)", text).groups()]
    return arms, spread, val


def ws_block(report=WS):
    """Experiment WS section: the arms table with the pre-registered reading, and the predicted-future spread."""
    _, spread, val = ws_numbers(report)
    ratio = round(sum(val) / len(val) / spread, -1)  # rounded to tens: the report gives the spread to 4 decimals
    return "\n".join([
        section(report.read_text(), "Result (seeds pooled, 200 episodes each)"), "",
        f"- **The predictions barely depend on the action:** the predicted futures of different candidate chunks "
        f"differ by {spread:.4f} on average (pairwise MSE, WS8), roughly {ratio:.0f}x less than the world head's own "
        f"val error ({val[0]:.4f} / {val[1]:.4f}, W_s0 / W_s1), so ranking the candidates by predicted goal distance "
        "chooses almost on noise.",
        "- Full report, with per-task results and per-step diagnostics: [results/wm_select.md](results/wm_select.md)."])


def smolvla_numbers(report=SMOLVLA):
    """From results/smolvla_ref.md: the reference's stat tuple and its 'reference, not a competitor' reason."""
    text = report.read_text()
    rows = dict(filter(None, (rate_row(l) for l in section(text, "Success rate").splitlines())))
    why = re.search(r"^\*\*Reference row, not a competitor: (.*)\*\*$", text, re.M).group(1)
    return rows["SmolVLA reference (`lerobot/smolvla_libero`)"], why


def smolvla_block(report=SMOLVLA):
    """Reference row: the report's framing and protocol lines, its success table and the published-vs-measured list."""
    text = report.read_text()
    return "\n".join([
        re.search(r"^\*\*Reference row, not a competitor: .*\*\*$", text, re.M).group(0), "",
        re.search(r"^Protocol \(all rows\): .*$", text, re.M).group(0), "",
        section(text, "Success rate"), "",
        f"**{PUBLISHED}**", "",
        section(text, PUBLISHED), "",
        "Full report, with per-task results: [results/smolvla_ref.md](results/smolvla_ref.md)."])


def short(p):
    return f"{p[2]:.1f} % (95 % CI {p[3]:.1f}–{p[4]:.1f})"


def glance(rows, eval_dir=EVAL_DIR):
    """Bullets for the top of the README: language, flow vs. L1, two robots (J_shared_s0 vs. single-robot), the world
    model (W vs. A, then WS8 vs. R8; once both reports exist) and the SmolVLA reference row (once its report exists)."""
    lang, nolang, a, c = pooled(rows, "AC"), pooled(rows, "B"), pooled(rows, "A"), pooled(rows, "C")
    flow = ("CIs overlap, not separable at this budget" if overlap(a, c)
            else f"CIs do not overlap: {'flow matching' if a[2] > c[2] else 'L1'} is resolvably higher")
    L = [f"- **Language:** with the instruction {short(lang)} vs. without {short(nolang)}.",
         f"- **Flow matching vs. L1:** {short(a)} vs. {short(c)}; {flow}."]
    j = "J_shared_s0"
    if all(f.exists() for f in joint_files(eval_dir, j)):
        j_mt, j_lib = (stat(read_rows(f)) for f in joint_files(eval_dir, j))
        m = stat(read_rows(eval_dir / "M_s0.csv"))
        same = overlap(j_lib, a) and overlap(j_mt, m)
        verdict = ("no resolvable difference from the single-robot models" if same
                   else "a resolvable difference from a single-robot model (details below)")
        L.append(f"- **Two robots:** one policy ({j}) reached {short(j_lib)} on LIBERO-Goal and {short(j_mt)} on MT10, "
                 f"{verdict} (A: {short(a)}; M_s0: {short(m)}; one seed).")
    else:
        L.append("- **Two robots:** joint runs not finished yet.")
    if WORLD.exists() and WS.exists():
        r, all_rows, _, cost = world_numbers()
        w, a_w = (None, None) + r["W"], (None, None) + r["A"]  # (rate, lo, hi) -> stat-tuple layout for short()
        arms, spread, val = ws_numbers()
        ws8, r8 = arms["WS8"], arms["R8"]
        w_text = ("did not resolvably improve the actions" if overlap(w, a_w)
                  else "the W and A CIs do not overlap (details below)")
        same = overlap(ws8, w) and overlap(ws8, r8)
        why_ws = (", because the predictions barely depend on the action (their spread across candidates is roughly "
                  f"{round(sum(val) / len(val) / spread, -1):.0f}x below the world head's own error)" if same else "")
        L.append(f"- **World model (W, WS):** the auxiliary loss learned to predict (error {all_rows:.2f}x that of "
                 f"\"nothing moves\") but {w_text}: W {short(w)} vs. A {short(a_w)}, at {cost:.1f}x the training "
                 f"time. Picking the best of 8 sampled chunks by predicted goal distance "
                 f"{'did not help either' if same else 'gave a resolvable difference (details below)'}: "
                 f"WS8 {short(ws8)} vs. a random pick of the same 8 {short(r8)}{why_ws}.")
    if SMOLVLA.exists():
        p, why = smolvla_numbers()
        L.append(f"- **Reference row, not a competitor:** `lerobot/smolvla_libero` reached {short(p)} under our eval "
                 f"protocol (one model, {p[1]} episodes). It is not a competitor because "
                 f"{why.replace('lerobot/smolvla_libero was', 'it was', 1)}")
    return "\n".join(L)


def main():
    rows = load_rows()
    t = TABLE.read_text()
    blocks = {
        "glance": glance(rows),
        "headline": headline(rows),
        "per_config": section(t, "Per config (seeds pooled)"),
        "per_model": section(t, "Per model"),
        "per_task": section(t, "Per task (successes per config, seeds pooled)").split("\n\nResolution")[0],
        "mw_baseline": mw_baseline_block(),
        "joint": joint_block(),
        "world": world_block(),
        "modality": modality_block(),
        "smolvla_ref": smolvla_block(),
        "ws": ws_block(),
    }
    text = README.read_text()
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)", re.S)
        if not pat.search(text):
            raise ValueError(f"block {name} missing in README.md")
        text = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    README.write_text(text)
    print("README.md blocks filled:", ", ".join(blocks))


if __name__ == "__main__":
    main()
