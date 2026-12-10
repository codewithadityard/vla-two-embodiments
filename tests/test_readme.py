"""M7 checks (laptop): README blocks match the results files, local links resolve, videos are small."""
import re
from pathlib import Path

from scripts.make_readme import README, TABLE, headline, section
from scripts.make_results_table import load_rows


def block(name):
    return re.search(rf"<!-- BEGIN {name} -->\n(.*?)\n<!-- END {name} -->", README.read_text(), re.S).group(1)


def test_tables_match_ablation_table():
    t = TABLE.read_text()
    assert block("per_config") == section(t, "Per config (seeds pooled)")
    assert block("per_model") == section(t, "Per model")
    assert block("per_task") in t


def test_headline_matches_csvs():
    assert block("headline") == headline(load_rows())


def test_local_links_resolve():
    links = re.findall(r"\]\(([^)#]+)\)", README.read_text())
    missing = [l for l in links if not l.startswith("http") and not Path(l).exists()]
    assert links and not missing, missing


def test_videos_small():
    gifs = re.findall(r"\((docs/media/[^)]+\.gif)\)", README.read_text())
    assert len(gifs) == 3 and all(Path(g).stat().st_size < 2_000_000 for g in gifs)


def test_glance_matches_results():
    from scripts.make_readme import glance
    assert block("glance") == glance(load_rows())


def test_meta_world_blocks_match_results():
    from scripts.make_readme import joint_block, mw_baseline_block
    assert block("mw_baseline") == mw_baseline_block()
    assert block("joint") == joint_block()


def test_world_block_matches_results():
    """Experiment W block equals what results/world_loss.md gives; the parser found A and W and both seeds."""
    from scripts.make_readme import world_block, world_numbers
    assert block("world") == world_block()
    rates = world_numbers()[0]  # the ratios average both seeds; an empty parse raises ZeroDivisionError
    assert set(rates) == {"A", "W"} and all(len(v) == 3 for v in rates.values())


def test_project1_rows_exclude_meta_world_runs():
    assert {r["run"].split("_")[0] for r in load_rows()} == {"A", "B", "C"}


def test_joint_block_when_the_joint_csvs_exist(tmp_path):
    """The filled path, on fake CSVs (the real ones arrive when vla-p3-3-joint ends)."""
    import csv
    from scripts.make_readme import JOINT, joint_block

    def write(name, run, tasks, k):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "env_task", "instruction", "episode", "seed", "success", "steps", "seconds"])
            for t in tasks:
                for e in range(10):
                    w.writerow([run, t, f"instr {t}", e, 1000 + e, int(e < k), 1, 1.0])
    mw, lib = ["reach-v3", "push-v3"], ["0", "1"]
    write("M_s0.csv", "M_s0", mw, 5)
    write("A_s0.csv", "A_s0", lib, 8)
    write("A_s1.csv", "A_s1", lib, 7)
    assert "have not finished" in joint_block(tmp_path)
    write(f"{JOINT[0]}_mt10.csv", JOINT[0], mw, 10)
    write(f"{JOINT[0]}_libero.csv", JOINT[0], lib, 1)
    write(f"{JOINT[1]}_mt10.csv", JOINT[1], mw, 5)
    write(f"{JOINT[1]}_libero.csv", JOINT[1], lib, 8)
    b = joint_block(tmp_path)
    assert f"| {JOINT[0]} | 20/20 | 100.0 |" in b and "| A (A_s0 + A_s1) | 30/40 | 75.0 |" in b
    assert f"{JOINT[0]} vs. M_s0: +50.0 points; the CIs do not overlap: {JOINT[0]} is resolvably higher." in b
    assert f"{JOINT[1]} vs. M_s0: +0.0 points; the CIs overlap: no resolvable difference." in b
    assert "| 0: instr 0 | 15/20 | 1/10 | 8/10 |" in b
    assert b.startswith(expected_joint_summary(tmp_path))
    assert "| Joint, shared head (1 seed) | both | **10.0%** (" in b  # 2/20 LIBERO successes in the fake CSVs


def expected_joint_summary(eval_dir):
    """The summary table at the top of the joint block, rebuilt directly from the eval CSVs (independent of
    make_readme's stat/short helpers), followed by the line under it and the first line of the old content."""
    from minivla.stats import wilson
    from scripts.make_results_table import read_rows

    def cell(rows):
        k, n = sum(r["success"] for r in rows), len(rows)
        lo, hi = wilson(k, n)
        return f"**{100 * k / n:.1f}%** ({100 * lo:.1f}–{100 * hi:.1f})"

    a = [r for r in load_rows(eval_dir) if r["run"] in ("A_s0", "A_s1")]
    j = {(n, robot): read_rows(eval_dir / f"{n}_{robot}.csv") for n in ("J_shared_s0", "J_sep_s0")
         for robot in ("libero", "mt10")}
    names = {"J_shared_s0": "Joint, shared head (1 seed)", "J_sep_s0": "Joint, separate heads (1 seed)"}
    return "\n".join([
        "Both robots, final checkpoints. Success rate with 95% confidence interval in brackets:", "",
        "| Model | Trained on | LIBERO-Goal (Franka, 7-D) | MT10 (Sawyer, 4-D) |", "|---|---|---|---|",
        f"| A (2 seeds, pooled) | LIBERO only | {cell(a)} | – |",
        f"| M (1 seed) | MT10 only | – | {cell(read_rows(eval_dir / 'M_s0.csv'))} |",
        *[f"| {names[n]} | both | {cell(j[n, 'libero'])} | {cell(j[n, 'mt10'])} |"
          for n in ("J_shared_s0", "J_sep_s0")],
        "", "Each model is compared only with the single-robot model on the same robot; the two columns are different "
        "tasks and are not averaged.", "",
        "Meta-World MT10 (final checkpoints):"])


def test_joint_summary_matches_csvs():
    """The joint block starts with the both-robots summary, numbers recomputed from results/eval/."""
    assert block("joint").startswith(expected_joint_summary(Path("results/eval")))


def test_modality_block_matches_results():
    """Post-hoc modality check block: generated from results/modality_check.md, headline line before the route check."""
    from scripts.make_readme import modality_block
    b = block("modality")
    assert b == modality_block()
    assert "post-hoc" in b and b.index("under the pre-registered rule") < b.index("route check")


def test_ws_and_smolvla_blocks_match_results():
    """WS and reference-row blocks equal what their reports give; the parsers found every arm and the reference row."""
    from scripts.make_readme import smolvla_block, smolvla_numbers, ws_block, ws_numbers
    assert block("ws") == ws_block()
    assert block("smolvla_ref") == smolvla_block()
    arms, spread, val = ws_numbers()
    assert set(arms) == {"W", "WS8", "R8", "WS32"} and 0 < spread < min(val)
    assert smolvla_numbers()[0][1] == 100
