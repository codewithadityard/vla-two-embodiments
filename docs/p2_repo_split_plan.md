# Plan: move Project 2 (DINO-WM on Wall) into its own repo (DRAFT, awaiting approval; nothing moved)

## Why

This repo is named for the VLA work: Project 1 (mini-VLA on LIBERO-Goal) and its two-embodiment extension
(Meta-World MT10). Project 2 is a separate study with its own code base (the official DINO-WM repo in its own
Python 3.9 environment), and it shares no model code with Project 1. A repo of its own makes each README one story.

## When

After `vla-p3-3-joint` has finished and the README's joint block is filled. Nothing moves while a run is in flight.
The running job is pinned to its commit, so the move could not affect it anyway. This plan just keeps the history
readable.

## Files that move (deleted here, added there)

| Kind | Files |
|---|---|
| Code | `scripts/p2_env.py`, `scripts/p2_setup.py`, `scripts/p2_run.py`, `scripts/p2_fastdata.py`, `scripts/p2_fastdata.patch`, `scripts/p2_pred_error.py` |
| Results | `results/p2_r0.md`, `results/p2_r1.md`, `results/p2_r2.md`, `results/p2_r3.md`, `results/p2_r3_v1.md`, `results/p2_r3_cem.md`, `results/p2_cem_investigation.md`, `results/p2_r4.md`, `results/p2_requirements.txt` |
| Docs | `docs/p2_spec.md` |
| Doc sections | `docs/deviations.md` section "Project 2: DINO-WM on Wall" becomes the new repo's `docs/deviations.md`. README section "Project 2: DINO-WM on Wall" (prose and the generated `p2` block) and the Project 2 limitation bullet move into the new README. |

## Files copied (the new repo needs them too; they stay here)

| File | Why | Change in the copy |
|---|---|---|
| `scripts/kaggle_run.py`, `scripts/build_runner_notebook.py`, `notebooks/runner.ipynb` | Kaggle launch and read-back | `REPO_URL` points to the new repo; rebuild the runner notebook from it |
| `minivla/stats.py` (`wilson` only) | `scripts/p2_run.py` imports `minivla.stats.wilson` | becomes a small `p2/stats.py`; the import in `p2_run.py` changes with it |
| `scripts/make_readme.py` | fills the `p2` block from `results/p2_r3.md` | trimmed to the `p2` block |
| `requirements-kaggle.txt` | the runner installs it | trimmed to what the P2 parent process needs. The DINO-WM venv has its own pins in `results/p2_requirements.txt`. To check: whether P2 runs used `--no-install`. |
| `CLAUDE.md`, `.gitignore`, `pytest.ini` | same rules | the CLAUDE.md milestone block (M3-M6) is dropped |
| `docs/gpu_ledger.md` | quota is shared across both repos | the new repo gets a copy of the P2 rows only. **The full ledger stays here**, because the weekly quota is one number. |

## What stays (unchanged)

- Everything else: `minivla/`, `configs/`, the Project 1 and P3 scripts, `results/` except `p2_*`, `tests/`, `docs/media/`, `docs/IMPLEMENTATION_PLAN.md`, `SPEC.md`, `docs/p3_metaworld_plan.md`, the data reports.
- `SPEC.md` and `docs/IMPLEMENTATION_PLAN.md` §8 describe Project 2 as it was planned. They stay as written (historical plans) and are not edited.
- `results/feasibility_run1.md` / `run2.md` stay. They were shared feasibility runs, and the new repo links to them.

## Edits here after the move

- README intro: two items (Project 1, the extension) plus one line linking the new repo.
- README: remove the Project 2 section and its limitation bullet. "Next steps → world-model action selection" stays and links the new repo.
- `scripts/make_readme.py`: drop `P2` and `p2_block()`.
- `docs/deviations.md`: replace the Project 2 section with one line linking the new repo's deviations file.
- `docs/gpu_ledger.md`: unchanged.

## New README outline (new repo)

1. Title and one-line scope: *Reproduction of DINO-WM's Wall evaluation and planning with the official checkpoint; training not reproduced.*
2. Headline: the generated `p2` block (MPC-CEM and plain CEM vs. the paper, with Wilson CIs).
3. Setup: official repo at its pinned commit, Python 3.9 / torch 2.3 venv, DINOv2 pinned in torch.hub's cache, decoder not loaded (why: T4 memory).
4. Results: MPC-CEM per iteration, plain CEM per CEM step, and open-loop prediction error vs. horizon (`results/p2_r4.md`).
5. Plain CEM gap: the hypotheses from `results/p2_cem_investigation.md`, none confirmed.
6. Why our own training was dropped (`results/p2_r2.md`).
7. Limitations.
8. Reproduce: `python -m scripts.p2_run r3` etc. through the runner; Kaggle inputs.
9. Links: this repo (Project 1 + Meta-World), the paper, the official repo.

## Checks after the move

- Here: laptop tests pass (`pytest`), every README link resolves (`tests/test_readme.py`), and
  `git grep -n "p2_\|DINO"` finds only the link lines and the historical plans.
- New repo: README links resolve; `make_readme` reproduces the `p2` block byte for byte from `results/p2_r3.md`;
  `p2_run.py` imports resolve. Checked on a Kaggle CPU session with `--no-install`, without running any planning.
  No GPU run is needed.

## Decisions for you

1. New repo name (proposal: `dinowm-wall-repro`), public or private.
2. History:
   - (a) plain copy at a pinned commit of this repo, with that commit named in the new README (simple);
   - (b) `git filter-repo` on the moved paths, to keep their commit history. This needs `git-filter-repo` installed, which is a small pip package.
3. Whether this repo's README keeps a short Project 2 summary with its headline numbers (generated from the new repo's results file would need a copy of it), or only a link.
