# Modality check: are the LIBERO-Goal demos unimodal? (branch `exp/modality-check`)

Status: **done 2026-12-08** (results: `results/modality_check.md`; task 5 route check: ALIGNMENT ARTIFACT, so no GPU follow-up). **Approved 2026-12-08** with condition 4 (Ashman's D > 2) and sanity test S3, plus three additions:
verdicts without condition 4 and D at each task's most-split point (descriptive); k-means++ restarts and a
1 cm² covariance floor; limits name wrist-rotation and gripper-timing modes explicitly.

**This is a post-hoc analysis.** It explains an existing result (Project 1: A, flow matching, 158/200 = 79.0 %
vs C, L1 regression, 150/200 = 75.0 %, `results/ablation_table.md`) and is not a new headline number.
Every output file says this in its first lines.

**Question.** At matched points along each task, do the demos' hand positions form one group (one way of doing
the task) or two or more distinct groups (different routes)? If they form one group, an L1 regressor, which
predicts one central action, loses little against flow matching, which can represent several modes.

**Scope.** CPU on the laptop. No GPU, no images, no simulator. Low-dimensional columns only.

## 0. Data and download

- `lerobot/libero_goal_image` @ `91a97115558b5b611200a432d9c82e4f30991b60` (`configs/base.yaml`).
- Non-image columns of all 66 data files, through the existing `minivla.data.fetch_lowdim`, which reads only the
  byte ranges of those columns. Size from the parquet footers (measured 2026-12-08, no data read):
  **3.49 MB**. Plus `meta/` (`fetch_meta`): 0.47 MB, of which only `tasks.parquet` is used.
  **About 4 MB total.** The script stops before downloading if the footer sum is over 50 MB.
- Files go to this worktree's `data/` (gitignored). Nothing from `~/vla-two-embodiments` is read.

## 1. Hand position: state dims and units

- From M1's state-layout check (`docs/data_report.md`, verdict "SAME as the env's layout"; M2 compared the first
  frame of a demo with an env reset): `observation.state` = eef position (3) + axis-angle (3) + two gripper
  finger positions (2). So **dims 0, 1, 2 = end-effector x, y, z**.
- Units: **metres**, in robosuite's world frame (z is about 1.07 m because the frame's origin is below the
  table). Converted to **cm** for all clustering and reporting.
- Actions (7-D): dims 0–2 are delta-position commands, 3–5 delta rotation, 6 gripper (±1). They are
  normalized controller commands (no physical units; M1: clipped at ±0.9375 in this data).

## 2. Grouping

- All 428 demos (train and val; this is data analysis, not evaluation), grouped by `task_index` and labelled
  with the instruction text from `meta/tasks.parquet`, as in M1. 10 tasks, 33–50 demos each.
- In the results table, each task also shows A's and C's per-task successes, copied from
  `results/ablation_table.md` (matched by instruction text, because the eval task order differs from
  `task_index`), with a note that n = 20 per cell cannot resolve per-task differences.

## 3. Alignment: compare paths, not timings

- Each demo's hand path is re-parameterized by **normalized arc length**: s = (path length travelled so far) /
  (total path length), from 0 to 1. Positions at a given s are linearly interpolated between frames.
- Why this rules out speed differences: two demos that trace the same path at different speeds, or that pause
  in different places, have the same position at every s. Frames where the hand does not move add no path
  length. With time-normalized progress (frame / length), a demo that pauses early would lag behind the others,
  and the cluster test could call that lag a "mode".
- Matched points: **K = 10** at s = 0.05, 0.15, …, 0.95 (bin centres; this avoids s = 0 and s = 1).
  Neighbouring points are 10 % of the path apart.
- Known limit: a demo with an extra detour (for example, a re-grasp) has a longer total path, so its later
  points shift. Such demos are expected to be single outliers, which the 10 % mass rule below excludes.

## 4. Pre-registered rule (fixed now, before any real data is loaded)

At each matched point k of a task, take the n hand positions (cm, n × 3) and fit Gaussian mixtures with
**1 and 2 components** (full covariance). Point k is **split** if all of the following hold:

1. **BIC prefers 2 components**: BIC₂ < BIC₁.
2. **Centre distance > X = 5 cm** (Euclidean, between the two component means).
3. **Each component holds ≥ 10 % of the demos** (by hard assignment to the most likely component).
4. **Ashman's D > 2** (approved D1): the two components are separated relative to their spread
   along the line joining the centres, D = √2·|μ₁−μ₂| / √(σ₁² + σ₂²), with σᵢ² = each covariance projected on that
   line. D > 2 is the standard threshold for a clean separation of two Gaussians.

A task is **MULTIMODAL** if **3 or more consecutive** matched points are split (that is, it lasts for at least
20 % of the path). Otherwise it is **UNIMODAL**.

**Why X = 5 cm.** Workspace scale from M1 (train split, all tasks): the hand's P1–P99 range is about 51 cm (x),
54 cm (y) and 38 cm (z), with a std of about 11 cm per axis. 5 cm is about 10 % of that range. It is also
smaller than the fully open gripper's width: each finger reaches about ±4.2 cm (M1, state dims 6–7), about
8 cm in total. A difference smaller than a grasp's width is within normal demonstrator variation. Two routes
5 cm or more apart approach the object differently. This is a choice: the report also gives the verdicts at
X = 2.5 cm and X = 10 cm as a **sensitivity check, descriptive only**. The 5 cm verdict is the result.

**GMM details.** The EM fit is written in numpy (about 40 lines in `minivla/modality.py`), because scikit-learn
and scipy are not in the laptop env and adding them is a download of more than 40 MB. Covariance type:
**full** (3 × 3 per component). For 1 component the fit is closed form (mean, covariance). For 2 components:
**10 restarts, each initialized k-means++ style** (first centre a random point, second centre drawn with
probability ∝ squared distance to the first; initial responsibilities from the nearest centre), at most
500 EM iterations, stop when the mean log-likelihood per point changes by less than 1e-6. The restart with the
best log-likelihood is kept. **Covariance regularization: 1 cm² (1e-4 m²) added to the diagonal** of every
fitted covariance (also for 1 component), so components cannot collapse onto a few points. Parameter counts are 9 for 1 component and 19 for 2, and
BIC = −2·logL + p·ln n. All randomness comes from `seed` in `configs/modality_check.yaml`.

**Action spread (descriptive only, not part of the verdict).** At each matched point, take each demo's action
at the first frame with s ≥ s_k. Per task and action dim (7), report the std across demos, as the median over
the 10 points. Also report it divided by that dim's std over all frames of all demos, so dims can be compared.
The gripper dim is ±1, so its spread mostly reflects demos being at different grasp phases.

**Without condition 4 (descriptive only).** Condition 4 makes the rule stricter, i.e. biased toward UNIMODAL,
which is the answer our hypothesis wants. So the report also gives each task's verdict under conditions 1–3
only, and **D at the task's most-split point**, defined as the point with the largest BIC₁ − BIC₂ (strongest
evidence for 2 components). The pre-registered verdict is the 4-condition one.

**Also reported per task:** the number of points where BIC prefers 2, the largest centre distance, the smaller
cluster's share and D at each point, and the longest run of split points. These are in a per-point table in an
appendix of the results file.

## 5. Sanity test, before the real data

Synthetic 3-D demos (cm), seeded from the config, with n = 40 demos and 100–200 frames each:

- **S1, two routes → MULTIMODAL.** Start and goal are shared. Demos go around the left or the right of an
  obstacle, with the two routes 15 cm apart at mid-path, 1 cm noise per frame, and random speeds. Run at
  splits of 50/50 and 75/25.
- **S2, one route with noise and varying speeds → UNIMODAL.** One curved path, 1 cm noise, per-demo time
  warps, and half the demos pause for 30 % of their frames near the start. The pause is a bimodal timing
  difference that must not count as a mode.
- **S3, one route with a wide continuous offset → UNIMODAL.** The same path, each demo shifted sideways by
  a uniform offset in ±6 cm. This is like object positions that vary per initial state. It checks that a wide
  continuum is not split into two "routes". Its verdict without condition 4 is reported too (not asserted).

These are pytest tests (`tests/test_modality.py`, together with small checks of the arc-length resampling on a
known path and of the EM on two well-separated Gaussians). The script also runs S1–S3 first, writes their
verdicts to the report, and **stops without touching real data** if any of them comes out wrong.

## 6. Outputs (after approval)

- `configs/modality_check.yaml`: seed, K, X, 10 %, run length 3, the sensitivity X values, and the EM settings.
- `minivla/modality.py`: arc-length resampling, GMM fit, point test, task verdict.
- `scripts/modality_check.py`: download guard → fetch → synthetic sanity → real data → report and figures.
- `tests/test_modality.py`.
- `results/modality_check.md`: post-hoc label; per-task verdict table (instruction, n demos, verdict, longest
  split run, largest centre distance, A/C successes); action spread table; sensitivity at 2.5/10 cm; overall
  line ("N of 10 tasks multimodal under the pre-registered rule"); verdicts without condition 4 and D at the
  most-split point; one paragraph on flow vs L1 with limits (hand position only: **modes in wrist rotation
  or gripper timing would not be detected**; the threshold is a choice; 33–50 demos per task); a **draft README paragraph** at the bottom. README not edited.
- `results/modality/task{0..9}.png` (x–y top view and x–z side view, all demo paths, matched points marked)
  and `results/modality/overview.png` (10 panels, x–y). These are small PNGs. `results/*.png` in `.gitignore`
  only matches files directly in `results/`, so these can be committed.
- `docs/deviations.md`: a short section for this analysis (post-hoc; any change from this plan).
- Commits on `exp/modality-check` only. No push and no merge unless you ask.

## Decision (closed)

- **D1: add condition 4 (Ashman's D > 2)?** Yes (2026-12-08), with S3 as a pass/fail test and the 3-condition
  verdicts reported alongside (descriptive).

## 7. Task 5 route check (post-hoc, added after seeing the data; approved 2026-12-08, before running)

**Why.** Task 5 was the only MULTIMODAL task. In its figure, the smaller cluster seemed to follow the same push corridor
and add movement at the end. Extra path length shifts arc-length progress, so the split might be the same route at
shifted progress. This check does not use progress alignment.

- Clusters: the 2-component labels at task 5's most-split point (s = 0.45) from the modality run (same seed).
  "Orange" = the smaller cluster, "blue" = the larger one.
- Blue route: mean of the blue demos' arc-length-resampled paths, 200 points. For a blue demo, the route leaves
  that demo out.
- Score per demo: take its own frames with arc length between 0.45 and 0.85 (the split points). For each frame,
  find the distance to the nearest point of the blue route, at any progress. The score is the median over those
  frames.
- **Rule: ALIGNMENT ARTIFACT (same route, shifted progress) if the median of the orange demos' scores is ≤ 5 cm
  (the modality rule's X); otherwise TWO ROUTES.**
- Descriptive only: the blue demos' scores; total path length per cluster; the blue-route progress of each orange
  matched point's nearest route point.
- Gate (user, 2026-12-08): ARTIFACT → stop, no GPU analysis, ask before merging. TWO ROUTES → write
  `docs/task5_samples_plan.md` first (training-set demos allowed, labelled).
- Tests on synthetic demos: one route where 20 % of demos add a 6 cm lift at the end → ARTIFACT; two routes
  (S1-style) → TWO ROUTES.
