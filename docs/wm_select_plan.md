# Experiment WS: "imagine before acting" with W's world head (branch `exp/wm-select`)

Status: **approved 2026-12-05 as written** (t = 1 with one shared noise draw, R8 included, N = 32 decided, probe go rule as proposed). Not merged into `main` until the user says "merge".

**Question.** At each replanning step, W samples N candidate action chunks; W's world head predicts the scene
50 steps ahead for each; the robot executes the candidate whose prediction is closest to the task's goal scene.
Does this selection raise success over W's normal eval (one sample per step)? **No training.** The policies are the
existing W_s0 / W_s1 final checkpoints.

Facts this plan relies on (all from logged runs, the code or the data files):
- Checkpoints: `outputs/W_s0/final.pt` and `outputs/W_s1/final.pt` (108.67 MB each) are in the output of Kaggle
  run `vla-w-pair` v1 (listed in its summary). They get attached with `kaggle_run.py --kernel-source adityard/vla-w-pair`
  (mounted on Kaggle, nothing downloaded to the laptop). Loading follows `scripts/eval_topup.py`.
- W's eval: W_s0 80/100, W_s1 80/100, pooled 160/200 = 80.0 % (Wilson 73.9–85.0 %); eval took 118.1 / 113.7 min
  per 100 episodes (68–71 s per episode) (`results/world_loss.md`, `results/runs/W_s*.md`).
- The world head predicts the pooled + LayerNorm-ed image tokens `[32, 960]` (16 main + 16 wrist) of frame
  min(t+50, episode end). It needs the observation memory, the flow query tokens (noisy chunk x_t and time t) and the
  clean chunk (normalised actions, extra memory tokens). Val world MSE 0.0498 / 0.0499, "nothing moves" 0.1230
  (`results/world_loss.md`).
- **Dataset `task_index` ≠ env task id.** Checked on the laptop with `meta/tasks.parquet` vs the instructions in
  `results/eval/W_s0.csv`: env task 0 ("open the middle drawer of the cabinet") is dataset task 9, env 8 is dataset 0,
  etc. Goals are therefore keyed by **instruction string**, never by index.
- Split (split_seed 0): 384 train / 44 val episodes; train episodes per task 30–45.
- Weekly quota: a new week started 2026-12-05 00:00 UTC; the ledger has no rows in it yet.

## 1. Candidates

- N = 8 chunks, same observation, one batched pass. The noise comes from the eval's own generator
  (`seed * 100 + task`, seed = 1000 + e): `randn(N, 50, 7, generator=g)`, then W's flow sampler (10 Euler steps,
  fp16 autocast, `FlowMatchingHead`'s Euler code) on the observation features repeated N times.
- With N = 1 this is exactly the call W's eval makes (`randn(1, 50, 7)` from the same generator), so actions are
  bit-identical (test T1). With N = 8 the generator is consumed 8× faster, so candidate 0 is **not** W's sample;
  each candidate has the same distribution as W's sample.
- Executed: the chosen chunk, unnormalised with the checkpoint's train stats, all 50 steps, then replan (as W).

## 2. Scoring

- Each candidate, in the flow head's output units (= actions normalised with the train stats, exactly what the world
  head saw as `clean` in training), is fed as the clean chunk. `clean_pad` is all False (a full 50-step chunk is real).
- **Decision for you: what goes into the flow query tokens.** The world head also reads x_t and t. I propose
  **t = 1 and x_t = one noise draw ε shared by all N candidates** (from a separate seeded generator, so the candidate
  generator is untouched). Why: (a) the candidates then differ **only** in the clean chunk, which is what you asked
  for; (b) t near 1 is the most common training time (Beta(1.5, 1) density is highest at t = 1), so this is
  in-distribution; t near 0 (x_t ≈ candidate) is rare in training (P(t < 0.1) ≈ 3 %). Logged in `docs/deviations.md`.
- Score = mean over 32 × 960 of (prediction − goal)². Pick the lowest. Ties: lowest candidate index (`np.argmin`,
  deterministic).
- Main-only and wrist-only scores are also logged (16 tokens each), **not** used for selection.

## 3. Goal features

- For each task: the mean over its **training** episodes of `pool_targets(last frame)` (the same pooling + LayerNorm
  as the world head's targets, from the attached cache, `IMAGE_TOKENS` rows). Train episodes come from
  `split_episodes(…, split_seed 0, 0.1)` as in training; val episodes and eval starts are never used.
- Keyed by instruction: a small committed file `configs/libero_goal_tasks.yaml` (dataset task_index → instruction,
  copied from `meta/tasks.parquet`; a laptop test checks it). Each job checks that all 10 env instructions are found
  exactly once.
- Why this is a reasonable goal for LIBERO-Goal: all 10 tasks start from the same scene with the same objects
  (start states differ only by small perturbations), so the last frames of one task's demos differ from each other
  mainly by small object offsets and arm pose, and differ across tasks by *which* object ended up *where*. The mean
  is a template of "this task done". A useful property: the MSE to the mean ranks candidates exactly like the average
  MSE to all of that task's training last frames (they differ by a constant), so selection does not depend on one
  arbitrary demo.
- Caveats (no change proposed): (i) the head predicts t+50, not the episode end; early in an episode no candidate
  reaches the goal in 50 steps, so the score acts as "progress toward the goal"; near the end it matches training
  directly (41 % of W's training targets were clamped to the episode's last frame). (ii) the wrist tokens depend on
  arm pose at the end, which varies across demos (hence the main/wrist split in the log). (iii) Features are
  layer-16 hidden states, not pixels.
- Report-only check: for each **val** episode's last frame, is the nearest goal template its own task's?
  (Accuracy over 44 episodes; chance 10 %.) Val frames are used only for this check, never to build goals.

## 4. Baseline and control

- **Main comparison: W's existing eval** (160/200). Picking one random candidate has the same distribution as W's
  single sample.
- **Control R8 (included, fits the budget):** same 8 candidates, same scoring and logging, but the executed candidate
  is drawn uniformly from a numpy generator seeded from the config (per episode: `pick_seed`, seed, task). Only the
  selection rule differs from WS8. It also gives the **unbiased** prediction error of the world head on the
  executed chunk (diagnostic 6), which is what the selection-bias comparison needs.

## 5. Pre-registered reading (written before any run)

- **WS8 (WS8_s0 + WS8_s1, 200 episodes) vs W (160/200)**, rates and Wilson 95 % CIs. A difference counts only if the
  CIs do not overlap; otherwise "no resolvable difference". For scale (Wilson arithmetic, not a result): WS8 would
  need **≥ 180/200 or ≤ 135/200** to count.
- Also: WS8 vs R8 (same rule), and R8 vs W. R8 vs W is expected to show no resolvable difference; if it does, the
  report flags a pipeline difference (W stays the main comparison as you specified, with that warning next to it).
- Seed spread shown: W_s0 80/100 vs W_s1 80/100 (and A_s0 82 vs A_s1 76). Per-task table WS8 / R8 / W.
- Any outcome is reported as is. No reruns, no extra seeds, no changes to N, t or the goal after seeing results.

## 6. Diagnostics (logged per replanning step, `results/wm_select/<run>_steps.csv`)

- All N scores, the chosen index and score, spread (max − min, std), main/wrist scores of the chosen candidate.
- **How different are the candidates:** mean pairwise RMS distance between the N chunks (normalised action units,
  all 50 steps and first 10 steps); **how different are their predicted futures:** mean pairwise MSE between the N
  predictions, compared with the head's own val error (0.0498). If the predicted futures differ by much less than
  the head's error, selection is choosing on noise.
- **Predicted vs realised:** at the next replanning the online backbone computes the actual frame's features anyway;
  pooled + LayerNorm-ed, they give the realised goal distance and the prediction error MSE(prediction, actual) of
  the executed candidate. (Not available when the episode ends mid-chunk.) Compared across R8 (no selection),
  WS8 and WS32: the chosen candidate's optimism = realised − predicted score.
- Per episode: mean chosen score and realised goal distance at the last replanning step, successful vs failed
  episodes (means and medians). The second also checks the goal itself: if the realised distance does not separate
  successes from failures, the goal template is a weak target.

## 7. Link to Project 2: N = 32 (decided now, before the main run)

- **WS32 is run**, if the probe's go rule (section 9) passes for N = 32. Budget: the three pair sessions are
  ~6.5 h of the new week's 30 h (section 9). Not conditional on WS8's results.
- Pre-registered: WS32 vs WS8 and WS32 vs W, same CI rule. Exploitation signature (described, not tested): if more
  selection pressure exploits world-model errors, as plain CEM did in dino-wm-reproduction, then the chosen
  candidate's prediction error and optimism grow from R8 → WS8 → WS32 while realised goal distance and success do not
  improve. Reported as means with standard errors over replanning steps.

## 8. Evaluation protocol

Project 1's protocol unchanged: LIBERO-Goal, 10 tasks × 10 episodes per model, episode e uses init state e and seed
1000 + e, final checkpoints only, full 50-step chunk then replan, Wilson 95 % CIs. Same `evaluate()` loop; the only
change there is an optional `policy.start_episode(task, ep)` / `end_episode(success)` hook for the step log
(W/A path unchanged, tested).

## 9. GPU cost

**Estimates (not results):** the expert is small (d 512, 6 layers); 8 or 32 candidates × 10 Euler steps + 1 world
pass per replanning step should add little to the ~70 s per episode, which is dominated by the simulator and the
backbone. Guess per pair session (two models at once, T4 x2): ~125 min for WS8, ~125 for R8, ~130 for WS32.
Total ≈ 6.5 h + probe.

**Probe first** (`scripts/wm_select_probe.py`, T4 x2, both GPUs at once, ~15–20 min): W_s0 on GPU 0, W_s1 on GPU 1;
task 0, episodes 0 and 3 (one success, one failure in W's logs for both seeds):
- **N = 1 reproduction check:** success and step count equal W's logged rows in `results/eval/W_s{0,1}.csv`.
- N = 8 and N = 32 on the same episodes: timed extra seconds per replanning step (CUDA-synchronised), peak GPU memory.
- Projected eval per 100 episodes = W's logged eval minutes + extra s/replan × W's number of replanning steps
  (from the step counts in its CSV) / 60.
- Goal-template check (section 3) and goal feature shapes / hash.
- **Go rule:** N = 1 reproduction passes, and projected eval ≤ 180 min per model for N = 8 (WS8, R8) and N = 32
  (WS32). Otherwise stop and report. Probe outcomes are used only for these checks and timing.

Runs: WS8 pair and R8 pair launched together (two sessions), then WS32 pair. Ledger rows for each.

## Tests before any GPU run

Laptop (`vla` env, numpy): goal-task file equals `meta/tasks.parquet`; **goal features use training episodes only**
(on the real low-dim table: the frames used are exactly the last frames of train episodes, none from val; on a
synthetic table with a fake cache: the mean matches a hand computation); **selection** picks the lowest score, ties
go to the lowest index, R8's pick is repeatable for the same seed.

Kaggle CPU session (torch, no GPU quota):
- **T1 N = 1 identity:** tiny random `WorldExpert` (fixed seed): actions from the selection policy with N = 1 are
  bit-identical to `Policy.chunk` for the same generator seed, over several replanning calls (the scoring generator
  does not touch the candidate generator).
- **T2 normalisation:** the clean chunk given to the world head equals the normalised actions the head saw in
  training: `normalize(executed raw chunk, checkpoint stats)` ≈ candidate (fp tolerance); stats are the train stats
  `WorldData` uses; `clean_pad` all False.
- **T3 scoring:** scores equal a hand-computed MSE to the goal; the N candidates share x_t and t; changing the shared
  ε changes no candidate generation.
- **T4 hook:** `evaluate()` path for A/W unchanged (existing tests) and full suite passes.

## Files

| File | Change |
|---|---|
| `minivla/wm_select.py` (new) | NumPy parts: goal frames, selection rule, R8's pick, candidate spread |
| `minivla/wm_policy.py` (new) | torch parts: goal features, scoring, `SelectPolicy` (subclass of `Policy`), step log |
| `minivla/eval_libero.py` | optional `start_episode` / `end_episode` hook calls |
| `configs/WS_select.yaml`, `configs/runs/{WS8,R8,WS32}_s{0,1}.yaml` | `select: {n, rule: min/random, score_t: 1.0, score_seed, pick_seed}`, checkpoint name |
| `configs/libero_goal_tasks.yaml` (new) | dataset task_index → instruction |
| `scripts/wm_select.py` (new) | Kaggle job: load checkpoint, goals, checks, eval, step log, run report |
| `scripts/wm_select_probe.py` (new) | the probe (section 9) |
| `scripts/make_wm_select_report.py` (new) | `results/wm_select.md` from the CSVs + ledger (numpy, laptop) |
| `tests/test_wm_select.py`, `tests/test_wm_policy.py` (new) | laptop tests; Kaggle CPU tests |
| `docs/gpu_ledger.md`, `docs/deviations.md` | ledger rows; deviations: t = 1 shared-noise query, instruction-keyed goals, mean of LayerNorm-ed goal tokens |

## Order

1. Approval → 2. code + laptop tests → 3. Kaggle CPU tests → 4. probe (GPU) → 5. go/no-go (section 9) →
6. WS8 + R8 pairs (together), then WS32 pair → 7. `results/wm_select.md`, ledger, commit on the branch.
Stop and report on any failed check.
