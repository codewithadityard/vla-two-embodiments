# Mini-VLA: one language-conditioned policy, two robots

A frozen SmolVLM2-500M backbone plus an action expert trained from scratch, evaluated closed-loop in simulation on LIBERO-Goal (Franka, 7-D actions) and Meta-World MT10 (Sawyer, 4-D actions).

## Results at a glance

<!-- BEGIN glance -->
- **Language:** with the instruction 77.0 % (95 % CI 72.6–80.9) vs. without 4.5 % (95 % CI 2.4–8.3).
- **Flow matching vs. L1:** 79.0 % (95 % CI 72.8–84.1) vs. 75.0 % (95 % CI 68.6–80.5); CIs overlap, not separable at this budget.
- **Two robots:** one policy (J_shared_s0) reached 81.0 % (95 % CI 72.2–87.5) on LIBERO-Goal and 60.0 % (95 % CI 50.2–69.1) on MT10, no resolvable difference from the single-robot models (A: 79.0 % (95 % CI 72.8–84.1); M_s0: 67.0 % (95 % CI 57.3–75.4); one seed).
- **World model (W, WS):** the auxiliary loss learned to predict (error 0.40x that of "nothing moves") but did not resolvably improve the actions: W 80.0 % (95 % CI 73.9–85.0) vs. A 79.0 % (95 % CI 72.8–84.1), at 1.5x the training time. Picking the best of 8 sampled chunks by predicted goal distance did not help either: WS8 79.0 % (95 % CI 72.8–84.1) vs. a random pick of the same 8 80.0 % (95 % CI 73.9–85.0), because the predictions barely depend on the action (their spread across candidates is roughly 40x below the world head's own error).
- **Reference row, not a competitor:** `lerobot/smolvla_libero` reached 80.0 % (95 % CI 71.1–86.7) under our eval protocol (one model, 100 episodes). It is not a competitor because it was pretrained on robot data (smolvla_base), fine-tuned on all four LIBERO suites, and its VLM was fine-tuned; our models use LIBERO-Goal only and a frozen backbone.
<!-- END glance -->

## Rollouts

Picked by a fixed rule written down in the plan before the evals: the first success and the first failure of A_s0 in its first eval (episodes 0–4), in episode order, and B_s0 at the same start state as A_s0's first success.

| A_s0, task 0 ep 0: success | A_s0, task 1 ep 3: failure | B_s0 (no language), task 0 ep 0: failure |
|---|---|---|
| ![A_s0 success](docs/media/A_s0_task0_ep0_success.gif) | ![A_s0 failure](docs/media/A_s0_task1_ep3_fail.gif) | ![B_s0 failure](docs/media/B_s0_task0_ep0_fail.gif) |
| "open the middle drawer of the cabinet" | "put the bowl on the stove" | "open the middle drawer of the cabinet" (instruction not given to the model) |

Built on free Kaggle T4 GPUs (weekly quota ~30 GPU-hours; every run's minutes are in [docs/gpu_ledger.md](docs/gpu_ledger.md)), with seeded runs, fixed-checkpoint evaluation and Wilson 95 % CIs. Project 2, a reproduction of DINO-WM's Wall planning with the official checkpoint, has its own repo: [dino-wm-reproduction](https://github.com/codewithadityard/dino-wm-reproduction).

Every number below is copied by a script (`scripts/make_readme.py`) from the result files that the Kaggle runs wrote. Every deviation from the papers or the plan is logged in [docs/deviations.md](docs/deviations.md), and every GPU minute is in [docs/gpu_ledger.md](docs/gpu_ledger.md).

## Headline (Project 1)

<!-- BEGIN headline -->
- **Language is what makes the policy work.** With the instruction (A and C pooled): 308/400 = 77.0 % (95 % CI 72.6–80.9). Without it (B, flow matching): 9/200 = 4.5 % (95 % CI 2.4–8.3).
- **Flow matching vs. L1 regression: no resolvable difference.** A (flow): 158/200 = 79.0 % (95 % CI 72.8–84.1); C (L1): 150/200 = 75.0 % (95 % CI 68.6–80.5). Difference +4.0 points; the CIs overlap. With 200 episodes per config, differences of this size cannot be separated from noise.
<!-- END headline -->

## Project 1: what was built

- **Backbone (frozen):** [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) at a pinned revision. It uses the first 16 of its 32 language-model layers, as `lerobot/smolvla_base` does.
  - Inputs: the main and wrist cameras (64 tokens each) and the instruction.
  - Features are computed once and cached in fp16: 134 prefix tokens per frame, 14.3 GB in total ([results/m2_cache.md](results/m2_cache.md)).
  - Cached features match an online forward pass (min cosine 0.99999 on 10 frames).
- **Action expert (from scratch):** a 6-layer transformer decoder (width 512, 8 heads).
  - It cross-attends to the backbone tokens plus one 8-D robot-state token.
  - It outputs a chunk of 50 × 7-D actions.
- **Heads:**
  - *Flow matching*, as in SmolVLA/π0: linear path, velocity prediction, time drawn from Beta(1.5, 1), 10 Euler steps at inference. A CPU toy test checks it on a 2-D two-cluster distribution ([results/flow_toy.md](results/flow_toy.md)).
  - *L1 regression*: the same expert with a direct output.
- **Training:** the same for all six models.
  - 19,047 steps at batch 64, AdamW with SmolVLA's settings (lr 1e-4, betas 0.9/0.95), 1,000 warm-up steps, then cosine decay to 2.5e-6.
  - fp16 autocast, gradient clipping at 10.
  - About 50 minutes per model on a T4, with two models trained at once, one per GPU.
- **Evaluation:** closed loop in LIBERO-Goal, with the same rules as `lerobot-eval`.
  - All 10 tasks × 10 episodes per model, at most 300 steps per episode.
  - Each predicted 50-step chunk is executed in full, then the model re-plans.
  - Episode *e* always uses start state *e* and seed 1000 + *e*, so every model sees the same 100 episodes.
  - Only the final checkpoint is evaluated; no checkpoint is ever chosen by eval results. Intervals are Wilson 95 % CIs.
- **Ablation:**
  - **A** = language + flow matching.
  - **B** = no language (empty instruction) + flow matching.
  - **C** = language + L1 regression.
  - Each uses seeds 0 and 1.

## Results (Project 1)

Per config (two seeds pooled, 200 episodes each):

<!-- BEGIN per_config -->
| Config | Successes | Rate (%) | Wilson 95 % CI (%) |
|---|---|---|---|
| A: language + flow matching | 158/200 | 79.0 | 72.8–84.1 |
| B: no language + flow matching | 9/200 | 4.5 | 2.4–8.3 |
| C: language + L1 regression | 150/200 | 75.0 | 68.6–80.5 |
<!-- END per_config -->

Per model (100 episodes each):

<!-- BEGIN per_model -->
| Run | Successes | Rate (%) | Wilson 95 % CI (%) |
|---|---|---|---|
| A_s0 | 82/100 | 82.0 | 73.3–88.3 |
| A_s1 | 76/100 | 76.0 | 66.8–83.3 |
| B_s0 | 5/100 | 5.0 | 2.2–11.2 |
| B_s1 | 4/100 | 4.0 | 1.6–9.8 |
| C_s0 | 75/100 | 75.0 | 65.7–82.5 |
| C_s1 | 75/100 | 75.0 | 65.7–82.5 |
<!-- END per_model -->

Per task (successes, seeds pooled):

<!-- BEGIN per_task -->
| Task | A | B | C |
|---|---|---|---|
| 0: open the middle drawer of the cabinet | 14/20 | 0/20 | 14/20 |
| 1: put the bowl on the stove | 17/20 | 3/20 | 18/20 |
| 2: put the wine bottle on top of the cabinet | 15/20 | 3/20 | 18/20 |
| 3: open the top drawer and put the bowl inside | 17/20 | 0/20 | 17/20 |
| 4: put the bowl on top of the cabinet | 19/20 | 3/20 | 15/20 |
| 5: push the plate to the front of the stove | 18/20 | 0/20 | 17/20 |
| 6: put the cream cheese in the bowl | 12/20 | 0/20 | 7/20 |
| 7: turn on the stove | 17/20 | 0/20 | 18/20 |
| 8: put the bowl on the plate | 17/20 | 0/20 | 13/20 |
| 9: put the wine bottle on the rack | 12/20 | 0/20 | 13/20 |
<!-- END per_task -->

Full table: [results/ablation_table.md](results/ablation_table.md). Per-episode results: [results/eval/](results/eval/). Per-run reports with their checks: [results/runs/](results/runs/).

**How to read A vs. C.** A is a few points ahead of C, but the two confidence intervals overlap widely, and the two seeds of A differ by about as much as A and C do. This is a null result at this budget: the experiment cannot tell the two heads apart. It is *not* evidence that they are equal.

<!-- BEGIN modality -->
**Why flow matching ≈ L1 here (post-hoc analysis, added after the results; not a headline result).** Flow matching should beat L1 regression when the demos contain several distinct ways of doing a task. We aligned each task's demos by normalized path length and, at 10 matched points, fitted 1 vs. 2 clusters to the hand positions, under a rule fixed before looking at the data (2 clusters must win on BIC, be far apart, each hold a real share of the demos and be clearly separated, at 3 or more consecutive points).

**1 of 10 tasks multimodal under the pre-registered rule** (4 conditions, X = 5 cm). Without condition 4 (Ashman's D, descriptive only): 1 of 10.

Post-hoc check added after seeing the data (section "Task 5 route check"): task 5's split is **ALIGNMENT ARTIFACT** (smaller cluster's median distance to the main route 2.61 cm, threshold 5 cm).

So in hand position no task shows two distinct routes, which is consistent with A and C not being resolvably different. Limits: hand position only (modes in wrist rotation or gripper timing would not be detected); the thresholds are choices; this explains why a large A–C gap was not expected, not that the gap is zero. Details: [results/modality_check.md](results/modality_check.md).
<!-- END modality -->

### Reference row: `lerobot/smolvla_libero`

The released SmolVLA LIBERO checkpoint, run through our own eval loop on the same 100 episodes as every model above. It is there to anchor the numbers, not to be beaten. Plan and checks: [docs/smolvla_ref_plan.md](docs/smolvla_ref_plan.md).

<!-- BEGIN smolvla_ref -->
**Reference row, not a competitor: lerobot/smolvla_libero was pretrained on robot data (smolvla_base), fine-tuned on all four LIBERO suites, and its VLM was fine-tuned; our models use LIBERO-Goal only and a frozen backbone.**

Protocol (all rows): 10 tasks x 10 episodes per model, start state e, seed 1000+e, max 300 steps, MuJoCo 3.8.1, success = the simulator's flag, whole 50-step chunk then replan, cameras 256x256. The reference is one model (100 episodes); A, B, C, W pool two seeds (200 episodes).

| Model | Successes | Rate (%) | Wilson 95 % CI (%) |
|---|---|---|---|
| SmolVLA reference (`lerobot/smolvla_libero`) | 80/100 | 80.0 | 71.1–86.7 |
| A: language + flow matching | 158/200 | 79.0 | 72.8–84.1 |
| B: no language + flow matching | 9/200 | 4.5 | 2.4–8.3 |
| C: language + L1 regression | 150/200 | 75.0 | 68.6–80.5 |
| W: A + world-model loss | 160/200 | 80.0 | 73.9–85.0 |

**Published vs measured (an estimate of the setup effect, not a measurement)**

- Published: **92 %** (SmolVLA paper (Shukor et al., arXiv 2506.01844 v1), Table 2, SmolVLA (0.45B), LIBERO Goal).
- Measured here: **80.0 %** (80/100), MuJoCo 3.8.1; difference +12.0 points (published minus measured).
- Not the same setup, so the gap mixes several effects, not only the simulator version:
  - different model: 100,000 steps x batch 64 on physical-intelligence/libero, VLM frozen (this checkpoint: 25,000 x 32 on lerobot/libero, VLM fine-tuned)
  - replans after every executed action (here: 50-action chunks)
  - 10 trials per task; seeds, MuJoCo version and step limit not stated in the main text

Checks of the runs: `results/smolvla_ref_probe.md` (K0-K3, probe), `results/runs/smolvla_ref.md` (full run).

Full report, with per-task results: [results/smolvla_ref.md](results/smolvla_ref.md).
<!-- END smolvla_ref -->

## Extension: two embodiments (Meta-World MT10)

Plan: [docs/p3_metaworld_plan.md](docs/p3_metaworld_plan.md); data report: [docs/data_report_metaworld.md](docs/data_report_metaworld.md). Every deviation is in the P3 part of [docs/deviations.md](docs/deviations.md).

**Questions.**
- Does one action expert trained on both robots work on both, or does sharing hurt one of them (transfer vs. interference)?
- Which action-head design handles two robots with different state and action sizes better?

**Data.**
- `lerobot/metaworld_mt50`, restricted to the MT10 tasks (picked through the instruction-to-task mapping in [results/p3_0b_probe.md](results/p3_0b_probe.md)).
- Demos that never reach success are left out before the train/val split; actions are clipped to the simulator's bounds before the normalization stats are computed.
- Meta-World has one camera. The backbone still sees two images (the second one black, so the prefix layout matches LIBERO's), and the black image's tokens are left out when the cache is written.

**Models.** All use config A's recipe: language + flow matching, the same frozen backbone, expert size, optimiser and schedule shape. Only the final checkpoint is evaluated.
- **M_s0 (single robot):** MT10 only, the same number of steps as A.
- **J_shared_s0 (shared padded head + embodiment token):** one state input and one action output, padded to LIBERO's sizes. The padded values are exactly zero everywhere the expert sees them, including the noisy action input of every flow step, and the loss ignores them. A learned token per robot is added to the expert's memory.
- **J_sep_s0 (separate heads):** a shared expert trunk with a per-robot state projection, noisy-action projection and action output; no padding and no embodiment token.
- Both joint models train for twice A's steps on batches that are half LIBERO, half MT10, so each robot gets about as many samples as its single-robot model. Each robot keeps its own split and normalization stats.
- Both use one token layout: MT10's stored tokens go back to their LIBERO positions, and the left-out positions are masked.

**Evaluation.**
- MT10: LeRobot's `MetaworldEnv`, every MT10 task, with the episode count, reset seeds and chunk execution of Project 1's protocol.
- LIBERO-Goal: exactly Project 1's protocol, so the joint models compare directly with A_s0 and A_s1.

**M_s0 and the baseline gate.** The gate rule was written in the plan before the MT10 cache was built; rule, per-task counts and verdict are copied from M_s0's run report.

<!-- BEGIN mw_baseline -->
**M_s0 (MT10 only, config A's recipe), final checkpoint: 67/100 = 67.0 % (95 % CI 57.3–75.4).** Report with all checks: [results/runs/M_s0.md](results/runs/M_s0.md).

Joint models only if >= 6/10 successes on at least 4 of the 7 easy MT10 tasks.

| Easy task | Successes |
|---|---|
| button-press-topdown-v3 | 10/10 |
| door-open-v3 | 10/10 |
| drawer-close-v3 | 10/10 |
| drawer-open-v3 | 7/10 |
| reach-v3 | 2/10 |
| window-close-v3 | 7/10 |
| window-open-v3 | 5/10 |

**Gate: PASS** (5 of 7 easy tasks at >= 6/10).
<!-- END mw_baseline -->

### Joint models: results

<!-- BEGIN joint -->
Both robots, final checkpoints. Success rate with 95% confidence interval in brackets:

| Model | Trained on | LIBERO-Goal (Franka, 7-D) | MT10 (Sawyer, 4-D) |
|---|---|---|---|
| A (2 seeds, pooled) | LIBERO only | **79.0%** (72.8–84.1) | – |
| M (1 seed) | MT10 only | – | **67.0%** (57.3–75.4) |
| Joint, shared head (1 seed) | both | **81.0%** (72.2–87.5) | **60.0%** (50.2–69.1) |
| Joint, separate heads (1 seed) | both | **75.0%** (65.7–82.5) | **64.0%** (54.2–72.7) |

Each model is compared only with the single-robot model on the same robot; the two columns are different tasks and are not averaged.

Meta-World MT10 (final checkpoints):

| Model | Successes | Rate (%) | Wilson 95 % CI (%) |
|---|---|---|---|
| M_s0 | 67/100 | 67.0 | 57.3–75.4 |
| J_shared_s0 | 60/100 | 60.0 | 50.2–69.1 |
| J_sep_s0 | 64/100 | 64.0 | 54.2–72.7 |

LIBERO-Goal (final checkpoints; A from Project 1, same eval protocol and episodes):

| Model | Successes | Rate (%) | Wilson 95 % CI (%) |
|---|---|---|---|
| A_s0 | 82/100 | 82.0 | 73.3–88.3 |
| A_s1 | 76/100 | 76.0 | 66.8–83.3 |
| A (A_s0 + A_s1) | 158/200 | 79.0 | 72.8–84.1 |
| J_shared_s0 | 81/100 | 81.0 | 72.2–87.5 |
| J_sep_s0 | 75/100 | 75.0 | 65.7–82.5 |

Comparisons fixed in the plan before any eval, read as in Project 1 (a difference counts only if the Wilson 95 % CIs do not overlap):

- **J_shared_s0 (shared padded head + embodiment token)**
  - MT10, transfer or interference: J_shared_s0 vs. M_s0: -7.0 points; the CIs overlap: no resolvable difference.
  - LIBERO, transfer or interference: J_shared_s0 vs. A (two seeds pooled): +2.0 points; the CIs overlap: no resolvable difference.
- **J_sep_s0 (separate heads)**
  - MT10, transfer or interference: J_sep_s0 vs. M_s0: -3.0 points; the CIs overlap: no resolvable difference.
  - LIBERO, transfer or interference: J_sep_s0 vs. A (two seeds pooled): -4.0 points; the CIs overlap: no resolvable difference.
- **Head design**: MT10: J_shared_s0 vs. J_sep_s0: -4.0 points; the CIs overlap: no resolvable difference. LIBERO: J_shared_s0 vs. J_sep_s0: +6.0 points; the CIs overlap: no resolvable difference.
- Seed spread for scale: A_s0 vs. A_s1 differ by +6.0 points. The joint models have one seed each.

Per task, MT10:

| Task | M_s0 | J_shared_s0 | J_sep_s0 |
|---|---|---|---|
| button-press-topdown-v3: Press a button from the top | 10/10 | 10/10 | 10/10 |
| door-open-v3: Open a door with a revolving joint | 10/10 | 9/10 | 10/10 |
| drawer-close-v3: Push and close a drawer | 10/10 | 10/10 | 10/10 |
| drawer-open-v3: Open a drawer | 7/10 | 7/10 | 7/10 |
| peg-insert-side-v3: Insert a peg sideways | 4/10 | 2/10 | 2/10 |
| pick-place-v3: Pick and place a puck to a goal | 3/10 | 2/10 | 3/10 |
| push-v3: Push the puck to a goal | 9/10 | 8/10 | 7/10 |
| reach-v3: Reach a goal position | 2/10 | 2/10 | 2/10 |
| window-close-v3: Push and close a window | 7/10 | 5/10 | 7/10 |
| window-open-v3: Push and open a window | 5/10 | 5/10 | 6/10 |

Per task, LIBERO-Goal (A: two seeds pooled):

| Task | A | J_shared_s0 | J_sep_s0 |
|---|---|---|---|
| 0: open the middle drawer of the cabinet | 14/20 | 8/10 | 8/10 |
| 1: put the bowl on the stove | 17/20 | 10/10 | 8/10 |
| 2: put the wine bottle on top of the cabinet | 15/20 | 9/10 | 9/10 |
| 3: open the top drawer and put the bowl inside | 17/20 | 9/10 | 9/10 |
| 4: put the bowl on top of the cabinet | 19/20 | 7/10 | 9/10 |
| 5: push the plate to the front of the stove | 18/20 | 7/10 | 9/10 |
| 6: put the cream cheese in the bowl | 12/20 | 7/10 | 5/10 |
| 7: turn on the stove | 17/20 | 9/10 | 9/10 |
| 8: put the bowl on the plate | 17/20 | 8/10 | 8/10 |
| 9: put the wine bottle on the rack | 12/20 | 7/10 | 1/10 |

Run reports (checks, training time, memory, LIBERO asset download): [results/runs/J_shared_s0.md](results/runs/J_shared_s0.md), [results/runs/J_sep_s0.md](results/runs/J_sep_s0.md).
<!-- END joint -->

## Experiment W: auxiliary world-model loss

W is config A plus one training-only objective: 32 extra decoder queries predict the backbone's pooled image features of frame t+50 (clamped to the episode end), seeing the observation and the true action chunk. Action queries cannot see these queries or the true actions, and both are dropped at eval, so W computes actions exactly as A does. Same seeds, steps, data and eval protocol as A. Plan and pre-registered reading rule (a difference counts only if the CIs do not overlap): [docs/world_loss_plan.md](docs/world_loss_plan.md).

<!-- BEGIN world -->
| Config | Successes | Rate (%) | Wilson 95 % CI (%) |
|---|---|---|---|
| A: language + flow matching | 158/200 | 79.0 | 72.8–84.1 |
| W: A + world-model loss | 160/200 | 80.0 | 73.9–85.0 |

**No resolvable difference**: the W and A confidence intervals overlap.

- **The world head did learn:** on the fixed val subset its error is 0.40x that of "nothing moves" (the current frame as the prediction), 0.35x on rows where t+50 is inside the episode (mean of the two seeds).
- **Cost:** 1.5x A's training time per step; eval cost unchanged.
- Full report: [results/world_loss.md](results/world_loss.md).
<!-- END world -->

Why the extra loss may not have helped. These are untested hypotheses, not results:
- **Frozen backbone:** the world loss can only reshape the small action expert, not the image features, which already hold what predicts the future.
- **The world head sees the true actions:** much of its prediction can come from "these actions lead to this scene", which may teach the shared layers little that helps the action queries (they never see those actions).
- **The bottleneck may be elsewhere:** the failures concentrate in fine grasping tasks (cream cheese, wine bottle on the rack), which predicting the coarse future scene may not help.
- **Too few episodes:** an effect of a few points would not be resolvable with 200 episodes per config.

## Experiment WS: imagine before acting

No training: W's final checkpoints (W_s0, W_s1). At each replanning step, N candidate chunks are sampled from W's flow head, W's world head predicts the image features 50 steps ahead for each, and **WS** executes the candidate whose prediction is closest to the task's goal features (the mean of the training demos' last frames). **R8**, the control, executes a random one of the same 8 candidates. Same eval protocol and episodes as A and W. Plan and pre-registered reading rule (a difference counts only if the CIs do not overlap): [docs/wm_select_plan.md](docs/wm_select_plan.md).

<!-- BEGIN ws -->
| Arm | Successes | Rate (%) | Wilson 95 % CI (%) |
|---|---|---|---|
| W: one sample per step (existing eval) | 160/200 | 80.0 | 73.9–85.0 |
| WS8: lowest predicted goal distance of 8 | 158/200 | 79.0 | 72.8–84.1 |
| R8: random pick of the same 8 (control) | 160/200 | 80.0 | 73.9–85.0 |
| WS32: lowest predicted goal distance of 32 | 152/200 | 76.0 | 69.6–81.4 |

Pre-registered reading:

- WS8 vs W: **no resolvable difference** (CIs overlap).
- WS8 vs R8: **no resolvable difference** (CIs overlap).
- R8 vs W: **no resolvable difference** (CIs overlap).
- WS32 vs WS8: **no resolvable difference** (CIs overlap).
- WS32 vs W: **no resolvable difference** (CIs overlap).

- **The predictions barely depend on the action:** the predicted futures of different candidate chunks differ by 0.0012 on average (pairwise MSE, WS8), roughly 40x less than the world head's own val error (0.0498 / 0.0499, W_s0 / W_s1), so ranking the candidates by predicted goal distance chooses almost on noise.
- Full report, with per-task results and per-step diagnostics: [results/wm_select.md](results/wm_select.md).
<!-- END ws -->

## Limitations

- **Simulator version:** Kaggle runs MuJoCo 3.8.1, while published LIBERO numbers use MuJoCo 2.3.7. Our success rates are not directly comparable to published ones.
- **Frozen backbone:** `smolvla_libero` fine-tunes the VLM. Ours is frozen with cached features, so there is no image augmentation. The prefix is also causal, with images placed before the instruction, so image features never see the instruction ([docs/deviations.md](docs/deviations.md)).
- **Meta-World extension:** one seed per model (M_s0, J_shared_s0, J_sep_s0), so seed-to-seed spread is only known from Project 1's A_s0/A_s1. The memory-mapped caches had to be warmed into RAM for speed, and the joint run downloads LIBERO's scene assets on the GPU; both are logged in [docs/deviations.md](docs/deviations.md).
- **Two seeds per config, 100 episodes per model:** a per-config CI is about ±6 points and a per-model CI about ±8–9 points, too wide to resolve A vs. C.
- **Small, budget-limited training:** a small expert, one fixed step count, and only the final checkpoint.

## Next steps

1. **A second seed for the joint models (plan step P3-4),** if their results fall within each other's CIs and the budget allows.
2. **LoRA on the backbone.** Feasibility run 2 measured 3.39 GB peak GPU memory and 0.544 s/step at batch 16 on a T4 ([results/feasibility_run2.md](results/feasibility_run2.md)), so it fits the hardware.
3. **A world model whose predictions depend on the action.** Experiment WS tried world-model action selection and found that W's world head predicts nearly the same future for every candidate chunk, so selecting with it cannot help. Selection or planning first needs a world model in which different actions lead to different predicted futures, like the action-conditioned DINO-WM used for planning in Project 2 ([dino-wm-reproduction](https://github.com/codewithadityard/dino-wm-reproduction)). Project 2 also showed the risk on the other side: optimising harder against a world model can exploit its errors.

## Reproduce

All heavy work runs on Kaggle through `notebooks/runner.ipynb`. The runner clones this repo at a commit, installs pinned packages, runs one script and prints a summary. `scripts/kaggle_run.py` pushes and reads these runs with the Kaggle CLI.

| Step | Command (on Kaggle) |
|---|---|
| Feature cache | `python -m scripts.build_cache` |
| Checks before training | `python -m scripts.m34_checks`, `python -m scripts.flow_toy` (CPU) |
| Train + evaluate two models at once | `python -m scripts.run_pair configs/runs/A_s1.yaml configs/runs/B_s0.yaml` |
| Extra episodes for an existing checkpoint | `python -m scripts.eval_topup` |
| Meta-World: dataset report (CPU, no install step) | `python -m scripts.data_report_mw` |
| Meta-World: simulator checks, MT10 split and stats (GPU) | `python -m scripts.p3_0b_probe` |
| Meta-World: cache inputs (CPU): MT10 rows, low-dim table, offline backbone | `python -m scripts.p3_1_data` |
| Meta-World: feature cache (T4 x2) | `python -m scripts.p3_1_cache` |
| Meta-World: M_s0 train + MT10 eval + gate | `python -m scripts.train_eval_mw configs/runs/M_s0.yaml` |
| Joint models: train both at once, then evaluate each on MT10 and LIBERO-Goal (T4 x2) | `python -m scripts.run_pair --module scripts.train_eval_joint configs/runs/J_shared_s0.yaml configs/runs/J_sep_s0.yaml` |

The Meta-World GPU steps download nothing: their inputs are earlier runs' outputs, attached with `--kernel-source` / `--dataset` in `scripts/kaggle_run.py`. The cache build takes the cache-inputs output; M_s0 takes the cache-inputs and cache outputs; the joint run takes those two plus the LIBERO cache and the LIBERO-Goal low-dim table. The rows in [docs/gpu_ledger.md](docs/gpu_ledger.md) name the exact inputs of each run.

These two run on the laptop:
- `python -m scripts.make_results_table` builds the results table.
- `python -m scripts.make_readme` fills this README's generated blocks.

Configs: [configs/base.yaml](configs/base.yaml) plus one file per run in [configs/runs/](configs/runs/). Plan: [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md). Data report: [docs/data_report.md](docs/data_report.md).
