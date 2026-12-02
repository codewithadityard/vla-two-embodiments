# vla-two-embodiments

A one-week robot-learning study on a fixed budget: free Kaggle T4 GPUs, about 30 GPU-hours, plus a laptop for code only.

1. **Project 1 (main): a mini vision-language-action policy on LIBERO-Goal.** It uses a frozen SmolVLM2-500M backbone and a small action expert trained from scratch. The ablation asks two questions: does language matter, and does flow matching beat L1 regression?
2. **Extension of Project 1: two embodiments.** One policy for LIBERO-Goal (Franka) and Meta-World MT10 (Sawyer), with two action-head designs, compared against single-robot models.
3. **Project 2: DINO-WM on the Wall task.** This is a *reproduction of evaluation and planning with the official checkpoint; training not reproduced.*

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

## Rollouts

Picked by a fixed rule written down in the plan before the evals: the first success and the first failure of A_s0 in episode order, and B_s0 at the same start state as A_s0's first success.

| A_s0, task 0 ep 0: success | A_s0, task 1 ep 3: failure | B_s0 (no language), task 0 ep 0: failure |
|---|---|---|
| ![A_s0 success](docs/media/A_s0_task0_ep0_success.gif) | ![A_s0 failure](docs/media/A_s0_task1_ep3_fail.gif) | ![B_s0 failure](docs/media/B_s0_task0_ep0_fail.gif) |
| "open the middle drawer of the cabinet" | "put the bowl on the stove" | "open the middle drawer of the cabinet" (instruction not given to the model) |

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
_Joint runs J_shared_s0 and J_sep_s0 (`vla-p3-3-joint`) have not finished. This block is filled by `python -m scripts.make_readme` from `results/eval/J_*_s0_mt10.csv` and `results/eval/J_*_s0_libero.csv`, which the run writes only when its eval is complete._
<!-- END joint -->

## Project 2: DINO-WM on Wall

**Reproduction of evaluation and planning with the official checkpoint; training not reproduced.**

- Code and checkpoint: the official [DINO-WM](https://github.com/gaoyuezhou/dino_wm) repo (pinned commit) and its released Wall checkpoint (epoch 65).
- Setup: run in the repo's own Python 3.9 / torch 2.3 environment.
- What was compared: MPC-CEM (paper Table 1) and plain open-loop CEM (paper Table 8), each on the same 50 start/goal pairs with seed 99.
- Success rule: the final position is within 4.5 of the goal, computed from simulator states.
- The image decoder is not loaded. It only draws comparison plots and does not fit a 16 GB T4.
- Our own training was dropped: one epoch takes about 2.5 h on a T4, and the official validation loop runs out of memory at batch 128 ([results/p2_r2.md](results/p2_r2.md)).

<!-- BEGIN p2 -->
**MPC-CEM: 46/50 (92%, CI 81.2–96.8) after 4 MPC iterations, stopped by our time limit; the paper reports 0.96; the intervals are consistent.**

| Planner | Successes | Rate (%) | Wilson 95 % CI (%) | Paper | Stopped |
|---|---|---|---|---|---|
| MPC-CEM (plan_wall.yaml) | 46/50 | 92.0 | 81.2–96.8 | 0.96 (Table 1) | after 4 MPC iterations (our 300-min limit; ~75 min per iteration on a T4) |
| Plain CEM, open loop (conf/planner/cem.yaml) | 14/50 | 28.0 | 17.5–41.7 | 0.74 (Table 8) | after the 30 CEM optimisation steps (finished; 190.8 min) |

- Cumulative successes after MPC iterations 1–4: 27, 44, 46, 46 of 50. The paper's 0.96 lies inside our CI.
- The paper does not state its iteration limit (checked in `results/p2_r3.md`), so "after 4 iterations" is our stopping point, not the paper's.
- **Plain CEM does not reproduce (28% vs 0.74). The cause is not known.** Hypotheses from `results/p2_cem_investigation.md`, in its order; none is confirmed:
  1. Goal reachability: `random_state` goals may not be reachable in the 25 env steps an open-loop plan executes. In our MPC-CEM run, 27 of 50 pairs reached the goal within the first 25 steps. The paper does not state its goal source or horizon.
  2. More CEM optimisation steps lowered real success (0.58 at step 9, 0.28 at step 30). Measured, but even 0.58 is below 0.74, so it cannot explain the gap alone.
  3. The released checkpoint is from epoch 65, not 100. MPC's replanning can compensate for a weaker model; single-shot CEM cannot.
  4. Table 8's sample count and top-K are not stated; we ran the repo's 300 and 30.
  5. Success may be counted at any step in the paper, but only at the final step in the code.
- Plain CEM: 14/50 (28%, CI 17.5–41.7); the paper's 0.74 is outside our CI. CPU-only comparison of paper, repo and our run: `results/p2_cem_investigation.md`. Run `vla-p2-r3cem` (commit `d158e21`, fixed settings: cem.yaml merged as the official sweep does; `results/p2_r3_cem.md`). The official `final_eval/success_rate` is 0.28.
- The official code also evaluates after every CEM step (`eval_every: 1`). The rate was 0.0, 0.02, 0.24, 0.48, 0.46, 0.44, 0.48, 0.52, 0.58, 0.54 over steps 1–10, identical to MPC-CEM's first iteration (same pairs, same optimisation). It peaked at 0.58 (step 9) and fell to 0.28 by step 30: more optimisation steps lowered the real success rate. We report the final step, per the protocol, and do not pick a step by its result.
<!-- END p2 -->

Open-loop prediction error vs. horizon of the official checkpoint (1–9 model steps, 192 held-out trajectories, with a "nothing moves" baseline): [results/p2_r4.md](results/p2_r4.md).

Spec: [docs/p2_spec.md](docs/p2_spec.md).

## Limitations

- **Simulator version:** Kaggle runs MuJoCo 3.8.1, while published LIBERO numbers use MuJoCo 2.3.7. Our success rates are not directly comparable to published ones.
- **Frozen backbone:** `smolvla_libero` fine-tunes the VLM. Ours is frozen with cached features, so there is no image augmentation. The prefix is also causal, with images placed before the instruction, so image features never see the instruction ([docs/deviations.md](docs/deviations.md)).
- **Meta-World extension:** one seed per model (M_s0, J_shared_s0, J_sep_s0), so seed-to-seed spread is only known from Project 1's A_s0/A_s1. The memory-mapped caches had to be warmed into RAM for speed, and the joint run downloads LIBERO's scene assets on the GPU; both are logged in [docs/deviations.md](docs/deviations.md).
- **Two seeds per config, 100 episodes per model:** a per-config CI is about ±6 points and a per-model CI about ±8–9 points, too wide to resolve A vs. C.
- **Small, budget-limited training:** a small expert, one fixed step count, and only the final checkpoint.
- **Project 2:** our own training was not reproduced, the decoder plots are missing, MPC-CEM was stopped by our time limit after 4 MPC iterations, plain CEM did not reproduce the paper's 0.74, and 50 start/goal pairs give wide CIs.

## Next steps

1. **A second seed for the joint models (plan step P3-4),** if their results fall within each other's CIs and the budget allows.
2. **LoRA on the backbone.** Feasibility run 2 measured 3.39 GB peak GPU memory and 0.544 s/step at batch 16 on a T4 ([results/feasibility_run2.md](results/feasibility_run2.md)), so it fits the hardware.
3. **World-model action selection.** Sample N action chunks from the flow head and score them with a learned world model, DINO-WM-style. This links the two projects.

## Reproduce

All heavy work runs on Kaggle through `notebooks/runner.ipynb`. The runner clones this repo at a commit, installs pinned packages, runs one script and prints a summary. `scripts/kaggle_run.py` pushes and reads these runs with the Kaggle CLI.

| Step | Command (on Kaggle) |
|---|---|
| Feature cache | `python -m scripts.build_cache` |
| Checks before training | `python -m scripts.m34_checks`, `python -m scripts.flow_toy` (CPU) |
| Train + evaluate two models at once | `python -m scripts.run_pair configs/runs/A_s1.yaml configs/runs/B_s0.yaml` |
| Extra episodes for an existing checkpoint | `python -m scripts.eval_topup` |
| Project 2 planning | `python -m scripts.p2_run r3` |

These two run on the laptop:
- `python -m scripts.make_results_table` builds the results table.
- `python -m scripts.make_readme` fills this README's generated blocks.

Configs: [configs/base.yaml](configs/base.yaml) plus one file per run in [configs/runs/](configs/runs/). Plan: [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md). Data report: [docs/data_report.md](docs/data_report.md).
