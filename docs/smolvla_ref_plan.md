# Reference row: `lerobot/smolvla_libero` under the Project 1 protocol (branch `exp/smolvla-ref`)

Status: **approved 2026-12-08**: D1 = 256×256, D2 = the proposed wording, plus check K0 (observations) and the 300 GPU-min stop rule. **Done and merged into `main` on 2026-12-08** (user: "merge"). Result: `results/smolvla_ref.md` (reference, not a competitor: 80/100 = 80.0 %, Wilson 71.1–86.7).

**Question.** What does the official, pretrained `lerobot/smolvla_libero` score under *exactly* our LIBERO-Goal
eval protocol? No training. This is a **reference row, not a competitor**: it starts from `lerobot/smolvla_base`
(pretrained on community robot data), was fine-tuned on all four LIBERO suites (we use LIBERO-Goal only), and
fine-tuned its VLM (ours is frozen with cached features). That sentence goes wherever the number is reported.

Facts this plan relies on (read on 2026-12-08 from the pinned files, not from memory):
- Checkpoint `lerobot/smolvla_libero` @ `a24f1f380461b665158d52acd140152c79e8b36d` (feasibility run, `notebooks/00_feasibility.ipynb`).
  - `config.json`: `n_action_steps: 50`, `chunk_size: 50`, `num_steps: 10`, `use_amp: false`, `n_obs_steps: 1`,
    inputs `observation.images.camera1/camera2` (3×256×256) + 8-D state, `max_action_dim` 32.
  - `train_config.json`: `pretrained_path: lerobot/smolvla_base`, dataset `lerobot/libero` (no revision pinned),
    **25,000 steps × batch 32**, `train_expert_only: false`, `freeze_vision_encoder: false`, image transforms off,
    rename map `{image → camera1, image2 → camera2}` (same as the feasibility run's).
  - Model card (`README.md`): no success rates.
- **Wording note for the user:** "trained longer" is not what the logs say. It ran 25,000 steps × 32 = 0.80 M samples
  over 4 suites; our A ran 19,047 × 64 = 1.22 M samples on LIBERO-Goal only. Proposed wording everywhere:
  *"pretrained on robot data (smolvla_base), fine-tuned on all four LIBERO suites, VLM fine-tuned"*. Please confirm.
- LeRobot pin `b07adcc5…` (requirements-kaggle.txt), MuJoCo 3.8.1 (feasibility run 1).
- `lerobot-eval` at the pin (`scripts/lerobot_eval.py`, `sim/integrations/libero.py`): with `--eval.batch_size=1` and
  `--seed=S`, episode e of a task gets init state e (`init_state_id` starts at 0, +1 per reset) and seed S + e.
  So `--seed=1000` gives our start states and seeds. **But** its env config renders cameras at **360×360**
  (`LiberoEnvConfig.observation_height/width`), while our loop (`minivla/eval_libero.py`) uses `LiberoEnv`'s
  default **256×256**, for A, B, C, W. Everything else matches (300 steps, 10 no-op steps, control 20 Hz,
  relative control, hard reset, success = `info["is_success"]`).

## 1. Model and preprocessing

- `lerobot/smolvla_libero` @ `a24f1f38…`, rename map as above, fp32 (its `use_amp: false`), device cuda.
- Determinism: our `setup_determinism()` (cuDNN benchmark off), not `lerobot-eval`'s `cudnn.benchmark = True`
  (changed while coding, 2026-12-08: "same seed, same result"; both K2 paths use the same setting; in deviations.md).
- Built with LeRobot's own functions and the same overrides as `lerobot-eval`'s `eval_main`:
  `make_policy`, `make_pre_post_processors(... preprocessor_overrides={device_processor, rename_observations_processor})`,
  `make_env_pre_post_processors`. We write no preprocessing of our own.

## 2. Protocol (identical to Project 1)

LIBERO-Goal, 10 tasks × 10 episodes = 100 episodes; episode e uses init state e and seed 1000 + e; max 300 steps;
MuJoCo 3.8.1 (asserted at start, run stops if different); success = the simulator's own `is_success` flag; whole
chunk executed then replan with **`n_action_steps = 50`, read from SmolVLA's config** (asserted equal to our
`eval.n_action_steps = 50`); cameras 256×256 (see decision D1).

## 3. How the identical protocol is guaranteed: our loop + a small wrapper

**Choice: run SmolVLA through our own `evaluate()` in `minivla/eval_libero.py`, unchanged.** The env side (env
construction, start state, seed, step limit, success flag, CSV) is then literally the code that produced A–W.
`lerobot-eval` would need the camera size changed and its own seeding/env reuse matched; our loop avoids both.

Wrapper `SmolVLAPolicy` (new, `minivla/smolvla_ref.py`, ~40 lines) has our `Policy.chunk(main, wrist, state,
instruction, generator)` interface. Per call it:
1. builds the batched observation dict LeRobot's `rollout()` builds (keys `observation.images.image/image2`,
   `observation.state`, `task`), via LeRobot's `prepare_canonical_observation`;
2. runs LeRobot's `env_preprocessor` → `preprocessor`;
3. `policy.reset()`, then calls LeRobot's `select_action` 50 times on that observation, passing `noise` drawn from
   the episode's generator for the first call (the one that fills the queue); each action goes through
   `postprocessor` → `env_postprocessor`, as in `rollout()`. Returns the 50 × 7 chunk.

Why this equals `lerobot-eval`'s per-step use: with `n_obs_steps = 1`, `select_action` ignores the observation while
its queue is non-empty, so calling it on later observations (as `rollout()` does) gives the same actions.
Not assumed: checked below.

**Noise.** SmolVLA samples flow noise from the global torch RNG. We pass it explicitly from the per-episode
generator our loop already creates (`seed × 100 + task`), same distribution (standard normal), so each episode is
seeded on its own and independent of run order and GPU split. Logged in `docs/deviations.md`.

**Checks (pre-registered; any FAIL → stop and report):**
- **K0 observations (added at approval, runs first in the probe).** Task 0, episode 0, step 0: the observation from
  our loop and from LeRobot's own LIBERO env (`make_env`, cameras also 256×256, init state 0, seed 1000), each
  passed through the same LeRobot preprocessing (`prepare_canonical_observation` → `env_preprocessor` →
  `preprocessor`, i.e. what SmolVLA receives, incl. any flip). Reported: max abs difference of each image and of
  the state vector. PASS: all three are 0 (both are the same simulator state through the same code; any nonzero
  difference means a real mismatch). If not PASS: stop before anything else and report which one differs.
- **K1 start states and seeds.** Before every episode: `env.init_state_id == e` and its init-state array equals
  `get_task_init_states(suite, task)`; seed written = 1000 + e. After the run (laptop, report script): the set of
  (task, instruction, episode, seed) rows equals the set in A's eval CSVs exactly (100 rows).
- **K2 wrapper = LeRobot's own `select_action` loop.** Task 0, episodes 0 and 1 (the probe episodes): run them
  (i) through our loop + wrapper, and (ii) through **LeRobot's own `rollout()`** on LeRobot's own `make_env` vector
  env (batch 1, cameras 256 to match D1; resets give init states 0, 1 and seeds 1000, 1001, as `lerobot-eval`),
  with the same noise (a 3-line shim on `select_action` draws it from the same generator when the queue is empty).
  PASS: first 50 actions of each episode agree, max abs diff ≤ 1e-4. Reported as information: whole-episode max
  diff, and success / steps of both. (Later steps may drift through float effects in the simulator, so they do not
  gate.)
- **K3 versions:** MuJoCo 3.8.1, LeRobot commit, checkpoint revision, `n_action_steps` 50: asserted.

## 4. Second use: simulator check (an estimate, not a measurement)

Published number: **SmolVLA paper (Shukor et al., arXiv 2506.01844 v1, Table 2, "Simulation benchmarks"):
LIBERO-Goal 92 % for SmolVLA (0.45B)** (88 % for 0.24B, 91 % for 2.25B). The model card has no number; LeRobot's
LIBERO docs at the pin list none for SmolVLA.

The comparison is weak, and the report says so:
- The paper's model is **not this checkpoint**: 100,000 steps × batch 64 on `physical-intelligence/libero`, VLM
  frozen ("We train only the action expert module"), vs this checkpoint's 25,000 × 32 on `lerobot/libero`, VLM
  fine-tuned.
- The paper replans after every action ("predicting a new action after each executed action"); we execute 50.
- Paper: 10 trials per task; seeds, MuJoCo version, step limit not stated in the main text.
So the gap (92 % vs ours) mixes simulator version, checkpoint, chunking and episode draw. It is reported as
"published vs measured", with these differences listed, not as a measured simulator effect.

## 5. Report (`results/smolvla_ref.md`, generated by `scripts/make_smolvla_ref_report.py`, numpy, laptop)

- SmolVLA ref: successes / 100, rate, Wilson 95 % CI; the reference-not-competitor sentence; training differences.
- Per-task table: SmolVLA ref (/10) next to A, B, C, W (seeds pooled, /20), from `results/eval/*.csv`.
- Published 92 % with source and the caveats in section 4.
- K1–K3 results, seconds per episode, commit, GPU minutes. **No pass/fail rule on the score.**

## 6. GPU cost

**Estimate (not a result; replaced by the probe):** A's eval took 114 min per 100 episodes (~68 s/episode).
SmolVLA's network is bigger but runs only ~6 times per episode; guess 60–120 s/episode → 100–200 GPU-min on one
T4, or ~50–100 min wall on T4 x2 with tasks 0–4 on GPU 0 and 5–9 on GPU 1 (two processes; the seeding above makes
the split irrelevant to results), plus ~10 min install + checkpoint download (~0.9 GB, on Kaggle).

**Probe** (T4, before the full run): K3, K1 for the probe episodes, K2 on task 0 episodes 0–1 (4 rollouts:
2 ours, 2 LeRobot's). Logs seconds per episode (ours) → projected full-run minutes. Go rule: K1–K3 PASS. (No
time limit was requested; I will report the projection and start the full run unless it exceeds 300 GPU-min,
in which case I ask.)

## Tests before any GPU run

- Laptop (numpy): report script on a toy CSV gives known counts / Wilson CIs; K1 set comparison catches a changed
  seed or a missing episode.
- Kaggle CPU (torch, downloads the checkpoint there; no simulator rendering):
  - wrapper on a synthetic observation: chunk shape 50 × 7; same generator seed → bit-identical chunk; different
    seed → different chunk;
  - wrapper chunk == 50 per-step calls of LeRobot's pipeline + `select_action` (same noise), exactly;
  - explicit `noise` has the shape `sample_actions` expects (`[1, 50, 32]`);
  - the existing suite still passes.

## Decisions for the user

- **D1 camera size: 256×256 (ours) — recommended** — keeps the protocol identical to A–W and matches the
  checkpoint's declared input shape (3×256×256). The alternative, 360×360, is `lerobot-eval`'s default but would
  make the env differ from A–W. Logged in `docs/deviations.md` either way.
- **D2 wording** of the training differences (see "Wording note" above).

## Files

| File | Change |
|---|---|
| `configs/smolvla_ref.yaml` (new) | inherits `base.yaml`; checkpoint id, revision, rename map, probe episodes, GPU task split |
| `minivla/smolvla_ref.py` (new) | `load_reference()` (LeRobot factories), `SmolVLAPolicy` wrapper |
| `scripts/smolvla_ref.py` (new) | `probe` (K1–K3, timing) and `full` (two GPU processes → `results/eval/smolvla_ref.csv`, `results/runs/smolvla_ref.md`) |
| `scripts/make_smolvla_ref_report.py` (new) | `results/smolvla_ref.md`, K1 set check |
| `tests/test_smolvla_ref.py` (new) | tests above (torch ones skip on the laptop) |
| `docs/gpu_ledger.md`, `docs/deviations.md` | ledger rows; deviations: explicit per-episode noise, camera size (D1) |

`minivla/eval_libero.py` is **not changed**.

## Order

1. Approval (incl. D1, D2) → 2. code + laptop tests → 3. Kaggle CPU tests → 4. probe (GPU) → 5. full run (T4 x2)
→ 6. `results/smolvla_ref.md`, ledger row, commit on the branch. Stop and report on any failed check.
