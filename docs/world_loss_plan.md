# Experiment W: auxiliary world-model loss (branch `exp/world-loss`)

Status: **approved 2026-12-04**, with one change (clean-action memory tokens, section b). **Done and merged into `main` on 2026-12-05** (user: "merge"). Result: `results/world_loss.md` (no resolvable difference, W 160/200 vs. A 158/200).

**Runner note (2026-12-05, user decision):** `scripts/kaggle_run.py` is not reverted to `origin/main` only after the merge. It now accepts a commit on any pushed branch (`origin/*`), because the next experiment (#2) runs from its own new branch.

**Question.** Does adding a second training objective (predict the backbone's image features of a future frame)
help the policy? W is config A plus that one loss. Everything else stays as in A: frozen SmolVLM2 cache, expert
size, flow head, optimiser, LR schedule, S = 19,047 steps, batch 64, split, eval protocol. W_s0 and W_s1 are
compared with the existing A_s0 and A_s1.

Facts this plan relies on (all from logged runs or the code):
- Cache prefix = 134 tokens: 2 images × (64 image tokens + 3 wrapper tokens) (`results/m2_probe.md`, `results/m2_cache.md`).
  134 = 2 × 67, so the expected layout has no BOS: main image tokens at positions 2–65, wrist at 69–132. **Not
  assumed: a CPU test checks the positions with the pinned processor** (Tests, T6).
- 64 tokens per image come from SigLIP's 32×32 patches with pixel shuffle ×4 (`docs/IMPLEMENTATION_PLAN.md`), so
  they should be an 8×8 grid in row-major order. **Checked with a CPU test on the pinned connector code** (T6).
- LIBERO-Goal: 52,042 frames, 428 episodes, episode length min / median / max = 75 / 105 / 270. **41.1 % of frames
  have t+50 past their episode's end** (measured on the laptop with `data.chunk_indices(frames, 51)` on
  `data/libero_goal_lowdim.parquet`, 2026-12-04).
- A's training: 0.1552 / 0.1564 s/step, 49.3 / 49.6 min (A_s0 / A_s1, each beside another run on T4 x2).
  A_s1's eval (100 episodes): 114.1 min. A pooled: 158/200 = 79.0 % (CI 72.8–84.1 %); A_s0 82/100, A_s1 76/100.

## a) Target

- Frame index: `j = min(t + K, last frame of t's episode)` with **K = 50**, i.e. the frame the policy sees when it
  replans after executing the chunk. Computed with the existing `chunk_indices(frames, K + 1)[:, K]` (never crosses an
  episode). The flag `clamped = (t + K > last)` is kept for reporting.
- Tokens: the 128 image tokens of row j of the prefix cache (main then wrist), reshaped to `[2, 8, 8, 960]`,
  average-pooled 2×2 → `[2, 4, 4, 960]` → **32 targets per sample** (16 main, 16 wrist, row-major).
- Pool first (in float32), then `F.layer_norm` over the 960 dims, no learnable parameters. Each target token then
  has mean 0 and mean square 1. Built from the numpy memmap, so it never carries a gradient (also asserted).
- Extra data read per step: 64 more cache rows (the future frames). This is part of the speed probe.

**Points to note (no change proposed):**
1. **41 % of samples are clamped**, so their target is the episode's last frame (the end of the demo, i.e. the task
   done), not exactly t+50. I keep the clamp as specified. The sanity check (f) is reported for all val rows and
   separately for unclamped rows, because for clamped rows near the end the "nothing moves" baseline is easy.
2. These are layer-16 hidden states of a **causal** LM: a token at a later position has also read earlier tokens
   (wrist tokens have seen the whole main image). So a pooled token is "the features at that grid cell", not a
   pure image patch. That is fine for the question, but the targets are not pixels.

## b) Model (`WorldExpert`, a subclass of `ActionExpert`)

- 32 learned world queries `[1, 32, d]` (init `randn × 0.02`, like `query_pos`), appended after the 50 action
  queries: decoder input is `[B, 82, d]`.
- **Clean actions (change at approval, 2026-12-04): the 50 ground-truth action steps** of the chunk (normalised,
  `Linear(7 → d)` of their own, `[1, 50, d]` position embeddings of their own) are appended to the memory as extra
  tokens, training only. Padded steps (past the episode end) are masked out with the memory padding mask.
- Self-attention mask `[82, 82]`: action rows = A's causal mask over actions, `-inf` on all world columns;
  world rows = see all 82 tokens. `tgt_is_causal` must be **False** here (with True, PyTorch drops the given mask
  and uses a plain causal mask).
- Cross-attention `memory_mask` `[82, 144 + 1 + 50]` (bool, True = blocked, the same type as A's padding mask):
  action rows blocked from the 50 clean-action columns; world rows see the whole memory. No row is fully blocked
  (action rows keep the observation memory), so no NaN. `nn.TransformerDecoder` passes this mask to every layer's
  cross-attention, so it expresses the rule directly; no fallback was needed.
- World head: `LayerNorm(d) + Linear(d → 960)` on the 32 world outputs (after the decoder's own final LayerNorm,
  which is shared with the action tokens; the head's LayerNorm gives the world outputs their own scale/shift).
- Without clean actions (the default, eval and `Policy`), `forward` runs **exactly A's code**: 50 queries, causal
  mask, memory without clean-action tokens, no world tokens. Given the clean chunk (training), it returns
  (actions, world prediction).
- Why action outputs cannot depend on world queries or clean actions: in self-attention action rows give zero
  weight to world columns; in cross-attention they give zero weight to clean-action columns; LayerNorm and FFN act
  on each token alone. (Tested, T3.)
- The world parameters are created **after** all of A's parameters, so W_s{seed} starts from exactly the same
  initial weights as A_s{seed} for the shared parts, and the data order (numpy RNG) is the same. Flow noise, t and
  dropout draws differ after that, so W vs A is **not** a paired comparison (same as a different seed).
- The world prediction is conditioned on the observation, the instruction, the noisy flow query tokens and the
  clean action chunk. Its effect on the policy goes only through the shared weights (memory projection, decoder
  layers, `act_in`, `time_mlp`), which is what the experiment tests.

## c) Loss and λ

`total = flow_loss + λ · world_mse`, where `world_mse` is the mean over the 32 tokens × 960 dims × batch.
No masking (clamped targets included, see a).

**Proposed λ = 1.0, fixed before training.** Reason from the loss scales at initialisation (expected values, to
be measured at step 0 in the probe, before any training):
- Flow: `u = ε − a` with unit-variance ε and normalised a gives E[u²] ≈ 2 per dim; the untrained output adds ≈ 1/3
  (PyTorch's default Linear init on a LayerNorm-ed input) → about 2.3.
- World: the LayerNorm-ed target has mean square 1; untrained prediction adds ≈ 1/3 → about 1.3.

So at λ = 1 the world term is a bit over a third of the starting total: large enough to shape the shared layers,
not enough to take over the policy objective. λ = 1 also needs no tuning knob from data.
**Pre-registered guard:** if the probe measures `world_mse(0) > flow_loss(0)` (world term would dominate from the
start), I stop and ask before the full run. λ is never changed after seeing eval results.

## d) Evaluation

Project 1's protocol unchanged: LIBERO-Goal, 10 tasks × 10 episodes per model, episode e uses init state e and seed
1000 + e, final checkpoint only (no selection), full 50-step chunk then replan, Wilson 95 % CIs. Same
`scripts/train_eval.py` + `scripts/run_pair.py` path as A (cache warmed once, same inputs). World queries are not
used at eval (`world=False`).

## e) Pre-registered reading (written before any run)

- Main comparison: **W (W_s0 + W_s1, 200 episodes) vs A (A_s0 + A_s1, 200 episodes: 158/200)**, rate and Wilson CI.
- A difference counts only if the two CIs do not overlap. Otherwise the result is "no resolvable difference".
- For scale, also shown: A_s0 vs A_s1 (82/100 vs 76/100) and W_s0 vs W_s1; per-task table (W vs A, seeds pooled).
- Val L1 (actions, fixed val subset) for W vs A is reported too, as a secondary number.
- Any outcome is reported as is. No reruns, no extra seeds, no λ changes based on these results.

## f) Sanity check: did the world head learn anything?

On the fixed val subset (2048 rows, the same as for val L1), at the final checkpoint, with flow noise and t drawn
from a fixed generator (as val L1 does):
- `world_mse` = MSE of the prediction vs the t+K target;
- `static_mse` = MSE of "nothing moves": the current frame's pooled + LayerNorm-ed tokens as the prediction.
- Report **ratio = world_mse / static_mse** for all val rows and for unclamped rows. Below 1 = the head beats "nothing
  moves". Reported as is; it does not gate the eval. Val world_mse is also logged every 1,000 steps.

## g) GPU cost and speed

**Estimates (not results; replaced by measured numbers):** queries go 50 → 82, so decoder work grows by up to
~1.6×; data read per step about doubles in rows. Guess: 1.3–1.7× A's 0.156 s/step → 65–85 min training per model.
Pair session (W_s0 + W_s1 at once, train then eval, ~115 min eval each): ~190–220 min of T4 x2.

**Speed probe first** (`scripts/world_probe.py` through `run_pair`, both GPUs at once, same warming): W_s0 and
W_s1 configs, 600 steps each (first 100 not timed), no eval. Logs: s/step, peak GPU memory, `flow_loss(0)` and
`world_mse(0)` at step 0, and the projected training time = s/step × 19,047. Expected cost: ~10–25 min (cache
warming dominates).
- **Go rule (from the request):** the full run starts only if projected training ≤ 120 min per model
  (s/step ≤ 0.378) and the λ guard in (c) passes. Otherwise stop and report.
- Speed change vs A = probe s/step / A's logged s/step (0.1552 / 0.1564, also measured beside a second run). This
  avoids re-running A; caveat: different Kaggle sessions can differ in speed.

## Tests before any GPU run

Laptop (numpy, `vla` env):
- **T1 future indices** (`tests/test_world.py`): on synthetic episodes and on the real low-dim table: target frame is
  in the same episode, equals `min(t + K, last)`, is ≥ t; clamped fraction printed.

Kaggle CPU session (torch, no GPU quota):
- **T2 identity with A:** same seed → `WorldExpert` without its world parts (no clean actions, no world queries) has
  A's initial weights and gives bit-identical outputs to `ActionExpert`; with λ = 0 and the world parts off, the loss
  equals `FlowMatchingHead.loss` exactly (same noise and t). Also: with world on and λ = 0, the flow loss matches to fp tolerance.
- **T3 masks:** with world on, changing the world queries' values, or the clean-action chunk, leaves the action
  outputs bit-identical; the gradient of the action outputs w.r.t. the world queries and the clean-action tokens is
  zero; action outputs with world on vs off agree to fp tolerance.
- **T4 targets:** shape `[B, 32, 960]`; pooling matches a hand computation on a known 8×8 grid; `requires_grad` is
  False; each token has mean ≈ 0, mean square ≈ 1.
- **T5 overfit:** 8 random samples, both losses: mean of the last 100 steps ≤ 10 % of the first step (the existing
  `overfit` rule and setup in `tests/test_expert.py`).
- **T6 token layout (pinned processor/connector, CPU):** the image-token positions in the 134-token prefix equal the
  constants in `minivla/world.py`; feeding the connector's `pixel_shuffle` an index-coded 32×32 grid shows token k
  holds the patches of cell (k // 8, k % 8). Only the processor and model config are fetched (small), no weights.
- The existing test suite still passes.

## Files

| File | Change |
|---|---|
| `minivla/world.py` (new) | image-token positions, `future_index`, `pool_targets`, `WorldExpert`, world loss |
| `minivla/train.py` | if `cfg["world"]`: build `WorldExpert`, batch returns targets, log flow / world / val world mse; A path unchanged |
| `configs/W_flow_world.yaml`, `configs/runs/W_s{0,1}.yaml` | `inherit: A_flow_lang.yaml` + `world: {horizon: 50, queries: 32, pool: 2, lambda: 1.0}` |
| `scripts/train_eval.py` | for W: sanity check (f), copy `metrics.csv` and a curves PNG to `results/runs/` |
| `scripts/world_probe.py` (new), `scripts/run_pair.py` | the probe; warm the cache for it too |
| `scripts/make_world_loss_report.py` (new) | `results/world_loss.md` from the eval CSVs and run files (numpy only, laptop) |
| `scripts/kaggle_run.py` | accept commits on `origin/exp/world-loss` (now: `origin/main` only); **the branch gets pushed to GitHub** (needed for Kaggle to clone it; `main` untouched). After the merge (2026-12-05): any pushed branch, see the runner note at the top |
| `tests/test_world.py` (new) | T1–T6 |
| `docs/gpu_ledger.md`, `docs/deviations.md` | ledger rows; deviations: non-paired RNG, clamped targets, branch runner |

## Order

1. Approval of this plan → 2. code + laptop test → 3. Kaggle CPU tests → 4. speed probe (GPU) → 5. go/no-go by the
rule in (g) → 6. W_s0 + W_s1 pair run → 7. `results/world_loss.md`, ledger, commit on the branch. Stop and report on
any failed check.
