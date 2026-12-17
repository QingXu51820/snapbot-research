# Strong Guy Model-Capacity Ablation

## Purpose

Compare two architectures while holding every other training input fixed:

- baseline: `d_model=128`, `layers=4`, `heads=4` (about 1.23M parameters);
- larger: `d_model=256`, `layers=6`, `heads=8` (about 6.01M parameters).

The comparison is not a quality ranking by itself. The larger model is promoted
only if the same held-out exam improves enough to justify the extra compute.

## Fixed Controls

- evidence profile
- Strong Guy deck
- real opponent library train/validation/exam splits
- cube curriculum, Snap blocked, pure model ownership
- shared resume checkpoint:
  `runs/models/archive/strong-guy-no-snap-20261209/stage-cube.pt`
- seed `20261208`
- device `auto`

The harness computes a control fingerprint from these inputs and rejects a pair
whose fingerprints differ. The resume checkpoint SHA256 is part of that
fingerprint.

The baseline architecture can load the checkpoint exactly. The larger
architecture can load only compatible parameter tensors from the same
checkpoint. This initialization asymmetry is recorded in every report. The
ablation is diagnostic evidence only and cannot promote a model by itself.

## Generate Commands

```powershell
.\.venv\Scripts\python.exe tools\run_model_capacity_ablation.py `
  --dry-run `
  --output-root runs\capacity-ablation
```

## Run the Two Experiments

The evidence schedule is long and is not a smoke test. Run it only after the
preceding P0-P2 contracts are green:

```powershell
.\.venv\Scripts\python.exe tools\run_model_capacity_ablation.py `
  --run `
  --output-root runs\capacity-ablation `
  --report runs\capacity-ablation\report.json
```

This executes the baseline and larger commands sequentially. It is not a
promotion run by itself; the results must still pass the production and live
shadow gates from the full plan.

If the pair was trained through an external resumable supervisor, finalize it
without starting training again:

```powershell
.\.venv\Scripts\python.exe tools\run_model_capacity_ablation.py `
  --evaluate-existing `
  --output-root runs\capacity-ablation `
  --matches-per-update 128 `
  --updates 5750 `
  --parallel-envs 8 `
  --parallel-rollout-workers 0 `
  --eval-every 80 `
  --eval-matches 1000 `
  --catalog-root runs\strong-guy-fixed.catalog `
  --report runs\capacity-ablation\report.json
```

The final evaluator prefers `latest.pt` because it is written every update and
is therefore resilient to a host exit in the final process. It falls back to
`stage-cube.pt` only when `latest.pt` is absent.

For the current unstable host, a Windows-side watchdog owns the WSL trainer
host. It checks durable update progress every 30 seconds and restarts the same
supervised command only when no trainer host exists. Its log is
`D:\Code\MS\capacity-baseline-watchdog.log`; a named mutex prevents duplicate
watchdogs, and repeated restarts without durable progress are capped.

## Read the Report

The JSON report records both command lines, both parameter counts, control
fingerprints, wall time, sampled peak GPU memory, and the latest
training/evaluation metrics from each output. Missing checkpoint metrics are
written as `null` instead of being omitted.

The shared resume checkpoint path and SHA256, plus the initialization-asymmetry
note, are written at the top level of the report.

The report contains:

- held-out win rate;
- mean cubes;
- calibrated-opponent subgroup;
- hostile-location subgroup and per-location metrics when present;
- final-turn cohort metrics when present;
- input tokens per sample and tokens per second;
- decisions per second;
- sampled maximum GPU memory;
- training cost per one million decisions.

## Guardrail

The ablation changes only `d_model`, `layers`, and `heads`. Any batch-size or
memory adjustment required by the larger model is itself part of the comparison
and must be recorded, not hidden.

## Rollout Memory Lifecycle

The first 4,096-match evidence run retained every completed `SnapEnv` and
`MatchState` until the whole rollout was assembled. It reached about 19 GB of
private memory and left only about 3 GB of system memory while still collecting
the first update, so it was stopped before it could fail from memory pressure.

Rollout collection now finalizes each completed match at the end of its
parallel chunk. It extracts card usage, Strong Guy diagnostics, strategy
targets, terminal targets, and match results, then releases the environment and
observation references. The compact encoded trajectory remains until PPO
consumes the update.

Releasing completed environments reduced the collection phase but was not
sufficient: the final 4,096-match trajectory assembly still rose to about
19 GB. 2,048- and 1,024-match validation runs were terminated near the first
update without a Python traceback, so the large profiles now use 512 matches
per update and eight times the original update count. Total matches,
learner-decision floors, opponent quotas, seeds, reward, and architectures
remain unchanged; evaluation cadence is adjusted so the total number of
evaluation panels remains approximately constant.

## Holdout and Resource Evidence

The ablation report no longer substitutes the validation stage gate for the
held-out exam. After each successful training run, the harness evaluates the
candidate on the opponent library's `exam` split with the exact four exam seeds
recorded by training. It writes `exam.json` with absolute win rate, signed mean
cubes, opponent groups, and Strong Guy/location diagnostics. Baseline and larger
therefore read from the same split, seeds, deck, and opponent schedule.

Holdout evaluation uses the same `SnapRetreatAgent`, cube curriculum, Snap
blocking, turn-5 retreat floor, and no-pass-with-play rule as training. A plain
`PolicyAgent` evaluation would change both the trained policy role and legal
action set, so it is not accepted as capacity evidence.

The harness also runs a fixed validation-seed holdout and writes
`validation-loss.json`. Its `value_loss` field is actor value MSE against signed
terminal cube outcomes; the report exposes it as `validation_value_loss` and
does not mislabel training PPO loss as validation loss.

GPU memory now comes from the training process's CUDA allocator peak in
`gpu-memory.json`, not whole-device `nvidia-smi` usage. Training subprocess
stdout and stderr are persisted to each run's `run.log`, so a future failure can
be classified without relying on an in-memory tail.

`tokens_per_sample` and feature-value counts come from the actual rollout tensor
widths, including dynamic move, activate, and overflow-hand candidates. This
replaces the earlier fixed `CANDIDATE_COUNT` estimate, which understated model
input size and token throughput.

The summary keeps two distinct opponent views. `calibrated_subgroup` comes from
training history's calibrated category. `exam_subgroup` aggregates the full
held-out exam opponent set, and `opponent_groups` preserves each exam opponent's
result. This avoids labeling every exam opponent as the league's calibrated
category.

## Result Status

Pending. The harness, holdout evaluation, validation value loss, process-level
GPU accounting, and persistent logging are complete. No completed
evidence-scale baseline/larger pair exists yet. Do not cite parameter count
alone as an ablation result.

## Current Controlled Pair

The active evidence pair uses a fixed, capacity-neutral schedule:

```text
output root: runs/capacity-ablation-20261211-controlled-single-v2
shared resume checkpoint: runs/models/archive/strong-guy-no-snap-20261209/stage-cube.pt
resume checkpoint SHA256: c4f6fca8e28960b090d31ef57249b68556159b9f65ea3365bf4bcde488dc9aaf
control fingerprint: b601f42d29234379088629db20736d5080663c684fbbbd4d505482fad901c0c3
matches/update: 128
updates: 5750
parallel environments: 8
rollout workers: 0
policy/critic device: cuda/cuda
opponent device: cpu
evaluation cadence: global update 80, 160, ...
training seed: 20261208
validation seed: 20261209
validation/exam: fixed catalog and the same split/seeds
```

The only permitted differences are:

```text
baseline: d_model=128, layers=4, heads=4, 1,230,472 parameters
larger:   d_model=256, layers=6, heads=8, 6,006,536 parameters
```

The canonical full-budget commands are:

```bash
/opt/ms-venv/bin/python -m snapbot.cli train-ppo --training-profile evidence --deck /opt/ms/runs/strong-guy.deck.json --opponent-library /opt/ms/configs/opponent-libraries/strong-guy-v1.json --catalog-root /opt/ms/runs/strong-guy-fixed.catalog --matches 128 --updates 5750 --parallel-envs 8 --parallel-rollout-workers 0 --eval-every 80 --eval-matches 1000 --curriculum-stage cube --snap-retreat-only --block-snap --resume /opt/ms/runs/models/archive/strong-guy-no-snap-20261209/stage-cube.pt --reset-history --phase-log --seed 20261208 --validation-seed 20261209 --device cuda --critic-device cuda --opponent-device cpu --out /opt/ms/runs/capacity-ablation-20261211-controlled-single-v2/baseline --d-model 128 --layers 4 --heads 4
/opt/ms-venv/bin/python -m snapbot.cli train-ppo --training-profile evidence --deck /opt/ms/runs/strong-guy.deck.json --opponent-library /opt/ms/configs/opponent-libraries/strong-guy-v1.json --catalog-root /opt/ms/runs/strong-guy-fixed.catalog --matches 128 --updates 5750 --parallel-envs 8 --parallel-rollout-workers 0 --eval-every 80 --eval-matches 1000 --curriculum-stage cube --snap-retreat-only --block-snap --resume /opt/ms/runs/models/archive/strong-guy-no-snap-20261209/stage-cube.pt --reset-history --phase-log --seed 20261208 --validation-seed 20261209 --device cuda --critic-device cuda --opponent-device cpu --out /opt/ms/runs/capacity-ablation-20261211-controlled-single-v2/larger --d-model 256 --layers 6 --heads 8
```

The resumable supervisor runs the same controls, changing only `--updates` to
the remaining budget and `--resume` to the durable `latest.pt`.

Both runs reset history from the same checkpoint. Process recovery is recorded
in each run's `supervisor-timings.jsonl`, and cumulative wall time must be the
sum of those attempts rather than the last process's `metrics.json.seconds`.
The result remains pending until both runs reach at least 10M actual learner
decisions and complete the same validation and four-seed exam.

Evidence-scale pure-model runs use a four-worker process pool for rollout
collection. Each worker stores compact float16/int32 arrays and restores
float32/long/bool tensors at batch construction. A contiguous 512-match CPU
benchmark measured 34.7s single-process versus 26.5s with four workers; eight
workers measured 30.8s due to CPU oversubscription. The exact 30/30/40 quota
and fixed seeds are preserved. League/PFSP results are recorded once after the
worker batch, so opponent weights are fixed for that update rather than updated
between sequential chunks.

A GPU-backed parallel baseline completed update 1 with 7,131 learner decisions
but then exited before producing a final report; its persistent log contained
no Python traceback. This run is not counted as capacity evidence, and the
process-lifecycle failure remains unresolved.

## Recovery Evidence

A host fault truncated `latest.pt` during checkpoint serialization; `best.pt`
was verified at update 80, and the run was resumed from it after atomic
checkpoint writes were added. A later native WSL fault during update 118
rollout left update 117 durable and loadable, after which the same supervised
loop resumed at update 118. These are host-runtime recoveries, not changes to
the controlled experiment. Cumulative `supervisor-timings.jsonl` wall time
must include these attempts in the final cost comparison.

After a subsequent crash during metrics serialization, both the per-update and
final `metrics.json` writes were made atomic using a temporary file,
flush/fsync, and replacement. Local and remote verification passed the focused
checkpoint, training-loop, and capacity suite.

The update-160 fixed panel contains 1000 matches and completed normally at
48.90% win rate and -0.296 mean cubes. Relative to update 80, win rate
improved about 1.10 percentage points and mean cubes improved about 0.048.
The stage gate remained closed for total-Power and cube-EV regression against
its configured baseline; the capacity run therefore continues.

The update-240 panel completed with 1000 matches at 48.44% win rate and -0.309
mean cubes. This is a small regression from update 160 and remains below the
first 1M-decision scaling decision point, so the controlled baseline continues
without changing its schedule.

The update-320 panel completed with 1000 matches at 49.75% win rate and -0.268
mean cubes. Versus update 240, win rate improved about 1.31 percentage points
and mean cubes improved about 0.041. The stage gate still reports total-Power
and cube-EV blockers.

The update-400 panel completed with 1000 matches at 50.15% win rate and -0.257
mean cubes. Versus update 320, win rate improved about 0.40 percentage points
and mean cubes improved about 0.011. The stage gate still reports the same two
blockers.

The update-480 panel completed with 1000 matches at 50.00% win rate and -0.268
mean cubes. The curve is effectively flat versus update 400; the run continues
to the 1M-decision checkpoint before a scaling decision is made.

The update-560 panel crossed 1M learner decisions at 1,017,881 and recorded
49.70% win rate with -0.282 mean cubes. The fixed validation curve remains flat
rather than clearly improving. The controlled pair nevertheless continues to
the pre-registered budget so both architectures receive the same training
schedule and final held-out exam.

The approximately 1.03M-decision checkpoint is retained as
`baseline/milestones/decision-1m.pt` with its metrics snapshot beside it. This
preserves scaling-curve evidence without enabling the disk-heavy every-update
checkpoint policy.

The update-640 panel completed at 1,155,170 cumulative decisions with 1000
matches at 50.30% win rate and -0.253 mean cubes. This is better than the
update-560 point by 0.60 win-rate points and 0.029 cube EV, though the curve
remains noisy and the stage gate is still closed.

The update-720 panel completed at 1,297,956 cumulative decisions with 1000
matches at 50.10% win rate and -0.263 mean cubes. The validation curve remains
a noisy plateau; the controlled baseline continues to the pre-registered
budget.

The live baseline has since passed 1.38M actual learner decisions. Its summary
now derives that count from per-update `samples` when the metrics file has no
`experiment` object. Recovered supervisor wall time is also read through NUL
padding left by host faults. At 1,380,748 decisions the partial run reported
18,508 recovered seconds, 74.60 decisions/s, and 13,404 seconds per 1M
decisions. These are cost observations from an unfinished run, not a final
capacity result.

The update-800 fixed panel completed with 1,000 matches at 1,444,018
cumulative decisions. It recorded 49.80% win rate, -0.277 mean cubes, and 6
learner retreats in the fixed `eval_vs_greedy` panel. The separate 128-match
training batch at update 800 used exactly 38 self / 39 history / 51
calibrated opponents with zero fallback. Versus the update-720 fixed panel,
this is a 0.30-point win-rate and 0.014-cube regression; the validation curve
remains a noisy plateau and the stage gate remains closed.

After the remote RTX 4090 D host became unstable, the baseline was transferred
to a local RTX 5060 Laptop 8 GB machine with matching SHA256 artifacts for
checkpoint 802. The local fixed catalogue was rebuilt with version
`fixed-deck-sandbox-20261215-5f70ac1af01085c5` and the same 846 entities.
Update 803 completed locally with 76.3 s rollout and 166.5 s PPO, without
OOM, advancing both metrics and checkpoint to update 803 (1,446,015 cumulative
learner decisions). The local runtime is much slower than the RTX 4090 D, so
future wall-time/cost comparisons must note the mixed execution environment.
