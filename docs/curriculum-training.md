# Power -> Allocation -> Cube Training

The Spectrum Zoo curriculum trains three goals in order and never advances on
an update schedule alone.

## Training Evidence Contract

- Full-action and Snap/retreat PPO must use `--curriculum-stage cube` with
  `cube_weight > 0`.
- League training selects opponent categories before PFSP: 30% current policy,
  30% accepted history and 40% calibrated scripted opponents by default.
- The in-training evaluation uses one fixed validation seed. The final gate
  runs the validation seed plus three additional promotion seeds and keeps
  `--gate-matches` matches per seed.
- An `evidence` run must plan at least 100,000 learner decisions. Use
  `--experiment-budget smoke` only for wiring and failure checks.
- BC is disabled by default. Enable it explicitly only for bootstrap or
  retention experiments; new same-policy DAgger volume is not the default
  escalation path.

## Preconditions

The active catalogue must pass the full training gate:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli catalog-audit `
  --root data\catalog
.\.venv\Scripts\python.exe -m tools.build_strategy_profiles
```

The expected catalogue report is 841 entities, 841 compiled, 841 parsed, 841
tested and zero unresolved entities. `runs\strategy-profiles.manifest.json`
must report 592 Ranked card/skill entities, 249 locations and zero invalid
rules.

## Fixed Baseline

```powershell
.\.venv\Scripts\python.exe -m tools.evaluate_stage_baseline `
  --deck runs\spectrum-zoo.deck.json `
  --catalog-root runs\spectrum-zoo.catalog `
  --out runs\curriculum\power-baseline.json `
  --matches 1000 `
  --stage power
```

## Stage A: Power

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --out runs\curriculum\power `
  --fresh-init `
  --deck runs\spectrum-zoo.deck.json `
  --deck-strategy runs\spectrum-zoo.strategy.json `
  --catalog-root runs\spectrum-zoo.catalog `
  --opponent-pool snapcomplete-meta `
  --curriculum-stage power `
  --curriculum-baseline runs\curriculum\power-baseline.json `
  --updates 16 --matches 768 --parallel-envs 16 `
  --epochs 4 --minibatch 128 --device cuda
```

Stage A permits only play/end-turn decisions on the learner side and disables
snap/retreat. `stage_gate.json` must show at least 80,000 decisions, 8,000
matches, zero parser failures, and complete uniform location coverage.
Strategy-package runs require a 5% final-power and power-per-energy gain over
the Greedy baseline. Pure-model runs use the bootstrap contract instead: no
more than a 2% total-power regression and no power-per-energy regression. The
later allocation and cube stages still have to demonstrate strategic gains.

## Stage B: Allocation

Resume from `runs\curriculum\power\stage-power.pt` only when its stage gate has
advanced. Use the same command with:

```text
--out runs\curriculum\allocation
--resume runs\curriculum\power\stage-power.pt
--curriculum-stage allocation
--curriculum-baseline runs\curriculum\power\power_metrics.json
```

Strategy-package runs require a three-point two-lane win-rate gain, a five-point
allocation-overkill improvement, and no more than a two-percent total-power
regression. Pure-model runs instead require no regression in two-lane win rate,
allocation potential or overkill, plus at least one material allocation
improvement.

### Live-state DAgger data

The live champion can collect allocation data without authorizing online
promotion. The shadow checkpoint never controls input:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli autoplay `
  --mode ranked `
  --deck-config runs\spectrum-zoo.deck.json `
  --model-id spectrum-zoo-v7-il `
  --checkpoint runs\models\spectrum-zoo-v7-il\best.pt `
  --deck-strategy runs\spectrum-zoo.strategy.json `
  --shadow-checkpoint runs\curriculum\power\stage-power.pt `
  --shadow-strategy runs\spectrum-zoo.strategy.json `
  --teacher-strategy runs\spectrum-zoo.strategy.json `
  --no-online-learning
```

Each accepted decision records the executed v7 action, the shadow candidate
action, the teacher action, every legal candidate, visible before/after state,
and model/deck/catalogue hashes. Rejected attempts remain in the log but are
excluded from training.

Build match-grouped teacher-labelled BC/DAgger samples with:

```powershell
.\.venv\Scripts\python.exe -m tools.live_matches_to_dataset `
  --matches runs\autoplay `
  --catalog-root runs\spectrum-zoo.catalog `
  --deck runs\spectrum-zoo.deck.json `
  --label-source teacher `
  --out runs\curriculum\live-allocation-dagger.npz `
  --report runs\curriculum\live-allocation-dagger-report.json
```

Use the resulting file as an explicitly weighted bootstrap dataset only when
the external gate shows room for supervised retention. BC is disabled by
default; pass `--bc-dataset` and a nonzero `--bc-coef`, normally `0.05-0.1`.
The trainer excludes illegal labels before sampling and keeps match groups
disjoint during IL validation.

Historical matches from a shared autoplay directory can be restricted to one
model without mixing model histories:

```powershell
.\.venv\Scripts\python.exe -m tools.live_matches_to_dataset `
  --matches runs\autoplay `
  --catalog-root data\catalog `
  --deck runs\strong-guy.deck.json `
  --model-id strong-guy `
  --label-source teacher `
  --out runs\strong-guy-extended\live-teacher.npz `
  --report runs\strong-guy-extended\live-teacher-report.json
```

Teacher-labelled live states can be appended to simulated BC data for Stage C.
Preserve losing matches; the terminal reward remains attached to each sample,
and the trainer continues to validate legal labels before choosing a minibatch.

## Stage C: Cubes

Resume from the passed allocation stage with:

```text
--out runs\curriculum\cube
--resume runs\curriculum\allocation\stage-allocation.pt
--curriculum-stage cube
--curriculum-cube-weight 1.0
```

Stage C can train the full legal action set, or keep Snap disabled with
`--block-snap` for a pure no-Snap policy. Full-action runs require at least 50%
paired evaluation win rate and positive mean cube EV. Pure no-Snap runs instead
require at least a three-point win-rate gain, no more than 5% total-Power
regression, and no more than 0.20 cube-EV regression versus allocation. Both
profiles require at least 120,000 learner decisions and 12,000 matches. The
final pure/package champion gate runs at least 800 matches on the fixed
validation seed and on three distinct promotion seeds.
Pure no-Snap promotion requires a positive paired win-rate confidence interval,
at least a three-point gain over allocation, and no more than 0.20 cube-EV
regression. It does not apply the full-action 55%/positive-EV promotion floor.

## Artifacts

Each run writes:

- `power_metrics.json`, `allocation_metrics.json` or `cube_metrics.json`
- `location_sampling.json`
- `stage_gate.json`
- `metrics.json`, `deck_stats.json`, `opponent_stats.json` and `league.json`
- `stage-<name>.pt`, `latest.pt` and schema-v2 update checkpoints

Checkpoints include actor, privileged critic, both optimizers, league state,
runtime RNG, complete configuration, deck/profile/catalogue hashes, metrics
history and the last stage gate.

## Post-play Power projection

Every actor forward can now score all legal candidates with
`SnapPolicy.predict_candidate_power`. The head is trained on the selected
action's own total Power after the real environment transition. PPO reports
`post_play_power_samples`, `post_play_power_mae` and
`post_play_power_ev` with each update.

`PolicyAgent.project_candidate_power` exposes the estimates in inference code.
`ProjectedPowerAgent` keeps the base policy's card choice and only uses the
projection to choose among the same card's legal lane actions. This mode is
available to the evaluation tool as `projected-pure`, `projected-guided` or
`projected-hybrid`; it is not enabled by default because a weak projection can
degrade Energy conversion.

## Strong Guy candidate

The fixed deck assets are `runs\strong-guy.deck.json` and
`runs\strong-guy.strategy.json`; the guide is `docs\strong-guy-guide.md`.
The Power-stage model is stored under `runs\models\strong-guy`.

Its guided 1000-match Stage-A evaluation scored 51.055 total Power, 3.197
Power per Energy, 53.50% wins and +0.069 mean cubes. The pure model scored
48.126 total Power, 3.147 Power per Energy, 49.54% wins and -0.009 mean cubes.
It remains a Power-stage candidate until allocation and Cube training are
completed and the final promotion gates pass.

The v7-IL live package is not replaced by any curriculum checkpoint until the
final paired pure and package gates pass.
