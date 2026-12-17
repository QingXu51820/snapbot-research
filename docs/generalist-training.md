# Generalist Base Model Training

This pipeline trains one policy that can play an arbitrary deck from the
active catalogue. It does not require a fixed 12-card deck or a
hand-written strategy for every card.

## Generalist Base v2

Version 2 incorporates the revised location judgments and the live
SnapComplete active-location set.

- SnapComplete reported 189 active lifecycle records.
- 188 resolve to executable engine locations.
- The synthetic `RevealOn1` UI state is excluded.
- Training samples only the 188 executable active locations.
- Evaluation separately checks the active pool and the full 249-location
  robustness panel.

Location semantics are data, not model-name branches. The bundled
`strategy_overrides.json` describes priorities, fill hazards, turn windows,
repeat versus one-shot generation, hand pressure, random hand pulls, movement
destinations, enemy requirements, ongoing-rewrite risk, future collapse, and
uncertainty.

The dynamic observation now includes:

- current and remaining turns;
- hand total Power, average cost, core pieces, cheap/fodder cards, On Reveal
  cards, destroyed payoffs, Ongoing cards, and resource generators;
- active, hot, revealed, and unknown location state;
- own and enemy occupancy;
- adjacent location reward/risk and predicted movement destinations;
- candidate-level card/location compatibility for Vormir, Brooklyn Bridge,
  Bifrost, Strange Academy, Cloning Vats, Gamma Lab, Quantum Tunnel, and the
  other encoded semantics.

The complete v2 run used:

1. 1,000 expert episodes and 21,876 BC decisions;
2. IL to 64.32% Top-1 and 86.3% Top-3;
3. Power: 8,448 matches and 113,527 decisions;
4. Allocation: 8,256 matches and 111,626 decisions;
5. Cube: 12,032 matches and 161,343 decisions.

Power and Allocation passed their stage gates. Cube passed its 800-match
quality gate at 48.24% wins and -0.280 Cube EV. A 12,032-reset audit confirms
the 188-location initial pool is uniform with chi-square 190.79 against a
300.8 critical value.

Independent 1,000-match evaluations:

| Panel | Seed | Win rate | Mean Cube EV |
|---|---:|---:|---:|
| Active locations | 20261212 | 48.19% | -0.313 |
| Active locations | 20261214 | 46.75% | -0.394 |
| Full 249-location robustness | 20261213 | 47.33% | -0.366 |

The packaged artifact is `runs/models/generalist-base-v2`. It is usable and
deck-agnostic, but not a champion replacement because cross-seed performance
does not meet the 50% win / positive-Cube promotion gate.

## Scope

The active SnapComplete catalogue supplies:

- 607 model card entities, including 93 generated cards and tokens;
- 514 cards legal in a 12-card deck;
- 249 locations.

The model vocabulary contains every card and location entity. Deck sampling
uses 167 training decks:

- SnapComplete meta decks from the training split;
- deterministic all-card coverage decks, so every one of the 514 deckable
  cards is sampled;
- three independently shuffled coverage contexts.

Evaluation uses a separate 96-deck panel built from the meta holdout split and
new coverage contexts. Evaluation seeds are fixed across an entire run.

Card semantics come from compiled effects and automatically derived
`StrategyProfiles`. The generalist pipeline does not add a hand-written
strategy file per card.

## Observation And Actions

`encode_observation` supplies, for every location:

- the location token and effect-derived features;
- own lane Power;
- enemy lane Power;
- lane Power difference.

The canonical 39-action layout remains stable. Cards from generated effects,
duplicate definitions, or hands beyond the fixed 12 slots receive dynamic
overflow-play candidates. Pending choices, moves, and activates also use
dynamic candidate slots.

## Training Pipeline

Generate match-grouped imitation data:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli dataset `
  --generalist `
  --expert-episodes 1000 `
  --record-both-seats `
  --out runs\generalist-v1\bc-v3.npz `
  --seed 20261202
```

Train the initial generalist policy:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-il `
  --generalist `
  --dataset runs\generalist-v1\bc-v3.npz `
  --out runs\generalist-v1\il-v3 `
  --epochs 15 `
  --batch-size 256 `
  --device cuda
```

Measure the deck-wide Greedy baseline:

```powershell
.\.venv\Scripts\python.exe -m tools.evaluate_stage_baseline `
  --generalist `
  --catalog-root data\catalog `
  --out runs\generalist-v1\power-baseline.json `
  --matches 1000 `
  --stage power
```

Train Power, Allocation, and Cube using `train-ppo --generalist`. Each later
stage resumes from the passed previous-stage checkpoint. `--resume` enforces
the previous stage gate.

Evaluate independently against Greedy without changing the fixed training
panel:

```powershell
.\.venv\Scripts\python.exe -m tools.evaluate_generalist `
  --checkpoint runs\generalist-v1\cube-v1\latest.pt `
  --catalog-root data\catalog `
  --matches 1000 `
  --seed 20261212 `
  --device cuda `
  --out runs\generalist-v1\cube-v1\eval-greedy-1000-seed-20261212.json
```

Package the checkpoint, vocabulary, gate, and evidence:

```powershell
.\.venv\Scripts\python.exe -m tools.package_generalist_model `
  --checkpoint runs\generalist-v1\cube-v1\latest.pt `
  --catalog-root data\catalog `
  --evaluation runs\generalist-v1\cube-v1\eval-greedy-1000-seed-20261212.json `
  --evaluation runs\generalist-v1\cube-v1\eval-greedy-1000-seed-20261213.json `
  --out runs\models\generalist-base-v1
```

## Generalist Bootstrap Gate

The fixed-deck +5% Power gate is not appropriate for the first deck-agnostic
model. `--generalist` uses a separate fail-closed bootstrap gate:

- at least 99% of training cards are actually played;
- every catalogue location is sampled without non-uniform drift;
- Power does not regress more than 2% from Greedy and Power per Energy does
  not regress;
- Allocation gains at least 1.5 points of two-lane win rate, improves
  allocation potential, limits overkill regression, and preserves Power;
- Cube reaches at least 40% win rate and at least -0.36 mean Cube EV over at
  least 800 deterministic evaluation matches.

## Completed Run

Imitation data: 22,329 samples from 1,000 matches.

IL validation:

- Top-1: 63.98%;
- Top-3: 85.6%.

Stage evidence:

| Stage | Decisions | Matches | Key result |
|---|---:|---:|---|
| Power | 113,438 | 8,448 | 35.73 Power, 2.036 Power/Energy |
| Allocation | 141,145 | 10,496 | 30.63% two-lane win, 10.44 overkill |
| Cube | 288,205 | 21,376 | 46.1% win, -0.345 Cube EV |

Final action-conditioned projections:

| Target | MAE | Explained variance |
|---|---:|---:|
| Post-play Power | 3.80 | 0.536 |
| Final Power | 8.34 | 0.191 |
| Final allocation | 0.527 | - |
| Terminal Cube | 0.867 | - |

Cross-seed held-out evaluation, 1,000 matches per seed:

| Seed | Win rate | Mean Cube EV |
|---|---:|---:|
| 20261212 | 47.81% | -0.309 |
| 20261213 | 46.16% | -0.339 |

## Artifact And Limitations

The packaged artifact is `runs/models/generalist-base-v1`.

- It recognizes all 607 card entities and all 249 locations.
- It can receive any legal 12-card deck from the active catalogue.
- It is a base candidate, not a replacement for a promoted specialist.
- The two independent panels remain below the 50% champion-promotion target,
  so `model.json` sets `promotion_passed=false`.
- The artifact is nevertheless technically usable: `usable=true`,
  `live_use_allowed=true`, and `performance_warning` records the quality gap.
- A caller-provided deck remains required for live execution; the model does
  not invent or select an account's deck.

## Engine Fixes Required By Generalist Training

Arbitrary deck combinations exposed and fixed four runtime failures:

- Blink no longer tries to move a previous play that changed controller.
- Dynamic overflow actions encode hands beyond 12 cards and distinguish
  duplicate definitions by entity id.
- Multiple back-row Captain Carter effects use a recursion-bounded Power path.
- Full-hand Guardians and Thief's Tools generation no-ops instead of sampling
  a negative count.

