# Progress Log

## Card Engine Semantic Audit

- Audited active catalogue `26f7c21cf40a283f` with the 854-row report
  `runs/card-engine-audit-26f7c21cf40a283f.json`: 345 trigger effect
  operations, 90 static operations, and 47 conditions; zero structural issue
  rows.
- Fixed keyword-as-proxy classification for Ongoing, On Reveal, End of Turn,
  generated character/skill type, and effective copied text.
- Split Deep Space's full card-text disable from Isle of Silence's
  Ongoing-only disable and corrected the model tensor candidate keyword bit.
- The full pytest suite passed with runtime effect coverage enabled; the
  resulting coverage artifact is `runs/effect-coverage-current.json`.

# Session: 2026-12-16 - New Sabah Dump Handoff

- Verified no training Python process is running; SNAP remains open.
- Confirmed the latest artifacts are the stopped Strong Guy update-1238
  checkpoint/metrics, not new-deck progress.
- Added the New Sabah Dump deck, deck-specific strategy and v1 opponent
  library.
- Added current/initial cost fields to engine observations, BepInEx bridge
  parsing/serialization, live observations and policy inputs.
- Added declared-cost/hard-lane strategy conditions, Doomsday initial-Power
  Ongoing targeting, and focused regressions.
- Focused regression groups passed: 49 + 160 + 105 + 82 tests.
- Required live-flow regression group passed: 248 tests.
- Smoke training completed and wrote a 60/42/34-input checkpoint whose
  metadata records the New Sabah Dump deck, strategy, migrated vocabulary and
  `hybrid_no_snap` ownership.
- First 6500-update evidence launch exited at update-1 budget validation after
  projecting 9,009,000 decisions below the 10,000,000 threshold; no checkpoint
  was written.
- Re-launched the evidence run with 8000 planned updates and measured
  1386 decisions/update (projected 11.09M > 10M). Supervisor PID 7136, active
  training child PID 46632, output `runs/new-sabah-dump/cube`.
- Formal updates 1-3 completed critic warmup; update 4 completed the first
  actor PPO update (96.4s, policy loss -0.0177) and update 5 entered rollout.
- Verified the formal `latest.pt` at update 4: token/global/candidate widths
  60/42/34, vocabulary 862, New Sabah Dump deck and strategy paths, migrated
  Anti-Polar warm-start, and `hybrid_no_snap` ownership.
- Formal update 5 completed the second actor PPO update (99.4s, policy loss
  0.0082). At that checkpoint: 5 updates, 640 matches, 6,938 learner decisions,
  latest `latest.pt` 62.3 MB refreshed at 16:00:15, and update 6 entered
  rollout collection. Early win/cube values are rollout diagnostics only.
- Formal update 6 completed (95.8s, policy loss 0.0061, entropy 0.532,
  gradient norm 8.90, approx KL 0.0011, clip fraction 0.0127). Cumulative:
  6 updates, 768 matches, 8,317 learner decisions; `latest.pt` refreshed to
  67.3 MB at 16:03:16 and update 7 entered rollout collection.
- Formal update 7 completed (91.3s, policy loss 0.0008). `latest.pt` refreshed
  to 72.3 MB at 16:06:14; update 8 entered rollout collection.
- Formal update 8 completed (125.7s, 1,877 samples; policy loss -0.0030,
  entropy 0.697, gradient norm 7.38, approx KL 0.00338, clip fraction 0.0645).
  Cumulative: 8 updates, 1,024 matches, 11,600 learner decisions; `latest.pt`
  refreshed to 72.3 MB at 16:10:18 and update 9 entered rollout collection.
- Formal update 9 completed (104.8s, 1,379 samples, policy loss -0.0040).
  `latest.pt` refreshed at 16:13:28; update 10 entered rollout collection.
- Formal update 10 completed (105.5s, 1,367 samples, policy loss 0.0110).
  Cumulative: 10 updates, 1,280 matches, 14,346 learner decisions; `latest.pt`
  refreshed at 16:16:42 and update 11 entered rollout collection.
- Completion verification: only the New Sabah Dump `train-ppo` wrapper/child
  are running (PIDs 7136/46632), no Strong Guy trainer is active, and the
  latest checkpoint metadata records the new deck/strategy paths, 60/42/34
  cost-aware input widths, migrated warm start and `hybrid_no_snap` mode.

# Progress Log

## Session: 2026-12-08 Restart Strong Guy Training

- Refreshed and audited catalogue `27482d306908bed6`: 845 compiled, parsed
  and tested entities with zero training blockers.
- Generated the current active-location Greedy baseline: 46.442 total Power,
  2.897 Power/Energy, 43.25% two-lane wins.
- Started a fresh Power stage under the new training contract:
  `runs\strong-guy-new-method-20261208\power`.
- Wrapper PID `10964` launched hidden training child PID `53436` on CUDA.
- Confirmed Stage A update 1 completed: 1024 matches, 14,805 learner decisions,
  entropy 0.936, approximate KL 0.0172, clip fraction 0.1641.
- Opponent-class metrics are active. With no history snapshots yet, the 30/40
  self/calibrated categories normalize to 456 self matches and 568 calibrated
  matches; history becomes available after update 4 snapshots.
- BC is disabled and deliberate end-turn remains a legal policy action.
- Power passed at update 8 with 118,733 decisions and 8,192 matches:
  53.995 final Power, 3.286 Power/Energy, 57.65% validation win rate and
  +0.15125 cube EV. All 188 active locations were covered uniformly.
- Stopped the redundant remainder of the 24-update Power stage after the
  authoritative gate passed and preserved `power/checkpoint-000008.pt`.
- Started Allocation from that checkpoint with wrapper PID 51772 and training
  child PID 44624.
- Allocation with the deck strategy reached update 8 but failed the fixed
  allocation gate: two-lane 49.375%, second-lane margin 0.871 and overkill
  12.223. Rollout allocation metrics were high because the strategy overrode
  model placement choices in both training and evaluation.
- Stopped the ineffective branch and restarted pure-model Allocation from
  `power/checkpoint-000008.pt` without `--deck-strategy`, with LR 5e-5 and
  wrapper/child PIDs 48704/49924.
- Recognized that resuming from the strategy-trained Power checkpoint still
  preserved human strategy behavior even after removing the runtime strategy.
  Stopped that branch at update 3.
- Started a genuinely fresh pure-model curriculum run at
  `runs\strong-guy-pure-new-method-20261208`: random initialization, no
  `--deck-strategy`, wrapper PID 49476 and training child PID 39552.
- Completed the pure Power branch at update 8 with 116,438 decisions and
  failure of the fixed gate: 44.10% wins, -0.1175 cube EV, 48.294 total Power.
  The broad opponent pool did not transfer to the fixed same-deck Greedy panel.
- Started a same-deck Greedy calibration branch from the pure Power checkpoint
  with no learner strategy, LR 5e-5, wrapper PID 46616 and training child PID
  51952.
- The calibration branch reached update 16 at 46.54% fixed win rate and
  -0.06875 cube EV. Total Power rose to 48.675, within 0.089 of the 5% gate,
  while Power/Energy already passed.
- Started an 8-update extension from the calibration `stage-power.pt` with the
  same pure policy and Greedy opponent calibration. Wrapper PID 34972 and child
  PID 52528.

## Session: 2026-12-08 External RL Training Contract

- Added failing contract tests before implementation for cube objectives,
  opponent quotas, grouped metrics, multi-seed promotion, training budgets and
  default BC behavior.
- Snap/retreat PPO now requires the cube curriculum stage, and cube-stage
  training rejects a non-positive `cube_weight`.
- League selection now chooses self/history/calibrated categories using
  explicit 30/30/40 defaults and applies PFSP only inside the chosen category.
- PPO history now records `opponent_metrics` by category, and the league
  reports its configured weights.
- The fixed validation seed is separate from three derived promotion seeds;
  the final gate runs validation plus the three additional seeds at
  `gate_matches` per seed.
- CLI `train-ppo` now exposes validation/promotion seeds, opponent weights,
  cube weight, evidence/smoke budgets and an explicit BC coefficient.
- Evidence runs require at least 100,000 planned learner decisions. CLI
  validation errors return status 2 without a traceback.
- BC now defaults to zero. Bootstrap datasets remain usable only with an
  explicit nonzero `--bc-coef`.
- Updated README, curriculum training documentation, AGENTS.md training
  evidence rules and the external RL research implementation status.
- Focused learning-path tests pass, the four mandatory live regression modules
  pass, `compileall` passes, and the complete pytest suite exits successfully.

## Session: 2026-12-07 Learned Strong Guy Policy And Rule Audit

- Refreshed SnapComplete and activated `27482d306908bed6`: 845/845/845,
  0 unresolved, 0 training blockers.
- Implemented native `DoomWitch` opponent lane debuff and regression coverage.
- Corrected the stale Majestic Wingbeat test to the active +2 Power value after
  checking the native method's CardDef-driven behavior.
- Added `--allow-end-turn-with-play` so the learner can train deliberate
  passing while retaining the old behavior as the default for other runs.
- Added a native behavior parity report tool and generated the current report:
  799 direct native links, 30 no-effect entities, 16 data-driven generic
  locations, 0 candidate ambiguities and 0 missing tests.
- The full active location/runtime behavior test set passes after the refresh.
- Added compatible resume loading for migrated critic and league snapshots,
  preserving old learned columns while zero-padding newer input features.
- Migrated the 860-vocabulary Strong Guy checkpoint to the 861-vocabulary
  current catalogue and passed a one-update GPU smoke train.
- Started `runs/strong-guy-learned-v1` on CUDA with 512 matches/update, full
  SnapComplete opponent pool, deliberate passing enabled, 200-match evaluation
  every 8 updates and an 800-match paired gate.
- Training through update 48 remained stable. The first saved best is update
  48: 52.26% on the 200-match evaluation, +0.375 mean cubes, 36.795 Power,
  2.612 Power/Energy, 48.5% two-lane wins and 67 retreats. Training continues;
  this is not a promoted model.
- Completed `runs/strong-guy-learned-v1` through update 104 with 723,228
  learner decisions and 53,248 training matches. Update 72 is the selected
  checkpoint: 53.0% / +0.42 Cube EV on the deterministic 200-match evaluation.
- Fixed resume-stage location provenance. A checkpoint trained with a different
  location pool, or an older checkpoint without pool provenance, now resets the
  cumulative location-sampling counters without resetting model history.
- Final 188-location sampling covered 188/188 IDs in 49,152 draws with
  chi-square 175.58 below the 300.8 gate; `Ruins` was 252 versus 261.45
  expected. All 12 Strong Guy cards were used.
- The selected pure policy passed the update-72 paired gate at 61.25% versus
  the 52.19% champion. The packaged strategy was statistically inconclusive
  (72.25% versus 71.94%), so the candidate remains unpromoted.
- Packaged the selected update-72 checkpoint under
  `runs/strong-guy-learned-72-candidate` with `promotion_passed=false`; the
  current `runs/models/strong-guy` champion was not overwritten.
- Restored the archived Zabu and Spectrum Zoo strategy fixtures required by
  existing tests. The required live regression modules, focused learning and
  location modules, and the full repository test suite pass.
- Added reproducible opponent-pool loading from `deck_stats.json`, so candidate
  gates and continued PPO runs do not depend on a live SnapComplete request.
  The current saved pool contains 1,030 executable opponent decks.
- Found and fixed a native-effect runaway: Moon Girl's `copy_hand` ignored the
  seven-card hand limit. A copied Stryfe could resolve Moon Girl's On Reveal,
  create hand copies without bound, then each copied Stryfe triggered again.
  The reproduced match reached 5,001 card instances at turn 3; after the fix
  the same update completed in 128 seconds with normal memory use.
- Targeted greedy/combo fine-tuning reached update 89. Its best 400-match
  package point was update 79 (76.125% versus 74.125%), but an 800-match check
  of adjacent checkpoint 80 tied the champion package at 73.8125% while the
  pure policy won 60.75% versus 52.1875%.
- The plays-only 800-match package (model plays, expert Snap/retreat) scored
  73.3125% versus 73.625%, with Cube EV +0.81125 versus +0.79875. It remains
  statistically tied and unpromoted.
- Active catalogue audit passes at 845/845/845 with zero unresolved or training
  blockers. Native parity records 799 direct behavior links, 30 no-effect
  entities, 16 data-driven locations, zero candidate ambiguities and zero
  missing tests.
- Packaged checkpoint 80 as `runs/strong-guy-learned-80-candidate` with
  `plays_only=true` and `promotion_passed=false`. The current live champion was
  not overwritten.
- Generated 21,540 package-DAgger samples from 1,600 model/tutor matches over
  the cached 1,030-deck opponent field, then fine-tuned with BC coefficient 0.1.
- The final update-88 pure policy passed the 800-match gate at 63.375% versus
  52.1875%. The plays-only package scored 72.875% versus 73.625% with lower
  Cube EV, so it remains statistically tied-to-slightly-worse and unpromoted.
- Packaged update 88 as `runs/strong-guy-learned-88-candidate`, preserving the
  DAgger dataset report, native parity report, 188-location stage gate and
  800-match plays-only comparison.
- Verified the final DAgger run at 800 matches: pure policy 63.375% versus
  52.1875%; plays-only package 72.875% versus 73.625% with Cube EV 0.78 versus
  0.79875. The package remains unpromoted.
- Added replayable action telemetry and a Snap/retreat diagnostic. The original
  learned policy Snapped in 193/200 matches while the champion package Snapped
  in 103/200; the learned policy also retreated earlier. This isolated the
  remaining gap to non-play actions rather than card or lane choice.
- Added weighted BC support for expert examples that waited while Snap or
  retreat was legal, configurable BC steps per update, a model-confidence Snap
  threshold, and a Snap/retreat-only PPO curriculum.
- The best Snap/retreat curriculum checkpoint scored 63.9375% pure and 74.625%
  versus 73.8125% package over 800 matches, with Cube EV 0.85 versus 0.8175.
  The paired package interval remained inconclusive, so it is not promoted.
- Packaged the standard expert-Snap/retreat candidate as
  `runs/strong-guy-learned-88-snap-retreat-candidate` with
  `promotion_passed=false`; it does not claim the model has replaced the
  Snap/retreat expert.
- Added a counterfactual Snap collector that clones each decision and rolls
  both "Snap now" and "continue this turn" to terminal Cube outcome under the
  same deterministic continuation policy.
- Collected 972 counterfactual states from 500 matches. Only 47 supported an
  immediate Snap when the continuation could Snap later in the same turn;
  suppressing same-turn re-Snap increased the useful-Snap set to 67 and made
  mean Snap advantage positive.
- Added a separate Snap decision head trained on the 972 binary labels and a
  PolicyAgent integration that compares Snap against the best continue action.
  Validation fit reached high accuracy, but interaction tests did not produce
  stable Cube improvement across thresholds, so no checkpoint using the gate
  was promoted.
- Completed one on-policy counterfactual iteration from the gate policy:
  500 additional matches produced 917 states with 86 useful Snap labels.
  Combining both rounds gave 1,889 labels; the retrained gate selected 65
  validation snaps (14 true, 51 false) and still failed interaction-level
  threshold tests.
- Expanded the counterfactual set with another 1,000 matches and 2,853 states,
  producing an average Snap advantage of +0.115 and 405 useful Snap labels.
  A 4,742-sample regression value head was trained to predict the Cube
  difference directly.
- The regression head still over-snapped in closed-loop evaluation: at its
  selected margin it Snapped in every one of 100 matches and achieved +0.47
  Cube EV versus +0.96 for the expert package. Counterfactual value learning is
  retained as tooling, but not used for promotion or live control.
- Tested removing deck-specific card/location adjustments while retaining the
  expert Snap/retreat layer. The 800-match raw-model-play package scored
  73.75% versus 75.6875%, so the card and placement corrections are still
  earning measurable strength.
- A logit ensemble of update 88 and the earlier learned checkpoint improved the
  800-match package to 74.625% versus 73.8125%, with Cube EV +0.84875 versus
  +0.8175. The paired interval remained inconclusive and the package was not
  promoted.
- Added fixed-location match support and a location-stratified evaluator. The
  188 x 10 held-out panel scored the learned policy at 69.28% versus 56.25% for
  the champion, with Cube EV +0.3787 versus +0.1761.
- The weakest stable locations were Worldship, Panoptichron, Sandcastle,
  Starlight Citadel, Survivors Camp, Camp Lehigh, KVCH and Spider Island.
  Their mechanics involve destruction, location movement, early game end,
  generated cards, transformations and mandatory moves.
- A four-update hard-location oversampling experiment failed its stage gate:
  the 200-match hard-location evaluation reached only 49.5% and +0.14 Cube EV.
  It was not promoted or used for further training.
- Opened the long-running goal to replace tactical hand-authored corrections
  with a pure learned Strong Guy policy while retaining legality and live
  safety scaffolding.
- Read the existing planning, REA and RL supervision instructions.
- Inspected the current catalogue, model manifest, live decision path and
  recent Strong Guy match traces.
- Confirmed the active catalogue is currently stale, has 610 card-like
  definitions and 249 locations, and includes the full 12-card deck.
- Confirmed live and training disagree on deliberate end-turn availability.
- Confirmed the latest Murderworld live defect occurred after the raw model had
  selected the safe middle lane, showing that a tactical correction layer can
  reduce decision quality.
- Added persistent phases for rule conformance, training-contract repair,
  teacher-data generation, pure-model training, deterministic evaluation and
  final scaffolding simplification.
- No training or live-policy replacement was started in this step.

## Session: 2026-12-02 Anti-Polar Magneto Full Curriculum

- Decoded the user's deck code and started the fixed-deck training workflow.
- No Strong Guy model assets will be overwritten.
- Added the Anti-Polar Magneto deck and simple inspectable strategy assets.
- Added six focused deck-strategy tests through the real decision path.
- Active catalogue audit passes at 841/841/841 with zero training blockers.
- Generated 141,255 BC decisions, then trained IL to 69.5% best Top-1.
- Power passed: 90,561 decisions, 8,192 matches, 45.14 total Power,
  2.567 Power per Energy.
- Allocation PPO regressed the independent gate. Allocation IL was retained as
  the actor and passed the external 800-match gate at 53.88% two-lane wins.
- Cube passed: 123,335 decisions, 12,288 matches, 64.57% stage win rate and
  +0.31 Cube EV.
- Final pure evaluation: 67.5% wins and +0.586 Cube EV.
- Final guarded package: 73.44% wins and +0.781 Cube EV; package interval was
  inconclusive, so the artifact is usable/live-selectable but not promoted.
- Packaged `runs/models/anti-polar-magneto` with all stage gates and evidence.
- Required live regression modules pass except the known missing historical
  Zabu fixture. The full suite excluding the known historical missing-fixture
  tests passes; the unfiltered suite fails only those missing assets.

## Session: 2026-12-01 Strong Guy Current-Location Retrain

- Confirmed the promoted Strong Guy checkpoint predates the new location
  features and still runs with zero-padded 26/20/12 input projections.
- Opened the full current-location retrain plan from the promoted champion.
- Integrated shared location-profile scoring into deck placement and allocation
  choices.
- Removed mechanical fill priority from Reed's Lab, Clubhouse, Sacred Timeline
  and unconditional Sanctum filling; removed generic Vormir destroy risk,
  corrected Hotel Inferno as a positive reveal-turn play, and removed Orchis
  Forge's generic card-advantage bonus.
- Fixed-deck dataset generation, PPO, stage baselines and checkpoint gates now
  use the 188 executable active locations by default.
- Added real-path Strong Guy tests for Brooklyn Bridge, Bifrost, Vormir and the
  revised base-location tags; the focused location/model test set passes.
- Migrated `runs/models/strong-guy/best.pt` to
  `runs/strong-guy-location-v2/migrated-champion.pt`: 26/20/12 inputs were
  preserved and zero-padded to 58/40/32.
- Refreshed the active SnapComplete catalogue snapshot to pass the training
  freshness gate; the catalogue version remains `601770edf1a0c195`.
- Measured the revised active-location Greedy baseline: 45.763 total Power,
  2.878 Power/Energy and 42.9% two-lane wins.
- Generated 63,216 current-location BC decisions across 56 executable meta
  decks, then trained IL to 62.68% Top-1 / 87.5% Top-3.
- Power passed its gate: 8,192 matches, 119,722 decisions, 50.328 Power,
  3.073 Power/Energy and 55.11% evaluation wins.
- Allocation initially missed the two-lane gate. Added a final-turn two-lane
  planner and an allocation-focused 26,018-decision teacher set.
- Allocation then passed: 800-match evaluation produced 50.75% two-lane wins,
  10.315 overkill, -0.0339 allocation potential, 50.855 Power and 58.42% wins.
  The gate is attached to `runs/strong-guy-location-v2/allocation-v2/best.pt`.
- Completed Cube-v2 with 12,288 matches and 162,856 decisions. The final
  800-match stage gate passed at 51.95% wins and +0.2225 Cube EV; all 188 active
  locations were sampled with chi-square 194.33 below the 300.8 limit.
- The 800-match paired champion gate did not promote the candidate: pure win
  rate was 60.875% versus 63.1875% for the old champion, and package win rate
  was 66.5625% versus 67.0625%. The candidate remains usable and live-selectable
  but does not replace the promoted Strong Guy Champion.
- Packaged `runs/models/strong-guy-location-v2` with 58/40/32 inputs, updated
  strategy semantics, active-location evidence and both promotion reports.
- All tests outside the pre-existing missing run-asset fixture files pass.
  BepInEx, live-control and autoplay regression suites pass.

## Session: 2026-12-02 Bar With No Name Fix

- Traced the screenshot to `runs/autoplay/match-1832.json`: turn 4 played
  Strong Guy into a 1:0 Bar With No Name, making it 5:0.
- Reproduced the missing hard safety classification with a failing regression
  test, then fixed the least-Power lead predicate.
- Focused location tests, required live regression modules and the full suite
  excluding the two known missing run-asset files pass.

## Session: 2026-11-30 Generalist Location Reasoning v2

- Confirmed the pasted location notes are newer than the previous checkpoint
  and were not used during training.
- Opened a full multi-phase plan covering active-location capture, structured
  profiles, dynamic features, data regeneration, retraining, and evaluation.
- No training has been started yet; the feature contract must be tested first.
- Captured SnapComplete's live location lifecycle: 189 active records, 188
  executable engine locations after excluding `RevealOn1`.
- Added the reproducible lifecycle client and bundled source/hash data.
- Added active-pool sampling to the engine, dataset generation, PPO, and
  generalist evaluators.
- Expanded card/location profiles and dynamic observations with turn windows,
  hand value/core counts, payoff compatibility, adjacent-location semantics,
  movement destinations, generation timing, and collapse/uncertainty signals.
- Added tests for the active pool, Vormir payoff matching, Brooklyn's turn-5
  window, Bifrost destination semantics, and repeat versus one-shot generation.
- Focused reasoning/tensorizer/generalist tests pass, including all mandatory
  live regression tests.
- Measured the new active-location Greedy baseline over 1,000 matches:
  36.194 total Power, 1.9776 Power/Energy and 41.95% two-lane wins.
- Generated 21,876 v2 BC samples and trained IL to 64.32% Top-1 / 86.3%
  Top-3.
- Completed Power with 8,448 matches and 113,527 decisions; the 800-match gate
  passed at 35.819 total Power and 2.026 Power/Energy.
- The first Allocation run failed its gate and was not promoted. Built
  22,258 allocation-aware teacher samples, then completed Allocation with
  8,256 matches and 111,626 decisions. The final gate passed at 35.281 Power,
  34.75% two-lane wins, -0.306 allocation potential, and 9.326 overkill.
- Completed Cube with 12,032 matches and 161,343 decisions. The 800-match
  quality gate passed at 48.24% wins and -0.280 Cube EV.
- Corrected initial-location accounting and audited 12,032 resets across the
  188 executable active locations: chi-square 190.79 against a 300.8 critical
  value.
- Independent active-location evaluations: 48.19% / -0.313 on seed 20261212
  and 46.75% / -0.394 on seed 20261214. The full 249-location robustness panel
  scored 47.33% / -0.366 on seed 20261213.
- Packaged `runs/models/generalist-base-v2` as usable, live-use-allowed and
  explicitly not champion-promoted.
- All tests outside the two existing run-asset fixture suites pass. The full
  suite's only remaining failures are missing historical
  `runs/spectrum-zoo.strategy.json`, `runs/zabu-front-row.*` files; all
  required live modules and the affected generalist/feature tests pass.

## Session: 2026-11-24 - Strong Guy Deck

- Validated the supplied deck and screenshot against the active catalogue.
- Confirmed all 12 effects compile and execute.
- Identified the existing Power head as state-level rather than per-candidate.
- Started the TDD implementation for deck strategy and candidate post-play
  Power projection.
- Added the user's 12-card deck, Strong Guy strategy profile and Chinese guide.
- Activated catalogue `601770edf1a0c195` after implementing Sir Percy Black
  Knight and fixing SnapComplete routePrefetch discovery.
- Added a per-candidate post-play Power projection head, PPO supervision,
  projection metrics and a `ProjectedPowerAgent` that can change lane but not
  card choice.
- Trained Stage A, generated DAgger labels, trained IL and continued PPO with
  low-weight BC.
- Stage-A 1000-match gate passed for the guided package. Strong Guy is stored as
  an unpromoted Power-stage candidate at `runs/models/strong-guy`.
- Full repository tests and required live regression tests pass.
- Opened the Allocation continuation from the passed Power checkpoint.
- Added a state-level allocation guard and validated it on 1000 paired matches;
  Stage B passed with 47.7% two-lane wins and 8.865 overkill.
- Added candidate-level post-play allocation prediction and metrics.
- Fixed unjustified model retreats so only the shared risk rule may return a
  Retreat action.
- Completed 24 Cube updates and passed the external Cube gate.
- The final 800-match pure panel validated a large model improvement, but the
  deployment package remains statistically tied with the allocation champion,
  so no live promotion was made.

## Session: 2026-11-24 - Live Allocation DAgger

- Opened implementation of the live-state DAgger pipeline.
- Confirmed the executed live action must remain champion-controlled while the
  candidate and teacher are recorded as shadow advice.
- Added `LiveDecisionAdvisor`; candidate and teacher outputs are recorded with
  legal indices, legal-candidate sets and source hashes.
- Added `LiveControlCenter` session metadata and per-decision advice without
  changing the executed action.
- Added `--shadow-checkpoint`, `--shadow-strategy` and `--teacher-strategy` to
  autoplay.
- Updated the live converter to prefer legal teacher labels in `auto` mode,
  exclude accepted actions that did not advance state, and report label-source
  counts.
- Filtered illegal BC labels before PPO BC sampling.
- Full test suite and the required live regression suite pass.
- Real-client shadow verification is queued for the next authorized launch;
  `runs/STOP` currently requests a stop and SNAP is not running.

## Session: 2026-11-23 - Power/Allocation/Cube Curriculum

- Activated the 840-entity Ranked catalogue in both `data/catalog` and
  `runs/spectrum-zoo.catalog`; the training audit reports zero blockers.
- Added source-hash-guarded aliases, explicit semantic overrides, and runtime
  handlers for new ally terminology, Jotunheim Foundry, Knight's Vow,
  Nidavellir Starforge, Elder Dragon, Lancelot, and related effects.
- Added complete independent card/location profiles, sparse interaction rules,
  catalogue/profile hashes, a coverage manifest, and shared profile use by the
  tensorizer and deterministic expert.
- Added staged rewards, four model outputs, selective privileged critic use,
  temperature-mixed PPO log-probabilities, bounded auxiliary objectives,
  complete schema-v2 state, PFSP opponent/deck statistics, paired gates, and
  stage-gated promotion.
- Added 1000-game baseline evaluation plus 10,000-game location sampling tests.
- Removed engine/profile training hot spots and brought CUDA sampling above the
  10x throughput target.
- Full repository tests pass.
- Fixed legacy 18/10-feature checkpoint loading by zero-padding only the input
  projection columns; no checkpoint file was overwritten.
- Restarted the real Spectrum Zoo v7 autoplay process and confirmed it stayed
  alive past model loading instead of exiting with code 1.
- Preserved the Stage-A checkpoint at update 6 when a repeat-On-Reveal
  recursion bug appeared, added a two-repeater regression test, fixed the
  recursion guard and resumed training instead of restarting from zero.
- Fixed CUDA RNG-state deserialization so schema-v2 GPU checkpoints resume.
- Stopped the unstable Stage-A continuation at update 10 when KL/gradient
  exploded, fixed the clamped-ratio KL defect, added early stopping, and
  resumed with a bounded `2e-5` learning rate and `target_kl=0.03`.
- Completed Stage A at 100,708 learner decisions and 8,192 matches. Its
  1000-match external gate passed with 51.315 final Power (+12.8% over the
  45.481 baseline) and 2.6428 Power per Energy (+7.2%). All 249 locations were
  sampled uniformly, and the passed gate is attached to `stage-power.pt`.
- Started Allocation on top of the passed Power checkpoint. Cross-stage resume
  now intentionally resets stage metrics, location counts and stage gates
  while preserving model, critic, optimizers, league and RNG state.

## Session: 2026-11-12 - Zabu Front-Row Chosen Deck

### Discovery
- **Status:** complete
- Decoded and validated the user-provided 12-card deck code.
- Matched all cards against active SnapComplete snapshot
  `97d6a9b1c7826a4a`.
- Captured exact card effects and identified the executable combo families.
- Preserved all existing worktree changes.

### Implementation and training
- **Status:** complete for the simulator handoff
- Added the Zabu front-row deck and a per-card combo strategy.
- Added turn priorities, activation rules, exact-one-play protection and lane
  cues for front rows, enemy text and same-lane partners.
- Refreshed SnapComplete to `2072a6b44b8bf9dd`; implemented Lancelot and Mordred
  and reached 836/836 compiled, parsed and tested entities with zero blockers.
- Fixed recursive Jocasta activation and added regression coverage.
- Implemented the user-specified lane-count, total-Power, then random priority
  rule and formal tests.
- Trained 60 updates from scratch, rolled back from update 60 to update 20, then
  trained 40 more and rolled back from update 40 to update 25.
- Rejected a one-match interactive update after it induced immediate retreat.
- Added batched assistant-vs-model interactive PPO and a manual match console.
- Preserved the model's lane when a combo rule changes only the card choice.
- Added cube-risk rules from observed play: no blind early Snap, narrow
  high-confidence Snap, and a bounded retreat rule for snapped two-lane losses.
- The accepted simulator candidate is
  `runs/models/zabu-interactive-batch5/latest.pt`.

### Verification
- **Status:** complete
- Full suite: 1,653 tests passed.
- Catalogue audit: 836 compiled, 836 parsed, 836 tested, 0 unresolved.
- Candidate versus greedy across three independent seeds: 500 matches,
  268 wins, 222 losses, 10 draws, 54.69% win rate, `+0.10` mean cubes.
- Assistant personal matches: 22 games, 19 wins, 3 losses, net `+23` cubes.
- Live execution remains closed because this run did not request or calibrate
  real-client control.

## Session: 2026-11-02 — Full Released Ranked Pool

### Requirements & Planning
- **Status:** complete
- Scope fixed to Ranked-only released objects.
- Fixed deck, Meta opponent pool, update policy and cube-EV objective confirmed.
- GPU PyTorch installed and verified.
- Detailed TDD implementation plan written.

### Implementation
- **Status:** complete for the released Ranked pool; formal training remains a separate run
- Tasks tracked in `task_plan.md` and the detailed plan.
- Added SnapComplete safe literal parsing and release-gated sync.
- Added immutable candidate/activation snapshots and `catalog-audit`.
- Added dynamic pending-choice actions and deterministic event queue primitives.
- Added fixed-deck selection, `runs/fixed-deck.json`, and Meta 80/20 splitting.
- Added dynamic candidate padding, CUDA auto-selection and fixed-deck PPO inputs.
- Live audit: 831 Ranked entities, 205 exact implementations, 626 unresolved.
- Structured parser covers 831/831 object texts; executable coverage remains 205.
- Effect inference now hard-fails unless the source description language is English.
- Fixed deck now has 12/12 executable cards; 50 random-action smoke matches completed.
- Native IL2CPP recovery exported all 4,040 behavior-related methods. The
  save/restart Ghidra workflow resolved write-barrier thunk truncation and
  produced complete pseudo-C for all 980 behavior static constructors.
- Direct client-to-engine translation added native implementations for Aero,
  Crystal, Drax, Typhoid Mary, Vision, Warpath, Black Bolt, Colleen Wing,
  Dagger, Daken, Domino, Sunspot and White Tiger, including Muramasa Shard.
- Latest SnapComplete candidate audit: 392 exact objects, 439 unresolved.
- Recovered token methods from the 58.15.1 client and implemented Brood,
  Mister Sinister, White Widow, Broodling, Sinister Clone and Widow's Kiss.
- Latest SnapComplete candidate audit: 396 exact objects, 435 unresolved.
- Added native rules for Frigga, Ghost-Spider, The Hood, Hydro-Man, Cloak,
  Mojo, Orka, Omega Red, Ms. Marvel, Black Cat, Moondragon, Starbrand, Ozymandias,
  The Living Tribunal, Cassandra Nova and Dragon of the Moon.
- Fixed named-card auras to match the target card definition rather than the
  aura source, restoring correct DoomBot 2099 and Rock aura behavior.
- Latest SnapComplete candidate audit: 412 exact objects, 419 unresolved.
- Added native resurrection rules for Ghost Rider, Firelord, Elixir, Hela and
  Adamantium Infusion, plus Galactus's guarded location destruction.
- Latest SnapComplete candidate audit: 418 exact objects, 413 unresolved.
- Added Subterranea, The Hub, The Triskelion, The Peak, Weirdworld,
  Worldship, TVA and Tva location rules from native methods.
- Latest SnapComplete candidate audit: 426 exact objects, 405 unresolved.
- Added Daily Bugle, Great Portal, District X, Transia and World Forge.
- Latest SnapComplete candidate audit: 431 exact objects, 400 unresolved.
- Added X-Mansion, Sakaar, Mirror Dimension, Los Diablos and Noob Dimension.
- Latest SnapComplete candidate audit: 436 exact objects, 395 unresolved.
- Added Corvus Glaive, Gwenpool, Bastion, Baron Zemo, Annihilus,
  Baron Mordo, Iron Lad, Chameleon, Absorbing Man and Astral Projection.
- Latest SnapComplete candidate audit: 446 exact objects, 385 unresolved.
- Added Diamondback, Jack Flag, Victoria Hand, Sword of Fu Xi and Lin Lie.
- Latest SnapComplete candidate audit: 451 exact objects, 380 unresolved.
- Added Red Hulk, Isca, Mary Jane, Zombie Power Man, Madripoor and Stark Island.
- Latest SnapComplete candidate audit: 457 exact objects, 374 unresolved.
- Added Baxter Building, Crown City, Clown City and The Nexus.
- Latest SnapComplete candidate audit: 461 exact objects, 370 unresolved.
- Added SouperFlow, Souperflow, Duck World, New York and Jean Grey School.
- Latest SnapComplete candidate audit: 466 exact objects, 365 unresolved.
- Added Titania, Elsa Bloodstone, Echo and Lockheed; corrected Silk location
  filtering.
- Latest SnapComplete candidate audit: 470 exact objects, 361 unresolved.
- Added Thaddeus Ross, Ta Lo, Marvel Boy and Eson.
- Latest SnapComplete candidate audit: 474 exact objects, 357 unresolved.
- Added The Abbey, White Hot Room, Clubhouse and Danger Room.
- Latest SnapComplete candidate audit: 478 exact objects, 353 unresolved.
- Added Death Fractured Frontier, Blob, Hulkbuster and Agony.
- Latest SnapComplete candidate audit: 482 exact objects, 349 unresolved.
- Added Maria Hill, Nick Fury, Master Mold, Mystique, Magneto and Namora.
- Latest SnapComplete candidate audit: 488 exact objects, 343 unresolved.
- Added Mother Askani, Man-Spider and Jessica Jones.
- Latest SnapComplete candidate audit: 491 exact objects, 340 unresolved.
- Added Dragon Lord, Anti-Polar Magneto, Esme Cuckoo, Kraglin, Mind Shot and
  Lamentis-1.
- Latest SnapComplete candidate audit: 497 exact objects, 334 unresolved.
- Added Luna Snow and exact Ice Cube behavior.
- Latest SnapComplete candidate audit: 498 exact objects, 333 unresolved.
- Added Makkari, Morgan le Fay, Negasonic Teenage Warhead, Once And Future
  and Odin.
- Latest SnapComplete candidate audit: 503 exact objects, 328 unresolved.
- Added Kahhori, Karen Page, Kluh, Lady Bullseye and Miek from their 58.15.1
  native behavior methods.
- Latest SnapComplete candidate `99561321efa5fb27`: 508 exact objects,
  323 unresolved.
- Added Ghost The First Rider, Shanna, The Inversion, Tombstone, Spider-Man,
  Uncle Ben, Fallen One, Sage, Starhawk, Vibro-Shock Gauntlets, Viper, Bolts of
  Balthakk, Red Shift, Zero, Terrax, Toxie Doxie, Wave and Ultron Soul Stone.
- Added passive handling for Illusion, Mysterio's unrevealed token, Scarlet
  Spider Clone, The Void, J. Jonah Jameson and Fogwell's Gym where the client
  behavior has no battle-state effect.
- Latest SnapComplete candidate `d2f42094529e7434`: 532 exact objects,
  299 unresolved.
- Added dynamic Activate actions to the engine, environment observation,
  serialized action type, dynamic ML action mapping and tensorized candidate
  scoring.
- Added native Activate rules for Jennifer Kale, Hellcow, Black Widow, Karima
  Shapandar, Lasher, Warlock, Fantasticar, Awesome Andy, Black Swan, Bullseye,
  Chamber, Cobra, Danger, Fan Fei, King Eitri, Maverick, Scarlet Spider,
  Spider-Ham, Jocasta, Invisible Woman, Sparky, Zombie Captain Marvel and
  Fenris Wolf.
- Latest SnapComplete candidate `002b337bc11be2c2`: 563 exact objects,
  268 unresolved.
- Added post-resolution next-card lifecycle handling plus native rules for
  Arana, Kid Omega, Lockjaw, Magus, Symbiote Spider-Man and Askanison.
- Latest SnapComplete candidate `699dcb05acb17e41`: 569 exact objects,
  262 unresolved.
- Added reusable Objective evaluation and native rules for Wolverine, Juggernaut,
  Caliban, Archangel, Storm, Selene, Gambit, Stryfe and Polaris Horseman
  variants.
- Fixed copied-text execution so `run_effects` and trigger discovery use the
  effective copied specification instead of only the base card definition.
- Latest SnapComplete candidate `78d1801c4908dc6f`: 578 exact objects,
  253 unresolved.
- Added native Sentry, Morph, Polymorph, Sersi, Nightmare, Rogue,
  Rogue Scion of Division, Tao Mandala and Mysterio rules, including runtime
  identity transformation and copied Ongoing/On Reveal execution.
- Latest SnapComplete candidate `0a092da108e1d690`: 587 exact objects,
  244 unresolved.
- Added native Jim Hammond, Superior Spider-Man, Viv Vision, Aunt May,
  Hellcow Fractured Frontier, Human Torch First Steps, Hydra Bob,
  Mister Fantastic First Steps, Tarantula, The Thing First Steps and
  Warrior Falls rules.
- Latest SnapComplete candidate `f53d0c24c63c26ec`: 598 exact objects,
  233 unresolved.
- Added native Gorgon, Scorpion Brand New Day, Speed, Joaquin Torres,
  Gladiator, Grand Master, Leader, Shuri and Spider-Sense rules.
- Latest SnapComplete candidate `443bece24dc17035`: 607 exact objects,
  224 unresolved.
- Added native Game Start behavior for Arishem, Hulkling and Uatu from their
  58.15.1 behavior methods: deck injection, random 6-Cost text copy, and
  observation-only location identity visibility.
- Added Agamotto from `AgamottoBehavior.AddSpells` and
  `Spell02AgamottoBehavior.BuffAndDraw`: shuffle all four Ancient Arcana,
  apply Temporal Manipulation's permanent +3 Power, and return the owned
  Agamotto to hand from deck or a graveyard.
- Latest SnapComplete candidate `267bb680b223950c`: 612 exact objects,
  219 unresolved.
- Added native resolved-card triggers for Nebula, Nicholas Scratch, Werewolf By
  Night, Xorn, Wiccan, Ezekiel Sims, Hercules and Redwing.
- Added native copy/steal rules for Copycat, Scream, Super-Adaptoid, Silver
  Surfer First Steps and Nova Frankie Raye.
- Added snap/retreat and setup behavior for Weapon X Facility, The Seventh
  Cosmos, Mount VeSPEWvious, Mount VeSPEWvius, Mount Vesuvius, Sanctum
  Snaptorem, The Sandbar and Fractured Frontier.
- Added scheduled behavior for Cave of The Dragon, Celestial Circuit, Genosha,
  Rocket Pad and Starlight Citadel.
- Latest SnapComplete candidate `91c4467400ba6b98`: 638 exact objects,
  193 unresolved.
- Added shared `after_any_card_destroyed` triggers and native behavior for
  Angel, Firehair and Marrow.
- Added native Bruce Banner transformation, Sandman next-turn cost inflation,
  and Shadowlands Daredevil Demon shuffling/high-Power draw growth.
- Latest SnapComplete candidate `069b1bf864904706`: 644 exact objects,
  187 unresolved.
- Added the shared `game_end` trigger phase with retreat/truncation exclusion,
  then implemented Captain Marvel, Dracula, M'Baku and Martyr from native
  58.15.1 behavior.
- Latest SnapComplete candidate `e2cb9ba9195f93c8`: 648 exact objects,
  183 unresolved.
- Added end-of-turn Snap behavior for Isle of SHHHHH, Pool's School, The Peek
  and Weapon XI Facility.
- Latest SnapComplete candidate `ea27b87d3ee4fa12`: 652 exact objects,
  179 unresolved.
- Added Flooding, Josie's, Kamar-Taj, Mindscape, Parker Industries and Pet
  Mansion with native reveal, repeat, hand-swap and play-limit semantics.
- Latest SnapComplete candidate `44b885bc62691e3c`: 658 exact objects,
  173 unresolved.
- Added Astral Plane zero-Power hand copies, Great Web end-turn movement,
  The Raft first-fill breakout and Stark Industries random Power splitting.
- Latest SnapComplete candidate `b14354742a4fdf12`: 662 exact objects,
  169 unresolved.
- Added a reusable location `after_card_resolved` phase with per-location,
  per-player one-shot state.
- Translated Black Vortex, Crimson Citadel, Krakoa and Tarnax from their native
  58.15.1 behavior methods, including random definition filters, modifier-free
  morphing, cross-board Power theft and deck-top Power addition.
- Latest SnapComplete candidate `846331c589a76bfa`: 666 exact objects,
  165 unresolved.
- Added native Beast, Black Knight, Blink and Boomerang actions, including
  temporary next-turn cost modifiers and trigger-card Power context.
- Added Project Unicorn, Sanctuary II, Valentina, Weapon X Wolverine, Ultron,
  Power Shot, Snowguard, Grapple Arrow, Mind Stone and Rocket & Groot rules.
- Added one shared game-end reveal queue for Dark Dimension, Invisible Woman,
  Supergiant and Malekith.
- Exported `ZombieHordeAbilityDef.GrowZombieHorde` from the retained full
  Il2CppDumper/Ghidra toolchain and translated the Zombie Horde card/location
  family from that core implementation.
- Added Thanos and Infinity Ultron stone families, including all-six-stone
  Power, Soul protection, unrestricted Thanos play and Ultron-stone targeting.
- Latest SnapComplete candidate `20f6a47870e58515`: 707 exact objects,
  124 unresolved.
- Restored client card-slot row semantics from exported core IL2CPP methods:
  slots 0-1 are front row and slots 2-3 are back row.
- Added front/back-row effects for Captain Carter, Cosmic Ghost Rider, Crimson
  Behemoth, Fin Fang Foom, Mosh Pit, Prodigy, Sandstorm, En Sabah Nur and
  Apocalypse, Celestials' Chosen.
- Latest SnapComplete candidate `1c35dd7555b5fa4a`: 716 exact objects,
  115 unresolved.
- Added discard/destroy history, Tahiti zone-departure copies, Colonel America
  distinct-turn buffs and Fantomex Activate gating.
- Added opening-hand snapshots for Moira X and Sacred Timeline, plus Celestial
  Burial Ground same-Cost replacement and TOV Infection played-card scaling.
- Latest SnapComplete candidate `d17a93b589e3dce7`: 723 exact objects,
  108 unresolved.
- Added Shou Lao two-card-turn history and Star-Lord Master of the Sun
  excess-Energy history.
- Added Vampire Killmonger end-of-turn Spear generation and Vampiric Spear's
  opponent-hand steal through the active Killmonger.
- Latest SnapComplete candidate `8bd146f1bd08be6b`: 727 exact objects,
  104 unresolved.
- Added Galacta first-other-location per-turn buffs and Iron Patriot delayed
  generated-card discounts.
- Latest SnapComplete candidate `e2296c5777dc41a4`: 729 exact objects,
  102 unresolved.
- Added reusable native rule families for filtered location auras/costs,
  move/play restrictions, exact-play conditions, deck/hand adjustments,
  recurring location energy, and generated cards.
- Fixed replay conformance to construct the recorded locations before location
  effects execute, preventing leaked random-location flags.
- Added native actions for filtered ongoing auras/counting, set/afflict/area
  power, whole-hand discard, cost-filtered return, generated cards, shuffled
  Rocks, random enemy movement, and cost-filtered draws.
- Added Moveable/move-trigger semantics, enemy movement locks, restriction
  bypass, and destroyed-card replacement from named, hand or deck sources.
- Added filtered ongoing cost auras, minimum-cost handling, created-card cost
  reductions, highest-power conditional costs and deck-top cost reduction.
- Added deck comparison, opponent/all-hand affliction, even/lowest-power
  discards, area stealing, previous-played-power copying and adjacent auras.
- Added reusable scheduled-location actions for side recruitment, transform,
  switch sides, return-and-double, flooding, end game, deck recruitment and
  end-of-turn multi-card destruction.
- Added location rules for ignored lane power, disabled text/Ongoing, reveal
  power, per-Snap growth, Ongoing-count growth and card-count advantage.
- Added trigger-card context and native actions for deck-top placement,
  lowest-cost hand copying, opponent-hand pulling and multi-location copying
  after destruction.
- Added discard-count and opponent-hand-count scaling, max-energy loss, full
  hand conditions, cost-based location locks and conditional play restrictions.
- Added discard-trigger return-with-cost, jump-to-lowest-lane, fill-random-hand
  and return-with-self/ally buff actions.
- Known implementations are now reusable only when the normalized SnapComplete
  English text still matches; stale text values fail closed. Twelve drifted
  entries were reviewed and updated, including Klaw changing from +7 to +6.
- Added explicit match-location configuration for deterministic engine tests,
  sequence restrictions, turn-based location costs/energy, enemy low-power
  removal, enemy movement and return-count power growth.
- Added after-play location actions for destruction, delayed energy, deck
  banishment, shuffling Rocks, discard, Snap-scaled power, movement and switch.
- Added on-draw, self-drawn and returned-to-hand events plus draw-time location
  power/cost modifiers.
- Added ability-removal selectors for unrevealed enemies, End of Turn cards,
  high-cost opponent hand cards and Ongoing cards in deck.
- Exported and checked `Game.CreateCard`, `Game.MoveCardToZone`,
  `Card.LatestResolutionOrder`, and `ZoneId` from the installed client.
- Added Quantum Tunnel, X-Mansion Ruins, Yashida Base and Valley of the Hand
  with native trigger timing, fallback ordering and zone-history semantics.
- Latest SnapComplete candidate `059ec48ff6947387`: 733 exact objects,
  98 unresolved.
- Fixed SnapComplete generated-object closure to honor `parentLocations`, and
  excluded `RevealOn1/2/3` unrevealed UI indicators from the Ranked pool.
- Added native rule coverage for Destroyed Mansion, Vibranium Mines, Lemuria,
  Valhalla, Time Theater, Peni Parker, SP//dr, Phoenix Force, Strange Supreme,
  Surge, Pixie and Mole Man.
- Latest SnapComplete candidate `63355048a6a71424`: 746 exact objects,
  83 unresolved.
- Added native rules for Essex's Lab, Skrullos, Kvch, Hospice, Doctor Octopus
  Fractured Frontier, Drax Avatar of Life, Loki, Zombie Black Cat, Superior Iron
  Man and Aurora.
- Latest SnapComplete candidate `30197490a98073da`: 756 exact objects,
  73 unresolved.
- Added shared card-entry-to-hand detection for The Collector, excluding cards
  drawn or directly moved from deck.
- Added native first-play-location constraints for Jean Grey and Red Room.
- Latest SnapComplete candidate `26747952bd3742cc`: 759 exact objects,
  70 unresolved.
- Added native pre-card-resolution Herald tracking, objective-based Punisher
  War Machine progression, Daredevil/Howard visibility, and copied-Ongoing
  execution for Super-Skrull and Moonstone.
- Added Roxxon Plaza paid movement and the Shang-Chi Master of the Rings /
  Ten Rings / Ten Rings Upgraded family.
- Latest SnapComplete candidate `f6a1eeb22b5a983e`: 767 exact objects,
  62 unresolved.
- Added permanent-Power-increase reaction events and completed Clea, Sebastian
  Shaw, Sub-Mariner and Venus with recursion protection.
- Latest SnapComplete candidate `cebbbe54d60d6300`: 772 exact objects,
  57 unresolved.
- Final SnapComplete snapshot `f7e4f55aca2f1372`: 829 exact compiled objects,
  829 behavior-test references, 0 unresolved effects and 0 training blockers.
- Activated refreshed SnapComplete snapshot `5da598d50c64c62e` after fixing
  compiler shadowing for Kate Bishop, Infinity Ultron and Cloning Vats.
- Added executable-reference closure to the training gate and audit:
  `card_def_id`, `card_def_ids`, `next_def_id` and `location_def_id` must resolve
  by exact runtime ID, while extra locally injected generated cards are allowed.
- Regenerated the weekly Infinite 250+ fixed deck: 260 games, 61.54% raw win
  rate, +0.45 cubes/match.
- Added object-level behavior tests for every active Ranked catalogue entity.
- Runtime-instrumented the full suite: 337/337 card effect operations and 46/46
  conditions now execute in automated tests.
- Added a parametrized public-engine smoke pass for all 829 active entities,
  including invariant checks for negative costs, duplicate occupancy and
  invalid board locations.
- Added a 100-match seeded random-action invariant test over the full active
  Ranked registry and current fixed deck.
- Fixed Colossus Power-reduction protection, Knowhere On Reveal blocking,
  temporary draw discounts, Sakaar Grand Prix's next-turn Energy reward, and
  Asgard's two-card draw count.
- Added a training-gate blocker whenever a future catalogue entity has no named
  behavior test.
- Confirmed the remaining acceptance gap is external real-match data: the local
  idle state, logs, and four startup snapshots contain no complete recorded
  Ranked games for the planned 100-match conformance corpus.
- Installed REA 6.8.0 with Node 24.22.1, Ghidra 12.1.4 and JDK 21, then
  registered it with Codex. The full IL2CPP inventory exceeds REA's 64 MiB
  report allowance; method-level work continues through retained Ghidra exports.
- Replaced the unavailable real-replay gate with two fixed-deck pure policy
  self-play. The training side alternates decks A and B each match while the
  opponent is the current policy.
- Recovered core zone capacity behavior: Hand max is 7 and Location max is 8
  overall (four slots per player side). `Zone.MoveCard` refuses a destination
  without an empty slot, so full-hand draws and returns leave the card in its
  source zone.
- Added risk-aware retreat behavior when the opponent has snapped and two lanes
  are losing by at least the configured margin. Evaluation now reports retreats,
  opponent retreats and average cubes lost.
- Regenerated both fixed decks from the same current SnapComplete weekly
  Ranked-Infinite 250+ snapshot: deck A is 260 games at 61.54%, deck B is 279
  games at 60.57%.
- Added `train-ppo --opponent-deck`: deck A and deck B alternate the training
  seat while the current policy controls the opponent.
- Added the remaining native-generated and special families, including
  High Evolutionary, Quickdraw, Dormammu, H.E.R.B.I.E., Nico Minoru,
  Sinister Six, Zombie Galacti, Rama-Tut, Agatha, Ego and shared retreats.
- Fixed the training gate to validate deck cards against the activated
  SnapComplete registry instead of the partial local starter registry.

## Test Results
| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
| GPU matrix operation | 2048x2048 on RTX 5060 | finite CUDA result | finite in 0.18s | pass |
| Existing suite | `pytest -q` | no regression | 83 passed | pass |
| Expanded suite | `pytest -q` | no regression | 172 passed | pass |
| Previous full suite | `pytest -q` | no regression | 224 passed | pass |
| Previous full suite | `pytest -q` | no regression | 237 passed | pass |
| Previous full suite | `pytest -q` | no regression | 242 passed | pass |
| Previous full suite | `pytest -q` | no regression | 245 passed | pass |
| Previous full suite | `pytest -q` | no regression | 247 passed | pass |
| Previous full suite | `pytest -q` | no regression | 249 passed | pass |
| Previous full suite | `pytest -q` | no regression | 255 passed | pass |
| Previous full suite | `pytest -q` | no regression | 257 passed | pass |
| Previous full suite | `pytest -q` | no regression | 260 passed | pass |
| Previous full suite | `pytest -q` | no regression | 262 passed | pass |
| Previous full suite | `pytest -q` | no regression | 264 passed | pass |
| Previous full suite | `pytest -q` | no regression | 266 passed | pass |
| Previous full suite | `pytest -q` | no regression | 269 passed | pass |
| Previous full suite | `pytest -q` | no regression | 272 passed | pass |
| Previous full suite | `pytest -q` | no regression | 276 passed | pass |
| Previous full suite | `pytest -q` | no regression | 278 passed | pass |
| Previous full suite | `pytest -q` | no regression | 280 passed | pass |
| Previous full suite | `pytest -q` | no regression | 283 passed | pass |
| Previous full suite | `pytest -q` | no regression | 285 passed | pass |
| Previous full suite | `pytest -q` | no regression | 537 passed | pass |
| Previous full suite | `pytest -q` | no regression | 542 passed | pass |
| Previous full suite | `pytest -q` | no regression | 554 passed | pass |
| Previous full suite | `pytest -q` | no regression | 564 passed | pass |
| Previous full suite | `pytest -q` | no regression | 567 passed | pass |
| Previous full suite | `pytest -q` | no regression | 573 passed | pass |
| Current full suite | `pytest -q` | no regression | 1,516 passed | pass |
| SnapComplete live sync | released Ranked objects | complete snapshot | 829 entities | pass |
| Ranked audit gate | exact compile/test coverage | zero blockers | 829/829/829, exit 0 | pass |
| Effect-reference closure | recursive card/location references | zero missing IDs | 0 missing | pass |
| Object behavior coverage | active released Ranked objects | named behavior test each | 829/829 | pass |
| Dynamic rule instrumentation | card effect/condition coverage | every manifest op executes | 337/337, 46/46 | pass |
| Full entity engine smoke | all active cards and locations | public engine invariants | 829/829 | pass |
| Random full-pool property run | 100 seeded matches | terminate with legal state | 100/100 | pass |
| Two-deck self-play smoke | decks A/B alternate seats, CUDA | two PPO updates complete | 144 samples | pass |
| Core Hand-zone rules | draw/return while full | source card unchanged | pass |
| Risk-aware retreat | opponent Snap and deficit | retreat action selected | pass |
| Full-pool CUDA PPO smoke | fixed deck + SnapComplete Meta pool | one update completes | 87 samples, update 1 | pass |
| Fixed-deck simulation | 50 random-action matches | all matches terminate | 50/50 completed | pass |
| Native token family | Brood / Sinister / Widow's Kiss behavior tests | exact client semantics | pass |
| Native expansion family | last-played, aura, hand-trigger, split and steal tests | exact client semantics | pass |

---

# Historical Progress: Continuous Ladder MCP Agent

## Session: 2026-10-26

### Phase 1: Requirements & Discovery
- **Status:** complete
- Actions taken:
  - Reviewed the existing project and external card catalogue.
  - Wrote and committed the approved product specification.
  - Identified the need for a live-state normalizer separate from episode parsing.
- Files created/modified:
  - `docs/superpowers/specs/2026-10-26-continuous-ladder-mcp-agent-design.md`
  - `task_plan.md`
  - `findings.md`
  - `progress.md`

### Phase 2: Planning & Structure
- **Status:** complete
- Actions taken:
  - Started implementation-plan decomposition.
  - Verified OpenAI Agents SDK and MCP package integration APIs.
  - Verified the project environment and existing user changes.
  - Wrote the 11-task TDD implementation plan.
- Files created/modified:
  - Planning files created.
  - `docs/superpowers/plans/2026-10-26-continuous-ladder-mcp-agent.md`

### Phase 3: Implementation
- **Status:** complete
- Actions taken:
  - Completed all 11 planned implementation tasks using focused TDD cycles.
  - Added the local MCP server, Agents SDK runner, continuous ladder supervisor, live controller, catalogue sync, synergy index, Combo Memory, and CLI.
  - Handled real upstream data edge cases without dropping special records.
- Files created/modified:
  - `snapbot/catalog/`
  - `snapbot/knowledge/`
  - `snapbot/mcp/`
  - `snapbot/live/observation.py`
  - `snapbot/live/execution.py`
  - `snapbot/live/ladder.py`
  - `snapbot/agent/`
  - `examples/deck.example.json`
  - `README.md`

### Phase 4: Testing & Verification
- **Status:** complete
- Actions taken:
  - Full test suite: 83 tests passed.
  - Real catalogue sync: 791 cards and 230 locations.
  - Repeated conditional sync: unchanged, same version, successful freshness refresh.
  - MCP tool discovery returned all 7 tools.
  - Python compileall completed without errors.
- Files created/modified:
  - New tests under `tests/`.

### Phase 5: Delivery
- **Status:** in_progress
- Actions taken:
  - Reviewing final status and live-client prerequisites.
- Files created/modified:
  - Planning records updated.

## Test Results
| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
| Full pytest suite | `.\.venv\Scripts\python.exe -m pytest -q` | All tests pass | 83 passed, 3 pre-existing ML warnings | pass |
| Catalogue sync | `snapbot catalog-sync` | Complete validated snapshot | 791 cards, 230 locations | pass |
| Catalogue refresh | Second `catalog-sync` | No duplicate version | `changed: false`, same version | pass |
| MCP discovery | Import server and list tools | Approved tool set | 7 tools discovered | pass |
| Compile check | `python -m compileall -q snapbot` | Exit 0 | Exit 0 | pass |

## Session: 2026-11-04 - Venus/Nico/Thanos Priors and Retraining

- Goal opened from user-authored deck notes and three reference images.
- Captured all explicit card rules and loaded-shot order in `findings.md`.
- Added explicit `special_state` for Nico's rotating spell and Thanos's loaded
  shot set to engine observations and the BepInEx bridge.
- Moved Venus behind Marvel Boy/Jane unless another special play is selected,
  corrected Nico's location-replacement and Reality copy-target priors, and
  made Thanos a hard priority whenever his play action is legal.
- Fixed Infinity Shot resolution to the specified Space, Reality, Time, Mind,
  Power, Soul order while preserving random load order.
- Added regression coverage for the current deck ordering, Nico/Limbo play,
  Reality's actual lowest-Cost copy target, Soul avoiding negative Power,
  fixed shot order, special-state tensor tokens and safe bridge DLL deferral.
- Related regression suite passed: 131 tests.
- The full repository test suite passed with no failures.
- Trained `venus-kitty-prior-v2` for 20 updates from
  `venus-kitty-prior-v1/best.pt`. The supervisor found no missing samples or
  runtime errors; training entropy stayed stable and no unbounded parameter
  change was needed.
- The best checkpoint is update 10 at 58.97% / `+0.05` on its 40-match
  evaluation. A 100-match deterministic evaluation scored 62.63% / `+0.19`.
- Across 320 traced v2 training matches, Thanos was explicitly played 435
  times, most often on turn 5 (286) and turn 6 (109), confirming the learned
  and strategy-prior path no longer avoids him.
- Updated `runs/current-deck.json`, `runs/current-deck.strategy.json` and the
  v2 model manifest for the next launch. `online-policy.pt` was seeded from the
  100-match-validated `best.pt`, preventing the default online-learning path
  from loading the regressed update-20 `latest.pt`. The active SNAP/autoplay
  process was not restarted, so it continues using the already-loaded
  checkpoint.
- The new `SPECIAL` bridge DLL is built but not hot-loaded. Its deployment is
  deferred safely until the next controlled SNAP restart; launching while SNAP
  is running now reports the pending update instead of overwriting the loaded
  DLL.

## Session: 2026-11-26 - Strong Guy Cube and Final Gate

- Completed Cube-stage sample requirements with more than 120,000 learner
  decisions and 12,000 matches.
- Added benchmark-panel BC/DAgger generation across all five executable
  SnapComplete meta decks: 55,797 samples in 2,500 match groups.
- Fixed training and phase evaluation to construct scripted opponents from the
  active catalogue registry instead of the default registry.
- Added gate options for model-driven plays, raw model plays, and card-only
  hybrid behavior while preserving existing defaults.
- Best pure 800-match result: 76.5625% win rate, +0.4875 Cube EV, +48.5 points
  versus champion, paired 95% CI +44.6875% to +52.25%, McNemar p=3.45e-94.
- Best package result: 81.625% win rate, +0.725 Cube EV, but only +1.75 points
  versus the 79.875% champion package; paired 95% CI -0.6875% to +4.25%.
- Reworked the package comparison so the new deployment package is compared
  with the original standard hybrid package on identical seeds, seats and
  opponents. The new package uses model play actions, expert snap/retreat,
  AllocationGuard 20 and RetreatGuard.
- Final 800-match gate passed: pure 76.5625% / +0.4875 Cube EV and package
  81.625% / +0.725 Cube EV. Package gain over the original champion was
  11 percentage points with paired 95% CI +8.25% to +13.875% and McNemar
  p=2.62e-15.
- Cross-seed 800-match validation passed: pure 75.5625% / +0.41875 Cube EV and
  package 78.375% / +0.6275 Cube EV.
- A separate 10,000-game initial-location sample covered all 249 catalogue
  keys with chi-square 280.79 below the 393.6 gate.
- Promoted the new checkpoint, archived the previous champion, switched
  `runs/current-deck.json` to Strong Guy, and enabled live use in the model
  manifest.
- Required live regression tests and the full repository test suite pass.
- A real-client action-flow run remains pending because `runs/STOP` is present
  and SNAP is not running.

## Session: 2026-11-27 - Live Location and Bishop Audit

- Confirmed the live screenshot location was Knowhere. Its active catalogue
  rule is `On Reveal effects do not happen at this location`; Squirrel Girl
  producing no Squirrels is therefore correct.
- Traced the first Strong Guy live match into `runs/autoplay/match-0598.json`.
  On turn 4 the strategy chose Sword Master plus Blade over Bishop plus Blade
  because the generic energy bundle maximized immediate printed Power.
- Added deck-scoped `play_selection.priority_before_bundle: ["Bishop"]` and a
  regression using the exact turn-4 hand and energy state. Bishop is now
  selected before the immediate-Power bundle.
- Updated both the Strong Guy strategy and `runs/current-deck.strategy.json`.
  The already running autoplay process has the old strategy cached and must be
  restarted after its current match before this change takes effect live.
- Required live regressions and the full repository test suite pass.
- Rickety Bridge is now treated as a hard placement constraint: no cards enter
  before the final turn, and at most one card may be there on the final turn.
  Cards that generate into other locations, including Squirrel Girl, cannot be
  played elsewhere while Rickety Bridge is present; they may be played directly
  onto an empty Rickety Bridge on the final turn.
- Blade now requires turn 6 or later and requires Strong Guy to be in play, not
  merely in hand.

## Session: 2026-11-27 - Growth-Card Long-Horizon Experiment

- Added candidate-conditioned heads for final own Power, final allocation
  potential and terminal Cube, plus full-episode target arrays in PPO.
- Added `--long-horizon-coef`, hard-filtered strategy action selection and
  `GrowthAwareAgent` with a minimum-override threshold.
- Added tests for head shapes/ranges, PPO head updates, completed-match target
  propagation, hard-filtered reranking and manifest package construction.
- Trained eight additional 512-match updates from the promoted Strong Guy
  checkpoint with `long_horizon_coef=0.2`.
- Final long-horizon diagnostics were too weak: final Power EV 0.0005,
  allocation EV -0.0798, terminal Cube EV -0.773.
- A 400-match ablation showed the same checkpoint's base package at 68.25%
  versus 66.625% with growth reranking, a -1.625 point regression.
- The experiment was rejected and the live champion was not changed. The
  method, result and next counterfactual-rollout escalation are documented in
  `docs/growth-card-training.md`.

## Session: 2026-12-09 - Checkpoint-Owned Vocabulary

- Confirmed the live CUDA crash was caused by catalogue drift, not a missing
  location or a CUDA installation failure.
- Strong Guy's 860-row checkpoint maps `Zenn-La` to 859, while the current
  catalogue maps it to 860 after adding `DoomWitch`.
- Implementing checkpoint-owned vocabulary persistence and a migration for the
  existing promoted model.
- Added schema-v1 vocabulary metadata to `CardVocab`; `SnapPolicy` now saves and
  restores the mapping, and runtime policy agents prefer it over the catalogue.
- Updated IL, PPO, online learning, league snapshots, hybrid/ensemble agents and
  model-driven collectors to preserve the checkpoint vocabulary.
- Migrated `strong-guy/best.pt` to the fixed `a913e47bdf5d3f7f` vocabulary:
  `Zenn-La` stays at 859 and unknown `DoomWitch` maps to 0.
- Preserved the original checkpoints under
  `runs/models/strong-guy/archive/checkpoint-vocabulary-20261209`.
- Full repository test suite passes. A real BepInEx/GPU match completed without
  a CUDA vocabulary assertion.

## Session: 2026-12-09 - AutoTavern-Inspired Training Redesign Plan

- Re-reviewed the Hearthstone research document and confirmed the only
  verified real-ladder case is AutoTavern in Hearthstone Battlegrounds.
- Audited the current pure Strong Guy checkpoint, training metrics, league
  implementation and promotion report.
- Found that the archived pure run exercised fixed opponents despite a nominal
  league configuration, and that the calibrated bucket currently contains only
  greedy/random agents.
- Found that the pure package was promoted against a weak allocation
  predecessor, not against the production hybrid's absolute performance floor.
- Wrote the comprehensive implementation plan at
  `docs/superpowers/plans/2026-12-09-autotavern-inspired-training-redesign.md`.
- No training code or live model files were changed in this planning session.

## Session: 2026-12-09 - Subagent Execution

- Switched to dedicated branch `codex/autotavern-training-redesign` while
  preserving the existing uncommitted project baseline.
- Task 1 implemented a validated deck-aware opponent-library contract and a
  tracked Strong Guy opponent manifest.
- Task 1 focused tests: 13 passed. Independent review: spec compliant and
  quality approved, with only two minor follow-ups.
- Task 2 passed independent review after exact quota integration, explicit
  scripted-fallback classification, duplicate-key rejection, and deferral of
  real library materialization to Task 3.
- Task 2 focused suite: 68 passed; `git diff --check` is clean apart from line
  ending warnings.
- Task 3 passed independent review after seeding fresh-run history, applying
  calibrated weights, asserting concrete policy classes, and gating evidence
  mode on non-scripted libraries and valid history capacity.
- Task 3 focused suite: 97 passed; `compileall` passed.
- Task 4 added and validated an absolute production floor, subgroup gain
  enforcement, finite/range-checked floor JSON, and matching train/gate wiring.
- Task 4 focused suite: 45 passed. Enforcing that every production run supplies
  a floor remains part of Task 7's profile contract.
- Task 5 now separates training, validation, promotion, and exam identities,
  runs four-by-1000 promotion and non-selectable exam panels from the opponent
  library, and records complete split manifests.
- Task 5 focused suite: 79 passed; `compileall` passed.
- Task 6 implementation was started early by an implementer before Task 5 was
  formally closed; its changes remain unreviewed.
- Task 6 passed independent review after single-sourcing terminal signs,
  enforcing terminal-only cube reward, adding a local exactly-once guard, and
  exercising an opponent-terminal match through real `collect_update`.
- Task 6 focused suite: 90 passed.
- Task 7 added four training profiles and made evidence eligibility, actual
  quota, production floor, and scaling curve contracts actually constrain
  training rather than only appear in metadata.
- Task 7 related suite: 106 passed; `compileall` passed.
- Task 8 now records behavior diagnostics and gates promotion on candidate
  regressions, including per-location hostile cohorts. Its focused diagnostics
  and training-contract tests pass without warnings.
- Task 9 harness is approved after adding the exact single-axis fingerprint,
  Popen/GPU measurement, complete metric extraction, and baseline-failure
  short-circuit.
- The real baseline/larger evidence pair is running under PID `54176` (working
  child `53756`), outputting to `runs/capacity-ablation-20261209`. The catalogue
  gate was repaired to `846/846`, zero blockers before launch.
- Task 10 offline shadow gating is implemented and verified: accepted-only
  end-turn rates, visible-hand 12-card coverage, actual match outcomes,
  deterministic exam pairing, full legal-action payloads, rollback references,
  and fail-closed promotion manifests.
- Task 10 received a second independent review: the designated five-file live
  suite passed 260 tests, and the candidate/champion hash separation,
  `--shadow-strategy-none`, real paired exam checks, rollback requirement, and
  fail-closed promotion path were confirmed.
- Real BepInEx shadow verification and live promotion remain pending because the
  user has not authorized computer control.
- Task 9's first 4,096-match capacity attempts exposed two distinct memory
  problems: completed environments were retained until the rollout ended, and
  the final trajectory assembly still exceeded safe system memory. Completed
  matches now finalize and release workers at each parallel chunk, and the
  evidence/pilot/production profiles use 1,024 matches with four times the
  original update counts so total matches and approximately the same evaluation
  panel count are preserved.
- Task 9 review also corrected the capacity evaluation contract: holdout uses
  the trained `SnapRetreatAgent`, cube curriculum, Snap blocking, turn-5
  retreat floor, and no-pass-with-play rule; real exam/validation artifacts
  replace the validation stage-gate proxy; process-owned CUDA peaks and
  persistent subprocess logs are recorded.
- The canonical Task 9 baseline/larger pair runs from a WMI-detached process
  under `runs/capacity-ablation-20261209-final512`; PowerShell launcher
  `50164`, driver `21120`, wrapper `57608/5732`, worker `48400`. The first
  resumed-rollout update completed with 7,034 learner decisions and wrote
  `latest.pt`/`metrics.json`. The final experiment is not complete until both
  checkpoint results and the report exist.
- Rollout observations are stored as float16 features and int32 IDs, then cast
  back to float32/int64 in the model batch builder. This halves the dominant
  trajectory storage without changing model inputs or training targets.

## Session: 2026-12-10 - Cost Semantics Parity

- Started a cross-card cost-semantic audit after confirming that
  `DrDoomDoomsday` uses declared card cost rather than current playable cost.
- Confirmed the current simulator uses effective cost in the Doomsday copy
  selector and reproduced the mismatch with a discounted Dragon Lord.
- Started a REA-backed investigation of the shipped Unity IL2CPP client so the
  fix can be made once across all cost-sensitive rules rather than card by card.
- Inspected `DrDoomDoomsdayBehavior` through the shipped managed interop and
  retained the relevant native methods with the existing Ghidra project.
- Native code proves `DrDoomDoomsday.PickHighestCost` reads `Card.DefCost` at
  `+0x50`, not the current `Card.Cost` at `+0x1b0`.
- Exported and compared the client's generic `ByCost` and `ByDefCost`
  selectors, plus the lowest declared-cost selector.
- Recorded the first native-backed split between operations that use declared
  cost and operations that intentionally use current cost.
- Added cost-semantics investigation assets under
  `data/client/native-core-58.15.1/`.
- Added `MatchState.declared_cost` and retained `cost_of` as the explicit
  current effective-cost API.
- Migrated native-evidenced declared-cost rules across cards and locations
  while preserving explicitly current-cost selectors.
- Added `tests/test_cost_semantics.py` with 28 cross-card regressions.
- Documented the native and simulator contracts in `docs/cost-semantics.md`.
- Focused cross-card and affected engine/catalogue tests passed: `297 passed`.
- Mandatory deck/live/autoplay regression suite passed: `244 passed`.
- Closed the REA Ghidra session. A parallel test attempt hit `MemoryError`
  during catalogue loading, so both suites were rerun sequentially and passed.

## Session: 2026-12-11 - Conquest Run Completion

- Added regressions for a completed Conquest run with stale battle state and
  for a newly started next Conquest battle.
- Watched both tests fail because `advance_match_result` returned `None`.
- Changed `advance_match_result` to return an explicit boolean while preserving
  result-page clicking and the two-poll/settle-grace completion guard.
- Focused `advance_match_result` tests passed: `9 passed`.
- Focused BepInEx/autoplay/reward suite passed: `104 passed`.
- Mandatory deck/live/autoplay regression suite passed: `247 passed`.
- Live BepInEx bridge returned `True` from `advance_match_result` on the home
  screen, and `_rewards_ready_after_session()` returned `True`.
- Live mission collection checked the daily-task screen and reported
  `no claimable mission rewards`, then returned to the home screen.

## Session: 2026-12-11 - Launcher Start Disabled

- Added a failing CLI regression for `ai-test` with automatic clan bounties.
- Confirmed `ai-test` is Proving Grounds, not a non-Conquest test mode.
- Fixed Python to classify Conquest by `mode.navigation`.
- Fixed the launcher to accept `ai-test` and avoided startup warning ordering.
- Launcher build passed with zero warnings; focused tests passed: `14 passed`.
- Combined clan, deck, BepInEx, live-control and autoplay suite passed: `267 passed`.
- Found and removed the second prefix gate in `StartRun()` after the real click
  still showed the rejection dialog.
- Launcher rebuild passed with zero warnings and zero errors.
- Republished and restarted `dist/SNAP自动对战/SNAP自动对战.exe`.
- Real launch succeeded at 16:01:07. PID `42992` runs with `--mode ai-test`
  and `--auto-clan-bounties`; no rejection dialog remains.

## Session: 2026-12-11 - Clan Bounty Deck Switching

- Confirmed the manager changes decks only for Destroy, Discard, Move, and Fill
  tasks.
- Classified every bounty observed in the latest long run; all were Generic or
  Misc and therefore correctly used the Any deck.
- Checked current live active tasks: two Generic play-curve tasks use deck slot
  1, matching the observed Strong Guy deck.
- Focused stale-battle autoplay reward test passed.

## Session: 2026-12-16 - Team Clash Mission Automation

- Reused prior live bridge evidence showing Team Clash entry, Play, Missions,
  and deck-selection nodes.
- Confirmed the current gap: Team Clash mission progress and faction identity
  are not exposed by the existing bridge commands.
- Began tracing the existing clan-bounty task manager so the Team Clash flow can
  reuse task-priority and deck-binding infrastructure without merging unrelated
  mission systems.
- Added `TeamClashState`, mission classification, group-total reward ranking,
  ticket-only preparation, and live bridge commands `TEAMUPSTATE`,
  `TEAMUPSELECT`, and `TEAMUPSELECTDECK`.
- Registered `team-clash` in live modes, CLI autoplay, recovery navigation, and
  the launcher mode list; rebuilt the launcher into `dist/SNAP自动对战`.
- Focused and mandatory suites passed:
  `test_deck_strategy.py`, `test_bepinex_backend.py`, `test_live_control.py`,
  `test_autoplay.py`, and `test_team_clash.py`.
- Live verification: read six missions and reward/progress values, verified
  Avengers has the highest unfinished group total (80), selected its prebuilt
  deck, observed `TeamUp_Avengers` equipped, restored the original Guardians
  selection, and verified zero tickets produce `team_clash_no_tickets` without
  clicking `Play` or opening a purchase path.
- Fixed the false zero-ticket report: the real client's Team Clash ticket
  provider field was null, while the wallet contained
  `TeamUp_WeekendDec26=12`. `TEAMUPSTATE` now resolves the event ticket
  definition and reads the matching wallet entry, reporting `tickets=12`,
  `ticket_cost=1`, and `has_enough_tickets=true`.
- Re-ran real `TeamClashManager.prepare()` with 12 tickets: it selected the
  Avengers match mission and prebuilt deck without starting a match; restored
  the original Guardians selection afterward. Focused backend and Team Clash
  tests passed.
