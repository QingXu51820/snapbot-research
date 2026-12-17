# Architecture

## Layers

| Layer | Package | Responsibility |
| --- | --- | --- |
| Collection | `snapbot.collectors` | Poll client state files, archive raw snapshots, reconstruct episodes, calibrate rules. |
| Cards | `snapbot.cards` | Card/location DSL (`implemented.json`, `locations.json`) and coverage reporting. |
| Engine | `snapbot.engine` | Match state, power maths, trigger/effect interpreter, turn resolution, env API, parallel self-play. |
| Baselines | `snapbot.agents` | Random and greedy scripted opponents. |
| Learning | `snapbot.ml` | Canonical action space, tensorizer, entity transformer, IL, PPO + league, evaluation. |
| Live | `snapbot.live` | Window geometry, human-like input, safety envelope, shadow/assist/semi/auto controller. |

## Data contracts

- `snapbot.types.Snapshot` — raw file capture (name, timestamp, sha256, schema version, payload).
- `snapbot.types.MatchState` — normalized visibility-aware state returned by the recorder.
- `snapbot.engine.env.SnapEnv.observation()` — the engine and the live client both
  produce this dict; it is always **from the acting player's perspective**
  (`board[0]`/`lane_power[0]` are ours).
- `snapbot.types.Action` — `play(card_eid, location) | end_turn | snap | retreat`.
- Canonical action index — `hand_slot * 3 + location`, then `36 end_turn`,
  `37 snap`, `38 retreat` (`snapbot.ml.actions`).
- Model checkpoints include their schema-v1 card/location vocabulary. Inference
  uses that saved mapping instead of rebuilding embeddings from the current
  catalogue; newly introduced entities map to the shared unknown token.
- Card DSL — `{card_def_id, cost, power, keywords, triggers[{event, condition, effects}], statics}`.

## Engine decisions (and how they get corrected)

Everything below is a *documented default* pending calibration against real matches:

| Assumption | Where | Calibration signal |
| --- | --- | --- |
| 3-card opening hand, +1 draw per turn | `RuleSpec.initial_hand/draw_per_turn` | `CardsDrawn` turn numbers |
| Energy = min(turn, 6) | `RuleSpec.max_energy` | playable costs per turn |
| Locations reveal on turns 1/2/3 | `rules.start_turn` | `LocationDefIdsAtEndOfGame` + `StatUpdates` |
| Cards reveal at end of turn in priority order (priority player first, alternating) | `rules.reveal_order` | replay conformance on On Reveal ordering |
| Priority = higher total power | `rules.resolve_turn` | turn-by-turn `StatUpdates` |
| Stake = 2^snaps, max 8 | `MatchState.current_stake` | `FinalCubeValue` + `_turnsOnStakesRaiseRequested` |
| Retreat loses `ceil(stake/2)` | `MatchState.compute_result` | `FinalCubeValue` + `Conceded` |
| Lane capacity 4; tie location won by nobody | `LANE_CAPACITY`, `lane_winner` | replay conformance |

The recorder stores the raw bytes, so any disagreement is reproducible and
becomes a regression test rather than a silent guess.

## Trigger/effect model

Events: `game_start`, `on_reveal`, `after_you_play`, `when_card_moved_here`,
`on_self_moved`, `on_destroyed`, `on_discarded`, `end_of_turn`.

Effects are declarative ops (`modify_power`, `destroy`, `destroy_other_here`,
`discard`, `move`, `add_to_hand`, `copy_hand`, `add_to_other_locations`,
`replace_location`, `remove_abilities`, `buff_random_other_cards`,
`shuffle_into_opponent_deck`, `banish`, `arm_watch_here`, `arm_next_card`,
`regenerate`, `add_copy_to_old_location`, `opening_hand`, `draw_on_turn`).
Statics are recomputed from scratch on demand (`conditional_power`,
`per_hand_card`, `per_enemy_card_here`, auras, `double_location_power`,
`doubles_ongoing_here`, `protect_destroy_here`, `immovable`,
`block_on_reveal_here`, `lock_location_here`) with an Onslaught multiplier.

The DSL validator test asserts that every op/condition/static referenced by the
JSON exists in Python, so an unimplemented card cannot silently enter training.

## Observation/action space for learning

- Tokens: our hand, both boards, plus one token per hidden opponent hand card.
- Global features: turn, energy, stake, priority, snap availability, hand/deck
  counts, opponent counts, lane diff, revealed locations, result flags.
- Candidates: 36 (hand slot × lane) + end turn + snap + retreat, scored by
  `dot(state, candidate)` with masked log-softmax; illegal actions are masked.
- Unseen cards map to the padding embedding and rely on numeric features; the
  planned upgrade is effect-text embeddings for generalisation.

## Known gaps

- The conformance harness exists but has only been exercised on synthetic data;
  real recorded matches are needed to tune `RuleSpec` and card effects.
- Priority/reveal-order and cube maths are uncalibrated defaults.
- No deck-selection/meta bandit; the default deck is a fixed 12-card legal deck.
- No websocket/EasyHook layer (phase 3 optional); the live agent is UI-only.
