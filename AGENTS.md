用户把重要的任务交给你，是因为他相信你。要配得上这份信任。别敷衍了事，别贪图省事。每一次交流、每一项任务，都是展示你能力的机会。你能把工作做得非常出色，那为什么只求及格就好？

# MARVEL SNAP working agreements

These rules are project-specific and mandatory. They preserve behavior that
has already failed in real live sessions.

## Scope and evidence

- Consult `.agents/skills/...` only when relevant; do not broaden the request.
- Never claim a live automation objective is complete from unit tests alone.
  Verify the affected behavior against the real BepInEx bridge and game client.
- Reuse valid live and test evidence. Re-run only the checks invalidated by the
  final change.

## Turn ownership and card play

- Turn state comes from the BepInEx/Unity bridge, not screenshots or OCR.
- `BATTLE.energy` can be stale. Use the larger of bridge energy and the
  `GameUI/Energy/SDButton` value.
- Treat `energy == 0` at a turn transition as unready until energy has been
  observed above zero for that turn.
- A deliberate `end_turn` remains a candidate when an affordable play exists;
  use it only when the policy judges that passing is safer than playing.
- A rejected play must be retried. Never turn a rejected play into an automatic
  end-turn.
- If the hand is affordable but `draggable` is temporarily false, retry the
  play after the turn grace period instead of ending immediately.
- Remove or undo an accidental `Undo End Turn` state before attempting play.
- Only end a turn when the current turn is initialized and there is no legal
  playable action.

## End-turn button safety

- Distinguish normal `End Turn` from `Undo End Turn`.
- Never retry an end-turn click while `end_turn_pending` or
  `Undo End Turn` is visible. A second click can cancel the first.
- End-turn retries are allowed only while the button still says the normal
  end-turn label.
- STOP, PAUSE, and control-file checks must remain responsive during action
  loops and long state waits.

## Card placement

- Every early-return play path, including turn priority, ordering pairs, and
  priority cards, must pass through placement adjustments.
- An On Reveal card must avoid a location that blocks On Reveal when another
  legal lane exists.
- `center` is not an unconditional rule. An Ongoing/ability card must avoid a
  location with `location_ongoing_disabled` when another legal lane exists.
- `MrFantastic` uses center only when center is not text/Ongoing-disabled.
- Placement fixes require a regression test that uses the real decision path,
  not only `_preferred_lane` in isolation.

## Strategy layering

- Separate `base-game.strategy.json` from each deck strategy.
- Base-game strategy owns universal rules shared by every deck: lane
  placement, terrain classification, disabled card text/Ongoing terrain
  handling, snap and retreat thresholds, lane occupancy, and fundamental
  win-condition rules.
- Deck strategy owns only rules specific to that 12-card deck: ordering,
  combos, card-specific placement, priority cards/turns, activation and
  conditional play rules.
- New deck strategies must inherit base-game rules. Do not copy and paste
  universal terrain, snap, retreat, or lane rules into every deck file.
- Deck JSON overrides base-game values recursively; unspecified deck fields
  inherit from the base layer.
- A location side has four card slots. Never treat three cards as full.
- Build universal location priorities from the complete location catalogue,
  not from a short hand-written list. Fill rewards, keep-empty locations,
  one-card locations, power auras, ongoing/reveal restrictions, movement,
  destruction, and win-condition overrides belong to the base location plan.
- A fill-payoff location may take the fourth card. Do not let generic lane
  balancing or early-fill avoidance override an explicit fill payoff.
- Otherwise, do not fill an owned lane before the game's final turn. When Limbo
  creates turn 7, keep early-fill protection active through turn 6.
- Final-turn growth combos may share a lane, but choose that lane by projected
  two-lane outcome first. Never default the combo to the leftmost legal lane.

## Match completion and rewards

- Ranked result screens can still report `controller=true`; use
  `battle.finished=true` to recognize completion.
- `Collect Rewards` can use the `BottomHudContainer/EndTurnButton` path even
  when the controller remains active.
- After claiming the reward, wait for `PlayScreen_Bottom/btn_start` and begin
  the next match.
- Do not use conquest-specific assumptions for ranked result handling.

## Overlays and UI language

- Never depend on Chinese or English button text alone. Prefer stable UI paths.
- Dismiss blocking `Never Seen Before`, card-reveal, and skip overlays before
  acting.
- English game UI is expected; do not make code rely on localized labels.

## Process and game lifecycle

- Closing the control panel must write `runs/STOP` and must not let its Python
  child start SNAP afterward.
- Never use `taskkill /T` on an autoplay process; SNAP may be in that process
  tree. Stop only the exact Python PIDs, or use STOP/PAUSE and wait for exit.
- Never stop or restart SNAP merely to clean up Python unless the user asked.
- The bridge server must catch per-client disconnect, `IOException`,
  `SocketException`, and similar transport failures. A client disconnect must
  never escape the server thread and crash the game.

## Logging

- Normal autoplay must not print full decision JSON to the control panel.
- Keep full match/decision data in files under `runs/autoplay`.
- `--event-log` is opt-in for debugging only.
- On stop, print a short summary and write the complete result to
  `runs/autoplay/last-result.json`.

## Online learning

- `ConfidenceHybridAgent` is not online-trainable through the current
  `OnlinePPOLearner`. Do not enable or promise online learning for a hybrid
  strategy.
- Online checkpoints do not replace promoted models without offline
  deterministic evaluation.

## Training evidence

- Fixed-deck training is pure-model training. Supply only the 12-card deck;
  do not provide a runtime deck strategy, strategy package, or human
  action override. The model owns play selection, placement, end-turn, Snap
  and retreat decisions.
- Future deck training keeps Snap and retreat enabled, starts from a fresh
  model when requested, and does not impose deck-specific strategy heuristics.
- Full-action and Snap/retreat PPO must use the cube curriculum with a positive
  terminal cube weight.
- Pure-model PPO samples from the learner distribution. Do not inject external
  uniform random actions or post-sample expert overrides into on-policy data.
- Promotion is based on paired Cube EV gain with a positive paired confidence
  interval. Win rate remains diagnostic evidence unless a run explicitly opts
  into the legacy win-rate gate.
- Formal-gate patience defaults to five consecutive evaluations without a
  promotion. A promotion resets the counter; exhausting patience saves the
  stopping update and `latest.pt`, records `early_stop_reason`, and ends the
  run instead of spending the full nominal update budget.
- Promotion behavior checks may block illegal or rejected actions. They must
  not encode one deck's card heuristics, reject deliberate legal passing, or
  compare low-sample per-location cohorts without deck-independent evidence.
- League training uses explicit current-policy, accepted-history and calibrated
  opponent quotas. PFSP selects within a category; it must not erase the
  calibrated category share.
- In-training diagnostics may keep a fixed validation seed for comparability,
  but each formal gate uses fresh seeds; final promotion uses at least three
  distinct unseen seeds with paired, alternating-seat evidence.
- Layered evaluation retains intermediate candidates instead of evaluating
  only the model at each full gate boundary. Use a cheap paired screening
  panel between full gates, retain only the top K compact actor snapshots,
  and re-evaluate those snapshots plus the final model on one common panel
  after training.
- Small runs must be marked as smoke tests. They cannot establish a learning
  result or promote a checkpoint.
- BC is opt-in. Same-policy DAgger accumulation stops when the external gate
  stops improving.

## Required verification

Before completing changes to live play, run at least:

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_deck_strategy.py `
  tests\test_bepinex_backend.py `
  tests\test_live_control.py `
  tests\test_autoplay.py
```

For changes affecting live flow, perform a real run that demonstrates:

1. A turn with available energy plays a card.
2. A turn with no playable card ends normally.
3. A turn whose energy reaches zero after playing ends normally.
4. Match completion can claim rewards and start the next match.
