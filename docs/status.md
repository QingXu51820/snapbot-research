# Status

Updated on 2026-11-02 on the local machine (Ryzen 9 8945HX, 32 GB RAM,
RTX 5060 Laptop 8 GB, Windows, Python 3.13.11, torch 2.11.0+cu128).

## Verification

| Check | Result |
| --- | --- |
| `pytest` | Full regression green |
| GPU smoke | CUDA matrix multiplication succeeds on RTX 5060 |
| SnapComplete Ranked entities | 831 |
| Existing exact DSL objects | 200, including 53 locations |
| Structurally parsed object texts | 831 / 831 |
| Strictly unresolved effects | 631; training gate blocks PPO |
| Fixed deck | 408 games, 60.54% raw win rate, +0.59 cubes/match |
| Self-play throughput | 206 games/s (4000 matches, 14 workers) |
| Greedy vs random | 65% win rate, +0.73 cubes/match, 5.8 turns/match |
| IL smoke run | trains, produces `best.pt`, reports top-1/top-3 |
| PPO smoke run | collects, updates, evaluates, writes `latest.pt` |
| Live agent | dry-run only; layout defaults not yet calibrated on a real client |

## SnapComplete full Ranked pool

- SnapComplete is the only catalogue and meta-deck source.
- Card and location effects are parsed exclusively from English descriptions;
  Chinese translations do not participate in rule inference.
- Unreleased cards, unreleased generated objects, Conquest and limited-time
  modes are excluded.
- Released tokens, skills and special objects reachable from Ranked-legal
  parents are included.
- Catalogue activation is fail-closed until all 831 entities have exact effects
  and behavior-test references.
- `runs/fixed-deck.json` pins the current weekly Ranked Infinite 250+ deck.
- All 12 fixed-deck cards are executable; 50 random-action smoke matches terminate
  successfully with the full fixed deck.
- Dynamic pending-choice actions, deterministic event queues, raw-win-rate deck
  selection, Meta train/test splitting, Moveable actions and CUDA auto-selection
  are implemented.

## Phase checklist

### Phase 0 — perception & data

- [x] Client state reader for the five known files, tolerant JSON prefix parsing,
      `$ref`/`$id` resolution, schema version extraction.
- [x] Recorder: gzip raw snapshots, dedupe by sha256, emit episodes per
      `GameId`, import archived files.
- [x] Episode reconstruction: both boards by `TurnResolved`, own draws/deck,
      snap turns, winner, cubes, concessions, unknown-field reporting.
- [x] Calibration report and text viewer.
- [x] Synthetic fixture + demo data so the pipeline runs without the game.
- [ ] Real client installed and recording verified against ≥100 live matches.
- [ ] Local account id wired into `record --account` for multi-account machines.

### Phase 1 — rules engine

- [x] Turn structure, energy, draws, location reveals, lane capacity,
      simultaneous play with priority-ordered reveal, snap/retreat/stake maths.
- [x] Trigger/effect DSL with validator; 57 cards + 27 locations.
- [x] Baselines (random, greedy), env API, deterministic seeds, 206 games/s.
- [x] Replay-conformance harness (`snapbot conformance`), verified on a crafted
      vanilla match.
- [ ] ≥95% conformance on real recorded matches in the implemented subset.
- [ ] Series 2/3/4/5 effects, remaining 299 released cards and 131 locations.

### Phase 2 — learning

- [x] Canonical action space, tensorizer, entity-transformer policy/value,
      masked behaviour cloning, PPO + GAE, league pool, evaluation.
- [ ] IL corpus from real matches (needs Phase 0 data).
- [ ] Full training runs and acceptance metrics (IL top-1 ≥ 40%, PPO ≥ 60% vs
      greedy) — only smoke runs have been performed.
- [ ] Belief features / effect-text embeddings for unseen cards.

### Phase 3 — live execution

- [x] Window finder, normalized layout, SendInput drag/click with jitter and
      Bezier curves, safety envelope, four deployment modes, verification.
- [ ] Layout calibrated on the real client (resolution/DPI dependent).
- [ ] Assist-mode run over ≥50 real games with ≥99% action success.
- [ ] Semi/auto rollout with session caps and kill-switch drill.

### Phase 4 — full card pool

- [ ] Series 2 → 3 → 4/5 expansion using the documented card workflow.
- [ ] Deck pool from the account's collection + meta list, deck-selection bandit.
- [ ] Continuous retraining and per-series regression gates.

## Next actions (in order)

1. Install the PC client, run `snapbot record`, play a few matches, then run
   `snapbot calibrate` and fix `RuleSpec` where the data disagrees.
2. Add the replay-conformance harness and make it the gate for new cards.
3. Grow the card pool series by series; keep `coverage` and conformance honest.
4. Rebuild the IL dataset from recorded episodes once ≥100 real matches exist.
5. Calibrate the live layout and run assist mode before any automated play.
