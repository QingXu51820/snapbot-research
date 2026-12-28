# Current Goal: New Sabah Dump Training

## Goal
Stop Strong Guy training and train the user's 12-card New Sabah Dump deck with
the supplied initial strategy encoded as deck-specific policy over the shared
base-game layer. The model must distinguish current cost from initial/declared
cost, and training must actually run with the new deck and strategy loaded.

## Phases
1. Encode the New Sabah Dump deck and deck-specific strategy.
   - **Status:** complete
   - Captain Britain first; Jubilee front-row placement; Arthur Pendragon avoid
     first slot; Dragon Lord/Jubilee capacity guard; Anti-Polar Magneto declared
     3/4-cost hand and other-lane capacity checks; Doomsday copy semantics;
     Sir Percy declared-cost accounting.
2. Make initial and current cost jointly visible to policy inputs and enforce
   declared-cost semantics.
   - **Status:** complete
3. Add focused regressions and run the affected tests.
   - **Status:** complete
4. Launch New Sabah Dump training and verify the deck, strategy, features,
   checkpoints and logs are active.
   - **Status:** complete
   - Formal evidence run is active at process 46632; updates 1-3 warmed the
     critic, update 4 completed the first actor PPO update, and update 5 began
     rollout collection.

## Boundary
- Preserve the stopped Strong Guy data and never resume it.
- Put only deck-specific rules in the new strategy; keep shared terrain, snap,
  retreat, allocation and safety rules in `base-game.strategy.json`.
- Do not control, restart or close SNAP.
- Do not claim training progress from tests alone; verify a live training
  process and newly written metrics/checkpoint.

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|
| Evidence run projected 9,009,000 learner decisions below the 10,000,000 threshold | 1 | Kept evidence budget; raised planned updates from 6500 to 8000 using measured 1386 decisions/update |

# Active Goal: Learned Strong Guy Policy With Authoritative Rules

## Goal
Replace per-location and per-card hand-authored live strategy corrections with
a Strong Guy model that learns card choice, lane choice, deliberate passing,
Snap, retreat, Move and Activate. Before training and promotion:

- verify every active card and location implementation against authoritative
  local rules, using the installed SNAP client and REA/IL2CPP evidence where
  source or catalogue text is insufficient;
- train on all 188 current active locations and reachable
  generated/external cards, not
  only the 12 cards in the deck;
- keep legal-action masks and live execution/STOP/settlement safety as
  deterministic scaffolding;
- remove tactical override layers only after a deterministic pure-model gate
  matches or exceeds the current packaged champion.

## Phases
1. Re-establish the authoritative baseline.
   - **Status:** complete
   - Inspect current catalogue cleanliness, live-client build identity, prior
     IL2CPP exports, tests and training artifacts.
   - Record current pure/package performance and known rule mismatches.
2. Build the card/location conformance matrix.
   - **Status:** in_progress
   - Compare active catalogue entities with local compiled effects and native
     runtime behavior.
   - Use REA/Ghidra selectively for ambiguous timing, selectors and hidden
     constants; retain Evidence or export references.
   - Emit a machine-readable mismatch ledger and close differences through TDD.
3. Correct the training decision contract.
   - **Status:** in_progress
   - Make training allow deliberate end-turn when a play exists, matching live
     policy choices while preserving legal-action masks.
   - Ensure observation/action encoding covers all active locations, external
     and generated cards, Move, Activate, pending targets, Snap and Retreat.
4. Generate comprehensive Strong Guy training data.
   - **Status:** pending
   - Use the existing expert as a teacher for BC/DAgger labels, not as the final
     tactical runtime.
   - Stratify locations and external-card interactions; add counterfactual or
     top-k branch targets where sparse outcomes make terminal reward too weak.
5. Train the pure Strong Guy model.
   - **Status:** in_progress
   - Run Power, Allocation and Cube stages with long budgets and the existing
     masked-action, cube-EV and deterministic evaluation gates.
   - Preserve each passed stage and reject regressions using paired evidence.
6. Prove that model-only strategy is safe and better.
   - **Status:** in_progress
   - Evaluate pure model versus current package over a large paired,
     alternating-seat benchmark with location-stratified and generated-card
     cohorts.
   - Measure cube EV, retreat calibration, Snap value, passive-pass EV,
     location-hazard errors and illegal-action counts.
   - Shadow-run the candidate against the real bridge before control changes.
7. Simplify live decision composition.
   - **Status:** pending
   - Remove tactical DeckStrategy, hybrid override and allocation reranker from
     the promoted path after the gate passes.
   - Retain legal-action construction/masking, bridge execution, STOP/PAUSE,
     result settlement and error handling.
   - Run required live-flow verification against the real client.

## Boundary
- Do not treat catalogue text, model confidence or a single live match as proof
  of native rule correctness.
- Do not let the Actor see hidden opponent cards or deck order.
- Do not optimize only total Power; terminal cube EV and deterministic paired
  evaluation remain the promotion criteria.
- Do not remove live safety scaffolding as part of model simplification.
- Do not overwrite the promoted champion until a candidate passes the gates.

## Key Questions
1. Which active local compiled effects differ from the installed client build?
2. Which differences affect legal actions or future board state versus only
   display text?
3. Can existing native exports be reused without a new full Ghidra pass?
4. Which external/generated cards are reachable enough to require dedicated
   training cohorts?
5. How much counterfactual branch supervision is needed to learn rare location
   hazards and Snap/retreat value?

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|

# Active Task: Strong Guy Final-Turn Power Retreat and Extended Training

## Goal
Correct live Power observation semantics and add a final-turn retreat guard to
all live models. The guard retreats only after a deterministic Power-envelope
assessment proves no legal continuation can win. Then run a longer Strong Guy
Power -> Allocation -> Cube curriculum and retain the live-safe candidate.

## Phases
1. Audit historical Strong Guy matches and isolate final-turn loss patterns.
   - **Status:** complete
2. Use authoritative location Power instead of summing displayed card Power.
   - **Status:** in progress
3. Add a final-turn Power-envelope retreat guard for every live model.
   - **Status:** in progress
4. Add regression coverage for Power normalization, retreat timing and
   conservative uncertainty handling.
   - **Status:** pending
5. Run a longer Strong Guy BC/IL/Power/Allocation/Cube curriculum.
   - **Status:** pending
6. Evaluate with the final-turn guard, package the usable candidate and run the
   required live regression tests.
   - **Status:** pending

## Boundary
- Do not force early-game or uncertain retreats.
- Do not let a non-positive model confidence trigger retreat.
- Retreat requires a completed Power assessment and the live Retreat button.
- Keep the previous Strong Guy champion until the candidate passes evaluation.

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|

# Active Task: Anti-Polar Magneto Full Curriculum

## Goal
Train the user-supplied deck named after its 6-Cost, 8-Power Anti-Polar
Magneto. The deck strategy stays simple and inspectable, while the complete
Power -> Allocation -> Cube curriculum and deterministic promotion gates are
still required.

## Phases
1. Decode and verify all 12 cards against the active catalogue and engine.
   - **Status:** complete
2. Add deck and deck-specific strategy assets layered over the shared base-game
   location, snap, retreat and allocation rules.
   - **Status:** complete
3. Add focused real-path strategy tests and pass the fixed-deck training gate.
   - **Status:** complete
4. Generate expert BC data and train IL.
   - **Status:** complete
5. Run Power, Allocation and Cube curriculum stages without skipping gates.
   - **Status:** complete
6. Evaluate pure and packaged candidates with deterministic alternating-seat
   matches, then package the model.
   - **Status:** complete
7. Run required regression tests and record the usable-model handoff.
   - **Status:** complete

## Boundary
- Do not overwrite the Strong Guy champion or its archived checkpoints.
- Keep universal terrain and live-safety rules in the shared base layer.
- The deck strategy owns only this deck's ordering, timing, simple combos and
  placement exceptions.
- Training metrics alone cannot promote the model.

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|
| SnapComplete weekly meta pool reset below the old 250-match default | 1 | Added explicit Meta period/min-game/limit controls to BC generation, PPO and final gate commands; used all-period top 56 |
| Allocation PPO self-play regressed the independent allocation gate | 1 | Trained allocation IL from the Power checkpoint, retained that actor after PPO failure, and reran the 800-match external gate |
| Final gate tool also used the stale weekly Meta default | 1 | Added matching Meta period/min-game arguments and reran the paired gate |

# Active Task Plan: Strong Guy Current-Location Retrain

## Goal
Migrate the promoted Strong Guy checkpoint to the current location-aware
observation and retrain the complete Power -> Allocation -> Cube curriculum on
the SnapComplete active-location pool without replacing the existing champion
until paired deterministic evaluation passes.

## Phases
1. Apply revised location semantics through shared strategy evaluation.
   - **Status:** complete
2. Restrict Strong Guy training/evaluation to executable active locations.
   - **Status:** complete
3. Migrate the old 26/20/12 checkpoint to 58/40/32 inputs.
   - **Status:** complete
4. Generate current-location benchmark BC/DAgger data.
   - **Status:** complete
5. Run IL and complete Power, Allocation, and Cube training.
   - **Status:** complete
6. Evaluate against the existing champion and package the candidate.
   - **Status:** complete
7. Run required tests and update model/deck handoff evidence.
   - **Status:** complete

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|

# Historical Task Plan: Generalist Location Reasoning v2

## Goal
Incorporate the user's revised location judgments into the generalist model,
including turn-sensitive rules, card-value/payoff compatibility, adjacent
location relationships, and the SnapComplete active-location set, then retrain
and evaluate the complete model.

## Phases
1. Capture active SnapComplete locations and persist source/version evidence.
   - **Status:** complete
   - Captured 189 active lifecycle records, resolved 188 executable locations,
     and excluded the synthetic `RevealOn1` UI state.
2. Extend structured location/card profiles with the requested semantics.
   - **Status:** complete
3. Add dynamic model features for turn, hand value, card payoff type, adjacent
   locations, active/hot-location state, and uncertainty.
   - **Status:** complete
4. Restrict/weight simulator location sampling to the active pool while keeping
   a held-out robustness panel.
   - **Status:** complete
5. Add integration tests through tensorization and strategy decisions.
   - **Status:** complete
6. Regenerate BC data and train IL -> Power -> Allocation -> Cube.
   - **Status:** complete
7. Evaluate against Greedy on active and full location panels; package model.
   - **Status:** complete

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|
| In-match location replacement polluted active-pool sampling counts | 1 | Record intended initial locations before the first reveal and audit the 188-location sampler separately |
| Active-pool counting raised `KeyError` for an in-match replacement | 1 | Count only intended active initial locations while preserving replacement rules |
| Allocation PPO regressed a passed Power checkpoint | 1 | Roll back, build allocation-aware teacher data, run allocation IL, then resume low-LR PPO |
| Mid-run 800-match evaluations dominated training time | 1 | Evaluate every 10 updates while retaining a final 800-match gate |

# Historical Task Plan: Zabu Front-Row Chosen Deck

## Historical Goal
Encode the user's new 12-card deck as an inspectable combo strategy while the
assistant personally selects the opposing side's cards and locations, run a
cube-aware training/evaluation loop in the simulator, fix concrete rule and
priority defects exposed by those matches, and preserve a safe checkpoint
without changing the reward, action space, network or promotion gate.

## Current Phase
Power/Allocation/Cube rebuild: Phase A training in progress; see the latest
`Active Task: Power -> Allocation -> Cube Curriculum Rebuild` section below.

## Phases
1. **Card-rule and strategy contract**
   - Resolve every deck code ID against the active SnapComplete catalogue.
   - **Status:** complete
   - Encode one combo record per card plus executable ordering, activation,
     turn-window, hand-requirement and lane-prior rules.
2. **TDD implementation**
   - Add focused tests for priority turns, Doom 2099 one-card turns, Warlock and
     Jocasta activation, En Sabah Nur front-row placement, Cosmic Ghost Rider
     enemy-front targeting and strategy-to-deck identity.
   - **Status:** complete
3. **Deck assets and readiness**
   - Add the 12-card deck config and strategy asset.
   - Pass the fixed-deck catalogue gate and focused regression tests.
   - **Status:** complete
4. **Training and adversarial evaluation**
   - Train a fresh checkpoint because the new card vocabulary differs from the
     prior deck's checkpoint.
   - Use interactive assistant decisions as the opponent and batch PPO updates
     across multiple matches to avoid single-match collapse.
   - **Status:** complete
5. **Supervision and handoff**
   - Analyze samples, win rate, cube EV, entropy, value loss, retreats and action
     coverage.
   - Reject the one-match update that caused immediate retreat, preserve the
     three-match batch checkpoint, and report the simulator promotion decision.
   - Final candidate: `runs/models/zabu-interactive-batch5/latest.pt`; 500
     independent matches scored 54.69% wins and `+0.10` mean cubes.
   - **Status:** complete

# Historical Task Plan: Full Released Ranked Card Pool

## Active Phases

### Phase 1: Requirements & Discovery
- [x] Ranked-only released-object scope
- [x] SnapComplete-only data source
- [x] Weekly Infinite 250+ fixed deck and full Meta opponent pool
- [x] Cube-EV training objective
- **Status:** complete

### Phase 2: Planning & Structure
- [x] Detailed implementation plan
- [x] TDD task decomposition
- **Status:** complete

### Phase 3: Implementation
- [x] SnapComplete catalogue and release manifest
- [x] Unified IR scaffold and dynamic pending choices
- [x] Structural parsing for all 829 Ranked object texts
- [x] Export all 4,040 native `*Behavior` method bodies for authoritative rule recovery
- [x] Full-pool effect compiler; 829/829 objects compiled and tested
- [x] Recursive executable-reference validation for cards, tokens and locations
- [x] Object-level named behavior tests for all 829 active Ranked entities
- [x] Runtime execution coverage for all 337 card effects and 46 conditions
- [x] Public-engine smoke and invariant checks for all 829 active entities
- [x] 100 seeded random full-pool match property checks
- [x] Fixed-deck Meta opponent pool
- [x] Dynamic candidate padding, CUDA auto-selection and cube-reward path
- [x] Native same-Power token and opponent-side token semantics from IL2CPP
- [x] Native last-played, location-aura, hand-trigger, power-split and steal rules
- [x] Native graveyard selectors, resurrection and Galactus location destruction
- [x] Native global hand/deck location effects and TVA timing variants
- [x] Native hand-copy, high-Power generation, deck replacement and board shuffle
- [x] Native scheduled generation, relative-turn staging and Mirror Dimension
- [x] Native runtime text copy, hand shuffling, recruitment and side switching
- [x] Native filtered debuff/buff auras and created-in-hand tracking
- [x] Native hand-inclusive End of Turn conditions and location hand actions
- [x] Native winner/loser cross-location Power and Nexus sharing
- [x] Native snapped Energy and turn-limited Moveable grants
- [x] Native play-here ownership/Ongoing filters and side switching
- [x] Native high-Power draw and created-in-hand placement/resource flow
- [x] Native first-fill rewards and location probability destruction
- [x] Native character-only resurrection and shared merge termination
- [x] Native count-aware generation, Ongoing copy and enemy cost movement
- [x] Native delayed no-play checks and last-played merge/doubling
- [x] Native hand placement, deck-copy overrides, banish rewards and deck wipe
- [x] Native two-sided Ice Cube generation and start-of-turn Energy
- [x] Native once-per-game counters, graveyard return and On Reveal replay
- [x] Native random hand distribution, cost-variety reductions and discard move grants
- [x] Native lowest-Power, hand-lock, global cost and passive-token families
- [x] Dynamic Activate actions with once-per-card consumption and PPO encoding
- [x] Post-resolution next-card bonuses, swaps, destruction and copied reveals
- [x] One-shot Objective counters for Power, destruction, energy and creation
- [x] Runtime card morphing, text stealing and copied Ongoing execution
- [x] Start/End of Turn resource, hand, Snap and full-location triggers
- [x] Ongoing effective-cost/power modifiers and next-location copy effects
- [x] Native Game Start templates for Arishem, Hulkling, Uatu and Agamotto
- [x] Native resolved-card, movement-dependency, copy and scheduled-location families
- [x] Native destruction replacement, copied On Reveal and draw-power triggers
- [x] Native game-end movement, deck jump and hand-power triggers
- [x] Native end-of-turn Snap location families
- [x] Native reveal repetition, hand swap and one-play location constraints
- [x] Native Astral copy, Great Web movement, Raft breakout and Stark split
- **Status:** complete

### Phase 4: Testing & Verification
- [x] 100% released Ranked compile/test coverage
- [x] GPU full-pool PPO smoke gate
- [x] Full regression suite
- [x] Two fixed decks alternate seats in pure policy self-play
- [x] Normal hand, Energy, lane-capacity and random-location rules
- [x] Real replay corpus replaced by the user-approved self-play fallback
- **Status:** complete

### Phase 5: Delivery
- [x] Report verified coverage and remaining external validation work
- **Status:** complete

## Active Decisions
| Decision | Rationale |
|----------|-----------|
| SnapComplete only | User requirement |
| English effect text only | Chinese translations are not authoritative |
| Ranked only | Latest scope clarification |
| Released cards plus reachable generated objects and locations | Faithful Ranked simulation |
| No approximate effects | Invalid rules would corrupt training |
| Full pool before training | Approved quality gate |
| Cube EV primary reward | Optimizes ladder progression |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| Official PyTorch source slow | 1 | Used matching NJU CUDA 12.8 mirror |
| Existing SnapComplete asset parser incompatible with current bundle | 1 | Implement a dedicated safe literal parser |

---

# Historical Task Plan: Continuous Ladder MCP Agent

## Goal
Implement the approved local MCP + Agents SDK continuous-ladder system with live card synchronization, structured synergy knowledge, fixed-deck play, and Combo Memory.

## Current Phase
Phase 5: Delivery

## Phases

### Phase 1: Requirements & Discovery
- [x] Read and approve the product and architecture specification
- [x] Inspect the existing live, collector, card, and engine layers
- [x] Verify current external card and location catalogue access
- [x] Record constraints and source findings
- **Status:** complete

### Phase 2: Planning & Structure
- [x] Split delivery into independently testable increments
- [x] Map exact files and interfaces
- [x] Write the TDD implementation plan
- **Status:** complete

### Phase 3: Implementation
- [x] Task 1: Versioned catalogue storage
- [x] Task 2: Catalogue synchronization
- [x] Task 3: Ability and synergy index
- [x] Task 4: Combo Memory
- [x] Task 5: Live observations and legal actions
- [x] Task 6: Snapshot-bound execution
- [x] Task 7: MCP server
- [x] Task 8: Agents SDK match runner
- [x] Task 9: Combo trace attribution
- [x] Task 10: Continuous ladder supervisor
- [x] Task 11: CLI, documentation, and verification
- [x] Keep unrelated user changes untouched
- **Status:** complete

### Phase 4: Testing & Verification
- [x] Run focused and full test suites
- [x] Run simulated continuous-ladder acceptance
- [x] Document remaining real-client calibration work
- **Status:** complete

### Phase 5: Delivery
- [x] Review implementation against the approved specification
- [x] Report usage, verification evidence, and live-client prerequisites
- **Status:** in_progress

## Key Questions
1. Which current client-state files expose enough data for exact legal-action generation?
2. Which Agents SDK and MCP package versions are compatible with the project Python runtime?
3. Which live UI transitions can be calibrated without the game running?

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Use a local stdio MCP server | Keeps private game state local and matches the approved architecture |
| Use one Agent run per match | Bounds context and prevents unbounded conversation growth |
| Use a fixed preconfigured deck | Approved MVP scope; avoids deck ownership and selection ambiguity |
| Learn combo evidence only from own and opponent-visible play | Approved highest-confidence data boundary |
| Use layered implementation phases | Card knowledge and MCP execution can be verified independently before live orchestration |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| None yet | 0 | None |
| PyPI mirror returned `IncompleteRead` | 1 | Retried with the official PyPI index and installed successfully |
| Upstream `RevealOn1` location had a blank name | 1 | Preserved the record and used `defId` as the display-name fallback |
| Upstream `Ruins` location had a blank effect | 1 | Preserved the record and marked `description_missing` instead of dropping it |
| A freshness test initially used 99 seconds instead of over 24 hours | 1 | Corrected the test clock and verified the intended stale-cache behavior |

## Active Task: Venus/Nico/Thanos Rule Priors and Retraining

### Goal
Encode the user's Venus, Marvel Boy, Nico Minoru, Nightcrawler, Adam Warlock
and Thanos Fractured Frontier rules as inspectable policy priors and observable
model features, train a new local checkpoint with those priors, then supervise
the training logs and adjust only bounded training controls when anomalies
appear.

### Phases
1. **Rule contract and tests** - complete
   - Encode combo ordering, conditional play, Nico spell priorities, movement
     uses and Thanos shot/sequence priorities.
   - Preserve the existing 50% promotion gate and fixed-deck training gate.
2. **Observable state** - complete
   - Expose pending Nico spell and Thanos loaded-shot sequence in engine
     observations and the live BepInEx bridge where the client exposes them.
   - Add only features with deterministic tests and no hidden opponent data.
3. **Policy prior integration** - complete
   - Extend `DeckStrategy` and the deck strategy asset so priors affect PPO
     action selection and live deterministic selection through the same code.
4. **Local training** - complete
   - Warm-start from the current valid checkpoint and train a new candidate on
     the fixed deck.
   - Keep the current live checkpoint unchanged until evaluation passes.
5. **Training supervision** - complete
   - Inspect samples, cube EV, win rate, entropy, value loss, retreat behavior
     and value-card play frequency.
   - Apply only bounded LR, exploration, sample-count or epoch adjustments.
6. **Evaluation and handoff** - complete for the next launch
   - Compare against the prior checkpoint with at least 100 deterministic
     matches, alternating seats.
   - Require at least 50% win rate; report cube EV separately.

### Key Questions
1. Which Nico spells are exposed by the installed client's object graph?
2. Can loaded Thanos shots be read without parsing hidden future randomness?
3. Which prior should be a hard mask versus a soft score to avoid blocking a
   correct situational exception?

### Boundary
- Do not use hidden opponent hand or deck order.
- Do not treat the fixed Space/Reality/Time/Mind/Power/Soul shot order as a
  prediction of the next random loaded shot.
- Do not promote a checkpoint from training rollout win rate alone.

## Active Task: Power -> Allocation -> Cube Curriculum Rebuild

### Goal
Implement and verify the staged training rebuild for Spectrum Zoo: complete
local execution and strategic profiles for the latest 840-entity Ranked
catalogue, fully random locations, staged power/allocation/cube rewards, fresh
training, reproducible metrics, and championship gates.

### Phases
1. **Integrate existing partial work** - complete
   - Compile the profile, curriculum, tensorizer, model and PPO changes.
   - Pass focused tensorizer/model/PPO tests.
2. **Complete the 840-entity catalogue gate** - complete
   - Resolve all 152 candidate entities with audited aliases, overrides or
     runtime handlers.
   - Add named behavior coverage for every new repair.
3. **Complete strategic profiles** - complete
   - Generate independent profiles for all cards and locations.
   - Validate sparse interaction rules and emit a hashed coverage manifest.
4. **Wire curriculum into training and evaluation** - complete
   - Expose stage/fresh-init controls, persist stage artifacts and restore the
     complete checkpoint.
   - Verify uniform location sampling and reward anti-hacking properties.
5. **Run staged training and gates** - in_progress
   - Stage A complete and promoted on the 1000-match gate.
   - Stage B allocation training in progress.
   - Start from random initialization; require A/B/C metric gates before moving
     to the next stage.
   - Preserve v7 until the final paired champion gate passes.
6. **Live regression verification** - in_progress
   - Real Spectrum Zoo v7 process verified past model loading.
   - Full four-step match-flow verification pending a live controller match.
   - Run the mandatory live tests and a real-client flow covering card play,
     end turn, reward claim and next match.

### Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| Tensorizer import produced a partially initialized circular import | 1 | Made `snapbot.knowledge` exports lazy; focused tests then passed |

## Active Task: Live Allocation DAgger Data Pipeline

### Goal
Turn real ranked matches into opponent-aware allocation training data without
letting the live champion update itself. Keep v7 executing; record a shadow
candidate and a teacher on accepted decision states, then prefer legal teacher
labels when building the offline BC/DAgger dataset.

### Phases
1. **Decision contract and TDD tests** - complete
   - Add tests for advisor output, event serialization, teacher-label
     precedence, malformed-label exclusion and BC invalid-label filtering.
2. **Live shadow logging** - complete
   - Add optional candidate and teacher hooks to `LiveControlCenter`.
   - Record actual/candidate/teacher actions, legal candidates, indices and
     policy/deck/catalogue hashes in match logs.
3. **Live-to-DAgger conversion** - complete
   - Let `tools/live_matches_to_dataset.py` prefer legal teacher labels while
     retaining the actual action and rejection ledger for diagnostics.
4. **Training integration** - complete
   - Filter illegal BC labels before sampling and preserve match-group splits.
5. **Verification** - in_progress
   - Run focused tests, the required live regression suite and a real-client
     shadow-flow check. Do not promote the shadow checkpoint.
   - Full test suite and required live regression suite pass.
   - Real-client shadow-flow check is pending because `runs/STOP` is present
     and neither SNAP nor an autoplay child is running.

### Boundary
- The candidate is shadow-only and must not alter the executed action.
- Teacher labels must pass the same legal mask as the executed action.
- Rejected executions never become training labels.
- Online logs alone do not authorize an online PPO update or model promotion.

## Active Task: Strong Guy Deck, Guide and Power Projection

### Goal
Create the user's 12-card "Strong Guy" deck and a Chinese strategy guide,
extend the actor so every legal play candidate has a learned post-play Power
estimate, and train a fresh model named `Strong Guy` without replacing v7
until the deterministic promotion gates pass.

### Phases
1. **Deck and gameplay contract** - complete
   - Validate all 12 cards against the active 840-entity catalogue and engine.
   - Encode ordering, discard timing, Ongoing placement and turn priorities in
     a deck strategy layered over the shared base-game rules.
2. **Post-play Power prediction** - complete
   - Add a candidate-level output supervised by the actual own total Power
     after each executed play.
   - Log MAE and explained variance and expose candidate estimates to inference.
3. **Guide** - complete
   - Write a Chinese guide covering the six-turn/seven-turn plan, Blade and
     Sword Master timing, Strong Guy activation, Sunspot energy use, Ant Man
     filling, Angela/Bishop growth, Ka-Zar/Blue Marvel auras and location
     counterplay.
4. **Training and evaluation** - complete for the Power-stage candidate
   - Fresh-initialize `strong-guy`, train Stage A on random locations and the
     executable Ranked meta pool, then evaluate pure and guided packages.
   - Preserve v7; only create a model manifest as trial evidence until gates
     justify promotion.
5. **Verification** - complete
   - Focused model/strategy tests, required live regression suite, catalogue
     gate and a complete training/evaluation handoff.
   - Active catalogue moved to `601770edf1a0c195` with 841/841/841 entities,
     592 Ranked card profiles, 249 locations and zero unresolved blockers.
   - 1000-match Stage-A gate passed: 51.055 total Power, 3.197 Power/Energy,
     53.50% win rate and +0.069 mean cubes.
   - Pure model: 48.126 total Power, 3.147 Power/Energy, 49.54% win rate and
     -0.009 mean cubes. It is a Power-stage candidate, not a Cube-stage
     champion.

### Boundary
- Do not copy the old deck vocabulary into a warm start.
- Do not use hidden opponent information in the actor or Power projection.
- Post-play Power is an auxiliary prediction trained from real transitions; it
  must not silently replace the curriculum reward or cube terminal objective.
- Training win rate alone cannot promote the model.

## Active Task: Strong Guy Allocation and Cube

### Goal
Continue the passed Strong Guy Power checkpoint through the Allocation and Cube
stages, then complete the final 800-match pure/package champion gate.

### Phases
1. **Allocation training** - complete
   - Resume `runs/curriculum/strong-guy-pure/latest.pt`.
   - Train at least 80,000 decisions and 8,000 matches without a hard deck
     strategy override.
   - Compare against the 1000-match pure Power-stage baseline.
2. **Allocation external gate** - complete
   - Evaluate pure and guided packages for at least 1000 matches.
   - Require two-lane gain, lower overkill and no more than 2% Power loss.
3. **Cube training** - complete
   - Enable Snap/Retreat only after Allocation passes.
   - Train at least 120,000 decisions and 12,000 matches.
4. **Final champion gate** - complete
   - Require 800 paired matches, >=50% win rate, positive Cube EV, and
     statistically significant pure and package improvement.
   - Promoted pure candidate passed the 800-match gate: 76.5625% win rate,
     +0.4875 Cube EV, +48.5 percentage points versus champion, paired 95% CI
     +44.6875% to +52.25%, McNemar p=3.45e-94.
   - Promoted package uses model play actions, expert snap/retreat,
     AllocationGuard 20 and RetreatGuard. It scored 81.625% win rate and
     +0.725 Cube EV, improving 11 percentage points over the original champion
     package. Its paired 95% CI was +8.25% to +13.875%, McNemar p=2.62e-15.
   - Cross-seed 800-match validation also passed: pure 75.5625% / +0.41875
     Cube EV and package 78.375% / +0.6275 Cube EV.
   - The new checkpoint and guarded plays-only package are installed as the
     Strong Guy champion. The previous champion remains under
     `runs/models/strong-guy/archive/allocation-head-20261126`.
   - A real-client action-flow run remains pending because `runs/STOP` is
     present and SNAP is not running.

### Boundary
- Do not advance on a fixed update count alone.
- Do not use the hybrid strategy to hide a non-improving actor.
- Do not enable live use until the final gate passes.

## Active Task: Growth-Card Long-Horizon Training

### Goal
Reduce dependence on hand-written early-card priorities by learning the
long-horizon value of every candidate action. Growth cards such as Bishop,
Angela and Sunspot must be judged by their contribution to the final board,
two-lane outcome and Cube, not only by the current turn's printed Power.

### Phases
1. **Plan and data contract** - complete
   - Define full-episode candidate targets for final Power, final allocation
     potential and terminal Cube.
   - Preserve hard safety constraints for illegal or irreversible mistakes.
   - Document the repeatable method in `docs/growth-card-training.md`.
2. **Tests first** - complete
   - Candidate long-horizon heads expose finite Power and bounded allocation
     outputs.
   - PPO trains and reports the long-horizon heads.
   - Collected rollouts assign final outcomes to every learner decision.
   - The reranker never selects an action rejected by hard strategy filters.
3. **Model and collector** - complete
   - Add candidate conditional heads for final Power, final allocation and
     terminal Cube.
   - Store full-episode targets after each match finishes.
   - Keep actor observations non-privileged.
4. **Growth-aware inference** - complete
   - Compare safety-filtered candidates using policy prior and predicted final
     Cube, final Power and final allocation.
   - Require a minimum advantage before overriding the existing package.
5. **Training and evaluation** - complete for the trajectory-label experiment
   - Resume from the promoted Strong Guy checkpoint.
   - Run a bounded offline experiment and compare pure/package variants on
     paired benchmark panels.
   - Do not promote unless the existing statistical gates pass.
   - Eight 512-match updates completed. Long-horizon EV remained weak, and the
     growth reranker lost 1.625 percentage points against the same checkpoint's
     base package. The experiment remains unpromoted.
6. **Documentation and reproduction** - complete for the executed experiment
   - Record configuration, metrics, failures and exact commands.

### Boundary
- Hard priorities are safety rails, not the learned objective.
- The final Cube remains the primary PPO objective.
- Training-only hidden state may inform the privileged critic, never the Actor
  or deployable candidate scorer.
- Do not alter the live champion from training metrics alone.

# Active Task: External RL Training Contract Changes

## Goal
Apply the five highest-priority training changes from
`docs/external-rl-training-research.md` in order, without adding new model
architecture or search:

1. Make terminal cube return authoritative for full-action and Snap/retreat
   PPO.
2. Replace implicit PFSP shrinkage with explicit calibrated/history/self
   opponent quotas.
3. Separate fixed validation from unseen-seed promotion evaluation.
4. Treat undersized branches as smoke tests and expose a valid larger-experiment
   budget.
5. Retire further same-policy DAgger accumulation as the default learning path.

## Phases
1. Add failing tests for objective validation, opponent quotas, evaluation
   seeds, experiment-budget checks and DAgger guidance.
   - **Status:** complete
2. Implement cube-objective and training-contract validation.
   - **Status:** complete
3. Implement explicit opponent quota selection and grouped opponent metrics.
   - **Status:** complete
4. Implement validation/holdout seed separation and promotion checks.
   - **Status:** complete
5. Implement experiment-scale checks and update CLI/help/documentation.
   - **Status:** complete
6. Remove the remaining same-policy DAgger accumulation path from the default
   workflow while preserving the data and explicit low-BC compatibility.
   - **Status:** complete
7. Run focused tests and the mandatory live regression suite.
   - **Status:** complete

## Boundary
- Do not start a training run during this change.
- Do not alter live execution, card rules, action space or model architecture.
- Preserve existing checkpoints and datasets.
- Preserve legal masking, STOP/PAUSE and reward/turn safety contracts.
- Keep old CLI behavior available only where an explicit compatibility path is
  still required by existing tests or artifacts.

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|
| Promotion multi-seed test initially required unique seeds for candidate and champion runs | 1 | Corrected the test: paired candidate/champion runs intentionally reuse the same match seed; uniqueness is required across matches |
| Evidence-threshold CLI test initially entered a full default training run before the guard existed | 1 | Stopped the test, added the CLI precheck, and reran only after the command returned immediately |

# Active Run: Strong Guy New Training Contract

## Goal
Retrain Strong Guy from a fresh initialization using the repaired training
contract: explicit opponent categories, evidence budgets, validation/holdout
seed separation, and terminal cube optimization in the full-action stage.

## Run
- Root: `runs\strong-guy-new-method-20261208`
- Stage A: `runs\strong-guy-new-method-20261208\power`
- Wrapper PID: `10964`
- Training child PID: `53436`
- Validation seed: `20261208`
- Promotion seeds: `20261209,20261210,20261211`
- Opponent mix: self 30%, history 30%, calibrated 40%
- Stage A budget: 24 updates x 1024 matches
- BC: disabled

## Phases
1. Refresh/audit the catalogue and regenerate the current baseline.
   - **Status:** complete
2. Train and pass the Power stage.
   - **Status:** complete
   - Power passed at update 8: 118,733 decisions, 8,192 matches,
     53.995 final Power, 3.286 Power/Energy, 57.65% validation win rate,
     +0.15125 cube EV and uniform coverage of all 188 active locations.
   - This first Power run still used the deck strategy and therefore supplied
     a staged baseline, not a fully pure policy.
3. Resume from the passed Power stage and train Allocation.
   - **Status:** in_progress
   - First branch with the hand-written deck strategy failed at update 8:
     8,192 matches and 118,876 decisions, but fixed two-lane win stayed at
     49.375%, second-lane margin 0.871 and overkill 12.223. The strategy masked
     learned placement changes while the model-plus-strategy gate remained
     unchanged.
   - Restarted from the same Power checkpoint with the deck strategy removed,
     learning rate 5e-5 and 8 evidence updates. Wrapper PID 48704 and training
     child PID 49924.
   - Removed the strategy only at Allocation, so the resumed Power weights still
     carried strategy-shaped behavior. Stopped at update 3 and restarted the
     entire curriculum from random initialization without a deck strategy.
   - Pure run root: `runs\strong-guy-pure-new-method-20261208`; Power wrapper
     PID 49476 and training child PID 39552.
   - The pure Power branch completed 8 evidence updates but failed the fixed
     gate: 44.10% win rate, -0.1175 cube EV, 48.294 total Power and 3.109
     Power/Energy. Total Power missed the 5% target by about 0.47 while the
     broad league distribution did not transfer to the fixed same-deck Greedy
     evaluation.
   - Started a same-deck Greedy calibration branch from the pure
     `stage-power.pt`, still without a learner deck strategy. Wrapper PID 46616
     and training child PID 51952.
   - The first calibration branch reached update 16 with 46.54% fixed win rate,
     -0.06875 cube EV, 48.675 total Power and 3.098 Power/Energy. Power missed
     the 5% threshold by about 0.089, so the same no-strategy branch was
     extended for 8 more updates. Extension wrapper PID 34972 and child PID
     52528.
4. Resume from the passed Allocation stage and train Cube with the full legal
   action set.
   - **Status:** pending
5. Run the final unseen-seed promotion panel and retain the candidate without
   replacing the live champion unless every gate passes.
   - **Status:** pending

## Evidence
- Catalogue `27482d306908bed6`: 845/845/845, zero training blockers.
- Current baseline: 46.442 total Power, 2.897 Power/Energy, seed
  `20261208`.
- Stage A update 1: 1024 matches, 14,805 decisions, entropy `0.936`,
  approximate KL `0.0172`, clip fraction `0.1641`.

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|
| Catalogue freshness blocked training | 1 | Ran SnapComplete sync and re-audited at zero blockers |
| Allocation evaluation stayed at the Power policy despite high rollout allocation metrics | 1 | Stopped the masked deck-strategy branch and restarted pure-model allocation from the same passed Power checkpoint at lower LR |

# Task: Checkpoint-owned fixed vocabulary

## Goal
Make every checkpoint carry the exact card/location vocabulary used by its
embedding rows. Live inference must use that saved mapping instead of rebuilding
IDs from the current catalogue, so adding a card or location cannot shift or
invalidate existing checkpoint token IDs.

## Phases
1. Add serializable `CardVocab` metadata and a model-to-vocabulary accessor.
   - **Status:** complete
2. Persist vocabulary in `SnapPolicy`, IL, PPO and online-learning checkpoints.
   - **Status:** complete
3. Make policy agents and model-driven collectors use checkpoint vocabulary.
   - **Status:** complete
4. Migrate the live Strong Guy checkpoint to an explicit `a913e47bdf5d3f7f`
   vocabulary and verify `Zenn-La` remains token 859 after `DoomWitch` is added.
   - **Status:** complete
5. Run unit tests, mandatory live regressions, and a real bridge check.
   - **Status:** complete

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|
| CUDA gather assertion in live match with Zenn-La | 1 | Identified catalogue drift: current location ID 860 exceeds the 860-row checkpoint (max index 859) |

# Task: AutoTavern-Inspired Pure Strong Guy Training Redesign

## Goal
Produce and execute a comprehensive redesign of the pure Strong Guy training
pipeline using AutoTavern as the only external reference. The redesign must
replace fixed-opponent smoke evidence with a deck-aware calibrated league,
absolute production benchmarks, unseen exam splits, evidence-scale training,
behavior diagnostics, and a final live shadow gate.

## Phases
1. Define the deck-aware opponent-library contract.
   - **Status:** complete
2. Make the league exact-quota and populate the calibrated bucket.
   - **Status:** complete
3. Reject fixed-opponent runs as learning evidence.
   - **Status:** complete
4. Add an absolute production floor to promotion.
   - **Status:** complete
5. Separate training, validation and exam splits.
   - **Status:** complete
6. Make terminal outcome authoritative for the pure no-Snap stage.
   - **Status:** complete
7. Add evidence-scale training profiles and scaling measurements.
   - **Status:** complete
8. Add Strong Guy behavior diagnostics.
   - **Status:** complete
9. Run a controlled model-capacity ablation.
   - **Status:** in_progress
10. Verify through shadow mode and promote the pure challenger only after all
    gates pass.
    - **Status:** in_progress

## Deliverable
- `docs/superpowers/plans/2026-12-09-autotavern-inspired-training-redesign.md`

## Boundary
- Snap remains blocked for the pure challenger.
- No runtime deck strategy or hybrid override for the pure challenger.
- Fixed-opponent and predecessor-only evidence cannot promote a model.
- The current hybrid remains the live champion until the complete production
  and live-shadow gates pass.

# Active Task: Cost Semantics Parity

## Goal
Audit every cost-sensitive rule in the simulator against the shipped MARVEL
SNAP client, then replace ad hoc current-cost comparisons with one explicit
cost-semantics contract that supports all affected cards and locations.

The motivating case is `DrDoomDoomsday`, whose On Reveal and Ongoing copy
targets use card-declared cost rather than the currently playable cost. The fix
must cover the rest of the rules that distinguish printed/base/declared cost
from current effective cost, not only this card.

## Key Questions
1. Which native property is the canonical declared/base card cost?
2. Which native property includes discounts, surcharges, location modifiers and
   temporary overrides?
3. Which client rules compare declared cost, and which compare effective cost?
4. How do transformed or copied cards derive the cost used by each comparison?
5. Which existing simulator call sites currently use the wrong semantic?

## Phases
1. Inventory simulator call sites that read `cost`, `cost_of`, cost deltas,
   overrides and cost-based selection logic.
   - **Status:** complete
2. Resolve the shipped-client native implementation with REA and retain source
   method/type/address evidence.
   - **Status:** complete
3. Build a card/location semantic matrix backed by native evidence.
   - **Status:** complete
4. Define one shared cost API with explicit declared and effective semantics.
   - **Status:** complete
5. Migrate all evidenced call sites and add cross-card regression tests.
   - **Status:** complete
6. Run focused engine/catalogue tests, then the mandatory regression suite.
   - **Status:** complete

## Boundary
- Do not infer all `highest-Cost` wording has one universal semantic without
  checking the native implementation.
- Preserve legality and Energy planning on effective playable cost.
- Preserve existing card behavior unless native evidence establishes a defect.
- Do not start deck training until the cost-semantic tests pass.

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|
| REA skill was first opened from the wrong skill root | 1 | Resolved the installed path under `.agents/skills` and read the full skill |
| REA IL2CPP inventory exceeded its fixed 64 MiB report budget | 1 | Reused the existing Il2CppDumper output and analyzed Ghidra project instead |
| REA Ghidra cold import exceeded its 330-second startup deadline | 1 | Reused the existing analyzed Ghidra project and exported only the required methods |
| Ghidra exporter interpreted a regex-file path as the regex itself | 1 | Passed the path with the required `@` prefix |
| A cost-semantics test used the wrong effect event and failed for the wrong reason | 1 | Traced the compiled trigger and reran against the real event path before judging the production change |
| Three memory-heavy test processes were started in parallel and one catalogue load raised `MemoryError` | 1 | Closed the Ghidra session and reran the focused and mandatory suites sequentially; both passed |

# Active Task: Conquest Run Completion Task Checks

## Goal
After a complete Conquest run, collect daily-task rewards even when the bridge
still reports `controller=true` and a stale active battle.

## Phases
1. Reproduce the stale-battle reward gate failure.
   - **Status:** complete
2. Give `advance_match_result` an explicit complete/not-complete result.
   - **Status:** complete
3. Run focused and mandatory regression suites.
   - **Status:** complete
4. Verify the completion signal and daily-task scan in the real BepInEx client.
   - **Status:** complete
5. Start a new Conquest round in the real client.
   - **Status:** pending

# Active Task: Launcher Start Button Disabled

## Goal
Allow automatic clan bounties in Proving Grounds without disabling Start.

## Phases
1. Trace the `ai-test` mode identity and both launch gates.
   - **Status:** complete
2. Add a failing CLI regression for Proving Grounds.
   - **Status:** complete
3. Accept every Conquest navigation mode in Python and both launcher gates.
   - **Status:** complete
4. Rebuild the launcher and verify the real control panel.
   - **Status:** complete

## Root Cause
- `ai-test` is Proving Grounds: label `试炼之地`, league
  `ConquestProvingGrounds`, navigation `conquest`, tier 0.
- The launcher and CLI tested key prefixes instead of the mode's conquest
  navigation, so they incorrectly rejected Proving Grounds.
- The first launcher fix only covered button readiness. `StartRun()` retained a
  second copy of the same prefix check and still showed the rejection dialog.

## Resolution
- The CLI now uses `mode.navigation == "conquest"`.
- The launcher explicitly recognizes `ai-test` and all `conquest-*` modes.
- `StartRun()` now uses the same launcher predicate; no prefix-based gate
  remains.
- The packaged launcher was rebuilt and restarted.

## Errors Encountered
| Error | Attempt | Resolution |
|---|---|---|
| Skill files were first requested through the wrong shell | 1 | Re-read them with PowerShell |

## Active Session Addendum: Team Clash Mission Automation (2026-12-16)

### Goal
Automatically select the highest-value unfinished Team Clash mission, switch to
the matching Team Clash faction/deck, play matches using existing tickets, and
stop when missions are complete or tickets are exhausted. Never buy tickets
with gold.

### Phases
1. Map the existing bridge, launcher/CLI task-mode flow, and Team Clash UI/data
   structures. **Status:** complete
2. Add failing tests for Team Clash mission parsing, priority ordering,
   ticket-only stopping, and deck/faction selection. **Status:** complete
3. Implement bridge and Python integration without changing unrelated deck or
   bounty behavior. **Status:** complete
4. Run focused tests and the mandatory live-play regression suites.
   **Status:** complete
5. Deploy the rebuilt bridge/launcher and verify read-only Team Clash state and
   selection in the real client before any live match. **Status:** complete
   for the currently permitted flow. The live account has zero Team Clash
   tickets, so the real client verified the no-ticket stop and deck selection
   but could not start a match without buying a ticket.

### Boundary
- Never click a gold/ticket purchase path.
- Do not start a match as part of verification until the bridge can prove it
  has selected the correct unfinished mission and an existing ticket.
- Preserve current dirty worktree edits and unrelated task/bounty behavior.

### Follow-up Fix
- A real launcher run reported `team_clash_no_tickets` while the client showed
  12 tickets. Root cause: Team Clash leaves
  `_ticketedEntryDataProvider` null; the wallet contains the real
  `TeamUp_WeekendDec26` balance. `TEAMUPSTATE` now reads the event ticket
  definition from the wallet entry and reports 12/1 correctly.
