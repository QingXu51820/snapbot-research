# Full Released Ranked Card Pool Implementation Plan

> **For agentic workers:** Follow the tasks in order and use test-driven
> development. Preserve the user's existing uncommitted recorder changes.

**Goal:** Build a SnapComplete-backed Ranked catalogue, compile and execute every
released Ranked object, then train a fixed-deck PPO agent with cube rewards.

**Architecture:** Raw SnapComplete resources become immutable snapshots. A
release gate creates a Ranked-only object set. A strict compiler turns ability
text into a unified trigger/effect IR with checked-in overrides. The simulator
uses queued events and dynamic decision actions. PPO scores dynamic candidates
from the fixed deck against a held-out SnapComplete meta pool.

**Tech Stack:** Python 3.13, NumPy, PyTorch 2.11 CUDA 12.8, pytest, SnapComplete
public assets and RPCs.

## Global Constraints
- Only Ranked mode is included.
- Never include unreleased objects or limited-mode-only objects.
- Use SnapComplete as the only catalogue and meta-deck source.
- Never silently approximate or ignore an effect.
- Training must fail closed if the snapshot is stale, unresolved or untested.
- Training reward is terminal cube delta.
- Existing user changes in `snapbot/collectors/recorder.py`,
  `tests/test_collector.py`, and `tools/inspect_state.py` must be preserved.

### Task 1: SnapComplete catalogue and release manifest

**Files:**
- Create: `snapbot/catalog/snapcomplete.py`
- Create: `snapbot/catalog/js_literals.py`
- Test: `tests/test_snapcomplete_catalog.py`

**Interfaces:**
- Produces: `SnapCompleteCatalogClient.fetch() -> SnapCompleteCatalog`
- Produces: `SnapCompleteCatalog.ranked_entities: tuple[CatalogEntity, ...]`
- Produces: `CatalogEntity(def_id, kind, released, ranked_legal,
  parent_def_ids, name, cost, power, text, source_hash)`

- [ ] Write fixture tests for parsing a minified literal module without execution.
- [ ] Test exclusion of `upcomingCards`, `unreleased`, LTGM and Conquest entries.
- [ ] Test token inclusion only when a parent card is released and Ranked-legal.
- [ ] Implement a bounded JS literal parser for arrays, objects, strings, numbers,
  booleans and null; reject expressions and function calls.
- [ ] Implement asset discovery, download retries, card/token/location extraction
  and parent-closure filtering.
- [ ] Verify live parsing returns a non-empty released Ranked object set.
- [ ] Commit.

### Task 2: Snapshot persistence and audit gate

**Files:**
- Modify: `snapbot/catalog/models.py`
- Modify: `snapbot/catalog/store.py`
- Modify: `snapbot/catalog/sync.py`
- Test: `tests/test_catalog_store.py`
- Test: `tests/test_catalog_sync.py`

**Interfaces:**
- Produces: snapshots with raw resources plus `ranked_entities`, release
  manifest, source asset hashes and parent metadata.
- Produces: `CatalogSnapshot.training_blockers() -> tuple[str, ...]`

- [ ] Write failing tests for release manifest round-trip and stale/inactive
  candidate snapshots.
- [ ] Preserve immutable raw resources and write the compiled manifest atomically.
- [ ] Add `--source snapcomplete` while leaving old snapshot files readable.
- [ ] Make activation conditional on zero unresolved and zero invalid source hashes.
- [ ] Commit.

### Task 3: Unified IR and deterministic event queue

**Files:**
- Create: `snapbot/engine/ir.py`
- Create: `snapbot/engine/events.py`
- Modify: `snapbot/engine/effects.py`
- Modify: `snapbot/engine/rules.py`
- Test: `tests/test_engine_ir.py`

**Interfaces:**
- Produces: typed `EffectSpec`, `Selector`, `Condition`, `Trigger`,
  `EventQueue`.
- Produces: `EventQueue.drain(state)` with deterministic source ordering.

- [ ] Write failing tests for reveal/play/end-turn queue order and recursion depth.
- [ ] Implement a FIFO event queue with turn, priority, owner and source keys.
- [ ] Migrate existing card and location effects behind the unified dispatcher.
- [ ] Keep existing vanilla card behavior green.
- [ ] Commit.

### Task 4: Dynamic target decisions

**Files:**
- Modify: `snapbot/types.py`
- Modify: `snapbot/engine/state.py`
- Modify: `snapbot/engine/env.py`
- Modify: `snapbot/ml/actions.py`
- Test: `tests/test_dynamic_actions.py`

**Interfaces:**
- Produces: `PendingChoice` with prompt, candidate entity ids, min/max and
  optional skip.
- Produces: `Observation.action_candidates` replacing the fixed 39-entry
  assumption.
- Produces: `Action.choose(entity_id)`.

- [ ] Write failing tests for choosing a discard, move target, destroy target and
  optional skip.
- [ ] Add choice state and resume simulation only after a legal choice.
- [ ] Emit dynamic candidate metadata in observations and live state.
- [ ] Update action encoding to preserve legacy indices while accepting choices.
- [ ] Commit.

### Task 5: Strict ability compiler

**Files:**
- Create: `snapbot/catalog/compiler.py`
- Create: `snapbot/cards/data/rule_overrides.json`
- Test: `tests/test_catalog_compiler.py`

**Interfaces:**
- Produces: `compile_entity(entity, overrides) -> CompiledEntity`
- Produces: source hashes and unresolved reasons.

- [ ] Write failing tests for standard cost/power/draw/destroy/move templates,
  ambiguous text rejection and source-hash invalidation.
- [ ] Implement deterministic phrase templates and ordered consequence parsing.
- [ ] Load overrides only when the source hash matches.
- [ ] Reject unknown ops, selectors, durations and unresolved clauses.
- [ ] Commit.

### Task 6: Full compiled registry and coverage gate

**Files:**
- Modify: `snapbot/cards/registry.py`
- Modify: `snapbot/cards/__init__.py`
- Modify: `snapbot/cli.py`
- Test: `tests/test_ranked_coverage.py`

**Interfaces:**
- Produces: registry entries for all released Ranked cards, tokens, skills,
  state objects and locations.
- Produces: `coverage_report(..., ranked_only=True, require_tested=True)`.

- [ ] Write failing tests for unresolved blockers and missing test refs.
- [ ] Add compiled manifest loading and source-hash verification.
- [ ] Implement `catalog-audit` and training-gate exit codes.
- [ ] Add deterministic generated tests for every parameterized ability.
- [ ] Commit.

### Task 7: Deck selector and Meta opponent pool

**Files:**
- Create: `snapbot/meta/snapcomplete.py`
- Modify: `snapbot/agent/config.py`
- Modify: `snapbot/cli.py`
- Test: `tests/test_meta_decks.py`

**Interfaces:**
- Produces: `DeckConfig` metadata fields compatible with the existing
  `card_def_ids`.
- Produces: `select_fixed_deck(...) -> DeckConfig`.
- Produces: `MetaDeckPool.train_test_split(seed=0) -> tuple[list, list]`.

- [ ] Write failing fixtures for raw-win-rate ordering, ties and 80/20 split.
- [ ] Query Ranked Infinite, week and 250+ matches; dedupe 12-card sets.
- [ ] Emit the pinned current deck and selection metrics.
- [ ] Validate all deck cards are released, Ranked-legal and executable.
- [ ] Commit.

### Task 8: Dynamic model and cube PPO

**Files:**
- Modify: `snapbot/ml/tensorizer.py`
- Modify: `snapbot/ml/model.py`
- Modify: `snapbot/ml/ppo.py`
- Modify: `snapbot/ml/evaluate.py`
- Test: `tests/test_dynamic_model.py`
- Test: `tests/test_ppo.py`

**Interfaces:**
- Produces: dynamic candidate batching and card/effect features.
- Produces: PPO transitions for every player-0 decision.
- Produces: fixed deck vs Meta pool match configuration.

- [ ] Write failing tests for ragged candidate batches, pending choices and
  terminal cube attribution to the complete trajectory.
- [ ] Replace fixed candidate dimensions with padded dynamic candidate batches.
- [ ] Use fixed deck for player 0 and training-split meta decks for player 1.
- [ ] Add CUDA auto-selection and local text/effect embedding features.
- [ ] Add cube EV, bootstrap confidence interval, win rate and illegal-action
  metrics.
- [ ] Commit.

### Task 9: CLI and documentation

**Files:**
- Modify: `snapbot/cli.py`
- Modify: `README.md`
- Modify: `docs/status.md`

**Interfaces:**
- Produces: `catalog-audit`, `deck-select`, new `train-ppo` options.

- [ ] Add CLI tests for command registration and gate failures.
- [ ] Document the SnapComplete-only scope, fixed deck and GPU command.
- [ ] Record the current verified PyTorch version and CUDA result.
- [ ] Commit.

### Task 10: Integration and acceptance

**Files:**
- Modify: `tests/test_conformance.py`
- Create: `tests/test_ranked_pool_integration.py`

**Interfaces:**
- Produces: end-to-end catalogue audit, deck selection, simulation and PPO smoke
  checks.

- [ ] Run all unit tests and property tests.
- [ ] Verify unresolved effects are zero and test references cover 100% of the
  released Ranked pool.
- [ ] Replay available recorded ladder matches and report conformance by covered
  entity set.
- [ ] Run a GPU PPO smoke update with the fixed deck and Meta opponents.
- [ ] If the live Ranked snapshot still has unresolved entities, leave training
  blocked and report the exact blocked count rather than using approximations.
- [ ] Commit final verified state.
