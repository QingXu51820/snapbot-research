# Active Task Plan: Full Released Ranked Card Pool

## Goal
Replace the partial catalogue with a SnapComplete-backed release-gated Ranked
pool, compile and execute every released Ranked object, then train the fixed
weekly Infinite 250+ deck with cube-reward PPO.

## Current Phase
Phase 3: Implementation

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
- [x] Structural parsing for all 831 Ranked object texts
- [ ] Full-pool effect compiler; 626 effects remain unresolved
- [x] Fixed-deck Meta opponent pool
- [x] Dynamic candidate padding, CUDA auto-selection and cube-reward path
- **Status:** in_progress

### Phase 4: Testing & Verification
- [ ] 100% released Ranked compile/test coverage
- [ ] Replay and GPU training smoke gates
- [ ] Full regression suite
- **Status:** pending

### Phase 5: Delivery
- [ ] Report verified coverage and any remaining data blockers
- **Status:** pending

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
