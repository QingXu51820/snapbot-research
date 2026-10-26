# Task Plan: Continuous Ladder MCP Agent

## Goal
Implement the approved local MCP + Agents SDK continuous-ladder system with live card synchronization, structured synergy knowledge, fixed-deck play, and Combo Memory.

## Current Phase
Phase 3: Implementation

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
- [ ] Task 1: Versioned catalogue storage
- [ ] Task 2: Catalogue synchronization
- [ ] Task 3: Ability and synergy index
- [ ] Task 4: Combo Memory
- [ ] Task 5: Live observations and legal actions
- [ ] Task 6: Snapshot-bound execution
- [ ] Task 7: MCP server
- [ ] Task 8: Agents SDK match runner
- [ ] Task 9: Combo trace attribution
- [ ] Task 10: Continuous ladder supervisor
- [ ] Task 11: CLI, documentation, and verification
- [ ] Keep unrelated user changes untouched
- **Status:** in_progress

### Phase 4: Testing & Verification
- [ ] Run focused and full test suites
- [ ] Run simulated continuous-ladder acceptance
- [ ] Document remaining real-client calibration work
- **Status:** pending

### Phase 5: Delivery
- [ ] Review implementation against the approved specification
- [ ] Report usage, verification evidence, and live-client prerequisites
- **Status:** pending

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
