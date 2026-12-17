# Growth-Card Long-Horizon Training

This document records the repeatable training method for decks whose cards gain
Power over several turns, including Bishop, Angela, Sunspot, Strong Guy and
similar scaling cards. The objective is to stop selecting actions from current
printed Power alone.

## Objective

For a decision at state `s`, every legal candidate action `a` should be scored
by its expected effect on the rest of the episode:

- final own total Power;
- final two-lane allocation potential;
- terminal Cube result;
- existing hard legality and safety constraints.

Terminal Cube remains the primary PPO reward. Final Power and allocation are
action-conditioned auxiliary values that improve credit assignment for
multi-turn growth.

## What not to do

- Do not treat current-board Power as the main objective.
- Do not add a hard priority for every growth card.
- Do not let hidden opponent information enter the deployable Actor or ranker.
- Do not let an auxiliary head override legal-action masks or irreversible
  safety rules.
- Do not promote from training loss or a small evaluation.

## Architecture

The shared entity Transformer trunk remains unchanged. Candidate tokens gain
three predictions:

| Head | Target | Purpose |
|---|---|---|
| `candidate_final_power` | final own total Power after the episode | prices growth cards that become strong later |
| `candidate_final_allocation` | final two-lane potential | distinguishes raw Power from useful Power |
| `candidate_terminal_cube` | signed terminal Cube result | aligns candidate ranking with ranked outcome |

The Actor still sees only visible state. The training-only privileged Critic
remains separate.

## Target construction

1. Collect a complete match.
2. For every learner decision in that match, assign the same eventual targets:
   final own Power, final allocation potential and terminal signed Cube.
3. Mask decisions that do not support a target.
4. Train selected actions in the first implementation. Temperature and
   exploration provide alternative-action coverage.
5. If explained variance remains weak, escalate to top-k counterfactual rollout
   labels from cloned training environments.

## Selection at inference

Hard filters run first:

- legal action mask;
- no end-turn while a legal play exists;
- no unsafe placement;
- no location or discard-rule violations.

Within surviving candidates:

```text
score(a) =
    policy_log_prob(a)
    + w_cube * predicted_terminal_cube(a)
    + w_power * log1p(predicted_final_power(a))
    + w_alloc * predicted_final_allocation(a)
```

The ranker only overrides the existing package when the score advantage exceeds
a configured minimum.

## Training plan

### Phase 1: Contract and tests

- Add model-head shape/range tests.
- Add PPO tests proving each long-horizon head changes under its own target.
- Add collector tests proving every decision inherits completed-match targets.
- Add ranker tests proving hard-invalid actions cannot be selected.

### Phase 2: Full-episode targets

- Store final Power, allocation and Cube targets in each rollout.
- Report MAE and explained variance for every new head.
- Preserve schema-v2 checkpoint compatibility; missing heads initialize when a
  new run starts.

### Phase 3: Growth-aware reranker

- Keep the hard-filtered package as the baseline selector.
- Score surviving candidates with long-horizon heads.
- Require a minimum score gain and otherwise fall back to the baseline action.

### Phase 4: Training

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli train-ppo `
  --out runs\curriculum\strong-guy-growth `
  --resume runs\models\strong-guy\best.pt `
  --deck runs\strong-guy.deck.json `
  --deck-strategy runs\strong-guy.strategy.json `
  --catalog-root runs\spectrum-zoo.catalog `
  --opponent-pool snapcomplete-meta `
  --training-opponent greedy-combo `
  --curriculum-stage cube `
  --updates 8 --matches 512 --parallel-envs 16 `
  --epochs 2 --minibatch 128 --lr 5e-7 `
  --eval-every 2 --eval-matches 500 --gate-matches 0 `
  --separate-critic --device cuda
```

### Phase 5: Evaluation

Compare the base deployed package, the growth-aware package and the pure Actor
on paired deterministic panels. Require:

- at least 50% candidate win rate;
- positive mean Cube EV;
- at least three points of paired gain;
- paired 95% CI lower bound above zero;
- no benchmark group regression greater than three points;
- growth diagnostics for Bishop, Angela, Sunspot and Strong Guy activation.

Only a passing candidate may be promoted.

## Executed experiment: 2026-11-27

The first implementation added candidate-conditioned heads for final Power,
final allocation and terminal Cube. Each learner decision received the final
outcome of its completed match. Training resumed from the promoted Strong Guy
checkpoint for eight 512-match updates.

Final head diagnostics:

| Head | MAE | Explained variance |
|---|---:|---:|
| final Power | 28.47 | 0.0005 |
| final allocation | 0.648 | -0.0798 |
| terminal Cube | 1.556 | -0.773 |

The heads did not learn enough signal. On the same 400-match paired panel:

- candidate base package: 68.25% win rate, +0.475 Cube EV;
- candidate growth-aware package: 66.625% win rate, +0.3725 Cube EV;
- growth-aware deduction: -1.625 percentage points.

The experiment was therefore rejected. The checkpoint remains under
`runs/curriculum/strong-guy-growth` but is not promoted.

Conclusion: assigning only the outcome of the actually followed trajectory to
every decision is insufficient. The candidate heads need counterfactual
outcomes for alternative actions. The next escalation is top-k branch rollouts
from cloned training states, with the same safety-filtered candidate set.

## Reproduction checklist

1. Confirm active catalogue and deck training gates.
2. Run focused model, PPO, collector and ranker tests.
3. Run the required live regression suite.
4. Preserve the current champion separately.
5. Start from the champion with low learning rate and long-horizon auxiliary
   coefficient enabled.
6. Inspect explained variance for all three long-horizon heads.
7. Evaluate the reranker on fixed paired seed panels.
8. Promote only after the full statistical gate passes.
