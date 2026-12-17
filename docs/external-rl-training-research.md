# External Card-Game RL Training Research

## Implementation Status

The five P0 changes from this report were implemented on 2026-12-08:

- cube-objective validation for full-action and Snap/retreat PPO;
- explicit 30/30/40 self/history/calibrated opponent categories with PFSP used
  only inside a category;
- per-opponent-class training metrics;
- a fixed validation seed plus three promotion seeds at the final gate;
- evidence-versus-smoke training budgets;
- BC disabled by default and retained only as an explicit bootstrap option.

## Conclusion

The project's main weakness is not the entity-transformer policy or the
existence of PPO. It is the learning contract around the policy:

1. Recent Snap/retreat experiments do not optimize the final cube outcome.
2. The effective opponent mix is dominated by the current model and its own
   snapshots.
3. Training win rate and fixed evaluation tell different stories.
4. Four-update runs are too small to distinguish learning from noise.
5. The action-conditioned long-horizon value heads are not accurate enough to
   drive reranking or search.

The right sequence is:

```text
correct terminal objective
  -> explicit calibrated opponent mix
  -> scale the rollout
  -> independent holdout evaluation
  -> model-size ablation
  -> limited search only after value calibration
```

## Evidence Reviewed

The attached research document was used to select repositories. Its claims
were then checked against the official repositories, source files and paper.

| Project | Primary source | Reviewed revision |
| --- | --- | --- |
| AutoTavern | [GitHub repository](https://github.com/MCG-NJU/AutoTavern), [paper](https://arxiv.org/abs/2610.33845) | `1c2086a997afde46d68c6c5992cab194ddcfce88` |
| MageZero | [GitHub repository](https://github.com/WillWroble/MageZero) | `fb6ee21da77d73fe460984a23aa65c88f60a9841` |
| Galatea-Core | [GitHub repository](https://github.com/Noctfom/Galate-Core) | `66b5fdf8c9c6972380ebbd3d2a84c6818046b219` |

AutoTavern's official repository releases TavernGym and TavernBench, but its
README states that TavernAgent weights and training code are not included. The
training recipe below therefore comes from the paper and the released
environment, not from an unavailable official training implementation.

## Current Project Audit

### 1. Snap/retreat PPO currently has no direct cube objective

The recent Strong Guy checkpoints store a curriculum configuration equivalent
to:

```json
{
  "stage": "power",
  "power_weight": 0.5,
  "allocation_weight": 1.0,
  "cube_weight": 0.0
}
```

This configuration appears in the checkpoints behind
`bc-low-weight-u4`, `no-snap-selfplay-il2000-u8`, and
`snap-retreat-u96-best`. The policy is therefore receiving no terminal cube
advantage even in runs labelled Snap/retreat PPO.

The auxiliary terminal-cube head still receives a regression target, but that
does not give the sampled Snap/retreat action a cube-based policy advantage.
It is especially unsuitable as the sole learning signal for actions whose
entire purpose is changing stake and loss size.

The auxiliary heads are also not accurate enough to compensate:

| Metric | Recent value |
| --- | ---: |
| Post-play Power EV | about `0.19-0.39` |
| Post-play allocation EV | about `0.21-0.24` |
| Candidate final allocation EV | about `0.04-0.05` |
| Candidate terminal cube EV | about `-0.02-0.06` |
| Candidate terminal cube MAE | about `1.45-1.54` cubes |

The post-play heads have useful signal. The long-horizon cube head does not.

**Required change:** a full-action or Snap/retreat PPO stage must run with
`curriculum-stage cube` and `cube_weight=1.0`. Power and allocation may remain
small auxiliary terms, but they cannot replace the terminal cube objective.

### 2. The league is closer to current-policy self-play than the label suggests

Before the 2026-12-08 repair, `snapbot/ml/league.py` applied PFSP multipliers
to history and scripted opponents, but left the `latest` policy at its raw
weight of `0.5`. With the observed PFSP values, the effective mix was
approximately:

| Class | Effective share |
| --- | ---: |
| Current policy (`latest`) | about `68%` |
| Historical snapshots | about `23%` |
| Scripted greedy/random | about `9%` |

The former nominal `scripted_weight=0.2` did not produce a 20% scripted share
because it was multiplied by a PFSP factor of roughly `0.05-0.13`. The result
was a league dominated by the current policy and its recent copies.

This explains why recent runs can report training win rates around `64-80%`
while fixed greedy evaluation remains around `49-51%`. The aggregate training
win rate is not a stable measure of policy strength because it averages
different opponent classes with changing difficulty.

### 3. Evaluation is deterministic but not independent enough

During-run evaluation uses the same configured seed and the same generated
matches at every evaluation point. The paired promotion gate is
statistically sound within that panel, but it does not measure performance on
unseen seeds or unseen encounter mixes.

AutoTavern separates training libraries from exam libraries and re-checks each
delivered version on unseen seeds. Galatea-Core uses explicit fixed benchmark
schedules and logs separate RuleBot, historical, self-play and external-bot
results.

The project should use three evaluation tiers:

1. Fast validation: fixed seeds and decks for update-to-update comparability.
2. Promotion validation: at least three preselected unseen seeds with 800
   matches each.
3. Final holdout: seeds and opponent/deck combinations never used for
   checkpoint selection.

### 4. Recent experiment units are too small

`bc-low-weight-u4` contains about `630k` learner decisions over 92 cumulative
updates; the final branch itself was four updates. A four-update branch at 512
matches per update contains roughly `28k` decisions.

AutoTavern reports about `1.05M` decisions per PPO iteration and about `310M`
decisions per 300-iteration stage. The games and models differ, so these
numbers are not a direct compute requirement. They do establish the scale
problem: a four-update branch is a smoke test, not evidence that a training
idea works or fails.

The existing 92-update run is useful evidence, but its plateau occurred under
the wrong cube objective and a self-play-heavy opponent mix. More updates under
the same contract will not repair that.

### 5. DAgger has reached its useful ceiling for this deck

The Strong Guy experiment summary already records:

- 2,000 live matches and 27,086 samples;
- 20-epoch IL overfit and a pure-model regression;
- no gain from disagreement weighting;
- no gain from another result-driven single update;
- final package remains below the promotion gate.

More expert-labelled DAgger data is therefore not the next intervention. BC is
useful for bootstrapping and retaining basic competence. Improvement after that
must come from a correct environment objective and an opponent distribution
that exposes weaknesses.

### 6. What is already aligned and should not be rewritten

- Observations are player-visible and follow the live/engine state contract.
- Actions are masked and canonical.
- The actor is an entity/candidate transformer rather than a privileged
  flattened state model.
- There is a separate training-only privileged critic.
- PPO uses GAE and terminal cube return when cube weight is enabled.
- Promotion already uses paired comparisons, bootstrap intervals and cube EV.
- The engine and catalogue have explicit training gates.

These are the right foundations. The project does not need a wholesale rewrite.

## What To Absorb From Each Project

### AutoTavern: the strongest transferable lesson is calibrated opponents

Primary details from the paper:

- terminal placement utility is the main external reward;
- the policy has value and auxiliary placement heads;
- training uses PPO with about one million decisions per iteration;
- final-stage settings are minibatch `8192`, one epoch, learning rate
  `6e-6 -> 5e-6`, clip `0.2`, target KL `0.05`, gamma `1.0`, GAE lambda
  `0.995`, gradient clip `1.0`, and entropy/value/auxiliary coefficients
  `0.002 / 0.5 / 0.1`;
- later stages start from the prior stage with a KL anchor for the first 100
  iterations;
- seven opponent seats are drawn from libraries calibrated to the opponents
  seen in live games instead of ordinary self-play;
- exam libraries are never used for training;
- each release is re-checked on unseen seeds.

The calibrated-opponent ablation is the most valuable result:

| Opponent library | Main exam first place | Harder exam first place |
| --- | ---: | ---: |
| Uncalibrated | `20.9%` | `10.3%` |
| Reality-calibrated | `27.2%` | `13.5%` |

Source:
[paper, Section 6](https://arxiv.org/abs/2610.33845),
[TavernGym interface](https://github.com/MCG-NJU/AutoTavern/blob/1c2086a997afde46d68c6c5992cab194ddcfce88/docs/TAVERNGYM.md).

For MARVEL SNAP, the analogue is not to copy the eight-seat library format. The
analogue is to sample opponent deck/policy combinations by the distribution
actually encountered, and to use held-out combinations for evaluation.

### MageZero: useful search targets, but not the first intervention

MageZero is deck-local AlphaZero-style training. It converts each state into a
typed entity graph, scores action nodes directly, and trains policy heads to
match normalized MCTS visit counts while training value heads on game outcomes.
It also blends intermediate root values with the next value target using a
discount factor.

Relevant implementation sources:

- [model and action-node heads](https://github.com/WillWroble/MageZero/blob/fb6ee21da77d73fe460984a23aa65c88f60a9841/src/magezero/model.py);
- [training loop](https://github.com/WillWroble/MageZero/blob/fb6ee21da77d73fe460984a23aa65c88f60a9841/src/magezero/train.py);
- [curriculum schedule](https://github.com/WillWroble/MageZero/blob/fb6ee21da77d73fe460984a23aa65c88f60a9841/configs/curriculum.yml).

The transferable ideas are:

- use search visit distributions as a richer policy target than one sampled
  action;
- use intermediate value targets for multi-turn credit assignment;
- keep separate policy heads for qualitatively different decisions.

These should wait. MCTS against a deterministic offline copy would leak hidden
draw and opponent information unless the search state is determinized or
belief-conditioned. It is also expensive, and the current candidate cube value
has near-zero EV. Search would amplify an unreliable value estimate.

### Galatea-Core: explicit league quotas and diagnostics

Galatea-Core's default league uses absolute weights rather than multiplying
every class by PFSP and leaving self-play unmodified:

```text
rule 15% / historical 25% / self 60%
```

When an external bot opponent is enabled, it replaces the RuleBot share. The
trainer logs RuleBot, historical-AI and self-play win rates separately.

Source:
[league defaults](https://github.com/Noctfom/Galate-Core/blob/66b5fdf8c9c6972380ebbd3d2a84c6818046b219/training_validation.py),
[training audit](https://github.com/Noctfom/Galate-Core/blob/66b5fdf8c9c6972380ebbd3d2a84c6818046b219/ppo_control.py).

Galatea's training analysis also shows why aggregate win rate is unsafe:
RuleBot win rate reached about `85%`, historical opponents about `63%`, while
self-play stayed near `48%`. Each number had a different meaning.

Source:
[training analysis](https://github.com/Noctfom/Galate-Core/blob/66b5fdf8c9c6972380ebbd3d2a84c6818046b219/docs/training_analysis_v4_initial_en.md).

Galatea also uses auxiliary public-event, resource, turn-end and terminal
targets while keeping the external reward outcome-based. That is directionally
consistent with the project's existing post-play heads. It does not justify
using weakly calibrated auxiliary predictions as the main policy objective.

## Comparison

| Dimension | Current MARVEL SNAP | AutoTavern | MageZero | Galatea-Core | Decision |
| --- | --- | --- | --- | --- | --- |
| Main objective | curriculum-dependent; recent Snap PPO has cube weight 0 | terminal placement | search value + outcome | outcome PPO + auxiliary targets | Make terminal cube primary for full-action stages |
| Opponent mix | latest/current dominates after PFSP | live-calibrated libraries, no ordinary self-play | deck-local MCTS/model opponents | explicit rule/history/self quotas | Use explicit absolute quotas and calibrated decks |
| Training scale | about 7k decisions/update; frequent 1-4 update branches | about 1M decisions/iteration | about 20k MCTS games per deck is its stated practical scale | tens of thousands of rollout rows per iteration | Treat short branches as smoke only |
| Model size | 1.23M, `d=128`, 4 layers | 18M, `d=384`, 8 layers | `d=256` typed graph model | configurable larger Transformer | Run a controlled size ablation after objective repair |
| Action representation | masked hand/lane/special candidates | masked 245-action pointer head | action is a typed graph node | masked action candidates with action semantics | Current design is acceptable |
| Rich card representation | identity + profile/effect-derived features | identity + static features + rule text | typed graph/open vocabulary | exact card identity + compiled Lua semantics | Add rule-semantic embedding later, especially for generalist |
| Evaluation | fixed validation seed; paired promotion panel | train libraries separate from exams; unseen seeds | fixed opponent round-robin | fixed benchmark schedules; separate opponent classes | Add multi-seed holdout and metric slices |
| Diagnostics | gradients, KL, clip fraction, entropy, EV/MAE | large-scale grouped evaluation | policy/value loss and confusion | KL/clip quantiles, effective epochs, grouped outcomes | Add opponent-class and effective-update diagnostics |
| Search | candidate value heads only | no MCTS in reported PPO recipe | central MCTS method | no MCTS requirement | Search is optional and later |

## Ranked Integration Plan

### P0: repair the learning contract

#### 1. Make terminal cube return authoritative

- Train full-action and Snap/retreat stages as `curriculum-stage cube`.
- Reject a Snap/retreat training run whose `cube_weight` is zero.
- Keep post-play Power/allocation losses only as auxiliary regularization.
- Do not use candidate final cube to rerank actions until its held-out EV is
  materially positive.

#### 2. Replace implicit PFSP with explicit opponent quotas

Define three buckets per rollout:

```text
calibrated fixed opponents
accepted historical checkpoints
current self-play
```

A practical first mix is `40% / 30% / 30%`. PFSP can choose within each bucket,
but it must not silently shrink the fixed-opponent share away.

The calibrated bucket should include:

- SnapComplete meta decks;
- the fixed deck pool and per-deck strategy assets;
- strong scripted or package agents that represent known failure cases;
- live-observed opponent deck frequencies when the recorder has enough labels.

Never use evaluation decks or evaluation seeds in this bucket.

#### 3. Split validation from holdout

- Update-to-update score: one fixed validation schedule.
- Checkpoint gate: at least three unseen seeds, 800 matches each.
- Final report: separate win rate, cube EV, loss severity, retreat rate and
  average turns for every opponent class.
- Preserve the same seeds across candidates for paired comparisons.

#### 4. Stop treating tiny branches as experiments

Use a 1-4 update branch only to check crashes, illegal actions and budget.
Before accepting or rejecting a learning idea, require:

- a prespecified minimum number of learner decisions;
- at least three training seeds at the reduced budget;
- a fixed evaluation schedule;
- no changes to reward, opponent mix and architecture in the same branch.

A practical first full experiment is 20-40 updates at a larger matches-per-
update value, rather than 4 updates at the current default.

#### 5. Retire further same-policy DAgger accumulation

Keep the existing BC data for bootstrap and regression protection. Direct the
next compute budget to cube-objective PPO against the corrected opponent mix.

### P1: improve capacity and optimizer stability

#### 1. Run one model-size ablation

Current checkpoint: `1.23M` parameters, `d=128`, 4 layers.

Candidate: approximately `6-8M` parameters, `d=256`, 6 layers, with batch size
chosen from measured GPU memory.

AutoTavern's early same-data comparison favored its largest size, but this does
not prove `18M` is optimal for MARVEL SNAP. Test one step up after P0.

#### 2. Stabilize PPO with larger batches only after the reward is correct

The external systems use much larger update batches and fewer epochs. A
reasonable local sweep is:

- minibatch `256` or `512`;
- one or two epochs;
- target KL around `0.02-0.03`;
- GAE lambda around `0.98-0.995`;
- fixed learning rate first, then a small decay only if KL repeatedly stops.

Do not copy AutoTavern's `8192` minibatch or Galatea's learning rate directly;
the action spaces and rollout sizes differ.

#### 3. Add grouped metrics

Record at minimum:

- win rate, cube EV and average loss cubes by opponent class;
- self-play, historical, scripted and calibrated-metadata rates separately;
- effective epochs, optimizer updates, KL quantiles and clip-fraction
  quantiles;
- action frequency for play/location/snap/retreat;
- value EV/MAE by decision type and turn bucket.

An aggregate `train_win_rate` must not be used as the primary learning signal.

#### 4. Gate auxiliary reranking

Enable projected Power, projected allocation, growth-aware reranking or search
only when held-out action-conditioned EV passes a prespecified threshold. The
current final cube head does not pass such a gate.

### P2: rule semantics and limited search

#### 1. Add rule-semantic features for generalization

AutoTavern uses rule-text embeddings; Galatea uses compiled code semantics.
The current project has strong DSL-derived `StrategyProfiles`. A later
generalist improvement is to embed the compiled rule AST or rule text and
concatenate it with the identity/profile embedding.

This is more valuable for new cards and arbitrary decks than for the fixed
Strong Guy deck, so it follows the outcome and opponent repairs.

#### 2. Test MCTS only as a critical-decision sidecar

After the value head is calibrated, test shallow search only for:

- Snap;
- retreat;
- final-turn lane allocation;
- one or two long-horizon combo decisions.

Use determinized states or belief sampling for hidden cards. Never let a cloned
state expose opponent hand/deck order that the policy cannot observe. Measure
placement/cube gain per wall-clock second and reject search if the gain does not
survive unseen seeds.

## Recommended First Controlled Experiment

Change only one axis from the current package:

```text
checkpoint: latest allocation-passing Strong Guy checkpoint
stage: cube
cube_weight: 1.0
power/allocation: auxiliary only
opponents: explicit calibrated/history/self quota
evaluation: fixed validation plus three unseen promotion seeds
updates: enough for at least 100k learner decisions
model: unchanged
BC coefficient: low or zero after bootstrap
```

Expected positive signals:

- Snap frequency becomes selective rather than near-universal;
- retreat rate tracks stake and loss severity;
- cube EV improves without relying on more self-play opponents;
- fixed and unseen-seed evaluations move in the same direction;
- candidate terminal-cube EV rises above zero before it is used for decisions.

If those signals do not appear, inspect reward accounting, opponent mix and
value calibration before increasing model size or adding MCTS.

## Local Evidence

- `snapbot/ml/ppo.py`
- `snapbot/ml/league.py`
- `snapbot/ml/curriculum.py`
- `snapbot/ml/model.py`
- `snapbot/ml/evaluate.py`
- `snapbot/ml/promotion.py`
- `runs/strong-guy-hard-location-dagger/EXPERIMENT_SUMMARY_ZH.md`
- `runs/strong-guy-hard-location-dagger/bc-low-weight-u4/metrics.json`
- `runs/strong-guy-hard-location-dagger/snap-retreat-u96-best/metrics.json`
- `runs/strong-guy-learned-v20-hard-locations/metrics.json`
