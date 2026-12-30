"""Exact counterfactual simulation helpers built on the full match engine."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping

from snapbot.cards import Registry
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.engine.rules import RuleSpec
from snapbot.engine.state import ChoicePrompt, LocationInPlay, MatchState
from snapbot.types import Action, ActionType


def clone_match_state(state: MatchState) -> MatchState:
    """Clone all mutable match state while sharing the immutable registry."""

    return copy.deepcopy(state, {id(state.registry): state.registry})


def _calibrate_observed_stats(
    state: MatchState,
    observed_stats: Mapping[int, Mapping[str, Any]],
) -> None:
    """Restore visible final costs/powers without double-counting statics.

    Observations expose effective values.  Rebuilding deltas as
    ``observed - printed`` bakes auras and dynamic card reductions into
    permanent deltas, which the engine then applies a second time.  Start from
    zero deltas, compute what the engine derives from the visible cards, then
    assign only the residual as the persistent modifier.
    """

    for eid, raw in observed_stats.items():
        card = state.cards.get(eid)
        if card is None or raw.get("cost") is None:
            continue
        card.cost_delta = 0
    state.invalidate_power()
    for eid, raw in observed_stats.items():
        card = state.cards.get(eid)
        target = raw.get("cost")
        if card is None or target is None:
            continue
        computed = state.cost_of(eid)
        card.cost_delta += int(target) - computed

    for eid, raw in observed_stats.items():
        card = state.cards.get(eid)
        if card is None or raw.get("power") is None:
            continue
        card.power_delta = 0
    state.invalidate_power()
    for _ in range(12):
        changed = False
        for eid, raw in observed_stats.items():
            card = state.cards.get(eid)
            target = raw.get("power")
            if card is None or target is None or card.zone == "deck":
                continue
            if card.zone == "board":
                computed = state.card_power(eid)
            else:
                computed = state._spec_of(eid).power + card.power_delta
            residual = int(target) - computed
            if residual:
                card.power_delta += residual
                state.invalidate_power()
                changed = True
        if not changed:
            break
    state.invalidate_power()


def match_state_from_observation(
    observation: Mapping[str, Any],
    registry: Registry,
    *,
    seed: int = 0,
) -> MatchState:
    """Build the engine state available to the local player from an observation.

    Hidden opponent cards are represented by hidden placeholders. Own deck
    order remains hidden and is deterministically permuted from the seed.
    """

    state = MatchState(seed=seed, registry=registry)
    state.turn = max(1, int(observation.get("turn", 1) or 1))
    state.total_turns = max(
        state.turn,
        int(observation.get("total_turns", 6) or 6),
    )
    state.stake_snaps = max(0, int(observation.get("stake", 1) or 1) - 1)
    state.flags["from_observation"] = True
    state.flags["visibility"] = copy.deepcopy(
        dict(observation.get("visibility") or {})
    )
    observed_stats: dict[int, dict[str, int | None]] = {}

    local = state.players[0]
    opponent = state.players[1]
    local.energy = int(observation.get("energy", 0) or 0)
    local.max_energy = int(
        observation.get("max_energy", local.energy) or local.energy
    )
    local.priority = bool(observation.get("priority", False))
    observed_eids: list[int] = []
    for raw in observation.get("hand", ()):
        if isinstance(raw, Mapping) and raw.get("eid") is not None:
            try:
                observed_eids.append(int(raw["eid"]))
            except (TypeError, ValueError):
                pass
    board = observation.get("board") or [[], []]
    for lanes in board[:2]:
        if not isinstance(lanes, list):
            continue
        for lane in lanes:
            if not isinstance(lane, list):
                continue
            for raw in lane:
                if isinstance(raw, Mapping) and raw.get("eid") is not None:
                    try:
                        observed_eids.append(int(raw["eid"]))
                    except (TypeError, ValueError):
                        pass
    state._next_eid = max(observed_eids, default=0) + 1

    def add_from_observation(
        raw: Mapping[str, Any],
        *,
        owner: int,
        zone: str,
        location: int | None = None,
        fallback_eid: int | None = None,
        hidden: bool = False,
    ) -> int:
        def_id = str(raw.get("def_id", ""))
        if hidden or registry.try_card(def_id) is None:
            # Placeholders retain counts without leaking hidden identities.
            placeholder = registry.try_card("Rock")
            if placeholder is not None:
                def_id = placeholder.card_def_id
            elif registry.cards:
                def_id = next(iter(registry.cards.values())).card_def_id
            else:
                raise ValueError("registry has no card definitions")
        eid = int(raw.get("eid", fallback_eid or 0) or 0)
        if eid <= 0 or eid in state.cards:
            eid = state._next_eid
        state._next_eid = max(state._next_eid, eid + 1)
        card = state.new_card(def_id, owner, zone, location=location)
        if eid != card:
            # Re-key to preserve the observation's canonical card identity.
            created = state.cards.pop(card)
            created.eid = eid
            state.cards[eid] = created
            result_eid = eid
        else:
            result_eid = card
        instance = state.cards[result_eid]
        spec = registry.try_card(def_id)
        base_cost = spec.cost if spec is not None else 0
        initial_cost = int(raw.get("initial_cost", base_cost) or base_cost)
        current_cost = (
            int(raw["cost"])
            if raw.get("cost") is not None
            else None
        )
        current_power = (
            int(raw["power"])
            if raw.get("power") is not None
            else None
        )
        if initial_cost != base_cost:
            instance.flags["base_cost_override"] = initial_cost
        instance.revealed = bool(raw.get("revealed", zone != "deck"))
        instance.no_ability = bool(raw.get("ability_removed", False))
        copied_def_id = raw.get("copied_def_id")
        if (
            isinstance(copied_def_id, str)
            and copied_def_id != def_id
            and registry.try_card(copied_def_id) is not None
        ):
            instance.copied_def_id = copied_def_id
        if raw.get("quickdraw") is not None:
            instance.flags["quickdraw_observed"] = bool(
                raw.get("quickdraw")
            )
        instance.turn_resolved = raw.get("turn_resolved")
        instance.slot_index = raw.get("slot_index")
        if raw.get("herald_eid") is not None:
            try:
                instance.flags["herald_eid"] = int(raw["herald_eid"])
            except (TypeError, ValueError):
                pass
        if raw.get("galactus_bonus_power") is not None:
            try:
                instance.flags["galactus_bonus_power"] = int(
                    raw["galactus_bonus_power"]
                )
            except (TypeError, ValueError):
                pass
        instance.latest_resolution_order = int(
            raw.get("resolution_order", 0) or 0
        )
        if location is not None:
            instance.location = location
        observed_stats[result_eid] = {
            "cost": current_cost,
            "power": current_power,
            "zone": zone,
        }
        return result_eid

    deck_ids = [
        str(def_id)
        for def_id in observation.get("deck", ())
        if isinstance(def_id, str) and registry.try_card(def_id) is not None
    ]
    # Deterministic shared permutation across candidates; exact order is
    # unavailable to both the player and live bridge.
    import random

    random.Random(seed).shuffle(deck_ids)
    visible_top = observation.get("own_deck_top")
    if visible_top in deck_ids:
        deck_ids.remove(str(visible_top))
        deck_ids.insert(0, str(visible_top))
    for def_id in deck_ids:
        local.deck.append(
            add_from_observation(
                {"def_id": def_id},
                owner=0,
                zone="deck",
            )
        )

    for owner, lanes in enumerate(board[:2]):
        player = state.players[owner]
        for location in range(3):
            lane = lanes[location] if location < len(lanes) else []
            for index, raw in enumerate(lane):
                if not isinstance(raw, Mapping):
                    continue
                enriched = dict(raw)
                enriched.setdefault("slot_index", index)
                eid = add_from_observation(
                    enriched,
                    owner=owner,
                    zone="board",
                    location=location,
                )
                player.lanes[location].append(eid)
    state._next_resolution_order = max(
        (
            card.latest_resolution_order
            for card in state.cards.values()
            if card.zone == "board"
        ),
        default=0,
    )
    for owner, player in enumerate(state.players):
        staged = sorted(
            (
                state.cards[eid]
                for lane in player.lanes
                for eid in lane
                if not state.cards[eid].revealed
            ),
            key=lambda card: (
                card.latest_resolution_order,
                card.slot_index if card.slot_index is not None else 99,
            ),
        )
        player.plays_in_order = [card.eid for card in staged]
        player.cards_played_this_turn = len(player.plays_in_order)
    # Recreate local hand after board cards used their canonical eids.
    local_hand = [
        raw
        for raw in observation.get("hand", ())
        if isinstance(raw, Mapping)
    ]
    for index, raw in enumerate(local_hand):
        enriched = dict(raw)
        enriched.setdefault("eid", index + 1)
        local.hand.append(
            add_from_observation(enriched, owner=0, zone="hand")
        )

    opponent_hand_count = max(
        0,
        int(observation.get("opponent_hand_count", 0) or 0),
    )
    for _ in range(opponent_hand_count):
        opponent.hand.append(
            add_from_observation(
                {"def_id": "Rock"},
                owner=1,
                zone="hand",
                hidden=True,
            )
        )
    opponent_deck_count = max(
        0,
        int(observation.get("opponent_deck_count", 0) or 0),
    )
    for _ in range(opponent_deck_count):
        opponent.deck.append(
            add_from_observation(
                {"def_id": "Rock"},
                owner=1,
                zone="deck",
                hidden=True,
            )
        )
    if opponent_hand_count or opponent_deck_count:
        state.flags["hidden_information"] = True

    for raw in observation.get("locations", ()):
        if not isinstance(raw, Mapping):
            continue
        def_id = str(raw.get("def_id", "Ruins") or "Ruins")
        if registry.try_location(def_id) is None:
            def_id = "Ruins"
        state.locations.append(
            LocationInPlay(
                def_id=def_id,
                revealed=bool(raw.get("revealed", True)),
                revealed_turn=raw.get("revealed_turn"),
            )
        )

    pending = observation.get("pending_choice")
    if isinstance(pending, Mapping):
        observed_player = int(observation.get("player", 0) or 0)
        owner = int(pending.get("player", observed_player) or 0)
        state.pending_choices.append(
            ChoicePrompt(
                player=0 if owner == observed_player else 1,
                op=str(pending.get("op", "")),
                candidates=tuple(
                    int(eid) for eid in pending.get("candidates", ())
                ),
                prompt=str(pending.get("prompt", "")),
                allow_skip=bool(pending.get("allow_skip", False)),
                location=(
                    int(pending["location"])
                    if pending.get("location") is not None
                    else None
                ),
                params=copy.deepcopy(dict(pending.get("params") or {})),
            )
        )

    observed_player = int(observation.get("player", 0) or 0)
    for raw_event in observation.get("history", ()):
        if not isinstance(raw_event, Mapping):
            continue
        event = copy.deepcopy(dict(raw_event))
        owner = event.get("player", event.get("owner"))
        if owner in {0, 1}:
            event["player"] = 0 if int(owner) == observed_player else 1
        state.log.append(event)
        if (
            event.get("event") == "play"
            and int(event.get("turn", state.turn) or state.turn) == state.turn
        ):
            owner = event.get("player")
            try:
                eid = int(event.get("eid"))
            except (TypeError, ValueError):
                continue
            if owner in {0, 1} and eid in state.cards:
                state.players[int(owner)].plays_in_order.append(eid)
                state.players[int(owner)].cards_played_this_turn += 1
                location = event.get("location", event.get("to"))
                if location is not None and 0 <= int(location) < 3:
                    state.players[int(owner)].plays_by_location[
                        int(location)
                    ].append(eid)

    _calibrate_observed_stats(state, observed_stats)
    return state


@dataclass
class SimulationResult:
    state: MatchState
    action: Action
    error: str | None = None
    pending_choice: bool = False

    @property
    def completed(self) -> bool:
        return self.error is None and not self.pending_choice


def _env_for_state(state: MatchState) -> SnapEnv:
    config = MatchConfig(
        deck0=(),
        deck1=(),
        seed=state.seed,
        rules=RuleSpec(),
        registry=state.registry,
    )
    env = SnapEnv(config)
    env.state = state
    env._episode_steps = 0
    return env


def simulate_action(
    state: MatchState,
    action: Action,
    *,
    resolve_to_end_of_turn: bool = True,
) -> SimulationResult:
    """Execute one action and resolve the complete end-of-turn pipeline."""

    simulated = clone_match_state(state)
    env = _env_for_state(simulated)
    try:
        env.step(action, known_legal=[action])
        if (
            resolve_to_end_of_turn
            and action.type
            not in {
                ActionType.SNAP,
                ActionType.RETREAT,
            }
            and not simulated.finished
            and not simulated.pending_choices
        ):
            # The simulated line is: candidate action, then both sides pass.
            for _ in range(2):
                if (
                    simulated.finished
                    or simulated.pending_choices
                    or all(player.done for player in simulated.players)
                ):
                    break
                actor = env.current_player
                simulated.flags["to_act"] = actor
                env.step(
                    Action.end_turn(),
                    known_legal=[Action.end_turn()],
                )
    except Exception as exc:  # pragma: no cover - surfaced as a feature
        return SimulationResult(
            state=simulated,
            action=action,
            error=f"{type(exc).__name__}: {exc}",
            pending_choice=bool(simulated.pending_choices),
        )
    return SimulationResult(
        state=simulated,
        action=action,
        pending_choice=bool(simulated.pending_choices),
    )


def project_pass_to_game_end(
    state: MatchState,
    *,
    max_turns: int = 12,
) -> MatchState:
    """Project the visible state to match end when both sides stop playing.

    This is an explicit passive terminal branch, not a prediction of optimal
    future play.  It lets counterfactual features distinguish temporary
    end-of-turn board state from the terminal Cube result while preserving
    all real engine end-turn, location and game-end rules.
    """

    projected = clone_match_state(state)
    turns = 0
    while (
        not projected.finished
        and not projected.pending_choices
        and turns < max_turns
    ):
        env = _env_for_state(projected)
        actor = env.current_player
        if actor < 0:
            break
        projected.flags["to_act"] = actor
        before = (projected.turn, actor, projected.players[0].done, projected.players[1].done)
        env.step(Action.end_turn(), known_legal=[Action.end_turn()])
        after = (projected.turn, projected.players[0].done, projected.players[1].done)
        turns += 1
        if before[:2] == (projected.turn, actor) and after[0] == before[0] and all(after[1:]):
            break
    return projected


def _board_cards_by_owner(state: MatchState) -> tuple[dict[int, Any], dict[int, Any]]:
    own: dict[int, Any] = {}
    opponent: dict[int, Any] = {}
    for owner, player in enumerate(state.players):
        target = own if owner == 0 else opponent
        for lane in player.lanes:
            for eid in lane:
                target[eid] = state.cards[eid]
    return own, opponent


def projected_lane_outcome(state: MatchState) -> tuple[int, int, int, list[int]]:
    """Return local projected lanes won, tied, lost and signed margins."""

    wins = ties = losses = 0
    margins: list[int] = []
    for location in range(3):
        own = state.lane_power(0, location)
        enemy = state.lane_power(1, location)
        margin = own - enemy
        margins.append(margin)
        if margin > 0:
            wins += 1
        elif margin < 0:
            losses += 1
        else:
            ties += 1
    return wins, ties, losses, margins


def outcome_feature_vector(
    initial: MatchState,
    result: SimulationResult,
    *,
    baseline: SimulationResult | None = None,
) -> list[float]:
    """Describe the exact post-action state relative to the visible baseline."""

    state = result.state
    before_own, before_opp = _board_cards_by_owner(initial)
    after_own, after_opp = _board_cards_by_owner(state)
    baseline_state = baseline.state if baseline is not None else initial
    baseline_own, baseline_opp = _board_cards_by_owner(baseline_state)

    def lane_power(target: MatchState, owner: int, location: int) -> float:
        return float(target.lane_power(owner, location))

    own_total = sum(lane_power(state, 0, location) for location in range(3))
    enemy_total = sum(lane_power(state, 1, location) for location in range(3))
    baseline_own_total = sum(
        lane_power(baseline_state, 0, location) for location in range(3)
    )
    baseline_enemy_total = sum(
        lane_power(baseline_state, 1, location) for location in range(3)
    )
    wins, ties, losses, margins = projected_lane_outcome(state)
    _, _, _, baseline_margins = projected_lane_outcome(baseline_state)

    candidate_eid = result.action.card_eid
    candidate_in_play = float(candidate_eid in after_own)
    candidate_power = 0.0
    if candidate_eid in after_own:
        candidate_power = float(state.card_power(candidate_eid))
    elif candidate_eid in after_opp:
        candidate_power = float(state.card_power(candidate_eid))

    finished = float(state.finished)
    projected_win = float(wins >= 2)
    projected_tie = float(wins == 1 and ties >= 1)
    projected_loss = float(
        wins < 2 and losses >= 2
    )
    signed_cube = 0.0
    if state.finished and state.winner is not None:
        cubes = float(state.cubes)
        signed_cube = cubes if state.winner == 0 else -cubes
    elif result.action.type is ActionType.RETREAT:
        signed_cube = -float(state.current_stake())

    own_cards = dict(after_own)
    own_cards.update(
        {eid: state.cards[eid] for eid in state.players[0].hand}
    )
    galactus_cards = [
        card
        for card in own_cards.values()
        if card.def_id == "GalactusFirstSteps"
    ]
    herald_cards = []
    for card in galactus_cards:
        herald_eid = card.flags.get("herald_eid")
        if herald_eid is None:
            continue
        herald = after_own.get(int(herald_eid))
        if herald is not None and herald.location is not None:
            herald_cards.append(herald)
    herald_active = float(bool(herald_cards))
    herald_lane_won = float(
        any(
            herald.location is not None
            and state.lane_winner(int(herald.location)) == 0
            for herald in herald_cards
        )
    )
    future_ticks = (
        0
        if state.finished
        else max(0, state.total_turns - state.turn + 1)
    )
    current_galactus_bonus = max(
        (
            float(card.flags.get("galactus_bonus_power", 0) or 0)
            for card in galactus_cards
        ),
        default=0.0,
    )
    projected_galactus_bonus = current_galactus_bonus + (
        2.0 * future_ticks if herald_lane_won else 0.0
    )
    terminal = project_pass_to_game_end(state)
    terminal_finished = float(terminal.finished)
    terminal_won = float(
        terminal.finished and terminal.winner == 0
    )
    terminal_tie = float(
        terminal.finished and terminal.winner is None
    )
    terminal_lost = float(
        terminal.finished and terminal.winner == 1
    )
    terminal_signed_cube = 0.0
    if terminal.finished and terminal.winner is not None:
        terminal_signed_cube = float(terminal.cubes) * (
            1.0 if terminal.winner == 0 else -1.0
        )
    terminal_own_total = sum(
        terminal.lane_power(0, location)
        for location in range(3)
    )
    terminal_opp_total = sum(
        terminal.lane_power(1, location)
        for location in range(3)
    )
    terminal_lane_wins = terminal.locations_won(0)

    return [
        float(result.completed),
        float(result.error is not None),
        finished,
        float(state.finished and state.winner == 0),
        signed_cube / 8.0,
        projected_win,
        projected_tie,
        projected_loss,
        float(state.current_stake()) / 8.0,
        float(state.turn) / 7.0,
        float(state.players[0].energy) / 10.0,
        float(initial.players[0].energy - state.players[0].energy) / 10.0,
        float(len(state.players[0].hand)) / 7.0,
        float(len(initial.players[0].hand) - len(state.players[0].hand)) / 7.0,
        float(len(state.players[0].deck)) / 12.0,
        float(len(initial.players[0].deck) - len(state.players[0].deck)) / 12.0,
        lane_power(state, 0, 0) / 20.0,
        lane_power(state, 0, 1) / 20.0,
        lane_power(state, 0, 2) / 20.0,
        lane_power(state, 1, 0) / 20.0,
        lane_power(state, 1, 1) / 20.0,
        lane_power(state, 1, 2) / 20.0,
        own_total / 60.0,
        enemy_total / 60.0,
        (own_total - baseline_own_total) / 20.0,
        (enemy_total - baseline_enemy_total) / 20.0,
        float(wins) / 3.0,
        (margins[0] - baseline_margins[0]) / 20.0,
        (margins[1] - baseline_margins[1]) / 20.0,
        (margins[2] - baseline_margins[2]) / 20.0,
        len(set(after_own) - set(before_own)) / 4.0,
        len(set(before_own) - set(after_own)) / 4.0,
        sum(
            1
            for eid in set(after_own) & set(before_own)
            if state.cards[eid].location != initial.cards[eid].location
        )
        / 4.0,
        len(set(after_opp) - set(before_opp)) / 4.0,
        len(set(before_opp) - set(after_opp)) / 4.0,
        sum(1 for card in after_opp.values() if card.no_ability) / 4.0,
        len(set(after_own) - set(baseline_own)) / 4.0,
        len(state.pending_choices) / 4.0,
        float(state.players[0].snaps) / 2.0,
        candidate_in_play,
        candidate_power / 20.0,
        float(len(after_own)) / 12.0,
        float(len(after_opp)) / 12.0,
        sum(1 for location in state.locations if location.revealed) / 3.0,
        float(state.retreat_player == 0),
        float(bool(initial.flags.get("hidden_information"))),
        herald_active,
        herald_lane_won,
        projected_galactus_bonus / 12.0,
        float(bool(herald_cards) and herald_cards[0].zone == "board"),
        terminal_finished,
        terminal_won,
        terminal_tie,
        terminal_lost,
        terminal_signed_cube / 8.0,
        terminal_own_total / 120.0,
        terminal_opp_total / 120.0,
        float(terminal_lane_wins) / 3.0,
        float(terminal_own_total - terminal_opp_total) / 120.0,
        float(terminal.turn) / 12.0,
    ]


FULL_SIMULATION_FEATURE_NAMES = (
    "sim_completed",
    "sim_error",
    "sim_finished",
    "sim_won",
    "sim_signed_cube",
    "sim_projected_win",
    "sim_projected_tie",
    "sim_projected_loss",
    "sim_stake",
    "sim_turn",
    "sim_energy",
    "sim_energy_delta",
    "sim_hand_count",
    "sim_hand_count_delta",
    "sim_deck_count",
    "sim_deck_count_delta",
    "sim_own_lane0_power",
    "sim_own_lane1_power",
    "sim_own_lane2_power",
    "sim_opp_lane0_power",
    "sim_opp_lane1_power",
    "sim_opp_lane2_power",
    "sim_own_total_power",
    "sim_opp_total_power",
    "sim_own_total_power_delta",
    "sim_opp_total_power_delta",
    "sim_winning_lanes",
    "sim_lane0_margin_delta",
    "sim_lane1_margin_delta",
    "sim_lane2_margin_delta",
    "sim_added_own",
    "sim_destroyed_own",
    "sim_moved_own",
    "sim_added_opp",
    "sim_destroyed_opp",
    "sim_silenced_opp",
    "sim_added_own_vs_baseline",
    "sim_pending_choices",
    "sim_snaps",
    "sim_candidate_in_play",
    "sim_candidate_power",
    "sim_own_board_count",
    "sim_opp_board_count",
    "sim_revealed_locations",
    "sim_retreated",
    "sim_hidden_information",
    "sim_galactus_herald_active",
    "sim_galactus_herald_lane_won",
    "sim_galactus_projected_total_bonus",
    "sim_galactus_herald_survives",
    "sim_terminal_reached",
    "sim_terminal_won",
    "sim_terminal_tie",
    "sim_terminal_lost",
    "sim_terminal_signed_cube",
    "sim_terminal_own_total_power",
    "sim_terminal_opp_total_power",
    "sim_terminal_lane_wins",
    "sim_terminal_power_margin",
    "sim_terminal_turn",
    "sim_projected_win_variance",
    "sim_terminal_won_variance",
    "sim_terminal_cube_variance",
    "sim_own_power_delta_variance",
)
FULL_SIMULATION_PER_SCENARIO_FEATURES = len(
    FULL_SIMULATION_FEATURE_NAMES
) - 4
FULL_SIMULATION_FEATURES = len(FULL_SIMULATION_FEATURE_NAMES)


def simulate_action_outcomes(
    observation: Mapping[str, Any],
    actions: list[Action],
    registry: Registry,
    *,
    seed: int = 0,
) -> list[list[float]]:
    base = match_state_from_observation(
        observation,
        registry,
        seed=seed,
    )
    baseline = simulate_action(base, Action.end_turn())
    return [
        outcome_feature_vector(
            base,
            simulate_action(base, action),
            baseline=baseline,
        )
        for action in actions
    ]
