"""Replay a recorded match through the engine and compare the result.

This is the gate for adding cards: a card only counts as done when the engine
reproduces the recorded board of matches that used it. Recorded matches give us
each side's played cards, locations and resolve turns, so the harness forces
those plays instead of relying on the engine's own draws (the opponent's draw
order is not observable from one client).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from snapbot.cards import Registry, default_registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.engine.rules import RuleSpec, new_match
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.types import Action, ActionType, Episode

FILLER = "MistyKnight"


@dataclass
class ConformanceResult:
    match_id: str
    ok: bool
    turns: int
    lane_power_recorded: list[list[int]] = field(default_factory=list)
    lane_power_engine: list[list[int]] = field(default_factory=list)
    winner_recorded: int | None = None
    winner_engine: int | None = None
    mismatches: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "ok": self.ok,
            "turns": self.turns,
            "lane_power_recorded": self.lane_power_recorded,
            "lane_power_engine": self.lane_power_engine,
            "winner_recorded": self.winner_recorded,
            "winner_engine": self.winner_engine,
            "mismatches": self.mismatches,
            "warnings": self.warnings,
        }


def _recorded_plays(episode: Episode) -> list[tuple[int, int, str, int]]:
    plays: list[tuple[int, int, str, int]] = []
    for transition in episode.transitions:
        action = transition.action
        if action.type is not ActionType.PLAY or not action.card_def_id or action.location is None:
            continue
        plays.append((transition.turn, transition.player, str(action.card_def_id), int(action.location)))
    return plays


def _recorded_lane_power(episode: Episode) -> list[list[int]]:
    final = episode.states[-1] if episode.states else None
    powers = [[0, 0, 0], [0, 0, 0]]
    if final is None:
        return powers
    for owner in (0, 1):
        lanes = final.board.get(owner, [])
        for location, lane in enumerate(lanes[:3]):
            powers[owner][location] = int(sum(card.power or 0 for card in lane))
    return powers


def _force_to_hand(state: MatchState, player: int, def_id: str) -> int | None:
    spec = state.registry.try_card(def_id)
    if spec is None:
        return None
    for eid in state.players[player].hand:
        if state.cards[eid].def_id == spec.card_def_id:
            return eid
    for eid in list(state.players[player].deck):
        if state.cards[eid].def_id == spec.card_def_id:
            state.players[player].deck.remove(eid)
            state.cards[eid].zone = "hand"
            state.players[player].hand.append(eid)
            return eid
    eid = state.new_card(spec.card_def_id, player, "hand", created=True)
    state.players[player].hand.append(eid)
    return eid


def replay_episode(
    episode: Episode,
    *,
    registry: Registry | None = None,
    seed: int = 0,
    rules: RuleSpec | None = None,
) -> ConformanceResult:
    registry = registry or default_registry()
    plays = _recorded_plays(episode)
    recorded_power = _recorded_lane_power(episode)
    result = ConformanceResult(
        match_id=episode.match_id,
        ok=False,
        turns=int(episode.reconstruction.get("turns_taken", 0) or 0),
        lane_power_recorded=recorded_power,
        winner_recorded=episode.winner,
    )
    if not plays:
        result.mismatches.append("no recorded plays")
        return result

    local_deck = list(episode.reconstruction.get("local_deck") or [])
    if len(local_deck) != 12:
        local_deck = (local_deck + default_deck(registry))[:12]
    opponent_plays = [def_id for _turn, player, def_id, _loc in plays if player == 1]
    opponent_deck = [registry.card(def_id).card_def_id for def_id in opponent_plays][:12]
    while len(opponent_deck) < 12:
        opponent_deck.append(FILLER)

    recorded_locations = (episode.states[-1].locations if episode.states else []) or []
    known_locations = [
        def_id
        for def_id in recorded_locations[:3]
        if registry.try_location(def_id) is not None
    ]
    state = new_match(
        local_deck,
        opponent_deck,
        seed=seed,
        registry=registry,
        rules=rules,
        location_def_ids=known_locations,
    )
    for def_id in recorded_locations[:3]:
        if registry.try_location(def_id) is None:
            result.warnings.append(f"unknown recorded location {def_id!r}")

    env = SnapEnv(
        MatchConfig(
            deck0=tuple(local_deck),
            deck1=tuple(opponent_deck),
            seed=seed,
            registry=registry,
        )
    )
    env.state = state
    env._episode_steps = 0

    remaining: dict[tuple[int, int], list[tuple[str, int]]] = {}
    for turn, player, def_id, location in plays:
        remaining.setdefault((turn, player), []).append((def_id, location))

    for _ in range(400):
        if state.finished:
            break
        player = env.current_player
        turn = state.turn
        pending = remaining.get((turn, player))
        if pending:
            def_id, location = pending.pop(0)
            eid = _force_to_hand(state, player, def_id)
            if eid is None:
                result.warnings.append(f"unknown card {def_id!r}; skipping play")
                continue
            cost = state.cost_of(eid)
            if cost > state.players[player].energy:
                result.warnings.append(
                    f"turn {turn} player {player}: forced {def_id} with {state.players[player].energy} energy (cost {cost})"
                )
                state.players[player].energy = cost
            if not state.can_play(player, eid, location):
                result.warnings.append(f"turn {turn} player {player}: could not play {def_id} to lane {location}")
                env.step(Action.end_turn())
                continue
            env.step(
                next(
                    action
                    for action in env.legal_actions()
                    if action.type is ActionType.PLAY and action.card_eid == eid and action.location == location
                )
            )
        else:
            env.step(Action.end_turn())

    engine_power = [[state.lane_power(owner, loc) for loc in range(3)] for owner in (0, 1)]
    result.lane_power_engine = engine_power
    result.winner_engine = state.winner
    for owner in (0, 1):
        for location in range(3):
            recorded = recorded_power[owner][location]
            engine = engine_power[owner][location]
            if recorded != engine:
                result.mismatches.append(f"lane {location} player {owner}: recorded {recorded} != engine {engine}")
    if episode.winner != state.winner:
        result.mismatches.append(f"winner: recorded {episode.winner} != engine {state.winner}")
    result.ok = not result.mismatches
    return result


def conformance_report(
    episodes: Iterable[Episode],
    *,
    registry: Registry | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    results = [replay_episode(episode, registry=registry, seed=seed) for episode in episodes]
    total = len(results)
    passed = sum(1 for r in results if r.ok)
    return {
        "matches": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / max(1, total), 4),
        "results": [r.to_json() for r in results],
    }
