"""Behavior diagnostics for the Strong Guy deck."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from snapbot.cards import default_registry


SETUP_CARDS = {
    "Sunspot",
    "AmericaChavez",
    "Iceman",
    "SquirrelGirl",
    "AntMan",
    "Blade",
}
HIGH_VALUE_CARDS = {
    "StrongGuy",
    "KaZar",
    "BlueMarvel",
    "Bishop",
    "Angela",
}
REVEAL_CARDS = {
    "Blade",
    "SwordMaster",
    "SquirrelGirl",
    "AmericaChavez",
    "Iceman",
}
ONGOING_CARDS = {
    "AntMan",
    "StrongGuy",
    "KaZar",
    "BlueMarvel",
}

_REVEAL_DISABLED_FALLBACK = {"Knowhere"}
_ONGOING_DISABLED_FALLBACK = {"IsleOfSilence", "DeepSpace"}
_DESTROY_PLAY_EFFECTS = {
    "location_destroy_played_here",
    "location_chance_destroy_played_here",
}
_PLACEMENT_LIMIT_EFFECTS = {
    "location_block_play",
    "location_block_play_on_turn",
    "location_block_play_on_turns",
    "location_block_play_after_turn",
}


@dataclass(frozen=True)
class StrongGuyDiagnostics:
    matches: int
    strong_guy_buff_rate: float
    early_blade_rate: float
    early_swordmaster_rate: float
    ant_man_fill_rate: float
    angela_followup_rate: float
    bishop_late_rate: float
    end_turn_with_play_rate: float
    unspent_energy_with_play_rate: float
    hostile_location_violation_rate: float


def _flatten_location_effects(spec: Any) -> tuple[Mapping[str, Any], ...]:
    if spec is None:
        return ()
    flattened: list[Mapping[str, Any]] = []
    for effect in getattr(spec, "effects", ()) or ():
        flattened.append(effect)
        flattened.extend(
            item
            for item in effect.get("effects", ())
            if isinstance(item, Mapping)
        )
    return tuple(flattened)


def location_hazard_kinds(def_id: str, registry=None) -> frozenset[str]:
    """Classify a location from its compiled effects, with known aliases."""

    registry = registry or default_registry()
    spec = registry.try_location(def_id)
    effects = _flatten_location_effects(spec)
    ops = {str(effect.get("op", "")) for effect in effects}
    text = str(getattr(spec, "text", "") or "").lower()
    kinds: set[str] = set()

    if def_id in _REVEAL_DISABLED_FALLBACK or (
        "reveal" in text
        and any(token in text for token in ("do not happen", "disabled", "disabled here"))
    ):
        kinds.add("reveal_disabled")
    if def_id in _ONGOING_DISABLED_FALLBACK or (
        ops
        & {
            "location_card_text_disabled",
            "location_ongoing_disabled",
        }
        or ("ongoing" in text and "disabled" in text)
    ):
        kinds.add("ongoing_disabled")
    if ops & _DESTROY_PLAY_EFFECTS:
        kinds.add("destroy_on_play")
    if ops & _PLACEMENT_LIMIT_EFFECTS:
        kinds.add("placement_limit")
    return frozenset(kinds)


def _own_play_events(events: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [
        event
        for event in events
        if event.get("event") == "play" and event.get("player") == 0
    ]


def analyze_strong_guy_events(
    events: Sequence[Mapping[str, Any]],
    *,
    cards: Mapping[int, Any] | None = None,
) -> dict[str, Any]:
    """Count event-level Strong Guy failure signals."""

    cards = cards or {}
    play_events = _own_play_events(events)

    def turns_for(def_id: str) -> list[int]:
        return [
            int(event.get("turn", 0))
            for event in play_events
            if event.get("def_id") == def_id
        ]

    blade_turns = turns_for("Blade")
    swordmaster_turns = turns_for("SwordMaster")
    strong_guy_turns = turns_for("StrongGuy")
    angela = next(
        (event for event in play_events if event.get("def_id") == "Angela"),
        None,
    )
    angela_turn = int(angela.get("turn", 0)) if angela else None
    angela_location = angela.get("location") if angela else None
    angela_followups = sum(
        1
        for event in play_events
        if event.get("def_id") != "Angela"
        and angela_turn is not None
        and int(event.get("turn", 0)) >= angela_turn
        and event.get("location") == angela_location
    )
    bishop = next(
        (event for event in play_events if event.get("def_id") == "Bishop"),
        None,
    )
    bishop_turn = int(bishop.get("turn", 0)) if bishop else None

    swordmaster_discard_setup = 0
    for discard in (
        event
        for event in events
        if event.get("event") == "discard" and event.get("owner") == 0
    ):
        if discard.get("cause") not in {"discard", "effect", "choice"}:
            continue
        turn = int(discard.get("turn", 0))
        eid = int(discard.get("eid", -1))
        card = cards.get(eid)
        def_id = getattr(card, "def_id", None)
        preceding = [
            event
            for event in play_events
            if int(event.get("turn", 0)) == turn
            and event.get("def_id") == "SwordMaster"
        ]
        if preceding and def_id in SETUP_CARDS:
            swordmaster_discard_setup += 1

    return {
        "blade_plays": len(blade_turns),
        "swordmaster_plays": len(swordmaster_turns),
        "strong_guy_plays": len(strong_guy_turns),
        "blade_early_plays": sum(1 for turn in blade_turns if turn < 6),
        "swordmaster_early_plays": sum(
            1 for turn in swordmaster_turns if turn < 6
        ),
        "strong_guy_online_after_blade": (
            1
            if blade_turns
            and strong_guy_turns
            and min(blade_turns) < max(strong_guy_turns)
            else 0
        ),
        "swordmaster_discard_setup": swordmaster_discard_setup,
        "angela_followup_plays": angela_followups,
        "bishop_play_turn": bishop_turn,
        "bishop_late_plays": (
            1 if bishop_turn is not None and bishop_turn >= 4 else 0
        ),
    }


def analyze_strong_guy_state(
    state: Any,
    *,
    action_metrics: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Compute final-board Strong Guy payoff and hostile-location misplays."""

    if state is None:
        return {}
    action_metrics = action_metrics or {}
    registry = getattr(state, "registry", None) or default_registry()
    players = getattr(state, "players", ())
    player = players[0] if players else None
    own_lanes = getattr(player, "lanes", ()) if player is not None else ()
    hand_count = len(getattr(player, "hand", ())) if player is not None else 0
    strong_guy_on_board = False
    ant_man_filled = False
    reveal_misplays = 0
    ongoing_misplays = 0
    destruction_misplays = 0
    placement_misplays = 0
    location_kinds = [
        location_hazard_kinds(location.def_id, registry)
        for location in getattr(state, "locations", ())
    ]

    for lane in own_lanes or ():
        def_ids = []
        for eid in lane:
            card = getattr(state, "cards", {}).get(eid)
            def_ids.append(getattr(card, "def_id", "") or str(eid))
        if "StrongGuy" in def_ids:
            strong_guy_on_board = True
        if "AntMan" in def_ids and len(lane) >= 4:
            ant_man_filled = True

    for eid, card in getattr(state, "cards", {}).items():
        if getattr(card, "owner", None) != 0:
            continue
        location = getattr(card, "location", None)
        if location is None or not 0 <= location < len(location_kinds):
            continue
        def_id = getattr(card, "def_id", "")
        kinds = location_kinds[location]
        if "reveal_disabled" in kinds and def_id in REVEAL_CARDS:
            reveal_misplays += 1
        if "ongoing_disabled" in kinds and def_id in ONGOING_CARDS:
            ongoing_misplays += 1

    for event in getattr(state, "log", ()):
        if event.get("event") != "destroy" or event.get("owner") != 0:
            continue
        location = event.get("location")
        eid = int(event.get("eid", -1))
        def_id = getattr(getattr(state, "cards", {}).get(eid), "def_id", "")
        if (
            location is not None
            and 0 <= int(location) < len(location_kinds)
            and "destroy_on_play" in location_kinds[int(location)]
            and def_id in HIGH_VALUE_CARDS
        ):
            destruction_misplays += 1

    for event in _own_play_events(getattr(state, "log", ())):
        location = event.get("location")
        if (
            location is not None
            and 0 <= int(location) < len(location_kinds)
            and "placement_limit" in location_kinds[int(location)]
        ):
            placement_misplays += 1

    return {
        "strong_guy_payoff": (
            1 if strong_guy_on_board and hand_count <= 1 else 0
        ),
        "ant_man_filled": 1 if ant_man_filled else 0,
        "reveal_misplays": reveal_misplays,
        "ongoing_misplays": ongoing_misplays,
        "destruction_misplays": destruction_misplays,
        "placement_misplays": placement_misplays,
        "end_turn_with_play": int(action_metrics.get("end_turn_with_play", 0)),
        "unspent_energy_with_play": int(
            action_metrics.get("unspent_energy_with_play", 0)
        ),
        "illegal_actions": int(action_metrics.get("illegal_actions", 0)),
        "rejected_actions": int(action_metrics.get("rejected_actions", 0)),
    }


def strong_guy_diagnostics_for_match(
    state: Any,
    *,
    events: Sequence[Mapping[str, Any]] | None = None,
    action_metrics: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    cards = getattr(state, "cards", {}) if state is not None else {}
    event_metrics = analyze_strong_guy_events(events or (), cards=cards)
    state_metrics = analyze_strong_guy_state(state, action_metrics=action_metrics)
    return {**event_metrics, **state_metrics}


def _rate(count: int, matches: int) -> float:
    return float(count) / max(1, matches)


def _summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    matches = len(rows)

    def total(key: str) -> int:
        return sum(int(row.get(key, 0)) for row in rows)

    return {
        "matches": matches,
        "strong_guy_buff_rate": _rate(total("strong_guy_payoff"), matches),
        "early_blade_rate": _rate(total("blade_early_plays"), matches),
        "early_swordmaster_rate": _rate(total("swordmaster_early_plays"), matches),
        "swordmaster_discard_setup_rate": _rate(
            total("swordmaster_discard_setup"),
            matches,
        ),
        "ant_man_fill_rate": _rate(total("ant_man_filled"), matches),
        "angela_followup_rate": _rate(total("angela_followup_plays"), matches),
        "bishop_late_rate": _rate(total("bishop_late_plays"), matches),
        "end_turn_with_play_rate": _rate(total("end_turn_with_play"), matches),
        "unspent_energy_with_play_rate": _rate(
            total("unspent_energy_with_play"),
            matches,
        ),
        "illegal_action_rate": _rate(total("illegal_actions"), matches),
        "rejected_action_rate": _rate(total("rejected_actions"), matches),
        "hostile_location_violation_rate": _rate(
            total("reveal_misplays")
            + total("ongoing_misplays")
            + total("destruction_misplays")
            + total("placement_misplays"),
            matches,
        ),
    }


def aggregate_strong_guy_diagnostics(
    matches: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = list(matches)
    by_category: dict[str, list[dict[str, Any]]] = {}
    by_location: dict[str, list[dict[str, Any]]] = {}
    all_diagnostics: list[dict[str, Any]] = []
    for match in rows:
        category = str(match.get("opponent_class") or "calibrated")
        diagnostics = match.get("strong_guy_diagnostics") or {}
        all_diagnostics.append(diagnostics)
        by_category.setdefault(category, []).append(diagnostics)
        for location in match.get("location_triplet") or ():
            by_location.setdefault(str(location), []).append(diagnostics)

    return {
        "overall": _summarize(all_diagnostics),
        "by_opponent_category": {
            category: _summarize(items)
            for category, items in sorted(by_category.items())
        },
        "by_location": {
            location: _summarize(items)
            for location, items in sorted(by_location.items())
        },
    }


def behavior_regression_blockers(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    *,
    baseline_by_location: Mapping[str, Mapping[str, float]] | None = None,
    candidate_by_location: Mapping[str, Mapping[str, float]] | None = None,
) -> list[str]:
    blockers: list[str] = []

    def worse(marker: str, threshold: float) -> bool:
        return candidate.get(marker, 0.0) > baseline.get(marker, 0.0) + threshold

    def lower(marker: str, threshold: float) -> bool:
        return candidate.get(marker, 0.0) < baseline.get(marker, 0.0) - threshold

    if worse("early_blade_rate", 0.02):
        blockers.append("early Blade rate increased by more than 2 points")
    if worse("early_swordmaster_rate", 0.02):
        blockers.append("early Sword Master rate increased by more than 2 points")
    if worse("swordmaster_discard_setup_rate", 0.02):
        blockers.append("Sword Master setup-card discard rate increased")
    if lower("strong_guy_buff_rate", 0.03):
        blockers.append("Strong Guy payoff rate fell by more than 3 points")
    if lower("ant_man_fill_rate", 0.03):
        blockers.append("Ant Man fill rate fell by more than 3 points")
    if worse("bishop_late_rate", 0.02):
        blockers.append("late Bishop rate increased by more than 2 points")
    if worse("end_turn_with_play_rate", 0.01):
        blockers.append("end-turn-with-play rate rose by more than 1 point")
    if worse("hostile_location_violation_rate", 0.03):
        blockers.append(
            "hostile-location violation cohort regressed by more than 3 points"
        )
    for location in sorted(
        set(baseline_by_location or ()) & set(candidate_by_location or ())
    ):
        baseline_row = (baseline_by_location or {})[location]
        candidate_row = (candidate_by_location or {})[location]
        if candidate_row.get("hostile_location_violation_rate", 0.0) > (
            baseline_row.get("hostile_location_violation_rate", 0.0) + 0.03
        ):
            blockers.append(
                f"hostile-location cohort regressed at {location} "
                "by more than 3 points"
            )
    return blockers
