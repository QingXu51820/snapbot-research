"""Read and classify Marvel Snap clan bounty missions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Mapping

from snapbot.collectors.client_state import deref
from snapbot.paths import default_client_state_dir


CLAN_BOUNTY_DEF_IDS = frozenset(
    {
        "BountyActivateCards",
        "BountyDestroyCards",
        "BountyDestroyEightCards",
        "BountyDestroySixCards",
        "BountyDiscardCards",
        "BountyDiscardFiveCards",
        "BountyDiscardFourCards",
        "BountyMoveCards",
        "BountyMoveFiveCards",
        "BountyMoveSevenCards",
        "BountyPlay10CardsInAMatch",
        "BountyPlay11CardsInAMatch",
        "BountyPlay12CardsInAMatch",
        "BountyPlay13CardsInAMatch",
        "BountyPlay1CostCards",
        "BountyPlay2CostCards",
        "BountyPlay3CostCards",
        "BountyPlay4CostCards",
        "BountyPlay5CostCards",
        "BountyPlay6CostCards",
        "BountyPlay8CardsInAMatch",
        "BountyPlay9CardsInAMatch",
        "BountyPlayAllLocationsWith4Cards",
        "BountyPlayCards",
        "BountyPlayEndOfTurnCards",
        "BountyPlayObjectiveCards",
        "BountyPlaySkills",
        "BountySpendEightteenEnergyInAMatch",
        "BountySpendEnergy",
        "BountySpendFifteenEnergyInAMatch",
        "BountySpendNineteenEnergyInAMatch",
        "BountySpendSeventeenEnergyInAMatch",
        "BountySpendSixteenEnergyInAMatch",
        "BountySpendTwentyEnergyInAMatch",
        "BountySpendTwentyOneEnergyInAMatch",
        "BountyWinLocationWith4Cards",
        "BountyWinLocationWithHighFifteenPower",
        "BountyWinLocationWithHighFortyPower",
        "BountyWinLocationWithHighPower",
        "BountyWinLocationWithHighThirtyPower",
        "BountyWinLocationWithLowFifteenPower",
        "BountyWinLocationWithLowPower",
        "BountyWinMatchesWithASnap",
        "BountyWinMatchesWithCardInDeck",
        "BountyWinMatchesWithCardPairInDeck",
        "BountyWinMatchesWithControlCardPairInDeck",
        "BountyWinMatchesWithCurrentSeasonCardPairInDeck",
        "BountyWinMatchesWithDiscardAndDestroyCardPairInDeck",
        "BountyWinMatchesWithEightCubes",
        "BountyWinMatchesWithFactionCardPairInDeck",
        "BountyWinMatchesWithGrandArenaJuly2025PairInDeck",
        "BountyWinMatchesWithJeffCardPairInDeck",
        "BountyWinMatchesWithMoveCardPairInDeck",
        "BountyWinMatchesWithOngoingCardPairInDeck",
        "BountyWinMatchesWithRevealCardPairInDeck",
        "BountyWinMatchesWithTechCardPairInDeck",
        "BountyWinMatchesWithTokenCardPairInDeck",
    }
)

_NUMBER_WORDS = {
    "Fifteen": 15,
    "Sixteen": 16,
    "Seventeen": 17,
    "Eightteen": 18,
    "Nineteen": 19,
    "Twenty": 20,
    "TwentyOne": 21,
}

_PAIR_TAGS = {
    "Control": "control",
    "CurrentSeason": "current-season",
    "DiscardAndDestroy": "discard+destroy",
    "Faction": "faction",
    "GrandArenaJuly2025": "event:grand-arena-2025-07",
    "Jeff": "card:jeff",
    "Move": "move",
    "Ongoing": "ongoing",
    "Reveal": "on-reveal",
    "Tech": "tech",
    "Token": "token",
}

TASK_SELECTION_CATEGORIES = (
    "destroy",
    "discard",
    "move",
    "fill",
    "generic",
    "misc",
)
TASK_CATEGORY_LABELS = {
    "destroy": "摧毁",
    "discard": "弃牌",
    "move": "移动",
    "fill": "铺场",
    "generic": "通用",
    "misc": "杂",
    "excluded": "不自动接取",
}


def _selection_category(
    def_id: str,
    family: str,
) -> str:
    if family == "mechanic_destroy":
        return "destroy"
    if family == "mechanic_discard":
        return "discard"
    if family == "mechanic_move":
        return "move"
    if def_id in {
        "BountyPlayAllLocationsWith4Cards",
        "BountyWinLocationWith4Cards",
    }:
        return "fill"
    if family in {"mechanic_activate", "play_trait"}:
        return "misc"
    if family in {"deck_card", "deck_pair", "unknown"}:
        return "excluded"
    if def_id == "BountyWinMatchesWithEightCubes":
        return "excluded"
    if family in {
        "location_result",
        "match_result",
        "match_volume",
        "mechanic_play",
        "play_curve",
        "resource_energy",
    }:
        return "generic"
    return "excluded"


@dataclass(frozen=True)
class ClanBountyClassification:
    def_id: str
    family: str
    scope: str
    metric: str
    action: str | None
    per_match: bool
    requires_win: bool
    fixed_threshold: int | None
    required_cost: int | None
    required_tag: str | None
    direction: str | None
    pair_tag: str | None
    requires_card_pair: bool
    known_definition: bool
    selection_category: str = "excluded"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _classified(
    common: Mapping[str, Any],
    **overrides: Any,
) -> ClanBountyClassification:
    payload = {**common, **overrides}
    payload["selection_category"] = _selection_category(
        str(payload["def_id"]),
        str(payload["family"]),
    )
    return ClanBountyClassification(**payload)


def classify_clan_bounty(def_id: str) -> ClanBountyClassification:
    """Classify a clan bounty by its stable mission definition identifier."""

    known = def_id in CLAN_BOUNTY_DEF_IDS
    common = {
        "def_id": def_id,
        "scope": "cumulative",
        "per_match": False,
        "requires_win": False,
        "fixed_threshold": None,
        "required_cost": None,
        "required_tag": None,
        "direction": None,
        "pair_tag": None,
        "requires_card_pair": False,
        "known_definition": known,
    }

    match = re.fullmatch(r"BountyPlay(\d+)CostCards", def_id)
    if match:
        return _classified(
            common,
            family="play_curve",
            metric="cards_played",
            action="play",
            required_cost=int(match.group(1)),
        )

    match = re.fullmatch(r"BountyPlay(8|9|10|11|12|13)CardsInAMatch", def_id)
    if match:
        return _classified(
            common,
            family="match_volume",
            metric="cards_played_in_match",
            action="play",
            per_match=True,
            fixed_threshold=int(match.group(1)),
        )

    match = re.fullmatch(
        r"BountySpend(Fifteen|Sixteen|Seventeen|Eightteen|Nineteen|Twenty|TwentyOne)EnergyInAMatch",
        def_id,
    )
    if match:
        return _classified(
            common,
            family="resource_energy",
            metric="energy_spent_in_match",
            action="spend_energy",
            per_match=True,
            fixed_threshold=_NUMBER_WORDS[match.group(1)],
        )

    if def_id == "BountySpendEnergy":
        return _classified(
            common,
            family="resource_energy",
            metric="energy_spent",
            action="spend_energy",
        )

    match = re.fullmatch(
        r"BountyPlay(EndOfTurn|Objective|Skills)(?:Cards)?",
        def_id,
    )
    if match:
        tag = {
            "EndOfTurn": "end-of-turn",
            "Objective": "objective",
            "Skills": "skill",
        }[match.group(1)]
        return _classified(
            common,
            family="play_trait",
            metric="tagged_cards_played",
            action="play",
            required_tag=tag,
        )

    direct = {
        "BountyPlayCards": ("mechanic_play", "cards_played", "play"),
        "BountyDiscardCards": (
            "mechanic_discard",
            "cards_discarded",
            "discard",
        ),
        "BountyDiscardFourCards": (
            "mechanic_discard",
            "cards_discarded",
            "discard",
        ),
        "BountyDiscardFiveCards": (
            "mechanic_discard",
            "cards_discarded",
            "discard",
        ),
        "BountyDestroyCards": (
            "mechanic_destroy",
            "cards_destroyed",
            "destroy",
        ),
        "BountyDestroySixCards": (
            "mechanic_destroy",
            "cards_destroyed",
            "destroy",
        ),
        "BountyDestroyEightCards": (
            "mechanic_destroy",
            "cards_destroyed",
            "destroy",
        ),
        "BountyMoveCards": ("mechanic_move", "cards_moved", "move"),
        "BountyMoveFiveCards": ("mechanic_move", "cards_moved", "move"),
        "BountyMoveSevenCards": ("mechanic_move", "cards_moved", "move"),
        "BountyActivateCards": (
            "mechanic_activate",
            "cards_activated",
            "activate",
        ),
    }
    if def_id in direct:
        family, metric, action = direct[def_id]
        fixed_threshold = {
            "BountyDiscardFourCards": 4,
            "BountyDiscardFiveCards": 5,
            "BountyDestroySixCards": 6,
            "BountyDestroyEightCards": 8,
            "BountyMoveFiveCards": 5,
            "BountyMoveSevenCards": 7,
        }.get(def_id)
        return _classified(
            common,
            family=family,
            metric=metric,
            action=action,
            fixed_threshold=fixed_threshold,
        )

    if def_id == "BountyPlayAllLocationsWith4Cards":
        return _classified(
            common,
            family="location_fill",
            metric="locations_with_four_cards",
            action="play",
            fixed_threshold=4,
        )

    match = re.fullmatch(
        r"BountyWinLocationWith(High|Low)(?:(Fifteen|Thirty|Forty))?Power",
        def_id,
    )
    if match:
        direction = match.group(1).casefold()
        amount = match.group(2)
        return _classified(
            common,
            family="location_result",
            metric="locations_won",
            action="win_location",
            requires_win=True,
            fixed_threshold=(
                {"Fifteen": 15, "Thirty": 30, "Forty": 40}[amount]
                if amount
                else None
            ),
            direction=direction,
        )

    if def_id == "BountyWinLocationWith4Cards":
        return _classified(
            common,
            family="location_result",
            metric="locations_won_with_four_cards",
            action="win_location",
            requires_win=True,
            fixed_threshold=4,
        )

    if def_id == "BountyWinMatchesWithEightCubes":
        return _classified(
            common,
            family="match_result",
            metric="matches_won_with_cubes",
            action="win_match",
            requires_win=True,
            fixed_threshold=8,
        )

    if def_id == "BountyWinMatchesWithASnap":
        return _classified(
            common,
            family="match_result",
            metric="matches_won_with_snap",
            action="win_match",
            requires_win=True,
            required_tag="snap",
        )

    if def_id == "BountyWinMatchesWithCardInDeck":
        return _classified(
            common,
            family="deck_card",
            metric="matches_won_with_card",
            action="win_match",
            requires_win=True,
        )

    match = re.fullmatch(
        r"BountyWinMatchesWith(Control|CurrentSeason|DiscardAndDestroy|Faction|"
        r"GrandArenaJuly2025|Jeff|Move|Ongoing|Reveal|Tech|Token)?"
        r"(?:Card)?PairInDeck",
        def_id,
    )
    if match:
        return _classified(
            common,
            family="deck_pair",
            metric="matches_won_with_card_pair",
            action="win_match",
            requires_win=True,
            pair_tag=_PAIR_TAGS.get(match.group(1) or "", "generic"),
            requires_card_pair=True,
        )

    return _classified(
        common,
        family="unknown",
        metric="unknown",
        action=None,
    )


def clan_bounty_catalog() -> list[ClanBountyClassification]:
    return [
        classify_clan_bounty(def_id)
        for def_id in sorted(CLAN_BOUNTY_DEF_IDS)
    ]


@dataclass(frozen=True)
class ClanBounty:
    mission_id: str
    def_id: str
    difficulty: str = ""
    required_progress: int = 0
    current_progress: int = 0
    reward_points: int = 0
    base_reward_points: int = 0
    reward_scalar: float = 0.0
    expiration: str | None = None
    custom_parameters: Mapping[str, Any] = field(default_factory=dict)
    claimed: bool = False
    can_claim: bool = False
    in_progress: bool = False
    classification: ClanBountyClassification = field(
        default_factory=lambda: classify_clan_bounty("")
    )

    @property
    def selection_category(self) -> str:
        return self.classification.selection_category

    @property
    def requires_win(self) -> bool:
        return self.classification.requires_win

    @property
    def remaining_progress(self) -> int:
        return max(0, self.required_progress - self.current_progress)

    @property
    def complete(self) -> bool:
        return self.claimed or self.can_claim or (
            self.required_progress > 0
            and self.current_progress >= self.required_progress
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "def_id": self.def_id,
            "difficulty": self.difficulty,
            "required_progress": self.required_progress,
            "current_progress": self.current_progress,
            "reward_points": self.reward_points,
            "base_reward_points": self.base_reward_points,
            "reward_scalar": self.reward_scalar,
            "expiration": self.expiration,
            "custom_parameters": dict(self.custom_parameters),
            "claimed": self.claimed,
            "can_claim": self.can_claim,
            "in_progress": self.in_progress,
            "remaining_progress": self.remaining_progress,
            "classification": self.classification.to_json(),
        }


def _int_value(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float_value(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_clan_bounty(payload: Mapping[str, Any]) -> ClanBounty:
    raw_classification = payload.get("classification")
    if isinstance(raw_classification, ClanBountyClassification):
        classification = raw_classification
    else:
        def_id = str(payload.get("def_id") or payload.get("MissionDefId") or "")
        classification = classify_clan_bounty(def_id)
    custom_parameters = payload.get("custom_parameters")
    if custom_parameters is None:
        custom_parameters = payload.get("CustomParameters") or {}
    return ClanBounty(
        mission_id=str(payload.get("mission_id") or payload.get("Id") or ""),
        def_id=str(payload.get("def_id") or payload.get("MissionDefId") or ""),
        difficulty=str(
            payload.get("difficulty")
            or payload.get("MissionDifficulty")
            or ""
        ),
        required_progress=_int_value(
            payload.get("required_progress")
            or payload.get("RequiredProgress")
        ),
        current_progress=_int_value(
            payload.get("current_progress")
            or payload.get("CurrentProgress")
            or payload.get("Progress")
        ),
        reward_points=_int_value(
            payload.get("reward_points")
            or payload.get("RewardPoints")
            or payload.get("BountyPoints")
        ),
        base_reward_points=_int_value(
            payload.get("base_reward_points")
            or payload.get("BaseRewardPoints")
        ),
        reward_scalar=_float_value(
            payload.get("reward_scalar")
            or payload.get("RewardScalar")
        ),
        expiration=(
            str(
                payload.get("expiration")
                or payload.get("ExpirationTimestamp")
            )
            if (
                payload.get("expiration")
                or payload.get("ExpirationTimestamp")
            )
            else None
        ),
        custom_parameters=dict(custom_parameters)
        if isinstance(custom_parameters, Mapping)
        else {},
        claimed=bool(payload.get("claimed") or payload.get("Claimed")),
        can_claim=bool(payload.get("can_claim") or payload.get("CanClaim")),
        in_progress=bool(
            payload.get("in_progress")
            or payload.get("InProgress")
            or payload.get("MissionId")
        ),
        classification=classification,
    )


def _candidate_sort_key(
    item: tuple[int, ClanBounty],
) -> tuple[int, int, int, int]:
    offer_index, bounty = item
    return (
        -bounty.reward_points,
        1 if bounty.requires_win else 0,
        bounty.required_progress,
        offer_index,
    )


def _ordered_bounties(
    bounties: list[ClanBounty],
) -> list[ClanBounty]:
    return [
        bounty
        for _, bounty in sorted(
            enumerate(bounties),
            key=_candidate_sort_key,
        )
    ]


def _best_group(
    bounties: list[ClanBounty],
    minimum_size: int,
    selected_size: int,
) -> tuple[str, list[ClanBounty]] | None:
    groups: dict[str, list[ClanBounty]] = {}
    for bounty in bounties:
        category = bounty.selection_category
        if category not in {
            "destroy",
            "discard",
            "move",
            "fill",
        }:
            continue
        groups.setdefault(category, []).append(bounty)
    eligible = [
        (category, _ordered_bounties(items))
        for category, items in groups.items()
        if len(items) >= minimum_size
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda item: (
            sum(
                bounty.reward_points
                for bounty in item[1][:selected_size]
            ),
            len(item[1]),
            -TASK_SELECTION_CATEGORIES.index(item[0]),
        ),
    )


def _take_generic_then_misc(
    bounties: list[ClanBounty],
    count: int,
) -> list[ClanBounty]:
    generic = _ordered_bounties(
        [
            bounty
            for bounty in bounties
            if bounty.selection_category == "generic"
        ]
    )
    misc = _ordered_bounties(
        [
            bounty
            for bounty in bounties
            if bounty.selection_category == "misc"
        ]
    )
    count = max(0, count)
    selected = (generic + misc)[:count]
    selected_ids = {item.mission_id for item in selected}
    # Never leave an allowed task slot empty merely because it is the only
    # offer in its category. Generic/misc still take priority, then remaining
    # legal single-category offers fill the batch.
    selected.extend(
        bounty
        for bounty in _ordered_bounties(
            [
                item
                for item in bounties
                if item.mission_id not in selected_ids
            ]
        )
        if len(selected) < count
    )
    return selected[:count]


def bounty_type_allowed(
    bounty: ClanBounty,
    *,
    allow_skill_tasks: bool = False,
    allow_activate_tasks: bool = False,
) -> bool:
    family = bounty.classification.family
    if family == "play_trait":
        return allow_skill_tasks
    if family == "mechanic_activate":
        return allow_activate_tasks
    return True


def select_initial_bounties(
    offers: list[ClanBounty],
    *,
    limit: int = 3,
    allow_skill_tasks: bool = False,
    allow_activate_tasks: bool = False,
) -> list[ClanBounty]:
    """Select the first task batch using category, points and fallbacks."""

    if limit <= 0:
        return []
    candidates = [
        bounty
        for bounty in offers
        if (
            not bounty.claimed
            and not bounty.can_claim
            and bounty.selection_category
            not in {"excluded", "unknown"}
            and bounty_type_allowed(
                bounty,
                allow_skill_tasks=allow_skill_tasks,
                allow_activate_tasks=allow_activate_tasks,
            )
        )
    ]
    triple = _best_group(candidates, 3, 3)
    if triple is not None:
        return triple[1][:limit]

    pair = _best_group(candidates, 2, 2)
    if pair is not None:
        selected = pair[1][:2]
        selected.extend(_take_generic_then_misc(
            [
                bounty
                for bounty in candidates
                if bounty.mission_id
                not in {item.mission_id for item in selected}
            ],
            limit - len(selected),
        ))
        return selected[:limit]
    return _take_generic_then_misc(candidates, limit)


def select_refill_bounty(
    active: list[ClanBounty],
    offers: list[ClanBounty],
    *,
    limit: int = 3,
    allow_skill_tasks: bool = False,
    allow_activate_tasks: bool = False,
) -> ClanBounty | None:
    """Choose one replacement while preserving an existing task group."""

    active = [bounty for bounty in active if not bounty.claimed]
    if len(active) >= limit:
        return None
    active_ids = {
        bounty.mission_id for bounty in active if bounty.mission_id
    }
    candidates = [
        bounty
        for bounty in offers
        if (
            bounty.mission_id not in active_ids
            and not bounty.claimed
            and not bounty.can_claim
            and bounty.selection_category
            not in {"excluded", "unknown"}
            and bounty_type_allowed(
                bounty,
                allow_skill_tasks=allow_skill_tasks,
                allow_activate_tasks=allow_activate_tasks,
            )
        )
    ]
    if not candidates:
        return None

    category_counts: dict[str, int] = {}
    category_points: dict[str, int] = {}
    for bounty in active:
        category = bounty.selection_category
        if category not in {"destroy", "discard", "move", "fill"}:
            continue
        category_counts[category] = category_counts.get(category, 0) + 1
        category_points[category] = (
            category_points.get(category, 0) + bounty.reward_points
        )
    for category in sorted(
        category_counts,
        key=lambda value: (
            -category_counts[value],
            -category_points[value],
            TASK_SELECTION_CATEGORIES.index(value),
        ),
    ):
        same_category = _ordered_bounties(
            [
                bounty
                for bounty in candidates
                if bounty.selection_category == category
            ]
        )
        if same_category:
            return same_category[0]

    if not active:
        initial = select_initial_bounties(
            offers,
            limit=1,
            allow_skill_tasks=allow_skill_tasks,
            allow_activate_tasks=allow_activate_tasks,
        )
        return initial[0] if initial else None
    if any(
        bounty.selection_category in {"generic", "misc"}
        for bounty in active
    ):
        generic_or_misc = _take_generic_then_misc(candidates, 1)
        if generic_or_misc:
            return generic_or_misc[0]
    else:
        generic = _ordered_bounties(
            [
                bounty
                for bounty in candidates
                if bounty.selection_category == "generic"
            ]
        )
        if generic:
            return generic[0]
        misc = _ordered_bounties(
            [
                bounty
                for bounty in candidates
                if bounty.selection_category == "misc"
            ]
        )
        if misc:
            return misc[0]
    return _ordered_bounties(candidates)[0]


def load_current_clan_bounties(
    state_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Read currently offered clan bounties from the local client state."""

    root = Path(state_dir) if state_dir is not None else default_client_state_dir()
    path = root / "ClanState.json"
    payload = deref(json.loads(path.read_text(encoding="utf-8-sig")))
    missions = (
        payload.get("ServerState", {})
        .get("BountyState", {})
        .get("AvailableMissions", [])
    )
    result: list[dict[str, Any]] = []
    for mission in missions:
        if not isinstance(mission, Mapping):
            continue
        def_id = str(mission.get("MissionDefId", ""))
        classification = classify_clan_bounty(def_id)
        result.append(
            {
                "mission_id": mission.get("Id"),
                "def_id": def_id,
                "difficulty": mission.get("MissionDifficulty"),
                "required_progress": mission.get("RequiredProgress"),
                "reward_scalar": mission.get("RewardScalar"),
                "expiration": mission.get("ExpirationTimestamp"),
                "custom_parameters": mission.get("CustomParameters") or {},
                "classification": classification.to_json(),
            }
        )
    return result
