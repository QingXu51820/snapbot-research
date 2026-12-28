import json
from pathlib import Path

from snapbot.cli import build_parser
from snapbot.live.clan_bounties import (
    CLAN_BOUNTY_DEF_IDS,
    ClanBounty,
    clan_bounty_catalog,
    classify_clan_bounty,
    load_current_clan_bounties,
    normalize_clan_bounty,
    select_initial_bounties,
    select_refill_bounty,
)


def test_clan_bounty_catalog_covers_all_known_definitions() -> None:
    catalog = clan_bounty_catalog()

    assert len(CLAN_BOUNTY_DEF_IDS) == 57
    assert len(catalog) == len(CLAN_BOUNTY_DEF_IDS)
    assert all(item.known_definition for item in catalog)
    assert all(item.family != "unknown" for item in catalog)


def test_clan_bounty_classifies_play_and_curve_requirements() -> None:
    tagged = classify_clan_bounty("BountyPlayEndOfTurnCards")
    per_match = classify_clan_bounty("BountyPlay12CardsInAMatch")
    cost = classify_clan_bounty("BountyPlay3CostCards")

    assert tagged.family == "play_trait"
    assert tagged.required_tag == "end-of-turn"
    assert per_match.family == "match_volume"
    assert per_match.per_match
    assert per_match.fixed_threshold == 12
    assert cost.family == "play_curve"
    assert cost.required_cost == 3


def test_clan_bounty_classifies_result_and_pair_requirements() -> None:
    cubes = classify_clan_bounty("BountyWinMatchesWithEightCubes")
    tech_pair = classify_clan_bounty(
        "BountyWinMatchesWithTechCardPairInDeck"
    )
    high_power = classify_clan_bounty(
        "BountyWinLocationWithHighFortyPower"
    )

    assert cubes.requires_win
    assert cubes.fixed_threshold == 8
    assert tech_pair.family == "deck_pair"
    assert tech_pair.requires_card_pair
    assert tech_pair.pair_tag == "tech"
    assert high_power.direction == "high"
    assert high_power.fixed_threshold == 40


def test_clan_bounty_assigns_task_selection_categories() -> None:
    assert (
        classify_clan_bounty("BountyDestroySixCards").selection_category
        == "destroy"
    )
    assert (
        classify_clan_bounty("BountyDiscardFiveCards").selection_category
        == "discard"
    )
    assert (
        classify_clan_bounty("BountyMoveFiveCards").selection_category
        == "move"
    )
    assert (
        classify_clan_bounty("BountyWinLocationWith4Cards").selection_category
        == "fill"
    )
    assert (
        classify_clan_bounty(
            "BountyPlayAllLocationsWith4Cards"
        ).selection_category
        == "fill"
    )
    assert (
        classify_clan_bounty("BountyPlay12CardsInAMatch").selection_category
        == "generic"
    )
    assert (
        classify_clan_bounty("BountyActivateCards").selection_category
        == "misc"
    )
    assert (
        classify_clan_bounty(
            "BountyWinMatchesWithTechCardPairInDeck"
        ).selection_category
        == "excluded"
    )
    assert (
        classify_clan_bounty(
            "BountyWinMatchesWithEightCubes"
        ).selection_category
        == "excluded"
    )


def _bounty(
    mission_id: str,
    def_id: str,
    points: int,
    *,
    required: int = 1,
) -> ClanBounty:
    return normalize_clan_bounty(
        {
            "mission_id": mission_id,
            "def_id": def_id,
            "required_progress": required,
            "reward_points": points,
        }
    )


def test_initial_selection_prefers_highest_point_category_triple() -> None:
    offers = [
        _bounty("m1", "BountyMoveFiveCards", 10),
        _bounty("m2", "BountyMoveSevenCards", 20),
        _bounty("m3", "BountyMoveCards", 30),
        _bounty("d1", "BountyDestroyCards", 40),
        _bounty("d2", "BountyDestroySixCards", 50),
        _bounty("g1", "BountySpendEnergy", 100),
    ]

    selected = select_initial_bounties(offers)

    assert [item.mission_id for item in selected] == ["m3", "m2", "m1"]


def test_initial_selection_uses_pair_plus_generic_then_misc() -> None:
    offers = [
        _bounty("m1", "BountyMoveFiveCards", 10),
        _bounty("m2", "BountyMoveCards", 15),
        _bounty("g1", "BountySpendEnergy", 40),
        _bounty("g2", "BountyPlay3CostCards", 30),
        _bounty("x1", "BountyActivateCards", 100),
    ]

    selected = select_initial_bounties(offers)

    assert [item.mission_id for item in selected] == ["m2", "m1", "g1"]


def test_initial_selection_fills_with_generic_then_other_allowed_categories() -> None:
    offers = [
        _bounty("d1", "BountyDestroyCards", 100),
        _bounty("g1", "BountySpendEnergy", 40),
        _bounty("g2", "BountyPlay3CostCards", 30),
        _bounty("x1", "BountyActivateCards", 100),
    ]

    selected = select_initial_bounties(offers)

    assert [item.mission_id for item in selected] == ["g1", "g2", "d1"]


def test_skill_and_activate_tasks_require_separate_opt_in() -> None:
    offers = [
        _bounty("skill", "BountyPlaySkills", 100),
        _bounty("activate", "BountyActivateCards", 90),
        _bounty("generic", "BountySpendEnergy", 80),
    ]

    assert [
        item.mission_id
        for item in select_initial_bounties(offers)
    ] == ["generic"]
    assert {
        item.mission_id
        for item in select_initial_bounties(
            offers,
            allow_skill_tasks=True,
        )
    } == {"skill", "generic"}
    assert {
        item.mission_id
        for item in select_initial_bounties(
            offers,
            allow_activate_tasks=True,
        )
    } == {"activate", "generic"}


def test_refill_first_preserves_existing_same_category() -> None:
    active = [
        _bounty("d1", "BountyDestroyCards", 10),
        _bounty("d2", "BountyDestroySixCards", 20),
    ]
    offers = [
        _bounty("d3", "BountyDestroyEightCards", 15),
        _bounty("g2", "BountySpendEnergy", 100),
    ]

    selected = select_refill_bounty(active, offers)

    assert selected is not None
    assert selected.mission_id == "d3"


def test_refill_without_same_category_uses_highest_point_generic() -> None:
    active = [_bounty("d1", "BountyDestroyCards", 10)]
    offers = [
        _bounty("x1", "BountyActivateCards", 100),
        _bounty("g1", "BountySpendEnergy", 40),
        _bounty("g2", "BountyPlay3CostCards", 60),
    ]

    selected = select_refill_bounty(active, offers)

    assert selected is not None
    assert selected.mission_id == "g2"


def test_load_current_clan_bounties_includes_goal_parameters(
    tmp_path: Path,
) -> None:
    payload = {
        "ServerState": {
            "BountyState": {
                "AvailableMissions": [
                    {
                        "MissionDefId": (
                            "BountyWinMatchesWithTechCardPairInDeck"
                        ),
                        "Id": "mission-1",
                        "MissionDifficulty": "Uncommon",
                        "RequiredProgress": 2,
                        "RewardScalar": 1.0,
                        "ExpirationTimestamp": "2026-12-01T00:00:00Z",
                        "CustomParameters": {
                            "CardDefId": "Misery",
                            "CardDefId2": "Hood",
                        },
                    }
                ]
            }
        }
    }
    (tmp_path / "ClanState.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    bounties = load_current_clan_bounties(tmp_path)

    assert len(bounties) == 1
    assert bounties[0]["mission_id"] == "mission-1"
    assert bounties[0]["classification"]["family"] == "deck_pair"
    assert bounties[0]["custom_parameters"]["CardDefId"] == "Misery"


def test_unknown_clan_bounty_is_retained_for_future_updates() -> None:
    classification = classify_clan_bounty("BountyFutureMechanic")

    assert not classification.known_definition
    assert classification.family == "unknown"


def test_clan_bounty_cli_parser() -> None:
    args = build_parser().parse_args(
        [
            "clan-bounties",
            "--catalog",
            "--json",
        ]
    )

    assert args.command == "clan-bounties"
    assert args.catalog is True
    assert args.json is True
