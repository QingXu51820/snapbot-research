from __future__ import annotations

import numpy as np
import pytest

from tools.collect_package_dagger import (
    _encoded_legal_mask,
    _resolve_location_pool,
)


ACTIVE_LOCATIONS = ("Worldship", "Panoptichron", "Ruins")


def test_package_dagger_uses_full_active_pool_by_default() -> None:
    assert _resolve_location_pool(ACTIVE_LOCATIONS, None) == ACTIVE_LOCATIONS


def test_package_dagger_uses_explicit_location_subset() -> None:
    assert _resolve_location_pool(
        ACTIVE_LOCATIONS,
        " Worldship, Panoptichron ",
    ) == ("Worldship", "Panoptichron")


@pytest.mark.parametrize("requested", ["", "Worldship,MissingLocation"])
def test_package_dagger_rejects_empty_or_inactive_location_subset(
    requested: str,
) -> None:
    with pytest.raises(RuntimeError, match="unknown active training locations"):
        _resolve_location_pool(ACTIVE_LOCATIONS, requested)


def test_package_dagger_uses_environment_legal_actions() -> None:
    observation = {
        "energy": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    encoded = {
        "candidate_ids": np.zeros(39, dtype=np.int64),
    }
    from snapbot.types import Action

    play = Action.play(1, 0, "AntMan")
    end_turn = Action.end_turn()
    mask = _encoded_legal_mask(
        encoded,
        observation,
        [play, end_turn],
    )

    assert mask[0]
    assert mask[36]
    assert mask.sum() == 2
