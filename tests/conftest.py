from __future__ import annotations

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

CATALOG_INTEGRATION_TESTS = {
    "test_active_catalog_doomsday_cards.py",
    "test_active_catalog_version_58_15.py",
    "test_active_location_reasoning.py",
    "test_allocation_teacher.py",
    "test_anti_polar_magneto_strategy.py",
    "test_catalog_behavior_coverage.py",
    "test_curriculum_training.py",
    "test_ranked_catalog_840.py",
    "test_strategy_profiles.py",
    "test_strong_guy_location_retrain.py",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip optional tests that require a private or full catalogue snapshot."""

    if (ROOT / "data" / "catalog").is_dir():
        return
    marker = pytest.mark.skip(
        reason="requires a user-supplied data/catalog snapshot"
    )
    for item in items:
        if Path(str(item.fspath)).name in CATALOG_INTEGRATION_TESTS:
            item.add_marker(marker)
