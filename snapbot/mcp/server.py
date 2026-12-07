"""Local stdio MCP server for Marvel Snap observations and actions."""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

from snapbot.catalog import CatalogStore
from snapbot.knowledge import AbilityIndex, ComboMemory, SynergyIndex
from snapbot.live.execution import ActionExecutor
from snapbot.live.input import InputConfig, MouseController
from snapbot.live.observation import LiveObservationSource
from snapbot.live.window import window_rect_or_default
from snapbot.mcp.service import SnapToolService
from snapbot.paths import DATA_DIR, RUNS_DIR


catalog_store = CatalogStore(
    os.environ.get("SNAPBOT_CATALOG_DIR") or (DATA_DIR / "catalog")
)
snapshot = catalog_store.load_current()
if snapshot is None:
    raise RuntimeError("catalogue not initialized; run snapbot catalog-sync first")

abilities = AbilityIndex.from_snapshot(snapshot)
source = LiveObservationSource(
    os.environ.get("SNAPBOT_CLIENT_STATE_DIR") or None,
    cost_lookup=lambda def_id: (
        abilities.records[def_id].cost if def_id in abilities.records else None
    ),
)
live_input = os.environ.get("SNAPBOT_LIVE_INPUT") == "1"
executor = ActionExecutor(
    source.observe,
    MouseController(InputConfig(dry_run=not live_input)),
    window_rect_or_default,
    max_actions=int(os.environ.get("SNAPBOT_MAX_ACTIONS_PER_MATCH", "120")),
)
service = SnapToolService(
    source,
    executor,
    abilities,
    SynergyIndex.from_abilities(abilities),
    ComboMemory(DATA_DIR / "runtime" / "combo.sqlite"),
    snapshot.version,
)
mcp = FastMCP("snapbot")


@mcp.tool()
def observe_game() -> dict | None:
    """Return the current player-visible game state and legal semantic actions."""
    return service.observe_game()


@mcp.tool()
def execute_action(snapshot_id: str, action_id: str) -> dict:
    """Execute one legal action from the supplied observation snapshot."""
    return service.execute_action(snapshot_id, action_id)


@mcp.tool()
def get_card(def_id: str) -> dict:
    """Return the current card definition and parsed effect tags."""
    return service.get_card(def_id)


@mcp.tool()
def get_synergies(def_ids: list[str], limit: int = 30) -> list[dict]:
    """Return evidence-bearing card relationships for supplied definitions."""
    return service.get_synergies(def_ids, limit)


@mcp.tool()
def get_combo_memory(def_ids: list[str]) -> list[dict]:
    """Return combo evidence learned only from visible play."""
    return service.get_combo_memory(def_ids)


@mcp.tool()
def get_session_status() -> dict:
    """Return match phase, snapshot version, and catalogue version."""
    return service.get_session_status()


@mcp.tool()
def request_stop() -> dict:
    """Write the local emergency stop file."""
    stop_file = RUNS_DIR / "STOP"
    stop_file.parent.mkdir(parents=True, exist_ok=True)
    stop_file.write_text("stop requested by MCP", encoding="utf-8")
    return {"stopped": True, "stop_file": str(stop_file)}


if __name__ == "__main__":
    mcp.run(transport="stdio")
