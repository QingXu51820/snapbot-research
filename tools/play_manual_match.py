"""Play the simulator against a checkpoint with human/assistant decisions."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.catalog import CatalogStore
from snapbot.cards import default_registry
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import PolicyAgent
from snapbot.paths import DATA_DIR
from snapbot.types import Action, ActionType


def _action_label(
    action: Action,
    observation: Mapping[str, Any],
) -> str:
    hand = {
        int(card["eid"]): card
        for card in observation.get("hand", ())
    }
    if action.type is ActionType.PLAY:
        card = hand.get(int(action.card_eid or -1), {})
        return (
            f"PLAY {action.card_def_id} (eid={action.card_eid}, "
            f"cost={card.get('cost')}, power={card.get('power')}) "
            f"to lane {int(action.location or 0) + 1}"
        )
    if action.type is ActionType.ACTIVATE:
        return (
            f"ACTIVATE {action.card_def_id} (eid={action.card_eid})"
        )
    if action.type is ActionType.MOVE:
        return (
            f"MOVE eid={action.card_eid} to lane "
            f"{int(action.location or 0) + 1}"
        )
    if action.type is ActionType.CHOOSE:
        return f"CHOOSE eid={action.card_eid}"
    return action.type.value.upper()


def _print_state(
    observation: Mapping[str, Any],
    legal_actions: Sequence[Action],
) -> None:
    board = observation.get("board") or [[], []]
    lane_power = observation.get("lane_power") or [[], []]
    locations = observation.get("locations") or []
    print("\n" + "=" * 78)
    print(
        f"TURN {observation.get('turn')}/{observation.get('total_turns')}  "
        f"energy={observation.get('energy')}  "
        f"stake={observation.get('stake')}  "
        f"priority={observation.get('priority')}"
    )
    print(
        "lane power  assistant="
        f"{lane_power[0]}  model={lane_power[1]}"
    )
    for lane in range(3):
        location = (
            locations[lane] if lane < len(locations) else {"def_id": "?"}
        )
        ours = board[0][lane] if lane < len(board[0]) else []
        theirs = board[1][lane] if lane < len(board[1]) else []
        own_text = ", ".join(
            f"{card.get('def_id')}[{card.get('power')}]"
            for card in ours
        ) or "-"
        enemy_text = ", ".join(
            f"{card.get('def_id')}[{card.get('power')}]"
            for card in theirs
        ) or "-"
        print(
            f"lane {lane + 1} {location.get('def_id')}: "
            f"assistant={own_text} | model={enemy_text}"
        )
    hand = ", ".join(
        f"{card.get('def_id')}(eid={card.get('eid')}, "
        f"cost={card.get('cost')}, power={card.get('power')})"
        for card in observation.get("hand", ())
    ) or "-"
    print(f"assistant hand: {hand}")
    print(
        f"deck={observation.get('deck_count')} "
        f"model hand={observation.get('opponent_hand_count')} "
        f"model deck={observation.get('opponent_deck_count')}"
    )
    pending = observation.get("pending_choice")
    if pending:
        print(f"PENDING: {pending.get('prompt')}")
    print("\nLEGAL ACTIONS")
    for index, action in enumerate(legal_actions):
        print(f"[{index}] {_action_label(action, observation)}")


def _choose_action(
    observation: Mapping[str, Any],
    legal_actions: Sequence[Action],
) -> Action:
    _print_state(observation, legal_actions)
    while True:
        raw = input("assistant decision> ").strip()
        try:
            index = int(raw)
        except ValueError:
            print("Enter one action index.")
            continue
        if 0 <= index < len(legal_actions):
            return legal_actions[index]
        print(f"Index must be between 0 and {len(legal_actions) - 1}.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--deck",
        default="runs/zabu-front-row.deck.json",
    )
    parser.add_argument(
        "--strategy",
        default="runs/zabu-front-row.strategy.json",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--assistant-player",
        type=int,
        choices=[0, 1],
        default=1,
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--out",
        default="runs/manual-vs-model/matches.jsonl",
    )
    args = parser.parse_args()

    deck = DeckConfig.load(Path(args.deck))
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    registry = default_registry().from_snapshot(snapshot)
    strategy_path = Path(args.strategy)
    strategy = (
        DeckStrategy.load(strategy_path)
        if strategy_path.exists()
        else None
    )
    device = resolve_device(args.device)
    model = SnapPolicy.load(Path(args.checkpoint)).to(device)
    model_agent = PolicyAgent(
        model,
        registry=registry,
        device=device,
        deterministic=True,
        strategy=strategy,
    )
    env = SnapEnv(
        MatchConfig(
            deck0=tuple(deck.card_def_ids),
            deck1=tuple(deck.card_def_ids),
            seed=args.seed,
            registry=registry,
        )
    )
    observation = env.reset()
    model_agent.reset()
    assistant_player = int(args.assistant_player)
    decisions: list[dict[str, Any]] = []
    while True:
        legal = env.legal_actions()
        if not legal:
            break
        player = env.current_player
        if player != assistant_player:
            action = model_agent.act(observation, legal)
        else:
            action = _choose_action(observation, legal)
        decisions.append(
            {
                "turn": observation.get("turn"),
                "player": player,
                "action": {
                    "type": action.type.value,
                    "card_eid": action.card_eid,
                    "card_def_id": action.card_def_id,
                    "location": action.location,
                },
                "assistant_lane_power": observation.get("lane_power", [[], []])[0],
                "model_lane_power": observation.get("lane_power", [[], []])[1],
                "assistant_hand": [
                    card.get("def_id")
                    for card in observation.get("hand", ())
                ],
            }
        )
        result = env.step(action)
        observation = result.observation
        if result.done:
            break

    state = env.state
    assert state is not None
    match = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(Path(args.checkpoint)),
        "seed": args.seed,
        "assistant_player": assistant_player,
        "winner": state.winner,
        "winner_name": (
            "assistant"
            if state.winner == assistant_player
            else "model"
            if state.winner == 1 - assistant_player
            else "draw"
        ),
        "cubes": state.cubes,
        "retreat_player": state.retreat_player,
        "turns": state.turn,
        "assistant_decisions": [
            decision
            for decision in decisions
            if decision["player"] == assistant_player
        ],
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(match, ensure_ascii=False) + "\n")
    print("\nRESULT")
    print(json.dumps(match, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
