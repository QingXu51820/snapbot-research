"""Gym-style environment over the rules engine.

The environment is intentionally small and dependency-free: the observation is
a plain dict and :meth:`SnapEnv.legal_actions` returns :class:`Action` objects.
The ML tensorizer consumes the dict directly, and the live client produces the
same shape from ``GameState.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from snapbot.cards import Registry, default_registry
from snapbot.engine.rules import RuleSpec, new_match, resolve_turn
from snapbot.engine.state import BOARD_LOCATIONS, MatchState
from snapbot.types import Action, ActionType


@dataclass
class MatchConfig:
    deck0: tuple[str, ...]
    deck1: tuple[str, ...]
    seed: int = 0
    rules: RuleSpec = field(default_factory=RuleSpec)
    registry: Registry | None = None
    max_steps: int = 256


@dataclass
class StepResult:
    observation: dict[str, Any]
    reward: float
    done: bool
    info: dict[str, Any]


class SnapEnv:
    def __init__(self, config: MatchConfig):
        self.config = config
        self.registry = config.registry or default_registry()
        self.state: MatchState | None = None
        self._episode_steps = 0

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> dict[str, Any]:
        seed = self.config.seed if seed is None else seed
        self.state = new_match(
            self.config.deck0,
            self.config.deck1,
            seed=seed,
            registry=self.registry,
            rules=self.config.rules,
        )
        self._episode_steps = 0
        return self.observation()

    @property
    def current_player(self) -> int:
        assert self.state is not None
        if self.state.pending_choices:
            return self.state.pending_choices[0].player
        pending = [index for index in range(2) if not self.state.players[index].done]
        if not pending:
            return -1
        if len(pending) == 1:
            return pending[0]
        to_act = int(self.state.flags.get("to_act", 0))
        return to_act if to_act in pending else pending[0]

    def legal_actions(self) -> list[Action]:
        state = self._require_state()
        if state.finished:
            return []
        if state.pending_choices:
            choice = state.pending_choices[0]
            actions = [Action.choose(eid) for eid in choice.candidates]
            if choice.allow_skip:
                actions.append(Action.choose(-1))
            return actions
        player = self.current_player
        if player < 0:
            return []
        actions: list[Action] = []
        for eid in state.players[player].hand:
            for location in range(BOARD_LOCATIONS):
                if state.can_play(player, eid, location):
                    actions.append(Action.play(eid, location, state.cards[eid].def_id))
        actions.append(Action.end_turn())
        if self._snap_available(player):
            actions.append(Action.snap())
        if self._retreat_available(player):
            actions.append(Action.retreat())
        for eid in list(state.all_board_cards()):
            card = state.cards[eid]
            if card.owner != player or card.moves_this_turn >= state.movable_limit(eid):
                continue
            for destination in state.move_destinations(eid):
                actions.append(Action.move(eid, destination))
        return actions

    def _snap_available(self, player: int) -> bool:
        state = self._require_state()
        if state.finished or state.turn <= 0:
            return False
        if self.config.rules.one_snap_per_player and state.players[player].snaps >= 1:
            return False
        return True

    def _retreat_available(self, player: int) -> bool:
        state = self._require_state()
        return not state.finished

    def step(self, action: Action) -> StepResult:
        state = self._require_state()
        if state.finished:
            raise RuntimeError("step() called on a finished match")
        player = self.current_player
        if player < 0:
            raise RuntimeError("no player can act")

        if state.pending_choices:
            legal = self.legal_actions()
            if action not in legal:
                raise ValueError(f"illegal choice {action} for player {player}")
            target = None if action.card_eid == -1 else action.card_eid
            resolved = state.resolve_choice(player=player, target_eid=target)
            self._episode_steps += 1
            return StepResult(
                self.observation(),
                0.0,
                False,
                {"player": player, "turn": state.turn, "resolved": resolved},
            )

        legal = self.legal_actions()
        if action not in legal:
            raise ValueError(f"illegal action {action} for player {player}")

        info: dict[str, Any] = {"player": player, "turn": state.turn}
        if action.type is ActionType.RETREAT:
            state.retreat_player = player
            state.finish()
        elif action.type is ActionType.SNAP:
            state.players[player].snaps += 1
            state.players[player].snapped_turns.append(state.turn)
            state.stake_snaps += 1
            state.flags["to_act"] = 1 - player
        elif action.type is ActionType.END_TURN:
            state.players[player].done = True
            state.flags["to_act"] = 1 - player
        elif action.type is ActionType.PLAY:
            assert action.card_eid is not None and action.location is not None
            self._apply_pending_on_play(player, action.card_eid, action.location)
            state.play_card(player, action.card_eid, action.location)
            self.apply_deferred_moves()
            state.flags["to_act"] = 1 - player
        elif action.type is ActionType.MOVE:
            assert action.card_eid is not None and action.location is not None
            state.move_card(action.card_eid, action.location)
            state.flags["to_act"] = 1 - player
        else:  # pragma: no cover - exhaustive enum
            raise ValueError(f"unsupported action type: {action.type}")

        if not state.finished and all(p.done for p in state.players):
            resolve_turn(state, self.config.rules)
            state.flags["to_act"] = 0 if state.players[0].priority else 1

        self._episode_steps += 1
        done = state.finished or self._episode_steps >= self.config.max_steps
        if self._episode_steps >= self.config.max_steps and not state.finished:
            state.finish()
            info["truncated"] = True
        reward = 0.0
        if done:
            reward = self._terminal_reward(player)
            info["winner"] = state.winner
            info["cubes"] = state.cubes
        return StepResult(self.observation(), reward, done, info)

    def _apply_pending_on_play(self, player: int, eid: int, location: int) -> None:
        state = self._require_state()
        flags = state.players[player].flags
        bonus = int(flags.pop("next_card_power", 0) or 0)
        if bonus:
            state.cards[eid].power_delta += bonus
        move_left = bool(flags.pop("next_card_move_left", False))
        # Hawkeye-style watched locations resolve when a card lands there.
        for other in list(state.players[player].lanes[location]) + [eid]:
            watch = state.cards[other].flags.get("watch")
            if watch and watch.get("turn") == state.turn and watch.get("location") == location:
                state.cards[other].power_delta += int(watch.get("amount", 0))
                state.cards[other].flags.pop("watch", None)
        if move_left and location - 1 >= 0 and not state.is_immovable(eid):
            # Move after the card is on the board; defer to the play itself.
            state.flags.setdefault("deferred_moves", []).append((eid, location - 1))
        state.invalidate_power()

    def _terminal_reward(self, player: int) -> float:
        state = self._require_state()
        if state.winner is None:
            return 0.0
        cubes = float(state.cubes or 0)
        return cubes if state.winner == player else -cubes

    def _require_state(self) -> MatchState:
        if self.state is None:
            raise RuntimeError("call reset() first")
        return self.state

    def apply_deferred_moves(self) -> None:
        state = self._require_state()
        pending = list(state.flags.pop("deferred_moves", []))
        for eid, location in pending:
            if state.cards[eid].zone == "board":
                state.move_card(eid, location)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def observation(self) -> dict[str, Any]:
        state = self._require_state()
        player = self.current_player if self.current_player >= 0 else 0
        opponent = 1 - player
        observation = {
            "match_id": f"engine-{state.seed}",
            "turn": state.turn,
            "total_turns": state.total_turns,
            "player": player,
            "finished": state.finished,
            "winner": state.winner,
            "energy": state.players[player].energy,
            "max_energy": state.players[player].max_energy,
            "stake": state.current_stake(),
            "priority": state.players[player].priority,
            "snaps_left": 0 if state.players[player].snaps >= 1 else 1,
            "hand": [
                {
                    "eid": eid,
                    "def_id": state.cards[eid].def_id,
                    "cost": state.cost_of(eid),
                    "power": self.registry.card(state.cards[eid].def_id).power,
                }
                for eid in state.players[player].hand
            ],
            "deck": sorted(state.cards[eid].def_id for eid in state.players[player].deck),
            "deck_count": len(state.players[player].deck),
            "hand_count": len(state.players[player].hand),
            "opponent_hand_count": len(state.players[opponent].hand),
            "opponent_deck_count": len(state.players[opponent].deck),
            "opponent_snaps": state.players[opponent].snaps,
            "board": [
                [
                    [
                        {
                            "eid": eid,
                            "def_id": state.cards[eid].def_id,
                            "power": state.card_power(eid),
                            "revealed": state.cards[eid].revealed,
                            "turn_resolved": state.cards[eid].turn_resolved,
                        }
                        for eid in state.players[player if owner == 0 else opponent].lanes[location]
                    ]
                    for location in range(BOARD_LOCATIONS)
                ]
                for owner in range(2)
            ],
            "lane_power": [
                [state.lane_power(player if owner == 0 else opponent, loc) for loc in range(BOARD_LOCATIONS)]
                for owner in range(2)
            ],
            "locations": [
                {"def_id": loc.def_id, "revealed": loc.revealed} for loc in state.locations
            ],
            "discard": [state.cards[eid].def_id for eid in state.players[player].discard],
            "opponent_revealed": [
                state.cards[eid].def_id
                for eid in state.all_board_cards()
                if state.cards[eid].owner == opponent and state.cards[eid].revealed
            ],
            "history": list(state.log),
            "visibility": {
                "opponent_hand_visible": False,
                "opponent_deck_order_visible": False,
                "own_hand_visible": True,
                "own_deck_order_known": False,
            },
        }
        observation["available_moves"] = [
            {"eid": action.card_eid, "location": action.location}
            for action in self.legal_actions()
            if action.type is ActionType.MOVE
        ]
        if state.pending_choices:
            choice = state.pending_choices[0]
            observation["pending_choice"] = {
                "player": choice.player,
                "prompt": choice.prompt,
                "op": choice.op,
                "candidates": list(choice.candidates),
                "allow_skip": choice.allow_skip,
            }
        return observation


def default_deck(registry: Registry | None = None) -> list[str]:
    """A legal 12-card starter deck using only implemented cards."""

    registry = registry or default_registry()
    preferred = [
        "MistyKnight",
        "Hawkeye",
        "SquirrelGirl",
        "AntMan",
        "Angela",
        "Armor",
        "Bishop",
        "CaptainAmerica",
        "Punisher",
        "Gamora",
        "IronMan",
        "Hulk",
    ]
    deck = [name for name in preferred if registry.try_card(name) is not None]
    if len(deck) < 12:
        for key, spec in sorted(registry.cards.items()):
            if spec.token or spec.card_def_id in deck:
                continue
            deck.append(spec.card_def_id)
            if len(deck) >= 12:
                break
    return deck[:12]


def run_random_episode(config: MatchConfig, policy_seed: int = 0) -> dict[str, Any]:
    import random

    env = SnapEnv(config)
    env.reset()
    rng = random.Random(policy_seed)
    while True:
        legal = env.legal_actions()
        if not legal:
            break
        result = env.step(rng.choice(legal))
        if result.done:
            return {"winner": env.state.winner if env.state else None, "cubes": env.state.cubes if env.state else 0}
    return {"winner": None, "cubes": 0}


def deck_from_names(names: Sequence[str], registry: Registry | None = None) -> list[str]:
    registry = registry or default_registry()
    resolved = []
    for name in names:
        spec = registry.card(name)
        resolved.append(spec.card_def_id)
    return resolved
