"""Gym-style environment over the rules engine.

The environment is intentionally small and dependency-free: the observation is
a plain dict and :meth:`SnapEnv.legal_actions` returns :class:`Action` objects.
The ML tensorizer consumes the dict directly, and the live client produces the
same shape from ``GameState.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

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
    location_def_ids: tuple[str, ...] | None = None
    location_pool: tuple[str, ...] | None = None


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
            location_def_ids=self.config.location_def_ids,
            location_pool=self.config.location_pool,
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
        energy = state.players[player].energy
        for eid in state.players[player].hand:
            if state.cost_of(eid) > energy:
                continue
            for location in range(BOARD_LOCATIONS):
                if state.lane_capacity_reached(player, location):
                    continue
                if state.can_play(player, eid, location):
                    actions.append(Action.play(eid, location, state.cards[eid].def_id))
        actions.append(Action.end_turn())
        if self._snap_available(player):
            actions.append(Action.snap())
        if self._retreat_available(player):
            actions.append(Action.retreat())
        actions.extend(self._activate_actions(player, state))
        actions.extend(self._move_actions(player, state))
        if self._autoplay_required(player, state):
            if state.players[player].flags.get("auto_acted_turn") == (
                state.turn
            ):
                return [Action.end_turn()]
            plays = [
                action
                for action in actions
                if action.type is ActionType.PLAY
            ]
            if plays:
                cached = state.players[player].flags.get(
                    "autoplay_action"
                )
                if (
                    isinstance(cached, dict)
                    and cached.get("turn") == state.turn
                    and cached.get("action") in plays
                ):
                    return [cached["action"]]
                selected = state.rng.choice(plays)
                state.players[player].flags["autoplay_action"] = {
                    "turn": state.turn,
                    "action": selected,
                }
                return [selected]
            return [Action.end_turn()]
        return actions

    def _activate_actions(
        self,
        player: int,
        state: MatchState,
    ) -> list[Action]:
        return [
            Action.activate(eid, state.cards[eid].def_id)
            for eid in list(state.all_board_cards())
            if state.can_activate(player, eid)
        ]

    def _move_actions(
        self,
        player: int,
        state: MatchState,
    ) -> list[Action]:
        actions: list[Action] = []
        for eid in list(state.all_board_cards()):
            card = state.cards[eid]
            if card.owner != player:
                continue
            destinations: set[int] = set()
            if card.moves_this_turn < state.movable_limit(eid):
                destinations.update(state.move_destinations(eid))
            if self._roxxon_active() and state.players[player].energy >= 1:
                destinations.update(
                    destination
                    for destination in range(BOARD_LOCATIONS)
                    if destination != card.location
                    and not state.lane_capacity_reached(
                        player, destination
                    )
                )
            for destination in sorted(destinations):
                actions.append(Action.move(eid, destination))
        return actions

    def _autoplay_required(self, player: int, state: MatchState) -> bool:
        if any(
            state.location_effect(location, "location_ego_autoplay")
            for location in range(BOARD_LOCATIONS)
        ):
            return True
        return (
            state.turn % 2 == 0
            and bool(
                state.players[player].flags.get(
                    "agatha_autoplay_even_turns"
                )
            )
        )

    def _roxxon_active(self) -> bool:
        state = self._require_state()
        return any(
            state.location_effect(
                location, "location_move_for_one_energy"
            )
            for location in range(BOARD_LOCATIONS)
        )

    def _snap_available(self, player: int) -> bool:
        state = self._require_state()
        if state.finished or state.turn <= 0:
            return False
        if state.players[player].flags.get("skip_turn"):
            return False
        for location in range(BOARD_LOCATIONS):
            effect = state.location_effect(
                location, "location_prevent_snap_after_turn"
            )
            if effect and state.turn > int(effect.get("turn", 99)):
                return False
        if self.config.rules.one_snap_per_player and state.players[player].snaps >= 1:
            return False
        return True

    def _retreat_available(self, player: int) -> bool:
        state = self._require_state()
        if state.finished:
            return False
        if state.players[player].flags.get("skip_turn"):
            return False
        for location in range(BOARD_LOCATIONS):
            effect = state.location_effect(
                location, "location_prevent_retreat_after_turn"
            )
            if effect and state.turn > int(effect.get("turn", 99)):
                return False
        return not state.finished

    def step(
        self,
        action: Action,
        *,
        known_legal: Sequence[Action] | None = None,
    ) -> StepResult:
        state = self._require_state()
        if state.finished:
            raise RuntimeError("step() called on a finished match")
        player = self.current_player
        if player < 0:
            raise RuntimeError("no player can act")

        if state.pending_choices:
            legal = (
                list(known_legal)
                if known_legal is not None
                else self.legal_actions()
            )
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

        legal = (
            list(known_legal)
            if known_legal is not None
            else self.legal_actions()
        )
        if action not in legal:
            raise ValueError(f"illegal action {action} for player {player}")

        info: dict[str, Any] = {"player": player, "turn": state.turn}
        if action.type is ActionType.RETREAT:
            shared_retreat = any(
                state.location_effect(
                    location, "location_shared_retreat_win"
                )
                for location in range(BOARD_LOCATIONS)
            )
            if (
                shared_retreat
                and state.retreat_player is not None
                and state.retreat_player != player
            ):
                state.flags["both_players_win"] = True
                state.finish(resolve_end_effects=False)
                state.winner = None
                state.cubes = 0
            elif shared_retreat and state.retreat_player is None:
                state.retreat_player = player
                state.players[player].retreated = True
                state.players[player].done = True
                state.flags["to_act"] = 1 - player
            else:
                state.retreat_player = player
                state.finish(resolve_end_effects=False)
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
            if self._autoplay_required(player, state):
                state.players[player].flags["auto_acted_turn"] = state.turn
            state.flags["to_act"] = 1 - player
        elif action.type is ActionType.MOVE:
            assert action.card_eid is not None and action.location is not None
            moved = state.cards[action.card_eid]
            paid_move = (
                self._roxxon_active()
                and moved.moves_this_turn >= state.movable_limit(action.card_eid)
            )
            if paid_move:
                if state.players[player].energy < 1:
                    raise ValueError("Roxxon Plaza move requires 1 Energy")
                state.players[player].energy -= 1
            state.move_card(action.card_eid, action.location)
            state.flags["to_act"] = 1 - player
        elif action.type is ActionType.ACTIVATE:
            assert action.card_eid is not None
            state.activate_card(player, action.card_eid)
            state.flags["to_act"] = 1 - player
        else:  # pragma: no cover - exhaustive enum
            raise ValueError(f"unsupported action type: {action.type}")

        if (
            not state.finished
            and state.retreat_player is not None
            and player != state.retreat_player
            and action.type is not ActionType.RETREAT
            and any(
                state.location_effect(
                    location, "location_shared_retreat_win"
                )
                for location in range(BOARD_LOCATIONS)
            )
        ):
            state.finish(resolve_end_effects=False)

        if not state.finished and all(p.done for p in state.players):
            resolve_turn(state, self.config.rules)
            state.flags["to_act"] = 0 if state.players[0].priority else 1

        self._episode_steps += 1
        done = state.finished or self._episode_steps >= self.config.max_steps
        if self._episode_steps >= self.config.max_steps and not state.finished:
            state.finish(resolve_end_effects=False)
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
        sees_own_deck_top = any(
            state.cards[eid].owner == player
            and state.is_ability_active(eid)
            and any(
                static.get("op") == "see_own_deck_top"
                for static in state._spec_of(eid).statics
            )
            for eid in state.players[player].lanes[0]
            + state.players[player].lanes[1]
            + state.players[player].lanes[2]
        )
        sees_opponent_plays = state.turn == 5 and any(
            state.cards[eid].owner == player
            and state.is_ability_active(eid)
            and any(
                static.get("op") == "see_opponent_plays_on_turn"
                and int(static.get("turn", -1)) == state.turn
                for static in state._spec_of(eid).statics
            )
            for eid in state.players[player].lanes[0]
            + state.players[player].lanes[1]
            + state.players[player].lanes[2]
        )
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
            "special_state": self._special_state(state, player),
            "hand": [
                {
                    "eid": eid,
                    "def_id": state.cards[eid].def_id,
                    "cost": state.cost_of(eid),
                    "initial_cost": state.declared_cost(eid),
                    "power": (
                        state.card_power(eid)
                        if state.cards[eid].zone == "board"
                        else state._spec_of(eid).power
                        + state.cards[eid].power_delta
                    ),
                    "copied_def_id": state.cards[eid].copied_def_id,
                    "quickdraw": state.is_quickdraw_active(eid),
                    "herald_eid": state.cards[eid].flags.get("herald_eid"),
                    "galactus_bonus_power": int(
                        state.cards[eid].flags.get(
                            "galactus_bonus_power",
                            0,
                        )
                        or 0
                    ),
                }
                for eid in state.players[player].hand
            ],
            "deck": sorted(state.cards[eid].def_id for eid in state.players[player].deck),
            "own_deck_top": (
                state.cards[state.players[player].deck[0]].def_id
                if sees_own_deck_top and state.players[player].deck
                else None
            ),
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
                            "cost": state.cost_of(eid),
                            "initial_cost": state.declared_cost(eid),
                            "power": state.card_power(eid),
                            "revealed": state.cards[eid].revealed,
                            "ability_removed": state.cards[eid].no_ability,
                            "copied_def_id": state.cards[eid].copied_def_id,
                            "herald_eid": state.cards[eid].flags.get(
                                "herald_eid"
                            ),
                            "galactus_bonus_power": int(
                                state.cards[eid].flags.get(
                                    "galactus_bonus_power",
                                    0,
                                )
                                or 0
                            ),
                            "turn_resolved": state.cards[eid].turn_resolved,
                            "slot_index": state.cards[eid].slot_index,
                            "resolution_order": state.cards[
                                eid
                            ].latest_resolution_order,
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
                {
                    "def_id": (
                        loc.def_id
                        if loc.revealed
                        or state.players[player].flags.get(
                            "see_unrevealed_locations"
                        )
                        else "Unknown"
                    ),
                    "revealed": loc.revealed,
                    "revealed_turn": loc.revealed_turn,
                    "hot": loc.def_id
                    in set(state.flags.get("hot_locations", ())),
                }
                for loc in state.locations
            ],
            "discard": [state.cards[eid].def_id for eid in state.players[player].discard],
            "opponent_revealed": [
                state.cards[eid].def_id
                for eid in state.all_board_cards()
                if state.cards[eid].owner == opponent and state.cards[eid].revealed
            ],
            "opponent_staged": (
                [
                    {
                        "eid": eid,
                        "def_id": state.cards[eid].def_id,
                        "location": state.cards[eid].location,
                    }
                    for eid in state.players[opponent].plays_in_order
                ]
                if sees_opponent_plays
                else []
            ),
            "history": list(state.log[-12:]),
            "visibility": {
                "opponent_hand_visible": False,
                "opponent_deck_order_visible": False,
                "own_hand_visible": True,
                "own_deck_order_known": False,
                "own_deck_top_visible": sees_own_deck_top,
                "opponent_staged_visible": sees_opponent_plays,
            },
        }
        dynamic_actions = (
            []
            if state.pending_choices
            or self._autoplay_required(player, state)
            else [
                *self._move_actions(player, state),
                *self._activate_actions(player, state),
            ]
        )
        observation["available_moves"] = [
            {"eid": action.card_eid, "location": action.location}
            for action in dynamic_actions
            if action.type is ActionType.MOVE
        ]
        observation["available_activates"] = [
            {"eid": action.card_eid, "def_id": action.card_def_id}
            for action in dynamic_actions
            if action.type is ActionType.ACTIVATE
        ]
        if state.pending_choices:
            choice = state.pending_choices[0]
            observation["pending_choice"] = {
                "player": choice.player,
                "prompt": choice.prompt,
                "op": choice.op,
                "candidates": list(choice.candidates),
                "allow_skip": choice.allow_skip,
                "location": choice.location,
                "params": dict(choice.params),
            }
        return observation

    @staticmethod
    def _special_state(
        state,
        player: int,
    ) -> dict[str, Any]:
        flags = state.players[player].flags
        nico = flags.get("nico_spell_pending")
        if not isinstance(nico, Mapping):
            state.refresh_nico_spells(player)
            nico_eid = next(
                (
                    eid
                    for eid in state.players[player].hand
                    if state.cards[eid].def_id == "NicoMinoru"
                ),
                None,
            )
            if nico_eid is not None:
                nico = {
                    "source_eid": nico_eid,
                    "spell": flags["nico_hand_spells"][nico_eid],
                }
        return {
            "nico": (
                {
                    "source_eid": int(nico["source_eid"]),
                    "spell": int(nico["spell"]),
                }
                if isinstance(nico, Mapping)
                and nico.get("source_eid") is not None
                and nico.get("spell") is not None
                else None
            ),
            "thanos": {
                "quickdraw": bool(
                    flags.get("thanos_infinity_quickdraw", False)
                ),
                "loaded_shots": [
                    str(shot)
                    for shot in flags.get("loaded_infinity_shots", ())
                ],
            },
        }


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
