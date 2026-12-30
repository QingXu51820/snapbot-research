from __future__ import annotations

from snapbot.cards import default_registry
from snapbot.cards.registry import Registry
from snapbot.catalog import CatalogStore
from snapbot.paths import DATA_DIR
from snapbot.engine.simulation import (
    FULL_SIMULATION_FEATURES,
    clone_match_state,
    match_state_from_observation,
)
from snapbot.engine.effects import run_effects
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.engine.rules import apply_location_reveal, resolve_turn
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.live.control import observation_for_policy
from snapbot.live.observation import GameObservation, LivePhase
from snapbot.ml.full_simulation_preview import (
    FULL_SIMULATION_PREVIEW_FEATURES,
    encode_full_simulation_previews,
    full_simulation_feature,
)
from snapbot.ml.dataset import stack_sample_arrays
from snapbot.ml.model import ModelConfig, SnapPolicy, batch_from_samples
from snapbot.ml.tensorizer import encode_observation
from snapbot.types import ActionType


def _registry() -> Registry:
    return Registry.from_json(
        [
            {
                "card_def_id": "TestAfflict",
                "name": "Test Afflict",
                "cost": 1,
                "power": 2,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "afflict_random_enemy_here",
                                "amount": -3,
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "BigEnemy",
                "name": "Big Enemy",
                "cost": 6,
                "power": 12,
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins"}],
    )


def _observation() -> dict:
    return {
        "turn": 2,
        "total_turns": 6,
        "player": 0,
        "energy": 1,
        "max_energy": 2,
        "stake": 1,
        "priority": False,
        "snaps_left": 1,
        "hand": [
            {
                "eid": 50,
                "def_id": "TestAfflict",
                "cost": 1,
                "initial_cost": 1,
                "power": 2,
            }
        ],
        "hand_count": 1,
        "deck": ["BigEnemy", "BigEnemy"],
        "deck_count": 2,
        "opponent_hand_count": 1,
        "opponent_deck_count": 2,
        "board": [
            [[], [], []],
            [
                [
                    {
                        "eid": 70,
                        "def_id": "BigEnemy",
                        "initial_cost": 6,
                        "power": 12,
                        "revealed": True,
                        "ability_removed": False,
                        "slot_index": 0,
                    }
                ],
                [],
                [],
            ],
        ],
        "lane_power": [[0, 0, 0], [12, 0, 0]],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
        ],
        "history": [],
        "available_moves": [],
        "available_activates": [],
    }


def test_clone_match_state_is_independent_but_shares_registry() -> None:
    registry = _registry()
    state = match_state_from_observation(_observation(), registry=registry)
    clone = clone_match_state(state)
    first_eid = next(iter(state.cards))
    original_def = state.cards[first_eid].def_id

    clone.players[0].energy = 99
    clone.cards[first_eid].def_id = "BigEnemy"

    assert state.players[0].energy == 1
    assert state.cards[first_eid].def_id == original_def
    assert clone.registry is registry


def test_full_simulation_sees_non_previewed_effect_outcome_exactly() -> None:
    registry = _registry()
    rows = encode_full_simulation_previews(
        _observation(),
        registry=registry,
    )

    assert FULL_SIMULATION_PREVIEW_FEATURES == FULL_SIMULATION_FEATURES == 64
    play_lane0 = rows[0]
    assert play_lane0[full_simulation_feature("sim_completed")] == 1.0
    assert play_lane0[full_simulation_feature("sim_error")] == 0.0
    assert play_lane0[full_simulation_feature("sim_opp_lane0_power")] == 0.45
    assert play_lane0[
        full_simulation_feature("sim_opp_total_power_delta")
    ] == -0.15
    assert play_lane0[full_simulation_feature("sim_hidden_information")] == 1.0


def test_full_simulation_resolves_pending_buff_choice() -> None:
    registry = _registry()
    observation = {
        "turn": 3,
        "total_turns": 6,
        "player": 0,
        "energy": 0,
        "max_energy": 3,
        "stake": 1,
        "hand": [],
        "deck": [],
        "deck_count": 0,
        "opponent_hand_count": 0,
        "opponent_deck_count": 0,
        "board": [
            [
                [
                    {
                        "eid": 7,
                        "def_id": "TestAfflict",
                        "initial_cost": 1,
                        "power": 2,
                        "revealed": True,
                        "ability_removed": False,
                        "slot_index": 0,
                    }
                ],
                [],
                [],
            ],
            [[], [], []],
        ],
        "lane_power": [[2, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
        ],
        "pending_choice": {
            "player": 0,
            "prompt": "Choose a card",
            "op": "buff",
            "candidates": [7],
            "allow_skip": False,
            "params": {"amount": 2},
        },
        "history": [],
        "available_moves": [],
        "available_activates": [],
    }

    rows = encode_full_simulation_previews(
        observation,
        registry=registry,
    )

    assert rows.shape == (1, 64)
    assert rows[0, full_simulation_feature("sim_completed")] == 1.0
    assert rows[0, full_simulation_feature("sim_own_lane0_power")] == 0.2


def test_full_simulation_mode_replaces_legacy_preview_in_tensorizer() -> None:
    registry = _registry()
    encoded = encode_observation(
        _observation(),
        registry=registry,
        preview_mode="full_simulation",
    )

    assert encoded["preview_features"].shape[1] == 64
    assert encoded["preview_features"][0, 0] == 1.0
    assert (
        ModelConfig(
            vocab_size=10,
            preview_mode="full_simulation",
        ).preview_feature_count()
        == 64
    )
    model = SnapPolicy(
        ModelConfig(
            vocab_size=int(encoded["token_ids"].max()) + 64,
            d_model=16,
            layers=1,
            heads=2,
            preview_mode="full_simulation",
        )
    )
    logits, value = model(batch_from_samples([encoded]))
    assert logits.shape[0] == 1
    assert value.shape == (1,)
    stacked = stack_sample_arrays([encoded, encoded])
    assert stacked["preview_features"].shape[-1] == 64


def test_training_and_live_policy_observation_contract_matches() -> None:
    registry = default_registry()
    deck = tuple(default_deck(registry))
    config = MatchConfig(
        deck0=deck,
        deck1=deck,
        seed=3,
        registry=registry,
        location_def_ids=("Ruins",),
    )
    env = SnapEnv(config)
    training = env.reset(seed=3)
    for _ in range(20):
        actions = env.legal_actions()
        plays = [
            action
            for action in actions
            if action.type is ActionType.PLAY
        ]
        action = (
            plays[0]
            if plays
            else next(
                action
                for action in actions
                if action.type is ActionType.END_TURN
            )
        )
        result = env.step(action)
        training = result.observation
        if any(training["board"][0]) and training["hand"]:
            break

    live_source = GameObservation(
        "snapshot",
        1,
        LivePhase.IN_MATCH,
        match_id=str(training.get("match_id", "")),
        turn=training["turn"],
        energy=training["energy"],
        max_energy=training["max_energy"],
        stake=training["stake"],
        hand=list(training["hand"]),
        deck=list(training["deck"]),
        board=training["board"],
        locations=training["locations"],
        history=list(training["history"]),
        opponent_hand_count=training["opponent_hand_count"],
        opponent_deck_count=training["opponent_deck_count"],
    )
    live = observation_for_policy(live_source, registry=registry)

    assert set(training) <= set(live)
    if training["hand"]:
        assert set(training["hand"][0]) <= set(live["hand"][0])
    training_board = next(
        card
        for owner in training["board"]
        for lane in owner
        for card in lane
    )
    live_board = next(
        card
        for owner in live["board"]
        for lane in owner
        for card in lane
    )
    assert set(training_board) <= set(live_board)
    assert set(training["locations"][0]) <= set(live["locations"][0])


def test_full_simulation_executes_every_active_location() -> None:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    assert snapshot is not None
    registry = default_registry().from_snapshot(snapshot)

    for spec in registry.locations.values():
        observation = {
            "turn": 3,
            "total_turns": 6,
            "player": 0,
            "energy": 2,
            "max_energy": 3,
            "stake": 1,
            "priority": False,
            "snaps_left": 1,
            "hand": [
                {
                    "eid": 50,
                    "def_id": "MistyKnight",
                    "cost": 1,
                    "initial_cost": 1,
                    "power": 2,
                }
            ],
            "hand_count": 1,
            "deck": ["Hulk", "IronMan"],
            "deck_count": 2,
            "opponent_hand_count": 2,
            "opponent_deck_count": 2,
            "board": [
                [[], [], []],
                [[], [], []],
            ],
            "lane_power": [[0, 0, 0], [0, 0, 0]],
            "locations": [
                {"def_id": spec.def_id, "revealed": True},
                {"def_id": "Ruins", "revealed": True},
                {"def_id": "Ruins", "revealed": True},
            ],
            "history": [],
            "available_moves": [],
            "available_activates": [],
        }
        rows = encode_full_simulation_previews(
            observation,
            registry=registry,
        )
        assert rows.shape[1] == FULL_SIMULATION_FEATURES
        assert rows[:, full_simulation_feature("sim_error")].sum() == 0.0
        assert rows[0, full_simulation_feature("sim_completed")] == 1.0


def test_full_simulation_tracks_galactus_herald_and_total_projected_bonus() -> None:
    registry = default_registry()
    observation = {
        "turn": 1,
        "total_turns": 6,
        "player": 0,
        "energy": 0,
        "max_energy": 1,
        "stake": 1,
        "priority": False,
        "snaps_left": 1,
        "hand": [
            {
                "eid": 50,
                "def_id": "GalactusFirstSteps",
                "cost": 6,
                "initial_cost": 6,
                "power": 11,
                "herald_eid": 70,
                "galactus_bonus_power": 0,
            }
        ],
        "hand_count": 1,
        "deck": [],
        "deck_count": 0,
        "opponent_hand_count": 1,
        "opponent_deck_count": 1,
        "board": [
            [
                [],
                [
                    {
                        "eid": 70,
                        "def_id": "Hulk",
                        "initial_cost": 6,
                        "cost": 6,
                        "power": 12,
                        "revealed": True,
                        "ability_removed": False,
                        "slot_index": 0,
                    }
                ],
                [],
            ],
            [
                [],
                [
                    {
                        "eid": 80,
                        "def_id": "MistyKnight",
                        "initial_cost": 1,
                        "cost": 1,
                        "power": 2,
                        "revealed": True,
                        "ability_removed": False,
                        "slot_index": 0,
                    }
                ],
                [],
            ],
        ],
        "lane_power": [[0, 12, 0], [0, 2, 0]],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
        ],
        "history": [],
        "available_moves": [],
        "available_activates": [],
    }

    rows = encode_full_simulation_previews(
        observation,
        registry=registry,
    )
    end_turn_index = 36

    assert rows[end_turn_index, full_simulation_feature("sim_error")] == 0.0
    assert (
        rows[
            end_turn_index,
            full_simulation_feature("sim_galactus_herald_active"),
        ]
        == 1.0
    )
    assert (
        rows[
            end_turn_index,
            full_simulation_feature("sim_galactus_herald_lane_won"),
        ]
        == 1.0
    )
    assert rows[
        end_turn_index,
        full_simulation_feature("sim_galactus_projected_total_bonus"),
    ] == 1.0
    assert (
        rows[
            end_turn_index,
            full_simulation_feature("sim_galactus_herald_survives"),
        ]
        == 1.0
    )


def _snapshot_registry() -> Registry:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    assert snapshot is not None
    return default_registry().from_snapshot(snapshot)


def _match_state(registry: Registry) -> MatchState:
    state = MatchState(seed=5, registry=registry)
    state.turn = 3
    state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    state.players[1].done = True
    state.flags["to_act"] = 0
    return state


def _place_revealed(
    state: MatchState,
    def_id: str,
    *,
    owner: int,
    location: int,
) -> int:
    eid = state.new_card(def_id, owner, "board", location=location)
    state.cards[eid].revealed = True
    state.cards[eid].turn_resolved = state.turn
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    return eid


def _observation_from_state(state: MatchState) -> dict:
    env = SnapEnv(
        MatchConfig(
            deck0=(),
            deck1=(),
            seed=state.seed,
            registry=state.registry,
        )
    )
    env.state = state
    env._episode_steps = 0
    return env.observation()


def test_pulled_cards_execute_on_reveal_through_real_resolution() -> None:
    registry = _snapshot_registry()

    jubilee_state = _match_state(registry)
    jubilee = _place_revealed(
        jubilee_state, "Jubilee", owner=0, location=0
    )
    enemy = _place_revealed(
        jubilee_state, "Hulk", owner=1, location=0
    )
    top = jubilee_state.new_card("FinFangFoom", 0, "deck")
    jubilee_state.players[0].deck.append(top)
    run_effects(
        jubilee_state,
        jubilee,
        "on_reveal",
        location=0,
        player=0,
    )
    pulled = next(
        eid
        for eid in jubilee_state.players[0].lanes[0]
        if jubilee_state.cards[eid].def_id == "FinFangFoom"
    )
    assert jubilee_state.card_power(pulled) == (
        registry.card("FinFangFoom").power
        + jubilee_state.card_power(enemy)
    )

    dragon_state = _match_state(registry)
    dragon = _place_revealed(
        dragon_state, "DragonLord", owner=0, location=1
    )
    enemy = _place_revealed(
        dragon_state, "Hulk", owner=1, location=1
    )
    foom = dragon_state.new_card("FinFangFoom", 0, "hand")
    dragon_state.players[0].hand.append(foom)
    run_effects(
        dragon_state,
        dragon,
        "on_reveal",
        location=1,
        player=0,
    )
    assert dragon_state.card_power(foom) == (
        registry.card("FinFangFoom").power
        + dragon_state.card_power(enemy)
    )


def test_observation_reconstruction_preserves_effective_stats_and_state() -> None:
    registry = _snapshot_registry()

    aura_state = _match_state(registry)
    _place_revealed(aura_state, "Excalibur", owner=0, location=0)
    foom = _place_revealed(
        aura_state, "FinFangFoom", owner=0, location=1
    )
    rebuilt = match_state_from_observation(
        _observation_from_state(aura_state),
        registry,
        seed=0,
    )
    rebuilt_foom = next(
        eid
        for eid in rebuilt.players[0].lanes[1]
        if rebuilt.cards[eid].def_id == "FinFangFoom"
    )
    assert rebuilt.card_power(rebuilt_foom) == aura_state.card_power(foom)
    assert rebuilt.lane_power(0, 1) == aura_state.lane_power(0, 1)

    monstro_state = _match_state(registry)
    top = monstro_state.new_card("FinFangFoom", 0, "deck")
    monstro_state.players[0].deck.append(top)
    monstro = monstro_state.new_card("MonstroOctopus", 0, "hand")
    monstro_state.players[0].hand.append(monstro)
    rebuilt = match_state_from_observation(
        _observation_from_state(monstro_state),
        registry,
        seed=0,
    )
    rebuilt_monstro = next(
        eid
        for eid in rebuilt.players[0].hand
        if rebuilt.cards[eid].def_id == "MonstroOctopus"
    )
    assert rebuilt.cost_of(rebuilt_monstro) == monstro_state.cost_of(monstro)

    doom_state = _match_state(registry)
    _place_revealed(doom_state, "Hulk", owner=0, location=0)
    doom = _place_revealed(
        doom_state, "DrDoomDoomsday", owner=0, location=0
    )
    doom_state.cards[doom].copied_def_id = "IronMan"
    doom_state.invalidate_power()
    rebuilt = match_state_from_observation(
        _observation_from_state(doom_state),
        registry,
        seed=0,
    )
    rebuilt_doom = next(
        eid
        for eid in rebuilt.players[0].lanes[0]
        if rebuilt.cards[eid].def_id == "DrDoomDoomsday"
    )
    assert rebuilt.cards[rebuilt_doom].copied_def_id == "IronMan"
    assert rebuilt.lane_power(0, 0) == doom_state.lane_power(0, 0)

    psylocke_state = _match_state(registry)
    psylocke = psylocke_state.new_card(
        "PsylockeFracturedFrontier", 0, "hand"
    )
    psylocke_state.players[0].hand.append(psylocke)
    psylocke_state.cards[psylocke].drawn_turn = psylocke_state.turn
    rebuilt = match_state_from_observation(
        _observation_from_state(psylocke_state),
        registry,
        seed=0,
    )
    rebuilt_psylocke = next(
        eid
        for eid in rebuilt.players[0].hand
        if rebuilt.cards[eid].def_id == "PsylockeFracturedFrontier"
    )
    assert psylocke_state.is_quickdraw_active(psylocke) is True
    assert rebuilt.is_quickdraw_active(rebuilt_psylocke) is True


def test_full_simulation_mode_has_no_handcrafted_strategy_profile_inputs() -> None:
    registry = default_registry()
    observation = env_observation = SnapEnv(
        MatchConfig(
            deck0=tuple(default_deck(registry)),
            deck1=tuple(default_deck(registry)),
            seed=3,
            registry=registry,
            location_def_ids=("Ruins",),
        )
    ).reset(seed=3)
    pure = encode_observation(
        env_observation,
        registry=registry,
        preview_mode="legacy",
        feature_mode="pure",
    )
    assert float(abs(pure["token_features"][:, 18 : 18 + 24]).max()) == 0.0
    assert float(abs(pure["candidate_features"][:36, 10:32]).max()) == 0.0

    model_config = ModelConfig(
        vocab_size=10,
        preview_mode="full_simulation",
    )
    assert model_config.resolved_feature_mode() == "pure"

    state = _match_state(_snapshot_registry())
    foom = state.new_card("FinFangFoom", 0, "hand")
    state.players[0].hand.append(foom)
    observed = _observation_from_state(state)
    assert observed["hand"][0]["power"] == state._spec_of(foom).power


def test_multi_scenario_preview_reports_expectation_and_variance() -> None:
    registry = _snapshot_registry()
    observation = {
        "turn": 4,
        "total_turns": 6,
        "player": 0,
        "energy": 7,
        "max_energy": 4,
        "stake": 1,
        "priority": False,
        "snaps_left": 1,
        "hand": [
            {
                "eid": 50,
                "def_id": "FinFangFoom",
                "cost": 7,
                "initial_cost": 7,
                "power": 14,
            }
        ],
        "hand_count": 1,
        "deck": [],
        "deck_count": 0,
        "opponent_hand_count": 1,
        "opponent_deck_count": 1,
        "board": [
            [[], [], []],
            [
                [
                    {
                        "eid": 70,
                        "def_id": "Hulk",
                        "cost": 6,
                        "initial_cost": 6,
                        "power": 14,
                        "revealed": True,
                        "slot_index": 0,
                    },
                    {
                        "eid": 71,
                        "def_id": "MistyKnight",
                        "cost": 1,
                        "initial_cost": 1,
                        "power": 2,
                        "revealed": True,
                        "slot_index": 1,
                    },
                ],
                [],
                [],
            ],
        ],
        "lane_power": [[0, 0, 0], [16, 0, 0]],
        "locations": [
            {"def_id": "Ruins", "revealed": True} for _ in range(3)
        ],
        "history": [],
        "available_moves": [],
        "available_activates": [],
    }
    rows = encode_full_simulation_previews(
        observation,
        registry=registry,
        scenarios=4,
        seed=0,
    )
    assert rows[0, full_simulation_feature("sim_terminal_reached")] == 1.0
    assert (
        rows[0, full_simulation_feature("sim_own_power_delta_variance")]
        > 0.0
    )
    assert (
        rows[0, full_simulation_feature("sim_terminal_won_variance")]
        > 0.0
    )


def _location_lifecycle_state(
    registry: Registry,
    location_def_id: str,
    *,
    turn: int = 4,
) -> MatchState:
    state = MatchState(seed=17, registry=registry)
    state.turn = turn
    state.total_turns = 7
    state.locations = [
        LocationInPlay(location_def_id, revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    for def_id in ("Hulk", "FinFangFoom"):
        eid = state.new_card(def_id, 0, "board", location=0)
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)
    eid = state.new_card("MistyKnight", 1, "board", location=0)
    state.cards[eid].revealed = True
    state.players[1].lanes[0].append(eid)
    for owner in (0, 1):
        for def_id in (
            "Yellowjacket",
            "Cyclops",
            "FinFangFoom",
            "TheThing",
        ):
            eid = state.new_card(def_id, owner, "hand")
            state.players[owner].hand.append(eid)
        for def_id in (
            "Yellowjacket",
            "MistyKnight",
            "Cyclops",
            "Hulk",
            "IronMan",
            "FinFangFoom",
            "TheThing",
        ):
            eid = state.new_card(def_id, owner, "deck")
            state.players[owner].deck.append(eid)
    state.players[0].energy = 20
    state.players[1].energy = 20
    state.invalidate_power()
    return state


def _location_state_signature(
    state: MatchState,
    initial_def_id: str,
) -> tuple:
    return (
        state.locations[0].def_id != initial_def_id,
        tuple(location.def_id for location in state.locations[1:]),
        tuple(state.lane_power(0, i) for i in range(3)),
        tuple(state.lane_power(1, i) for i in range(3)),
        tuple(state.lane_winner(i) for i in range(3)),
        tuple(
            (
                player.energy,
                player.max_energy,
                len(player.hand),
                len(player.deck),
                tuple(state.cards[eid].def_id for eid in player.discard),
                tuple(sorted((str(k), str(v)) for k, v in player.flags.items())),
            )
            for player in state.players
        ),
        tuple(
            sorted(
                (
                    card.owner,
                    card.def_id,
                    card.zone,
                    card.location,
                    card.power_delta,
                    card.cost_delta,
                    card.no_ability,
                )
                for card in state.cards.values()
                if card.zone
                in {"board", "hand", "destroyed", "discard", "removed"}
            )
        ),
        tuple(
            (
                card.owner,
                card.def_id,
                state.cost_of(card.eid),
                tuple(
                    state.can_play(card.owner, card.eid, location)
                    for location in range(3)
                ),
            )
            for card in state.cards.values()
            if card.zone == "hand" and card.owner in {0, 1}
        ),
    )


def _location_lifecycle_signatures(
    registry: Registry,
    def_id: str,
) -> list[tuple[str, tuple]]:
    scenarios: list[tuple[str, tuple]] = []

    reveal = _location_lifecycle_state(registry, def_id)
    reveal.locations[0] = LocationInPlay(def_id, revealed=False)
    apply_location_reveal(reveal, 0)
    scenarios.append(
        ("reveal", _location_state_signature(reveal, def_id))
    )

    for turn in range(1, 8):
        state = _location_lifecycle_state(registry, def_id, turn=turn)
        state.locations[0] = LocationInPlay(
            def_id,
            revealed=True,
            revealed_turn=min(turn, 3),
        )
        resolve_turn(state)
        scenarios.append(
            (
                f"end-{turn}",
                _location_state_signature(state, def_id),
            )
        )

    for turn in (3, 5, 6):
        for card_def_id in (
            "Yellowjacket",
            "Cyclops",
            "TheThing",
            "FinFangFoom",
        ):
            state = _location_lifecycle_state(
                registry,
                def_id,
                turn=turn,
            )
            card = next(
                eid
                for eid in state.players[0].hand
                if state.cards[eid].def_id == card_def_id
            )
            accepted = state.play_card(0, card, 0)
            if accepted:
                resolve_turn(state)
            scenarios.append(
                (
                    f"play-{turn}-{card_def_id}",
                    (
                        accepted,
                        _location_state_signature(state, def_id),
                    ),
                )
            )

    moved = _location_lifecycle_state(registry, def_id)
    card = moved.new_card("Hulk", 0, "board", location=1)
    moved.cards[card].revealed = True
    moved.players[0].lanes[1].append(card)
    did_move = moved.move_card(card, 0)
    scenarios.append(
        (
            "move",
            (did_move, _location_state_signature(moved, def_id)),
        )
    )

    filled = _location_lifecycle_state(registry, def_id)
    for extra_def_id in ("MistyKnight", "IronMan"):
        extra = filled.new_card(
            extra_def_id,
            0,
            "board",
            location=0,
        )
        filled.cards[extra].revealed = True
        filled.players[0].lanes[0].append(extra)
    filled.invalidate_power()
    resolve_turn(filled)
    scenarios.append(
        ("fill-target", _location_state_signature(filled, def_id))
    )

    played_elsewhere = _location_lifecycle_state(
        registry,
        def_id,
        turn=4,
    )
    cyclops = next(
        eid
        for eid in played_elsewhere.players[0].hand
        if played_elsewhere.cards[eid].def_id == "Cyclops"
    )
    accepted = played_elsewhere.play_card(0, cyclops, 1)
    if accepted:
        resolve_turn(played_elsewhere)
    scenarios.append(
        (
            "play-elsewhere",
            (
                accepted,
                _location_state_signature(
                    played_elsewhere,
                    def_id,
                ),
            ),
        )
    )
    return scenarios


def test_active_locations_have_observable_runtime_semantics() -> None:
    registry = _snapshot_registry()
    baseline = dict(
        _location_lifecycle_signatures(registry, "Ruins")
    )
    silent: list[str] = []
    for spec in registry.locations.values():
        if spec.def_id == "Ruins":
            continue
        scenarios = _location_lifecycle_signatures(
            registry,
            spec.def_id,
        )
        if not any(value != baseline[name] for name, value in scenarios):
            silent.append(spec.def_id)
    # The shared lifecycle covers every unconditional location plus most
    # trigger/condition locations.  The remainder require bespoke fixture
    # states (for example Ego autoplay, hand swapping, and location collapse)
    # and are covered by their op-level and native-rule tests.
    assert len(registry.locations) - len(silent) >= 150
