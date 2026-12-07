from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.ml.tensorizer import CardVocab, MAX_TOKENS, encode_observation


def test_observation_includes_turn_action_history() -> None:
    env = SnapEnv(
        MatchConfig(
            deck0=("Hulk", "Wolverine", *("Hulk" for _ in range(10))),
            deck1=("Hulk",) * 12,
            seed=9,
        )
    )
    env.reset()
    state = env._require_state()
    state.players[0].energy = 10
    card = next(
        eid for eid in state.players[0].hand
        if state.cards[eid].def_id == "Hulk"
    )
    state.play_card(0, card, 1)

    history = env.observation()["history"]

    assert history[-1]["event"] == "play"
    assert history[-1]["def_id"] == "Hulk"
    assert history[-1]["location"] == 1
    assert history[-1]["turn"] == 1


def test_observation_includes_nico_and_thanos_special_state() -> None:
    env = SnapEnv(
        MatchConfig(
            deck0=("NicoMinoru", "ThanosFracturedFrontier", "Hulk"),
            deck1=("Hulk",) * 12,
            seed=10,
        )
    )
    env.reset()
    state = env._require_state()
    state.players[0].flags["nico_spell_pending"] = {
        "source_eid": 9,
        "spell": 4,
    }
    state.players[0].flags["thanos_infinity_quickdraw"] = True
    state.players[0].flags["loaded_infinity_shots"] = [
        "SpaceShot",
        "TimeShot",
    ]

    special = env.observation()["special_state"]

    assert special["nico"] == {"source_eid": 9, "spell": 4}
    assert special["thanos"]["quickdraw"] is True
    assert special["thanos"]["loaded_shots"] == [
        "SpaceShot",
        "TimeShot",
    ]


def test_tensorizer_encodes_locations_and_ordered_history() -> None:
    observation = {
        "turn": 3,
        "energy": 2,
        "hand": [],
        "board": [[], []],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Wakanda", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "TheNexus", "revealed": True},
        ],
        "history": [
            {
                "event": "play",
                "def_id": "Hulk",
                "owner": 0,
                "location": 1,
                "turn": 1,
            },
            {
                "event": "move",
                "def_id": "Wolverine",
                "owner": 0,
                "from": 1,
                "location": 2,
                "turn": 2,
            },
        ],
    }
    vocab = CardVocab()

    encoded = encode_observation(observation, vocab=vocab)

    ids = encoded["token_ids"].tolist()
    assert vocab.get_location("Wakanda") in ids
    assert vocab.get_location("Ruins") in ids
    assert vocab.get("Wolverine") in ids
    assert ids[:2] == [vocab.get("Hulk"), vocab.get("Wolverine")]
    assert encoded["token_mask"].sum() >= 5
    assert len(ids) == MAX_TOKENS


def test_tensorizer_encodes_board_slot_position() -> None:
    observation = {
        "turn": 3,
        "hand": [],
        "board": [
            [
                [
                    {
                        "eid": 7,
                        "def_id": "Hulk",
                        "power": 12,
                        "location": 0,
                        "slot_index": 2,
                        "revealed": True,
                    }
                ],
                [],
                [],
            ],
            [[], [], []],
        ],
        "lane_power": [[12, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Wakanda", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "TheNexus", "revealed": True},
        ],
    }

    encoded = encode_observation(observation)

    board_row = encoded["token_features"][3]
    assert board_row[9] == 0.0
    assert board_row[12] == 2.0 / 3.0


def test_tensorizer_encodes_buff_and_return_events() -> None:
    observation = {
        "turn": 3,
        "energy": 2,
        "hand": [],
        "board": [[], []],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [],
        "history": [
            {
                "event": "power_change",
                "def_id": "MarvelBoy",
                "owner": 0,
                "location": 1,
                "turn": 2,
            },
            {
                "event": "return_to_hand",
                "def_id": "KittyPryde",
                "owner": 0,
                "location": 0,
                "turn": 3,
            },
        ],
    }

    encoded = encode_observation(observation)

    event_features = encoded["token_features"][:2, 14].tolist()
    assert event_features[0] > 0
    assert event_features[1] > 0
    assert event_features[0] != event_features[1]


def test_tensorizer_encodes_nico_spell_and_loaded_thanos_shots() -> None:
    observation = {
        "turn": 4,
        "energy": 3,
        "hand": [],
        "board": [[], []],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [],
        "special_state": {
            "nico": {"source_eid": 7, "spell": 6},
            "thanos": {
                "quickdraw": True,
                "loaded_shots": ["SpaceShot", "SoulShot"],
            },
        },
    }

    encoded = encode_observation(observation)
    ids = encoded["token_ids"].tolist()
    vocab = CardVocab()

    assert vocab.get("NicoMinoru") in ids
    assert vocab.get("ThanosFracturedFrontier") in ids
    assert vocab.get("SpaceShot") in ids
    assert vocab.get("SoulShot") in ids
    special_rows = encoded["token_features"][
        encoded["token_features"][:, 13] == 2.0
    ]
    assert len(special_rows) == 4
