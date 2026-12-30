"""Strict catalogue-to-rules compilation with unresolved blocking."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from snapbot.cards import default_registry
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog


OVERRIDES_PATH = Path(__file__).resolve().parents[1] / "cards" / "data" / "rule_overrides.json"
ALIASES_PATH = Path(__file__).resolve().parents[1] / "cards" / "data" / "catalog_rule_aliases.json"


@dataclass(frozen=True)
class ParsedClause:
    kind: str
    verb: str
    text: str
    targets: tuple[str, ...] = ()
    amounts: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    conditions: tuple[str, ...] = ()
    requires_choice: bool = False


@dataclass(frozen=True)
class EffectParse:
    event: str
    clauses: tuple[ParsedClause, ...]
    raw_text: str
    trigger: str = ""


def _load_overrides(path: Path | None = None) -> dict[str, dict[str, Any]]:
    path = Path(path or OVERRIDES_PATH)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("rule overrides must be an object")
    return {str(key): dict(value) for key, value in data.items()}


def _load_aliases(path: Path | None = None) -> dict[str, dict[str, Any]]:
    path = Path(path or ALIASES_PATH)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("catalogue rule aliases must be an object")
    raw = data.get("aliases", data)
    if not isinstance(raw, dict):
        raise ValueError("catalogue rule aliases must contain an alias map")
    return {str(key): dict(value) for key, value in raw.items()}


def _source_hash_matches(record: Mapping[str, Any], source_hash: str) -> bool:
    accepted: set[str] = set()
    if record.get("source_hash") is not None:
        accepted.add(str(record["source_hash"]))
    accepted.update(
        str(value)
        for value in (record.get("previous_source_hashes") or ())
    )
    return source_hash in accepted


def _alias_matches(alias: Mapping[str, Any], entity: CatalogEntity) -> bool:
    if _source_hash_matches(alias, entity.source_hash):
        return True
    text_hash = hashlib.sha256((entity.text or "").encode("utf-8")).hexdigest()
    reviewed = {
        str(alias.get("previous_text_hash") or ""),
        str(alias.get("candidate_text_hash") or ""),
    }
    return text_hash in reviewed


def _known_effects(
    entity: CatalogEntity,
    aliases: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    alias = aliases.get(entity.def_id)
    if alias is not None and not _alias_matches(alias, entity):
        alias = None
    registry = default_registry()
    if entity.kind == "location":
        location = registry.locations.get(__import__("re").sub(r"[^a-z0-9]+", "", entity.def_id.lower()))
        if location is not None and (
            alias is not None
            or _normalise_effect_text(location.text)
            == _normalise_effect_text(entity.text)
        ):
            return {"effects": list(location.effects)}
        return None
    card = registry.try_card(entity.def_id)
    if card is not None and (
        alias is not None
        or _normalise_effect_text(card.text)
        == _normalise_effect_text(entity.text)
    ):
        return {
            "triggers": [dict(trigger) for trigger in card.triggers],
            "statics": [dict(static) for static in card.statics],
        }
    return None


def _normalise_effect_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text or "")).strip().casefold()


def _compile_entity(
    entity: CatalogEntity,
    overrides: Mapping[str, Mapping[str, Any]],
    aliases: Mapping[str, Mapping[str, Any]],
    names: Mapping[str, str],
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "def_id": entity.def_id,
        "kind": entity.kind,
        "released": entity.released,
        "ranked_legal": entity.ranked_legal,
        "parent_def_ids": list(entity.parent_def_ids),
        "source_hash": entity.source_hash,
        "effects": [],
        "test_refs": [],
        "parsed_effect": asdict(parse_effect_text(entity.text)),
        "executable": False,
        "unresolved": [],
    }
    if entity.description_language != "en":
        item["unresolved"].append(
            f"{entity.def_id}: effect parsing requires English SnapComplete text"
        )
        return item
    override = overrides.get(entity.def_id)
    if override is not None and override.get("source_hash") is not None:
        if not _source_hash_matches(override, entity.source_hash):
            override = None
    if override is not None:
        item["effects"] = list(override.get("effects") or [])
        item["test_refs"] = list(override.get("test_refs") or [])
        item["executable"] = bool(item["effects"] and item["test_refs"])
        if not item["test_refs"]:
            item["unresolved"].append(f"{entity.def_id}: override has no behavior test")
        return item

    known = _known_effects(entity, aliases)
    if known is not None:
        item["effects"] = [known]
        item["test_refs"] = [
            "tests/test_cards_effects.py"
            if entity.kind != "location"
            else "tests/test_dsl.py::test_every_location_effect_is_implemented"
        ]
        item["executable"] = True
        return item

    inferred = _infer_effects(entity, names)
    if inferred is not None:
        item["effects"] = [inferred]
        item["test_refs"] = ["tests/test_catalog_compiler.py"]
        item["executable"] = True
        return item

    if (
        not entity.text
        or _normalise_effect_text(entity.text) in {"! none", "none"}
    ):
        item["effects"] = [{"passive": True}]
        item["test_refs"] = [
            "tests/test_catalog_bodies.py::test_passive_body"
        ]
        item["executable"] = True
        return item

    item["unresolved"].append(
        f"{entity.def_id}: no exact compiler template for {entity.text!r}"
    )
    return item


_EVENT_PREFIXES = {
    "on reveal": "on_reveal",
    "ongoing": "ongoing",
    "activate": "activate",
    "end of turn": "end_of_turn",
    "start of turn": "start_of_turn",
    "game start": "game_start",
    "when destroyed": "on_destroyed",
    "when discarded": "on_discarded",
    "objective": "objective",
}

_VERBS = {
    "destroy": "destroy",
    "discard": "discard",
    "draw": "draw",
    "add": "add",
    "create": "create",
    "move": "move",
    "copy": "copy",
    "return": "return",
    "set": "set",
    "give": "modify_power",
    "shuffle": "shuffle",
    "replace": "replace",
    "transform": "transform",
    "merge": "merge",
    "switch": "switch_sides",
    "steal": "steal",
    "afflict": "modify_power",
    "double": "double",
    "revive": "resurrect",
    "resurrect": "resurrect",
    "fill": "fill",
    "banish": "banish",
    "repeat": "repeat",
    "remove": "remove_ability",
    "play": "play",
    "wins": "win_condition",
}

_TARGET_PHRASES = (
    "your other cards here",
    "your other cards",
    "your cards here",
    "enemy cards here",
    "enemy card here",
    "all cards here",
    "your hand",
    "opponent's hand",
    "your deck",
    "opponent's deck",
    "this location",
    "another location",
)

_COUNT_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}


def parse_effect_text(text: str) -> EffectParse:
    raw = " ".join(str(text or "").split())
    if not raw or _FLAVOR_RE.fullmatch(raw):
        return EffectParse(
            "passive",
            (ParsedClause("passive", "passive", ""),),
            raw,
        )
    event = "triggered"
    trigger = ""
    body = raw
    lowered = raw.lower()
    for prefix, name in _EVENT_PREFIXES.items():
        if lowered.startswith(prefix + ":"):
            event = name
            body = raw[len(prefix) + 1 :].strip()
            break
    if not trigger:
        trigger_match = re.match(
            r"^((?:after|when|on turn|at the end of the game|if)\b[^:,.]+)",
            raw,
            re.IGNORECASE,
        )
        if trigger_match:
            trigger = trigger_match.group(1)
    sentences = [
        sentence.strip()
        for sentence in _split_effect_sentences(body)
        if sentence.strip()
    ]
    clauses: list[ParsedClause] = []
    for sentence in sentences:
        lowered_sentence = sentence.lower()
        verb = next(
            (mapped for word, mapped in _VERBS.items() if re.search(rf"\b{word}\b", lowered_sentence)),
            (
                "modify_power"
                if re.search(r"[+-]\d+\s*Power", sentence, re.IGNORECASE)
                else "modify_cost"
                if re.search(r"(?:cost|Costs?)\b", sentence, re.IGNORECASE)
                and re.search(r"\b(?:reduce|increase|set|costs?|more|less)\b", sentence, re.IGNORECASE)
                else "complex"
            ),
        )
        amounts: dict[str, int] = {}
        for quantity, unit in re.findall(
            r"([+-]?\d+)\s*(Power|Cost|Energy|cards?)", sentence, re.IGNORECASE
        ):
            key = unit.lower().rstrip("s")
            amounts[key] = int(quantity)
        counts: dict[str, int] = {}
        count_match = re.search(
            r"\b(a|an|one|two|three|four|five|six|\d+)\s+(?:[a-z-]+\s+){0,4}cards?\b",
            lowered_sentence,
        )
        if count_match:
            token = count_match.group(1)
            counts["cards"] = int(token) if token.isdigit() else _COUNT_WORDS[token]
        targets = tuple(
            phrase
            for phrase in _TARGET_PHRASES
            if phrase in lowered_sentence
        )
        condition_matches = re.findall(
            r"\b(if .+?|for each .+?|unless .+?|while .+?)(?:[.;]|$)",
            lowered_sentence,
        )
        clauses.append(
            ParsedClause(
                kind=verb,
                verb=verb,
                text=sentence,
                targets=targets,
                amounts=amounts,
                counts=counts,
                conditions=tuple(match.strip() for match in condition_matches),
                requires_choice=any(
                    phrase in lowered_sentence
                    for phrase in ("choose", "your choice", "one of")
                ),
            )
        )
    return EffectParse(event, tuple(clauses), raw, trigger)


def _split_effect_sentences(text: str) -> list[str]:
    clauses: list[str] = []
    current: list[str] = []
    quote: str | None = None
    parentheses = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char in "\"“”":
            quote = None if quote else char
        elif char == "(":
            parentheses += 1
        elif char == ")":
            parentheses = max(0, parentheses - 1)
        boundary = char in ".!?;" and not quote and parentheses == 0
        if boundary:
            clause = "".join(current).strip()
            if clause:
                clauses.append(clause)
            current = []
        else:
            current.append(char)
        index += 1
    remainder = "".join(current).strip()
    if remainder:
        clauses.append(remainder)
    return clauses


_FLAVOR_RE = re.compile(r'^(?:"[^"]*"|“[^”]*”|GrARRgh!)$')


def _infer_effects(
    entity: CatalogEntity, names: Mapping[str, str] | None = None
) -> dict[str, Any] | None:
    text = entity.text.strip()
    names = names or {}
    if not text or text.casefold() == "no effect." or _FLAVOR_RE.fullmatch(text):
        return {"passive": True}

    if match := re.fullmatch(r"On Reveal: Draw a card\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "draw", "count": 1}],
                }
            ]
        }

    if match := re.fullmatch(r"On Reveal: \+(\d+) Power\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "modify_power", "target": "self", "amount": int(match.group(1))}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: Other allies have \+(\d+) Power\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "aura_other_cards",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Afflict an enemy here with -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "afflict_random_enemy_here",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"Start of Turn: If you have (\d+) or more Energy, "
        r"add (?:a |an |the )?(.+?) to (?:your )?hand\.",
        text,
    ):
        def_id = _resolve_name(match.group(2), names)
        if def_id is not None:
            return {
                "triggers": [
                    {
                        "event": "start_of_turn",
                        "condition": {
                            "op": "energy_at_least",
                            "n": int(match.group(1)),
                        },
                        "effects": [
                            {
                                "op": "add_to_hand",
                                "source": "card_def",
                                "card_def_id": def_id,
                                "count": 1,
                            }
                        ],
                    }
                ]
            }

    if match := re.fullmatch(
        r"End of Turn: If you played a 1-Cost card this turn, "
        r"afflict an enemy here with -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "condition": {"op": "played_one_cost_this_turn"},
                    "effects": [
                        {
                            "op": "afflict_random_enemy_here",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Copy the text of the highest-Cost other ally with an "
        r"On Reveal , then repeat for Ongoing \.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "copy_highest_cost_on_reveal_"
                            "and_ongoing"
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"Frontline \| On Reveal: Randomly split -6 Cost among cards in "
        r"your deck\. Backline \| On Reveal: Gain Power to match the ally "
        r"in front of this\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "condition": {"op": "self_in_front_row"},
                    "effects": [
                        {
                            "op": "split_cost_reduction_own_deck",
                            "amount": 6,
                        }
                    ],
                },
                {
                    "event": "on_reveal",
                    "condition": {"op": "self_in_back_row"},
                    "effects": [
                        {"op": "set_power_to_card_in_front"}
                    ],
                },
            ]
        }

    if match := re.fullmatch(
        r"Frontline \| On Reveal: Add a character to your hand with "
        r"\+(\d+) Power\. Backline \| Ongoing: This has \+(\d+) Power "
        r"for each allied created card\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "condition": {"op": "self_in_front_row"},
                    "effects": [
                        {
                            "op": "add_random_character_to_hand",
                            "power_delta": int(match.group(1)),
                        }
                    ],
                }
            ],
            "statics": [
                {
                    "op": "per_created_ally",
                    "amount": int(match.group(2)),
                    "row": "back",
                }
            ],
        }

    if re.fullmatch(
        r"Frontline \| Ongoing: Your opponent can only play 2 cards per "
        r"turn\. Backline \| Ongoing: \+2 Power for each location where "
        r"you have the highest-Cost card\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "limit_opponent_cards_per_turn",
                    "amount": 2,
                    "row": "front",
                },
                {
                    "op": "per_location_owned_highest_cost",
                    "amount": 2,
                    "row": "back",
                },
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Give your other cards here \+(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_other_cards_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(r"Ongoing: Your other cards here have \+(\d+) Power\.", text):
        return {
            "statics": [
                {"op": "aura_other_cards_here", "amount": int(match.group(1))}
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power if this is your only card here\.", text
    ):
        return {
            "statics": [
                {
                    "op": "conditional_power",
                    "amount": int(match.group(1)),
                    "condition": {"op": "only_card_here"},
                }
            ]
        }

    if match := re.fullmatch(r"Ongoing: Can't be destroyed\.", text):
        return {"statics": [{"op": "self_cannot_be_destroyed"}]}

    if re.fullmatch(r"On Reveal: Double this card's Power\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "multiply_power", "target": "self", "factor": 2}
                    ],
                }
            ]
        }

    if match := re.fullmatch(r"When this card moves, \+(\d+) Power\.", text):
        return {
            "triggers": [
                {
                    "event": "on_self_moved",
                    "effects": [
                        {"op": "modify_power", "target": "self", "amount": int(match.group(1))}
                    ],
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Return this to your hand\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "return_to_hand", "target": "self"}],
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Add a Rock to each other location\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_to_other_locations",
                            "card_def_id": "Rock",
                            "count": 1,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Give the top card of your deck \+3 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "deck_top",
                            "amount": 3,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Give every card in your deck \+1 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_deck",
                            "amount": 1,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Give each card in your deck -1 Cost or \+2 "
        r"Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "phastos_buff_deck"}],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Give your other 3-Cost cards \+2 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_other_cards_cost_eq",
                            "cost": 3,
                            "amount": 2,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Give your Ongoing cards \+2 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "buff_own_ongoing_cards", "amount": 2}
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Give the last character EACH player played "
        r"last turn \+3 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "buff_last_character_each_player_last_turn"
                            ),
                            "amount": 3,
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Give other (\d+)-Cost allies \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_other_cards_cost_eq",
                            "cost": int(match.group(1)),
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Give allied Ongoing cards \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_own_ongoing_cards",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(r"On Reveal: Give (.+?) \+(\d+) Power\.", text):
        if match.group(1).casefold() != "all cards in your hand":
            target = _resolve_name(match.group(1), names)
            if target is not None:
                return {
                    "triggers": [
                        {
                            "event": "on_reveal",
                            "effects": [
                                {
                                    "op": "modify_power",
                                    "target": "owner_named_card",
                                    "card_def_id": target,
                                    "amount": int(match.group(2)),
                                }
                            ],
                        }
                    ]
                }

    if match := re.fullmatch(r"On Reveal: Double (.+?)'s Power\.", text):
        target = _resolve_name(match.group(1), names)
        if target is not None:
            return {
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "multiply_power",
                                "target": "owner_named_card",
                                "card_def_id": target,
                                "factor": 2,
                            }
                        ],
                    }
                ]
            }

    if match := re.fullmatch(
        r"Ongoing: If your side of this location is full, \+(\d+) Power\.", text
    ):
        return {
            "statics": [
                {
                    "op": "conditional_power",
                    "amount": int(match.group(1)),
                    "condition": {"op": "side_full_here"},
                }
            ]
        }

    if match := re.fullmatch(
        r"Start of Turn: \+(\d+) Energy\. Then destroy this if your side is full here\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "effects": [
                        {"op": "gain_energy", "amount": int(match.group(1))},
                        {"op": "destroy_self_if_full_here"},
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"Start of Turn: Give \+1 Power to each character in your hand with "
        r"less Power than this\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "effects": [
                        {
                            "op": "buff_weaker_characters_in_hand",
                            "amount": 1,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Discard a card from your hand\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "discard", "target": "hand_random", "count": 1}
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Discard the highest-Power character from your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "discard",
                            "target": "hand_highest_power_character",
                            "count": 1,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Discard an odd-costed card from your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "discard",
                            "target": "hand_odd_cost",
                            "count": 1,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Destroy your other cards here\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "destroy", "target": "your_other_cards_here"}
                    ],
                }
            ]
        }

    if re.fullmatch(r"When Destroyed: Return this to your hand\.", text):
        return {
            "triggers": [
                {
                    "event": "on_destroyed",
                    "effects": [{"op": "return_to_hand", "target": "self"}],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Give one of your other cards here \+(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_other_card_here_random",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Give (?:your )?highest-Power card here \+(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_highest_power_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Afflict an enemy card here with -(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "enemy_card_here_random",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Return your other cards here to your hand\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "return_to_hand", "target": "your_other_cards_here"}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Afflict the (\d+) highest-Power enemy cards here with -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "enemy_cards_highest_power_here",
                            "count": int(match.group(1)),
                            "amount": -int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(r"On Reveal: Destroy ALL (\d+)-Cost cards\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "destroy",
                            "target": "all_cards",
                            "max_cost": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Destroy each card here with (\d+) or less Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "destroy",
                            "target": "all_cards_here",
                            "max_power": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"Destroy the weakest enemy card here\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "destroy", "target": "enemy_lowest_power_here"}
                    ],
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Switch sides\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "switch_sides", "target": "self"}],
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: -(\d+) Power for each other card you have here\.", text
    ):
        return {
            "statics": [
                {"op": "per_other_card_here", "amount": -int(match.group(1))}
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each higher-Cost card here\.", text
    ):
        return {
            "statics": [
                {
                    "op": "per_higher_cost_card_here",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"End of Turn: Give your other cards here \+(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_other_cards_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Next turn, you get \+(\d+) Energy\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "gain_energy_next_turn", "amount": int(match.group(1))}
                    ],
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Replace this location with a new one\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "replace_location", "mode": "random"}],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Replace this location with a new one\. Next turn, "
        r"all cards here are Moveable\s*\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "replace_location", "mode": "random"},
                        {"op": "grant_moveable_here_next_turn"},
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Give your highest-Power card here \+(\d+) Power and move it to the right\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_and_move_highest_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: If you play a card at this location next turn, \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "arm_watch_here", "amount": int(match.group(1))}],
                }
            ]
        }

    if re.fullmatch(r"Make a copy of your other lowest Cost card here\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "copy_lowest_cost_other_here"}],
                }
            ]
        }

    if match := re.fullmatch(r"Reduce the cost of your cards in hand by (\d+)\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "modify_hand_cost", "amount": -int(match.group(1))}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Draw a card\. Give (.+?) -(\d+) Cost\.", text
    ):
        target = _resolve_name(match.group(1), names)
        if target is not None:
            return {
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {"op": "draw", "count": 1},
                            {
                                "op": "modify_cost",
                                "target": "owner_named_card",
                                "card_def_id": target,
                                "amount": -int(match.group(2)),
                            },
                        ],
                    }
                ]
            }

    if match := re.fullmatch(
        r"Ongoing: Your other (.+?) and (.+?) have \+(\d+) Power\.", text
    ):
        first = _resolve_name(match.group(1), names)
        second = _resolve_name(match.group(2), names)
        if first is not None and second is not None:
            return {
                "statics": [
                    {
                        "op": "aura_named_owner_cards",
                        "card_def_ids": [first, second],
                        "amount": int(match.group(3)),
                    }
                ]
            }

    if match := re.fullmatch(
        r"Cards that cost (\d+) or less can't be played here\.", text
    ):
        return {
            "effects": [
                {"op": "location_block_cost_le", "amount": int(match.group(1))}
            ]
        }

    if match := re.fullmatch(
        r"Cards that cost (\d+) or more can't be played here\.", text
    ):
        return {
            "effects": [
                {"op": "location_block_cost_ge", "amount": int(match.group(1))}
            ]
        }

    if match := re.fullmatch(r"Cards that cost (\d+) can't be played here\.", text):
        return {
            "effects": [
                {"op": "location_block_cost_eq", "amount": int(match.group(1))}
            ]
        }

    if match := re.fullmatch(
        r"Only cards that cost (\d+) can be played here\.", text
    ):
        return {
            "effects": [
                {"op": "location_only_cost_eq", "amount": int(match.group(1))}
            ]
        }

    if re.fullmatch(r"Only one card can be here for each player\.", text):
        return {"effects": [{"op": "location_capacity", "amount": 1}]}

    if re.fullmatch(r"You can't play cards here if you're winning\.", text):
        return {"effects": [{"op": "location_block_if_winning"}]}

    if re.fullmatch(r"On Reveal effects do not happen at this location\.", text):
        return {"effects": [{"op": "location_block_on_reveal"}]}

    if re.fullmatch(r"Cards can't be discarded\.", text):
        return {"effects": [{"op": "location_disable_discard"}]}

    if match := re.fullmatch(r"After turn (\d+), destroy all cards here\.", text):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": int(match.group(1)),
                    "effects": [{"op": "destroy_all_here"}],
                }
            ]
        }

    if match := re.fullmatch(
        r"After turn (\d+), set all cards here to (\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": int(match.group(1)),
                    "effects": [
                        {"op": "set_power_here", "amount": int(match.group(2))}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"After turn (\d+), (?:give all cards here )([+-]\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": int(match.group(1)),
                    "effects": [
                        {"op": "modify_power_here", "amount": int(match.group(2))}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"After turn (\d+), move all cards one location to the right\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": int(match.group(1)),
                    "effects": [{"op": "move_all_right"}],
                }
            ]
        }

    if match := re.fullmatch(
        r"After turn (\d+), destroy all cards on the losing side here\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": int(match.group(1)),
                    "effects": [{"op": "destroy_losing_side"}],
                }
            ]
        }

    if re.fullmatch(r"After you play a card here, draw a card\.", text):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [{"op": "draw", "count": 1}],
                }
            ]
        }

    if match := re.fullmatch(
        r"After you play a card here, add (?:a |an )?(.+?) to your hand\.", text
    ):
        target = _resolve_name(match.group(1), names)
        if target:
            return {
                "effects": [
                    {
                        "op": "location_when_card_played_here",
                        "effects": [
                            {
                                "op": "add_to_hand",
                                "source": "card_def",
                                "card_def_id": target,
                                "count": 1,
                            }
                        ],
                    }
                ]
            }

    if match := re.fullmatch(
        r"After you play here, shuffle (\d+) (.+?) into your deck\.", text
    ):
        target = _resolve_name(match.group(2), names)
        if target:
            return {
                "effects": [
                    {
                        "op": "location_when_card_played_here",
                        "effects": [
                            {
                                "op": "add_to_deck",
                                "card_def_id": target,
                                "count": int(match.group(1)),
                                "shuffle": True,
                            }
                        ],
                    }
                ]
            }

    if re.fullmatch(r"After you play a card here, add a copy to your hand\.", text):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [{"op": "copy_source_to_hand"}],
                }
            ]
        }

    if re.fullmatch(r"After you play a card here, create a copy at this location\.", text):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [{"op": "copy_source_here"}],
                }
            ]
        }

    if re.fullmatch(r"After you play a card here, return it to your hand\.", text):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [{"op": "return_to_hand", "target": "self"}],
                }
            ]
        }

    if re.fullmatch(
        r"After you play a card here, fill this location with copies of it\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [{"op": "fill_here_with_copies"}],
                }
            ]
        }

    if re.fullmatch(r"After you play a card here, move it\.", text):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [{"op": "move_source_random"}],
                }
            ]
        }

    if match := re.fullmatch(
        r"After you play a card here, set its base Power to (\d+)\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {"op": "set_power", "target": "self", "amount": int(match.group(1))}
                    ],
                }
            ]
        }

    if re.fullmatch(r"After you play a card here, double its Power\.", text):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [{"op": "multiply_power", "target": "self", "factor": 2}],
                }
            ]
        }

    if re.fullmatch(
        r"After you play a card here, add a copy to the opponent's hand\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [{"op": "copy_source_to_opponent_hand"}],
                }
            ]
        }

    if re.fullmatch(
        r"After you play a card here, add a copy to another location\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [{"op": "copy_source_other_location"}],
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each card in play afflicted with negative Power\.",
        text,
    ):
        return {
            "statics": [
                {"op": "per_negative_power_card", "amount": int(match.group(1))}
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each card in your opponent's deck\.", text
    ):
        return {
            "statics": [
                {"op": "per_opponent_deck_card", "amount": int(match.group(1))}
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each location that's full on your side\.",
        text,
    ):
        return {
            "statics": [{"op": "per_full_location", "amount": int(match.group(1))}]
        }

    if re.fullmatch(
        r"Ongoing: Has the combined Power of all cards destroyed this game\.", text
    ):
        return {"statics": [{"op": "per_destroyed_power", "amount": 1}]}

    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each location where one of your cards has been destroyed\.",
        text,
    ):
        return {
            "statics": [
                {"op": "per_destroyed_location", "amount": int(match.group(1))}
            ]
        }

    if re.fullmatch(r"On Reveal: Add a random card to your hand\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_to_hand",
                            "source": "random_card",
                            "count": 1,
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Add a random (\d+)-Cost and (\d+)-Cost card to your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_to_hand",
                            "source": "random_card",
                            "costs": [int(match.group(1)), int(match.group(2))],
                            "count": 1,
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Add (\d+) (Rocks?) to your hand\.", text
    ):
        target = _resolve_name(match.group(2), names)
        if target:
            return {
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "add_to_hand",
                                "source": "card_def",
                                "card_def_id": target,
                                "count": int(match.group(1)),
                            }
                        ],
                    }
                ]
            }

    if match := re.fullmatch(
        r"After turn (\d+), whoever is winning here draws (\d+) cards\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": int(match.group(1)),
                    "effects": [
                        {
                            "op": "draw_winning_here",
                            "count": int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"End of Turn: Draw a card if you're winning here\. Otherwise, \+1 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "draw_or_buff_if_losing_here",
                            "count": 1,
                            "amount": 1,
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"When Discarded: Put this back with \+(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_discarded",
                    "effects": [
                        {
                            "op": "return_with_bonus_power",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"When Discarded: Add two copies of this that cost 0 to your hand\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_discarded",
                    "effects": [{"op": "add_zero_cost_copies", "count": 2}],
                }
            ]
        }

    if re.fullmatch(
        r"When Discarded or Destroyed: Regenerate this at a random location "
        r"and you get \+1 Energy next turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_discarded",
                    "effects": [
                        {"op": "regenerate", "amount": 0},
                        {"op": "gain_energy_next_turn", "amount": 1},
                    ],
                },
                {
                    "event": "on_destroyed",
                    "effects": [
                        {"op": "regenerate", "amount": 0},
                        {"op": "gain_energy_next_turn", "amount": 1},
                    ],
                },
            ]
        }

    if match := re.fullmatch(
        r"After you play a card here, ALL players get \+(\d+) Energy next turn\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {
                            "op": "gain_energy_next_turn",
                            "amount": int(match.group(1)),
                            "both_players": True,
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(r"It costs (\d+) (more|less) to play a card here\.", text):
        amount = int(match.group(1)) * (1 if match.group(2) == "more" else -1)
        return {"effects": [{"op": "location_cost_delta", "amount": amount}]}

    if re.fullmatch(r"Cards can't be played here\.", text):
        return {"effects": [{"op": "location_block_play"}]}

    if match := re.fullmatch(r"On turn (\d+), cards can't be played here\.", text):
        return {
            "effects": [
                {"op": "location_block_play_on_turn", "turn": int(match.group(1))}
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Add Doctor Doom to your hand with \+(\d+) Power for "
        r"each game in a row you['’]ve won\. \(\+(\d+)\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_to_hand",
                            "source": "card_def",
                            "card_def_id": "DrDoom",
                            "count": 1,
                            "power_delta": int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(r"On Reveal: Add (.+?) to your hand\.", text):
        target = _resolve_name(match.group(1), names)
        if target:
            return {
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "add_to_hand",
                                "source": "card_def",
                                "card_def_id": target,
                                "count": 1,
                            }
                        ],
                    }
                ]
            }

    if match := re.fullmatch(
        r"On Reveal: Shuffle (.+?) into your deck\.", text
    ):
        target = _resolve_name(match.group(1), names)
        if target:
            return {
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "add_to_deck",
                                "card_def_id": target,
                                "count": 1,
                                "shuffle": True,
                            }
                        ],
                    }
                ]
            }

    if match := re.fullmatch(
        r"On Reveal: Give the leftmost card in your hand \+(\d+) Power\. "
        r"If it[’']s 5-Cost or more, -1 Cost too\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_leftmost_hand",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Give all cards in your hand \+(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_hand",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: \+(\d+) Power for each other card you have here\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power_per_other_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: Your highest-Power cards have \+(\d+) Power\.", text
    ):
        return {
            "statics": [
                {"op": "aura_highest_power_cards", "amount": int(match.group(1))}
            ]
        }

    if re.fullmatch(r"Ongoing: Your On Reveal abilities here repeat\.", text):
        return {"statics": [{"op": "repeat_on_reveal_here"}]}

    if re.fullmatch(
        r"Ongoing: Nothing can stop you from playing cards anywhere\.", text
    ):
        return {"statics": [{"op": "ignore_location_play_restrictions"}]}

    if re.fullmatch(
        r"Ongoing: Your 1 and 6-Cost cards can't be destroyed\.", text
    ):
        return {"statics": [{"op": "protect_cost_1_6"}]}

    if re.fullmatch(r"Costs 1 less for each card destroyed this game\.", text):
        return {"statics": [{"op": "cost_reduction_per_destroyed", "amount": 1}]}

    if re.fullmatch(r"If a card moved last turn, this costs 1\.", text):
        return {"statics": [{"op": "cost_set_if_moved_last_turn", "amount": 1}]}

    if re.fullmatch(
        r"Costs 1 if your opponent discarded a card this game\.", text
    ):
        return {"statics": [{"op": "cost_set_if_opponent_discarded", "amount": 1}]}

    if re.fullmatch(r"Costs 1 less for each card you played last turn\.", text):
        return {
            "statics": [{"op": "cost_reduction_per_played_last_turn", "amount": 1}]
        }

    if re.fullmatch(r"Costs 1 less for each unspent Energy last turn\.", text):
        return {
            "statics": [{"op": "cost_reduction_per_unspent_energy", "amount": 1}]
        }
    match = re.fullmatch(
        r"Costs 1 less for each other (\d+)-Cost or more card you have in hand\.",
        text,
    )
    if match:
        return {
            "statics": [
                {
                    "op": "cost_reduction_per_other_high_cost_hand_card",
                    "min_cost": int(match.group(1)),
                    "amount": 1,
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Destroy an enemy card here that has (\d+) or more Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "destroy",
                            "target": "enemy_card_here_min_power",
                            "min_power": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"End of Turn: Destroy one of your cards here with less Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "destroy",
                            "target": "your_card_here_less_power_random",
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Discard a card from your hand to destroy a random enemy card\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "discard_to_destroy_random_enemy"}],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Move the highest-Power enemy card here away\. "
        r"If you can't, destroy it with a Rock\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "move_highest_enemy_here_or_destroy"}],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: The last card your opponent played moves to this location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "move_last_opponent_played_here"}],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: If your opponent played a card here this turn, "
        r"\+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "condition": {"op": "opponent_played_here_this_turn"},
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "self",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: Your other cards here have -(\d+) Power\.", text
    ):
        return {
            "statics": [
                {"op": "aura_other_cards_here", "amount": -int(match.group(1))}
            ]
        }

    if re.fullmatch(r"Moveable", text):
        return {"statics": [{"op": "moveable", "amount": 1}]}

    if match := re.fullmatch(
        r"Ongoing: If any of your locations are empty, \+(\d+) Power\.", text
    ):
        return {
            "statics": [
                {
                    "op": "conditional_power",
                    "amount": int(match.group(1)),
                    "condition": {"op": "any_own_location_empty"},
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Each player draws a card\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "draw", "count": 1, "both_players": True}],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Discard the card that costs the least from your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "discard", "target": "hand_lowest_cost"}],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Discard the card that costs the least from your "
        r"opponent's hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "discard", "target": "opponent_hand_lowest_cost"}
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"End of Turn: Gain \+1 Power for each unspent Energy\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [{"op": "modify_power_per_unspent_energy"}],
                }
            ]
        }

    if match := re.fullmatch(
        r"When this moves to a location, \+(\d+) Power for each enemy card there\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_self_moved",
                    "effects": [
                        {
                            "op": "modify_power_per_enemy_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"You always draw this card on turn 2, and not before\.", text):
        return {"passive": True}

    if re.fullmatch(r"On Reveal: Add the Muramasa Shard to your hand\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "add_to_hand", "card_def_id": "MuramasaShard"}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Add a (\d+)-Power Tiger to another location\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_to_another_location",
                            "card_def_id": "Tiger",
                            "power": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"When this is discarded or destroyed, double Daken's Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": event,
                    "effects": [
                        {
                            "op": "multiply_power",
                            "target": "owner_named_card",
                            "card_def_id": "Daken",
                            "factor": 2,
                        }
                    ],
                }
                for event in ("on_discarded", "on_destroyed")
            ]
        }

    if match := re.fullmatch(
        r"If you only have one card here, it has \+(\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_power_aura_if_alone",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"(\d+)-Cost cards here have \+(\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_power_aura_cost_eq",
                    "cost": int(match.group(1)),
                    "amount": int(match.group(2)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Cards here with no abilities have \+(\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_power_aura_no_ability",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"The highest-Cost card\(s\) here have \+(\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_power_aura_highest_cost",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"The card\(s\) with the highest Power here get \+(\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_power_aura_highest_power",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if re.fullmatch(
        r"The highest-Power card\(s\) here have their Power doubled\.", text
    ):
        return {"effects": [{"op": "location_double_highest_power"}]}

    if match := re.fullmatch(r"(\d+)-Cost cards cost 1 less\.", text):
        return {
            "effects": [
                {
                    "op": "location_cost_delta_cost_eq",
                    "cost": int(match.group(1)),
                    "amount": -1,
                }
            ]
        }

    if re.fullmatch(r"3 and 4-Cost cards cost 1 less\.", text):
        return {
            "effects": [
                {
                    "op": "location_cost_delta_cost_in",
                    "costs": [3, 4],
                    "amount": -1,
                }
            ]
        }

    if re.fullmatch(r"4-Cost or more cards cost 1 less\.", text):
        return {
            "effects": [
                {
                    "op": "location_cost_delta_min_cost",
                    "min_cost": 4,
                    "amount": -1,
                }
            ]
        }

    if re.fullmatch(r"Cards here can't move\.", text):
        return {"effects": [{"op": "location_block_move"}]}

    if match := re.fullmatch(r"When a card moves here, afflict it with -(\d+) Power\.", text):
        return {
            "effects": [
                {"op": "location_on_move_power", "amount": -int(match.group(1))}
            ]
        }

    if match := re.fullmatch(r"When a card moves here, give it \+(\d+) Power\.", text):
        return {
            "effects": [
                {"op": "location_on_move_power", "amount": int(match.group(1))}
            ]
        }

    if re.fullmatch(r"After you play a 3 or 4-Cost card, move it here\.", text):
        return {
            "effects": [
                {"op": "location_pull_play_cost_in", "costs": [3, 4]}
            ]
        }

    if re.fullmatch(
        r"When you play a card here, add a Sentinel to your hand\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {"op": "add_to_hand", "card_def_id": "Sentinel"}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"End of Turn: Give the lowest-Power card\(s\) here \+(\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_end_turn_lowest_power",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"End of Turn: Give ALL cards at another location \+(\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_end_turn_other_location_power",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"End of Turn: Add a (\d+)-Power Rock to hand if you have none there\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_end_turn_add_if_none_in_hand",
                    "card_def_id": "Rock",
                    "power": int(match.group(1)),
                }
            ]
        }

    if re.fullmatch(r"You can only play 1 card here a turn\.", text):
        return {"effects": [{"op": "location_one_card_per_turn"}]}

    if re.fullmatch(r"On turn 5, all cards must be played here\.", text):
        return {"effects": [{"op": "location_force_play_here_on_turn", "turn": 5}]}

    if match := re.fullmatch(r"(\d+)-Cost cards can't be played this game\.", text):
        return {
            "effects": [
                {
                    "op": "location_global_block_cost_eq",
                    "cost": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Cards with (\d+) or more Power can't be played here\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_block_power_ge",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if re.fullmatch(r"If you have no cards here, \+1 energy each turn\.", text):
        return {"effects": [{"op": "location_energy_if_empty", "amount": 1}]}

    if re.fullmatch(r"\+1 Energy each turn if your side here is full\.", text):
        return {"effects": [{"op": "location_energy_if_side_full", "amount": 1}]}

    if re.fullmatch(r"The player winning here gets \+1 Energy each turn\.", text):
        return {"effects": [{"op": "location_energy_if_winning", "amount": 1}]}

    if match := re.fullmatch(
        r"If you have (\d+) or more Power here, \+1 Energy each turn\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_energy_if_power_at_least",
                    "amount": 1,
                    "min_power": int(match.group(1)),
                }
            ]
        }

    if re.fullmatch(r"Draw the bottom card of your deck\.", text):
        return {"effects": [{"op": "location_draw_bottom", "count": 1}]}

    if match := re.fullmatch(r"Draw a (\d+)-Cost card from your deck\.", text):
        return {
            "effects": [
                {
                    "op": "location_draw_cost",
                    "cost": int(match.group(1)),
                    "count": 1,
                }
            ]
        }

    if re.fullmatch(
        r"Copy the highest-Cost card in your deck into your hand\.", text
    ):
        return {"effects": [{"op": "location_copy_highest_cost_deck"}]}

    if re.fullmatch(
        r"Copy the highest-Cost card in your opponent's hand\.", text
    ):
        return {"effects": [{"op": "location_copy_highest_cost_opponent_hand"}]}

    if match := re.fullmatch(
        r"Shuffle your hand into your deck\. Draw (\d+) cards\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_shuffle_hand_draw",
                    "count": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(r"After turn (\d+), shuffle your hand into your deck\. Draw (\d+) cards\.", text):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": int(match.group(1)),
                    "effects": [
                        {
                            "op": "shuffle_hand_draw",
                            "count": int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"Add a random (\d+)-Cost card to each player's hand\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_add_random_cost_each_hand",
                    "cost": int(match.group(1)),
                }
            ]
        }

    if re.fullmatch(r"Give a card in each player’s hand \+1 Cost\.", text):
        return {
            "effects": [
                {
                    "op": "location_modify_each_hand_cost",
                    "amount": 1,
                    "count": 1,
                }
            ]
        }

    if re.fullmatch(r"Give \+2 Power to cards in players' hands\.", text):
        return {
            "effects": [
                {"op": "location_modify_each_hand_power", "amount": 2}
            ]
        }

    if re.fullmatch(
        r"You can only play this at locations where you are winning\.", text
    ):
        return {"statics": [{"op": "play_only_if_winning"}]}

    if re.fullmatch(
        r"You can only play this where you have a 1-Cost card\.", text
    ):
        return {
            "statics": [{"op": "play_only_if_own_cost_card", "cost": 1}]
        }

    if re.fullmatch(
        r"You can't play this after turn 3\. Ongoing: You can't play cards here\.",
        text,
    ):
        return {
            "statics": [
                {"op": "play_only_before_turn", "turn": 3},
                {"op": "lock_owner_play_here"},
            ]
        }

    if re.fullmatch(
        r"Ongoing: \+4 Power if you’ve discarded a card\. "
        r"\+4 Power if one of your cards has been destroyed\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "conditional_power",
                    "amount": 4,
                    "condition": {"op": "has_discarded"},
                },
                {
                    "op": "conditional_power",
                    "amount": 4,
                    "condition": {"op": "has_destroyed"},
                },
            ]
        }

    if match := re.fullmatch(
        r"After you play a card with (\d+) or more Power, this gains "
        r"\+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_you_play",
                    "params": {"min_power": int(match.group(1))},
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "self",
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"End of Turn: \+(\d+) Power if you played \(exactly\) "
        r"(\d+) cards\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "condition": {
                        "op": "played_exactly_this_turn",
                        "n": int(match.group(2)),
                    },
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "self",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"End of Turn: If you played \(exactly\) (\d+) cards, "
        r"give them \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "condition": {
                        "op": "played_exactly_this_turn",
                        "n": int(match.group(1)),
                    },
                    "effects": [
                        {
                            "op": "buff_cards_played_this_turn",
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"End of Turn: Add a DoomBot 2099 to a random location if you "
        r"played \(exactly\) 1 card\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "condition": {
                        "op": "played_exactly_this_turn",
                        "n": 1,
                    },
                    "effects": [
                        {
                            "op": "add_to_random_location",
                            "card_def_id": "DoomBot2099",
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"While this is in your hand, you can't draw cards\.", text
    ):
        return {"statics": [{"op": "block_draw_while_in_hand"}]}

    if re.fullmatch(
        r"On Reveal: Add a 5-Power DoomBot to each other location\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_to_other_locations",
                            "card_def_id": "DoomBot",
                            "count": 1,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"Ongoing: Your other DoomBots and Doom have \+1 Power\.", text
    ):
        return {
            "statics": [
                {
                    "op": "aura_named_owner_cards",
                    "card_def_id": "DoomBot2099",
                    "amount": 1,
                },
                {
                    "op": "aura_named_owner_cards",
                    "card_def_id": "DrDoom",
                    "amount": 1,
                },
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Set the Power of all cards in your (deck|hand) to (\d+)\.",
        text,
    ):
        target = "your_deck" if match.group(1) == "deck" else "your_hand"
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "set_power",
                            "target": target,
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Give each (\d+)-Cost card in your deck -(\d+) Cost\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_cost",
                            "target": "your_deck_cost_eq",
                            "cost": int(match.group(1)),
                            "amount": -int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Afflict your other cards here with -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_other_cards_here",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: \+1 Max Energy\. Ongoing: You can only play 1 card a turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "gain_energy", "amount": 1}],
                }
            ],
            "statics": [{"op": "limit_one_card_per_turn"}],
        }

    if re.fullmatch(
        r"Start of Turn: Steal 1 bonus Energy from your opponent\. "
        r"\(if they have any\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "effects": [{"op": "steal_energy", "amount": 1}],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Set the Cost and Power of your deck's top card to 0\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "set_cost_and_power", "target": "deck_top"}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: Your (\d+)-Cost cards have \+(\d+) Power\.", text
    ):
        return {
            "statics": [
                {
                    "op": "aura_filtered_cards",
                    "owner": "your",
                    "cost_eq": int(match.group(1)),
                    "amount": int(match.group(2)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: Your cards with no abilities have \+(\d+) Power\.", text
    ):
        return {
            "statics": [
                {
                    "op": "aura_filtered_cards",
                    "owner": "your",
                    "no_ability": True,
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: Enemy cards here have \+(\d+) Power\.", text
    ):
        return {
            "statics": [
                {
                    "op": "aura_filtered_cards",
                    "owner": "enemy",
                    "location": "here",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: (\d+)-Cost or more cards here have -(\d+) Power\.", text
    ):
        return {
            "statics": [
                {
                    "op": "aura_filtered_cards",
                    "owner": "any",
                    "location": "here",
                    "cost_min": int(match.group(1)),
                    "amount": -int(match.group(2)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: (\d+)-Cost or less cards here have -(\d+) Power\.", text
    ):
        return {
            "statics": [
                {
                    "op": "aura_filtered_cards",
                    "owner": "any",
                    "location": "here",
                    "cost_max": int(match.group(1)),
                    "amount": -int(match.group(2)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each other Ongoing card you have in play\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "per_filtered_cards",
                    "owner": "your",
                    "keyword": "ongoing",
                    "exclude_self": True,
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for EACH On Reveal card in play\.", text
    ):
        return {
            "statics": [
                {
                    "op": "per_filtered_cards",
                    "owner": "any",
                    "keyword": "on_reveal",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(r"Created cards here have \+(\d+) Power\.", text):
        return {
            "effects": [
                {
                    "op": "location_power_aura_created",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Set ALL cards here to (\d+) Power\.", text):
        amount = int(re.search(r"(\d+)", text).group(1))
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "set_power",
                            "target": "all_cards_here",
                            "amount": amount,
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Afflict all other cards with -(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "all_other_cards",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Discard your hand\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "discard",
                            "target": "your_hand",
                            "count": 100,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"On Reveal: Return your (\d+)-Cost cards to your hand\.", text):
        cost = int(re.search(r"(\d+)", text).group(1))
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "return_to_hand",
                            "target": "your_cards_cost_eq",
                            "cost": cost,
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Shuffle (\d+) Rocks into your opponent's deck\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "shuffle_into_opponent_deck",
                            "card_def_id": "Rock",
                            "count": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Add a Rock to your side of this location\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_to_self_location",
                            "card_def_id": "Rock",
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Move an enemy 1 or 2-Cost card to this location\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "move",
                            "target": "enemy_cards_cost_in",
                            "costs": [1, 2],
                            "location": "self_location",
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Draw all cards that cost 0 from your deck\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "draw_all_cost_eq", "cost": 0}],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Your opponent draws (\d+) cards\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "draw",
                            "recipient": "opponent",
                            "count": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"Moveable once\.", text):
        return {"statics": [{"op": "moveable", "amount": 1}]}

    if re.fullmatch(
        r"Moveable once\. Nothing can stop you from moving or playing this "
        r"to any location\.",
        text,
    ):
        return {
            "statics": [
                {"op": "moveable", "amount": 1},
                {"op": "ignore_location_play_restrictions"},
                {"op": "ignore_move_restrictions"},
            ]
        }

    if re.fullmatch(r"Moveable once\. When this moves, replace its location with a random new one\.", text):
        return {
            "statics": [{"op": "moveable", "amount": 1}],
            "triggers": [
                {
                    "event": "on_self_moved",
                    "effects": [{"op": "replace_location", "mode": "random"}],
                }
            ],
        }

    if re.fullmatch(
        r"Moveable once\. When this moves to a location, afflict an enemy "
        r"card there with -(\d+) Power\.",
        text,
    ):
        amount = int(re.search(r"-(\d+)", text).group(1))
        return {
            "statics": [{"op": "moveable", "amount": 1}],
            "triggers": [
                {
                    "event": "on_self_moved",
                    "effects": [
                        {
                            "op": "afflict_random_enemy_here",
                            "amount": -amount,
                        }
                    ],
                }
            ],
        }

    if re.fullmatch(
        r"Moveable once\. When this moves to a location, steal (\d+) Power "
        r"from the highest-Power enemy there\.",
        text,
    ):
        amount = int(re.search(r"steal (\d+)", text).group(1))
        return {
            "statics": [{"op": "moveable", "amount": 1}],
            "triggers": [
                {
                    "event": "on_self_moved",
                    "effects": [
                        {
                            "op": "steal_power_from_highest_enemy_here",
                            "amount": amount,
                        }
                    ],
                }
            ],
        }

    if re.fullmatch(
        r"Moveable once\. Ongoing: Enemy cards here can't move\.", text
    ):
        return {
            "statics": [
                {"op": "moveable", "amount": 1},
                {"op": "block_enemy_move_here"},
            ]
        }

    if re.fullmatch(r"When this moves, double its Power\.", text):
        return {
            "triggers": [
                {
                    "event": "on_self_moved",
                    "effects": [
                        {"op": "multiply_power", "target": "self", "factor": 2}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"When an enemy card moves here, afflict it with -(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "when_card_moved_here",
                    "effects": [
                        {
                            "op": "afflict_moved_enemy",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"Your cards reveal here with \+1 Power\. Moveable once\.", text
    ):
        return {
            "statics": [
                {"op": "aura_other_cards_here", "amount": 1},
                {"op": "moveable", "amount": 1},
            ]
        }

    if match := re.fullmatch(r"When Destroyed: Replace this with the ([^.]+)\.", text):
        resolved = _resolve_name(match.group(1), names)
        if resolved:
            return {
                "triggers": [
                    {
                        "event": "on_destroyed",
                        "effects": [
                            {
                                "op": "replace_self_with_named",
                                "card_def_id": resolved,
                            }
                        ],
                    }
                ]
            }

    if match := re.fullmatch(
        r"When Destroyed: Replace this with a (\d+)-Cost card from your "
        r"hand or deck(?: with \+(\d+) Power)?\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_destroyed",
                    "effects": [
                        {
                            "op": "replace_self_with_hand_or_deck",
                            "cost": int(match.group(1)),
                            "power": int(match.group(2) or 0),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"When Destroyed: Return this to your hand, then give all cards in "
        r"your hand \+1 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_destroyed",
                    "effects": [
                        {"op": "return_to_hand", "target": "self"},
                        {
                            "op": "modify_power",
                            "target": "your_hand",
                            "amount": 1,
                        },
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"Ongoing: Cards in your hand cost 1 less\. \(minimum 1\)", text
    ):
        return {
            "statics": [
                {
                    "op": "cost_aura_filtered",
                    "owner": "your",
                    "zone": "hand",
                    "amount": -1,
                    "minimum": 1,
                }
            ]
        }

    if re.fullmatch(
        r"Ongoing: Your created cards cost 1 less\. \(minimum 1\)", text
    ):
        return {
            "statics": [
                {
                    "op": "cost_aura_filtered",
                    "owner": "your",
                    "created": True,
                    "amount": -1,
                    "minimum": 1,
                }
            ]
        }

    if re.fullmatch(
        r"Ongoing: Your cards with 1 or less Power cost 1 less\. "
        r"\(minimum 1\)",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "cost_aura_filtered",
                    "owner": "your",
                    "power_max": 1,
                    "amount": -1,
                    "minimum": 1,
                }
            ]
        }

    if match := re.fullmatch(
        r"Costs (\d+) less for each of your created cards in play\.", text
    ):
        return {
            "statics": [
                {
                    "op": "cost_reduction_per_filtered_in_play",
                    "owner": "your",
                    "created": True,
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Costs (\d+) less for each of your cards that has (\d+) or more Power\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "cost_reduction_per_filtered_in_play",
                    "owner": "your",
                    "power_min": int(match.group(2)),
                    "exclude_self": True,
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Costs (\d+) if you have the highest Power among cards in play\.", text
    ):
        return {
            "statics": [
                {
                    "op": "cost_set_if_highest_power_in_play",
                    "amount": int(match.group(1)),
                }
            ]
        }

    if re.fullmatch(
        r"This card’s cost is reduced by the cost of your deck’s top card\.", text
    ):
        return {"statics": [{"op": "cost_reduction_by_own_deck_top"}]}

    if match := re.fullmatch(
        r"On Reveal: Compare the Power of the top (\d+) cards of both decks\. "
        r"If your total is higher, \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "ares_deck_compare",
                            "count": int(match.group(1)),
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Afflict cards in your opponent's hand with -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "opponent_hand",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Afflict the lowest-Power card in each player's hand "
        r"with -(\d+) Power\.",
        text,
    ):
        amount = -int(match.group(1))
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "modify_power", "target": "hand_lowest_power", "amount": amount},
                        {"op": "modify_power", "target": "opponent_hand_lowest_power", "amount": amount},
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Each player discards the lowest-Power character from "
        r"their hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "discard", "target": "hand_lowest_power"},
                        {"op": "discard", "target": "opponent_hand_lowest_power"},
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Discard an even-costed card from each player's hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "discard", "target": "hand_even_cost"},
                        {"op": "discard", "target": "opponent_hand_even_cost"},
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Give a card in your opponent's hand \+1 Cost\. "
        r"\(maximum 6\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_cost",
                            "target": "opponent_hand_random",
                            "amount": 1,
                            "maximum": 6,
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Steal (\d+) Power from each other card here\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "steal_from_each_other_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Gain \+(\d+) Power for each other card you played this turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "power_per_other_played_this_turn",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Set this card’s Power equal to that of the last card "
        r"you played\. \(if able\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "set_power_to_previous_played"}],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: \+(\d+) Power for each of your other cards in play "
        r"with increased Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "power_per_increased_other",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: Your cards with increased Power have \+(\d+) Power\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "aura_filtered_cards",
                    "owner": "your",
                    "increased_power": True,
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: Adjacent locations have \+(\d+) Power\.", text
    ):
        return {
            "statics": [
                {"op": "aura_adjacent_locations", "amount": int(match.group(1))}
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Steal (\d+) Power from the top character of your "
        r"opponent's deck\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "steal_from_opponent_deck_top",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"After turn 3, add The Destroyer to the winning side\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 3, "effects": [{"op": "add_named_to_winning_side", "card_def_id": "Destroyer"}]}]}
    if re.fullmatch(r"After turn 3, add a Rock to the losing player's side\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 3, "effects": [{"op": "add_named_to_losing_side", "card_def_id": "Rock"}]}]}
    if re.fullmatch(r"After turn 3, transform all cards here into the Hulk\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 3, "effects": [{"op": "transform_all_here", "card_def_id": "Hulk"}]}]}
    if re.fullmatch(r"After turn 4, the winner here gets \+1 Max Energy\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 4, "effects": [{"op": "grant_max_energy_winner", "amount": 1}]}]}
    if re.fullmatch(r"After turn 4, end the game\.", text):
        return {"effects": [{"op": "location_end_game_after_turn", "turn": 4}]}
    if re.fullmatch(r"At the end of turn 4, end the game\.", text):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [{"op": "end_game"}],
                }
            ]
        }
    if re.fullmatch(r"After turn 5, end the game\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 5, "effects": [{"op": "end_game"}]}]}
    if re.fullmatch(r"After turn 5, flood the other locations\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 5, "effects": [{"op": "flood_other_locations"}]}]}
    if match := re.fullmatch(r"Add a (\d+)-Cost card from your deck here\.", text):
        return {"effects": [{"op": "location_add_cost_from_deck", "cost": int(match.group(1))}]}
    if re.fullmatch(r"Add the lowest-Cost card from each player’s deck here\.", text):
        return {"effects": [{"op": "location_add_lowest_cost_from_each_deck"}]}
    if re.fullmatch(r"After turn 5, put a card from each player's hand here\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 5, "effects": [{"op": "add_card_from_each_hand"}]}]}
    if re.fullmatch(r"End of Turn: If there is more than one card here, destroy them\.", text):
        return {"effects": [{"op": "location_end_turn_destroy_all_if_multiple"}]}
    if re.fullmatch(r"After turn 3, return cards here to hand\. Double their Power\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 3, "effects": [{"op": "return_all_here_double_power"}]}]}
    if re.fullmatch(r"After turn 3, all cards here switch sides\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 3, "effects": [{"op": "switch_all_cards_here"}]}]}
    if re.fullmatch(r"After turn 5, move all cards here to other random locations\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": 5, "effects": [{"op": "move_all_here_random_other"}]}]}
    if re.fullmatch(r"Power here doesn't count toward winning the game\.", text):
        return {"effects": [{"op": "location_power_does_not_count"}]}
    if re.fullmatch(r"Card text is disabled here\.", text):
        return {"effects": [{"op": "location_card_text_disabled"}]}
    if re.fullmatch(r"Ongoing effects are disabled here\.", text):
        return {"effects": [{"op": "location_ongoing_disabled"}]}
    if match := re.fullmatch(r"Cards reveal here with \+(\d+) Power\.", text):
        return {"effects": [{"op": "location_power_aura", "amount": int(match.group(1))}]}
    if match := re.fullmatch(
        r"Cards here have \+(\d+) Power for EACH Snap this game\.", text
    ):
        return {"effects": [{"op": "location_power_aura_per_snap", "amount": int(match.group(1))}]}
    if match := re.fullmatch(
        r"Your cards here have \+(\d+) Power for each Ongoing among them\.", text
    ):
        return {"effects": [{"op": "location_power_aura_per_ongoing_owner", "amount": int(match.group(1))}]}
    if match := re.fullmatch(
        r"Whoever has more cards here gets \+(\d+) Power\.", text
    ):
        return {"effects": [{"op": "location_power_aura_if_more_cards", "amount": int(match.group(1))}]}
    if re.fullmatch(r"After you play a card here, move it to the middle location\.", text):
        return {
            "triggers": [
                {
                    "event": "after_you_play",
                    "params": {"here_only": True},
                    "effects": [
                        {"op": "move", "target": "trigger_card", "location": "middle"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After you play a card here, you get \+1 Energy next turn\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "after_you_play",
                    "params": {"here_only": True},
                    "effects": [{"op": "gain_energy_next_turn", "amount": 1}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Add the top card of your deck to this location\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "play_deck_top_here"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Copy the character that costs the least from your "
        r"opponent's hand into your hand\. Give it \+2 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "copy_lowest_cost_opponent_hand",
                            "amount": 2,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Pull the lowest-Power character from your opponent's "
        r"hand to their side of this location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "pull_lowest_power_opponent_hand_here"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Destroy one of your other cards here to copy it at the "
        r"other locations\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "destroy_other_here_copy_other_locations"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each time you discarded a card this game\.",
        text,
    ):
        return {"statics": [{"op": "per_discard_count", "amount": int(match.group(1))}]}
    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each card in your opponent's hand\.", text
    ):
        return {"statics": [{"op": "per_opponent_hand_card", "amount": int(match.group(1))}]}
    if match := re.fullmatch(
        r"End of Turn: You lose (\d+) Max Energy and this gains \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {"op": "lose_max_energy", "amount": int(match.group(1))},
                        {"op": "modify_power", "target": "self", "amount": int(match.group(2))},
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Start of Turn \(after drawing\) : \+(\d+) Power if your hand is full\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "condition": {"op": "hand_full"},
                    "effects": [{"op": "modify_power", "target": "self", "amount": int(match.group(1))}],
                }
            ]
        }
    if match := re.fullmatch(
        r"Ongoing: Nobody can play cards that cost (\d+) or more here\.", text
    ):
        return {"statics": [{"op": "block_play_cost_ge_here", "amount": int(match.group(1))}]}
    if re.fullmatch(
        r"You can only play this where an enemy is afflicted with negative Power\.",
        text,
    ):
        return {"statics": [{"op": "play_only_if_enemy_negative"}]}
    if re.fullmatch(r"You can only play this at the left location\.", text):
        return {"statics": [{"op": "play_only_location", "location": 0}]}
    if re.fullmatch(
        r"If you played a card last turn, you can't play this\.", text
    ):
        return {"statics": [{"op": "play_only_if_no_play_last_turn"}]}
    if re.fullmatch(r"When Discarded: Fill your hand with random cards\.", text):
        return {"triggers": [{"event": "on_discarded", "effects": [{"op": "fill_hand_random"}]}]}
    if re.fullmatch(
        r"When Discarded: Fill your hand with random cards\. "
        r"Give them -1 Cost\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_discarded",
                    "effects": [
                        {"op": "fill_hand_random", "cost_delta": -1}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"When Discarded: This jumps to your lowest-Power location\. "
        r"\(that isn't full\)",
        text,
    ):
        return {"triggers": [{"event": "on_discarded", "effects": [{"op": "jump_to_lowest_power_location"}]}]}
    if match := re.fullmatch(
        r"When Discarded: Put this back with -(\d+) Cost\.", text
    ):
        return {"triggers": [{"event": "on_discarded", "effects": [{"op": "return_with_cost_delta", "amount": -int(match.group(1))}]}]}
    if match := re.fullmatch(
        r"When Discarded: Put this back and give \+(\d+) Power to itself "
        r"and one of your cards in play\.",
        text,
    ):
        return {"triggers": [{"event": "on_discarded", "effects": [{"op": "return_and_buff_self_and_random_play", "amount": int(match.group(1))}]}]}
    if re.fullmatch(
        r"On Reveal: Swap the Power and Cost of all cards in your deck\.", text
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "swap_cost_power_deck"}]}]}
    if re.fullmatch(
        r"On Reveal: Reset all cards here to their original Power\.", text
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "reset_power_here"}]}]}
    if re.fullmatch(
        r"On Reveal: Replace this location with 'Limbo'\. Doesn't work after turn 5\.",
        text,
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "replace_location_named", "location_def_id": "Limbo"}]}]}
    if re.fullmatch(
        r"On Reveal: Replace each other location with this one\.", text
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "copy_location_to_others"}]}]}
    if re.fullmatch(
        r"On Reveal: Swap the positions of the other two locations\.", text
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "swap_other_locations"}]}]}
    if re.fullmatch(
        r"On Reveal: Flood this location\. Next turn is the last turn cards "
        r"can be played here\.",
        text,
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "flood_location"}]}]}
    if re.fullmatch(r"You can't play cards here 2 turns in a row\.", text):
        return {"effects": [{"op": "location_block_if_played_previous_turn"}]}
    if re.fullmatch(r"You can't play your first card here each turn\.", text):
        return {"effects": [{"op": "location_block_first_card"}]}
    if match := re.fullmatch(r"On turn (\d+), cards cost (\d+) more\.", text):
        return {"effects": [{"op": "location_cost_delta_on_turn", "turn": int(match.group(1)), "amount": int(match.group(2))}]}
    if match := re.fullmatch(r"On turn (\d+), get \+(\d+) Energy\.", text):
        return {"effects": [{"op": "location_scheduled_effect", "turn": int(match.group(1)), "effects": [{"op": "gain_energy_each", "amount": int(match.group(2))}]}]}
    if match := re.fullmatch(
        r"On Reveal: Afflict the lowest-Power enemy card here with -(\d+) "
        r"Power and remove its text\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "modify_power", "target": "lowest_power_enemy_here", "amount": -int(match.group(1))},
                        {"op": "remove_abilities", "target": "lowest_power_enemy_here"},
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Move an enemy card here one location to the right\.", text
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "move", "target": "enemy_card_here_random", "direction": 1}]}]}
    if match := re.fullmatch(
        r"On Reveal: Return your other cards here to your hand\. "
        r"\+(\d+) Power for each returned\.",
        text,
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "return_other_here_buff_per_returned", "amount": int(match.group(1))}]}]}
    if re.fullmatch(
        r"After you play a card here, destroy it to get \+2 Energy next turn\.",
        text,
    ):
        return {"effects": [{"op": "location_when_card_played_here", "effects": [{"op": "destroy", "target": "self"}, {"op": "gain_energy_next_turn", "amount": 2}]}]}
    if re.fullmatch(
        r"After you play a card here this turn, banish the top card of your "
        r"opponent's deck\.",
        text,
    ):
        return {"effects": [{"op": "location_when_card_played_here", "effects": [{"op": "banish", "target": "opponent_deck_top"}]}]}
    if re.fullmatch(
        r"After you play a card here, shuffle 3 rocks into your deck\.", text
    ):
        return {"effects": [{"op": "location_when_card_played_here", "effects": [{"op": "add_to_deck", "card_def_id": "Rock", "count": 3}]}]}
    if re.fullmatch(r"After you play a card here, discard a card\.", text):
        return {"effects": [{"op": "location_when_card_played_here", "effects": [{"op": "discard", "target": "hand_random"}]}]}
    if re.fullmatch(
        r"Your next play here gains \+2 Power for each of your Snaps\.", text
    ):
        return {"effects": [{"op": "location_when_card_played_here", "effects": [{"op": "modify_power_per_snap", "target": "self", "amount": 2}]}]}
    if re.fullmatch(
        r"The next card you play here gains \+3 Power and moves\.", text
    ):
        return {"effects": [{"op": "location_when_card_played_here", "effects": [{"op": "modify_power", "target": "self", "amount": 3}, {"op": "move", "target": "self", "direction": 1}]}]}
    if re.fullmatch(r"The next card you play here switches sides\.", text):
        return {"effects": [{"op": "location_when_card_played_here", "effects": [{"op": "switch_sides", "target": "self"}]}]}
    if re.fullmatch(r"The next card you play here is destroyed\.", text):
        return {"effects": [{"op": "location_when_card_played_here", "effects": [{"op": "destroy", "target": "self"}]}]}
    if re.fullmatch(
        r"Start of Turn: Return this to your hand\. When this returns to "
        r"your hand, \+1 Power\.",
        text,
    ):
        return {
            "triggers": [
                {"event": "start_of_turn", "effects": [{"op": "return_to_hand", "target": "self"}]},
                {"event": "on_returned_to_hand", "effects": [{"op": "modify_power", "target": "self", "amount": 1}]},
            ]
        }
    if re.fullmatch(
        r"When you draw a card, give it -1 Cost if this is your only card here\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_any_card_drawn",
                    "condition": {"op": "only_card_here"},
                    "effects": [{"op": "modify_cost", "target": "trigger_card", "amount": -1}],
                }
            ]
        }
    if re.fullmatch(
        r"When you draw a card, add this card's Power to it\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_any_card_drawn",
                    "effects": [{"op": "boost_trigger_card_by_source_power"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"When you draw a card, give it \+(\d+) Power\.", text
    ):
        return {"effects": [{"op": "location_draw_power", "amount": int(match.group(1))}]}
    if re.fullmatch(
        r"When you draw a card, reduce its Cost by 2\.", text
    ):
        return {"effects": [{"op": "location_draw_cost_delta", "amount": -2}]}
    if re.fullmatch(
        r"When you draw a card, reduce its Cost by 3 for this turn only\.", text
    ):
        return {"effects": [{"op": "location_draw_cost_delta", "amount": -3}]}
    if re.fullmatch(
        r"On Reveal: Remove the text from all unrevealed enemy characters here\.",
        text,
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "remove_abilities", "target": "unrevealed_enemy_cards_here"}]}]}
    if re.fullmatch(
        r"On Reveal: Remove the abilities from all End of Turn cards here\.", text
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "remove_abilities", "target": "end_of_turn_cards_here"}]}]}
    if match := re.fullmatch(
        r"On Reveal: Remove the text from (\d+)-Cost or more cards in your "
        r"opponent's hand\.",
        text,
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "remove_abilities", "target": "opponent_hand_cost_ge", "cost": int(match.group(1))}]}]}
    if re.fullmatch(
        r"On Reveal: Remove the abilities from all Ongoing cards in your deck\.",
        text,
    ):
        return {"triggers": [{"event": "on_reveal", "effects": [{"op": "remove_abilities", "target": "your_ongoing_cards_deck"}]}]}
    if match := re.fullmatch(
        r"On Reveal: Each card in your hand gives one of your other cards in "
        r"play \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_random_other_per_hand_card",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Give one of your (\d+), (\d+), and (\d+)-Cost "
        r"characters \+(\d+) Power each\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_random_character_per_cost",
                            "costs": [
                                int(match.group(1)),
                                int(match.group(2)),
                                int(match.group(3)),
                            ],
                            "amount": int(match.group(4)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: EACH player randomly gives a card in their hand -(\d+) "
        r"Cost for each different Cost among their cards in play\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "reduce_random_hand_costs_by_play_cost_variety",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Afflict an enemy card with -(\d+) Power\. Repeat on a "
        r"different enemy for each of your unspent Energy\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "afflict_random_enemies_per_unspent_energy",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"When you discard a card, this gains \+(\d+) Power and Moveable "
        r"next turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_you_discard",
                    "effects": [
                        {
                            "op": "buff_self_and_enable_next_turn_move",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Discard the lowest-Power character from your hand\. "
        r"Remove that card's Power from this\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "discard_lowest_character_and_reduce_self"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Add a random 1-Cost character to each location\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_random_character_to_each_location",
                            "cost": 1,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Invert the Power of the lowest-Power card\(s\) here\. "
        r"\(positive becomes negative and vice versa\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "invert_lowest_power_here"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Destroy your lowest-Power card at each other location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "destroy_lowest_power_at_other_locations"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Move to another location and pull an enemy card from "
        r"here to there\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "move_with_random_enemy"}],
                }
            ]
        }
    if match := re.fullmatch(r"When Destroyed: Replace this with (.+?)\.", text):
        target = _resolve_name(match.group(1), names)
        if target:
            return {
                "triggers": [
                    {
                        "event": "on_destroyed",
                        "effects": [
                            {
                                "op": "replace_self_with_named",
                                "card_def_id": target,
                            }
                        ],
                    }
                ]
            }
    if re.fullmatch(
        r"On Reveal: Set your Max Energy equal to this card's Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "set_max_energy_to_self_power"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: \+(\d+) Power for each different Power among all other "
        r"cards here\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_self_for_distinct_power_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: \+(\d+) Power to your cards at the left location if it's "
        r"an odd turn, otherwise give to the right location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_cards_at_turn_side",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Give your highest-Power card here \+(\d+) Power\. "
        r"You get \+(\d+) Energy next turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_highest_power_here",
                            "amount": int(match.group(1)),
                        },
                        {
                            "op": "gain_energy_next_turn",
                            "amount": int(match.group(2)),
                        },
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: One of your other cards here with the lowest Power "
        r"switches sides\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "switch_lowest_power_other_here"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Afflict an enemy card here with -(\d+) Power and move "
        r"it right\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "afflict_random_enemy_here_and_move_right",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Discard the leftmost card in your hand to add a random "
        r"card with the same Cost to your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "discard_leftmost_and_add_same_cost"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Remove the abilities on the next card you play\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "arm_next_card_no_ability"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: For each location, shuffle a Rock into the losing "
        r"player's deck\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "shuffle_rocks_into_losing_decks"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Give (\d+) characters in your hand \+(\d+) Power\. "
        r"You can't play them next turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_random_characters_in_hand_and_lock",
                            "count": int(match.group(1)),
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: All cards cost a maximum of (\d+) until the end of next "
        r"turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "limit_all_card_costs_through_next_turn",
                            "maximum": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: For each of your full locations, give one of your cards "
        r"there \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_random_card_at_each_full_location",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Remove the text of a (\d+)-Cost or lower enemy "
        r"character here\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "silence_random_enemy_character_here",
                            "max_cost": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Destroy your highest-Power card here to afflict an "
        r"enemy card here with that much negative Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "destroy_highest_here_to_afflict_random_enemy"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Repeat the On Reveal abilities of your other cards here, "
        r"then destroy them\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "repeat_other_on_reveal_here_and_destroy"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Transform your other cards here into copies of the "
        r"highest-Power one\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "transform_others_to_highest_power_copy"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Give the next card you play Power equal to this card's "
        r"Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "arm_next_card_power_from_self"}],
                }
            ]
        }
    if re.fullmatch(r"On Reveal: Put a card from your hand here\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "put_random_hand_card_here"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: For each location you're winning, steal (\d+) Power "
        r"from the top character of your opponent’s deck\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "steal_from_first_deck_character_per_winning_location",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: For each different Cost among your cards in play, steal "
        r"(\d+) Power from an enemy card here\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "steal_from_random_enemy_here_per_distinct_own_cost",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: Next turn, you get \+(\d+) Energy\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "gain_energy_next_turn",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(r"Activate: Discard a card from your hand\.", text):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "discard", "target": "hand_random", "count": 1}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Add a Widow's Bite to your opponent's hand\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "add_to_opponent_hand",
                            "card_def_id": "WidowsBite",
                            "count": 1,
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: Afflict the highest-Power enemy card with -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "highest_power_enemy",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Afflict an enemy card here with negative Power equal to "
        r"this card's Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "afflict_random_enemy_here_equal_self_power"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: For each unspent Energy, give a card in your hand -1 Cost\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "reduce_random_hand_cost_per_unspent_energy"}
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: Give your End of Turn cards \+(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "buff_end_of_turn_cards",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: Give one of your cards at each other location \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "buff_random_card_at_each_other_location",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Until the end of next turn, your 1-Cost cards cost 0\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [{"op": "zero_one_cost_through_next_turn"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: Discard all cards that cost (\d+) or less from your hand\. "
        r"Afflict that many different enemy cards with -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "discard_low_cost_and_afflict_distinct_enemies",
                            "max_cost": int(match.group(1)),
                            "amount": -int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: \+(\d+) Power for each (\d+)-Cost or more card you have "
        r"here and in hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "buff_self_per_high_cost_here_and_hand",
                            "amount": int(match.group(1)),
                            "minimum_cost": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Destroy an enemy created card here\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [{"op": "destroy_random_created_enemy_here"}],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Destroy an enemy card here with less Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [{"op": "destroy_random_weaker_enemy_here"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: Give your other cards here \+(\d+) Power and move them "
        r"to the right\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "buff_other_here_and_move_right",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(r"Activate: Draw a created card from your deck\.", text):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [{"op": "draw_random_created_card"}],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Give the next card you play Power equal to this card’s "
        r"Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [{"op": "arm_next_card_power_from_self"}],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Add an exact clone of this to another location\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [{"op": "copy_source_exact_other_location"}],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Replace the text of a random character in your "
        r"opponent's hand with \"oink!\"",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "silence_random_character_in_opponent_hand"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Immediately Activate your other cards here\. "
        r"\(without using up their Activate abilities\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "activate_other_cards_here_without_consuming"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: This turn, your End of Turn abilities repeat\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "repeat_end_of_turn_this_turn", "amount": 1}
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: Give your card that last moved \+(\d+) Power and move "
        r"it back to its previous location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "buff_and_return_last_moved",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: Destroy your other cards here to get \+(\d+) Power for "
        r"each\. Move to a location you're losing\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "destroy_other_here_and_move_losing",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Resurrect your opponent's highest-Power discarded or "
        r"destroyed card on your side of this location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "resurrect_highest_enemy_graveyard_here"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: After you play your next card, give it \+1 Power and "
        r"move it to the right\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "arm_next_card_bonus_and_move_right"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Destroy the next card you play this turn to gain its "
        r"Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [{"op": "arm_next_card_destroy_for_source"}],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: After you play your next character, swap it with one "
        r"from your deck\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [{"op": "arm_next_character_swap"}],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Copy the text of a character in your deck with Cost "
        r"equal to your unspent Energy\. \(without using its On Reveal \)?",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "copy_text_from_deck_by_unspent_energy"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Merge your lowest-Cost card here into this\. Copy its "
        r"text like it just revealed\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {"op": "merge_lowest_cost_other_into_self_and_copy"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Activate: Create a 1-Cost card at another location\. Increase "
        r"the Cost each time you're winning here as the turn starts\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "askanison_spawn_one_cost_card_at_another_location",
                            "base_cost": 1,
                        }
                    ],
                },
                {
                    "event": "start_of_turn",
                    "condition": {"op": "winning_here"},
                    "effects": [
                        {
                            "op": "increment_askanison_created_cost",
                            "base_cost": 1,
                        }
                    ],
                },
            ]
        }
    if re.fullmatch(
        r"Objective: This has (\d+) or more Power ➤ Give one of your cards "
        r"at each location \+(\d+) Power\.",
        text,
    ):
        match = re.fullmatch(
            r"Objective: This has (\d+) or more Power ➤ Give one of your cards "
            r"at each location \+(\d+) Power\.",
            text,
        )
        assert match is not None
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "power_at_least",
                        "n": int(match.group(1)),
                    },
                    "effects": [
                        {
                            "op": "buff_random_card_at_each_location",
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Objective: Have (\d+) different Powers among your other cards in "
        r"play ➤ \+(\d+) Power\.",
        text,
    ):
        match = re.fullmatch(
            r"Objective: Have (\d+) different Powers among your other cards in "
            r"play ➤ \+(\d+) Power\.",
            text,
        )
        assert match is not None
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "distinct_other_powers_at_least",
                        "n": int(match.group(1)),
                    },
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "self",
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Objective: Have (\d+) cards that are (\d+)-Cost or more in play "
        r"➤ Afflict the highest-Cost enemy card with -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "cards_in_play_with_cost_at_least",
                        "n": int(match.group(1)),
                        "cost": int(match.group(2)),
                    },
                    "effects": [
                        {
                            "op": "afflict_highest_cost_enemy",
                            "amount": -int(match.group(3)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Objective: Your cards are destroyed (\d+) times ➤ Resurrect one "
        r"here with \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "owner_cards_destroyed_at_least",
                        "n": int(match.group(1)),
                    },
                    "effects": [
                        {
                            "op": "resurrect_random_destroyed_here_buffed",
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Objective: End (\d+) turns in a row with unspent Energy ➤ Give "
        r"your other cards here and in your hand \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "ended_unspent_energy_streak_at_least",
                        "n": int(match.group(1)),
                    },
                    "effects": [
                        {
                            "op": "buff_other_here_and_hand",
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Objective: Have (\d+) cards with no abilities in play ➤ Steal "
        r"(\d+) Power from an enemy card here\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "no_ability_cards_in_play_at_least",
                        "n": int(match.group(1)),
                    },
                    "effects": [
                        {
                            "op": "steal_from_random_enemy_here",
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Objective: Play (\d+) total Cost of created cards ➤ Randomly "
        r"destroy up to (\d+) total Cost of enemy cards\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "played_created_cost_at_least",
                        "n": int(match.group(1)),
                    },
                    "effects": [
                        {
                            "op": "destroy_random_enemies_up_to_total_cost",
                            "total_cost": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Objective: Play (\d+) On Reveal cards ➤ Use the highest-Cost On "
        r"Reveal in your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "played_on_reveal_count_at_least",
                        "n": int(match.group(1)),
                    },
                    "effects": [
                        {"op": "use_highest_cost_on_reveal_in_hand"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Objective: Cards in play are afflicted with -(\d+) Power ➤ Put "
        r"a card from your hand here\.",
        text,
    ):
        match = re.fullmatch(
            r"Objective: Cards in play are afflicted with -(\d+) Power ➤ Put "
            r"a card from your hand here\.",
            text,
        )
        assert match is not None
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "total_power_reduction_in_play_at_least",
                        "n": int(match.group(1)),
                    },
                    "effects": [{"op": "put_random_hand_card_here"}],
                }
            ]
        }
    if re.fullmatch(
        r"You can't play this at the right location\. On Reveal: Add a "
        r"-(\d+) Power Void to the right location\.",
        text,
    ):
        return {
            "statics": [{"op": "play_cannot_location", "location": 2}],
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_named_to_location",
                            "card_def_id": "TheVoid",
                            "location": 2,
                        }
                    ],
                }
            ],
        }
    if re.fullmatch(
        r"On Reveal: Become a copy of a card in your opponent's hand\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "morph_into_random_opponent_hand"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Transform your lowest-Power character here into one "
        r"that costs 1 more\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "transform_lowest_power_here_cost_plus_one"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Transform your other characters here into random ones "
        r"that cost 1 more\. \(if possible\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "transform_other_characters_here_cost_plus_one"
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Replace the text of each card in your hand with text "
        r"from a random card of the same Cost\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "replace_hand_text_same_cost"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Steal the text from an enemy Ongoing card here\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "steal_text_random_enemy_ongoing_here"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Steal the text of the highest-Cost card in your "
        r"opponent's hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "steal_text_highest_cost_opponent_hand"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Copy the text of one of your Ongoing cards here onto "
        r"your other characters here\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "copy_random_ongoing_text_to_other_characters_here"
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Add an Illusion to another location\. Activate: Swap "
        r"Power with it\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "mysterio_add_illusion"}],
                },
                {
                    "event": "activate",
                    "effects": [{"op": "mysterio_swap_illusion_power"}],
                },
            ]
        }
    if match := re.fullmatch(
        r"Start of Turn: \+(\d+) Power for each bonus Energy you have\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "effects": [
                        {
                            "op": "buff_self_per_bonus_energy",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Start of Turn: \+(\d+) Energy if you have any cards with "
        r"increased Power in play\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "effects": [
                        {
                            "op": "gain_energy_if_increased_power_in_play",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Start of Turn: Give all cards in your hand \+(\d+) Power if "
        r"you’re winning here\. Otherwise, move this to another location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "effects": [
                        {
                            "op": "buff_hand_if_winning_else_move_self",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"End of Turn: If you used a Moveable ability, give a Moveable "
        r"card in your hand -1 Cost and \+2 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "buff_random_moveable_hand_if_moved",
                            "cost_amount": 1,
                            "power_amount": 2,
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"End of Turn: Afflict ALL other cards here with -(\d+) Power\. "
        r"Then destroy your other cards here with 0 Power or less\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "afflict_other_here_then_destroy_nonpositive",
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"End of Turn: \+(\d+) Power\. Once per game, if your side here is "
        r"full, double this card’s Power instead\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "buff_self_or_double_once_if_full",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(r"End of Turn: This moves if a player Snapped\.", text):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [{"op": "move_self_if_snapped"}],
                }
            ]
        }
    if re.fullmatch(
        r"End of Turn: Give a card in your hand -1 Cost or \+3 Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "reduce_cost_or_buff_random_hand",
                            "cost_amount": 1,
                            "power_amount": 3,
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"End of Turn: If you have the highest Power among cards in play, "
        r"give this and (\d+) characters in your hand \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "buff_self_and_two_hand_if_highest_power",
                            "count": int(match.group(1)),
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"End of Turn: \+(\d+) Power\. Once per game, if your side here is "
        r"full, destroy an enemy card here with less Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "buff_self_once_full_destroy_weaker_enemy",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"End of Turn: Cards here FIGHT! Destroy the weakest one\(s\)\.", text
    ):
        return {"effects": [{"op": "location_end_turn_fight"}]}
    if re.fullmatch(
        r"Ongoing: Your opponent's created cards cost 1 more\. "
        r"\(maximum 6\)",
        text,
    ):
        return {"statics": [{"op": "increase_enemy_created_cost"}]}
    if re.fullmatch(
        r"Ongoing: Double the Power reductions on all enemy cards\.", text
    ):
        return {"statics": [{"op": "double_enemy_power_reduction"}]}
    if match := re.fullmatch(
        r"Ongoing: Your opponent has -(\d+) Power at each other location\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "aura_opponent_other_locations",
                    "amount": -int(match.group(1)),
                }
            ]
        }
    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each turn in which you spent all your "
        r"Energy\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "per_turn_spent_all_energy",
                    "amount": int(match.group(1)),
                }
            ]
        }
    if re.fullmatch(
        r"Ongoing: The On Reveal abilities of your 1-Cost cards here repeat\.",
        text,
    ):
        return {"statics": [{"op": "repeat_cost_one_on_reveal_here"}]}
    if re.fullmatch(
        r"On Reveal: Add a card from your opponent's deck to their side of "
        r"this location\. If it has less Power, destroy it\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "gladiator_add_random_enemy_deck_card"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Move one of your other On Reveal cards here to the "
        r"middle location\. Its ability happens again\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "grandmaster_move_and_repeat_here"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Copy the enemy card\(s\) with the highest Power played "
        r"this turn, but on your side\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "leader_copy_highest_power_played_this_turn"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: If you play your next card at this location, double its "
        r"Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "arm_next_double_at_self_location"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Give your characters here \+(\d+) Power\. Costs 1 "
        r"less for each Moveable card you've played\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "cost_reduction_per_moveable_played",
                    "amount": 1,
                }
            ],
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_characters_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ],
        }
    if match := re.fullmatch(
        r"Each turn your opponent doesn't play a card here, \+(\d+) "
        r"Power\. \(except the turn you play this\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "condition": {
                        "op": (
                            "opponent_did_not_play_here_and_"
                            "source_not_played_this_turn"
                        )
                    },
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "self",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"After you play a skill, \+(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "after_card_resolved",
                    "condition": {
                        "op": "event_card_owner_matches",
                        "kind": "skill",
                    },
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "self",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After ANY 3 or 4-Cost card is played here, move it to another "
        r"location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_card_resolved",
                    "condition": {
                        "op": "event_card_at_source_location_with_cost",
                        "costs": [3, 4],
                    },
                    "effects": [
                        {"op": "move_trigger_card_to_other_location"}
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"After you play a card, move there to gain \+(\d+) Power if it "
        r"has an On Reveal\s*\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_card_resolved",
                    "condition": {
                        "op": "event_card_owner_matches",
                        "on_reveal": True,
                    },
                    "effects": [
                        {
                            "op": "move_self_to_trigger_card_and_buff",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: If you've spent all your Energy on previous turns, "
        r"\+2 Max Energy\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "condition": {"op": "spent_all_energy_previous_turns"},
                    "effects": [{"op": "gain_energy", "amount": 2}],
                }
            ]
        }
    if match := re.fullmatch(
        r"After you play a card with higher Power here, give this \+(\d+) "
        r"Power and move this to another location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_card_resolved",
                    "condition": {
                        "op": (
                            "event_card_same_owner_at_source_location_"
                            "with_higher_power"
                        )
                    },
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "self",
                            "amount": int(match.group(1)),
                        },
                        {"op": "move_self_random"},
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"The first time another one of your cards moves here each turn, "
        r"move it to another location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "when_card_moved_here",
                    "condition": {
                        "op": (
                            "owner_other_card_moved_here_"
                            "first_time_this_turn"
                        )
                    },
                    "effects": [
                        {"op": "move_moved_card_random_once_per_turn"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"The first time this moves, add a card from your hand to the old "
        r"location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_self_moved",
                    "effects": [
                        {"op": "put_random_hand_card_into_old_location"}
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Return your other cards here to your hand\. They cost "
        r"(\d+) less next turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "beast_return_other_revealed_here_"
                                "next_turn_cost"
                            ),
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After you discard a card, add the Ebony Blade to your hand with "
        r"that card's Power\. \(once per game\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_you_discard",
                    "effects": [
                        {"op": "add_ebony_blade_from_discarded_card"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Swap the last card you played with a card that costs "
        r"the same or more from your deck\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "blink_swap_last_played_with_deck_"
                                "cost_at_least"
                            )
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"When this returns to your hand, randomly steal (\d+) Power from "
        r"characters in your opponent's hand\. Activate: Return this to "
        r"your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_returned_to_hand",
                    "effects": [
                        {
                            "op": "steal_random_power_from_opponent_hand",
                            "amount": int(match.group(1)),
                        }
                    ],
                },
                {
                    "event": "activate",
                    "effects": [{"op": "return_to_hand", "target": "self"}],
                },
            ]
        }
    if re.fullmatch(r"Add Gwenpool to both sides\.", text):
        return {
            "effects": [
                {
                    "op": "location_add_named_each_side",
                    "card_def_id": "Gwenpool",
                }
            ]
        }
    if re.fullmatch(
        r"Add a random Infinity Stone to your hand\.", text
    ):
        return {
            "effects": [
                {
                    "op": (
                        "location_add_distinct_random_from_pool_each_player"
                    ),
                    "card_def_ids": [
                        "PowerStone",
                        "TimeStone",
                        "SpaceStone",
                        "SoulStone",
                        "RealityStone",
                        "MindStone",
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Add a random (\d+)-Cost card to your hand\. Give it "
        r"-(\d+) Cost and -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_random_main_card_to_hand_adjusted",
                            "cost": int(match.group(1)),
                            "cost_delta": -int(match.group(2)),
                            "power_delta": -int(match.group(3)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After one of your other cards is destroyed, \+1 Power\. After "
        r"every 3rd time, improve this effect by 1\. \(0/3\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_any_card_destroyed",
                    "condition": {"op": "destroyed_own_other_card"},
                    "effects": [{"op": "weapon_x_wolverine_rage"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Deploy (\w+) 2-Power Drones to each other location\.",
        text,
    ):
        count_words = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
        }
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_to_other_locations",
                            "card_def_id": "Drone",
                            "count": count_words[match.group(1).lower()],
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(r"\+(\d+) Power\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "self",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Add the Hawk and Bear auroras to your hand\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_named_cards_to_hand",
                            "card_def_ids": [
                                "SnowguardHawk",
                                "SnowguardBear",
                            ],
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Trigger the effect of this location\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "trigger_this_location_effect"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Ignore all location abilities until the end of next "
        r"turn\. \(They resume if the game ends\.\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "silence_locations_through_next_turn"}
                    ],
                }
            ]
        }
    if re.fullmatch(r"On Reveal: Add 2 Arrows to your hand\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_distinct_random_tokens_to_hand",
                            "card_def_ids": [
                                "AcidArrow",
                                "BasicArrow",
                                "GrappleArrow",
                                "PymParticleArrow",
                            ],
                            "count": 2,
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Draw a card\. It steals (\d+) Power from cards in the enemy deck\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": (
                        "location_draw_each_then_drawn_card_"
                        "steals_enemy_deck"
                    ),
                    "amount": int(match.group(1)),
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: After you play your next card, move it to this "
        r"location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "arm_next_played_card_move_to_here"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Draw (\d+) Stones from your deck\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "draw_stones_from_deck",
                            "count": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Moveable once\. After your opponent plays a card here, steal "
        r"(\d+) Power from it\.",
        text,
    ):
        return {
            "statics": [{"op": "moveable", "amount": 1}],
            "triggers": [
                {
                    "event": "after_card_resolved",
                    "condition": {
                        "op": "event_card_opponent_at_source_location"
                    },
                    "effects": [
                        {
                            "op": "steal_power_from_trigger_card",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ],
        }
    if re.fullmatch(
        r"Cards here are not revealed until the game ends\.", text
    ):
        return {"effects": [{"op": "location_delay_reveal_until_game_end"}]}
    if re.fullmatch(
        r"Ongoing: Cards you play here are not revealed until the game "
        r"ends\.",
        text,
    ):
        return {
            "statics": [{"op": "delay_own_plays_here_until_game_end"}]
        }
    if re.fullmatch(
        r"On Reveal: All cards played next turn don't reveal until the "
        r"game ends\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "delay_all_cards_played_next_turn_"
                                "until_game_end"
                            )
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Add a (\d+)-Cost or less card from your deck here, "
        r"but don't reveal it until the game ends\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_random_main_card_from_deck_here_hidden",
                            "max_cost": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(r"On Reveal: Horde \+(\d+) \.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "grow_zombie_horde",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal and When Destroyed: Horde \+(\d+) \.", text
    ):
        effect = {
            "op": "grow_zombie_horde",
            "amount": int(match.group(1)),
        }
        return {
            "triggers": [
                {"event": "on_reveal", "effects": [dict(effect)]},
                {"event": "on_destroyed", "effects": [dict(effect)]},
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Horde \+(\d+) , then this gains Power equal to your "
        r"Zombie Horde\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "grow_zombie_horde_and_self_by_its_power",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Horde \+(\d+) \. Activate: Give (\d+) of your created "
        r"cards \+(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "grow_zombie_horde",
                            "amount": int(match.group(1)),
                        }
                    ],
                },
                {
                    "event": "activate",
                    "effects": [
                        {
                            "op": "buff_random_created_cards",
                            "count": int(match.group(2)),
                            "amount": int(match.group(3)),
                        }
                    ],
                },
            ]
        }
    if match := re.fullmatch(
        r"After you play a card here, Horde \+(\d+) \.", text
    ):
        return {
            "triggers": [
                {
                    "event": "after_card_resolved",
                    "condition": {
                        "op": "event_card_owner_at_source_location"
                    },
                    "effects": [
                        {
                            "op": "grow_zombie_horde",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Horde \+(\d+) for each of your cards at the right "
        r"location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "grow_zombie_horde_per_right_location",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Destroy your first other card here\. After one of your "
        r"other cards is destroyed, Horde \+(\d+) \.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "destroy_first_other_here"}],
                },
                {
                    "event": "after_any_card_destroyed",
                    "condition": {"op": "destroyed_own_other_card"},
                    "effects": [
                        {
                            "op": "grow_zombie_horde",
                            "amount": int(match.group(1)),
                        }
                    ],
                },
            ]
        }
    if match := re.fullmatch(
        r"End of Turn: If you played an On Reveal , your Zombie Horde "
        r"steals (\d+) Power from a character in your opponent's hand\. "
        r"\( Horde first if necessary\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "condition": {
                        "op": "played_on_reveal_count_at_least",
                        "n": 1,
                    },
                    "effects": [
                        {
                            "op": (
                                "zombie_horde_steals_random_power_"
                                "from_opponent_hand"
                            ),
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(r"End of Turn: Horde \+(\d+)\.", text):
        return {
            "effects": [
                {
                    "op": "location_end_turn_grow_horde",
                    "amount": int(match.group(1)),
                }
            ]
        }
    if match := re.fullmatch(
        r"After turn (\d+), draw if you're winning here\. If not, "
        r"Horde \+(\d+)\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": int(match.group(1)),
                    "effects": [
                        {
                            "op": "draw_if_winning_else_grow_horde",
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"After you play a card here, Horde \+(\d+)\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {
                            "op": "grow_zombie_horde",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Ongoing: Add this card's Power to your back-row cards here\. "
        r"\(can't add to itself\)",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "add_power_to_back_row_here",
                    "exclude_self": True,
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Remove the text from front-row enemy cards here\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "silence_first_front_enemy_cards_here",
                            "count": 2,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Steal all the Power of a front-row enemy card here\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "steal_all_power_from_random_"
                                "front_enemy_here"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Gain the Power of a front-row enemy card here\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "gain_power_of_random_"
                                "front_enemy_here"
                            )
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"End of Turn: Give front-row cards here \+(\d+) Power\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_end_turn_buff_front_row",
                    "amount": int(match.group(1)),
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: If this is in the back row, copy the text of the card "
        r"in front of it\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "condition": {"op": "self_in_back_row"},
                    "effects": [
                        {"op": "copy_and_activate_card_in_front"}
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Add (\d+) Rocks to your hand\. Give them \+(\d+) "
        r"Power for each of your front-Row characters\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_rocks_buffed_per_front_characters",
                            "count": int(match.group(1)),
                            "amount": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Objective: Have a full front row at each location ➤ Transform into "
        r"Apocalypse, Celestials' Chosen\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {"op": "full_front_row_each_location"},
                    "effects": [
                        {
                            "op": "morph_self_to_named",
                            "card_def_id": "ApocalypseCelestialsChosen",
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Swap the lowest-Power character in your front row at "
        r"any location with one from your deck\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "swap_lowest_front_row_card_with_deck"}
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Ongoing: Your other cards here have \+(\d+) Power for each turn "
        r"you've discarded a card\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "buff_other_here_per_discard_turn",
                    "amount": int(match.group(1)),
                }
            ]
        }
    if match := re.fullmatch(
        r"Activate: If you've had cards discarded and destroyed, afflict "
        r"front-row enemy cards at each location with -(\d+) Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "activate",
                    "condition": {
                        "op": "owner_has_discarded_and_destroyed"
                    },
                    "effects": [
                        {
                            "op": (
                                "afflict_front_row_enemies_"
                                "all_locations"
                            ),
                            "amount": -int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"When Destroyed: Get a copy of your opening hand\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_destroyed",
                    "effects": [{"op": "copy_opening_hand_to_hand"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"Ongoing: \+(\d+) Power for each Techno-Organic Virus you've "
        r"played\. \(\+\d+\)",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "power_per_played_named_card",
                    "card_def_id": "TechnoOrganicVirus",
                    "amount": int(match.group(1)),
                }
            ]
        }
    if re.fullmatch(
        r"Discard a card\. Replace it with one of the same Cost\.", text
    ):
        return {
            "effects": [{"op": "location_discard_replace_same_cost"}]
        }
    if re.fullmatch(
        r"When a card is discarded or destroyed, add a copy here\.", text
    ):
        return {
            "effects": [
                {"op": "location_copy_zone_departures_here"}
            ]
        }
    if re.fullmatch(
        r"First to fill this gets a copy of their opening hand\.", text
    ):
        return {
            "effects": [
                {"op": "location_first_fill_copy_opening_hand"}
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Give the last character you played \+(\d+) Power for "
        r"each turn you played 2 or more cards\. \(\+\d+\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_last_character_per_two_card_turn",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Next turn, you get \+(\d+) Energy for each turn "
        r"you've ended with unspent Energy\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "gain_next_turn_energy_per_unspent_turn",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"End of Turn: If you spent all your Energy, get a Vampiric Spear\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "condition": {"op": "owner_spent_all_energy"},
                    "effects": [
                        {
                            "op": "add_to_hand",
                            "card_def_id": "VampiricSpear",
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Vampire Killmonger steals (\d+) Power from a character "
        r"in your opponent's hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "vampire_killmonger_steals_"
                                "opponent_hand_power"
                            ),
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Each turn, the first card you play at another location reveals "
        r"with \+(\d+) Power\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "galacta_buff_first_other_location",
                    "amount": int(match.group(1)),
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Add a random (\d+)-Cost or more card to your hand\. "
        r"If you[’']re winning here after next turn, give it -(\d+) Cost\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "add_random_min_cost_with_"
                                "delayed_discount"
                            ),
                            "min_cost": int(match.group(1)),
                            "cost_delta": -int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: Shuffle the six Infinity Stones into your deck\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [
                        {
                            "op": "shuffle_cards_into_deck",
                            "card_def_ids": [
                                "PowerStone",
                                "TimeStone",
                                "SpaceStone",
                                "SoulStone",
                                "RealityStone",
                                "MindStone",
                            ],
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Draw a card\. Ongoing: Thanos can't be discarded or "
        r"destroyed\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "draw", "count": 1}],
                }
            ],
            "statics": [
                {
                    "op": "protect_named_card_from_discard_and_destroy",
                    "card_def_id": "Thanos",
                }
            ],
        }
    if re.fullmatch(
        r"On Reveal: Draw Thanos\. Ongoing: Nothing can stop you from "
        r"playing Thanos\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "draw_named_card_from_deck",
                            "card_def_id": "Thanos",
                        }
                    ],
                }
            ],
            "statics": [
                {
                    "op": "ignore_play_restrictions_for_named_card",
                    "card_def_id": "Thanos",
                }
            ],
        }
    if match := re.fullmatch(
        r"Ongoing: If you've played all (\d+) stones, Thanos has "
        r"\+(\d+) Power\. \(wherever he is\)",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "buff_named_card_if_stones_played",
                    "card_def_id": "Thanos",
                    "amount": int(match.group(2)),
                    "required_card_def_ids": [
                        "PowerStone",
                        "TimeStone",
                        "SpaceStone",
                        "SoulStone",
                        "RealityStone",
                        "MindStone",
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Add (\d+) of Ultron's Stones to your hand\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_distinct_random_tokens_to_hand",
                            "card_def_ids": [
                                "UltronMindStone",
                                "UltronPowerStone",
                                "UltronRealityStone",
                                "UltronSoulStone",
                                "UltronSpaceStone",
                                "UltronTimeStone",
                            ],
                            "count": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Double Infinity Ultron[’']s Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "double_named_card_power",
                            "card_def_id": "InfinityUltron",
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Add a Drone here\. Set its Power to Infinity "
        r"Ultron's\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_drone_here_with_named_card_power",
                            "card_def_id": "InfinityUltron",
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Move the lowest-Power enemy card here to the "
        r"location of Infinity Ultron\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "move_lowest_enemy_here_to_named_card",
                            "card_def_id": "InfinityUltron",
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"The next card you play here becomes a random 6-Cost card\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_after_card_resolved",
                    "once_per_player": True,
                    "effects": [
                        {
                            "op": "transform_trigger_card_to_random_cost",
                            "cost": 6,
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Your next play here steals (\d+) Power from a random enemy\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_after_card_resolved",
                    "once_per_player": True,
                    "effects": [
                        {
                            "op": "steal_power_from_random_revealed_enemy",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Your next play here adds its Power to the top of your deck\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_after_card_resolved",
                    "once_per_player": True,
                    "effects": [
                        {
                            "op": (
                                "add_trigger_card_power_to_owner_deck_top"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After you play a character here, transform it into another one "
        r"of the same Cost\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_after_card_resolved",
                    "effects": [
                        {
                            "op": (
                                "transform_trigger_card_to_random_"
                                "same_cost_character"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After you play a card here, swap it with a card in your deck\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_after_card_resolved",
                    "effects": [
                        {
                            "op": (
                                "swap_trigger_card_with_random_owner_deck_card"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After turn 4, destroy an ally here to get a higher-Cost one\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {
                            "op": (
                                "destroy_random_revealed_here_replace_"
                                "higher_cost"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"At the end of the game, destroy the last card to get here\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": (
                        "location_end_of_game_destroy_latest_resolution"
                    )
                }
            ]
        }
    if re.fullmatch(
        r"After turn 5, your destroyed cards revive here\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 5,
                    "effects": [
                        {
                            "op": (
                                "resurrect_owner_destroyed_cards_from_"
                                "location_or_deck_here"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Add a Rock here and a Vibranium to your hand\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_reveal_add_named_here_and_hand",
                    "here": "Rock",
                    "hand": "Vibranium",
                }
            ]
        }
    if re.fullmatch(
        r"After you play here, shuffle 3 Vibranium into your deck\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {
                            "op": "add_to_deck",
                            "card_def_id": "Vibranium",
                            "count": 3,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(r"No cards are revealed this turn\.", text):
        return {
            "effects": [
                {"op": "location_delay_all_reveals_this_turn"}
            ]
        }
    if re.fullmatch(
        r"After turn 4, cards here repeat their On Reveal abilities\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {"op": "repeat_on_reveal_all_revealed_here"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Add SP//dr to your hand\. When this merges, you get "
        r"\+1 Energy next turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "add_to_hand",
                            "card_def_id": "SPdr",
                        }
                    ],
                },
                {
                    "event": "on_card_merged",
                    "effects": [
                        {"op": "gain_energy_next_turn", "amount": 1}
                    ],
                },
            ]
        }
    if re.fullmatch(
        r"On Reveal: Merge this into one of your cards here\. It's "
        r"Moveable next turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "spdr_merge_and_grant_moveable"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Revive one of your destroyed cards and merge this "
        r"into it\. It gains Moveable \.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "phoenix_revive_random_destroyed_and_merge"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Gains \+2 Power from merging\. End of Turn: Merge one of your "
        r"created cards into this\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_card_merged",
                    "effects": [
                        {"op": "strange_supreme_buff_from_merge", "amount": 2}
                    ],
                },
                {
                    "event": "end_of_turn",
                    "effects": [
                        {"op": "merge_random_created_card_into_self"}
                    ],
                },
            ]
        }
    if re.fullmatch(
        r"On Reveal: Give the top card of your deck -1 Cost and \+1 "
        r"Power\. After you play it, repeat this ability\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "surge_buff_top_deck_card"}],
                },
                {
                    "event": "after_card_resolved",
                    "effects": [
                        {"op": "surge_retrigger_if_target_resolved"}
                    ],
                },
            ]
        }
    if re.fullmatch(
        r"On Reveal: Shuffle the base Costs of all cards in your deck "
        r"that started there\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "shuffle_started_in_deck_base_costs"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Banish the top card of your deck\. Add 2 Rocks to "
        r"your hand\. Set their Power to the banished card’s Cost\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "mole_man_banish_top_and_create_rocks"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Put your leftmost card in hand on top of your deck "
        r"to get a random character\. Give both \+3 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "doctor_octopus_leftmost_hand_to_deck_"
                                "random_character_buff_both"
                            ),
                            "amount": 3,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After turn 4, destroy a card\. Your others here split its Power\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {
                            "op": (
                                "destroy_random_revealed_here_"
                                "distribute_power_same_side"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"When Discarded: Discard another When Discarded card\. Jump to "
        r"your location with the fewest cards\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_discarded",
                    "effects": [
                        {
                            "op": (
                                "zombie_black_cat_discard_another_and_"
                                "jump_to_fewest"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"At the end of turn 4, all cards here transform into random ones\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {"op": "transform_all_revealed_here_random"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"End of Turn: \+3 Power if your opponent played a card with "
        r"greater Power this turn\. Move to that card if you'd be winning "
        r"its location\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "drax_buff_and_move_to_greater_power",
                            "amount": 3,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Add a random Activate card here for each player\.", text
    ):
        return {
            "effects": [
                {
                    "op": (
                        "location_reveal_add_random_activate_here_"
                        "each_player"
                    )
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Replace your deck with your opponent's starting "
        r"deck\. Give those cards -1 Cost\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "replace_deck_with_opponent_starting_deck_"
                                "minus_one"
                            )
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Double Cost reductions to this\. Ongoing: Double Power "
        r"increases to this\.",
        text,
    ):
        return {
            "statics": [
                {"op": "double_self_cost_reductions"},
                {"op": "double_self_power_increases"},
            ]
        }
    if re.fullmatch(
        r"On Reveal: Give one of your other On Reveal cards at each "
        r"location \+2 Power\. Repeat for Ongoing , Activate , and End of "
        r"Turn \.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "aurora_buff_each_ability_type_here", "amount": 2}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"When a card enters your hand from anywhere \(except your deck\) "
        r", \+1 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "card_entered_hand",
                    "effects": [
                        {"op": "modify_power", "target": "self", "amount": 1}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Ongoing: Players must play their first card here each turn\. "
        r"\(if possible\)",
        text,
    ):
        return {
            "statics": [{"op": "require_first_play_here"}]
        }
    if re.fullmatch(
        r"You must play your first card here each turn, if possible\.",
        text,
    ):
        return {
            "effects": [{"op": "location_require_first_play"}]
        }
    if re.fullmatch(
        r"My Herald is the next character I see you play\. End of Turn: "
        r"\+2 Power if you're winning my Herald's location\. \(if in hand "
        r"or in play\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "pre_card_resolved",
                    "effects": [{"op": "galactus_choose_herald"}],
                },
                {
                    "event": "end_of_turn",
                    "effects": [
                        {
                            "op": "galactus_gain_power_if_winning_herald",
                            "amount": 2,
                        }
                    ],
                },
            ]
        }
    if re.fullmatch(
        r"When drawn, mark one of your empty locations\. Objective: Win "
        r"that location ➤ \+1 Max Energy\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_self_drawn",
                    "effects": [{"op": "punisher_mark_empty_location"}],
                },
                {
                    "event": "objective",
                    "condition": {"op": "owner_wins_marked_location"},
                    "effects": [{"op": "gain_max_energy_only", "amount": 1}],
                },
            ]
        }
    if re.fullmatch(
        r"Ongoing: Has the Ongoing effects of all enemy cards\.", text
    ):
        return {"statics": [{"op": "copy_all_enemy_ongoing"}]}
    if re.fullmatch(
        r"Ongoing: Has the Ongoing effects of your 3-Cost or less cards "
        r"here\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "copy_own_low_cost_ongoing_here",
                    "max_cost": 3,
                }
            ]
        }
    if re.fullmatch(
        r"Discard a card\. Fill this to return it with \+5 Power\.", text
    ):
        return {
            "effects": [
                {"op": "location_reveal_discard_random_each_store"},
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {"op": "return_sanctum_discard_if_full", "amount": 5}
                    ],
                },
            ]
        }
    if re.fullmatch(
        r"Game Start: The Ten Rings starts in your hand\. On Reveal: "
        r"Unlock their potential\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [{"op": "shang_chi_add_ten_rings"}],
                },
                {
                    "event": "on_reveal",
                    "effects": [{"op": "shang_chi_upgrade_ten_rings"}],
                },
            ]
        }
    if re.fullmatch(
        r"When this is Empowered , add Flames of the Faltine to your "
        r"hand\. \(if in hand or in play\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "permanent_power_increased",
                    "condition": {"op": "trigger_card_is_self"},
                    "effects": [{"op": "clea_add_flames"}],
                }
            ]
        }
    if re.fullmatch(
        r"When this is Empowered , gain an additional \+2 Power\. "
        r"\(if in hand, in deck, or in play\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "permanent_power_increased",
                    "condition": {"op": "trigger_card_is_self"},
                    "effects": [
                        {"op": "modify_power", "target": "self", "amount": 2}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"When this is Empowered , add a random 1-Cost character to your "
        r"hand with that same increase\. \(if in hand or in play\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "permanent_power_increased",
                    "condition": {"op": "trigger_card_is_self"},
                    "effects": [{"op": "sub_mariner_add_one_cost"}],
                }
            ]
        }
    if re.fullmatch(
        r"When your cards in play are Empowered , give those cards an "
        r"additional \+1 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "permanent_power_increased",
                    "effects": [{"op": "venus_additional_buff"}],
                }
            ]
        }
    if re.fullmatch(
        r"Ongoing: Each turn, one of your other cards here is Moveable \. "
        r"\(your choice\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "effects": [{"op": "madame_web_grant_moveable"}],
                }
            ]
        }
    if re.fullmatch(
        r"When Discarded: Return in its next phase\. On Reveal: Resurrect "
        r"a character you discarded to another location with its Power "
        r"set to 5\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_discarded",
                    "effects": [
                        {
                            "op": "khonshu_return_next_phase",
                            "next_def_id": "KhonshuWaxing",
                        }
                    ],
                },
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "resurrect_discarded_character_other_"
                                "location_set_base_power"
                            ),
                            "power": 5,
                        }
                    ],
                },
            ]
        }
    if re.fullmatch(
        r"When Discarded: Return in its final phase\. On Reveal: "
        r"Resurrect a character you discarded to another location with "
        r"its Power set to 8\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_discarded",
                    "effects": [
                        {
                            "op": "khonshu_return_next_phase",
                            "next_def_id": "KhonshuFull",
                        }
                    ],
                },
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "resurrect_discarded_character_other_"
                                "location_set_base_power"
                            ),
                            "power": 8,
                        }
                    ],
                },
            ]
        }
    if re.fullmatch(
        r"On Reveal: Resurrect a character you discarded to another "
        r"location with its Power set to 12\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": (
                                "resurrect_discarded_character_other_"
                                "location_set_base_power"
                            ),
                            "power": 12,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Next turn, one of your cards here is Moveable and "
        r"gets \+1 Power when it moves\. \(your choice\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "web_sling_grant_moveable"}],
                }
            ]
        }
    if re.fullmatch(
        r"On turn 5, you get to see your opponent's plays before you make "
        r"your own\.",
        text,
    ):
        return {
            "statics": [
                {"op": "see_opponent_plays_on_turn", "turn": 5}
            ]
        }
    if re.fullmatch(
        r"You can move any of your cards for 1 Energy\.", text
    ):
        return {
            "effects": [{"op": "location_move_for_one_energy"}]
        }
    if re.fullmatch(
        r"Ongoing: Tap this to see the top card of your deck\.", text
    ):
        return {"statics": [{"op": "see_own_deck_top"}]}
    if re.fullmatch(r"Changes to card Power are doubled here\.", text):
        return {
            "effects": [{"op": "location_double_power_changes_here"}]
        }
    if re.fullmatch(
        r"Instead of your next draw, copy the last card you drew\.", text
    ):
        return {
            "effects": [{"op": "location_next_draw_copies_last"}]
        }
    if re.fullmatch(r"Discard a card to draw a card\.", text):
        return {
            "effects": [{"op": "location_reveal_discard_random_draw"}]
        }
    if re.fullmatch(r"Replace ALL locations\.", text):
        return {"effects": [{"op": "location_replace_all_on_reveal"}]}
    if match := re.fullmatch(
        r"Players can't Snap after turn (\d+)\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_prevent_snap_after_turn",
                    "turn": int(match.group(1)),
                }
            ]
        }
    if match := re.fullmatch(
        r"Players can't retreat after turn (\d+)\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_prevent_retreat_after_turn",
                    "turn": int(match.group(1)),
                }
            ]
        }
    if re.fullmatch(
        r"You can't play cards here unless you Snapped last turn\.", text
    ):
        return {"effects": [{"op": "location_require_snap_last_turn"}]}
    if re.fullmatch(r"Created cards cost 1 more\. \(max 6\)", text):
        return {
            "effects": [
                {
                    "op": "location_created_card_cost",
                    "amount": 1,
                    "max_cost": 6,
                }
            ]
        }
    if match := re.fullmatch(
        r"Your rightmost card has (-?\d+) Cost this turn\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_rightmost_hand_cost",
                    "amount": int(match.group(1)),
                    "this_turn": True,
                }
            ]
        }
    if re.fullmatch(
        r"When you draw this, copy the text from the bottom card of your "
        r"opponent's deck\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_self_drawn",
                    "effects": [{"op": "copy_bottom_enemy_deck_text"}],
                }
            ]
        }
    if match := re.fullmatch(
        r"When an enemy card moves, steal (\d+) Power from it\. "
        r"\(once per turn\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "when_any_card_moved",
                    "condition": {
                        "op": "moved_enemy_card_first_time_this_turn"
                    },
                    "effects": [
                        {
                            "op": "steal_power_from_moved_card",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Steal the text from an enemy Activate card here\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "steal_text_random_enemy_activate_here"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"End of Turn: If you're winning this location with an On Reveal "
        r"card, copy its text\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "condition": {"op": "winning_here_with_on_reveal"},
                    "effects": [{"op": "copy_random_on_reveal_here_text"}],
                }
            ]
        }
    if re.fullmatch(
        r"After the next time you play a 6-Cost card, double this card's "
        r"Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_card_resolved",
                    "condition": {
                        "op": "event_card_owner_matches",
                        "cost": 6,
                        "once": True,
                    },
                    "effects": [{"op": "double_self_once_on_trigger"}],
                }
            ]
        }
    if re.fullmatch(
        r"After turn 4, add a random 5-Cost\+ card to each side\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {
                            "op": "add_random_min_cost_each_side",
                            "min_cost": 5,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After turn 4, give your hand -1 Cost if 12\+ Power here\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {
                            "op": "reduce_hand_cost_if_power_here",
                            "min_power": 12,
                            "amount": -1,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After turn 5, all but your highest-Cost here are destroyed\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 5,
                    "effects": [
                        {"op": "destroy_all_but_highest_cost_here"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After turn 4, give cards on the winning side here \+1 Power\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {"op": "buff_winning_side_here", "amount": 1}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After turn 4, swap the position of each location\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [{"op": "shuffle_location_positions"}],
                }
            ]
        }
    if re.fullmatch(
        r"When one of your cards is destroyed, this flies out of your hand "
        r"or deck to replace it\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_any_card_destroyed",
                    "condition": {"op": "destroyed_own_other_card"},
                    "effects": [{"op": "angel_replace_destroyed_card"}],
                }
            ]
        }
    if re.fullmatch(
        r"When one of your cards is destroyed, this uses that card[’']s "
        r"On Reveal\s*\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "after_any_card_destroyed",
                    "condition": {
                        "op": "destroyed_own_other_card",
                        "on_reveal": True,
                    },
                    "effects": [{"op": "use_destroyed_card_on_reveal"}],
                }
            ]
        }
    if re.fullmatch(
        r"When Discarded or Destroyed: Randomly split -7 Power among "
        r"enemy cards\.",
        text,
    ):
        effect = {
            "op": "split_negative_power_among_enemies",
            "amount": -7,
        }
        return {
            "triggers": [
                {"event": "on_destroyed", "effects": [dict(effect)]},
                {"event": "on_discarded", "effects": [dict(effect)]},
            ]
        }
    if re.fullmatch(
        r"End of Turn: If you have unspent Energy, 33% chance to HULK OUT!",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "end_of_turn",
                    "condition": {"op": "owner_has_unspent_energy"},
                    "effects": [
                        {
                            "op": "chance_transform_self",
                            "card_def_id": "BannerHulk",
                            "chance": 0.33,
                        }
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"On Reveal: Next turn, cards cost (\d+) more\. \(maximum (\d+)\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "increase_all_costs_next_turn",
                            "amount": int(match.group(1)),
                            "maximum": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Shuffle in 3 Demons\. When you draw a card with 6 or "
        r"more Power, \+2 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "shuffle_cards_into_deck",
                            "card_def_ids": ["Demon", "Demon", "Demon"],
                        }
                    ],
                },
                {
                    "event": "on_any_card_drawn",
                    "condition": {
                        "op": "event_card_owner_matches",
                        "min_power": 6,
                    },
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "self",
                            "amount": 2,
                        }
                    ],
                },
            ]
        }
    if re.fullmatch(
        r"At the end of the game, move to a location that wins you the "
        r"game\. \(If possible\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_end",
                    "effects": [{"op": "move_self_to_winning_game_location"}],
                }
            ]
        }
    if re.fullmatch(
        r"At the end of the game, discard a card from your hand to gain "
        r"its Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_end",
                    "effects": [{"op": "discard_random_and_gain_power"}],
                }
            ]
        }
    if re.fullmatch(
        r"At the end of the game, this jumps from your deck to your "
        r"lowest-Power location\. \(that isn't full\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_end",
                    "effects": [
                        {"op": "jump_from_deck_to_lowest_power_location"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"At the end of the game, move to a location that LOSES you the "
        r"game\. \(if possible\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_end",
                    "effects": [{"op": "move_self_to_losing_game_location"}],
                }
            ]
        }
    if re.fullmatch(r"After each Snap, move a card away from here\.", text):
        return {
            "effects": [{"op": "location_end_turn_move_per_snapper"}]
        }
    if re.fullmatch(
        r"After your next Snap, your highest-Power card\(s\) move to here\.",
        text,
    ):
        return {
            "effects": [
                {"op": "location_end_turn_move_highest_per_snapper"}
            ]
        }
    if re.fullmatch(
        r"After your next Snap, copy the top card of the opponent's deck\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": (
                        "location_end_turn_copy_opponent_deck_top_"
                        "per_snapper"
                    )
                }
            ]
        }
    if re.fullmatch(
        r"Snap to destroy your lowest-Cost card\. It's replaced at \+1 "
        r"Cost\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": (
                        "location_end_turn_destroy_lowest_and_replace_"
                        "per_snapper"
                    ),
                    "cost_increase": 1,
                }
            ]
        }
    if re.fullmatch(
        r"This is the last turn cards can be played here\.", text
    ):
        return {
            "effects": [{"op": "location_morph_to_flooded_after_reveal_turn"}]
        }
    if re.fullmatch(
        r"Playing 2 cards here in a turn reveals them with \+2 Power\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_end_turn_buff_exactly_two_played",
                    "count": 2,
                    "amount": 2,
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal effects at this location repeat\.", text
    ):
        return {"effects": [{"op": "location_repeat_on_reveal"}]}
    if re.fullmatch(
        r"At the start of turn 6, swap hands\.", text
    ):
        return {
            "effects": [
                {"op": "location_start_turn_swap_hands", "turn": 6}
            ]
        }
    if re.fullmatch(
        r"\+2 Energy this turn, but you can only play 1 card\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_reveal_gain_energy_limit_one",
                    "amount": 2,
                    "play_limit": 1,
                }
            ]
        }
    if re.fullmatch(
        r"This turn, all cards must be played here\.", text
    ):
        return {
            "effects": [{"op": "location_force_play_here_this_turn"}]
        }
    if re.fullmatch(
        r"After this turn, add a 0-Power copy of a card from hand here\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_schedule_after_this_turn",
                    "effects": [
                        {
                            "op": "add_zero_power_copy_from_each_hand",
                            "power": 0,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"End of Turn: Move one card to the Web for a random player\.", text
    ):
        return {
            "effects": [
                {"op": "location_end_turn_move_random_movable_card_here"}
            ]
        }
    if re.fullmatch(
        r"First to fill this breaks out a 6-Cost card\. It costs 0\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {
                            "op": "first_fill_add_random_card_cost_zero",
                            "cost": 6,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After turn 4, split \+8 Power among ALL cards here\.", text
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {"op": "split_power_among_all_here", "amount": 8}
                    ],
                }
            ]
        }
    if match := re.fullmatch(
        r"Game Start: Shuffle (\d+) new cards into your deck\. On turn "
        r"(\d+), get \+1 Max Energy\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [
                        {
                            "op": "arishem_add_twelve_cards",
                            "count": int(match.group(1)),
                            "turn": int(match.group(2)),
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: Copy the text of a random 6-Cost card\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [{"op": "copy_random_six_cost_text"}],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: You can see the unrevealed locations\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [{"op": "see_unrevealed_locations"}],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: Shuffle 4 Ancient Arcana into your deck\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [
                        {
                            "op": "shuffle_cards_into_deck",
                            "card_def_ids": [
                                "Spell01Agamotto",
                                "Spell02Agamotto",
                                "Spell03Agamotto",
                                "Spell04Agamotto",
                            ],
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Give Agamotto \+3 Power\. Put him into your hand if "
        r"he[’']s not in play\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "buff_owner_card_and_put_in_hand_if_not_in_play",
                            "card_def_id": "Agamotto",
                            "amount": 3,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: Unlock the potential of your cards with no "
        r"abilities\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [{"op": "high_evolutionary_unlock"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Judge 4 other random characters\. \+1 Power "
        r"\(if yours\) or -1 Power \(enemies\)\. Quickdraw: Judge "
        r"the worthy again\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "jane_foster_judge",
                            "count": 4,
                            "amount": 1,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Give cards in your hand that are 5-Cost or more "
        r"-1 Cost\. Quickdraw: Your whole hand instead\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "psylocke_quickdraw_hand_cost",
                            "min_cost": 5,
                            "amount": -1,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: -1 Power for each enemy card here\. Quickdraw: "
        r"\+1 Power instead\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "red_hulk_quickdraw_power",
                            "amount": 1,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal : \+1 Power for each card in your hand\. "
        r"Quickdraw : Give your hand \+1 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "red_wolf_quickdraw_self_and_hand",
                            "amount": 1,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: Your cards have \" Quickdraw: Thanos loads an "
        r"Infinity Shot\.\" On Reveal: Fire all loaded Shots\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [{"op": "thanos_mark_quickdraw"}],
                },
                {
                    "event": "on_reveal",
                    "effects": [{"op": "fire_loaded_infinity_shots"}],
                },
            ]
        }
    if re.fullmatch(r"\+1 Power and Moveable next turn\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "space_shot", "amount": 1}],
                }
            ]
        }
    if re.fullmatch(
        r"The next time your opponent would start a turn with bonus "
        r"Energy, they don[’']t get it\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "block_opponent_next_bonus_energy"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On turns (\d+), (\d+), and (\d+), no cards can be added here\.",
        text,
    ):
        turns = [int(value) for value in re.findall(r"\d+", text)]
        return {
            "effects": [
                {
                    "op": "location_block_play_on_turns",
                    "turns": turns,
                }
            ]
        }
    if re.fullmatch(
        r"Fill this location with Rocks\. Skip a turn to destroy your "
        r"Rocks\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_reveal_fill_each_side",
                    "card_def_id": "Rock",
                    "count": 4,
                },
                {
                    "op": "location_skip_destroy_cards_here",
                    "card_def_id": "Rock",
                },
            ]
        }
    if re.fullmatch(r"Skip turn (\d+)\.", text):
        return {
            "effects": [
                {
                    "op": "location_skip_turn",
                    "turn": int(re.search(r"\d+", text).group(0)),
                }
            ]
        }
    if re.fullmatch(
        r"! After turn (\d+), add a Doom Guard to each side here\.",
        text,
    ):
        turn = int(re.findall(r"\d+", text)[0])
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": turn,
                    "effects": [
                        {
                            "op": "add_named_here_each_player",
                            "card_def_id": "DoomGuard",
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Add a 10-Power Monster here for each player\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_reveal_fill_each_side",
                    "card_def_id": "Monster",
                    "count": 1,
                }
            ]
        }
    if re.fullmatch(
        r"Add two Raptors on each side of this location\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_reveal_fill_each_side",
                    "card_def_id": "Raptor",
                    "count": 2,
                }
            ]
        }
    if re.fullmatch(
        r"Add a Ninja to each side with -2 Power\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_reveal_fill_each_side",
                    "card_def_id": "Ninja",
                    "count": 1,
                }
            ]
        }
    if re.fullmatch(
        r"After you play a card here, add a Djinn to your hand\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {"op": "add_to_hand", "card_def_id": "Djinn"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After you play a card here, your opponent gets a "
        r"Chimichanga\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {
                            "op": "add_to_opponent_hand",
                            "card_def_id": "Chimichanga",
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(r"Add a Chimichanga to your hand\.", text):
        return {
            "effects": [
                {
                    "op": "location_reveal_add_named_to_hand_each_player",
                    "card_def_id": "Chimichanga",
                }
            ]
        }
    if re.fullmatch(
        r"After turn 3, another location becomes Taco Truck\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 3,
                    "effects": [
                        {
                            "op": "replace_other_location_named",
                            "location_def_id": "TacoTruck",
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"After turn 4, merge your cards here into a Symbiote\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {"op": "merge_all_here_into_symbiote"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"When your revealed cards fill this, merge them into a "
        r"Symbiote\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_after_card_resolved",
                    "effects": [{"op": "merge_side_into_symbiote"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Replace this location with a new one and give "
        r"Merlin \+1 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "replace_location"},
                        {
                            "op": "modify_power",
                            "target": "owner_named_card",
                            "card_def_id": "Merlin",
                            "amount": 1,
                        },
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Ongoing: Has 3 random Ongoing abilities\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "copy_random_ongoing_abilities",
                            "count": 3,
                        }
                    ],
                }
            ],
            "statics": [{"op": "random_ongoing_copies"}],
        }
    if re.fullmatch(
        r"Ongoing: Your front-row cards can't have their Power reduced\.",
        text,
    ):
        return {
            "statics": [
                {"op": "protect_front_row_power_reductions"}
            ]
        }
    if re.fullmatch(
        r"On Reveal: Add 2 members of the Guardians crew to your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "add_guardians_to_hand", "count": 2}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Add a member of the Guardians crew to your hand\.",
        text,
    ):
        return {
            "effects": [
                {"op": "location_reveal_add_guardian_each_player"}
            ]
        }
    if re.fullmatch(r"Add 2 Pizza Slices to your hand\.", text):
        return {
            "effects": [
                {
                    "op": "location_reveal_add_named_to_hand_each_player",
                    "card_def_id": "PizzaSlice",
                    "count": 2,
                }
            ]
        }
    if re.fullmatch(
        r"Add a random Food Fight variant to each player's hand\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": (
                        "location_reveal_add_random_food_fight_each_player"
                    )
                }
            ]
        }
    if re.fullmatch(
        r"Start of Turn: Add an Incantation to your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "effects": [{"op": "add_random_incantation"}],
                }
            ]
        }
    if re.fullmatch(
        r"The next card you play here pulls a card to the enemy side "
        r"from their hand\.",
        text,
    ):
        return {
            "effects": [
                {"op": "location_pull_enemy_card_on_next_play_here"}
            ]
        }
    if re.fullmatch(
        r"Destroy your next play here\. Snap to revive a card here\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {"op": "destroy_play_and_revive_if_snapped"}
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Infect your other cards here \(replace their "
        r"text\) \. Copy this to your hand\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "techno_organic_infect_and_copy"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Set the top character of your deck's Power to 8\. "
        r"If your other cards in play cost exactly 8 total, add it "
        r"here\. \(0/8\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "spiderman_noir_top_character",
                            "power": 8,
                            "target_total_cost": 8,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Ongoing: Cards can[’']t be added to locations except by "
        r"playing or moving them\.",
        text,
    ):
        return {"statics": [{"op": "block_location_additions"}]}
    if re.fullmatch(
        r"On Reveal: Add 2 Thief[’']s Tools to your hand\. Set their "
        r"Costs to 0 if a card moved last turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "prowler_add_thief_tools"}],
                }
            ]
        }
    if re.fullmatch(
        r"Objective: 3 of your cards have stolen Power ➤ Transform "
        r"into Crimson Behemoth\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "objective",
                    "condition": {
                        "op": "owner_cards_with_stolen_power_at_least",
                        "n": 3,
                    },
                    "effects": [
                        {
                            "op": "morph_self_to_named",
                            "card_def_id": "CrimsonBehemoth",
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: Begin a Summoning Ritual\. \(Add step 1 to "
        r"hand\.\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [{"op": "dormammu_begin_ritual"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Merge your highest-Power destroyed card into "
        r"Dormammu to continue\. \(step 1/3\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "dormammu_ritual", "step": 1}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Dormammu steals 1 Power from EACH card here to "
        r"continue\. \(step 2/3\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "dormammu_ritual", "step": 2}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Destroy 2 of your characters here to summon "
        r"Dormammu\. \(step 3/3\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "dormammu_ritual", "step": 3}],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: Draw Agatha\. She controls your cards on even "
        r"turns\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [{"op": "agatha_game_start"}],
                }
            ]
        }
    if re.fullmatch(
        r"Ego takes over and plays your cards for you\.",
        text,
    ):
        return {"effects": [{"op": "location_ego_autoplay"}]}
    if re.fullmatch(
        r"If both players retreat this turn, both players win the game\.",
        text,
    ):
        return {"effects": [{"op": "location_shared_retreat_win"}]}
    if re.fullmatch(
        r"Each turn this is in play, swap to a new Activate ability "
        r"until one is used\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "herbie_choose_program"}],
                },
                {
                    "event": "start_of_turn",
                    "effects": [{"op": "herbie_choose_program"}],
                },
            ],
            "statics": [{"op": "herbie_dynamic_activate"}],
        }
    if re.fullmatch(
        r"Game Start: Replace this with 4 Kangs with text from random "
        r"cards that Cost 3 or more\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [
                        {
                            "op": "kang_replace",
                            "count": 4,
                            "min_cost": 3,
                        }
                    ],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: Choose 6 other characters in your deck\. On "
        r"Reveal: Transform those cards into copies of this\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [
                        {"op": "zombie_choose_characters", "count": 6}
                    ],
                },
                {
                    "event": "on_reveal",
                    "effects": [{"op": "zombie_transform_selected"}],
                },
            ]
        }
    if re.fullmatch(
        r"On Reveal: After you play your next card, cast a spell\. "
        r"\(The spell changes each turn\.\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "arm_nico_spell"}],
                }
            ]
        }
    if re.fullmatch(
        r"Start of Turn: Add an EXTREMELY random skill to your hand\. "
        r"It costs 0 this turn\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "effects": [{"op": "add_extremely_random_skill"}],
                }
            ]
        }
    if re.fullmatch(
        r"Game Start: The first 6 characters you draw are EVIL! "
        r"After you play them all, merge them into this and add this "
        r"to the last one's location\. \(0/6\)",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "game_start",
                    "effects": [{"op": "sinister_six_game_start"}],
                }
            ]
        }
    if re.fullmatch(
        r"On Reveal: Use 3 On Reveals from cards released before "
        r"Rama-Tut's time\.",
        text,
    ):
        effects: dict[str, Any] = {
            "op": "rama_tut_use_past_on_reveals",
            "count": 3,
        }
        if entity.release_timestamps:
            effects["released_before"] = min(
                entity.release_timestamps
            )
        return {
            "triggers": [
                {"event": "on_reveal", "effects": [effects]}
            ]
        }

    if re.fullmatch(
        r"Costs 1 less for each ally with increased Power\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "cost_reduction_per_increased_power_ally",
                    "amount": 1,
                }
            ]
        }

    if match := re.fullmatch(
        r"Ongoing: Allies with increased Power have \+(\d+) Power\.",
        text,
    ):
        return {
            "statics": [
                {
                    "op": "aura_filtered_cards",
                    "owner": "your",
                    "increased_power": True,
                    "exclude_self": True,
                    "amount": int(match.group(1)),
                }
            ]
        }

    if match := re.fullmatch(
        r"After you play a card here, set its Power to (\d+)\.",
        text,
    ):
        return {
            "effects": [
                {
                    "op": "location_when_card_played_here",
                    "effects": [
                        {
                            "op": "set_power",
                            "target": "trigger_card",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(
        r"On Reveal: Give a 4-Cost or more character in your hand "
        r"-1 Cost and a 3-Cost or less one \+3 Power\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "knights_vow_hand_adjust",
                            "cost_delta": -1,
                            "power": 3,
                        }
                    ],
                }
            ]
        }

    if re.fullmatch(r"Draw an On Reveal card\.", text):
        return {"effects": [{"op": "location_draw_on_reveal_each"}]}

    return None


def _resolve_name(value: str, names: Mapping[str, str]) -> str | None:
    key = re.sub(r"[^a-z0-9]+", "", value.casefold())
    resolved = names.get(key) or (
        names.get(key[:-1]) if key.endswith("s") else None
    )
    if resolved is not None:
        return resolved
    if re.match(
        r"^(?:\d+\b|a|an|all|another|copy|each|every|last|one|random|the|"
        r"three|two|your)\b",
        value.strip(),
        re.IGNORECASE,
    ):
        return None
    fallback = re.sub(r"[^A-Za-z0-9]+", "", value)
    return fallback or None


def compile_catalog(
    catalog: SnapCompleteCatalog,
    *,
    overrides_path: Path | None = None,
    aliases_path: Path | None = None,
) -> dict[str, Any]:
    overrides = _load_overrides(overrides_path)
    aliases = _load_aliases(aliases_path)
    names: dict[str, str] = {}
    for entity in catalog.entities:
        names[re.sub(r"[^a-z0-9]+", "", entity.def_id.casefold())] = entity.def_id
        names[re.sub(r"[^a-z0-9]+", "", entity.name.casefold())] = entity.def_id
    entities = [
        _compile_entity(entity, overrides, aliases, names)
        for entity in catalog.entities
    ]
    unresolved = [
        reason
        for entity in entities
        for reason in entity.get("unresolved", [])
    ]
    return {
        "source": "snapcomplete",
        "description_language": "en",
        "catalog_version": catalog.version,
        "fetched_at": catalog.fetched_at,
        "asset_urls": list(catalog.asset_urls),
        "entities": entities,
        "unresolved": unresolved,
    }
