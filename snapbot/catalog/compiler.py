"""Strict catalogue-to-rules compilation with unresolved blocking."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from snapbot.cards import default_registry
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog


OVERRIDES_PATH = Path(__file__).resolve().parents[1] / "cards" / "data" / "rule_overrides.json"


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


def _known_effects(entity: CatalogEntity) -> dict[str, Any] | None:
    registry = default_registry()
    if entity.kind == "location":
        location = registry.locations.get(__import__("re").sub(r"[^a-z0-9]+", "", entity.def_id.lower()))
        if location is not None:
            return {"effects": list(location.effects)}
        return None
    card = registry.try_card(entity.def_id)
    if card is not None:
        return {
            "triggers": [dict(trigger) for trigger in card.triggers],
            "statics": [dict(static) for static in card.statics],
        }
    return None


def _compile_entity(
    entity: CatalogEntity,
    overrides: Mapping[str, Mapping[str, Any]],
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
    if override is not None:
        if override.get("source_hash") not in (None, entity.source_hash):
            item["unresolved"].append(
                f"{entity.def_id}: override source hash does not match current SnapComplete text"
            )
            return item
        item["effects"] = list(override.get("effects") or [])
        item["test_refs"] = list(override.get("test_refs") or [])
        item["executable"] = bool(item["effects"] and item["test_refs"])
        if not item["test_refs"]:
            item["unresolved"].append(f"{entity.def_id}: override has no behavior test")
        return item

    known = _known_effects(entity)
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

    if not entity.text:
        item["effects"] = [{"passive": True}]
        item["test_refs"] = ["tests/test_catalog_bodies.py::test_passive_body"]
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

    if match := re.fullmatch(r"On Reveal: Give (.+?) \+(\d+) Power\.", text):
        if match.group(1).casefold() != "all cards in your hand":
            target = re.sub(r"[^A-Za-z0-9]+", "", match.group(1))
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
        target = re.sub(r"[^A-Za-z0-9]+", "", match.group(1))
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
        target = re.sub(r"[^A-Za-z0-9]+", "", match.group(1))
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
        targets = [
            re.sub(r"[^A-Za-z0-9]+", "", match.group(1)),
            re.sub(r"[^A-Za-z0-9]+", "", match.group(2)),
        ]
        return {
            "statics": [
                {
                    "op": "aura_named_owner_cards",
                    "card_def_ids": targets,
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

    if re.fullmatch(
        r"On Reveal: Give the leftmost card in your hand \+3 Power\. "
        r"If it[’']s 5-Cost or more, -1 Cost too\.",
        text,
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "buff_leftmost_hand", "amount": 3}],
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

    return None


def _resolve_name(value: str, names: Mapping[str, str]) -> str | None:
    key = re.sub(r"[^a-z0-9]+", "", value.casefold())
    return names.get(key) or (names.get(key[:-1]) if key.endswith("s") else None)


def compile_catalog(
    catalog: SnapCompleteCatalog,
    *,
    overrides_path: Path | None = None,
) -> dict[str, Any]:
    overrides = _load_overrides(overrides_path)
    names: dict[str, str] = {}
    for entity in catalog.entities:
        names[re.sub(r"[^a-z0-9]+", "", entity.def_id.casefold())] = entity.def_id
        names[re.sub(r"[^a-z0-9]+", "", entity.name.casefold())] = entity.def_id
    entities = [_compile_entity(entity, overrides, names) for entity in catalog.entities]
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
