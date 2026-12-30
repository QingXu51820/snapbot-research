from __future__ import annotations

import json
from pathlib import Path

import pytest

from snapbot.ml.opponent_library import (
    OpponentLibrary,
    OpponentSpec,
    opponent_library_evidence_blockers,
)


def _deck_file(tmp_path: Path, name: str, cards: list[str] | None = None) -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {
                "name": name,
                "card_def_ids": cards
                or [
                    "Sunspot",
                    "AntMan",
                    "AmericaChavez",
                    "Iceman",
                    "SquirrelGirl",
                    "Blade",
                    "Angela",
                    "Bishop",
                    "StrongGuy",
                    "SwordMaster",
                    "KaZar",
                    "BlueMarvel",
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _library(path: Path, entries: list[dict]) -> Path:
    path.write_text(
        json.dumps({"version": 1, "entries": entries}),
        encoding="utf-8",
    )
    return path


def test_library_rejects_duplicate_opponent_keys(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "a.deck.json")
    path = _library(
        tmp_path / "library.json",
        [
            {"key": "same", "kind": "greedy", "split": "train", "deck": str(deck)},
            {"key": "same", "kind": "random", "split": "train", "deck": str(deck)},
        ],
    )

    with pytest.raises(ValueError, match="duplicate opponent key"):
        OpponentLibrary.load(path)


def test_library_separates_train_validation_and_exam_splits(
    tmp_path: Path,
) -> None:
    train_deck = _deck_file(tmp_path, "train.deck.json")
    exam_deck = _deck_file(
        tmp_path,
        "exam.deck.json",
        [
            "Zabu",
            "KittyPryde",
            "Nebula",
            "SpiderHam",
            "AmericaChavez",
            "NicoMinoru",
            "Nightcrawler",
            "AdamWarlock",
            "MarvelBoy",
            "Venus",
            "JaneFoster",
            "Thanos",
        ],
    )
    path = _library(
        tmp_path / "library.json",
        [
            {"key": "train-greedy", "kind": "greedy", "split": "train", "deck": str(train_deck)},
            {"key": "exam-greedy", "kind": "greedy", "split": "exam", "deck": str(exam_deck)},
        ],
    )

    library = OpponentLibrary.load(path)

    assert [entry.key for entry in library.by_split("train")] == ["train-greedy"]
    assert [entry.key for entry in library.by_split("exam")] == ["exam-greedy"]
    assert library.by_split("validation") == ()


def test_library_resolves_paths_relative_to_manifest(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "relative.deck.json")
    path = _library(
        tmp_path / "library.json",
        [
            {
                "key": "relative",
                "kind": "greedy",
                "split": "train",
                "deck": "relative.deck.json",
            }
        ],
    )

    entry = OpponentLibrary.load(path).entries[0]

    assert entry.deck == tuple(json.loads(deck.read_text())["card_def_ids"])


def test_library_rejects_missing_deck(tmp_path: Path) -> None:
    path = _library(
        tmp_path / "library.json",
        [
            {"key": "missing", "kind": "greedy", "split": "train", "deck": "nope.deck.json"}
        ],
    )

    with pytest.raises(ValueError, match="deck not found"):
        OpponentLibrary.load(path)


def test_library_rejects_non_twelve_card_deck(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "short.deck.json", ["Sunspot", "Blade"])
    path = _library(
        tmp_path / "library.json",
        [
            {"key": "short", "kind": "greedy", "split": "train", "deck": str(deck)}
        ],
    )

    with pytest.raises(ValueError, match="must contain 12 unique cards"):
        OpponentLibrary.load(path)


def test_library_rejects_duplicate_cards(tmp_path: Path) -> None:
    deck = _deck_file(
        tmp_path,
        "dupe.deck.json",
        ["Sunspot", "Sunspot", "AmericaChavez", "Iceman",
         "SquirrelGirl", "Blade", "Angela", "Bishop",
         "StrongGuy", "SwordMaster", "KaZar", "BlueMarvel"],
    )
    path = _library(
        tmp_path / "library.json",
        [
            {"key": "dupe", "kind": "greedy", "split": "train", "deck": str(deck)}
        ],
    )

    with pytest.raises(ValueError, match="must contain 12 unique cards"):
        OpponentLibrary.load(path)


def test_library_rejects_non_positive_weight(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "weight.deck.json")
    path = _library(
        tmp_path / "library.json",
        [
            {
                "key": "weight",
                "kind": "greedy",
                "split": "train",
                "deck": str(deck),
                "weight": 0,
            }
        ],
    )

    with pytest.raises(ValueError, match="weight must be positive"):
        OpponentLibrary.load(path)


def test_library_rejects_unknown_kind_and_split(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "kind.deck.json")

    bad_kind = _library(
        tmp_path / "bad-kind.json",
        [
            {"key": "bad-kind", "kind": "mystery", "split": "train", "deck": str(deck)}
        ],
    )
    with pytest.raises(ValueError, match="unknown kind"):
        OpponentLibrary.load(bad_kind)

    bad_split = _library(
        tmp_path / "bad-split.json",
        [
            {"key": "bad-split", "kind": "greedy", "split": "hmm", "deck": str(deck)}
        ],
    )
    with pytest.raises(ValueError, match="unknown split"):
        OpponentLibrary.load(bad_split)


def test_library_rejects_missing_checkpoint(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "checkpoint.deck.json")
    path = _library(
        tmp_path / "library.json",
        [
            {
                "key": "model",
                "kind": "model",
                "split": "train",
                "deck": str(deck),
                "checkpoint": "missing.pt",
            }
        ],
    )

    with pytest.raises(ValueError, match="checkpoint not found"):
        OpponentLibrary.load(path)


def test_model_opponent_requires_checkpoint(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "model-no-checkpoint.deck.json")
    path = _library(
        tmp_path / "library.json",
        [
            {
                "key": "model-no-checkpoint",
                "kind": "model",
                "split": "train",
                "deck": str(deck),
            }
        ],
    )

    with pytest.raises(ValueError, match="model opponent requires a checkpoint"):
        OpponentLibrary.load(path)


def test_library_rejects_checkpoint_shared_between_exam_and_train(
    tmp_path: Path,
) -> None:
    deck = _deck_file(tmp_path, "shared-checkpoint.deck.json")
    checkpoint = tmp_path / "shared.pt"
    checkpoint.write_bytes(b"checkpoint")
    path = _library(
        tmp_path / "library.json",
        [
            {
                "key": "train-model",
                "kind": "model",
                "split": "train",
                "deck": str(deck),
                "checkpoint": str(checkpoint),
            },
            {
                "key": "exam-model",
                "kind": "model",
                "split": "exam",
                "deck": str(deck),
                "checkpoint": str(checkpoint),
            },
        ],
    )

    with pytest.raises(ValueError, match="exam checkpoint also used outside"):
        OpponentLibrary.load(path)


def test_active_models_library_has_real_paths_and_disjoint_splits() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "opponent-libraries"
        / "active-models-v1.json"
    )
    library = OpponentLibrary.load(path)

    train_decks = {entry.deck for entry in library.by_split("train")}
    exam_decks = {entry.deck for entry in library.by_split("exam")}
    validation_decks = {entry.deck for entry in library.by_split("validation")}
    assert train_decks.isdisjoint(exam_decks)
    assert train_decks.isdisjoint(validation_decks)
    assert validation_decks.isdisjoint(exam_decks)
    assert len(library.by_split("validation")) >= 1
    assert any(entry.kind == "model" for entry in library.by_split("train"))


def test_active_models_hybrid_entry_has_a_strategy() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "opponent-libraries"
        / "active-models-v1.json"
    )
    library = OpponentLibrary.load(path)
    frozen = next(
        entry
        for entry in library.by_split("train")
        if entry.key == "train-model-strong-guy"
    )

    assert frozen.strategy is not None
    assert frozen.strategy.is_file()


def test_entries_are_immutable(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "frozen.deck.json")
    path = _library(
        tmp_path / "library.json",
        [
            {"key": "frozen", "kind": "greedy", "split": "train", "deck": str(deck)}
        ],
    )

    entry = OpponentLibrary.load(path).entries[0]

    with pytest.raises((AttributeError, TypeError)):
        entry.deck = entry.deck + ("Extra",)  # type: ignore[misc]

    assert isinstance(entry, OpponentSpec)


def test_evidence_requires_non_scripted_calibrated_opponent(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "scripted.deck.json")
    scripted = _library(
        tmp_path / "scripted.json",
        [
            {"key": "greedy", "kind": "greedy", "split": "train", "deck": str(deck)},
            {"key": "random", "kind": "random", "split": "train", "deck": str(deck)},
        ],
    )

    blockers = opponent_library_evidence_blockers(OpponentLibrary.load(scripted))

    assert blockers == [
        "opponent library train split has no non-scripted calibrated opponent"
    ]


def test_evidence_accepts_model_or_combo_opponent(tmp_path: Path) -> None:
    deck = _deck_file(tmp_path, "model.deck.json")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    path = _library(
        tmp_path / "model-library.json",
        [
            {
                "key": "model",
                "kind": "model",
                "split": "train",
                "deck": str(deck),
                "checkpoint": str(checkpoint),
            }
        ],
    )

    assert opponent_library_evidence_blockers(OpponentLibrary.load(path)) == []
