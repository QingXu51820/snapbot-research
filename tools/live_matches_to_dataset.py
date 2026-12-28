"""Convert terminal live-match logs into filtered imitation-learning samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.live.control import observation_for_policy
from snapbot.live.observation import GameObservation, LivePhase
from snapbot.ml.actions import (
    END_TURN_INDEX,
    LOCATIONS,
    legal_mask,
)
from snapbot.ml.dataset import SampleSet, zip_samples
from snapbot.ml.gate import training_blockers
from snapbot.ml.tensorizer import CardVocab, encode_observation


def _match_index(path: Path) -> int:
    try:
        return int(path.stem.split("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def _accepted(event: Mapping[str, Any]) -> bool:
    if "accepted" in event:
        return bool(event.get("accepted"))
    detail = str(event.get("detail", ""))
    return not (
        detail.startswith("action rejected:")
        or "was not accepted" in detail
    )


def _observation(
    state: Mapping[str, Any],
    *,
    match_id: str,
    history: list[dict[str, Any]],
) -> GameObservation:
    return GameObservation(
        snapshot_id=match_id,
        client_revision=0,
        phase=LivePhase.IN_MATCH,
        match_id=match_id,
        turn=int(state.get("turn", 0)),
        energy=max(0, int(state.get("energy", 0) or 0)),
        max_energy=max(
            0,
            int(state.get("max_energy", 0) or 0),
            int(state.get("energy", 0) or 0),
        ),
        hand=list(state.get("hand", ())),
        board=list(state.get("board", ())),
        locations=list(state.get("locations", ())),
        history=list(history),
    )


def _label_index(
    action: Mapping[str, Any],
    state: Mapping[str, Any],
    mask: np.ndarray,
) -> int | None:
    action_type = str(action.get("type", ""))
    if action_type == "end_turn":
        return (
            END_TURN_INDEX
            if not mask[:END_TURN_INDEX].any()
            else None
        )
    if action_type != "play":
        return None
    card_eid = action.get("card_eid")
    location = action.get("location")
    if card_eid is None or location is None:
        return None
    slot = int(card_eid) - 1
    hand = list(state.get("hand", ()))
    if not 0 <= slot < len(hand):
        return None
    card = hand[slot]
    if card.get("def_id") != action.get("card_def_id"):
        return None
    index = slot * LOCATIONS + int(location)
    return index if 0 <= index < len(mask) and mask[index] else None


def _label_action(
    event: Mapping[str, Any],
    label_source: str,
) -> tuple[Mapping[str, Any] | None, str]:
    advice = event.get("advice")
    advice = advice if isinstance(advice, Mapping) else {}

    def advised_action(kind: str) -> Mapping[str, Any] | None:
        record = advice.get(kind)
        if not isinstance(record, Mapping):
            return None
        action = record.get("action")
        return action if isinstance(action, Mapping) else None

    if label_source == "teacher":
        return advised_action("teacher"), "teacher"
    if label_source == "candidate":
        return advised_action("candidate"), "candidate"
    if label_source == "actual":
        action = event.get("action")
        return action if isinstance(action, Mapping) else None, "actual"
    teacher = advised_action("teacher")
    if teacher is not None:
        return teacher, "teacher"
    candidate = advised_action("candidate")
    if candidate is not None:
        return candidate, "candidate"
    action = event.get("action")
    return action if isinstance(action, Mapping) else None, "actual"


def convert_matches(
    paths: Iterable[Path],
    *,
    registry: Registry,
    winning_only: bool = False,
    label_source: str = "auto",
    model_id: str | None = None,
) -> tuple[SampleSet, dict[str, Any]]:
    if label_source not in {"auto", "teacher", "candidate", "actual"}:
        raise ValueError(f"unsupported label source: {label_source}")
    vocab = CardVocab(registry)
    samples: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "files": 0,
        "skipped_other_model": 0,
        "terminal_matches": 0,
        "skipped_nonterminal": 0,
        "skipped_losses": 0,
        "decisions": 0,
        "accepted": 0,
        "rejected": 0,
        "accepted_without_state_advanced": 0,
        "retry_recovered": 0,
        "unresolved_rejections": 0,
        "skipped_duplicate_snapshot": 0,
        "skipped_unsupported_action": 0,
        "skipped_invalid_label": 0,
        "skipped_missing_teacher": 0,
        "labels_teacher": 0,
        "labels_candidate": 0,
        "labels_actual": 0,
        "samples": 0,
        "wins": 0,
        "losses": 0,
    }
    for path in sorted(paths, key=_match_index):
        report["files"] += 1
        payload = json.loads(path.read_text(encoding="utf-8"))
        if model_id is not None:
            metadata = payload.get("metadata") or {}
            if str(metadata.get("model_id", "")) != model_id:
                report["skipped_other_model"] += 1
                continue
        winner = payload.get("winner")
        if not payload.get("ok") or winner not in (0, 1):
            report["skipped_nonterminal"] += 1
            continue
        report["terminal_matches"] += 1
        if winner == 0:
            report["wins"] += 1
        else:
            report["losses"] += 1
        if winning_only and winner != 0:
            report["skipped_losses"] += 1
            continue

        cubes = max(1, int(payload.get("cubes", 1) or 1))
        reward = float(cubes if winner == 0 else -cubes)
        history: list[dict[str, Any]] = []
        seen_snapshots: set[str] = set()
        rejected_intents: dict[
            tuple[int, str, str | None, int | None],
            int,
        ] = {}
        for event in payload.get("log", ()):
            report["decisions"] += 1
            board_events = [
                dict(item)
                for item in event.get("board_events", ())
                if isinstance(item, Mapping)
            ]
            history.extend(board_events)
            history = history[-48:]
            if not _accepted(event):
                report["rejected"] += 1
                action = event.get("action") or {}
                key = (
                    int(event.get("turn", 0) or 0),
                    str(action.get("type", "")),
                    action.get("card_def_id"),
                    action.get("location"),
                )
                rejected_intents[key] = rejected_intents.get(key, 0) + 1
                continue
            report["accepted"] += 1
            action = event.get("action") or {}
            key = (
                int(event.get("turn", 0) or 0),
                str(action.get("type", "")),
                action.get("card_def_id"),
                action.get("location"),
            )
            if rejected_intents.get(key, 0) > 0:
                rejected_intents[key] -= 1
                report["retry_recovered"] += 1
            if event.get("state_advanced") is False:
                report["accepted_without_state_advanced"] += 1
                continue
            snapshot = str(event.get("snapshot", ""))
            if snapshot and snapshot in seen_snapshots:
                report["skipped_duplicate_snapshot"] += 1
                continue
            if snapshot:
                seen_snapshots.add(snapshot)
            if str((event.get("action") or {}).get("type")) not in {
                "play",
                "end_turn",
            }:
                report["skipped_unsupported_action"] += 1
                continue
            state = event.get("before") or {}
            observation = _observation(
                state,
                match_id=str(path.stem),
                history=history,
            )
            rendered = observation_for_policy(
                observation,
                registry=registry,
                history=history,
            )
            mask = np.asarray(
                legal_mask(rendered, registry),
                dtype=np.bool_,
            )
            label_action, label_kind = _label_action(
                event,
                label_source,
            )
            if label_action is None:
                if label_kind == "teacher":
                    report["skipped_missing_teacher"] += 1
                report["skipped_invalid_label"] += 1
                continue
            index = _label_index(label_action, state, mask)
            if index is None:
                report["skipped_invalid_label"] += 1
                continue
            encoded = encode_observation(
                rendered,
                vocab=vocab,
                registry=registry,
            )
            encoded["meta_index"] = index
            encoded["reward"] = reward
            encoded["meta_group"] = str(path.stem)
            encoded["meta_label_source"] = label_kind
            samples.append(encoded)
            report[f"labels_{label_kind}"] += 1
        report["unresolved_rejections"] += sum(
            rejected_intents.values()
        )

    report["samples"] = len(samples)
    report["label_source"] = label_source
    report["action_acceptance_rate"] = (
        report["accepted"] / report["decisions"]
        if report["decisions"]
        else 0.0
    )
    intent_count = (
        report["accepted"] + report["unresolved_rejections"]
    )
    report["intended_action_acceptance_rate"] = (
        report["accepted"] / intent_count
        if intent_count
        else 0.0
    )
    if not samples:
        raise ValueError("no valid samples were produced")
    return zip_samples(samples), report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", default="runs/autoplay")
    parser.add_argument("--min-index", type=int, default=0)
    parser.add_argument("--catalog-root", default="runs/strong-guy-fixed.catalog")
    parser.add_argument("--deck", default="runs/strong-guy.deck.json")
    parser.add_argument(
        "--out",
        default="runs/optimization-20261120/live-il.npz",
    )
    parser.add_argument(
        "--report",
        default="runs/optimization-20261120/live-il-report.json",
    )
    parser.add_argument("--winning-only", action="store_true")
    parser.add_argument(
        "--label-source",
        choices=("auto", "teacher", "candidate", "actual"),
        default="auto",
    )
    parser.add_argument("--model-id")
    args = parser.parse_args()

    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    deck = DeckConfig.load(Path(args.deck))
    paths = (
        path
        for path in Path(args.matches).glob("match-*.json")
        if _match_index(path) >= args.min_index
    )
    dataset, report = convert_matches(
        paths,
        registry=registry,
        winning_only=args.winning_only,
        label_source=args.label_source,
        model_id=args.model_id,
    )
    report["min_index"] = args.min_index
    report["winning_only"] = args.winning_only
    report["catalog_version"] = getattr(snapshot, "version", None)
    report["model_id"] = args.model_id
    report["training_blockers"] = list(
        training_blockers(snapshot, deck=deck.card_def_ids)
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dataset.save(out)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
