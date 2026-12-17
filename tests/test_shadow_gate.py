from __future__ import annotations

import hashlib
import json
from argparse import Namespace

from snapbot.cli import build_parser, cmd_shadow_promote
from snapbot.live.decision_advisor import LiveDecisionAdvisor
from snapbot.live.shadow_gate import (
    ShadowDecisionRecord,
    build_promotion_manifest,
    evaluate_shadow_gate,
)
from snapbot.types import Action


STRONG_GUY = (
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
)


def _record(
    index: int,
    *,
    card: str,
    location: str,
    accepted: bool = True,
    candidate_illegal: bool = False,
    candidate_end_turn: bool = False,
    champion_end_turn: bool = False,
) -> ShadowDecisionRecord:
    return ShadowDecisionRecord(
        match_index=index,
        snapshot_id=f"snap-{index}",
        candidate_action={"type": "end_turn"}
        if candidate_end_turn
        else {"type": "play", "card_def_id": card},
        champion_action={"type": "end_turn"}
        if champion_end_turn
        else {"type": "play", "card_def_id": card},
        legal_indices=(0, 1),
        candidate_legal=not candidate_illegal,
        champion_legal=True,
        candidate_end_turn_with_play=candidate_end_turn,
        champion_end_turn_with_play=champion_end_turn,
        legal_actions=(
            {"type": "play", "card_def_id": card},
            {"type": "end_turn"},
        ),
        accepted=accepted,
        checkpoint_sha256="candidate-hash",
        strategy_sha256=None,
        hand_card_def_ids=(card,),
        card_def_ids=(card,),
        location_def_ids=(location,),
        winner=0,
        cubes=1,
    )


def test_shadow_gate_rejects_insufficient_decisions() -> None:
    summary = evaluate_shadow_gate(
        [_record(0, card="Blade", location="Knowhere")],
        expected_cards=STRONG_GUY,
    )

    assert summary.passed is False
    assert "accepted live decisions below 1000" in summary.blockers


def test_shadow_gate_requires_full_card_coverage() -> None:
    records = [
        _record(index, card=card, location=f"Location{index}")
        for index, card in enumerate(STRONG_GUY)
        for _ in range(20)
    ]
    summary = evaluate_shadow_gate(
        records,
        expected_cards=STRONG_GUY + ("Thanos",),
    )

    assert "deck cards not observed live: ['Thanos']" in summary.blockers


def test_shadow_gate_blocks_illegal_candidate_action() -> None:
    records = [
        _record(
            index,
            card=card,
            location=f"Location{index}",
            candidate_illegal=index == 0,
        )
        for index, card in enumerate(STRONG_GUY)
        for _ in range(90)
    ]
    summary = evaluate_shadow_gate(records, expected_cards=STRONG_GUY)

    assert summary.passed is False
    assert "candidate returned an illegal live action" in summary.blockers


def test_shadow_gate_blocks_end_turn_with_play_rate_regression() -> None:
    records = []
    for index in range(1000):
        records.append(
            _record(
                index % 50,
                card=STRONG_GUY[index % len(STRONG_GUY)],
                location=f"Location{index % 30}",
                accepted=True,
                candidate_end_turn=index % 10 == 0,
                champion_end_turn=False,
            )
        )

    summary = evaluate_shadow_gate(records, expected_cards=STRONG_GUY)

    assert summary.passed is False
    assert (
        "candidate ends turn with a legal play more often than champion"
        in summary.blockers
    )


def test_shadow_gate_blocks_hostile_location_and_exam_mismatch() -> None:
    records = [
        _record(
            index % 50,
            card=STRONG_GUY[index % len(STRONG_GUY)],
            location=f"Location{index % 30}",
        )
        for index in range(1000)
    ]
    summary = evaluate_shadow_gate(
        records,
        expected_cards=STRONG_GUY,
        exam_consistency=False,
        hostile_location_blockers=("Death's Domain regressed",),
    )

    assert summary.passed is False
    assert any(
        blocker.startswith("hostile-location behavior regression")
        for blocker in summary.blockers
    )
    assert (
        "live outcome evidence is inconsistent with exam" in summary.blockers
    )


def test_promotion_manifest_fails_closed_without_all_gates() -> None:
    manifest = build_promotion_manifest(
        policy_class="model_only_no_snap",
        strategy=None,
        block_snap=True,
        production_floor_passed=True,
        exam_split_passed=False,
        shadow_gate_passed=True,
    )

    assert manifest["live_use_allowed"] is False
    assert "final exam split has not passed" in manifest["blocking_reason"]


def test_promotion_manifest_requires_pure_strategy_null() -> None:
    manifest = build_promotion_manifest(
        policy_class="model_only_no_snap",
        strategy="runs/strong-guy.strategy.json",
        block_snap=True,
        production_floor_passed=True,
        exam_split_passed=True,
        shadow_gate_passed=True,
    )

    assert manifest["live_use_allowed"] is False
    assert "pure no-Snap promotion requires null strategy" in (
        manifest["blocking_reason"]
    )


def test_live_decision_advisor_records_shadow_decisions() -> None:
    class CandidatePolicy:
        def act(self, observation, legal_actions):
            return Action.play(1, 0, "Blade")

    advisor = LiveDecisionAdvisor(
        candidate_policy=CandidatePolicy(),
        metadata={
            "checkpoint_sha256": "champion-hash",
            "strategy_sha256": "champion-strategy",
            "shadow_checkpoint_sha256": "candidate-hash",
            "shadow_strategy_sha256": None,
        },
        expected_cards=STRONG_GUY,
    )
    observation = {
        "hand": [{"eid": 1, "card_def_id": "Blade", "cost": 1}],
        "locations": ["Knowhere"],
        "location_def_ids": ["Knowhere"],
    }
    legal = [
        Action.play(1, 0, "Blade"),
        Action.end_turn(),
    ]
    champion = Action.end_turn()

    advice = advisor.advise(
        observation,
        legal,
        champion,
        snapshot_id="snap-1",
    )
    advisor.record_execution("snap-1", accepted=True)

    assert advice["candidate"]["action"]["card_def_id"] == "Blade"
    assert advisor.records()[0].accepted is True
    assert advisor.records()[0].champion_end_turn_with_play is True
    assert advisor.records()[0].hand_card_def_ids == ("Blade",)
    assert advisor.records()[0].legal_actions
    assert advisor.records()[0].checkpoint_sha256 == "candidate-hash"
    assert advisor.records()[0].strategy_sha256 is None
    assert (
        advisor.records()[0].champion_checkpoint_sha256
        == "champion-hash"
    )


def test_end_turn_counts_only_accepted_decisions() -> None:
    accepted = _record(
        0,
        card="Blade",
        location="Knowhere",
        candidate_end_turn=True,
    )
    rejected = _record(
        0,
        card="Blade",
        location="Knowhere",
        candidate_end_turn=True,
        accepted=False,
    )

    summary = evaluate_shadow_gate(
        [accepted, rejected],
        expected_cards=("Blade",),
        exam_paired_outcomes={0: {"winner": 0, "cubes": 1}},
    )

    assert summary.candidate_end_turn_with_play == 1
    assert summary.candidate_end_turn_rate == 1.0


def test_hand_only_card_counts_toward_coverage() -> None:
    record = _record(
        0,
        card="Blade",
        location="Knowhere",
    )
    record = ShadowDecisionRecord(
        **{
            **record.__dict__,
            "hand_card_def_ids": ("Sunspot",),
            "card_def_ids": ("Blade",),
        }
    )

    summary = evaluate_shadow_gate(
        [record],
        expected_cards=("Sunspot",),
        exam_paired_outcomes={0: {"winner": 0, "cubes": 1}},
    )

    assert "deck cards not observed live" not in " ".join(summary.blockers)


def test_rejected_decision_still_counts_visible_card_coverage() -> None:
    record = _record(
        0,
        card="Blade",
        location="Knowhere",
        accepted=False,
    )
    record = ShadowDecisionRecord(
        **{
            **record.__dict__,
            "hand_card_def_ids": ("Sunspot",),
            "card_def_ids": ("Blade",),
        }
    )

    summary = evaluate_shadow_gate(
        [record],
        expected_cards=("Sunspot",),
        exam_paired_outcomes={0: {"winner": 0, "cubes": 1}},
    )

    assert "Sunspot" in summary.observed_cards


def test_shadow_gate_blocks_missing_and_mismatched_exam_outcomes() -> None:
    records = [
        _record(
            index % 50,
            card=STRONG_GUY[index % len(STRONG_GUY)],
            location=f"Location{index % 30}",
        )
        for index in range(1000)
    ]
    summary = evaluate_shadow_gate(
        records,
        expected_cards=STRONG_GUY,
        exam_paired_outcomes={
            index: {"winner": 1, "cubes": 1}
            for index in range(49)
        },
    )

    assert summary.passed is False
    assert summary.inconsistent_exam_outcomes >= 1
    assert (
        "live outcome evidence is inconsistent with deterministic exam"
        in summary.blockers
    )


def test_promotion_manifest_requires_rollback_reference() -> None:
    manifest = build_promotion_manifest(
        policy_class="model_only_no_snap",
        strategy=None,
        block_snap=True,
        production_floor_passed=True,
        exam_split_passed=True,
        shadow_gate_passed=True,
    )

    assert manifest["live_use_allowed"] is False
    assert manifest["rollback_available"] is False
    assert "rollback reference is missing" in manifest["blocking_reason"]


def test_shadow_strategy_none_is_an_explicit_cli_mode() -> None:
    args = build_parser().parse_args(
        [
            "autoplay",
            "--shadow-strategy-none",
        ]
    )

    assert args.shadow_strategy_none is True
    assert args.shadow_strategy is None


def test_shadow_promote_writes_fail_closed_manifest(tmp_path) -> None:
    archive = tmp_path / "champion.pt"
    archive.write_bytes(b"champion")
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    shadow_path = tmp_path / "shadow-gate.json"
    production_path = tmp_path / "production.json"
    exam_path = tmp_path / "exam.json"
    shadow_path.write_text('{"passed": true}', encoding="utf-8")
    production_path.write_text(
        '{"production_floor_passed": true}',
        encoding="utf-8",
    )
    exam_path.write_text(
        '{"exam_split_passed": true}',
        encoding="utf-8",
    )
    output = tmp_path / "promotion.json"

    code = cmd_shadow_promote(
        Namespace(
            shadow_gate=str(shadow_path),
            production_floor=str(production_path),
            exam_result=str(exam_path),
            previous_champion=str(archive),
            previous_champion_sha256=archive_hash,
            checkpoint_sha256="candidate",
            policy_class="model_only_no_snap",
            block_snap=True,
            out=str(output),
        )
    )

    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert code == 0
    assert manifest["live_use_allowed"] is True


def test_shadow_promote_reconciles_missing_exam_pairing(tmp_path) -> None:
    archive = tmp_path / "champion.pt"
    archive.write_bytes(b"champion")
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    shadow_path = tmp_path / "shadow-gate.json"
    production_path = tmp_path / "production.json"
    exam_path = tmp_path / "exam.json"
    output_path = tmp_path / "promotion.json"
    shadow_path.write_text(
        json.dumps(
            {
                "passed": False,
                "blockers": [
                    "paired deterministic exam outcomes are missing"
                ],
                "outcomes": [
                    {"match_index": 0, "winner": 0, "cubes": 2},
                    {"match_index": 1, "winner": 1, "cubes": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    production_path.write_text(
        '{"production_floor_passed": true}',
        encoding="utf-8",
    )
    exam_path.write_text(
        json.dumps(
            {
                "exam_split_passed": True,
                "paired_outcomes": {
                    "0": {"winner": 0, "cubes": 2},
                    "1": {"winner": 1, "cubes": 1},
                },
            }
        ),
        encoding="utf-8",
    )

    code = cmd_shadow_promote(
        Namespace(
            shadow_gate=str(shadow_path),
            production_floor=str(production_path),
            exam_result=str(exam_path),
            previous_champion=str(archive),
            previous_champion_sha256=archive_hash,
            checkpoint_sha256="candidate",
            policy_class="model_only_no_snap",
            block_snap=True,
            out=str(output_path),
        )
    )

    manifest = json.loads(output_path.read_text(encoding="utf-8"))
    assert code == 0
    assert manifest["live_use_allowed"] is True
    assert manifest["strategy"] is None
    assert manifest["rollback_available"] is True


def test_shadow_promote_fails_closed_on_missing_shadow_gate(tmp_path) -> None:
    archive = tmp_path / "champion.pt"
    archive.write_bytes(b"champion")
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    shadow_path = tmp_path / "shadow-gate.json"
    production_path = tmp_path / "production.json"
    exam_path = tmp_path / "exam.json"
    shadow_path.write_text('{"passed": false}', encoding="utf-8")
    production_path.write_text(
        '{"production_floor_passed": true}',
        encoding="utf-8",
    )
    exam_path.write_text(
        '{"exam_split_passed": true}',
        encoding="utf-8",
    )
    output = tmp_path / "promotion.json"

    code = cmd_shadow_promote(
        Namespace(
            shadow_gate=str(shadow_path),
            production_floor=str(production_path),
            exam_result=str(exam_path),
            previous_champion=str(archive),
            previous_champion_sha256=archive_hash,
            checkpoint_sha256="candidate",
            policy_class="model_only_no_snap",
            block_snap=True,
            out=str(output),
        )
    )

    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert code == 1
    assert manifest["live_use_allowed"] is False
