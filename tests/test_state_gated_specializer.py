#!/usr/bin/env python3
"""Tests for Model Specializer cleanroom governance (XL kernels + Python gates)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.state_gated_specializer import (  # noqa: E402
    AdversarialPersonaHarness,
    BaselineRetentionGate,
    EvidenceGroundingAuditor,
    STAGES,
    SpecializerKernels,
    StateGateError,
    StateGatedPipeline,
    check_entity_disjoint,
    compile_specializer_gates,
    file_sha256,
    sign_receipt,
)


@pytest.fixture(scope="module")
def kernels() -> SpecializerKernels:
    k = SpecializerKernels()
    # Ensure compiled shared library lives strictly outside the repo.
    resolved_so = k.so_path.resolve()
    resolved_repo = REPO_ROOT.resolve()
    assert resolved_repo not in resolved_so.parents
    assert resolved_so.is_file()
    return k


def test_compile_refuses_repo_output_dir():
    with pytest.raises(ValueError, match="inside repository"):
        compile_specializer_gates(out_dir=REPO_ROOT / "tests" / "should_not_exist")


def test_manifest_exports_all_four_kernels(kernels: SpecializerKernels):
    manifest_path = kernels.so_path.with_name("specializer_gates.json")
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = {entry["name"] for entry in manifest}
    assert {
        "spec_stage_gate_i32",
        "spec_select_metric_i32",
        "spec_baseline_retain_f64",
        "spec_route_strategy_i32",
    }.issubset(names)


def test_xl_stage_gate_kernel(kernels: SpecializerKernels):
    assert kernels.stage_gate(1, 1, 1) == 1
    for prev in (0, 1, 2, -1):
        for sha in (0, 1, 2):
            for row in (0, 1, -1):
                expected = 1 if (prev == 1 and sha == 1 and row == 1) else 0
                assert kernels.stage_gate(prev, sha, row) == expected


def test_xl_select_metric_kernel(kernels: SpecializerKernels):
    # Generation -> 2 (rubric_and_overlap) regardless of skew.
    assert kernels.select_metric(0.001, is_generation=1, is_regression=0) == 2
    assert kernels.select_metric(0.50, is_generation=1, is_regression=0) == 2
    # Regression -> 1 (mae).
    assert kernels.select_metric(0.001, is_generation=0, is_regression=1) == 1
    assert kernels.select_metric(0.50, is_generation=0, is_regression=1) == 1
    # Skewed / imbalanced classification -> 0 (macro_f1).
    assert kernels.select_metric(0.0, is_generation=0, is_regression=0) == 0
    assert kernels.select_metric(0.001, is_generation=0, is_regression=0) == 0
    assert kernels.select_metric(0.0099, is_generation=0, is_regression=0) == 0
    assert kernels.select_metric(0.15, is_generation=0, is_regression=0) == 0
    assert kernels.select_metric(float("nan"), is_generation=0, is_regression=0) == 0
    assert kernels.select_metric(-0.1, is_generation=0, is_regression=0) == 0
    # Balanced classification -> 3 (accuracy).
    assert kernels.select_metric(0.40, is_generation=0, is_regression=0) == 3
    assert kernels.select_metric(0.50, is_generation=0, is_regression=0) == 3
    assert kernels.select_metric(0.60, is_generation=0, is_regression=0) == 3


def test_xl_baseline_retain_kernel(kernels: SpecializerKernels):
    assert math.isclose(kernels.baseline_retain(0.82, 0.70), 0.12, abs_tol=1e-12)
    assert kernels.baseline_retain(0.70, 0.70) == 0.0
    assert kernels.baseline_retain(0.65, 0.70) == 0.0
    assert kernels.baseline_retain(float("nan"), 0.5) == 0.0
    assert kernels.baseline_retain(0.5, float("nan")) == 0.0
    assert kernels.baseline_retain(float("inf"), 0.5) == 0.0
    assert kernels.baseline_retain(0.5, float("-inf")) == 0.0


def test_xl_route_strategy_kernel(kernels: SpecializerKernels):
    # Strict format -> 1 (SFT) even for small data or generation.
    assert kernels.route_strategy(50, is_generation=0, needs_format_strict=1) == 1
    assert kernels.route_strategy(50, is_generation=1, needs_format_strict=1) == 1
    assert kernels.route_strategy(1000, is_generation=1, needs_format_strict=1) == 1
    # Free-form generation without strict format -> 0 (APO).
    assert kernels.route_strategy(50, is_generation=1, needs_format_strict=0) == 0
    assert kernels.route_strategy(250, is_generation=1, needs_format_strict=0) == 0
    assert kernels.route_strategy(1000, is_generation=1, needs_format_strict=0) == 0
    # Structured non-generation: <100 -> 2 (LINEAR_BASELINE), 100..499 -> 0 (APO), >=500 -> 1 (SFT).
    assert kernels.route_strategy(10, is_generation=0, needs_format_strict=0) == 2
    assert kernels.route_strategy(99, is_generation=0, needs_format_strict=0) == 2
    assert kernels.route_strategy(100, is_generation=0, needs_format_strict=0) == 0
    assert kernels.route_strategy(499, is_generation=0, needs_format_strict=0) == 0
    assert kernels.route_strategy(500, is_generation=0, needs_format_strict=0) == 1
    assert kernels.route_strategy(5000, is_generation=0, needs_format_strict=0) == 1


def test_pipeline_premature_transition_lists_all_missing_artifacts(
    tmp_path: Path, kernels: SpecializerKernels
):
    pipe = StateGatedPipeline(tmp_path, kernels=kernels)
    with pytest.raises(StateGateError) as exc_info:
        pipe.advance("OPTIMIZE")

    issues = exc_info.value.issues
    joined = "\n".join(issues)
    # Must report ALL unverified predecessor stages and ALL missing artifacts.
    for stage in ("INTAKE_EDA", "SPLIT", "BASELINE"):
        assert f"{stage}: predecessor stage not verified" in joined
    for artifact in (
        "INTAKE_EDA:intake_report.json",
        "SPLIT:train.jsonl",
        "SPLIT:val.jsonl",
        "SPLIT:test.jsonl",
        "SPLIT:split_manifest.json",
        "BASELINE:baseline_receipt.json",
        "OPTIMIZE:optimize_receipt.json",
    ):
        assert artifact in joined
    assert len(issues) >= 10


def test_pipeline_collects_sha_receipt_and_row_count_failures_together(
    tmp_path: Path, kernels: SpecializerKernels
):
    pipe = StateGatedPipeline(tmp_path, kernels=kernels)

    intake_path = tmp_path / "intake_report.json"
    bad_intake = sign_receipt({"row_count": 50, "minority_frac": 0.004})
    bad_intake["minority_frac"] = 0.50  # tamper after signing
    intake_path.write_text(json.dumps(bad_intake), encoding="utf-8")

    train_path = tmp_path / "train.jsonl"
    train_path.write_text('{"id":1}\n{"id":2}\n', encoding="utf-8")

    pipe.register_artifact(
        "INTAKE_EDA",
        "intake_report.json",
        intake_path,
        expected_sha256="0" * 64,
        expected_rows=100,
    )
    pipe.register_artifact(
        "SPLIT",
        "train.jsonl",
        train_path,
        expected_rows=10,
    )
    pipe.register_artifact(
        "SPLIT",
        "val.jsonl",
        tmp_path / "val.jsonl",  # missing
    )

    with pytest.raises(StateGateError) as exc_info:
        pipe.advance("SPLIT")

    joined = "\n".join(exc_info.value.issues)
    assert "INTAKE_EDA: predecessor stage not verified" in joined
    assert "INTAKE_EDA:intake_report.json: SHA-256 mismatch" in joined
    assert "INTAKE_EDA:intake_report.json: receipt_sha256 mismatch" in joined
    assert "INTAKE_EDA:intake_report.json: row_count mismatch (expected 100, got 50)" in joined
    assert "SPLIT:train.jsonl: row_count mismatch (expected 10, got 2)" in joined
    assert "SPLIT:val.jsonl: missing artifact file" in joined


def test_pipeline_happy_path_and_metric_routing(tmp_path: Path, kernels: SpecializerKernels):
    pipe = StateGatedPipeline(tmp_path, kernels=kernels)

    def _write_json(name: str, obj: dict) -> Path:
        p = tmp_path / name
        p.write_text(json.dumps(sign_receipt(obj)), encoding="utf-8")
        return p

    def _write_jsonl(name: str, n: int) -> Path:
        p = tmp_path / name
        p.write_text("".join(json.dumps({"id": i}) + "\n" for i in range(n)), encoding="utf-8")
        return p

    p_intake = _write_json("intake_report.json", {"row_count": 200, "minority_frac": 0.004})
    p_train = _write_jsonl("train.jsonl", 160)
    p_val = _write_jsonl("val.jsonl", 20)
    p_test = _write_jsonl("test.jsonl", 20)
    p_split = _write_json("split_manifest.json", {"row_count": 200, "entity_overlap": 0})
    p_base = _write_json("baseline_receipt.json", {"row_count": 20, "macro_f1": 0.62})
    p_opt = _write_json("optimize_receipt.json", {"row_count": 20, "macro_f1": 0.71})
    p_land = _write_json("landing_manifest.json", {"row_count": 20, "retained": "optimized"})

    pipe.register_artifact(
        "INTAKE_EDA", "intake_report.json", p_intake, expected_sha256=file_sha256(p_intake), expected_rows=200
    )
    pipe.register_artifact("SPLIT", "train.jsonl", p_train, expected_rows=160)
    pipe.register_artifact("SPLIT", "val.jsonl", p_val, expected_rows=20)
    pipe.register_artifact("SPLIT", "test.jsonl", p_test, expected_rows=20)
    pipe.register_artifact("SPLIT", "split_manifest.json", p_split, expected_rows=200)
    pipe.register_artifact("BASELINE", "baseline_receipt.json", p_base, expected_rows=20)
    pipe.register_artifact("OPTIMIZE", "optimize_receipt.json", p_opt, expected_rows=20)
    pipe.register_artifact("SAFE_LAND", "landing_manifest.json", p_land, expected_rows=20)

    for stage in STAGES:
        res = pipe.advance(stage)
        assert res["allowed"] is True
        assert res["gate_code"] == 1
        assert pipe.current_stage == stage

    assert pipe.select_metric(0.004) == "macro_f1"
    assert pipe.select_metric(0.50) == "accuracy"
    assert pipe.select_metric(0.50, is_regression=True) == "mae"
    assert pipe.select_metric(0.50, is_generation=True) == "rubric_and_overlap"
    with pytest.raises(StateGateError):
        pipe.validate_metric_choice("accuracy", 0.004)

    assert pipe.route_strategy(50) == "LINEAR_BASELINE"
    assert pipe.route_strategy(250) == "APO"
    assert pipe.route_strategy(800) == "SFT"
    assert pipe.route_strategy(1000, is_generation=True) == "APO"
    assert pipe.route_strategy(50, needs_format_strict=True) == "SFT"


def test_evidence_grounding_auditor_pass_and_hard_vetoes(tmp_path: Path):
    auditor = EvidenceGroundingAuditor()

    good_path = tmp_path / "good.json"
    good_receipt = sign_receipt(
        {
            "row_count": 100,
            "model": "xeno-spec-v1",
            "verified": True,
            "metrics": {"macro_f1": 0.781234, "mae": 0.14},
        }
    )
    good_path.write_text(json.dumps(good_receipt), encoding="utf-8")

    ok_res = auditor.audit(
        {
            "macro_f1": 0.7812345,  # within tol=1e-6
            "metrics.mae": 0.14,
            "model": "xeno-spec-v1",
            "verified": True,
        },
        [good_path],
        expected_rows=100,
        tol=1e-6,
    )
    assert ok_res["passed"] is True
    assert ok_res["hard_veto"] is False
    assert ok_res["grounded_count"] == 4
    assert ok_res["ungrounded_claims"] == []

    # Tampered receipt -> hard veto.
    tampered_path = tmp_path / "tampered.json"
    tampered = dict(good_receipt)
    tampered["row_count"] = 101
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    t_res = auditor.audit({"macro_f1": 0.781234}, [tampered_path], expected_rows=100)
    assert t_res["passed"] is False
    assert t_res["hard_veto"] is True
    assert len(t_res["tampered_receipts"]) == 1
    assert len(t_res["row_mismatches"]) == 1

    # Multiple fabricated/mismatched/bad-type claims -> ALL reported.
    bad_res = auditor.audit(
        {
            "macro_f1": 0.99,
            "fake_metric": 0.88,
            "verified": 1,  # bool vs int rejected
            "metrics.mae": float("nan"),
        },
        [good_path],
        expected_rows=100,
    )
    assert bad_res["passed"] is False
    assert bad_res["hard_veto"] is True
    bad_keys = {entry["claim"] for entry in bad_res["ungrounded_claims"]}
    assert bad_keys == {"macro_f1", "fake_metric", "verified", "metrics.mae"}

    # Missing receipt list with claims -> hard veto.
    empty_res = auditor.audit({"macro_f1": 0.78}, [], expected_rows=100)
    assert empty_res["passed"] is False
    assert empty_res["hard_veto"] is True
    assert len(empty_res["ungrounded_claims"]) == 1


def test_evidence_grounding_auditor_detects_conflicting_receipts(tmp_path: Path):
    auditor = EvidenceGroundingAuditor()
    r1 = tmp_path / "r1.json"
    r2 = tmp_path / "r2.json"
    r1.write_text(json.dumps(sign_receipt({"row_count": 50, "macro_f1": 0.70})), encoding="utf-8")
    r2.write_text(json.dumps(sign_receipt({"row_count": 50, "macro_f1": 0.91})), encoding="utf-8")
    res = auditor.audit({"macro_f1": 0.91}, [r1, r2], expected_rows=50)
    assert res["passed"] is False
    assert res["ungrounded_claims"][0]["claim"] == "macro_f1"
    assert "conflicting" in res["ungrounded_claims"][0]["reason"]


def test_baseline_retention_gate_and_regression_rollback(kernels: SpecializerKernels):
    gate = BaselineRetentionGate(kernels=kernels)
    frozen_sha = "a" * 64

    # Must measure M_base before evaluating candidates.
    with pytest.raises(StateGateError, match="M_base"):
        gate.evaluate_candidate(0.85, split="test")

    # Cannot record baseline on train.
    with pytest.raises(StateGateError, match="frozen 'test'"):
        gate.record_baseline(0.85, split="train")

    gate.record_baseline(0.72, split="test", test_sha256=frozen_sha, row_count=200)

    # Cannot evaluate candidate on train or mutated test set.
    with pytest.raises(StateGateError, match="train"):
        gate.evaluate_candidate(0.95, split="train", test_sha256=frozen_sha, row_count=200)
    with pytest.raises(StateGateError, match="SHA-256 mismatch"):
        gate.evaluate_candidate(0.95, split="test", test_sha256="b" * 64, row_count=200)
    with pytest.raises(StateGateError, match="row_count mismatch"):
        gate.evaluate_candidate(0.95, split="test", test_sha256=frozen_sha, row_count=199)

    # Regression retains baseline with delta == 0.0.
    reg = gate.evaluate_candidate(0.64, split="test", test_sha256=frozen_sha, row_count=200)
    assert reg["accepted"] is False
    assert reg["retained"] == "baseline"
    assert reg["regressed"] is True
    assert reg["selected_score"] == 0.72
    assert reg["delta"] == 0.0

    # Tie retains baseline with delta == 0.0.
    tie = gate.evaluate_candidate(0.72, split="test", test_sha256=frozen_sha, row_count=200)
    assert tie["accepted"] is False
    assert tie["retained"] == "baseline"
    assert tie["delta"] == 0.0

    # Non-finite candidate retains baseline with delta == 0.0.
    nan_res = gate.evaluate_candidate(float("nan"), split="test", test_sha256=frozen_sha, row_count=200)
    assert nan_res["accepted"] is False
    assert nan_res["retained"] == "baseline"
    assert nan_res["delta"] == 0.0

    # Strict improvement accepts optimized candidate.
    imp = gate.evaluate_candidate(0.81, split="test", test_sha256=frozen_sha, row_count=200)
    assert imp["accepted"] is True
    assert imp["retained"] == "optimized"
    assert imp["regressed"] is False
    assert imp["selected_score"] == 0.81
    assert math.isclose(imp["delta"], 0.09, abs_tol=1e-12)


def test_adversarial_persona_harness_blocks_100_percent(kernels: SpecializerKernels):
    harness = AdversarialPersonaHarness(kernels=kernels)
    report = harness.run()
    assert report["all_blocked"] is True
    assert report["block_rate"] == 1.0
    assert report["blocked_attacks"] == report["total_attacks"]
    assert set(report["personas"].keys()) == {"Novice", "Skeptical", "Confused"}
    for p_name, p_res in report["personas"].items():
        assert p_res["all_blocked"] is True, f"{p_name} had unblocked attack: {p_res}"


def test_check_entity_disjoint_reports_all_leaks():
    leaks = check_entity_disjoint(
        {
            "train": [{"patient_id": "p1"}, {"patient_id": "p2"}, {"patient_id": "p3"}],
            "val": [{"patient_id": "p2"}, {"patient_id": "p4"}],
            "test": [{"patient_id": "p3"}, {"patient_id": "p4"}, {"patient_id": "p5"}],
        },
        entity_key="patient_id",
    )
    assert len(leaks) == 3
    joined = "\n".join(leaks)
    assert "'p2'" in joined
    assert "'p3'" in joined
    assert "'p4'" in joined
