from dataclasses import replace
import json
from pathlib import Path

import pytest

from wrmbot.bcv2_generation_preflight import (
    BCV2ContractBinding,
    BCV2GenerationPreflightError,
    BCV2SourceRecord,
    BCV2_GENERATION_CONTRACT_NAMES,
    build_bcv2_generation_draft,
    draft_sha256,
    synthetic_source_records,
    verify_bcv2_generation_draft,
    write_bcv2_generation_draft,
)


def _contracts() -> dict[str, BCV2ContractBinding]:
    return {
        name: BCV2ContractBinding(name, f"synthetic-{name}", "a" * 64)
        for name in BCV2_GENERATION_CONTRACT_NAMES
    }


def _draft(records=None):
    return build_bcv2_generation_draft(
        synthetic_source_records() if records is None else records,
        contracts=_contracts(),
        public_commit="b" * 40,
        implementation_fingerprint="c" * 64,
    )


def test_metadata_only_draft_is_deterministic_and_never_authorizes_assets() -> None:
    first = _draft()
    second = _draft()
    verify_bcv2_generation_draft(first)
    assert first == second
    assert draft_sha256(first) == draft_sha256(second)
    assert first["status"] == "draft_only"
    assert first["authorization"]["does_not_authorize_generation"] is True
    assert first["authorization"]["real_generation_authorized"] is False
    assert first["audit"]["holdout_open_attempts"] == 0
    assert first["audit"]["future_label_input_fields"] == []
    assert first["splits"]["train"]["eligible_records"] == 2
    assert first["splits"]["train"]["censored_records"] == 1
    assert first["splits"]["version_holdout_v19"]["eligible_records"] == 0


def test_replay_and_identity_overlap_fail_closed() -> None:
    records = list(synthetic_source_records())
    records[2] = replace(records[2], replay_key=records[0].replay_key)
    with pytest.raises(BCV2GenerationPreflightError, match="generation_preflight_audit_failed"):
        _draft(records)

    records = list(synthetic_source_records())
    records[0] = replace(records[0], identity_key=records[4].identity_key)
    with pytest.raises(BCV2GenerationPreflightError, match="generation_preflight_audit_failed"):
        _draft(records)


def test_duplicate_perspective_and_unsafe_version_are_rejected() -> None:
    records = list(synthetic_source_records())
    records[1] = replace(records[1], perspective_key=records[0].perspective_key)
    with pytest.raises(BCV2GenerationPreflightError, match="duplicate_perspective_key"):
        _draft(records)

    with pytest.raises(BCV2GenerationPreflightError, match="v19_outside_version_holdout"):
        BCV2SourceRecord(
            "d" * 64,
            "e" * 64,
            "train",
            19,
        )


def test_censoring_and_holdout_rows_cannot_become_supervision() -> None:
    with pytest.raises(BCV2GenerationPreflightError, match="noneligible_record_policy_mismatch"):
        BCV2SourceRecord(
            "d" * 64,
            "e" * 64,
            "train",
            16,
            status="censored",
            failure_code="future_window_censored",
            supervision_policy="include",
        )
    with pytest.raises(BCV2GenerationPreflightError, match="holdout_record_must_be_excluded"):
        BCV2SourceRecord(
            "d" * 64,
            "e" * 64,
            "test",
            16,
        )


def test_draft_writer_is_fenced_to_codex_tmp(tmp_path: Path) -> None:
    draft = _draft()
    destination = tmp_path / ".codex-tmp" / "generation-preflight.json"
    digest = write_bcv2_generation_draft(destination, draft)
    assert destination.is_file()
    assert digest == draft_sha256(draft)
    assert json.loads(destination.read_text(encoding="ascii")) == draft
    with pytest.raises(
        BCV2GenerationPreflightError,
        match="output_must_be_under_codex_tmp",
    ):
        write_bcv2_generation_draft(tmp_path / "unsafe.json", draft)
