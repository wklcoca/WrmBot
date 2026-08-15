from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
from pathlib import Path

import pytest


def _load(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DOWNLOADER = _load(
    "dataset_downloader",
    Path(__file__).parents[2] / "数据集" / "下载器.py",
)
_BATCH_DECODER = _load(
    "dataset_batch_decoder",
    Path(__file__).parents[2] / "数据集" / "批量解码.py",
)
_PROVENANCE = _load(
    "build_replay_provenance",
    Path(__file__).parents[1] / "tools" / "build_replay_provenance.py",
)


def _configure_queue_sources(queue_builder, root: Path) -> None:
    path = root / "teacher-sources-private.json"
    path.write_text(
        json.dumps({
            "schema_version": 1,
            "primary_teacher_accounts": ["fixture-primary", "fixture-primary-alt"],
            "mentor": {"player": "fixture-mentor", "seasons": ["S40"]},
            "championship_archive": {
                "player": "fixture-archive", "seasons": ["S30", "S31"]
            },
            "champions": {
                "fixture-champion": ["S44"],
                "fixture-champion-offline": ["S44"],
            },
        }),
        encoding="utf-8",
    )
    queue_builder.TEACHER_SOURCES_FILE = str(path)


def test_queue_merge_is_deduplicated_and_atomically_readable(tmp_path: Path) -> None:
    _DOWNLOADER.META = str(tmp_path)
    first = _DOWNLOADER.build_queue("source", [{"id": "a"}, {"id": "b"}])
    second = _DOWNLOADER.build_queue("source", [{"id": "b"}, {"id": "c"}])
    assert [item["id"] for item in first] == ["a", "b"]
    assert [item["id"] for item in second] == ["a", "b", "c"]
    payload = json.loads((tmp_path / "queue_source.json").read_text(encoding="utf-8"))
    assert [item["id"] for item in payload] == ["a", "b", "c"]


def test_download_failure_returns_stable_reason(monkeypatch, tmp_path: Path) -> None:
    class Response:
        status_code = 404
        content = b""

    monkeypatch.setattr(_DOWNLOADER.requests, "get", lambda *args, **kwargs: Response())
    ok, reason = _DOWNLOADER._fetch_one((str(tmp_path / "x.gior"), "missing"))
    assert ok is False
    assert reason == "http_status_404"


def test_download_refresh_is_rejected_instead_of_silently_ignored() -> None:
    import pytest
    with pytest.raises(ValueError, match="refresh_requires_queue_builder"):
        _DOWNLOADER.download("source", 0.0, refresh=True)


def test_lossless_batch_decoder_refresh_and_failure_recovery(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "dataset"
    raw = root / "raw" / "source"
    decoded = root / "decoded" / "source"
    meta = root / "meta"
    raw.mkdir(parents=True)
    decoded.mkdir(parents=True)
    meta.mkdir(parents=True)
    (raw / "r.gior").write_bytes(b"raw")
    (decoded / "r.gioreplay").write_text(
        json.dumps({"id": "r", "mapWidth": 2, "moves": []}),
        encoding="utf-8",
    )
    (meta / "decode_failures.json").write_text(
        json.dumps([{"source": "source", "file": "r.gior", "reason": "old_failure"}]),
        encoding="utf-8",
    )
    calls = []

    class FakeDecoder:
        def decode_file(self, source, destination, *, fail_on_unknown=False):
            calls.append((source, destination, fail_on_unknown))
            payload = {"id": "r", "version": 19, "mapWidth": 2, "moves": []}
            Path(destination).write_text(json.dumps(payload), encoding="utf-8")
            return payload

    monkeypatch.setattr(_BATCH_DECODER, "ROOT", str(root))
    monkeypatch.setattr(_BATCH_DECODER, "FAILURES", str(meta / "decode_failures.json"))
    monkeypatch.setattr(_BATCH_DECODER, "_LOSSLESS", FakeDecoder())

    _BATCH_DECODER.main(5.0, output_root=str(root / "decoded"))
    assert len(calls) == 1
    assert calls[0][2] is False
    assert json.loads((meta / "decode_failures.json").read_text(encoding="utf-8")) == []

    _BATCH_DECODER.main(
        5.0,
        refresh=True,
        fail_on_unknown=True,
        output_root=str(root / "decoded"),
    )
    assert len(calls) == 2
    assert calls[1][2] is True
    assert json.loads((decoded / "r.gioreplay").read_text(encoding="utf-8"))["version"] == 19
    assert not list(decoded.glob(".decoded-*"))


def test_lossless_batch_decoder_records_stable_failure(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "dataset"
    raw = root / "raw" / "source"
    meta = root / "meta"
    raw.mkdir(parents=True)
    meta.mkdir(parents=True)
    (raw / "bad.gior").write_bytes(b"bad")

    class BrokenDecoder:
        def decode_file(self, source, destination, *, fail_on_unknown=False):
            raise ValueError("invalid_gior_document")

    monkeypatch.setattr(_BATCH_DECODER, "ROOT", str(root))
    monkeypatch.setattr(_BATCH_DECODER, "FAILURES", str(meta / "decode_failures.json"))
    monkeypatch.setattr(_BATCH_DECODER, "_LOSSLESS", BrokenDecoder())

    _BATCH_DECODER.main(5.0, output_root=str(root / "decoded"))
    failures = json.loads((meta / "decode_failures.json").read_text(encoding="utf-8"))
    assert failures == [{
        "source": "source",
        "file": "bad.gior",
        "reason": "lossless_decoder_failed",
        "detail": "invalid_gior_document",
    }]


def test_lossless_batch_decoder_rejects_core_field_mismatch(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "dataset"
    raw = root / "raw" / "source"
    decoded = root / "decoded" / "source"
    meta = root / "meta"
    raw.mkdir(parents=True)
    decoded.mkdir(parents=True)
    meta.mkdir(parents=True)
    (raw / "r.gior").write_bytes(b"raw")
    old = {"id": "old", "version": 19, "mapWidth": 2, "moves": []}
    (decoded / "r.gioreplay").write_text(json.dumps(old), encoding="utf-8")

    class MismatchingDecoder:
        def decode_file(self, source, destination, *, fail_on_unknown=False):
            payload = {"id": "new", "version": 19, "mapWidth": 2, "moves": []}
            Path(destination).write_text(json.dumps(payload), encoding="utf-8")
            return payload

    monkeypatch.setattr(_BATCH_DECODER, "ROOT", str(root))
    monkeypatch.setattr(_BATCH_DECODER, "FAILURES", str(meta / "decode_failures.json"))
    monkeypatch.setattr(_BATCH_DECODER, "_LOSSLESS", MismatchingDecoder())

    _BATCH_DECODER.main(
        5.0,
        refresh=True,
        output_root=str(root / "decoded"),
    )
    failures = json.loads((meta / "decode_failures.json").read_text(encoding="utf-8"))
    assert failures == [{
        "source": "source",
        "file": "r.gior",
        "reason": "lossless_decoder_core_field_mismatch",
        "detail": "lossless_decoder_core_field_mismatch",
    }]
    assert json.loads((decoded / "r.gioreplay").read_text(encoding="utf-8")) == old


def test_provenance_records_raw_decoder_and_capability_hashes(tmp_path: Path) -> None:
    decoded = tmp_path / "decoded" / "source"
    raw = tmp_path / "raw" / "source"
    meta = tmp_path / "meta"
    decoded.mkdir(parents=True)
    raw.mkdir(parents=True)
    meta.mkdir(parents=True)
    replay = {
        "version": 19,
        "id": "r",
        "mapWidth": 2,
        "mapHeight": 2,
        "usernames": ["a", "b"],
        "generals": [0, 3],
        "mountains": [],
        "cities": [],
        "cityArmies": [],
        "moves": [],
        "afks": [],
        "teams": None,
        "map_title": None,
        "decoder_schema_version": 2,
        "unknown_tail": [],
    }
    (decoded / "r.gioreplay").write_text(json.dumps(replay), encoding="utf-8")
    (raw / "r.gior").write_bytes(b"raw-payload")
    (meta / "queue_source.json").write_text(
        json.dumps([{"id": "r", "done": True}]), encoding="utf-8"
    )
    audit = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    result = _PROVENANCE.build_catalog(decoded.parent, meta, audit, raw.parent)
    row = result["replays"][0]
    assert row["raw_sha256"] == hashlib.sha256(b"raw-payload").hexdigest()
    assert row["decoded_sha256"]
    assert row["canonical_content_sha256"]
    assert row["capabilities"]["decoder_schema_version"] == 2
    assert row["capabilities"]["standard_1v1"] is True


def test_provenance_preserves_unverified_championship_evidence(tmp_path: Path) -> None:
    decoded = tmp_path / "decoded" / "champions_\u9526\u6807\u8d5b"
    raw = tmp_path / "raw" / "champions_\u9526\u6807\u8d5b"
    meta = tmp_path / "meta"
    decoded.mkdir(parents=True)
    raw.mkdir(parents=True)
    meta.mkdir(parents=True)
    replay = {
        "version": 19,
        "id": "champ",
        "mapWidth": 2,
        "mapHeight": 2,
        "usernames": ["verified-champion-fixture", "other"],
        "generals": [0, 3],
        "mountains": [],
        "cities": [],
        "cityArmies": [],
        "moves": [],
        "afks": [],
        "teams": None,
        "map_title": None,
        "decoder_schema_version": 2,
        "unknown_tail": [],
    }
    (decoded / "champ.gioreplay").write_text(json.dumps(replay), encoding="utf-8")
    (raw / "champ.gior").write_bytes(b"raw")
    (meta / "queue_champions_\u9526\u6807\u8d5b.json").write_text(
        json.dumps([{"id": "champ", "done": True}]), encoding="utf-8"
    )
    (meta / "verified_pool.json").write_text(
        json.dumps({"verified-champion-fixture": {}}), encoding="utf-8"
    )
    audit = Path(__file__).parents[2] / "docs" / "replay-version-audit.example.json"
    result = _PROVENANCE.build_catalog(decoded.parent, meta, audit, raw.parent)
    row = result["replays"][0]
    assert row["teacher_eligibility_reason"] is None
    assert row["strategy_research_eligible"] is True
    assert row["strategy_research_reason"] is None
    assert row["championship_evidence_status"] == "discovery_only"


def test_fetch_list_uses_bounded_timeout_and_stable_failure(monkeypatch, tmp_path: Path) -> None:
    class TimeoutResponse:
        def json(self):
            raise AssertionError("response must not be used")

    calls = []

    def request(*args, **kwargs):
        calls.append(kwargs["timeout"])
        raise _DOWNLOADER.requests.Timeout()

    monkeypatch.setattr(_DOWNLOADER.requests, "get", request)
    _DOWNLOADER.META = str(tmp_path)
    with pytest.raises(_DOWNLOADER.ListFetchError) as error:
        _DOWNLOADER.fetch_list("offline", refresh=True, timeout=0.01, max_retries=2)
    assert error.value.reason == "list_timeout"
    assert calls == [0.01, 0.01]


def test_queue_builder_requires_private_teacher_sources(
    tmp_path: Path, monkeypatch
) -> None:
    queue_builder = _load(
        "dataset_queue_builder_private_sources",
        Path(__file__).parents[2] / "数据集" / "构建队列.py",
    )
    queue_builder.REFRESH_STATUS_FILE = str(tmp_path / "refresh-status.json")
    monkeypatch.setattr(
        queue_builder,
        "fetch_list",
        lambda *_args, **_kwargs: pytest.fail("network must not run without sources"),
    )
    queue_builder.main(teacher_sources_file=str(tmp_path / "missing.json"))
    status = json.loads(
        (tmp_path / "refresh-status.json").read_text(encoding="utf-8")
    )
    assert status == {
        "schema_version": 1,
        "status": "missing_or_invalid_teacher_sources",
        "teacher_sources_file": "missing.json",
    }


def test_refresh_status_and_failure_are_resumable(tmp_path: Path, monkeypatch) -> None:
    queue_builder = _load(
        "dataset_queue_builder_status",
        Path(__file__).parents[2] / "数据集" / "构建队列.py",
    )
    _configure_queue_sources(queue_builder, tmp_path)
    queue_builder.META = str(tmp_path)
    queue_builder.OFFICIAL_REPLAY_FILE = str(tmp_path / "official.json")
    queue_builder.DISCOVERY_FILE = str(tmp_path / "discovery.json")
    queue_builder.STATUS_FILE = str(tmp_path / "status.json")
    queue_builder.REFRESH_FAILURE_FILE = str(tmp_path / "failures.json")
    queue_builder.REFRESH_STATUS_FILE = str(tmp_path / "refresh-status.json")
    (tmp_path / "failures.json").write_text(json.dumps([
        {"source": "fixture-primary", "stage": "player_list", "reason": "list_timeout", "attempts": 2}
    ]), encoding="utf-8")

    def fetch(name, **kwargs):
        if name == "fixture-primary":
            raise queue_builder.ListFetchError(name, "list_timeout")
        return []

    monkeypatch.setattr(queue_builder, "fetch_list", fetch)
    monkeypatch.setattr(queue_builder, "build_queue", lambda *args, **kwargs: [])
    queue_builder.main(refresh=True, list_timeout=0.01, list_retries=1)
    status = json.loads((tmp_path / "refresh-status.json").read_text(encoding="utf-8"))
    failures = json.loads((tmp_path / "failures.json").read_text(encoding="utf-8"))
    assert status["status"] == "completed"
    assert "fixture-primary" in status["failed_sources"]
    assert failures[0]["attempts"] == 3

    def recovered(name, **kwargs):
        return []

    monkeypatch.setattr(queue_builder, "fetch_list", recovered)
    queue_builder.main(refresh=True, list_timeout=0.01, list_retries=1)
    status = json.loads((tmp_path / "refresh-status.json").read_text(encoding="utf-8"))
    failures = json.loads((tmp_path / "failures.json").read_text(encoding="utf-8"))
    assert status["failed_sources"] == []
    assert not any(item["source"] == "fixture-primary" for item in failures)


def test_offline_refresh_preserves_existing_discovery_pool(tmp_path: Path, monkeypatch) -> None:
    queue_builder = _load(
        "dataset_queue_builder_preserve_discovery",
        Path(__file__).parents[2] / "数据集" / "构建队列.py",
    )
    _configure_queue_sources(queue_builder, tmp_path)
    queue_builder.META = str(tmp_path)
    queue_builder.OFFICIAL_REPLAY_FILE = str(tmp_path / "official.json")
    queue_builder.DISCOVERY_FILE = str(tmp_path / "discovery.json")
    queue_builder.STATUS_FILE = str(tmp_path / "status.json")
    queue_builder.REFRESH_FAILURE_FILE = str(tmp_path / "failures.json")
    queue_builder.REFRESH_STATUS_FILE = str(tmp_path / "refresh-status.json")
    previous = {"schema_version": 1, "games": [{"id": "keep-me"}], "detail": {"old": 1}}
    (tmp_path / "discovery.json").write_text(json.dumps(previous), encoding="utf-8")

    def offline(name, **kwargs):
        raise queue_builder.ListFetchError(name, "list_timeout")

    monkeypatch.setattr(queue_builder, "fetch_list", offline)
    monkeypatch.setattr(queue_builder, "build_queue", lambda *args, **kwargs: [])
    queue_builder.main(refresh=True, list_timeout=0.01, list_retries=1)
    assert json.loads((tmp_path / "discovery.json").read_text(encoding="utf-8")) == previous


def test_partial_refresh_merges_new_discovery_without_dropping_old(tmp_path: Path, monkeypatch) -> None:
    queue_builder = _load(
        "dataset_queue_builder_merge_discovery",
        Path(__file__).parents[2] / "数据集" / "构建队列.py",
    )
    _configure_queue_sources(queue_builder, tmp_path)
    queue_builder.META = str(tmp_path)
    queue_builder.OFFICIAL_REPLAY_FILE = str(tmp_path / "official.json")
    queue_builder.DISCOVERY_FILE = str(tmp_path / "discovery.json")
    queue_builder.STATUS_FILE = str(tmp_path / "status.json")
    queue_builder.REFRESH_FAILURE_FILE = str(tmp_path / "failures.json")
    queue_builder.REFRESH_STATUS_FILE = str(tmp_path / "refresh-status.json")
    (tmp_path / "discovery.json").write_text(json.dumps({
        "schema_version": 1, "games": [{"id": "old"}], "detail": {"old": 1}
    }), encoding="utf-8")

    def fetch(name, **kwargs):
        if name == "fixture-primary":
            return []
        if name == "fixture-primary-alt":
            return []
        if name == "fixture-mentor" or name == "fixture-archive":
            return []
        if name == "fixture-champion-offline":
            raise queue_builder.ListFetchError(name, "list_timeout")
        return [{"id": "new", "started": queue_builder.SEASONS["S44"], "type": "1v1"}]

    monkeypatch.setattr(queue_builder, "fetch_list", fetch)
    monkeypatch.setattr(queue_builder, "build_queue", lambda *args, **kwargs: [])
    queue_builder.main(refresh=True, list_timeout=0.01, list_retries=1)
    discovery = json.loads((tmp_path / "discovery.json").read_text(encoding="utf-8"))
    games = discovery["games"]
    assert {item["id"] for item in games} == {"old", "new"}
    assert discovery["detail"]["old"] == 1


def test_failed_refresh_preserves_existing_queues_and_champion_detail(tmp_path: Path, monkeypatch) -> None:
    queue_builder = _load(
        "dataset_queue_builder_preserve_metadata",
        Path(__file__).parents[2] / "数据集" / "构建队列.py",
    )
    _configure_queue_sources(queue_builder, tmp_path)
    queue_builder.META = str(tmp_path)
    queue_builder.OFFICIAL_REPLAY_FILE = str(tmp_path / "official.json")
    queue_builder.DISCOVERY_FILE = str(tmp_path / "discovery.json")
    queue_builder.STATUS_FILE = str(tmp_path / "status.json")
    queue_builder.DETAIL_FILE = str(tmp_path / "champions-detail.json")
    queue_builder.REFRESH_FAILURE_FILE = str(tmp_path / "failures.json")
    queue_builder.REFRESH_STATUS_FILE = str(tmp_path / "refresh-status.json")
    build_calls = []
    monkeypatch.setattr(queue_builder, "build_queue", lambda *args, **kwargs: build_calls.append(args))
    (tmp_path / "queue_averagejoe.json").write_text('[{"id":"old-aj","done":true}]', encoding="utf-8")
    (tmp_path / "queue_champions_锦标赛.json").write_text('[{"id":"old-event","done":true}]', encoding="utf-8")
    (tmp_path / "champions-detail.json").write_text('{"champion": 1}', encoding="utf-8")
    (tmp_path / "official.json").write_text(json.dumps({
        "schema_version": 1,
        "events": {"S44": {
            "event_url": "https://events.generals.io/S44",
            "evidence_url": "https://events.generals.io/S44",
            "evidence_excerpt": "evidence",
            "evidence_sha256": hashlib.sha256(b"evidence").hexdigest(),
            "replay_ids": ["old-event"],
        }},
    }), encoding="utf-8")

    def offline(name, **kwargs):
        raise queue_builder.ListFetchError(name, "list_timeout")

    monkeypatch.setattr(queue_builder, "fetch_list", offline)
    monkeypatch.setattr(queue_builder.time, "sleep", lambda *_args: None)
    queue_builder.main(refresh=True, list_timeout=0.01, list_retries=1)
    assert build_calls == []
    assert (tmp_path / "queue_averagejoe.json").read_text(encoding="utf-8") == '[{"id":"old-aj","done":true}]'
    assert (tmp_path / "queue_champions_锦标赛.json").read_text(encoding="utf-8") == '[{"id":"old-event","done":true}]'
    assert json.loads((tmp_path / "champions-detail.json").read_text(encoding="utf-8")) == {"champion": 1}


def test_championship_discovery_requires_official_replay_ids(tmp_path: Path, monkeypatch) -> None:
    queue_builder = _load(
        "dataset_queue_builder",
        Path(__file__).parents[2] / "数据集" / "构建队列.py",
    )
    _configure_queue_sources(queue_builder, tmp_path)
    queue_builder.META = str(tmp_path)
    queue_builder.OFFICIAL_REPLAY_FILE = str(tmp_path / "official_championship_replays.json")
    queue_builder.DISCOVERY_FILE = str(tmp_path / "discovery_champions.json")
    queue_builder.STATUS_FILE = str(tmp_path / "champions_queue_status.json")
    monkeypatch.setattr(queue_builder, "fetch_list", lambda *args, **kwargs: [])
    monkeypatch.setattr(queue_builder, "build_queue", lambda *args, **kwargs: [])
    queue_builder.main(refresh=False)
    status = json.loads((tmp_path / "champions_queue_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "missing_official_replay_ids"
    assert not (tmp_path / "queue_champions_锦标赛.json").exists()


def test_official_championship_ids_require_versioned_event_manifest(tmp_path: Path, monkeypatch) -> None:
    queue_builder = _load(
        "dataset_queue_builder_manifest",
        Path(__file__).parents[2] / "数据集" / "构建队列.py",
    )
    _configure_queue_sources(queue_builder, tmp_path)
    queue_builder.META = str(tmp_path)
    queue_builder.OFFICIAL_REPLAY_FILE = str(tmp_path / "official.json")
    queue_builder.DISCOVERY_FILE = str(tmp_path / "discovery.json")
    queue_builder.STATUS_FILE = str(tmp_path / "status.json")
    queue_builder.REFRESH_FAILURE_FILE = str(tmp_path / "failures.json")
    (tmp_path / "official.json").write_text(json.dumps({"schema_version": 1, "events": {"S44": {"replay_ids": ["x"]}}}), encoding="utf-8")
    monkeypatch.setattr(queue_builder, "fetch_list", lambda *args, **kwargs: [])
    monkeypatch.setattr(queue_builder, "build_queue", lambda *args, **kwargs: [])
    queue_builder.main(refresh=False)
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "missing_official_replay_ids"


def test_official_championship_ids_require_evidence_hash(tmp_path: Path, monkeypatch) -> None:
    queue_builder = _load(
        "dataset_queue_builder_evidence",
        Path(__file__).parents[2] / "数据集" / "构建队列.py",
    )
    _configure_queue_sources(queue_builder, tmp_path)
    queue_builder.META = str(tmp_path)
    queue_builder.OFFICIAL_REPLAY_FILE = str(tmp_path / "official.json")
    queue_builder.DISCOVERY_FILE = str(tmp_path / "discovery.json")
    queue_builder.STATUS_FILE = str(tmp_path / "status.json")
    queue_builder.REFRESH_FAILURE_FILE = str(tmp_path / "failures.json")
    (tmp_path / "official.json").write_text(json.dumps({
        "schema_version": 1,
        "events": {"S44": {
            "event_url": "https://events.generals.io/S44",
            "evidence_url": "https://events.generals.io/S44",
            "evidence_excerpt": "evidence",
            "evidence_sha256": "bad",
            "replay_ids": ["x"],
        }},
    }), encoding="utf-8")
    monkeypatch.setattr(queue_builder, "fetch_list", lambda *args, **kwargs: [])
    monkeypatch.setattr(queue_builder, "build_queue", lambda *args, **kwargs: [])
    queue_builder.main(refresh=False)
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "missing_official_replay_ids"


def test_queue_refresh_isolates_player_list_failure(tmp_path: Path, monkeypatch) -> None:
    queue_builder = _load(
        "dataset_queue_builder_isolated",
        Path(__file__).parents[2] / "数据集" / "构建队列.py",
    )
    _configure_queue_sources(queue_builder, tmp_path)
    queue_builder.META = str(tmp_path)
    queue_builder.OFFICIAL_REPLAY_FILE = str(tmp_path / "official.json")
    queue_builder.DISCOVERY_FILE = str(tmp_path / "discovery.json")
    queue_builder.STATUS_FILE = str(tmp_path / "status.json")
    queue_builder.REFRESH_FAILURE_FILE = str(tmp_path / "failures.json")

    def fetch(name, **kwargs):
        if name == "fixture-primary":
            raise RuntimeError("offline")
        return []

    monkeypatch.setattr(queue_builder, "fetch_list", fetch)
    monkeypatch.setattr(queue_builder, "build_queue", lambda *args, **kwargs: [])
    queue_builder.main(refresh=True)
    failures = json.loads((tmp_path / "failures.json").read_text(encoding="utf-8"))
    assert failures[0]["source"] == "fixture-primary"
