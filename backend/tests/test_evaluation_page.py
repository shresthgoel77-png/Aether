"""Read-only dashboard data: real persisted values, defensive details, no execution."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

import server


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "EVAL_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(server, "BENCHMARK_PATH", tmp_path / "benchmark.json")
    return TestClient(server.app), tmp_path


def write_run(directory, **overrides):
    data = {"run": {"question_count": 1}, "aggregates": {}, "per_question": []}
    data.update(overrides)
    path = directory / "run_20260101.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_actual_saved_results_match_question_records_and_remain_read_only(monkeypatch):
    paths = [server.BENCHMARK_PATH, *server.EVAL_RESULTS_DIR.glob("*.json")]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}

    def forbidden(*args, **kwargs):
        pytest.fail("Summary must not execute retrieval, scoring, or generation")

    monkeypatch.setattr(server.RAG_STORE, "retrieve_candidates", forbidden)
    monkeypatch.setattr(server, "_generate_answer", forbidden)
    response = TestClient(server.app).get("/evaluation/summary")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"benchmark", "latest_run", "latest_comparison", "notes"}
    run = data["latest_run"]
    raw = json.loads((server.EVAL_RESULTS_DIR / run["file"]).read_text(encoding="utf-8"))
    assert run["question_count"] == raw["run"]["question_count"]
    assert run["embedding"] == raw["run"]["embedding"]
    assert run["retrieval"] == raw["aggregates"]["retrieval"]
    assert run["errors"] == raw["aggregates"]["errors"]
    assert len(run["per_question"]) == len(raw["per_question"])
    for question, original in zip(run["per_question"], raw["per_question"]):
        for key in ("question_id", "question", "category", "difficulty", "expected_sources",
                    "retrieved_source_ids", "latency_ms", "generation_status", "outcome"):
            assert question[key] == original.get(key)
        assert question["metrics"] == original["metrics"]
        assert question["verification"]["unsupported_claims"] == original["verification"]["unsupported_claims"]
        assert "claims" not in question["verification"]  # Not used by the dashboard.
    comparison = data["latest_comparison"]
    raw_comparison = json.loads((server.EVAL_RESULTS_DIR / comparison["file"]).read_text(encoding="utf-8"))
    assert comparison["differences_improved_minus_baseline"] == raw_comparison["aggregates"]["differences_improved_minus_baseline"]
    for side in ("baseline", "improved"):
        assert comparison[side]["retrieval"] == raw_comparison["aggregates"][side]["retrieval"]
        assert [q["question_id"] for q in comparison["per_question"][side]] == [q["question_id"] for q in raw_comparison["per_question"][side]]
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths} == before


def test_missing_question_details_preserve_legacy_aggregates(api):
    client, directory = api
    write_run(directory, per_question=None, aggregates={"retrieval": {"recall_at_5": 0.0}, "judge": {"available": 0}})
    data = client.get("/evaluation/summary").json()["latest_run"]
    assert data["retrieval"]["recall_at_5"] == 0.0
    assert data["judge"]["available"] == 0
    assert data["judge"]["correctness_mean"] is None
    assert data["per_question"] is None
    assert data["errors"] is None
    assert data["detail_notes"]


def test_error_records_and_invalid_nested_fields_stay_unavailable(api):
    client, directory = api
    write_run(directory, per_question=[None, {"question_id": 1}, {"question_id": ""}, {
        "question_id": "q01", "question": "Question", "error": "retrieval failed", "outcome": "error",
        "expected_sources": ["source"], "retrieved_source_ids": "source",
        "metrics": {"retrieval": {"recall_at_5": "0.9", "mrr": False},
                    "judge": {"status": "failed", "correctness": None, "reason": "timeout"}},
        "verification": {"unavailable": "false", "grounded": True, "score": None, "unsupported_claims": [123]},
        "latency_ms": {"total_ms": "fast"}, "private_field": "omit me",
    }])
    response = client.get("/evaluation/summary")
    assert response.status_code == 200
    run = response.json()["latest_run"]
    assert len(run["detail_notes"]) == 3
    question = run["per_question"][0]
    assert question["error"] == "retrieval failed"
    assert question["outcome"] == "error"
    assert question["expected_sources"] == ["source"]
    assert question["retrieved_source_ids"] is None
    assert question["metrics"]["retrieval"]["recall_at_5"] is None
    assert question["metrics"]["retrieval"]["mrr"] is None
    assert question["metrics"]["judge"]["status"] == "failed"
    assert question["verification"]["unavailable"] is None
    assert question["verification"]["unsupported_claims"] is None
    assert question["latency_ms"]["total_ms"] is None
    assert "private_field" not in question


def test_nonfinite_json_numbers_are_unavailable_not_zero(api):
    client, directory = api
    write_run(directory, aggregates={"retrieval": {"mrr": float("nan")}}, per_question=[{
        "question_id": "q", "metrics": {"judge": {"status": "ok", "correctness": float("inf")}},
    }])
    response = client.get("/evaluation/summary")
    assert response.status_code == 200
    run = response.json()["latest_run"]
    assert run["retrieval"]["mrr"] is None
    assert run["per_question"][0]["metrics"]["judge"]["correctness"] is None


@pytest.mark.parametrize("details", [{}, {"baseline": "bad", "improved": [{"question_id": "q"}]}])
def test_partial_comparison_details_do_not_discard_comparison(api, details):
    client, directory = api
    (directory / "comparison_20260101.json").write_text(json.dumps({
        "run": {"question_count": 25}, "aggregates": {
            "baseline": {"retrieval": {"recall_at_5": 0.0}},
            "improved": {"retrieval": {"recall_at_5": 0.5}},
            "differences_improved_minus_baseline": {"recall_at_5": 0.5, "correctness_mean": None},
            "errors": ["partial execution"],
        }, "per_question": details,
        "corpus_state_check": {"mismatch": True, "warning": "Source set changed"},
    }), encoding="utf-8")
    comparison = client.get("/evaluation/summary").json()["latest_comparison"]
    assert comparison["baseline"]["retrieval"]["recall_at_5"] == 0.0
    assert comparison["differences_improved_minus_baseline"]["correctness_mean"] is None
    assert comparison["corpus_mismatch"] is True
    assert comparison["corpus_warning"] == "Source set changed"
    assert comparison["errors"] == ["partial execution"]
    assert comparison["per_question"]["baseline"] is None
    assert comparison["detail_notes"]


@pytest.mark.parametrize("payload", [[], {"run": []}, {"run": {}, "aggregates": []}])
def test_malformed_run_envelopes_are_ignored(api, payload):
    client, directory = api
    (directory / "run_20260101.json").write_text(json.dumps(payload), encoding="utf-8")
    data = client.get("/evaluation/summary").json()
    assert data["latest_run"] is None
    assert any("malformed" in note for note in data["notes"])


def test_malformed_aggregate_lists_and_flags_are_sanitized(api):
    client, directory = api
    write_run(directory, aggregates={"judge": {"available": False}, "corpus_drift": {"questions": [{}]}, "errors": [{}]})
    data = client.get("/evaluation/summary").json()["latest_run"]
    assert data["judge"]["available"] is None
    assert data["corpus_drift"]["questions"] is None
    assert data["errors"] is None


def test_benchmark_metadata_validation(api):
    client, directory = api
    (directory / "benchmark.json").write_text(json.dumps({
        "name": {}, "questions": [{"id": "q"}], "counts_by_category": {"factual": 1, "bad": "2", "negative": -1},
    }), encoding="utf-8")
    benchmark = client.get("/evaluation/summary").json()["benchmark"]
    assert benchmark["name"] is None
    assert benchmark["question_count"] == 1
    assert benchmark["counts_by_category"] == {"factual": 1, "bad": None, "negative": None}
