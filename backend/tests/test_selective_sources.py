"""Selective retrieval uses real temporary Chroma storage, with no model calls."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import rag_store
import server
from answer_fallback import AnswerResult
from query_router import COMPLEX, MULTI_HOP, STANDARD
from rag_store import MultimodalRagStore


QUERY = "stellar reactor shielding"


@pytest.fixture
def selected_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    store = MultimodalRagStore(dimensions=8)
    # The unselected document is an exact vector AND lexical match. A post-top-K
    # filter would miss the selected document when candidate_k=1.
    store._embed_text = lambda text, task_prefix: (
        [1.0, 0.0] + [0.0] * 6 if text == QUERY
        else [0.8, 0.6] + [0.0] * 6
    )
    sources = [
        store.add_text_source("Alpha", "stellar research from alpha"),
        store.add_text_source("Beta", "reactor research from beta"),
        store.add_text_source("Excluded", QUERY),
    ]
    return store, sources


@pytest.mark.parametrize("selection", [[0], [0, 1]])
def test_vector_and_lexical_filter_before_ranking(selected_store, monkeypatch, selection):
    store, sources = selected_store
    ids = [sources[index].id for index in selection]
    query_calls, scored_texts = [], []
    collection_type = type(store._collection)
    original_query = collection_type.query
    original_features = rag_store._lexical_features

    def query(collection, **kwargs):
        query_calls.append(kwargs)
        return original_query(collection, **kwargs)

    def lexical_features(query, text):
        scored_texts.append(text)
        return original_features(query, text)

    monkeypatch.setattr(collection_type, "query", query)
    monkeypatch.setattr(rag_store, "_lexical_features", lexical_features)
    result = store.retrieve_candidates(QUERY, candidate_k=len(ids), source_ids=ids)
    assert {item["source_id"] for item in result["candidates"]} == set(ids)
    assert query_calls[0]["where"] == {"source_id": {"$in": ids}}
    assert scored_texts
    assert QUERY not in scored_texts, "Excluded text must never be lexically scored"


def test_empty_selection_skips_embedding_and_candidate_search(selected_store, monkeypatch):
    store, _ = selected_store

    def forbidden(*args, **kwargs):
        pytest.fail("Empty selection must not embed or search candidates")

    monkeypatch.setattr(store, "_embed_text", forbidden)
    monkeypatch.setattr(store, "_hybrid_candidates", forbidden)
    result = store.retrieve_candidates(QUERY, source_ids=[])
    assert result["candidates"] == []
    assert len(result["space"]["sources"]) == 3


def test_filter_failure_never_retries_unrestricted(selected_store, monkeypatch):
    store, sources = selected_store
    calls = []

    def broken_query(collection, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("filter unavailable")

    monkeypatch.setattr(type(store._collection), "query", broken_query)
    with pytest.raises(RuntimeError, match="ChromaDB query failed"):
        store.retrieve_candidates(QUERY, source_ids=[sources[0].id])
    assert len(calls) == 1
    assert calls[0]["where"] == {"source_id": {"$in": [sources[0].id]}}


@pytest.fixture
def api(selected_store, monkeypatch):
    store, sources = selected_store
    packets, verified, retrieval_calls = [], [], []
    original_retrieve = store.retrieve_candidates

    def retrieve(query, candidate_k, **kwargs):
        retrieval_calls.append((query, candidate_k, kwargs))
        return original_retrieve(query, candidate_k, **kwargs)

    async def generate(question, retrieval, insufficient_evidence=False):
        packets.append(retrieval)
        return AnswerResult("Insufficient evidence." if insufficient_evidence else "Grounded answer.", False, "")

    def verify(verifier, question, answer, evidence, citations=None):
        verified.append(evidence)
        return {"unavailable": True, "reason": "test", "grounded": None,
                "score": None, "claims": [], "unsupported_claims": [], "errors": []}

    monkeypatch.setattr(store, "retrieve_candidates", retrieve)
    monkeypatch.setattr(server, "RAG_STORE", store)
    monkeypatch.setattr(server, "ROUTER", SimpleNamespace(classify=lambda question: {
        "strategy": STANDARD, "reason": "test", "subqueries": [], "fell_back": False,
    }))
    monkeypatch.setattr(server, "RERANKER", SimpleNamespace(
        available=True, timeout=1.0, score_candidates=lambda query, candidates: {
            "scores": {item["id"]: {"relevance": 0.9, "reason": "test"} for item in candidates},
            "errors": [],
        },
    ))
    monkeypatch.setattr(server, "_generate_answer", generate)
    monkeypatch.setattr(server, "run_verification", verify)
    return SimpleNamespace(client=TestClient(server.app), store=store, sources=sources,
                           packets=packets, verified=verified, calls=retrieval_calls)


@pytest.mark.parametrize("body", [{}, {"source_ids": None}])
def test_ask_default_and_null_search_all_sources(api, body):
    response = api.client.post("/ask", json={"question": QUERY, **body})
    assert response.status_code == 200, response.text
    assert {item["source_id"] for item in response.json()["candidates"]} == {s.id for s in api.sources}
    assert api.calls[0][2] == {}, "Existing callers retain the original retrieval call"


@pytest.mark.parametrize("strategy", [STANDARD, COMPLEX, MULTI_HOP])
@pytest.mark.parametrize("selection", [[0], [0, 1], []])
def test_ask_filters_every_strategy_and_final_evidence(api, monkeypatch, strategy, selection):
    ids = [api.sources[index].id for index in selection]
    subqueries = [QUERY, "stellar research"] if strategy == MULTI_HOP else []
    monkeypatch.setattr(server.ROUTER, "classify", lambda question: {
        "strategy": strategy, "reason": "test", "subqueries": subqueries, "fell_back": False,
    })
    response = api.client.post("/ask", json={"question": QUERY, "source_ids": ids})
    assert response.status_code == 200, response.text
    data = response.json()
    assert {item["source_id"] for item in data["candidates"]} == set(ids)
    assert {item["source_id"] for item in data["matches"]} == set(ids)
    assert len(api.calls) == (2 if strategy == MULTI_HOP else 1)
    assert all(call[2] == {"source_ids": ids} for call in api.calls)
    expected_k = (server.ROUTER_MULTIHOP_CANDIDATE_K if strategy == MULTI_HOP else
                  server.ROUTER_COMPLEX_CANDIDATE_K if strategy == COMPLEX else server.RERANK_CANDIDATE_K)
    assert all(call[1] == expected_k for call in api.calls)
    assert len({item["id"] for item in data["candidates"]}) == len(data["candidates"])
    assert {item["citation"].split("::")[0] for item in api.packets[0]["matches"]} == set(ids)
    assert {item["source_id"] for item in api.verified[0]} == set(ids)
    assert data["insufficient_evidence"] is (not ids)
    assert "retrieval_latency" in data["latencies"]


@pytest.mark.parametrize("ids", [["unknown"], [""], ["unknown", "other"]])
def test_unknown_ids_are_rejected_before_retrieval(api, ids):
    response = api.client.post("/ask", json={"question": QUERY, "source_ids": ids})
    assert response.status_code == 400
    assert "Unknown source IDs" in response.json()["detail"]
    assert api.calls == []
    assert api.packets == []


@pytest.mark.parametrize("ids", ["source-id", [123], [None]])
def test_invalid_source_id_types_are_validation_errors(api, ids):
    response = api.client.post("/ask", json={"question": QUERY, "source_ids": ids})
    assert response.status_code == 422
    assert api.calls == []


def test_reranker_failure_preserves_source_boundary(api, monkeypatch):
    def fail(*args):
        raise RuntimeError("reranker unavailable")

    monkeypatch.setattr(server.RERANKER, "score_candidates", fail)
    selected = api.sources[0].id
    response = api.client.post("/ask", json={"question": QUERY, "source_ids": [selected]})
    assert response.status_code == 200, response.text
    assert response.json()["rerank_fallback"] is True
    assert {item["source_id"] for item in response.json()["matches"]} == {selected}
    assert {item["citation"].split("::")[0] for item in api.packets[0]["matches"]} == {selected}


def test_deleted_selection_stays_empty_and_persisted_chunks_are_removed(api):
    selected = api.sources[0].id
    assert api.client.delete(f"/sources/{selected}").status_code == 200
    assert api.store._collection.get(where={"source_id": selected})["ids"] == []
    assert all(chunk.source_id != selected for chunk in api.store.chunks)
    response = api.client.post("/ask", json={"question": QUERY, "source_ids": [selected]})
    assert response.status_code == 200, response.text
    assert response.json()["candidates"] == []
    assert response.json()["matches"] == []
    assert response.json()["insufficient_evidence"] is True
    assert api.packets[0]["matches"] == []
    fresh = MultimodalRagStore(dimensions=8)
    assert all(source.id != selected for source in fresh.sources)
    assert all(chunk.source_id != selected for chunk in fresh.chunks)


@pytest.mark.parametrize("strategy", [STANDARD, COMPLEX, MULTI_HOP])
def test_deletion_between_validation_and_retrieval_cannot_broaden_selection(api, monkeypatch, strategy):
    selected = api.sources[0].id

    def classify(question):
        api.store.remove_source(selected)
        return {"strategy": strategy, "reason": "test", "fell_back": False,
                "subqueries": [QUERY, "stellar research"] if strategy == MULTI_HOP else []}

    monkeypatch.setattr(server.ROUTER, "classify", classify)
    response = api.client.post("/ask", json={"question": QUERY, "source_ids": [selected]})
    assert response.status_code == 200, response.text
    assert response.json()["candidates"] == []
    assert api.packets[0]["matches"] == []
