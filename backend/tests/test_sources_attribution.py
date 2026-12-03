"""Phase C: real filtered Chroma retrieval, exact synthesis packet, genuine IDs.

Only model calls are deterministic substitutes; no live API quota is used.
"""
import json
from types import SimpleNamespace

import pytest

import server
from verifier import GeminiVerifier, run_verification
from test_selective_sources import api, selected_store, QUERY  # shared real-store fixtures


def ask(api, selection=(0, 1)):
    response = api.client.post("/ask", json={
        "question": QUERY, "source_ids": [api.sources[index].id for index in selection],
    })
    assert response.status_code == 200, response.text
    return response.json()


def test_multiple_sources_return_the_exact_generation_packet_once(api):
    data = ask(api)
    assert data["generation_evidence"] == api.packets[0]["matches"]
    assert len(api.calls) == 1, "Attribution must never repeat retrieval"
    assert len(api.packets) == 1
    assert len({match["source_id"] for match in data["matches"]}) == 2
    by_id = {match["id"]: match for match in data["matches"]}
    assert set(by_id) == {item["citation"] for item in data["generation_evidence"]}
    for item in data["generation_evidence"]:
        original = by_id[item["citation"]]
        assert item["source"] == original["title"]
        assert item["evidence"] == original["text"]
        assert item["similarity"] == original["similarity"]


def test_insufficient_retrieved_chunks_are_never_generation_evidence(api, monkeypatch):
    monkeypatch.setattr(server.RERANKER, "score_candidates", lambda query, candidates: {
        "scores": {item["id"]: {"relevance": 0, "reason": "Not relevant"} for item in candidates},
        "errors": [],
    })
    data = ask(api)
    assert data["matches"], "Weak retrieval remains inspectable"
    assert data["insufficient_evidence"] is True
    assert data["generation_evidence"] == api.packets[0]["matches"] == api.verified[0] == []
    assert "verification_unavailable" in data


def test_claim_links_are_validated_against_actual_generation_ids(api, monkeypatch):
    verifier = GeminiVerifier(client=SimpleNamespace())
    # Read the actual stored IDs without assuming their format.
    ids = [chunk.id for chunk in api.store.chunks if chunk.source_id in {s.id for s in api.sources[:2]}]
    monkeypatch.setattr(verifier, "_generate_with_timeout", lambda *args, **kwargs: json.dumps({
        "grounded": False, "score": 0.5,
        "claims": [
            {"claim": "Supported research", "supported": True, "evidence_ids": ids + ["invented-id"]},
            {"claim": "Unproven research", "supported": True, "evidence_ids": ["invented-id"]},
        ], "unsupported_claims": [],
    }))
    monkeypatch.setattr(server, "run_verification", run_verification)
    monkeypatch.setattr(server, "VERIFIER", verifier)
    data = ask(api)
    assert set(data["claims"][0]["evidence_ids"]) == {item["citation"] for item in data["generation_evidence"]}
    assert data["claims"][0]["supported"] is True
    assert data["claims"][1]["supported"] is False
    assert data["claims"][1]["evidence_ids"] == []
    assert data["unsupported_claims"] == ["Unproven research"]


def test_similarity_fallback_preserves_generation_and_no_fabricated_relevance(api, monkeypatch):
    monkeypatch.setattr(server.RERANKER, "available", False)
    data = ask(api)
    assert data["generation_evidence"] == api.packets[0]["matches"]
    assert data["rerank_fallback"] is True
    assert all(match["relevance"] is None and match["reason"] is None for match in data["matches"])


def test_empty_selection_has_no_evidence(api):
    data = ask(api, ())
    assert data["matches"] == data["generation_evidence"] == []
    assert data["insufficient_evidence"] is True


@pytest.mark.parametrize("metadata, expected", [({}, None), ({"page_number": 7}, {"page_number": 7}),
                                                    (None, None)])
def test_packet_preserves_pdf_page_and_handles_missing_metadata(metadata, expected):
    evidence = {"id": "chunk-7", "title": "PDF source", "modality": "pdf", "text": "Original passage",
                "similarity": 0.7, "metadata": metadata}
    item = server._evidence_payload([evidence])["matches"][0]
    assert item.get("metadata") == expected
    assert item["citation"] == "chunk-7"
    assert item["evidence"] == "Original passage"
