from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import server
from answer_fallback import AnswerResult
from query_router import evidence_is_sufficient
from rag_store import MultimodalRagStore
from reranker import rerank_and_select


DIMENSIONS = 768


def _vector(text: str, *, query: bool = False) -> list[float]:
    vector = [0.0] * DIMENSIONS
    if query or "irrelevant" in text.casefold():
        vector[0] = 1.0
    else:
        vector[1] = 1.0
    return vector


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    instance = MultimodalRagStore()
    instance._embed_text = lambda text, task_prefix: _vector(
        text,
        query="question answering" in task_prefix,
    )
    return instance


def test_pdf_content_is_chunked_with_page_metadata_and_persisted(store, make_text_pdf):
    first_page = (
        "Resume name: Shresth Goel. "
        + "Professional experience includes data systems and search. " * 220
        + "Final page-one detail: Northstar Fellowship."
    )
    second_page = "Education: Bachelor of Science in Computer Science."
    pdf = make_text_pdf([first_page, second_page])

    source = store.add_file_source(
        "resume.pdf",
        pdf,
        "application/pdf",
        notes="User-provided context is stored separately.",
    )

    assert source.metadata["pages_total"] == 2
    assert source.metadata["text_extraction_method"] == "pypdf"
    assert source.chunks >= 4
    assert any("Shresth Goel" in chunk.text for chunk in store.chunks)
    assert any("Northstar Fellowship" in chunk.text for chunk in store.chunks)
    assert any("Bachelor of Science" in chunk.text for chunk in store.chunks)
    page_chunks = [chunk for chunk in store.chunks if chunk.metadata.get("page_number")]
    assert {chunk.metadata["page_number"] for chunk in page_chunks} == {1, 2}
    assert all(chunk.metadata["evidence_type"] == "pdf_page_text" for chunk in page_chunks)
    assert any(chunk.metadata["evidence_type"] == "user_notes" for chunk in store.chunks)
    assert all("resume.pdf" not in chunk.text for chunk in page_chunks)

    restarted = MultimodalRagStore()
    restarted._embed_text = store._embed_text
    assert restarted._collection.count() == source.chunks
    assert {chunk.text for chunk in restarted.chunks} == {chunk.text for chunk in store.chunks}
    assert restarted.remove_source(source.id) is True
    assert restarted._collection.count() == 0


def test_exact_name_match_survives_vector_miss_and_low_reranker_score(store, make_text_pdf):
    store.add_text_source("Unrelated", "Irrelevant facts unrelated to any name.", "text")
    store.add_file_source(
        "resume.pdf",
        make_text_pdf(["Resume name: Shresth Goel. Education: Computer Science."]),
        "application/pdf",
    )

    result = store.retrieve_candidates("What is the full name Shresth Goel?", candidate_k=1)
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["modality"] == "pdf"
    assert candidate["exact_match"] is True
    assert candidate["lexical_score"] >= 0.5
    assert "Shresth Goel" in candidate["text"]
    assert candidate["metadata"]["page_number"] == 1

    class LowScoreReranker:
        available = True
        timeout = 1

        def score_candidates(self, query, candidates):
            return {
                "scores": {
                    item["id"]: {"relevance": 0.0, "reason": "low model score"}
                    for item in candidates
                },
                "errors": [],
            }

    outcome = rerank_and_select(LowScoreReranker(), "What is the full name Shresth Goel?", [candidate], 1)
    assert outcome["evidence"][0]["id"] == candidate["id"]
    assert outcome["evidence"][0]["relevance"] == 0.0
    assert evidence_is_sufficient(outcome["evidence"], threshold=0.15) is True


def test_ask_returns_grounded_pdf_citation_and_page_metadata(store, make_text_pdf, monkeypatch):
    source = store.add_file_source(
        "resume.pdf",
        make_text_pdf(["Resume name: Shresth Goel. Education: Computer Science."]),
        "application/pdf",
    )
    generation_calls = []

    class Router:
        timeout = 15

        def classify(self, question):
            return {
                "strategy": "STANDARD",
                "reason": "single fact",
                "subqueries": [],
                "fell_back": False,
                "error": "",
            }

    class Reranker:
        available = True
        timeout = 1

        def score_candidates(self, question, candidates):
            return {
                "scores": {
                    item["id"]: {"relevance": 0.0, "reason": "low model score"}
                    for item in candidates
                },
                "errors": [],
            }

    class Verifier:
        def verify(self, question, answer, evidence, citations=None):
            return {
                "unavailable": False,
                "reason": "",
                "grounded": True,
                "score": 1.0,
                "claims": [{"claim": answer, "supported": True, "evidence_ids": citations}],
                "unsupported_claims": [],
                "errors": [],
            }

    async def generate(question, payload, insufficient_evidence=False):
        generation_calls.append((question, payload, insufficient_evidence))
        return AnswerResult("The resume names Shresth Goel.")

    monkeypatch.setattr(server, "RAG_STORE", store)
    monkeypatch.setattr(server, "ROUTER", Router())
    monkeypatch.setattr(server, "RERANKER", Reranker())
    monkeypatch.setattr(server, "VERIFIER", Verifier())
    monkeypatch.setattr(server, "_generate_answer", generate)

    client = TestClient(server.app)
    response = client.post(
        "/ask",
        json={"question": "What is the full name Shresth Goel?", "top_k": 1},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "The resume names Shresth Goel."
    assert result["insufficient_evidence"] is False
    assert result["grounded"] is True
    assert len(result["matches"]) == 1
    match = result["matches"][0]
    assert match["source_id"] == source.id
    assert match["metadata"]["page_number"] == 1
    assert match["id"] == generation_calls[0][1]["matches"][0]["citation"]
    assert generation_calls[0][1]["matches"][0]["metadata"]["page_number"] == 1
    assert "Shresth Goel" in generation_calls[0][1]["matches"][0]["evidence"]
    assert "1 source records" in result["trace"][1]["detail"]
    assert f"{source.chunks} evidence chunks" in result["trace"][1]["detail"]
    assert result["space"]["sources"][0]["id"] == source.id
    assert len(client.get("/space").json()["sources"]) == 1
    health = client.get("/health").json()
    assert health["sources"] == 1
    assert health["chunks"] == source.chunks
    assert health["router_timeout_seconds"] >= 11


def test_scanned_pdf_uses_gemini_text_extraction(store, make_text_pdf):
    class Models:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="[[PAGE: 1]]\nScanned name: Shresth Goel.")

    store.client = SimpleNamespace(models=Models())
    source = store.add_file_source(
        "scanned.pdf",
        make_text_pdf([""]),
        "application/pdf",
    )

    assert source.metadata["text_extraction_method"] == "gemini"
    assert source.metadata["ocr_pages"] == 1
    assert store.chunks[0].metadata["page_number"] == 1
    assert store.chunks[0].text == "Scanned name: Shresth Goel."


def test_pdf_with_unreadable_scanned_content_fails_without_indexing_notes(store, make_text_pdf):
    class Models:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="")

    store.client = SimpleNamespace(models=Models())
    with pytest.raises(ValueError, match="PDF text extraction failed"):
        store.add_file_source(
            "unreadable.pdf",
            make_text_pdf([""]),
            "application/pdf",
            notes="These notes are not a substitute for unreadable PDF content.",
        )

    assert store._collection.count() == 0
    assert store.sources == []
    assert store.chunks == []


def test_url_ingestion_keeps_text_after_previous_12000_character_limit(store, monkeypatch):
    class Response:
        text = "<html><body>" + ("relevant page content " * 900) + "Unique ending fact: Blue lantern."

        @staticmethod
        def raise_for_status():
            return None

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url):
            return Response()

    monkeypatch.setattr(server, "RAG_STORE", store)
    monkeypatch.setattr(server, "_validate_fetch_url", lambda url: None)
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kwargs: Client())

    response = TestClient(server.app).post(
        "/sources/url",
        json={"url": "https://example.test/long", "title": "Long source"},
    )

    assert response.status_code == 200
    assert any("Blue lantern" in chunk.text for chunk in store.chunks)
    assert response.json()["source"]["chunks"] > 1
