"""Phase E.1: same pixels and questions across empty, misleading and accurate notes.

Chroma, decoding, persistence, filtering and packet serialization are real.
Only provider calls use deterministic substitutes; this is not a visual-quality test.
"""
import copy
import json

import pytest
from pydantic import ValidationError

import server
from answer_fallback import AnswerResult, _evidence_prompt
from image_understanding import GeminiImageUnderstanding, ImageExtraction, VisionUnavailable
from rag_store import MultimodalRagStore
from test_image_ingestion import EXTRACTION, image_api, image_store, image_bytes

QUESTION = "What is the attached image about and what does it is about?"
NOTES = ["", "This is a banana plantation with no machines.", "A control panel with two green buttons and a red switch."]
CASES = [
    (QUESTION, ["control panel", "green buttons", "red switch"], "A control panel with two green buttons and a red switch."),
    ("How many units does the visible chart show for Monday?", ["Monday: 42 units"], "The chart shows 42 units for Monday."),
    ("Which components are connected in the diagram?", ["Power supply", "motor", "switch"], "The power supply connects to the motor through the switch."),
    ("What voltage is written in the image?", ["Voltage: 12 V"], "The visible voltage is 12 V."),
    ("What does the small dial read?", ["7.5 A"], "The small dial reads 7.5 A."),
]


def test_same_image_and_questions_work_with_all_note_variants_after_restart(image_api, monkeypatch):
    store = image_api.store
    sources = []
    for notes in NOTES:
        response = image_api.client.post("/sources/file", files={"file": ("neutral.png", image_bytes(), "image/png")},
                                         data={"title": "Neutral source", "notes": notes})
        assert response.status_code == 200, response.text
        source = response.json()["source"]
        sources.append(source)
        assert source["metadata"]["visual_extraction"] == EXTRACTION
        assert source["metadata"]["uploader_notes"] == notes
        assert source["metadata"]["annotation_blended"] is False
    assert len({source["id"] for source in sources}) == 3  # Preserve the existing ID contract.
    assert len({source["metadata"]["image_sha256"] for source in sources}) == 1
    by_source = [[chunk.text for chunk in store.chunks if chunk.source_id == source["id"]] for source in sources]
    assert by_source[0] == by_source[1] == by_source[2]
    extraction_calls = [call for call in store.test_calls["vision"] if call["config"].response_json_schema["title"] == "ImageExtraction"]
    assert len(extraction_calls) == 3
    for call in extraction_calls:
        assert call["contents"][0].inline_data.data == image_bytes()
        assert all(note not in call["contents"][1] for note in NOTES if note)
        assert "Neutral source" not in call["contents"][1]

    fresh = MultimodalRagStore()
    fresh.client = store.client
    fresh.image_understanding = GeminiImageUnderstanding(store.client)
    fresh._embed_content_with_retry = store._embed_content_with_retry
    monkeypatch.setattr(server, "RAG_STORE", fresh)
    assert len(fresh.sources) == 3
    supplied = []
    async def generate(question, packet, insufficient_evidence=False):
        if insufficient_evidence:
            assert packet["matches"] == []
            return AnswerResult("The available evidence is insufficient to answer this question.")
        prompt, insufficient = _evidence_prompt(question, packet, insufficient_evidence)
        supplied.append(copy.deepcopy(packet))
        _, required, answer = next(case for case in CASES if case[0] == question)
        evidence_text = " ".join(item["evidence"] for item in json.loads(prompt)["evidence"])
        assert not insufficient
        assert all(token.casefold() in evidence_text.casefold() for token in required)
        assert NOTES[1] not in prompt, "Misleading notes must never become visual facts"
        return AnswerResult(answer)
    monkeypatch.setattr(server, "_generate_answer", generate)
    for source in sources:
        assert fresh.read_image(source["id"])[0] == image_bytes()
        for question, _, expected in CASES:
            response = image_api.client.post("/ask", json={"question": question, "source_ids": [source["id"]]})
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["answer"] == expected
            assert data["generation_evidence"] == supplied[-1]["matches"]
            assert {item["source_id"] for item in data["matches"]} == {source["id"]}
            assert all(item["metadata"]["image_source_id"] == source["id"] for item in data["generation_evidence"])
            assert {item["citation"] for item in data["generation_evidence"]} <= {chunk.id for chunk in fresh.chunks}
            assert any(item["status"] == "complete" for item in data["visual_analysis"]["results"])
            assert data["claims"][0]["evidence_ids"] == [item["citation"] for item in data["generation_evidence"]]
    before = len(store.test_calls["vision"])
    excluded = image_api.client.post("/ask", json={"question": QUESTION, "source_ids": []})
    assert excluded.status_code == 200
    assert excluded.json()["matches"] == excluded.json()["generation_evidence"] == []
    assert excluded.json()["insufficient_evidence"] is True
    assert len(store.test_calls["vision"]) == before
    assert all(fresh.remove_source(source["id"]) for source in sources)
    assert not list(fresh.image_assets.directory.iterdir())


@pytest.mark.parametrize("notes", NOTES, ids=["empty", "irrelevant", "accurate"])
def test_extraction_failure_never_falls_back_to_notes(image_api, notes):
    def fail(**kwargs):
        raise RuntimeError("provider unavailable")
    image_api.store.client.models.generate_content = fail
    response = image_api.client.post("/sources/file", files={"file": ("neutral.png", image_bytes(), "image/png")}, data={"notes": notes})
    assert response.status_code == 503
    assert "Image understanding" in response.json()["detail"]
    assert image_api.store._collection.count() == 0
    assert not image_api.store.image_assets.directory.exists()
    assert not image_api.store.test_calls["embeddings"]


def test_health_distinguishes_capable_image_pipeline_from_annotation_only_runtime(image_api):
    response = image_api.client.get("/health")
    assert response.status_code == 200
    assert response.json()["image_understanding"] == {
        "schema_version": 1, "independent_of_notes": True, "persists_originals": True, "vision_configured": True,
    }


def test_missing_original_returns_actionable_reupload_status(image_api):
    source = image_api.store.add_file_source("neutral.png", image_bytes(), "image/png")
    image_api.store.image_assets.path(source.metadata["image_asset"]).unlink()
    data = image_api.client.post("/ask", json={"question": QUESTION, "source_ids": [source.id]}).json()
    result = data["visual_analysis"]["results"][0]
    assert result["status"] == "unavailable"
    assert "Re-upload the original image" in result["reason"]
    assert "notes are optional" in result["reason"]


def test_empty_notes_image_combines_with_pdf_text_and_indexed_url(image_api, make_text_pdf, monkeypatch):
    store = image_api.store
    image = store.add_file_source("neutral.png", image_bytes(), "image/png", "")
    pdf = store.add_file_source("manual.pdf", make_text_pdf(["The ORION quota is 30 units per day."]), "application/pdf")
    text = store.add_text_source("Schedule", "Monday is the current ORION reporting day.")
    url = store.add_text_source("Indexed URL", "The ORION project uses this control panel.", "url")
    async def generate(question, packet, insufficient_evidence=False):
        assert {item["modality"] for item in packet["matches"]} == {"image", "pdf", "text", "url"}
        joined = " ".join(item["evidence"] for item in packet["matches"])
        assert "42 units" in joined and "30 units" in joined
        assert any(item.get("metadata", {}).get("page_number") == 1 for item in packet["matches"] if item["modality"] == "pdf")
        return AnswerResult("The output exceeds the quota by 12 units.")
    monkeypatch.setattr(server, "_generate_answer", generate)
    response = image_api.client.post("/ask", json={"question": "Compare ORION Monday output with the quota in the manual and the indexed schedule and project URL.",
                                                "source_ids": [image.id, pdf.id, text.id, url.id], "top_k": 12})
    assert response.status_code == 200, response.text
    assert "12 units" in response.json()["answer"]
    assert "external_generation_evidence" not in response.json()


def test_untitled_tables_and_charts_do_not_discard_readable_visual_evidence(image_store):
    extraction = copy.deepcopy(EXTRACTION)
    extraction["tables"][0].pop("title")
    extraction["charts"][0]["title"] = ""
    from types import SimpleNamespace
    image_store.client.models.generate_content = lambda **kwargs: SimpleNamespace(text=json.dumps(extraction))
    source = image_store.add_file_source("not-a-caption.png", image_bytes(), "image/png", "")
    stored = source.metadata["visual_extraction"]
    assert stored["tables"][0]["title"] == stored["charts"][0]["title"] == ""
    assert stored["tables"][0]["rows"] == [["Motor", "12 V"]]
    assert stored["charts"][0]["values"] == ["Monday: 42 units"]
    chunks = [chunk.text for chunk in image_store.chunks]
    assert any("Part | Voltage" in chunk for chunk in chunks)
    assert any("Monday: 42 units" in chunk for chunk in chunks)
    assert all("not-a-caption" not in chunk for chunk in chunks)


@pytest.mark.parametrize("invalid", [None, 42, {}, "x" * 2001], ids=["null", "number", "object", "oversized"])
def test_optional_captions_retain_type_and_length_validation(invalid):
    extraction = copy.deepcopy(EXTRACTION)
    extraction["tables"][0]["title"] = invalid
    with pytest.raises(ValidationError):
        ImageExtraction.model_validate_json(json.dumps(extraction), strict=True)
