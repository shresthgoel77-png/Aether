"""Phase E: real image decoding, Chroma and filesystem; deterministic providers."""
import asyncio
import copy
import hashlib
import json
import threading
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

import image_understanding as vision
import rag_store as store_module
import server
from answer_fallback import AnswerResult, _evidence_prompt
from image_assets import ImageAssets
from image_understanding import GeminiImageUnderstanding, ImageExtraction, ImageObservation, VisionUnavailable
from rag_store import MultimodalRagStore


EXTRACTION = {
    "description": "A control panel with two green buttons and a red switch, connected to a motor.",
    "visible_text": ["ORION CONTROL", "Voltage: 12 V", "Output: 42 units"],
    "objects": ["Two green buttons", "One red switch"],
    "relationships": ["The red switch is right of the green buttons"],
    "diagrams": ["Power supply connects to the motor through the switch"],
    "charts": [{"title": "Output", "axes": ["Day", "Units"], "values": ["Monday: 42 units"], "trends": []}],
    "tables": [{"title": "Ratings", "columns": ["Part", "Voltage"], "rows": [["Motor", "12 V"]]}],
    "uncertainties": ["The serial number is unreadable"],
}
OBSERVATION = {"relevant": True, "observations": ["The small dial reads 7.5 A"], "uncertainties": []}


def image_bytes(format="PNG"):
    output = BytesIO()
    Image.new("RGB", (24, 16), "green").save(output, format=format)
    return output.getvalue()


@pytest.fixture
def image_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    store = MultimodalRagStore()
    calls = {"vision": [], "embeddings": []}

    def generate(**kwargs):
        calls["vision"].append(kwargs)
        schema = kwargs["config"].response_json_schema
        return SimpleNamespace(text=json.dumps(EXTRACTION if schema["title"] == "ImageExtraction" else OBSERVATION))

    store.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    store.image_understanding = GeminiImageUnderstanding(store.client)

    def embed(client, contents, **kwargs):
        calls["embeddings"].append(contents)
        return [1.0] + [0.0] * (store.dimensions - 1)

    store._embed_content_with_retry = embed
    store.test_calls = calls
    return store


@pytest.fixture
def image_api(image_store, monkeypatch):
    packets, verified = [], []
    monkeypatch.setattr(server, "RAG_STORE", image_store)
    monkeypatch.setattr(server.ROUTER, "classify", lambda question: {
        "strategy": "STANDARD", "reason": "one fact", "subqueries": [], "fell_back": False,
    })
    monkeypatch.setattr(server, "RERANKER", SimpleNamespace(available=True, timeout=1, score_candidates=lambda query, candidates: {
        "scores": {item["id"]: {"relevance": 0.8, "reason": "relevant"} for item in candidates}, "errors": [],
    }))

    async def generate(question, packet, insufficient_evidence=False):
        packets.append(copy.deepcopy(packet))
        text = " ".join(item["evidence"] for item in packet["matches"])
        return AnswerResult("The dial reads 7.5 A." if "7.5 A" in text else "Available image evidence: " + text[:200])

    def verify(verifier, question, answer, evidence, citations):
        verified.append(copy.deepcopy(evidence))
        return {"unavailable": False, "grounded": True, "score": 1.0, "reason": "",
                "claims": [{"claim": answer, "supported": bool(citations), "evidence_ids": citations}], "unsupported_claims": []}

    monkeypatch.setattr(server, "_generate_answer", generate)
    monkeypatch.setattr(server, "run_verification", verify)
    with TestClient(server.app) as client:
        yield SimpleNamespace(client=client, store=image_store, packets=packets, verified=verified)


@pytest.mark.parametrize("format,mime,name", [("PNG", "image/png", "test.png"),
                                                ("JPEG", "image/jpeg", "test.jpg"),
                                                ("JPEG", "image/jpeg", "test.jpeg"),
                                                ("WEBP", "image/webp", "test.webp")])
def test_supported_images_are_decoded_and_indexed(image_api, format, mime, name):
    response = image_api.client.post("/sources/file", files={"file": (name, image_bytes(format), mime)})
    assert response.status_code == 200, response.text
    source = response.json()["source"]
    assert source["modality"] == "image"
    assert source["metadata"]["width"] == 24
    assert source["metadata"]["height"] == 16
    assert source["chunks"] >= 8
    stored = image_api.client.get(source["metadata"]["image_url"])
    assert stored.content == image_bytes(format)
    assert stored.headers["content-type"] == mime
    assert stored.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("name,data,mime", [
    ("x.gif", image_bytes("GIF"), "image/gif"),
    ("x.svg", b'<svg xmlns="http://www.w3.org/2000/svg"></svg>', "image/svg+xml"),
    ("x.bmp", image_bytes("BMP"), "image/bmp"),
    ("x.png", b"not an image", "image/png"),
    ("x.jpg", image_bytes(), "image/jpeg"),
    ("x.bin", image_bytes(), "application/octet-stream"),
    ("x.webp", b"RIFF\x00\x00\x00\x00WEBPbroken", "image/webp"),
    ("x.jpg", image_bytes("JPEG")[:50], "image/jpeg"),
    ("x.png", image_bytes()[:-20], "image/png"),
    ("x.png", b"", "image/png"),
], ids=["gif", "svg", "bmp", "fake-png", "mime-mismatch", "undeclared-png", "broken-webp", "truncated-jpeg", "truncated-png", "empty"])
def test_invalid_images_fail_before_provider_or_disk_writes(image_api, name, data, mime):
    response = image_api.client.post("/sources/file", files={"file": (name, data, mime)})
    assert response.status_code == 400
    assert image_api.store.test_calls == {"vision": [], "embeddings": []}
    assert not image_api.store.sources
    assert not image_api.store.image_assets.directory.exists()


def test_oversized_and_missing_uploads(image_api):
    response = image_api.client.post("/sources/file", files={"file": ("huge.png", b"x" * (vision.IMAGE_MAX_BYTES + 1), "image/png")})
    assert response.status_code == 413
    assert "8 MiB" in response.json()["detail"]
    assert image_api.client.post("/sources/file", data={"title": "Missing file"}).status_code == 422
    assert not image_api.store.test_calls["vision"]


def test_pixel_limit_and_animated_webp_rejected(monkeypatch):
    monkeypatch.setattr(vision, "IMAGE_MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="20 million"):
        vision.validate_image(image_bytes(), "image/png")
    monkeypatch.setattr(vision, "IMAGE_MAX_PIXELS", 20_000_000)
    output = BytesIO()
    Image.new("RGB", (4, 4), "green").save(output, format="WEBP", save_all=True,
                                         append_images=[Image.new("RGB", (4, 4), "red")], duration=100, loop=0)
    with pytest.raises(ValueError, match="Animated"):
        vision.validate_image(output.getvalue(), "image/webp")


@pytest.mark.parametrize("mutate", [
    lambda value: value.pop("description"),
    lambda value: value.update(description="  "),
    lambda value: value.update(visible_text="not an array"),
    lambda value: value.update(objects=[42]),
    lambda value: value.update(unexpected="extra"),
    lambda value: value["tables"][0].update(rows=[["wrong width"]]),
    lambda value: value.update(charts=[{"title": "Incomplete"}]),
    lambda value: value.update(objects=["object"] * 41),
])
def test_visual_schema_rejects_malformed_structured_output(mutate):
    value = copy.deepcopy(EXTRACTION)
    mutate(value)
    with pytest.raises(ValidationError):
        ImageExtraction.model_validate_json(json.dumps(value), strict=True)


@pytest.mark.parametrize("output", ["not JSON", "{}", "x" * 48001], ids=["invalid-json", "missing-fields", "oversized-output"])
def test_invalid_provider_response_aborts_ingestion(image_store, output):
    image_store.client.models.generate_content = lambda **kwargs: SimpleNamespace(text=output)
    with pytest.raises(VisionUnavailable, match="invalid visual evidence"):
        image_store.add_file_source("x.png", image_bytes(), "image/png")
    assert not image_store.sources
    assert not image_store.image_assets.directory.exists()


def test_hybrid_embeddings_and_notes_never_become_visual_evidence(image_store):
    data = image_bytes()
    source = image_store.add_file_source("SECRET_FILENAME.png", data, "image/png", "UNTRUSTED_UPLOADER_NOTES")
    calls = image_store.test_calls
    native = [item for item in calls["embeddings"] if not isinstance(item[0], str)]
    textual = [item[0] for item in calls["embeddings"] if isinstance(item[0], str)]
    assert len(native) == 1
    assert native[0][0].inline_data.data == data
    assert native[0][0].inline_data.mime_type == "image/png"
    assert len(textual) == source.chunks - 1
    assert any("Voltage: 12 V" in text for text in textual)
    assert any("Monday: 42 units" in text for text in textual)
    assert any("Part | Voltage" in text for text in textual)
    for call in calls["vision"]:
        assert all("SECRET_FILENAME" not in str(part) and "UNTRUSTED_UPLOADER_NOTES" not in str(part)
                   for part in call["contents"])
        assert call["config"].http_options.retry_options.attempts == 1
        assert call["config"].response_mime_type == "application/json"
    assert all("SECRET_FILENAME" not in chunk.text and "UNTRUSTED_UPLOADER_NOTES" not in chunk.text for chunk in image_store.chunks)
    assert source.metadata["uploader_notes"] == "UNTRUSTED_UPLOADER_NOTES"
    assert source.metadata["annotation_blended"] is False
    assert all(chunk.metadata["image_source_id"] == source.id for chunk in image_store.chunks)
    assert {chunk.metadata["evidence_type"] for chunk in image_store.chunks} >= {"image_native", "image_ocr", "image_table", "image_chart"}
    assert all(chunk.metadata["image_sha256"] == hashlib.sha256(data).hexdigest() for chunk in image_store.chunks)


def test_duplicate_replacement_restart_and_deletion_keep_references(image_store):
    data = image_bytes()
    first = image_store.add_file_source("x.png", data, "image/png", "notes")
    original_ids = {chunk.id for chunk in image_store.chunks}
    second = image_store.add_file_source("x.png", data, "image/png", "notes")
    assert second.id == first.id
    assert second.created_at == first.created_at
    assert len(image_store.sources) == 1
    assert {chunk.id for chunk in image_store.chunks} == original_ids
    assert len(list(image_store.image_assets.directory.iterdir())) == 1
    # Changing extraction does not strand old chunks or change source identity.
    reduced = {**EXTRACTION, "visible_text": [], "objects": [], "relationships": [], "charts": [], "tables": [], "diagrams": [], "uncertainties": []}
    image_store.client.models.generate_content = lambda **kwargs: SimpleNamespace(text=json.dumps(reduced))
    updated = image_store.add_file_source("x.png", data, "image/png", "notes")
    assert updated.id == first.id and updated.chunks == 2
    restarted = MultimodalRagStore()
    assert restarted.chroma_error is None
    assert restarted.sources[0].metadata == updated.metadata
    assert restarted._collection.count() == 2
    assert restarted.read_image(updated.id) == (data, "image/png")
    assert restarted.remove_source(updated.id)
    assert restarted._collection.count() == 0
    assert not list(restarted.image_assets.directory.iterdir())
    assert not restarted.remove_source(updated.id)
    assert not MultimodalRagStore().sources


def test_failed_embedding_keeps_existing_index_and_asset(image_store):
    source = image_store.add_file_source("x.png", image_bytes(), "image/png")
    before = {chunk.id: chunk.text for chunk in image_store.chunks}
    def fail(*args, **kwargs):
        raise TimeoutError("embedding deadline")
    image_store._embed_text = fail
    with pytest.raises(TimeoutError):
        image_store.add_file_source("x.png", image_bytes(), "image/png")
    assert {chunk.id: chunk.text for chunk in image_store.chunks} == before
    assert image_store.read_image(source.id)[0] == image_bytes()
    assert len(list(image_store.image_assets.directory.iterdir())) == 1


@pytest.mark.parametrize("existing", [False, True])
def test_failed_chroma_write_rolls_back_disk_and_index(image_store, monkeypatch, existing):
    if existing:
        image_store.add_file_source("x.png", image_bytes(), "image/png")
    before = {chunk.id: chunk.text for chunk in image_store.chunks}
    original = type(image_store._collection).add
    failed = False
    def fail_once(collection, *args, **kwargs):
        nonlocal failed
        if collection is image_store._collection and not failed:
            failed = True
            raise RuntimeError("simulated Chroma failure")
        return original(collection, *args, **kwargs)
    monkeypatch.setattr(type(image_store._collection), "add", fail_once)
    with pytest.raises(RuntimeError, match="failed to store"):
        image_store.add_file_source("x.png", image_bytes(), "image/png")
    assert {chunk.id: chunk.text for chunk in image_store.chunks} == before
    assert image_store._collection.count() == len(before)
    assert len(list(image_store.image_assets.directory.iterdir())) == int(existing)


def test_interrupted_ingestion_recovers_and_cleans_only_managed_orphans(image_store):
    source = image_store.add_file_source("x.png", image_bytes(), "image/png")
    assets = image_store.image_assets
    backup = assets._backup(image_store._collection, source.id)
    journal = {"operation": "ingest", "source_id": source.id, "asset": source.metadata["image_asset"],
               "had_asset": True, "previous": backup}
    assets._write(assets._journal(source.id), json.dumps(journal).encode())
    image_store._collection.delete(where={"source_id": source.id})
    orphan = assets.directory / ("f" * 16 + ".png")
    orphan.write_bytes(image_bytes())
    unrelated = assets.directory / "user-file.txt"
    unrelated.write_text("preserve")
    restarted = MultimodalRagStore()
    assert restarted.chroma_error is None
    assert restarted._collection.count() == source.chunks
    assert restarted.read_image(source.id)[0] == image_bytes()
    assert not orphan.exists()
    assert unrelated.read_text() == "preserve"
    assert not assets._journal(source.id).exists()


def test_interrupted_deletion_completes_on_restart(image_store):
    source = image_store.add_file_source("x.png", image_bytes(), "image/png")
    assets = image_store.image_assets
    journal = {"operation": "delete", "source_id": source.id, "asset": source.metadata["image_asset"],
               "previous": assets._backup(image_store._collection, source.id)}
    assets._write(assets._journal(source.id), json.dumps(journal).encode())
    restarted = MultimodalRagStore()
    assert not restarted.sources
    assert not list(assets.directory.iterdir())


def test_provider_deadline_ignores_late_output_and_leaves_no_assets(image_store, monkeypatch):
    release = threading.Event()
    def slow(**kwargs):
        release.wait(2)
        return SimpleNamespace(text=json.dumps(EXTRACTION))
    monkeypatch.setattr(vision, "VISION_EXTRACTION_TIMEOUT", 0.03)
    image_store.client.models.generate_content = slow
    start = time.monotonic()
    try:
        with pytest.raises(VisionUnavailable, match="timed out"):
            image_store.add_file_source("x.png", image_bytes(), "image/png")
        assert time.monotonic() - start < 0.8
    finally:
        release.set()
    assert not image_store.sources
    assert image_store._collection.count() == 0
    assert not image_store.image_assets.directory.exists()


def test_direct_question_receives_visual_details_with_real_chunk_ids(image_api):
    source = image_api.store.add_file_source("x.png", image_bytes(), "image/png")
    response = image_api.client.post("/ask", json={"question": "What does the small dial read?", "source_ids": [source.id]})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["answer"] == "The dial reads 7.5 A."
    assert data["generation_evidence"] == image_api.packets[0]["matches"]
    original = {item["id"]: item for item in data["matches"]}
    assert any("7.5 A" in item["evidence"] for item in data["generation_evidence"])
    assert all("7.5 A" not in item["text"] for item in data["matches"])
    assert all(item["citation"] in original for item in data["generation_evidence"])
    assert set(data["claims"][0]["evidence_ids"]) == set(original)
    assert any("7.5 A" in item["text"] for item in image_api.verified[0])
    assert all("7.5 A" not in chunk.text for chunk in image_api.store.chunks), "Question observations must not mutate the index"
    assert data["visual_analysis"]["observations_independently_verified"] is False
    assert "visual_analysis_latency" in data["latencies"]
    prompt, insufficient = _evidence_prompt("dial?", image_api.packets[0], False)
    assert not insufficient and "7.5 A" in prompt
    assert all(item["modality"] == "image" for item in json.loads(prompt)["evidence"])


def test_source_selection_filters_images_and_blocks_query_vision_for_excluded_sources(image_api):
    first = image_api.store.add_file_source("one.png", image_bytes(), "image/png")
    second = image_api.store.add_file_source("two.png", image_bytes(), "image/png")
    document = image_api.store.add_text_source("Manual", "Voltage: 12 V manual and control information")
    for selected in ([first.id], [document.id], []):
        image_api.store.test_calls["vision"].clear()
        response = image_api.client.post("/ask", json={"question": "Voltage control information?", "source_ids": selected}).json()
        assert all(item["source_id"] in selected for item in response["matches"])
        assert not any(item["source_id"] == second.id for item in response["matches"])
        assert len(image_api.store.test_calls["vision"]) == int(first.id in selected)
    assert image_api.client.post("/ask", json={"question": "Voltage?", "source_ids": ["unknown"]}).status_code == 400


def test_image_document_and_web_packets_remain_separate(image_api, monkeypatch):
    source = image_api.store.add_file_source("x.png", image_bytes(), "image/png")
    document = image_api.store.add_text_source("Manual", "ORION CONTROL voltage is specified by the manual.")
    monkeypatch.setattr(server, "evidence_is_sufficient", lambda *args: False)
    image_api.store.image_understanding.observe = lambda *args: ImageObservation(relevant=False, observations=[], uncertainties=[])
    web = {"citation": "W1", "source": "External reference", "url": "https://example.com/reference", "evidence": "Supplementary external context."}
    async def search(*args, **kwargs):
        assert kwargs == {"enabled": True, "indexed_sufficient": False}
        return {"web_search": {"enabled": True, "provider": "tavily", "status": "executed", "reason": "test"},
                "external_results": [], "external_generation_evidence": [web]}
    monkeypatch.setattr(server, "retrieve_web_evidence", search)
    data = image_api.client.post("/ask", json={"question": "Compare ORION CONTROL and external context", "source_ids": [source.id, document.id], "web_search": True}).json()
    assert {item["modality"] for item in data["generation_evidence"]} == {"image", "text"}
    assert data["generation_evidence"] == image_api.packets[0]["matches"]
    assert data["external_generation_evidence"] == image_api.packets[0]["external_evidence"] == [web]
    assert data["verification_scope"] == "indexed_only"
    assert all(item["id"] != "W1" for item in image_api.verified[0])
    assert data["indexed_insufficient_evidence"] is True and not data["insufficient_evidence"]


def test_query_vision_failure_keeps_extracted_text_and_unavailability_explicit(image_api):
    source = image_api.store.add_file_source("x.png", image_bytes(), "image/png")
    image_api.store.client.models.generate_content = lambda **kwargs: (_ for _ in ()).throw(TimeoutError("SECRET provider error"))
    data = image_api.client.post("/ask", json={"question": "What is the voltage?", "source_ids": [source.id]}).json()
    assert data["generation_evidence"]
    assert all(item["status"] == "unavailable" for item in data["visual_analysis"]["results"])
    assert "SECRET" not in json.dumps(data)
    assert any("12 V" in item["evidence"] for item in data["generation_evidence"])


def test_query_vision_is_bounded_and_does_not_trust_forged_candidates(image_store):
    for index in range(4):
        image_store.add_file_source(f"{index}.png", image_bytes(), "image/png")
    evidence = image_store.retrieve_candidates("Voltage?", 100)["candidates"]
    image_store.test_calls["vision"].clear()
    _, result = image_store.analyze_images("What is the dial reading?", evidence)
    assert len(image_store.test_calls["vision"]) == vision.QUERY_IMAGE_LIMIT
    assert len([row for row in result["results"] if row["status"] == "skipped"]) == 2
    fake = [{**evidence[0], "id": "forged-chunk"}]
    image_store.test_calls["vision"].clear()
    _, result = image_store.analyze_images("dial?", fake)
    assert result["results"][0]["status"] == "unavailable"
    assert not image_store.test_calls["vision"]


def test_original_image_integrity_missing_files_and_deletion_endpoint(image_api):
    source = image_api.store.add_file_source("x.png", image_bytes(), "image/png")
    path = image_api.store.image_assets.path(source.metadata["image_asset"])
    path.write_bytes(b"tampered")
    assert image_api.client.get(source.metadata["image_url"]).status_code == 404
    data = image_api.client.post("/ask", json={"question": "Voltage?", "source_ids": [source.id]}).json()
    assert data["visual_analysis"]["results"][0]["status"] == "unavailable"
    assert image_api.client.delete(f"/sources/{source.id}").status_code == 200
    assert not path.exists()
    assert image_api.client.get(source.metadata["image_url"]).status_code == 404
    with pytest.raises(ValueError, match="reference"):
        image_api.store.image_assets.path("../private.png")


def test_adk_tool_receives_exact_image_generation_packet(image_api, monkeypatch):
    source = image_api.store.add_file_source("x.png", image_bytes(), "image/png")
    image_api.client.post("/ask", json={"question": "dial?", "source_ids": [source.id]})
    packet = image_api.packets[0]
    captured = []
    def agent(tool):
        captured.append(tool("dial?"))
        return SimpleNamespace(instruction="")
    class Runner:
        def __init__(self, **kwargs):
            pass
        async def run_async(self, **kwargs):
            yield SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text="The dial reads 7.5 A.")]))
    async def session(**kwargs):
        return SimpleNamespace(id="test-session")
    monkeypatch.setattr(server, "ADK_AVAILABLE", True)
    monkeypatch.setattr(server, "build_agent", agent)
    monkeypatch.setattr(server, "Runner", Runner)
    monkeypatch.setattr(server, "session_service", SimpleNamespace(create_session=session))
    answer = asyncio.run(server._run_adk_agent("dial?", packet))
    assert "7.5 A" in answer
    assert captured == [packet]
    assert any("7.5 A" in item["evidence"] for item in captured[0]["matches"])


def test_provider_grammar_is_small_but_local_bounds_remain_strict():
    serialized = json.dumps(vision._provider_schema(ImageExtraction))
    assert "maxItems" not in serialized and "maxLength" not in serialized
    assert '"required"' in serialized and "VisualTable" in serialized
    invalid = {**EXTRACTION, "visible_text": ["a"] * 101}
    with pytest.raises(ValidationError):
        ImageExtraction.model_validate_json(json.dumps(invalid), strict=True)


def test_provider_quota_failure_is_sanitized_and_ingestion_is_retryable(image_api):
    class QuotaError(Exception):
        code = 429
    def fail(**kwargs):
        raise QuotaError("SECRET_PROVIDER_DETAIL")
    image_api.store.client.models.generate_content = fail
    response = image_api.client.post("/sources/file", files={"file": ("x.png", image_bytes(), "image/png")})
    assert response.status_code == 503
    assert "quota" in response.json()["detail"]
    assert "SECRET" not in response.text
    assert not image_api.store.sources
    assert not image_api.store.image_assets.directory.exists()


def test_vision_busy_workers_are_bounded_and_missing_credentials_are_explicit():
    release = threading.Event()
    started = threading.Barrier(3)
    def blocked(**kwargs):
        started.wait(timeout=2)
        release.wait(timeout=2)
        return SimpleNamespace(text=json.dumps(EXTRACTION))
    service = GeminiImageUnderstanding(SimpleNamespace(models=SimpleNamespace(generate_content=blocked)))
    def invoke():
        with pytest.raises(VisionUnavailable, match="timed out"):
            service._generate(image_bytes(), "image/png", "extract", ImageExtraction, 0.05)
    workers = [threading.Thread(target=invoke) for _ in range(2)]
    try:
        for worker in workers:
            worker.start()
        started.wait(timeout=2)
        with pytest.raises(VisionUnavailable, match="busy"):
            service.extract(image_bytes(), "image/png")
    finally:
        for worker in workers:
            worker.join(timeout=1)
        release.set()
        # Wait for both late provider results to release their slots before the next test.
        acquired = 0
        try:
            for _ in range(2):
                assert vision._SLOTS.acquire(timeout=1)
                acquired += 1
        finally:
            for _ in range(acquired):
                vision._SLOTS.release()
    with pytest.raises(VisionUnavailable, match="GOOGLE_API_KEY"):
        GeminiImageUnderstanding(None).extract(image_bytes(), "image/png")


def test_query_vision_byte_budget_and_expired_deadline_are_enforced(image_store, monkeypatch):
    for index in range(2):
        image_store.add_file_source(f"{index}.png", image_bytes(), "image/png")
    evidence = image_store.retrieve_candidates("Voltage?", 100)["candidates"]
    monkeypatch.setattr(store_module, "QUERY_IMAGE_BYTE_LIMIT", len(image_bytes()))
    image_store.test_calls["vision"].clear()
    _, analysis = image_store.analyze_images("Voltage?", evidence)
    assert len(image_store.test_calls["vision"]) == 1
    assert any("byte limit" in row["reason"] for row in analysis["results"])
    monkeypatch.setattr(store_module, "VISION_QUERY_TIMEOUT", 0)
    image_store.test_calls["vision"].clear()
    _, analysis = image_store.analyze_images("Voltage?", evidence)
    assert not image_store.test_calls["vision"]
    assert all(row["status"] == "skipped" for row in analysis["results"])


def test_failed_asset_write_restores_previous_records_without_orphans(image_store, monkeypatch):
    first = image_store.add_file_source("x.png", image_bytes(), "image/png")
    original = image_store.image_assets._write
    def fail(path, data):
        if path.suffix == ".png":
            raise OSError("disk full")
        return original(path, data)
    monkeypatch.setattr(image_store.image_assets, "_write", fail)
    with pytest.raises(OSError, match="disk full"):
        image_store.add_file_source("x.png", image_bytes(), "image/png")
    assert image_store._collection.count() == first.chunks
    assert image_store.read_image(first.id)[0] == image_bytes()
    assert len(list(image_store.image_assets.directory.iterdir())) == 1


def test_failed_asset_deletion_restores_index_for_retry(image_store, monkeypatch):
    source = image_store.add_file_source("x.png", image_bytes(), "image/png")
    asset = image_store.image_assets.path(source.metadata["image_asset"])
    original = Path.unlink
    def fail(path, *args, **kwargs):
        if path == asset:
            raise OSError("file is locked")
        return original(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail)
        with pytest.raises(OSError, match="locked"):
            image_store.remove_source(source.id)
    assert image_store._collection.count() == source.chunks
    assert image_store.read_image(source.id)[0] == image_bytes()
    assert image_store.remove_source(source.id)
    assert not list(image_store.image_assets.directory.iterdir())


def test_unavailable_rollback_fails_closed_and_recovers_on_restart(image_store, monkeypatch):
    source = image_store.add_file_source("x.png", image_bytes(), "image/png")
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise RuntimeError("storage unavailable")
        patch.setattr(type(image_store._collection), "add", fail)
        with pytest.raises(RuntimeError):
            image_store.add_file_source("x.png", image_bytes(), "image/png")
        with pytest.raises(RuntimeError, match="recovery is pending"):
            image_store.retrieve_candidates("Voltage?")
        assert image_store.image_assets._journal(source.id).exists()
    restarted = MultimodalRagStore()
    assert restarted.chroma_error is None
    assert restarted._collection.count() == source.chunks
    assert restarted.read_image(source.id)[0] == image_bytes()
    assert not restarted.image_assets._journal(source.id).exists()


def test_legacy_images_upgrade_without_changing_source_identity(image_api):
    store = image_api.store
    data, title, notes = image_bytes(), "legacy.png", "Legacy uploader notes"
    source_id = store._source_id_for_file(title, data, "image/png", notes, "image")
    legacy = store._ingest_chunks(source_id, title, "image", notes, [notes],
                                 [{"mime_type": "image/png"}], {"annotation_blended": True}, False,
                                 [[1.0] + [0.0] * 767])
    result = image_api.client.post("/ask", json={"question": "What did the uploader say?", "source_ids": [legacy.id]}).json()
    assert result["generation_evidence"][0]["evidence"].startswith("Legacy uploader image annotation")
    assert result["visual_analysis"]["results"][0]["status"] == "unavailable"
    upgraded = store.add_file_source(title, data, "image/png", notes)
    assert upgraded.id == legacy.id and upgraded.created_at == legacy.created_at
    assert upgraded.metadata["visual_evidence_version"] == 1
    assert all(notes not in chunk.text for chunk in store.chunks)
    assert store.read_image(upgraded.id)[0] == data


def test_image_ingestion_uses_one_shared_processing_deadline(image_store):
    clock = [0.0]
    image_store._clock = lambda: clock[0]
    deadlines = []
    def slow(client, contents, **kwargs):
        deadlines.append(kwargs["deadline"])
        clock[0] += 61
        return [1.0] + [0.0] * 767
    image_store._embed_content_with_retry = slow
    with pytest.raises(TimeoutError, match="120-second"):
        image_store.add_file_source("x.png", image_bytes(), "image/png")
    assert deadlines == [120.0, 120.0]
    assert not image_store.sources
    assert not image_store.image_assets.directory.exists()


def test_webp_uses_supported_native_input_and_keeps_the_original(image_store):
    original = image_bytes("WEBP")
    source = image_store.add_file_source("webp.webp", original, "image/webp")
    native = next(item[0] for item in image_store.test_calls["embeddings"] if not isinstance(item[0], str))
    assert native.inline_data.mime_type == "image/png"
    with Image.open(BytesIO(native.inline_data.data)) as converted, Image.open(BytesIO(original)) as uploaded:
        assert converted.size == uploaded.size
        assert converted.convert("RGB").tobytes() == uploaded.convert("RGB").tobytes()
    assert source.metadata["mime_type"] == "image/webp"
    assert source.metadata["embedding_mime_type"] == "image/png"
    assert image_store.read_image(source.id) == (original, "image/webp")
    assert image_store.test_calls["vision"][0]["contents"][0].inline_data.data == original


def test_large_webp_native_representation_is_bounded(monkeypatch):
    # Exercise JPEG fallback with a small test budget; the real budget is 12 MiB.
    output = BytesIO()
    Image.effect_noise((160, 160), 100).convert("RGB").save(output, format="WEBP", lossless=True)
    monkeypatch.setattr(vision, "QUERY_IMAGE_BYTE_LIMIT", 15_000)
    encoded, mime = vision.native_embedding_image(output.getvalue(), "image/webp")
    assert mime == "image/jpeg" and len(encoded) <= 15_000
    with Image.open(BytesIO(encoded)) as decoded:
        assert decoded.size == (160, 160)
