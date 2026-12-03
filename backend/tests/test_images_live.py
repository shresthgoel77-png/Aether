"""Explicit opt-in real-provider acceptance. Never runs in the offline suite."""
import importlib
import os
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

import server
from rag_store import MultimodalRagStore


@pytest.mark.skipif(os.getenv("AETHER_LIVE_IMAGE_TESTS") != "1" or not os.getenv("GOOGLE_API_KEY"),
                    reason="Live image acceptance requires AETHER_LIVE_IMAGE_TESTS=1 and GOOGLE_API_KEY")
def test_live_image_upload_persistence_retrieval_and_answer(tmp_path, monkeypatch):
    """Uses real vision, native/text embeddings, routing, reranking, synthesis and verification."""
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "live-chroma"))
    store = MultimodalRagStore()
    extract = store.image_understanding.extract
    def diagnosed_extract(*args, **kwargs):
        try:
            return extract(*args, **kwargs)
        except Exception as error:
            cause = error.__cause__ or error
            if isinstance(cause, ValidationError):
                detail = str([{"location": item["loc"], "type": item["type"]} for item in cause.errors()])
            else:
                detail = f"{type(cause).__name__}: {cause}"
            for key in ("GOOGLE_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY"):
                secret = os.getenv(key)
                if secret:
                    detail = detail.replace(secret, "[redacted]")
            print("Live image extraction diagnostic:", detail[:1400])
            raise
    monkeypatch.setattr(store.image_understanding, "extract", diagnosed_extract)
    monkeypatch.setattr(server, "RAG_STORE", store)
    monkeypatch.setattr(importlib.import_module("agentic_rag_agent.agent"), "RAG_STORE", store)
    image = Image.new("RGB", (720, 440), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=36)
    draw.text((30, 25), "ORION OUTPUT (units)", fill="black", font=font)
    draw.rectangle((30, 130, 450, 210), fill="#2450cf")
    draw.text((30, 85), "ALPHA: 42", fill="black", font=font)
    draw.rectangle((30, 300, 210, 380), fill="#cf4024")
    draw.text((30, 250), "BETA: 18", fill="black", font=font)
    output = BytesIO()
    image.save(output, format="PNG")
    with TestClient(server.app) as client:
        response = client.post("/sources/file", files={"file": ("acceptance.png", output.getvalue(), "image/png")})
        assert response.status_code == 200, response.text
        source = response.json()["source"]
        assert "42" in str(source["metadata"]["visual_extraction"])
        assert client.get(source["metadata"]["image_url"]).content == output.getvalue()
        restarted = MultimodalRagStore()
        assert restarted.read_image(source["id"])[0] == output.getvalue()
        monkeypatch.setattr(server, "RAG_STORE", restarted)
        monkeypatch.setattr(importlib.import_module("agentic_rag_agent.agent"), "RAG_STORE", restarted)
        answer = client.post("/ask", json={"question": "In the uploaded ORION image, what is ALPHA's output value in units?",
                                          "source_ids": [source["id"]]})
        assert answer.status_code == 200, answer.text
        data = answer.json()
        assert "42" in data["answer"], data["answer"]
        assert data["generation_evidence"]
        assert {item["source_id"] for item in data["matches"]} == {source["id"]}
        assert any(item["status"] == "complete" for item in data["visual_analysis"]["results"])
        manual = client.post("/sources/text", json={"title": "ORION production manual",
                                                  "text": "The ORION daily production quota for ALPHA is 30 units."})
        assert manual.status_code == 200, manual.text
        manual_id = manual.json()["source"]["id"]
        combined = client.post("/ask", json={
            "question": "Using the ORION image and the production manual, how many units above the daily quota is ALPHA's output?",
            "source_ids": [source["id"], manual_id],
        })
        assert combined.status_code == 200, combined.text
        combined_data = combined.json()
        assert "12" in combined_data["answer"], combined_data["answer"]
        assert {item["modality"] for item in combined_data["generation_evidence"]} == {"image", "text"}
        assert {item["source_id"] for item in combined_data["matches"]} == {source["id"], manual_id}
        assert "external_generation_evidence" not in combined_data, "Web lookup remains off by default"
        assert client.delete(f"/sources/{source['id']}").status_code == 200
        assert client.delete(f"/sources/{manual_id}").status_code == 200
        assert not list(restarted.image_assets.directory.iterdir())
