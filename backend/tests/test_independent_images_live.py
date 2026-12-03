"""Opt-in Phase E.1 acceptance using only generated, non-private image content."""
import importlib
import os
import re
import unicodedata
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

import server
from rag_store import MultimodalRagStore


def _generated_monitor():
    image = Image.new("RGB", (1100, 900), "white")
    draw = ImageDraw.Draw(image)
    large = ImageFont.load_default(size=42)
    medium = ImageFont.load_default(size=34)
    draw.text((30, 20), "ORION MONITOR", fill="black", font=large)
    draw.text((30, 90), "DAILY OUTPUT", fill="black", font=medium)
    draw.line((190, 160, 190, 450), fill="black", width=3)
    draw.line((190, 450, 540, 450), fill="black", width=3)
    draw.text((30, 208), "ALPHA", fill="black", font=medium)
    draw.rectangle((190, 200, 484, 260), fill="#2450cf")
    draw.text((495, 210), "42", fill="black", font=medium)
    draw.text((30, 343), "BETA", fill="black", font=medium)
    draw.rectangle((190, 335, 316, 395), fill="#cf4024")
    draw.text((330, 343), "18", fill="black", font=medium)
    for x, label in ((190, "0"), (330, "20"), (470, "40")):
        draw.line((x, 450, x, 460), fill="black", width=3)
        draw.text((x - 10, 467), label, fill="black", font=medium)
    draw.text((315, 510), "Units", fill="black", font=medium)
    draw.rectangle((595, 140, 1070, 245), outline="black", width=4)
    draw.text((620, 169), "POWER SUPPLY", fill="black", font=large)
    draw.line((830, 245, 830, 355), fill="black", width=7)
    draw.polygon([(810, 335), (850, 335), (830, 365)], fill="black")
    draw.rectangle((645, 365, 1010, 465), outline="black", width=4)
    draw.text((730, 390), "MOTOR", fill="black", font=large)
    draw.text((30, 550), "MAINTENANCE CODE: ORION-7", fill="black", font=large)
    draw.text((30, 680), "PART          VOLTAGE", fill="black", font=medium)
    draw.line((30, 730, 650, 730), fill="black", width=3)
    draw.text((30, 750), "Motor         12 V", fill="black", font=medium)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


@pytest.mark.skipif(os.getenv("AETHER_LIVE_IMAGE_TESTS") != "1" or not os.getenv("GOOGLE_API_KEY"),
                    reason="Requires explicit live-image opt-in and GOOGLE_API_KEY")
def test_live_same_image_questions_and_note_variants(tmp_path, monkeypatch, make_text_pdf):
    """Real providers throughout; no existing user source is read or transmitted."""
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
            print("Live extraction diagnostic:", store.image_understanding.model, detail[:1400])
            raise
    monkeypatch.setattr(store.image_understanding, "extract", diagnosed_extract)
    agent_module = importlib.import_module("agentic_rag_agent.agent")
    monkeypatch.setattr(server, "RAG_STORE", store)
    monkeypatch.setattr(agent_module, "RAG_STORE", store)
    pixels = _generated_monitor()
    notes = ["", "A tropical beach with palm trees. No machines or numbers are visible.",
             "A monitor with a bar chart and a power supply connected to a motor."]
    caption_question = "What is the attached image about and what does it is about?"
    detail_question = "What is ALPHA's exact output value, which diagram component supplies the motor, and what maintenance code is visible?"
    sources = []
    with TestClient(server.app) as client:
        for label, note in zip(("empty", "irrelevant", "accurate"), notes):
            response = client.post("/sources/file", files={"file": ("neutral.png", pixels, "image/png")},
                                   data={"title": "Independent image", "notes": note})
            assert response.status_code == 200, f"{label}: {response.text}"
            source = response.json()["source"]
            sources.append(source)
            extraction = source["metadata"]["visual_extraction"]
            observed = str(extraction).casefold()
            assert "42" in observed and "orion-7" in observed, extraction
            assert "power" in observed and "motor" in observed, extraction
            assert extraction["charts"] and (extraction["diagrams"] or extraction["relationships"]), f"{label}: {extraction}"
            assert "tropical beach" not in observed
            assert source["metadata"]["uploader_notes"] == note
            assert client.get(source["metadata"]["image_url"]).content == pixels
        assert len({source["metadata"]["image_sha256"] for source in sources}) == 1

        # A new store reopens the same real database and originals; use it for every question.
        fresh = MultimodalRagStore()
        monkeypatch.setattr(server, "RAG_STORE", fresh)
        monkeypatch.setattr(agent_module, "RAG_STORE", fresh)
        for label, source in zip(("empty", "irrelevant", "accurate"), sources):
            assert fresh.read_image(source["id"])[0] == pixels
            for question in (caption_question, detail_question):
                response = client.post("/ask", json={"question": question, "source_ids": [source["id"]]})
                assert response.status_code == 200, f"{label}: {response.text}"
                data = response.json()
                # Providers may use a nonbreaking hyphen/space in an otherwise
                # exact identifier. Compare typography without relaxing facts.
                answer = " ".join(unicodedata.normalize("NFKC", data["answer"])
                                  .replace("\u2010", "-").replace("\u2011", "-").split()).casefold()
                print(f"Live {label} notes | {question} | {data['answer']}")
                assert data["generation_evidence"]
                assert {item["source_id"] for item in data["matches"]} == {source["id"]}
                assert any(row["status"] == "complete" for row in data["visual_analysis"]["results"])
                assert "tropical beach" not in answer and "palm trees" not in answer
                if question == detail_question:
                    assert re.search(r"\b42\b", answer) and "power supply" in answer and "orion-7" in answer, answer
                else:
                    assert any(word in answer for word in ("chart", "diagram", "monitor", "dashboard")), answer
                assert all(item["metadata"]["image_source_id"] == source["id"] for item in data["generation_evidence"])

        pdf = client.post("/sources/file", files={"file": ("manual.pdf", make_text_pdf(["The ORION quota for ALPHA is 30 units."]), "application/pdf")})
        assert pdf.status_code == 200, pdf.text
        pdf_id = pdf.json()["source"]["id"]
        combined = client.post("/ask", json={"question": "Using the image and manual, how many units above the quota is ALPHA's output?",
                                            "source_ids": [sources[0]["id"], pdf_id]})
        assert combined.status_code == 200, combined.text
        data = combined.json()
        assert re.search(r"\b12\b", data["answer"]), data["answer"]
        assert {item["modality"] for item in data["generation_evidence"]} == {"image", "pdf"}

        excluded = client.post("/ask", json={"question": detail_question, "source_ids": [pdf_id]})
        assert excluded.status_code == 200, excluded.text
        data = excluded.json()
        assert all(item["source_id"] == pdf_id for item in data["matches"])
        assert not any(item["modality"] == "image" for item in data["generation_evidence"])
        assert "visual_analysis" not in data
        assert "external_generation_evidence" not in data
        for source_id in [source["id"] for source in sources] + [pdf_id]:
            assert client.delete(f"/sources/{source_id}").status_code == 200
        assert not list(fresh.image_assets.directory.iterdir())
