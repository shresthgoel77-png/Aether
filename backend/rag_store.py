import hashlib
import json
import math
import os
import random
import re
import tempfile
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from image_assets import ImageAssets
from image_understanding import (
    GeminiImageUnderstanding, IMAGE_EXTENSIONS, IMAGE_INGESTION_TIMEOUT, IMAGE_MAX_BYTES, IMAGE_SCHEMA_VERSION,
    ImageExtraction, QUERY_IMAGE_BYTE_LIMIT, QUERY_IMAGE_LIMIT, VISION_QUERY_TIMEOUT,
    VisionUnavailable, extraction_sections, image_candidate, native_embedding_image, validate_image,
)

try:
    from .failover import (
        FailoverDeadlineExceeded,
        RetryPolicy,
        is_transient_error,
        retry_after_seconds,
        status_code,
    )
except ImportError:
    from failover import (
        FailoverDeadlineExceeded,
        RetryPolicy,
        is_transient_error,
        retry_after_seconds,
        status_code,
    )


EMBED_MODEL = "gemini-embedding-2"
DEFAULT_DIMENSIONS = 768
CHUNK_WORDS = 170
CHUNK_OVERLAP = 35
RRF_RANK_CONSTANT = 60
PDF_TEXT_MODEL = os.getenv("PDF_TEXT_EXTRACTION_MODEL", "gemini-3-flash-preview")
PDF_TEXT_EXTRACTION_TIMEOUT_MS = 60_000
INLINE_MEDIA_LIMIT_BYTES = 18 * 1024 * 1024
FILE_API_POLL_SECONDS = 2
FILE_API_MAX_WAIT_SECONDS = 90
DEFAULT_EMBEDDING_REQUEST_TIMEOUT = 10.0
DEFAULT_EMBEDDING_TOTAL_DEADLINE = 30.0

CHROMA_COLLECTION = "rag_chunks"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"


MODALITY_COLORS = {
    "text": "#9fc9a2",
    "url": "#9fbbe0",
    "pdf": "#c08532",
    "image": "#c0a8dd",
    "audio": "#dfa88f",
    "video": "#e6e5e0",
    "query": "#f54e00",
}
_LEXICAL_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "about", "according", "based", "by",
    "can", "could", "did", "do", "does", "for", "from", "give", "has", "have",
    "how", "i", "in", "is", "it", "list", "me", "mention", "mentioned", "of",
    "on", "or", "please", "provide", "resume", "say", "show", "source", "tell",
    "that", "the", "their", "this", "to", "was", "were", "what", "when", "where",
    "which", "who", "with", "would", "you", "your", "document", "file", "cv",
}


@dataclass
class RackChunk:
    id: str
    source_id: str
    title: str
    modality: str
    text: str
    vector: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


@dataclass
class RackSource:
    id: str
    title: str
    modality: str
    summary: str
    chunks: int
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


def _clean_text(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]+", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _lexical_features(query: str, text: str) -> tuple[float, bool]:
    normalize = lambda value: unicodedata.normalize("NFKC", value).casefold()
    query_tokens = [
        token for token in re.findall(r"(?u)[^\W_]+", normalize(query))
        if token not in _LEXICAL_STOP_WORDS
    ]
    document_tokens = re.findall(r"(?u)[^\W_]+", normalize(text))
    if not query_tokens or not document_tokens:
        return 0.0, False
    unique_query_tokens = set(query_tokens)
    document_token_set = set(document_tokens)
    matched = unique_query_tokens & document_token_set
    score = len(matched) / len(unique_query_tokens)
    normalized_query = " ".join(re.findall(r"(?u)[^\W_]+", normalize(query)))
    normalized_text = " ".join(document_tokens)
    exact_phrase = bool(normalized_query and normalized_query in normalized_text)
    return round(score, 4), exact_phrase or score >= 0.5


def _chunk_text(text: str) -> list[str]:
    words = _clean_text(text).split()
    if not words:
        return []
    if len(words) <= CHUNK_WORDS:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, CHUNK_WORDS - CHUNK_OVERLAP)
    for start in range(0, len(words), step):
        chunk = words[start : start + CHUNK_WORDS]
        if len(chunk) >= 25:
            chunks.append(" ".join(chunk))
    return chunks


def _blend_vectors(primary: list[float], secondary: list[float], secondary_weight: float = 0.32) -> list[float]:
    primary_weight = 1.0 - secondary_weight
    blended = [
        (left * primary_weight) + (right * secondary_weight)
        for left, right in zip(primary, secondary)
    ]
    norm = math.sqrt(sum(value * value for value in blended)) or 1.0
    return [value / norm for value in blended]


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm < 1e-12:
        return [0.0] * len(vector)
    return [value / norm for value in vector]


def _orthogonalize(vector: list[float], components: list[list[float]]) -> list[float]:
    adjusted = vector[:]
    for component in components:
        projection = _dot(adjusted, component)
        adjusted = [value - projection * component[index] for index, value in enumerate(adjusted)]
    return adjusted


def _is_quota_error(exc: BaseException) -> bool:
    code = status_code(exc)
    if code == 429:
        return True
    if getattr(exc, "status", None) == "RESOURCE_EXHAUSTED":
        return True
    message = str(exc)
    return bool(
        re.search(
            r"\b(rate limit exceeded|too many requests|resource_exhausted|quota exceeded|exceeded.*quota)\b",
            message,
            re.I,
        )
    )


class MultimodalRagStore:
    def __init__(self, dimensions: int = DEFAULT_DIMENSIONS):
        self.dimensions = dimensions
        self.api_key = os.getenv("GOOGLE_API_KEY", "")
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None
        self.sources: list[RackSource] = []
        self._deleted_source_ids: set[str] = set()
        self.chunks: list[RackChunk] = []
        self.events: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self.embedding_provider = "gemini-embedding-2"
        self.retry_policy = RetryPolicy.from_env()
        self.embedding_request_timeout = float(
            os.getenv("GEMINI_EMBEDDING_REQUEST_TIMEOUT", str(DEFAULT_EMBEDDING_REQUEST_TIMEOUT))
        )
        self.embedding_total_deadline = float(
            os.getenv("GEMINI_EMBEDDING_TOTAL_DEADLINE", str(DEFAULT_EMBEDDING_TOTAL_DEADLINE))
        )
        self._clock: Callable[[], float] = time.monotonic
        self._wall_time: Callable[[], float] = time.time
        self._sleep: Callable[[float], None] = time.sleep
        self._random: Callable[[], float] = random.random

        self.persist_directory = os.getenv("CHROMA_PERSIST_DIRECTORY", str(DEFAULT_CHROMA_DIR))
        self.image_assets = ImageAssets(Path(self.persist_directory).expanduser() / "image_assets")
        self.image_understanding = GeminiImageUnderstanding(self.client)
        self.chroma_error: str | None = None
        self._chroma_client: Any = None
        self._collection: Any = None
        self._init_chroma()

    def _init_chroma(self) -> None:
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as exc:
            self.chroma_error = (
                "ChromaDB is not installed. Run: pip install 'chromadb>=1.5.9,<1.6.0'"
            )
            return

        try:
            path = Path(self.persist_directory).expanduser()
            path.mkdir(parents=True, exist_ok=True)
            if not os.access(path, os.W_OK):
                raise PermissionError(f"directory exists but is not writable: {path}")

            self._chroma_client = chromadb.PersistentClient(
                path=str(path),
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = self._chroma_client.get_or_create_collection(
                name=CHROMA_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            self.chroma_error = (
                f"ChromaDB is unavailable with CHROMA_PERSIST_DIRECTORY={self.persist_directory!r}: {exc}"
            )
            self._chroma_client = None
            self._collection = None
            return

        try:
            self.image_assets.recover(self._collection)
            self._reload_from_chroma()
            self.image_assets.cleanup({source.metadata.get("image_asset", "") for source in self.sources})
        except Exception as exc:
            self.chroma_error = (
                f"ChromaDB could not be read from CHROMA_PERSIST_DIRECTORY={self.persist_directory!r}: {exc}"
            )
            self._collection = None
            return

    def _require_collection(self) -> Any:
        if self.chroma_error:
            raise RuntimeError(self.chroma_error)
        if self._collection is None:
            raise RuntimeError(f"ChromaDB storage is not available at {self.persist_directory!r}.")
        return self._collection

    def _reload_from_chroma(self) -> None:
        collection = self._collection
        try:
            record = collection.get(include=["metadatas", "documents"])
        except Exception as exc:
            raise RuntimeError(f"ChromaDB failed to read stored chunks: {exc}") from exc

        self.chunks = []
        self.sources = []
        by_source: dict[str, dict[str, Any]] = {}

        ids = list(record.get("ids") or [])
        documents = list(record.get("documents") or [])
        metadatas = list(record.get("metadatas") or [])
        for chunk_id, document, metadata in zip(ids, documents, metadatas):
            meta = metadata or {}
            source_id = str(meta.get("source_id", ""))
            chunk = RackChunk(
                id=chunk_id,
                source_id=source_id,
                title=str(meta.get("title", "")),
                modality=str(meta.get("modality", "text")),
                text=document or "",
                vector=[],
                metadata=dict(meta),
                created_at=float(meta.get("created_at", 0.0) or 0.0),
            )
            self.chunks.append(chunk)
            if not source_id:
                continue
            aggregate = by_source.get(source_id)
            if aggregate is None:
                aggregate = {
                    "title": chunk.title,
                    "modality": chunk.modality,
                    "summary": str(meta.get("summary", "")),
                    "created_at": chunk.created_at,
                    "source_metadata": {},
                }
                try:
                    encoded = meta.get("source_metadata")
                    if encoded:
                        aggregate["source_metadata"] = json.loads(encoded)
                except (TypeError, ValueError):
                    aggregate["source_metadata"] = {}
                by_source[source_id] = aggregate
            aggregate["count"] = aggregate.get("count", 0) + 1

        for source_id, aggregate in by_source.items():
            self.sources.append(
                RackSource(
                    id=source_id,
                    title=aggregate["title"],
                    modality=aggregate["modality"],
                    summary=aggregate["summary"],
                    chunks=int(aggregate.get("count", 0)),
                    created_at=aggregate["created_at"],
                    metadata=dict(aggregate.get("source_metadata", {})),
                )
            )

    # ------------------------------------------------------------------ helpers

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append({"type": event_type, "at": time.time(), **payload})
        self.events = self.events[-80:]

    def _require_client(self) -> genai.Client:
        if not self.client:
            raise RuntimeError("GOOGLE_API_KEY is required for Gemini Embedding 2.")
        return self.client

    def _embed_content_with_retry(
        self,
        client: genai.Client,
        contents: list[Any],
        *,
        timeout: float | None = None,
        deadline: float | None = None,
    ) -> list[float]:
        total_deadline = timeout if timeout is not None else self.embedding_total_deadline
        end_time = deadline if deadline is not None else (self._clock() + total_deadline)

        last_error: BaseException | None = None
        for attempt in range(self.retry_policy.attempts):
            now = self._clock()
            remaining_total = end_time - now
            if remaining_total <= 0:
                raise FailoverDeadlineExceeded(
                    f"Embedding request exceeded total retry deadline of {total_deadline}s"
                )

            attempt_timeout = min(self.embedding_request_timeout, remaining_total)
            if attempt_timeout <= 0:
                raise FailoverDeadlineExceeded("Embedding request deadline expired before dispatch")

            timeout_ms = max(1, int(attempt_timeout * 1000))
            http_options = getattr(types, "HttpOptions", None)
            if http_options is not None:
                config = types.EmbedContentConfig(
                    output_dimensionality=self.dimensions,
                    http_options=http_options(timeout=timeout_ms),
                )
            else:
                config = types.EmbedContentConfig(
                    output_dimensionality=self.dimensions,
                )

            try:
                result = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=contents,
                    config=config,
                )
                if not result or not getattr(result, "embeddings", None):
                    raise ValueError("Gemini returned an empty embedding response.")
                return result.embeddings[0].values
            except Exception as exc:
                last_error = exc
                if not is_transient_error(exc):
                    raise

                if attempt + 1 >= self.retry_policy.attempts:
                    raise

                ceiling = min(60.0, self.retry_policy.base_ms / 1000.0 * (2 ** min(attempt, 30)))
                delay = ceiling * (0.5 + 0.5 * self._random())
                ra = retry_after_seconds(exc, wall_time=self._wall_time)
                if ra is not None and ra > 0:
                    delay = max(delay, ra)

                now = self._clock()
                if delay >= (end_time - now):
                    raise

                self._sleep(delay)

        if last_error is not None:
            raise last_error
        raise FailoverDeadlineExceeded("Embedding request could not be completed within deadline")

    def _embed_text(
        self,
        text: str,
        task_prefix: str,
        *,
        timeout: float | None = None,
        deadline: float | None = None,
    ) -> list[float]:
        content = f"{task_prefix}: {text}"
        client = self._require_client()
        return self._embed_content_with_retry(client, [content], timeout=timeout, deadline=deadline)

    def _embed_uploaded_file(
        self,
        data: bytes,
        mime_type: str,
        title: str,
        *,
        timeout: float | None = None,
        deadline: float | None = None,
    ) -> list[float]:
        client = self._require_client()
        suffix = Path(title).suffix or self._suffix_from_mime(mime_type)
        uploaded = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as temp_file:
                temp_file.write(data)
                temp_file.flush()
                uploaded = client.files.upload(
                    file=temp_file.name,
                    config=types.UploadFileConfig(mime_type=mime_type, display_name=title),
                )

            waited = 0
            while getattr(getattr(uploaded, "state", None), "name", "") == "PROCESSING":
                if waited >= FILE_API_MAX_WAIT_SECONDS:
                    raise ValueError("Gemini is still processing this media file. Try a shorter clip or upload it again in a moment.")
                time.sleep(FILE_API_POLL_SECONDS)
                waited += FILE_API_POLL_SECONDS
                uploaded = client.files.get(name=uploaded.name)

            state_name = getattr(getattr(uploaded, "state", None), "name", "")
            if state_name and state_name not in {"ACTIVE", "SUCCEEDED"}:
                raise ValueError(f"Gemini could not process this media file. File state: {state_name}.")

            part = types.Part.from_uri(file_uri=uploaded.uri, mime_type=mime_type)
            return self._embed_content_with_retry(client, [part], timeout=timeout, deadline=deadline)
        finally:
            uploaded_name = getattr(uploaded, "name", None)
            if uploaded_name:
                try:
                    client.files.delete(name=uploaded_name)
                except Exception as exc:
                    self._emit("file_cleanup_failed", {"name": uploaded_name, "error": str(exc)})

    def _embed_file(
        self,
        data: bytes,
        mime_type: str,
        title: str,
        notes: str,
        *,
        timeout: float | None = None,
        deadline: float | None = None,
    ) -> tuple[list[float], str]:
        client = self._require_client()

        use_file_api = (
            len(data) > INLINE_MEDIA_LIMIT_BYTES
            or mime_type.startswith("video/")
            or mime_type.startswith("audio/")
        )
        if use_file_api:
            return self._embed_uploaded_file(data, mime_type, title, timeout=timeout, deadline=deadline), "gemini-file-api"

        part = types.Part.from_bytes(data=data, mime_type=mime_type)
        try:
            values = self._embed_content_with_retry(client, [part], timeout=timeout, deadline=deadline)
            return values, "gemini-inline"
        except Exception as exc:
            if _is_quota_error(exc) or isinstance(exc, (FailoverDeadlineExceeded, TimeoutError)):
                raise
            if mime_type.startswith(("video/", "audio/")) or mime_type == "application/pdf":
                return self._embed_uploaded_file(data, mime_type, title, timeout=timeout, deadline=deadline), "gemini-file-api"
            raise

    def _upload_file_for_generation(self, data: bytes, title: str, mime_type: str) -> Any:
        client = self._require_client()
        suffix = Path(title).suffix or self._suffix_from_mime(mime_type)
        uploaded = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as temp_file:
                temp_file.write(data)
                temp_file.flush()
                uploaded = client.files.upload(
                    file=temp_file.name,
                    config=types.UploadFileConfig(mime_type=mime_type, display_name=title),
                )

            waited = 0
            while getattr(getattr(uploaded, "state", None), "name", "") == "PROCESSING":
                if waited >= FILE_API_MAX_WAIT_SECONDS:
                    raise ValueError(
                        "Gemini is still processing this PDF. Try a smaller document or upload it again."
                    )
                time.sleep(FILE_API_POLL_SECONDS)
                waited += FILE_API_POLL_SECONDS
                uploaded = client.files.get(name=uploaded.name)

            state_name = getattr(getattr(uploaded, "state", None), "name", "")
            if state_name and state_name not in {"ACTIVE", "SUCCEEDED"}:
                raise ValueError(f"Gemini could not process this PDF. File state: {state_name}.")
            return uploaded
        except Exception:
            uploaded_name = getattr(uploaded, "name", None)
            if uploaded_name:
                try:
                    client.files.delete(name=uploaded_name)
                except Exception as cleanup_error:
                    self._emit(
                        "file_cleanup_failed",
                        {"name": uploaded_name, "error": str(cleanup_error)},
                    )
            raise

    @staticmethod
    def _response_text(response: Any) -> str:
        text = getattr(response, "text", None)
        if isinstance(text, str):
            return text
        parts: list[str] = []
        for candidate in getattr(response, "candidates", None) or []:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or []:
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str):
                    parts.append(part_text)
        return "\n".join(parts)

    def _extract_pdf_pages_with_gemini(
        self,
        data: bytes,
        title: str,
        page_numbers: list[int],
    ) -> dict[int, str]:
        client = self._require_client()
        page_list = ", ".join(str(number) for number in page_numbers)
        prompt = (
            "Extract all readable text from the specified PDF pages. Preserve names, "
            "numbers, dates, and wording exactly. Do not summarize, infer, or add "
            "content. Return each requested page as text after one exact marker "
            "on its own line in this format: [[PAGE: 1]]. Do not include any other "
            f"pages. Requested page numbers: {page_list}."
        )
        uploaded = None
        try:
            if len(data) > INLINE_MEDIA_LIMIT_BYTES:
                uploaded = self._upload_file_for_generation(data, title, "application/pdf")
                part = types.Part.from_uri(
                    file_uri=uploaded.uri,
                    mime_type="application/pdf",
                )
            else:
                part = types.Part.from_bytes(data=data, mime_type="application/pdf")

            response = client.models.generate_content(
                model=PDF_TEXT_MODEL,
                contents=[prompt, part],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    http_options=types.HttpOptions(
                        timeout=PDF_TEXT_EXTRACTION_TIMEOUT_MS,
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                ),
            )
            output = self._response_text(response).strip()
            markers = list(re.finditer(r"(?m)^\s*\[\[PAGE:\s*(\d+)\s*\]\]\s*$", output))
            if not markers:
                if len(page_numbers) == 1 and output:
                    return {page_numbers[0]: output}
                raise ValueError("Gemini did not return page markers for scanned PDF text.")

            extracted: dict[int, str] = {}
            for index, marker in enumerate(markers):
                page_number = int(marker.group(1))
                end = markers[index + 1].start() if index + 1 < len(markers) else len(output)
                if page_number not in page_numbers or page_number in extracted:
                    continue
                extracted[page_number] = _clean_text(output[marker.end():end])
            if any(page_number not in extracted for page_number in page_numbers):
                raise ValueError("Gemini did not return text for every scanned PDF page.")
            return extracted
        finally:
            uploaded_name = getattr(uploaded, "name", None)
            if uploaded_name:
                try:
                    client.files.delete(name=uploaded_name)
                except Exception as exc:
                    self._emit("file_cleanup_failed", {"name": uploaded_name, "error": str(exc)})

    def _extract_pdf_pages(
        self,
        data: bytes,
        title: str,
    ) -> tuple[list[tuple[int, str]], str, int, int]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF ingestion requires pypdf. Install backend requirements and retry.") from exc

        try:
            from io import BytesIO

            reader = PdfReader(BytesIO(data), strict=False)
            if reader.is_encrypted:
                if not reader.decrypt(""):
                    raise ValueError("Encrypted PDFs are not supported.")
            pages_total = len(reader.pages)
            pages = [
                (index + 1, _clean_text(page.extract_text() or ""))
                for index, page in enumerate(reader.pages)
            ]
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not extract text from PDF '{title}': {exc}") from exc

        pages_without_text = [number for number, text in pages if not text]
        has_native_text = any(text for _, text in pages)
        ocr_page_count = 0
        extraction_method = "pypdf"
        if pages_without_text:
            try:
                extracted = self._extract_pdf_pages_with_gemini(data, title, pages_without_text)
            except Exception as exc:
                raise ValueError(
                    f"PDF text extraction failed for page(s) {', '.join(map(str, pages_without_text))}: {exc}"
                ) from exc
            pages = [
                (number, extracted.get(number, text) if not text else text)
                for number, text in pages
            ]
            ocr_page_count = sum(bool(extracted.get(number)) for number in pages_without_text)
            extraction_method = "pypdf+gemini" if has_native_text else "gemini"

        pages = [(number, text) for number, text in pages if text]
        if not pages:
            raise ValueError(
                "PDF contains no extractable text. Gemini multimodal extraction returned no readable content."
            )
        return pages, extraction_method, ocr_page_count, pages_total

    def _validate_vector(self, vector: list[float]) -> None:
        if not isinstance(vector, (list, tuple)):
            raise ValueError("Chunk embeddings must be provided as a vector (list of floats).")
        if len(vector) != self.dimensions:
            raise ValueError(
                f"Malformed embedding for a chunk: expected {self.dimensions} dimensions, got {len(vector)}."
            )
        if not all(isinstance(value, (int, float)) for value in vector):
            raise ValueError(f"Chunk embeddings must contain only numeric values, got vector of length {len(vector)}.")

    def _pca_projection(self, vectors: dict[str, list[float]]) -> dict[str, dict[str, float]]:
        if not vectors:
            return {}

        ids = list(vectors)
        rows = [vectors[item_id][: self.dimensions] for item_id in ids]
        if len(rows) == 1:
            return {ids[0]: {"x": 0.0, "y": 0.0, "z": 0.0}}

        means = [sum(row[index] for row in rows) / len(rows) for index in range(self.dimensions)]
        centered = [[row[index] - means[index] for index in range(self.dimensions)] for row in rows]
        components: list[list[float]] = []

        for component_index in range(3):
            candidate = [
                math.sin((index + 1) * (component_index + 1) * 0.017)
                + math.cos((index + 1) * (component_index + 2) * 0.013)
                for index in range(self.dimensions)
            ]
            candidate = _normalize(_orthogonalize(candidate, components))

            for _ in range(24):
                scores = [_dot(row, candidate) for row in centered]
                next_candidate = [0.0] * self.dimensions
                for score, row in zip(scores, centered):
                    for index, value in enumerate(row):
                        next_candidate[index] += score * value
                next_candidate = _normalize(_orthogonalize(next_candidate, components))
                if not any(next_candidate):
                    break
                candidate = next_candidate

            if not any(candidate):
                candidate = [0.0] * self.dimensions
                candidate[min(component_index, self.dimensions - 1)] = 1.0
            components.append(candidate)

        raw = {
            item_id: [_dot(row, component) for component in components]
            for item_id, row in zip(ids, centered)
        }
        max_radius = max(
            math.sqrt(values[0] * values[0] + values[1] * values[1] + values[2] * values[2])
            for values in raw.values()
        ) or 1.0
        scale = 2.65 / max_radius
        return {
            item_id: {
                "x": round(values[0] * scale, 4),
                "y": round(values[1] * scale, 4),
                "z": round(values[2] * scale, 4),
            }
            for item_id, values in raw.items()
        }

    def _source_vector(self, source_id: str) -> list[float]:
        collection = self._require_collection()
        try:
            record = collection.get(where={"source_id": source_id}, include=["embeddings"])
        except Exception as exc:
            raise RuntimeError(f"ChromaDB failed to read chunks for source {source_id}: {exc}") from exc

        embeddings = record.get("embeddings")
        if embeddings is None:
            return [0.0] * self.dimensions
        embeddings = list(embeddings)
        if not embeddings:
            return [0.0] * self.dimensions

        vector = [0.0] * self.dimensions
        for embedding in embeddings:
            for index, value in enumerate(embedding[: self.dimensions]):
                vector[index] += value
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def _source_vectors(self) -> dict[str, list[float]]:
        return {source.id: self._source_vector(source.id) for source in self.sources}

    def _source_point(self, source: RackSource, projection: dict[str, float]) -> dict[str, Any]:
        return {
            "id": source.id,
            "source_id": source.id,
            "title": source.title,
            "modality": source.modality,
            "projection": projection,
            "color": MODALITY_COLORS.get(source.modality, "#94a3b8"),
            "preview": source.summary,
        }

    @staticmethod
    def _chunk_meta(
        source_id: str,
        index: int,
        title: str,
        modality: str,
        created_at: float,
        summary: str,
        source_metadata: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "source_id": source_id,
            "chunk_index": index,
            "title": title,
            "modality": modality,
            "created_at": created_at,
            "summary": summary,
        }
        if source_metadata:
            meta["source_metadata"] = json.dumps(source_metadata, sort_keys=True)
        if extra:
            meta.update(extra)
        return meta

    @staticmethod
    def _source_id_for_text(title: str, text: str, modality: str) -> str:
        canonical = f"text::{modality}::{title}::{_clean_text(text)}"
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _source_id_for_file(title: str, data: bytes, mime_type: str, notes: str, modality: str) -> str:
        content_hash = hashlib.sha256(data).hexdigest()
        canonical = f"file::{modality}::{title}::{mime_type}::{notes}::{content_hash}"
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    # ------------------------------------------------------------------ ingestion

    def add_text_source(self, title: str, text: str, modality: str = "text", seed: bool = False) -> RackSource:
        with self._lock:
            self._require_collection()
            chunks_text = _chunk_text(text)
            if not chunks_text:
                raise ValueError("Source text is empty.")

            cleaned = _clean_text(text)
            title = title.strip() or f"{modality.title()} source"
            source_id = self._source_id_for_text(title, cleaned, modality)
            chunk_metadatas = [{"chunk_index": index + 1} for index in range(len(chunks_text))]

            return self._ingest_chunks(
                source_id=source_id,
                title=title,
                modality=modality,
                summary=cleaned[:220],
                chunk_texts=chunks_text,
                chunk_metadatas=chunk_metadatas,
                source_metadata={},
                seed=seed,
            )

    def add_file_source(self, title: str, data: bytes, mime_type: str, notes: str = "") -> RackSource:
        with self._lock:
            self._require_collection()
            if image_candidate(mime_type, title, data):
                return self._add_image_source(title, data, mime_type, notes)
            modality = self._modality_from_mime(mime_type)
            title = title.strip() or "Uploaded source"
            source_id = self._source_id_for_file(title, data, mime_type, notes, modality)

            if mime_type == "application/pdf":
                pages, extraction_method, ocr_page_count, pages_total = self._extract_pdf_pages(data, title)
                chunk_texts: list[str] = []
                chunk_metadatas: list[dict[str, Any]] = []
                for page_number, page_text in pages:
                    for chunk in _chunk_text(page_text):
                        chunk_texts.append(chunk)
                        chunk_metadatas.append(
                            {
                                "mime_type": mime_type,
                                "page_number": page_number,
                                "evidence_type": "pdf_page_text",
                                "text_extraction_method": extraction_method,
                            }
                        )

                clean_notes = _clean_text(notes)
                if clean_notes:
                    chunk_texts.append(f"Uploader notes: {clean_notes}")
                    chunk_metadatas.append(
                        {
                            "mime_type": mime_type,
                            "evidence_type": "user_notes",
                            "text_extraction_method": "user-provided",
                        }
                    )

                if not chunk_texts:
                    raise ValueError("PDF produced no textual evidence to index.")
                source_metadata = {
                    "mime_type": mime_type,
                    "bytes": len(data),
                    "pages_total": pages_total,
                    "text_extraction_method": extraction_method,
                    "ocr_pages": ocr_page_count,
                    "embedding_path": "gemini-text-chunks",
                    "annotation_blended": False,
                }
                source_summary = _clean_text(" ".join(text for _, text in pages))[:220]
                vectors: list[list[float]] = []
                for chunk_text in chunk_texts:
                    vector = self._embed_text(chunk_text, "task: retrieval document")
                    self._validate_vector(vector)
                    vectors.append(vector)
                return self._ingest_chunks(
                    source_id=source_id,
                    title=title,
                    modality=modality,
                    summary=source_summary,
                    chunk_texts=chunk_texts,
                    chunk_metadatas=chunk_metadatas,
                    source_metadata=source_metadata,
                    vectors=vectors,
                    seed=False,
                )

            display_text = _clean_text(notes) or f"{title} ({mime_type}) embedded natively in Gemini Embedding 2."
            annotation_text = _clean_text(f"{title}. {display_text}")
            media_vector, embedding_path = self._embed_file(data, mime_type, title, display_text)
            annotation_vector = self._embed_text(annotation_text, "task: retrieval document")
            vector = _blend_vectors(media_vector, annotation_vector)
            self._validate_vector(vector)
            source_metadata = {
                "mime_type": mime_type,
                "bytes": len(data),
                "embedding_path": embedding_path,
                "annotation_blended": True,
            }
            chunk_metadata = {
                "mime_type": mime_type,
                "bytes": len(data),
                "native_multimodal": bool(self.client),
                "embedding_path": embedding_path,
                "annotation_blended": True,
            }

            return self._ingest_chunks(
                source_id=source_id,
                title=title,
                modality=modality,
                summary=display_text[:220],
                chunk_texts=[annotation_text],
                chunk_metadatas=[chunk_metadata],
                source_metadata=source_metadata,
                vectors=[vector],
                seed=False,
            )

    def _add_image_source(self, title: str, data: bytes, mime_type: str, notes: str) -> RackSource:
        image_info = validate_image(data, mime_type)
        deadline = self._clock() + IMAGE_INGESTION_TIMEOUT
        def check_deadline():
            if self._clock() >= deadline:
                raise TimeoutError("Image ingestion exceeded its 120-second processing deadline. Please retry.")
        title = title.strip() or "Uploaded source"
        source_id = self._source_id_for_file(title, data, mime_type, notes, "image")
        # No writes until extraction and every embedding have succeeded.
        extraction = ImageExtraction.model_validate(self.image_understanding.extract(data, mime_type))
        image_hash = hashlib.sha256(data).hexdigest()

        reference = {
            "image_source_id": source_id,
            "image_sha256": image_hash,
            "image_url": f"/sources/{source_id}/image",
            "visual_evidence_version": IMAGE_SCHEMA_VERSION,
            "vision_model": self.image_understanding.model,
            "text_extraction_method": "gemini-vision",
            "visual_observation": True,
        }
        source_metadata = {
            **image_info, **reference,
            "image_asset": f"{source_id}.{IMAGE_EXTENSIONS[mime_type]}",
            "embedding_path": "gemini-native-image+extracted-text",
            "annotation_blended": False,
            "visual_extraction": extraction.model_dump(),
            "uploader_notes": _clean_text(notes),  # Metadata only; never visual evidence.
        }
        check_deadline()
        embedding_data, embedding_mime = native_embedding_image(data, mime_type)
        source_metadata["embedding_mime_type"] = embedding_mime
        native_vector, native_path = self._embed_file(embedding_data, embedding_mime, title, "", deadline=deadline)
        chunk_texts = ["Native image; visual overview: " + extraction.description[:1500]]
        chunk_metadatas = [{**reference, "mime_type": mime_type, "evidence_type": "image_native",
                            "native_multimodal": True, "embedding_path": native_path, "embedding_mime_type": embedding_mime}]
        vectors = [native_vector]
        for evidence_type, section in extraction_sections(extraction):
            for text in _chunk_text(section):
                check_deadline()
                chunk_texts.append(text)
                chunk_metadatas.append({**reference, "mime_type": mime_type, "evidence_type": evidence_type,
                                        "native_multimodal": False, "embedding_path": "gemini-text-chunks"})
                vectors.append(self._embed_text(text, "task: retrieval document", deadline=deadline))
        for vector in vectors:
            self._validate_vector(vector)
            if not all(math.isfinite(value) for value in vector):
                raise ValueError("Image embeddings must contain finite values.")
        try:
            check_deadline()
            return self.image_assets.commit(
                self._require_collection(), source_id, data, mime_type,
                lambda: self._ingest_chunks(
                    source_id=source_id, title=title, modality="image", summary=extraction.description[:220],
                    chunk_texts=chunk_texts, chunk_metadatas=chunk_metadatas,
                    source_metadata=source_metadata, vectors=vectors, seed=False,
                ),
            )
        except Exception:
            self._recover_image_failure()
            raise

    def _recover_image_failure(self) -> None:
        try:
            self.image_assets.recover(self._collection)
            self._reload_from_chroma()
        except Exception:
            # Never serve a potentially partial index while its rollback is pending.
            self.chroma_error = "Image storage recovery is pending. Restore storage access and restart the backend."

    def read_image(self, source_id: str) -> tuple[bytes, str]:
        with self._lock:
            self._require_collection()
            source = next((item for item in self.sources if item.id == source_id and item.modality == "image"), None)
            if source is None or not source.metadata.get("image_asset"):
                raise ValueError("Original image is unavailable. Re-upload legacy images for visual analysis.")
            path = self.image_assets.path(source.metadata["image_asset"])
            with path.open("rb") as handle:
                data = handle.read(IMAGE_MAX_BYTES + 1)
            if len(data) > IMAGE_MAX_BYTES or hashlib.sha256(data).hexdigest() != source.metadata.get("image_sha256"):
                raise ValueError("Stored image failed its integrity check. Re-upload the image.")
            return data, source.metadata["mime_type"]

    def analyze_images(self, question: str, evidence: list[dict[str, Any]], source_ids: list[str] | None = None):
        """Read only selected, retrieved originals. No query-time index mutations."""
        enriched = [{**item, "metadata": dict(item.get("metadata") or {})} for item in evidence]
        selected = set(source_ids) if source_ids is not None else None
        seen: set[str] = set()
        results: list[dict[str, Any]] = []
        deadline = time.monotonic() + VISION_QUERY_TIMEOUT
        byte_count = 0
        analyzed = 0
        relevant = False
        for item in enriched:
            source_id = item["source_id"]
            if item["modality"] != "image" or source_id in seen:
                continue
            seen.add(source_id)
            result = {"source_id": source_id, "citation": item["id"], "model": self.image_understanding.model}
            results.append(result)
            if selected is not None and source_id not in selected:
                result.update(status="skipped", reason="Image is outside the selected sources.")
                continue
            if analyzed >= QUERY_IMAGE_LIMIT or time.monotonic() >= deadline:
                result.update(status="skipped", reason="Query-time image count or time limit reached.")
                continue
            try:
                with self._lock:
                    # Do not trust a synthesized candidate to request arbitrary disk content.
                    if not any(chunk.id == item["id"] and chunk.source_id == source_id for chunk in self.chunks):
                        raise ValueError("Image evidence is no longer indexed.")
                    data, mime_type = self.read_image(source_id)
                if byte_count + len(data) > QUERY_IMAGE_BYTE_LIMIT:
                    result.update(status="skipped", reason="Query-time image byte limit reached.")
                    continue
                byte_count += len(data)
                analyzed += 1
                observation = self.image_understanding.observe(data, mime_type, question, deadline - time.monotonic())
                if observation.relevant:
                    details = "\n".join(observation.observations)
                    if observation.uncertainties:
                        details += "\nUncertainties: " + "; ".join(observation.uncertainties)
                    item["text"] += "\nQuery-time visual observations (model-generated; not independently verified):\n" + details
                    item["metadata"].update(query_visual_analysis=True, query_visual_model=self.image_understanding.model)
                    relevant = True
                result.update(status="complete", reason=("Relevant visual observations supplied to generation."
                              if observation.relevant else "No relevant readable visual details found."))
            except VisionUnavailable as exc:
                result.update(status="unavailable", reason=f"{exc} Using indexed visual evidence only.")
            except (ValueError, OSError):
                result.update(status="unavailable", reason="Original image unavailable. Re-upload the original image for visual inspection; notes are optional.")
            except Exception:
                # Existing extracted evidence remains usable on missing originals/provider failure.
                result.update(status="unavailable", reason="Visual reinspection unavailable; using indexed evidence only.")
        return enriched, {"results": results, "relevant": relevant, "max_images": QUERY_IMAGE_LIMIT,
                          "observations_independently_verified": False}

    def _ingest_chunks(
        self,
        source_id: str,
        title: str,
        modality: str,
        summary: str,
        chunk_texts: list[str],
        chunk_metadatas: list[dict[str, Any]],
        source_metadata: dict[str, Any],
        seed: bool,
        vectors: list[list[float]] | None = None,
    ) -> RackSource:
        collection = self._require_collection()
        existing = next((source for source in self.sources if source.id == source_id), None)
        created_at = existing.created_at if existing else time.time()

        if vectors is None:
            vectors = []
            for chunk_text in chunk_texts:
                vector = self._embed_text(chunk_text, "task: retrieval document")
                self._validate_vector(vector)
                vectors.append(vector)
        # For file sources the caller provides pre-blended vectors; still validate them.
        for vector in vectors:
            self._validate_vector(vector)

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for index, (chunk_text, extra) in enumerate(zip(chunk_texts, chunk_metadatas)):
            ids.append(f"{source_id}::{index + 1}")
            documents.append(chunk_text)
            metadatas.append(
                self._chunk_meta(source_id, index + 1, title, modality, created_at, summary, source_metadata, extra)
            )

        # Replace any previously stored chunks for this source (upsert-by-replace),
        # so re-ingesting the same source never leaves duplicate chunks behind.
        if existing is not None:
            self._delete_chroma_chunks_for_source(collection, source_id)

        try:
            collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=vectors)
        except Exception as exc:
            raise RuntimeError(f"ChromaDB failed to store chunks for source {source_id}: {exc}") from exc

        self._rebuild_source_mirror(
            source_id=source_id,
            title=title,
            modality=modality,
            summary=summary,
            created_at=created_at,
            chunk_texts=chunk_texts,
            chunk_metadatas=chunk_metadatas,
            source_metadata=source_metadata,
        )

        if existing is not None:
            self._emit("source_updated", {"source_id": source_id, "title": title, "chunks": len(ids)})
        elif not seed:
            self._emit("source_added", {"source_id": source_id, "title": title, "chunks": len(ids)})

        return self._source_record(source_id)

    def _delete_chroma_chunks_for_source(self, collection: Any, source_id: str) -> None:
        try:
            collection.delete(where={"source_id": source_id})
        except Exception as exc:
            raise RuntimeError(f"ChromaDB failed to delete chunks for source {source_id}: {exc}") from exc

    def _rebuild_source_mirror(
        self,
        source_id: str,
        title: str,
        modality: str,
        summary: str,
        created_at: float,
        chunk_texts: list[str],
        chunk_metadatas: list[dict[str, Any]],
        source_metadata: dict[str, Any],
    ) -> None:
        self.sources = [source for source in self.sources if source.id != source_id]
        self.chunks = [chunk for chunk in self.chunks if chunk.source_id != source_id]

        self.sources.append(
            RackSource(
                id=source_id,
                title=title,
                modality=modality,
                summary=summary,
                chunks=len(chunk_texts),
                created_at=created_at,
                metadata=dict(source_metadata),
            )
        )
        for index, (chunk_text, extra) in enumerate(zip(chunk_texts, chunk_metadatas)):
            meta = self._chunk_meta(source_id, index + 1, title, modality, created_at, summary, source_metadata, extra)
            self.chunks.append(
                RackChunk(
                    id=f"{source_id}::{index + 1}",
                    source_id=source_id,
                    title=title,
                    modality=modality,
                    text=chunk_text,
                    vector=[],
                    metadata=meta,
                    created_at=created_at,
                )
            )

    def _source_record(self, source_id: str) -> RackSource:
        source = next((item for item in self.sources if item.id == source_id), None)
        if source is None:
            raise RuntimeError(f"Source {source_id} was not registered after ingestion.")
        return source

    # ------------------------------------------------------------------ deletion

    def remove_source(self, source_id: str) -> bool:
        with self._lock:
            collection = self._require_collection()
            source = next((item for item in self.sources if item.id == source_id), None)
            if source is None:
                return False

            if source.modality == "image" and source.metadata.get("image_asset"):
                try:
                    self.image_assets.remove(collection, source_id, source.metadata["image_asset"])
                except Exception:
                    self._recover_image_failure()
                    raise
            else:
                self._delete_chroma_chunks_for_source(collection, source_id)
            self.sources = [item for item in self.sources if item.id != source_id]
            self.chunks = [chunk for chunk in self.chunks if chunk.source_id != source_id]
            self._deleted_source_ids.add(source_id)
            self._emit("source_removed", {"source_id": source_id, "title": source.title})
            return True

    # ------------------------------------------------------------------ retrieval

    def search(self, query: str, top_k: int = 6) -> dict[str, Any]:
        with self._lock:
            collection = self._require_collection()
            query_vector = self._embed_text(query, "task: question answering | query")
            self._validate_vector(query_vector)
            query_id = f"query-{uuid.uuid4().hex[:8]}"

            source_vectors = self._source_vectors()
            projections = self._pca_projection({**source_vectors, query_id: query_vector})
            query_point = {
                "id": query_id,
                "source_id": "query",
                "title": query,
                "modality": "query",
                "projection": projections.get(query_id, {"x": 0.0, "y": 0.0, "z": 0.0}),
                "color": MODALITY_COLORS["query"],
                "score": 1,
                "preview": "Query embedding projected with the active source set.",
            }

            count = self._collection_count(collection)
            if count == 0:
                self._emit("query_embedded", {"query": query, "matches": []})
                return {
                    "query_point": query_point,
                    "matches": [],
                    "space": self.snapshot(projections=projections),
                }

            source_by_id = {source.id: source for source in self.sources}
            ranked_candidates = self._hybrid_candidates(
                query,
                query_vector,
                min(max(top_k * 3, top_k), count),
            )
            source_matches: dict[str, dict[str, Any]] = {}
            for candidate in ranked_candidates:
                meta = candidate["metadata"]
                source_id = candidate["source_id"]
                source = source_by_id.get(source_id)
                if source is None:
                    continue
                if source_id not in source_matches:
                    source_matches[source_id] = {
                        "id": source.id,
                        "source_id": source.id,
                        "title": source.title,
                        "modality": source.modality,
                        "text": candidate["text"],
                        "score": candidate["similarity"],
                        "projection": projections.get(source.id, {"x": 0.0, "y": 0.0, "z": 0.0}),
                        "metadata": {"best_chunk": candidate["id"], **meta},
                    }

            matches = list(source_matches.values())[:max(0, top_k)]
            self._emit("query_embedded", {"query": query, "matches": [m["id"] for m in matches]})
            return {
                "query_point": query_point,
                "matches": matches,
                "space": self.snapshot(projections=projections),
            }

    def validate_source_ids(self, source_ids: list[str]) -> list[str]:
        """Reject unknown IDs; selections deleted during this process become empty."""
        with self._lock:
            current_ids = {source.id for source in self.sources}
            unknown = set(source_ids) - current_ids - self._deleted_source_ids
            if unknown:
                raise ValueError(f"Unknown source IDs: {', '.join(sorted(unknown))}")
            return list(dict.fromkeys(sid for sid in source_ids if sid in current_ids))

    def retrieve_candidates(
        self, query: str, candidate_k: int = 12, source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Retrieve up to `candidate_k` raw chunk candidates for reranking.

        Unlike `search`, which deduplicates matches down to one best source,
        this returns the chunk-level candidates themselves (id + text +
        similarity) so the reranking stage can score them individually. It
        shares the same query embedding / PCA projection with `search` so the
        response can keep producing `query_point` and `space` unchanged.
        `source_ids=None` searches all sources; an empty list retrieves nothing.
        Explicit selections constrain both vector and lexical ranking.
        """
        with self._lock:
            collection = self._require_collection()
            if source_ids is not None:
                source_ids = self.validate_source_ids(source_ids)
                if not source_ids:
                    return {
                        "query": query,
                        "query_point": {
                            "id": f"query-{uuid.uuid4().hex[:8]}",
                            "source_id": "query",
                            "title": query,
                            "modality": "query",
                            "projection": {"x": 0.0, "y": 0.0, "z": 0.0},
                            "color": MODALITY_COLORS["query"],
                            "score": 1,
                            "preview": "No sources selected; query was not embedded.",
                        },
                        "candidates": [],
                        "space": self.snapshot(),
                    }
            query_vector = self._embed_text(query, "task: question answering | query")
            self._validate_vector(query_vector)
            query_id = f"query-{uuid.uuid4().hex[:8]}"

            source_vectors = self._source_vectors()
            projections = self._pca_projection({**source_vectors, query_id: query_vector})
            query_point = {
                "id": query_id,
                "source_id": "query",
                "title": query,
                "modality": "query",
                "projection": projections.get(query_id, {"x": 0.0, "y": 0.0, "z": 0.0}),
                "color": MODALITY_COLORS["query"],
                "score": 1,
                "preview": "Query embedding projected with the active source set.",
            }

            count = self._collection_count(collection)
            if count == 0:
                self._emit("query_embedded", {"query": query, "matches": []})
                return {
                    "query": query,
                    "query_point": query_point,
                    "candidates": [],
                    "space": self.snapshot(projections=projections),
                }

            candidates = self._hybrid_candidates(
                query,
                query_vector,
                min(max(0, candidate_k), count),
                source_ids=source_ids,
            )
            self._emit("query_embedded", {"query": query, "matches": [c["id"] for c in candidates]})
            return {
                "query": query,
                "query_point": query_point,
                "candidates": candidates,
                "space": self.snapshot(projections=projections),
            }

    def _collection_count(self, collection: Any) -> int:
        try:
            return collection.count()
        except Exception as exc:
            raise RuntimeError(f"ChromaDB failed to count stored chunks: {exc}") from exc

    def _query_collection(
        self, collection: Any, vector: list[float], n_results: int,
        source_ids: list[str] | None = None,
    ) -> dict[str, list[Any]]:
        if n_results <= 0:
            return {"ids": [], "distances": [], "metadatas": [], "documents": []}
        if source_ids == []:
            return {"ids": [], "distances": [], "metadatas": [], "documents": []}
        try:
            result = collection.query(
                query_embeddings=[vector],
                n_results=n_results,
                include=["metadatas", "documents", "distances"],
                **({"where": {"source_id": {"$in": source_ids}}} if source_ids is not None else {}),
            )
        except Exception as exc:
            raise RuntimeError(f"ChromaDB query failed: {exc}") from exc
        return self._normalize_query_result(result)

    def _hybrid_candidates(
        self,
        query: str,
        query_vector: list[float],
        candidate_k: int,
        source_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if candidate_k <= 0 or source_ids == []:
            return []

        vector_results = self._query_collection(
            self._require_collection(),
            query_vector,
            min(candidate_k, self._collection_count(self._require_collection())),
            source_ids=source_ids,
        )
        vector_candidates: dict[str, dict[str, Any]] = {}
        vector_order: list[str] = []
        for chunk_id, text, metadata, distance in zip(
            vector_results["ids"],
            vector_results["documents"],
            vector_results["metadatas"],
            vector_results["distances"],
        ):
            meta = dict(metadata or {})
            vector_candidates[chunk_id] = {
                "id": chunk_id,
                "source_id": str(meta.get("source_id", "")),
                "title": str(meta.get("title", "")),
                "modality": str(meta.get("modality", "text")),
                "text": text or "",
                "similarity": round(1.0 - float(distance), 4),
                "metadata": meta,
            }
            vector_order.append(chunk_id)

        lexical_results: list[tuple[str, float, bool, RackChunk]] = []
        selected_ids = set(source_ids) if source_ids is not None else None
        for chunk in self.chunks:
            if selected_ids is not None and chunk.source_id not in selected_ids:
                continue
            lexical_score, exact_match = _lexical_features(query, chunk.text)
            if lexical_score > 0:
                lexical_results.append((chunk.id, lexical_score, exact_match, chunk))
        lexical_results.sort(
            key=lambda item: (not item[2], -item[1], item[0])
        )
        lexical_order = [item[0] for item in lexical_results[:candidate_k]]
        lexical_by_id = {item[0]: item for item in lexical_results[:candidate_k]}

        vector_ranks = {chunk_id: rank for rank, chunk_id in enumerate(vector_order, start=1)}
        lexical_ranks = {chunk_id: rank for rank, chunk_id in enumerate(lexical_order, start=1)}
        candidate_ids = set(vector_ranks) | set(lexical_ranks)
        ideal_rrf_score = 2 / (RRF_RANK_CONSTANT + 1)
        candidates: list[dict[str, Any]] = []
        for chunk_id in candidate_ids:
            candidate = vector_candidates.get(chunk_id)
            lexical = lexical_by_id.get(chunk_id)
            if candidate is None and lexical is not None:
                chunk = lexical[3]
                candidate = {
                    "id": chunk.id,
                    "source_id": chunk.source_id,
                    "title": chunk.title,
                    "modality": chunk.modality,
                    "text": chunk.text,
                    "similarity": 0.0,
                    "metadata": dict(chunk.metadata),
                }
            if candidate is None:
                continue
            lexical_score = lexical[1] if lexical is not None else _lexical_features(query, candidate["text"])[0]
            exact_match = lexical[2] if lexical is not None else _lexical_features(query, candidate["text"])[1]
            rank_score = sum(
                1 / (RRF_RANK_CONSTANT + rank)
                for rank in (vector_ranks.get(chunk_id), lexical_ranks.get(chunk_id))
                if rank is not None
            )
            candidates.append(
                {
                    **candidate,
                    "lexical_score": lexical_score,
                    "exact_match": exact_match,
                    "retrieval_score": round(rank_score / ideal_rrf_score, 6),
                }
            )
        candidates.sort(
            key=lambda item: (
                -item["retrieval_score"],
                not item["exact_match"],
                -item["lexical_score"],
                -item["similarity"],
                item["id"],
            )
        )
        return candidates[:candidate_k]

    @staticmethod
    def _normalize_query_result(result: Any) -> dict[str, list[Any]]:
        def unwrap(value: Any) -> list[Any]:
            if not value:
                return []
            wrapped = value if isinstance(value[0], list) else [value]
            return wrapped[0] if wrapped else []

        return {
            "ids": unwrap(result["ids"]),
            "distances": unwrap(result["distances"]),
            "metadatas": unwrap(result["metadatas"]),
            "documents": unwrap(result["documents"]),
        }

    # ------------------------------------------------------------------ space

    def snapshot(self, projections: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
        with self._lock:
            source_vectors = self._source_vectors()
            projection_map = projections or self._pca_projection(source_vectors)
            points = [
                self._source_point(source, projection_map.get(source.id, {"x": 0.0, "y": 0.0, "z": 0.0}))
                for source in self.sources
            ]
            return {
                "sources": [source.__dict__ for source in self.sources],
                "points": points,
                "events": self.events,
                "provider": self.embedding_provider,
                "dimensions": self.dimensions,
                "model": EMBED_MODEL,
                "projection": {
                    "method": "pca_3d",
                    "basis": "current source vectors plus active query when present",
                },
            }

    def retrieval_tool(self, query: str, top_k: int = 5) -> dict[str, Any]:
        results = self.search(query, top_k=top_k)
        return self.retrieval_payload(results)

    def retrieval_payload(self, results: dict[str, Any]) -> dict[str, Any]:
        matches = []
        for match in results["matches"]:
            item = {
                "citation": match["id"],
                "source": match["title"],
                "modality": match["modality"],
                "similarity": match["score"],
                "evidence": match["text"],
            }
            metadata = match.get("metadata") or {}
            page_number = metadata.get("page_number")
            if isinstance(page_number, int) and not isinstance(page_number, bool):
                item["page_number"] = page_number
            matches.append(item)
        return {
            "provider": self.embedding_provider,
            "matches": matches,
        }

    def space_tool(self) -> dict[str, Any]:
        with self._lock:
            self._require_collection()
            source_modalities: dict[str, int] = {}
            chunk_modalities: dict[str, int] = {}
            for source in self.sources:
                source_modalities[source.modality] = source_modalities.get(source.modality, 0) + 1
            for chunk in self.chunks:
                chunk_modalities[chunk.modality] = chunk_modalities.get(chunk.modality, 0) + 1
            return {
                "sources": len(self.sources),
                "chunks": len(self.chunks),
                "dimensions": self.dimensions,
                "provider": self.embedding_provider,
                "modalities": source_modalities,
                "chunk_modalities": chunk_modalities,
                "projection": "pca_3d",
            }

    @staticmethod
    def _modality_from_mime(mime_type: str) -> str:
        if mime_type == "application/pdf":
            return "pdf"
        if mime_type.startswith("image/"):
            return "image"
        if mime_type.startswith("audio/"):
            return "audio"
        if mime_type.startswith("video/"):
            return "video"
        return "text"

    @staticmethod
    def _suffix_from_mime(mime_type: str) -> str:
        if mime_type == "application/pdf":
            return ".pdf"
        if mime_type.startswith("image/"):
            return f".{mime_type.split('/', 1)[1].split(';', 1)[0]}"
        if mime_type.startswith("audio/"):
            return ".mp3"
        if mime_type.startswith("video/"):
            return ".mp4"
        return ".bin"
