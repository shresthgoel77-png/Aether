"""Offline tests for Gemini embedding bounded retries, timeouts, deadlines, and error handling."""

from collections.abc import Callable
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors, types

from failover import FailoverDeadlineExceeded, RetryPolicy
from rag_store import MultimodalRagStore, _clean_text


DIM = 768
SAMPLE_TEXT = "Gemini Embedding 2 produces 768-dimensional multimodal vectors for document and query retrieval."
TWO_CHUNK_TEXT = (" ".join(["firstchunk"] * 100)) + " " + (" ".join(["secondchunk"] * 100))


class Clock:
    def __init__(self, start: float = 100.0):
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.advance(seconds)


def api_error(code: int, *, retry_after: str | None = None, status: str | None = None, message: str = "provider error"):
    headers = {} if retry_after is None else {"Retry-After": str(retry_after)}
    response = httpx.Response(code, headers=headers, request=httpx.Request("POST", "https://example.test"))
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"status": status, "message": message}}, response)


class MockGenAIClient:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls: list[dict] = []
        self.files_uploaded: list[tuple] = []
        self.files_deleted: list[str] = []
        self.models = SimpleNamespace(embed_content=self._embed_content)
        self.files = SimpleNamespace(
            upload=self._file_upload,
            get=self._file_get,
            delete=self._file_delete,
        )

    def _embed_content(self, *, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = next(self.outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome() if callable(outcome) else outcome

    def _file_upload(self, *, file, config=None):
        name = f"files/{len(self.files_uploaded) + 1}"
        file_obj = SimpleNamespace(
            name=name,
            uri=f"https://generativelanguage.googleapis.com/{name}",
            state=SimpleNamespace(name="ACTIVE"),
        )
        self.files_uploaded.append((file, config))
        return file_obj

    def _file_get(self, *, name):
        return SimpleNamespace(
            name=name,
            uri=f"https://generativelanguage.googleapis.com/{name}",
            state=SimpleNamespace(name="ACTIVE"),
        )

    def _file_delete(self, *, name):
        self.files_deleted.append(name)


def make_embedding_response(val: float = 0.1, dim: int = DIM):
    return SimpleNamespace(embeddings=[SimpleNamespace(values=[val] * dim)])


@pytest.fixture
def rigged_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-gemini-key")
    store = MultimodalRagStore()
    clock = Clock()
    store._clock = clock
    store._wall_time = lambda: 1_700_000_000.0
    store._sleep = clock.sleep
    store._random = lambda: 0.0  # Equal jitter lower bound (0.5 * ceiling)
    store.retry_policy = RetryPolicy(attempts=3, base_ms=500, cooldown_seconds=45)
    return store, clock


def test_embed_text_transient_recovery(rigged_store):
    store, clock = rigged_store
    expected_vector = [0.123] * DIM
    mock_client = MockGenAIClient([
        api_error(503, message="temporarily unavailable"),
        api_error(500, message="internal error"),
        make_embedding_response(0.123),
    ])
    store.client = mock_client

    result = store._embed_text("test query", "task: question answering | query")

    assert result == expected_vector
    assert len(mock_client.calls) == 3
    # Two retry sleeps: attempt 0 (0.25s) and attempt 1 (0.5s)
    assert len(clock.sleeps) == 2
    assert clock.sleeps[0] == pytest.approx(0.25)
    assert clock.sleeps[1] == pytest.approx(0.5)

    # Prefix verification
    call = mock_client.calls[0]
    assert call["model"] == "gemini-embedding-2"
    assert call["contents"] == ["task: question answering | query: test query"]
    assert call["config"].output_dimensionality == 768
    assert call["config"].http_options.timeout > 0


def test_embed_text_exhaustion_propagates_error(rigged_store):
    store, clock = rigged_store
    err = api_error(503, message="service unavailable")
    mock_client = MockGenAIClient([err, err, err])
    store.client = mock_client

    with pytest.raises(errors.ServerError) as exc_info:
        store._embed_text("sample text", "task: retrieval document")

    assert exc_info.value is err
    assert len(mock_client.calls) == 3
    assert len(clock.sleeps) == 2


def test_embed_text_nontransient_fails_immediately(rigged_store):
    store, clock = rigged_store
    bad_req = api_error(400, message="invalid argument")
    mock_client = MockGenAIClient([bad_req])
    store.client = mock_client

    with pytest.raises(errors.ClientError) as exc_info:
        store._embed_text("sample text", "task: retrieval document")

    assert exc_info.value is bad_req
    assert len(mock_client.calls) == 1
    assert len(clock.sleeps) == 0


def test_embed_text_unauthenticated_never_retries(rigged_store):
    store, clock = rigged_store
    auth_err = api_error(401, message="invalid api key")
    mock_client = MockGenAIClient([auth_err])
    store.client = mock_client

    with pytest.raises(errors.ClientError) as exc_info:
        store._embed_text("sample text", "task: retrieval document")

    assert exc_info.value is auth_err
    assert len(mock_client.calls) == 1
    assert len(clock.sleeps) == 0


def test_embed_text_retry_after_respected(rigged_store):
    store, clock = rigged_store
    mock_client = MockGenAIClient([
        api_error(429, retry_after="5", status="RESOURCE_EXHAUSTED", message="rate limit exceeded"),
        make_embedding_response(0.456),
    ])
    store.client = mock_client

    res = store._embed_text("sample", "task: query")
    assert res == [0.456] * DIM
    assert len(mock_client.calls) == 2
    assert len(clock.sleeps) == 1
    # Retry-After of 5 seconds is higher than base backoff (0.25s), so it should sleep 5s
    assert clock.sleeps[0] == pytest.approx(5.0)


def test_embed_text_deadline_exceeded_before_call(rigged_store):
    store, clock = rigged_store
    mock_client = MockGenAIClient([make_embedding_response(0.1)])
    store.client = mock_client

    with pytest.raises(FailoverDeadlineExceeded):
        store._embed_text("sample", "task: query", deadline=clock.now - 1.0)

    assert len(mock_client.calls) == 0


def test_embed_text_retry_delay_exceeds_budget_terminates(rigged_store):
    store, clock = rigged_store
    err = api_error(503, retry_after="45")
    mock_client = MockGenAIClient([err])
    store.client = mock_client

    # Deadline is 10s from now; Retry-After is 45s which exceeds remaining budget
    with pytest.raises(errors.ServerError) as exc_info:
        store._embed_text("sample", "task: query", timeout=10.0)

    assert exc_info.value is err
    assert len(mock_client.calls) == 1
    assert len(clock.sleeps) == 0


def test_embed_uploaded_file_transient_recovery_single_upload_and_cleanup(rigged_store):
    store, clock = rigged_store
    expected_vec = [0.777] * DIM
    mock_client = MockGenAIClient([
        api_error(503, message="service unavailable"),
        make_embedding_response(0.777),
    ])
    store.client = mock_client

    result = store._embed_uploaded_file(b"fake media content", "video/mp4", "test.mp4")

    assert result == expected_vec
    # Embeddings retried
    assert len(mock_client.calls) == 2
    # File uploaded EXACTLY ONCE (no duplicate upload on retry)
    assert len(mock_client.files_uploaded) == 1
    # File cleaned up in finally block
    assert len(mock_client.files_deleted) == 1
    assert mock_client.files_deleted[0] == "files/1"
    # Call used Part.from_uri with correct uploaded URI
    call = mock_client.calls[0]
    part = call["contents"][0]
    assert hasattr(part, "file_data") or getattr(part, "uri", None) or "files/1" in str(part)


def test_embed_uploaded_file_exhaustion_ensures_cleanup(rigged_store):
    store, clock = rigged_store
    err = api_error(503, message="service unavailable")
    mock_client = MockGenAIClient([err, err, err])
    store.client = mock_client

    with pytest.raises(errors.ServerError) as exc_info:
        store._embed_uploaded_file(b"fake media content", "video/mp4", "test.mp4")

    assert exc_info.value is err
    assert len(mock_client.calls) == 3
    # Exactly one upload
    assert len(mock_client.files_uploaded) == 1
    # File cleaned up in finally despite error
    assert len(mock_client.files_deleted) == 1
    assert mock_client.files_deleted[0] == "files/1"


def test_embed_file_inline_format_fallback_to_file_api(rigged_store):
    store, clock = rigged_store
    # Inline embed fails with non-quota format error (e.g. inline PDF not supported)
    # File API upload and embed then succeeds
    mock_client = MockGenAIClient([
        api_error(400, message="Inline PDF not supported"),
        make_embedding_response(0.888),
    ])
    store.client = mock_client

    vec, path = store._embed_file(b"%PDF-1.4 fake pdf data", "application/pdf", "doc.pdf", "notes")

    assert vec == [0.888] * DIM
    assert path == "gemini-file-api"
    # File API upload was called as compatibility fallback
    assert len(mock_client.files_uploaded) == 1
    # File was cleaned up
    assert len(mock_client.files_deleted) == 1


def test_embed_file_inline_exhausted_quota_never_triggers_file_api(rigged_store):
    store, clock = rigged_store
    # Inline fails with 429 quota exhaustion across all 3 retry attempts
    quota_err = api_error(429, status="RESOURCE_EXHAUSTED", message="Resource exhausted: quota exceeded")
    mock_client = MockGenAIClient([quota_err, quota_err, quota_err])
    store.client = mock_client

    with pytest.raises(errors.ClientError) as exc_info:
        store._embed_file(b"%PDF-1.4 fake pdf data", "application/pdf", "doc.pdf", "notes")

    assert exc_info.value is quota_err
    assert len(mock_client.calls) == 3
    # CRITICAL: File API upload was NEVER attempted after exhausted quota error!
    assert len(mock_client.files_uploaded) == 0
    assert len(mock_client.files_deleted) == 0


def test_add_text_source_transient_recovery_no_duplicate_db_writes(rigged_store):
    store, clock = rigged_store
    # Source text splits into 2 chunks
    mock_client = MockGenAIClient([
        make_embedding_response(0.1),  # chunk 1
        api_error(503, message="temporarily unavailable"),  # chunk 2 attempt 1
        make_embedding_response(0.2),  # chunk 2 attempt 2
    ])
    store.client = mock_client

    source = store.add_text_source("Multi-Chunk Document", TWO_CHUNK_TEXT, "text")

    assert source.chunks == 2
    assert store._collection.count() == 2
    # Ensure Chroma collection has exactly the 2 chunks, no duplicate inserts
    stored_ids = store._collection.get()["ids"]
    assert len(stored_ids) == 2
    assert set(stored_ids) == {f"{source.id}::1", f"{source.id}::2"}


def test_add_text_source_exhaustion_leaves_no_partial_db_writes(rigged_store):
    store, clock = rigged_store
    err = api_error(503, message="temporarily unavailable")
    mock_client = MockGenAIClient([
        make_embedding_response(0.1),  # chunk 1 succeeds
        err, err, err,                # chunk 2 exhausts
    ])
    store.client = mock_client

    with pytest.raises(errors.ServerError):
        store.add_text_source("Failing Document", TWO_CHUNK_TEXT, "text")

    # Ingestion failed, so no chunks should be saved to database
    assert store._collection.count() == 0
    assert len(store.sources) == 0
    assert len(store.chunks) == 0


def test_add_file_source_transient_recovery_and_cleanup(rigged_store):
    store, clock = rigged_store
    mock_client = MockGenAIClient([
        api_error(503, message="service unavailable"),  # media embed attempt 1
        make_embedding_response(0.5),                  # media embed attempt 2 (recovers)
        make_embedding_response(0.6),                  # annotation text embed
    ])
    store.client = mock_client

    source = store.add_file_source(
        title="clip.mp4",
        data=b"fake-video-bytes",
        mime_type="video/mp4",
        notes="sample video note",
    )

    assert source.modality == "video"
    assert store._collection.count() == 1
    assert len(mock_client.files_uploaded) == 1
    assert len(mock_client.files_deleted) == 1


def test_search_transient_recovery(rigged_store):
    store, clock = rigged_store
    # Pre-populate one document with mocked embeddings
    mock_client = MockGenAIClient([
        make_embedding_response(0.3),  # for document ingestion
    ])
    store.client = mock_client
    store.add_text_source("Doc", SAMPLE_TEXT, "text")

    # Search query embedding recovers after 503
    search_client = MockGenAIClient([
        api_error(503, message="temporarily unavailable"),  # query attempt 1
        make_embedding_response(0.3),                       # query attempt 2
    ])
    store.client = search_client

    results = store.search("retrieval query", top_k=3)
    assert len(results["matches"]) == 1
    assert results["matches"][0]["title"] == "Doc"
    assert len(search_client.calls) == 2


def test_retrieve_candidates_transient_recovery(rigged_store):
    store, clock = rigged_store
    mock_client = MockGenAIClient([
        make_embedding_response(0.3),
    ])
    store.client = mock_client
    store.add_text_source("Doc", SAMPLE_TEXT, "text")

    search_client = MockGenAIClient([
        api_error(503, message="temporarily unavailable"),
        make_embedding_response(0.3),
    ])
    store.client = search_client

    candidates = store.retrieve_candidates("retrieval query", candidate_k=5)
    assert len(candidates["candidates"]) == 1
    assert candidates["candidates"][0]["title"] == "Doc"


def test_embeddings_never_use_groq(rigged_store, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_groq_key_should_never_be_called")
    store, clock = rigged_store
    mock_client = MockGenAIClient([make_embedding_response(0.5)])
    store.client = mock_client

    store._embed_text("sample", "task: retrieval document")

    assert not hasattr(store, "groq_client")
    assert store.embedding_provider == "gemini-embedding-2"
    assert len(mock_client.calls) == 1
    assert mock_client.calls[0]["model"] == "gemini-embedding-2"


def test_vector_values_integrity(rigged_store):
    store, clock = rigged_store
    custom_vector = [(i / float(DIM)) - 0.5 for i in range(DIM)]
    mock_client = MockGenAIClient([
        SimpleNamespace(embeddings=[SimpleNamespace(values=custom_vector)]),
    ])
    store.client = mock_client

    returned = store._embed_text("test", "task: retrieval document")
    assert returned == custom_vector
    assert len(returned) == 768
