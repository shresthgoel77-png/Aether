"""Offline integration contracts for router/reranker/verifier text failover."""

import json
import threading
from types import SimpleNamespace

import pytest
from google.genai import errors

import failover
import groq_client
import query_router
import reranker
import verifier
from groq_client import GroqClientWrapper


CANDIDATES = [
    {"id": "a", "source_id": "source-a", "text": "first evidence", "similarity": 0.9},
    {"id": "b", "source_id": "source-b", "text": "second evidence", "similarity": 0.8},
]
PAYLOADS = {
    "router": {"strategy": "COMPLEX", "reason": "several facts", "subqueries": []},
    "reranker": {"results": [{"id": "a", "relevance": 0.1}, {"id": "b", "relevance": 0.9}]},
    "verifier": {
        "grounded": True, "score": 1.0,
        "claims": [{"claim": "answer", "supported": True, "evidence_ids": ["b"]}],
        "unsupported_claims": [],
    },
}
STAGES = [
    ("router", query_router, query_router.QueryRouter, query_router.RouterTimeoutError, 0.0),
    ("reranker", reranker, reranker.GeminiReranker, reranker.RerankTimeoutError, 0.1),
    ("verifier", verifier, verifier.GeminiVerifier, verifier.VerifierTimeoutError, 0.0),
]


def api_error(code):
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"message": "provider failure"}})


class Gemini:
    def __init__(self, *outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        outcome = next(self.outcomes)
        if callable(outcome):
            outcome = outcome()
        if isinstance(outcome, BaseException):
            raise outcome
        return SimpleNamespace(text=outcome)


class GroqSDK:
    def __init__(self, *outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = next(self.outcomes)
        if callable(outcome):
            outcome = outcome()
        if isinstance(outcome, BaseException):
            raise outcome
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=outcome),
        )])


@pytest.fixture(autouse=True)
def isolate_configuration(monkeypatch):
    for key in ("GOOGLE_API_KEY", "GROQ_API_KEY", "GROQ_FAILOVER_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GEMINI_RETRY_ATTEMPTS", "3")
    monkeypatch.setenv("GEMINI_RETRY_BASE_MS", "0")
    monkeypatch.setenv("GEMINI_COOLDOWN_SECONDS", "45")
    monkeypatch.setattr(failover, "_TEXT_COOLDOWN", failover.GeminiTextCooldown())
    monkeypatch.setattr(groq_client, "_default_wrapper", None)


@pytest.fixture(params=STAGES, ids=[stage[0] for stage in STAGES])
def stage(request):
    name, module, cls, timeout_error, temperature = request.param
    return SimpleNamespace(
        name=name, module=module, cls=cls, timeout_error=timeout_error,
        temperature=temperature, text=json.dumps(PAYLOADS[name]),
    )


def run_stage(stage, instance):
    if stage.name == "router":
        return instance.classify("question")
    if stage.name == "reranker":
        return reranker.rerank_and_select(instance, "question", CANDIDATES, final_k=1)
    return verifier.run_verification(instance, "question", "answer", CANDIDATES, citations=["b"])


def assert_success(stage, result):
    if stage.name == "router":
        assert result["strategy"] == "COMPLEX" and result["fell_back"] is False
        assert not result.get("error")
    elif stage.name == "reranker":
        assert result["used_reranking"] is True and result["fallback"] is False
        assert result["evidence"][0]["id"] == "b"
        assert result["evidence"][0]["relevance"] == 0.9
    else:
        assert result["unavailable"] is False and result["grounded"] is True
        assert result["score"] == 1.0


def assert_degraded(stage, result):
    if stage.name == "router":
        assert result["strategy"] == "STANDARD" and result["fell_back"] is True
    elif stage.name == "reranker":
        assert result["used_reranking"] is False and result["fallback"] is True
        assert result["evidence"][0]["id"] == "a"
        assert result["evidence"][0]["relevance"] is None
    else:
        assert result["unavailable"] is True
        assert result["grounded"] is None and result["score"] is None


def wrapper(sdk, *, enabled=True):
    return GroqClientWrapper(client=sdk, failover_enabled=enabled)


def expire_worker_on_join(stage, instance, monkeypatch, entered):
    """Expire a fake clock after the worker reaches the boundary under test."""
    class Clock:
        now = 100.0

        def __call__(self):
            return self.now

    clock = Clock()

    class Worker(threading.Thread):
        def join(self, timeout=None):
            assert entered.wait(2)
            clock.now += instance.timeout + 1

    monkeypatch.setattr(stage.module, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(stage.module, "threading", SimpleNamespace(
        Thread=Worker, Event=threading.Event, local=threading.local,
    ))
    instance._failover.clock = clock
    instance._failover.cooldown = failover.GeminiTextCooldown(clock=clock)


def test_successful_handoff_preserves_network_contract_and_result_semantics(stage, monkeypatch):
    monkeypatch.setenv(f"GROQ_{stage.name.upper()}_MODEL", f"secondary-{stage.name}")
    primary, secondary = Gemini(stage.text), GroqSDK(api_error(429))
    instance = stage.cls(primary, timeout=20, groq_client=wrapper(secondary))
    assert_success(stage, run_stage(stage, instance))
    assert instance.client is primary
    assert len(primary.calls) == len(secondary.calls) == 1
    gemini_call, groq_call = primary.calls[0], secondary.calls[0]
    config = gemini_call["config"]
    assert gemini_call["model"] == instance.model
    assert config.temperature == stage.temperature
    assert config.response_mime_type == "application/json"
    assert config.response_schema == stage.module.RESPONSE_SCHEMA
    assert 0 < config.http_options.timeout <= 20000
    assert config.http_options.retry_options.attempts == 1
    assert groq_call["model"] == f"secondary-{stage.name}"
    assert groq_call["temperature"] == stage.temperature
    assert groq_call["response_format"] == {"type": "json_object"}
    assert groq_call["messages"][-1]["content"] == gemini_call["contents"][0]
    assert json.dumps(stage.module.RESPONSE_SCHEMA, indent=2) in groq_call["messages"][0]["content"]
    assert 0 < groq_call["timeout"] <= instance.timeout


def test_groq_success_keeps_gemini_unused(stage):
    primary, secondary = Gemini(stage.text), GroqSDK(stage.text)
    instance = stage.cls(primary, groq_client=wrapper(secondary))
    assert_success(stage, run_stage(stage, instance))
    assert not primary.calls and len(secondary.calls) == 1


def test_groq_transient_failure_hands_off_to_gemini(stage):
    primary = Gemini(stage.text)
    secondary = GroqSDK(api_error(503))
    instance = stage.cls(primary, groq_client=wrapper(secondary))
    assert_success(stage, run_stage(stage, instance))
    assert len(primary.calls) == len(secondary.calls) == 1
    assert all(call["config"].http_options.retry_options.attempts == 1 for call in primary.calls)


def test_shared_cooldown_skips_gemini_across_all_three_stages():
    primary = Gemini()
    secondary = GroqSDK(*(json.dumps(PAYLOADS[item[0]]) for item in STAGES))
    groq = wrapper(secondary)
    failover._TEXT_COOLDOWN.open(
        "shared-text-model", f"injected-client:{id(primary)}", 45,
    )
    for name, module, cls, timeout_error, temperature in STAGES:
        stage = SimpleNamespace(name=name)
        instance = cls(primary, model="shared-text-model", groq_client=groq)
        assert_success(stage, run_stage(stage, instance))
        assert instance.client is primary
    assert not primary.calls and len(secondary.calls) == 3


@pytest.mark.parametrize("different", ["model", "credential"])
def test_cooldown_does_not_skip_unrelated_gemini_configuration(stage, different):
    primary, secondary = Gemini(api_error(429), stage.text), GroqSDK(
        api_error(503), api_error(503),
    )
    groq = wrapper(secondary)
    first = stage.cls(primary, model="first-model", groq_client=groq)
    assert_degraded(stage, run_stage(stage, first))
    other_primary = primary if different == "model" else Gemini(stage.text)
    model = "other-model" if different == "model" else "first-model"
    other = stage.cls(other_primary, model=model, groq_client=groq)
    assert_success(stage, run_stage(stage, other))
    assert len(secondary.calls) == 2
    assert len(other_primary.calls) == (2 if different == "model" else 1)


def test_groq_only_configuration_updates_availability_and_internal_guard(stage):
    secondary = GroqSDK(stage.text)
    instance = stage.cls(groq_client=wrapper(secondary))
    assert instance.client is None and instance.available is True
    assert_success(stage, run_stage(stage, instance))
    assert instance.client is None and len(secondary.calls) == 1


def test_groq_only_default_configuration_uses_existing_client_factory(stage, monkeypatch):
    secondary = GroqSDK(stage.text)
    monkeypatch.setenv("GROQ_FAILOVER_ENABLED", "true")
    monkeypatch.setenv("GROQ_API_KEY", "test-secondary-key")
    monkeypatch.setattr(groq_client, "Groq", lambda **kwargs: secondary)
    instance = stage.cls()
    assert instance.available is True and instance.client is None
    assert_success(stage, run_stage(stage, instance))
    assert len(secondary.calls) == 1


def test_both_providers_absent_retain_current_unavailable_behavior(stage):
    instance = stage.cls()
    assert instance.available is False and instance.client is None
    assert_degraded(stage, run_stage(stage, instance))
    with pytest.raises(RuntimeError, match="No text provider configured"):
        instance._generate_with_timeout("prompt")


def test_disabled_groq_does_not_make_injected_sdk_available(stage):
    secondary = GroqSDK()
    instance = stage.cls(groq_client=wrapper(secondary, enabled=False))
    assert instance.available is False
    assert_degraded(stage, run_stage(stage, instance))
    assert not secondary.calls


@pytest.mark.parametrize("payload", ["invalid JSON", '{"wrong": "schema"}'])
@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_invalid_provider_output_uses_existing_stage_validation(stage, payload, provider):
    primary = Gemini(payload if provider == "gemini" else stage.text)
    secondary = GroqSDK(api_error(503) if provider == "gemini" else payload)
    instance = stage.cls(primary, groq_client=wrapper(secondary))
    if provider == "groq":
        assert_success(stage, run_stage(stage, instance))
    else:
        assert_degraded(stage, run_stage(stage, instance))
    assert len(primary.calls) == 1
    assert len(secondary.calls) == 1


@pytest.mark.parametrize("code,attempts", [(429, 1), (503, 3)])
def test_both_provider_failure_preserves_stage_fallback_and_never_loops(stage, code, attempts):
    primary = Gemini(*(api_error(code) for _ in range(attempts)))
    secondary = GroqSDK(api_error(503))
    instance = stage.cls(primary, groq_client=wrapper(secondary))
    assert_degraded(stage, run_stage(stage, instance))
    assert len(primary.calls) == attempts and len(secondary.calls) == 1


@pytest.mark.parametrize("error", [api_error(401), api_error(400), ValueError("invalid arguments")])
def test_permanent_gemini_fallback_errors_degrade_after_groq_failure(stage, error):
    primary, secondary = Gemini(error), GroqSDK(api_error(503))
    instance = stage.cls(primary, groq_client=wrapper(secondary))
    assert_degraded(stage, run_stage(stage, instance))
    assert len(primary.calls) == len(secondary.calls) == 1


@pytest.mark.parametrize("groq_only", [False, True])
def test_single_prompt_monkeypatch_remains_compatible(stage, groq_only):
    instance = stage.cls(None if groq_only else object(), groq_client=wrapper(GroqSDK()))
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return stage.text

    instance._client_generate = generate
    assert_success(stage, run_stage(stage, instance))
    assert len(prompts) == 1


def test_retries_and_fallback_share_absolute_stage_budget(stage, monkeypatch):
    class Clock:
        now = 100.0

        def __call__(self):
            return self.now

    clock = Clock()

    def groq_failure():
        clock.now += 4
        return api_error(503)

    def gemini_retry():
        clock.now += 0.5
        return api_error(503)

    primary, secondary = Gemini(gemini_retry, stage.text), GroqSDK(groq_failure)
    instance = stage.cls(primary, timeout=20, groq_client=wrapper(secondary))
    monkeypatch.setattr(stage.module, "time", SimpleNamespace(monotonic=clock))
    instance._failover.clock = clock
    instance._failover.cooldown = failover.GeminiTextCooldown(clock=clock)
    assert_success(stage, run_stage(stage, instance))
    assert [call["config"].http_options.timeout for call in primary.calls] == [16000, 15500]
    assert secondary.calls[0]["timeout"] == 10


def test_timed_out_gemini_worker_cannot_start_later_provider_calls(stage, monkeypatch):
    primary, secondary = Gemini(stage.text), GroqSDK(api_error(503))
    instance = stage.cls(primary, timeout=20, groq_client=wrapper(secondary, enabled=False))
    original = instance._client_generate
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def delayed(prompt):
        entered.set()
        release.wait()
        try:
            return original(prompt)
        finally:
            finished.set()

    instance._client_generate = delayed
    expire_worker_on_join(stage, instance, monkeypatch, entered)
    try:
        result = run_stage(stage, instance)
        assert entered.is_set()
        assert_degraded(stage, result)
        assert "timed out" in result["reason"].lower()
    finally:
        release.set()
        assert finished.wait(2)
    assert not primary.calls and not secondary.calls


def test_inflight_gemini_failure_after_stage_timeout_cannot_hand_off(stage, monkeypatch):
    release, entered = threading.Event(), threading.Event()
    finished = threading.Event()

    def late_failure():
        entered.set()
        release.wait()
        return api_error(429)

    primary, secondary = Gemini(late_failure), GroqSDK(api_error(503))
    instance = stage.cls(primary, timeout=20, groq_client=wrapper(secondary))
    original = instance._client_generate

    def generate(prompt):
        try:
            return original(prompt)
        finally:
            finished.set()

    instance._client_generate = generate
    expire_worker_on_join(stage, instance, monkeypatch, entered)
    try:
        result = run_stage(stage, instance)
        assert entered.is_set()
        assert_degraded(stage, result)
        assert "timed out" in result["reason"].lower()
    finally:
        release.set()
        assert finished.wait(2)
    assert len(primary.calls) == len(secondary.calls) == 1


def test_groq_only_short_deadline_does_not_get_clamped_up(stage):
    secondary = GroqSDK(stage.text)
    instance = stage.cls(timeout=0.05, groq_client=wrapper(secondary))
    assert_degraded(stage, run_stage(stage, instance))
    assert not secondary.calls


def test_helper_deadline_errors_keep_stage_timeout_exception_type(stage, monkeypatch):
    instance = stage.cls(object())

    def expired(*args, **kwargs):
        raise failover.FailoverDeadlineExceeded("expired")

    monkeypatch.setattr(instance._failover, "generate_text", expired)
    with pytest.raises(stage.timeout_error):
        instance._generate_with_timeout("prompt")
