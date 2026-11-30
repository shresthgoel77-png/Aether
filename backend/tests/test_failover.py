"""Offline failover contract tests: fake clocks/clients, no paid provider calls."""

import asyncio
import builtins
import importlib
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from email.utils import formatdate
from types import SimpleNamespace

import groq
import httpx
import pytest
from google.genai import errors

import failover
from failover import (
    FailoverCancelled, FailoverDeadlineExceeded, GeminiTextCooldown,
    GeminiTextFailover, RetryPolicy, is_transient_error, retry_after_seconds,
)
from groq_client import GroqClientWrapper


class Clock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.advance(seconds)


def api_error(code, *, retry_after=None, status=None, message="provider error"):
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    response = httpx.Response(code, headers=headers, request=httpx.Request("POST", "https://example.test"))
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"status": status, "message": message}}, response)


class Gemini:
    def __init__(self, *outcomes):
        self.outcomes = iter(outcomes)
        self.timeouts = []

    def __call__(self, *, timeout):
        self.timeouts.append(timeout)
        outcome = next(self.outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome() if callable(outcome) else outcome


class Groq:
    def __init__(self, *, enabled=True, available=True, outcome="groq text"):
        self.enabled, self.available, self.outcome = enabled, available, outcome
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome() if callable(self.outcome) else self.outcome


@pytest.fixture
def rig():
    clock, secondary = Clock(), Groq()
    cooldown = GeminiTextCooldown(clock=clock)
    helper = GeminiTextFailover(
        groq_client=secondary, policy=RetryPolicy(), cooldown=cooldown,
        clock=clock, sleep=clock.sleep, random_fn=lambda: 0,
        wall_time=lambda: 1_700_000_000,
    )
    return helper, clock, secondary, cooldown


def generate(helper, gemini, **kwargs):
    return helper.generate_text(
        gemini, prompt="question", model=kwargs.pop("model", "gemini-text"),
        credential_context=kwargs.pop("credential_context", "test-credential"), **kwargs,
    )


@pytest.mark.parametrize("code", [408, 429, 500, 502, 503, 504])
def test_structured_transient_codes(code):
    assert is_transient_error(api_error(code))


@pytest.mark.parametrize("code", [400, 401, 403, 404, 409, 422, 501, 505])
def test_nontransient_codes_override_transient_prose(code):
    assert not is_transient_error(api_error(code, message="too many requests; service unavailable"))


@pytest.mark.parametrize("exc", [
    httpx.ConnectError("connection"), httpx.ConnectTimeout("connect"),
    httpx.ReadTimeout("read"), httpx.WriteTimeout("write"),
    httpx.RemoteProtocolError("peer disconnected"),
    ConnectionResetError(), TimeoutError(),
    RuntimeError("429 RESOURCE_EXHAUSTED"), RuntimeError("rate limit exceeded"),
    RuntimeError("service temporarily unavailable"),
])
def test_transport_and_narrow_legacy_errors(exc):
    assert is_transient_error(exc)


@pytest.mark.parametrize("exc", [
    ValueError("service unavailable"), TypeError("too many requests"),
    AttributeError("rate limit exceeded"), KeyError("resource_exhausted"),
    AssertionError("request timed out"), ZeroDivisionError("service unavailable"),
    RuntimeError("invalid API key; service unavailable"),
    RuntimeError("invalid request; too many requests"),
    RuntimeError("safety refusal; request timed out"),
    RuntimeError("blocked for safety"), RuntimeError("unexpected internal failure"),
    RuntimeError("timeout field missing"), RuntimeError("429 items in results"),
    CancelledError(), asyncio.CancelledError(), FailoverDeadlineExceeded(),
])
def test_permanent_programming_and_cancellation_errors(exc):
    assert not is_transient_error(exc)


@pytest.mark.parametrize("status", ["SAFETY", "PROHIBITED_CONTENT", "INVALID_ARGUMENT", "UNAUTHENTICATED"])
def test_structured_refusal_overrides_http_code(status):
    assert not is_transient_error(api_error(503, status=status))


def test_structured_status_attributes():
    exc = RuntimeError("do not classify this prose")
    exc.status_code = "429"
    assert is_transient_error(exc)
    exc.status_code = 403
    assert not is_transient_error(exc)
    del exc.status_code
    exc.status = "RESOURCE_EXHAUSTED"
    assert failover.status_code(exc) == 429


def test_groq_sdk_exception_types():
    request = httpx.Request("POST", "https://example.test")
    assert is_transient_error(groq.APIConnectionError(request=request))
    assert is_transient_error(groq.APITimeoutError(request=request))
    for cls, code, transient in [
        (groq.RateLimitError, 429, True), (groq.InternalServerError, 503, True),
        (groq.AuthenticationError, 401, False), (groq.PermissionDeniedError, 403, False),
        (groq.BadRequestError, 400, False),
    ]:
        exc = cls("service unavailable", response=httpx.Response(code, request=request), body={})
        assert is_transient_error(exc) is transient


def test_optional_sdk_transports():
    for module_name, error_name in [("httpx2", "ConnectError"), ("aiohttp", "ClientConnectionError")]:
        module = pytest.importorskip(module_name)
        assert is_transient_error(getattr(module, error_name)("connection failed"))


@pytest.mark.parametrize("header,expected", [
    ("0", 0), ("12", 12), (" 7 ", 7), ("-1", None), ("1.5", None),
    ("nan", None), ("inf", None), ("tomorrow", None), ("", None),
    ("9" * 400, None),
    (formatdate(1_700_000_006, usegmt=True), 6),
    (formatdate(1_699_999_999, usegmt=True), None),
])
def test_retry_after(header, expected):
    assert retry_after_seconds(api_error(503, retry_after=header), wall_time=lambda: 1_700_000_000) == expected


def test_retry_after_plain_headers_and_missing_response():
    exc = RuntimeError()
    exc.headers = {"rEtRy-AfTeR": "2"}
    assert retry_after_seconds(exc) == 2
    assert retry_after_seconds(RuntimeError()) is None


def test_environment_defaults_and_overrides(monkeypatch):
    for key in ("GEMINI_RETRY_ATTEMPTS", "GEMINI_RETRY_BASE_MS", "GEMINI_COOLDOWN_SECONDS"):
        monkeypatch.delenv(key, raising=False)
    assert RetryPolicy.from_env() == RetryPolicy(attempts=3, base_ms=500, cooldown_seconds=45)
    monkeypatch.setenv("GEMINI_RETRY_ATTEMPTS", "1")
    monkeypatch.setenv("GEMINI_RETRY_BASE_MS", "100")
    monkeypatch.setenv("GEMINI_COOLDOWN_SECONDS", "20")
    assert RetryPolicy.from_env() == RetryPolicy(attempts=1, base_ms=100, cooldown_seconds=20)


@pytest.mark.parametrize("kwargs", [
    {"attempts": 0}, {"attempts": True}, {"attempts": 1.5}, {"base_ms": -1},
    {"base_ms": float("inf")}, {"cooldown_seconds": float("nan")},
    {"fallback_reserve_seconds": 0.5},
])
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


def test_gemini_success_never_calls_groq(rig):
    helper, clock, secondary, _ = rig
    gemini = Gemini("primary text")
    assert generate(helper, gemini) == "primary text"
    assert gemini.timeouts == [25]
    assert not secondary.calls and not clock.sleeps


def test_three_total_attempts_and_exponential_jitter(rig):
    helper, clock, secondary, _ = rig
    gemini = Gemini(api_error(503), api_error(500), api_error(502))
    assert generate(helper, gemini) == "groq text"
    assert len(gemini.timeouts) == 3
    assert sum(clock.sleeps) == pytest.approx(0.25 + 0.5)
    assert gemini.timeouts == pytest.approx([25, 24.75, 24.25])
    assert secondary.calls[0][1]["timeout"] == pytest.approx(29.25)


def test_injected_randomness_changes_backoff(rig):
    helper, clock, _, _ = rig
    helper.random = lambda: 1
    assert generate(helper, Gemini(api_error(503), "ok")) == "ok"
    assert sum(clock.sleeps) == pytest.approx(0.5)


def test_retry_after_is_lower_bound_not_shortened(rig):
    helper, clock, _, _ = rig
    assert generate(helper, Gemini(api_error(503, retry_after="2"), "ok")) == "ok"
    assert sum(clock.sleeps) == pytest.approx(2)


@pytest.mark.parametrize("enabled,available", [(False, True), (True, False), (False, False)])
def test_disabled_or_unconfigured_groq_preserves_gemini_retries(rig, enabled, available):
    helper, clock, secondary, cooldown = rig
    secondary.enabled, secondary.available = enabled, available
    error = api_error(429)
    gemini = Gemini(error, error, error)
    with pytest.raises(errors.ClientError) as raised:
        generate(helper, gemini)
    assert raised.value is error and len(gemini.timeouts) == 3
    assert gemini.timeouts[0] == 30
    assert sum(clock.sleeps) == pytest.approx(0.75)
    assert not secondary.calls
    assert cooldown.remaining("gemini-text", "test-credential") == 0


@pytest.mark.parametrize("error", [api_error(429), RuntimeError("429 RESOURCE_EXHAUSTED")])
def test_429_immediate_handoff_and_cooldown_across_stages(rig, error):
    helper, clock, secondary, cooldown = rig
    gemini = Gemini(error)
    assert generate(helper, gemini, stage="router") == "groq text"
    assert len(gemini.timeouts) == 1 and not clock.sleeps
    assert cooldown.remaining("gemini-text", "test-credential") == 45
    never = Gemini()
    assert generate(helper, never, stage="verifier") == "groq text"
    assert not never.timeouts
    assert [kwargs["stage"] for _, kwargs in secondary.calls] == ["router", "verifier"]
    clock.advance(45)
    assert generate(helper, Gemini("recovered")) == "recovered"


def test_429_retry_after_extends_cooldown(rig):
    helper, _, _, cooldown = rig
    generate(helper, Gemini(api_error(429, retry_after="90")))
    assert cooldown.remaining("gemini-text", "test-credential") == 90


def test_cooldown_isolated_by_model_and_credential_and_ignores_wall_clock(rig):
    helper, _, _, cooldown = rig
    generate(helper, Gemini(api_error(429)))
    helper.wall_time = lambda: -1e10
    assert generate(helper, Gemini("new model"), model="another-model") == "new model"
    assert generate(helper, Gemini("new key"), credential_context="rotated") == "new key"
    assert cooldown.remaining("gemini-text", "test-credential") == 45
    assert "test-credential" not in repr(cooldown._until)


def test_existing_cooldown_does_not_block_gemini_when_groq_becomes_unavailable(rig):
    helper, _, secondary, _ = rig
    generate(helper, Gemini(api_error(429)))
    secondary.available = False
    assert generate(helper, Gemini("primary still works")) == "primary still works"


def test_cooldown_shared_across_helpers(rig):
    helper, clock, secondary, cooldown = rig
    generate(helper, Gemini(api_error(429)))
    other = GeminiTextFailover(groq_client=secondary, cooldown=cooldown, clock=clock)
    never = Gemini()
    assert generate(other, never) == "groq text"
    assert not never.timeouts


def test_cooldown_concurrent_updates_cannot_shorten_expiry():
    clock = Clock()
    cooldown = GeminiTextCooldown(clock=clock)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda seconds: cooldown.open("model", "key", seconds), range(1, 100)))
    assert cooldown.remaining("model", "key") == 99
    clock.advance(99)
    assert cooldown.remaining("model", "key") == 0


@pytest.mark.parametrize("exc", [api_error(401), api_error(400), RuntimeError("safety refusal"), TypeError("bad argument")])
def test_permanent_errors_neither_retry_nor_fall_back(rig, exc):
    helper, clock, secondary, _ = rig
    gemini = Gemini(exc)
    with pytest.raises(type(exc)) as raised:
        generate(helper, gemini)
    assert raised.value is exc and len(gemini.timeouts) == 1
    assert not clock.sleeps and not secondary.calls


def test_groq_error_propagates_once_without_loop(rig):
    helper, _, secondary, _ = rig
    secondary.outcome = api_error(503)
    gemini = Gemini(api_error(429))
    with pytest.raises(errors.ServerError) as raised:
        generate(helper, gemini)
    assert raised.value is secondary.outcome
    assert len(secondary.calls) == len(gemini.timeouts) == 1


def test_insufficient_retry_budget_hands_off_without_sleep(rig):
    helper, clock, secondary, _ = rig
    gemini = Gemini(api_error(503, retry_after="25"))
    with pytest.raises(errors.ServerError):
        generate(helper, gemini, timeout=10)
    assert gemini.timeouts == [10] and not secondary.calls
    assert not clock.sleeps


def test_no_retry_when_disabled_and_retry_after_exceeds_budget(rig):
    helper, clock, secondary, _ = rig
    secondary.enabled = False
    error = api_error(503, retry_after="60")
    gemini = Gemini(error)
    with pytest.raises(FailoverDeadlineExceeded):
        generate(helper, gemini, timeout=2)
    assert not gemini.timeouts
    assert not clock.sleeps


@pytest.mark.parametrize("outcome", ["late success", api_error(503)])
def test_expired_overall_deadline_is_terminal_even_with_fallback_reserved(rig, outcome):
    helper, clock, secondary, _ = rig

    def late():
        clock.advance(31)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    gemini = Gemini(late)
    with pytest.raises(FailoverDeadlineExceeded):
        generate(helper, gemini)
    assert len(gemini.timeouts) == 1 and not secondary.calls


def test_transport_timeout_retries_only_while_deadline_alive(rig):
    helper, _, _, _ = rig
    assert generate(helper, Gemini(httpx.ReadTimeout("provider transport timeout"), "recovered")) == "recovered"


def test_primary_sdk_timeout_can_use_reserved_fallback_budget(rig):
    helper, clock, secondary, _ = rig

    def timed_out():
        clock.advance(25)
        raise httpx.ReadTimeout("SDK timeout within overall deadline")

    gemini = Gemini(timed_out)
    assert generate(helper, gemini) == "groq text"
    assert gemini.timeouts == [25]
    assert secondary.calls[0][1]["timeout"] == 5
    assert not clock.sleeps


def test_uncooperative_provider_does_not_block_deadline_or_dispatch_fallback(rig):
    helper, clock, secondary, _ = rig
    entered, release = threading.Event(), threading.Event()
    result = []

    def blocked():
        entered.set()
        release.wait()
        return "late result"

    def run():
        try:
            generate(helper, Gemini(blocked))
        except BaseException as exc:
            result.append(exc)

    caller = threading.Thread(target=run, daemon=True)
    caller.start()
    try:
        assert entered.wait(2)
        clock.advance(31)
        caller.join(2)
        assert not caller.is_alive()
        assert len(result) == 1 and isinstance(result[0], FailoverDeadlineExceeded)
        assert not secondary.calls
    finally:
        release.set()
        caller.join(2)


def test_uncooperative_provider_can_be_cancelled_while_in_flight(rig):
    helper, _, secondary, _ = rig
    entered, release, cancel = threading.Event(), threading.Event(), threading.Event()
    result = []

    def blocked():
        entered.set()
        release.wait()
        return "late result"

    def run():
        try:
            generate(helper, Gemini(blocked), cancel_event=cancel)
        except BaseException as exc:
            result.append(exc)

    caller = threading.Thread(target=run, daemon=True)
    caller.start()
    try:
        assert entered.wait(2)
        cancel.set()
        caller.join(2)
        assert not caller.is_alive()
        assert len(result) == 1 and isinstance(result[0], FailoverCancelled)
        assert not secondary.calls
    finally:
        release.set()
        caller.join(2)


def test_shared_deadline_covers_successive_stages(rig):
    helper, clock, secondary, _ = rig
    end = clock() + 10

    def first():
        clock.advance(4)
        return "first stage"

    assert generate(helper, Gemini(first), deadline=end) == "first stage"
    next_stage = Gemini(api_error(429))
    with pytest.raises(FailoverDeadlineExceeded):
        generate(helper, next_stage, deadline=end)
    assert not next_stage.timeouts and not secondary.calls
    clock.advance(6)
    never = Gemini()
    with pytest.raises(FailoverDeadlineExceeded):
        generate(helper, never, deadline=end)
    assert not never.timeouts


@pytest.mark.parametrize("timeout", [0.5, 1.0])
def test_does_not_dispatch_groq_without_room_for_its_minimum_timeout(rig, timeout):
    helper, _, secondary, _ = rig
    gemini = Gemini(api_error(503))
    helper.policy = RetryPolicy(attempts=1)
    with pytest.raises(FailoverDeadlineExceeded):
        generate(helper, gemini, timeout=timeout)
    assert not gemini.timeouts and not secondary.calls


def test_groq_first_uses_available_budget_and_keeps_a_full_gemini_reserve(rig):
    helper, _, secondary, _ = rig
    gemini = Gemini("gemini fallback")
    secondary.outcome = api_error(503)
    assert generate(helper, gemini, timeout=11, primary_provider="groq") == "gemini fallback"
    assert secondary.calls[0][1]["timeout"] == pytest.approx(1)
    assert 10 <= gemini.timeouts[0] <= 11


def test_oversleep_cannot_start_attempt_after_overall_deadline(rig):
    helper, clock, secondary, _ = rig
    helper.sleep = lambda seconds: clock.advance(31)
    gemini = Gemini(api_error(503))
    with pytest.raises(FailoverDeadlineExceeded):
        generate(helper, gemini)
    assert len(gemini.timeouts) == 1 and not secondary.calls


def test_oversleep_past_primary_budget_preserves_fallback_reserve(rig):
    helper, clock, secondary, _ = rig
    helper.sleep = lambda seconds: clock.advance(26)
    gemini = Gemini(api_error(503))
    assert generate(helper, gemini) == "groq text"
    assert len(gemini.timeouts) == 1 and secondary.calls[0][1]["timeout"] == 4


def test_oversleep_cannot_trigger_groq_timeout_clamp(rig):
    helper, clock, secondary, _ = rig
    helper.sleep = lambda seconds: clock.advance(29.5)
    gemini = Gemini(api_error(503))
    with pytest.raises(FailoverDeadlineExceeded):
        generate(helper, gemini)
    assert len(gemini.timeouts) == 1 and not secondary.calls


@pytest.mark.parametrize("where", ["before", "during", "backoff"])
def test_cancellation_prevents_any_further_dispatch(rig, where):
    helper, clock, secondary, _ = rig
    cancel = threading.Event()
    if where == "before":
        cancel.set()

    def outcome():
        if where == "during":
            cancel.set()
        raise api_error(503)

    def sleep(seconds):
        clock.advance(seconds)
        cancel.set()

    if where == "backoff":
        helper.sleep = sleep
    gemini = Gemini(outcome)
    with pytest.raises(FailoverCancelled):
        generate(helper, gemini, cancel_event=cancel)
    assert len(gemini.timeouts) == (0 if where == "before" else 1)
    assert not secondary.calls


def test_provider_cancellation_does_not_retry(rig):
    helper, _, secondary, _ = rig
    with pytest.raises(asyncio.CancelledError):
        generate(helper, Gemini(asyncio.CancelledError()))
    assert not secondary.calls


def test_fallback_late_success_is_discarded(rig):
    helper, clock, secondary, _ = rig
    secondary.outcome = lambda: (clock.advance(31), "late")[1]
    with pytest.raises(FailoverDeadlineExceeded):
        generate(helper, Gemini(api_error(429)))
    assert len(secondary.calls) == 1


def test_actual_groq_wrapper_interface_and_options(rig):
    helper, _, _, _ = rig
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content='{"ok": true}')
        )])

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    helper.groq = GroqClientWrapper(client=sdk, failover_enabled=True)
    assert generate(helper, Gemini(api_error(429)), stage="router", groq_options={
        "system_instruction": "Return JSON", "json_mode": True,
        "model": "test-model", "max_completion_tokens": 512,
    }) == '{"ok": true}'
    assert calls[0]["timeout"] == 30
    assert calls[0]["model"] == "test-model"
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert calls[0]["max_completion_tokens"] == 512


@pytest.mark.parametrize("options", [{"timeout": 999}, {"prompt": "override"}, {"stage": "override"}])
def test_fallback_options_cannot_override_deadline_or_explicit_arguments(rig, options):
    helper, _, secondary, _ = rig
    gemini = Gemini()
    with pytest.raises(ValueError):
        generate(helper, gemini, groq_options=options)
    assert not gemini.timeouts and not secondary.calls


def test_import_independence_and_missing_optional_groq_sdk(monkeypatch):
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name in {"server", "app_state"}:
            raise AssertionError("failover must not import application state")
        if name == "groq":
            raise ImportError("SDK unavailable")
        return original_import(name, *args, **kwargs)

    # Execute under a separate module identity so existing tests' globals stay intact.
    spec = importlib.util.spec_from_file_location("isolated_failover", failover.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setattr(builtins, "__import__", guarded)
    spec.loader.exec_module(module)
    helper = module.GeminiTextFailover(groq_client=Groq(enabled=False))
    assert generate(helper, Gemini("primary")) == "primary"
