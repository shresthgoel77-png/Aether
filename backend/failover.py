"""Standalone Gemini TEXT retry/failover policy; no pipeline integration.

``GeminiTextFailover.generate_text`` accepts a Gemini text callback with a
``timeout`` keyword (seconds), plus a prompt/options for GroqClientWrapper.
Callers must disable Gemini SDK retries and apply that timeout to the request.
An optional absolute monotonic deadline can be shared across text stages.
Embeddings never use this helper or its cooldown.

Provider transport timeouts are transient while budget remains. A helper-enforced
timeout or cancellation is terminal: no further provider is dispatched. A daemon
worker bounds even an uncooperative callback; Python cannot kill that worker, so
its late result is discarded and it never performs retries or changes cooldown.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import random
import re
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from google.genai import errors as genai_errors

_TRANSPORT_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError,
                     ConnectionError, TimeoutError)
try:  # Newer google-genai releases can use httpx2 instead of httpx.
    import httpx2
except ImportError:
    pass
else:
    _TRANSPORT_ERRORS += (httpx2.TimeoutException, httpx2.NetworkError, httpx2.RemoteProtocolError)
try:  # The SDK's optional async transport has separate connection exceptions.
    from aiohttp import ClientConnectionError
except ImportError:
    pass
else:
    _TRANSPORT_ERRORS += (ClientConnectionError,)

try:  # Support both backend.failover and the existing backend-on-sys.path style.
    from .groq_client import GroqClientWrapper, MIN_TIMEOUT_SECONDS, get_default_groq_client
except ImportError:
    from groq_client import GroqClientWrapper, MIN_TIMEOUT_SECONDS, get_default_groq_client

try:
    import groq
except ImportError:  # Gemini-only operation does not require the secondary SDK.
    groq = None


class FailoverDeadlineExceeded(TimeoutError):
    """The orchestration budget expired; never retry or fail over this call."""


class FailoverCancelled(CancelledError):
    """The caller cancelled the operation; never start another provider call."""


class ProviderOutputInvalid(RuntimeError):
    """A provider returned malformed structured output."""


_TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}
_PERMANENT_STATUSES = {
    "UNAUTHENTICATED", "PERMISSION_DENIED", "INVALID_ARGUMENT",
    "FAILED_PRECONDITION", "SAFETY", "BLOCKED", "PROHIBITED_CONTENT",
}
_TRANSIENT_STATUSES = {
    "RESOURCE_EXHAUSTED": 429, "DEADLINE_EXCEEDED": 408,
    "INTERNAL": 500, "UNAVAILABLE": 503,
}
_PERMANENT_MESSAGE = re.compile(
    r"\b(invalid api key|api key not valid|unauthenticated|unauthorized|"
    r"permission denied|invalid request|invalid argument|safety refusal|"
    r"blocked (?:for|by|due to) safety|content policy violation)\b", re.I,
)
_TRANSIENT_MESSAGE = re.compile(
    r"\b(rate limit exceeded|too many requests|resource_exhausted|"
    r"service unavailable|temporarily unavailable|connection (?:reset|refused)|"
    r"request timed out|connection timed out|deadline exceeded)\b", re.I,
)


def _sdk_isinstance(exc: BaseException, *names: str) -> bool:
    return groq is not None and isinstance(
        exc, tuple(getattr(groq, name) for name in names)
    )


def status_code(exc: BaseException) -> int | None:
    """Read structured HTTP codes before considering exception prose."""
    response = getattr(exc, "response", None)
    for value in (
        getattr(exc, "status_code", None), getattr(exc, "code", None),
        getattr(response, "status_code", None),
    ):
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
            return value
        if isinstance(value, str) and re.fullmatch(r"[1-5]\d\d", value):
            return int(value)
    return _TRANSIENT_STATUSES.get(getattr(exc, "status", None))


def is_transient_error(exc: BaseException) -> bool:
    """Only retry known transport/service failures, never programming/refusal errors."""
    if isinstance(exc, (
        FailoverDeadlineExceeded, CancelledError, asyncio.CancelledError,
        ValueError, TypeError, AttributeError, LookupError, AssertionError,
        NameError, SyntaxError, NotImplementedError, ArithmeticError, ImportError,
        RecursionError, SystemError, MemoryError,
    )):
        return False
    if getattr(exc, "status", None) in _PERMANENT_STATUSES:
        return False
    if _sdk_isinstance(exc, "AuthenticationError", "PermissionDeniedError", "BadRequestError",
                       "NotFoundError", "UnprocessableEntityError"):
        return False
    code = status_code(exc)
    if code is not None:
        return code in _TRANSIENT_CODES
    if _sdk_isinstance(exc, "RateLimitError", "APIConnectionError", "APITimeoutError"):
        return True
    if isinstance(exc, _TRANSPORT_ERRORS):
        return True
    # A generic SDK client/server error without a useful code is not enough to
    # retry: e.g. 501 and invalid requests must not turn into message-based retries.
    if isinstance(exc, (genai_errors.ClientError, genai_errors.ServerError, httpx.HTTPStatusError)):
        return False
    message = str(exc)
    return not _PERMANENT_MESSAGE.search(message) and bool(_TRANSIENT_MESSAGE.search(message))


def retry_after_seconds(exc: BaseException, *, wall_time: Callable[[], float] = time.time) -> float | None:
    """Parse Retry-After delta-seconds or an HTTP-date; ignore invalid/past values."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    if not isinstance(headers, Mapping):
        return None
    value = next((v for k, v in headers.items() if str(k).lower() == "retry-after"), None)
    if not isinstance(value, str):
        return None
    value = value.strip()
    if re.fullmatch(r"\d+", value):
        try:
            delay = float(value)
        except (ValueError, OverflowError):
            return None
        return delay if math.isfinite(delay) else None
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            return None
        delay = date.timestamp() - wall_time()
        return delay if math.isfinite(delay) and delay >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


MIN_GEMINI_TIMEOUT_SECONDS = 10.0
logger = logging.getLogger("text_failover")


def configured_timeout_seconds(
    name: str,
    default: float,
    *,
    minimum: float = MIN_GEMINI_TIMEOUT_SECONDS,
) -> float:
    """Read a stage timeout without configuring the Gemini SDK below its floor."""
    raw = os.getenv(name)
    try:
        value = float(raw) if raw is not None else default
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite positive number.") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number.")
    if value < minimum:
        logger.warning(
            "%s is below the provider minimum; using %.1f seconds instead.",
            name,
            minimum,
        )
        return minimum
    return value


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3  # TOTAL Gemini attempts, including the first request.
    base_ms: float = 500
    cooldown_seconds: float = 45
    fallback_reserve_seconds: float = 5
    gemini_fallback_reserve_seconds: float = MIN_GEMINI_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int) or self.attempts < 1:
            raise ValueError("attempts must be a positive integer (total attempts)")
        for name in (
            "base_ms", "cooldown_seconds", "fallback_reserve_seconds",
            "gemini_fallback_reserve_seconds",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.fallback_reserve_seconds < MIN_TIMEOUT_SECONDS:
            raise ValueError("fallback reserve must cover Groq's minimum request timeout")
        if self.gemini_fallback_reserve_seconds < MIN_GEMINI_TIMEOUT_SECONDS:
            raise ValueError("Gemini fallback reserve must cover Gemini's 10-second minimum request timeout")

    @classmethod
    def from_env(cls) -> RetryPolicy:
        return cls(
            attempts=int(os.getenv("GEMINI_RETRY_ATTEMPTS", "3")),
            base_ms=float(os.getenv("GEMINI_RETRY_BASE_MS", "500")),
            cooldown_seconds=float(os.getenv("GEMINI_COOLDOWN_SECONDS", "45")),
            gemini_fallback_reserve_seconds=max(
                MIN_GEMINI_TIMEOUT_SECONDS,
                float(os.getenv("GEMINI_FALLBACK_RESERVE_SECONDS", str(MIN_GEMINI_TIMEOUT_SECONDS))),
            ),
        )


class GeminiTextCooldown:
    """Thread-safe, process-local cooldown keyed by model and hashed credentials.

    Use the same registry across text stages. An opaque credential context may
    include endpoint/project as well as the credential to isolate configurations.
    Raw credentials are neither stored nor logged. All expiry uses monotonic time.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._until: dict[tuple[str, str], float] = {}

    @staticmethod
    def _key(model: str, credential_context: str) -> tuple[str, str]:
        if not model.strip() or not credential_context.strip():
            raise ValueError("model and credential_context are required for scoped cooldown")
        return model, hashlib.sha256(credential_context.encode()).hexdigest()

    def remaining(self, model: str, credential_context: str) -> float:
        key = self._key(model, credential_context)
        with self._lock:
            remaining = self._until.get(key, 0) - self._clock()
            if remaining <= 0:
                self._until.pop(key, None)
            return max(0.0, remaining)

    def open(self, model: str, credential_context: str, seconds: float) -> None:
        key = self._key(model, credential_context)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("cooldown must be finite and nonnegative")
        with self._lock:
            now = self._clock()
            self._until = {k: v for k, v in self._until.items() if v > now}
            self._until[key] = max(self._until.get(key, now), now + seconds)


_TEXT_COOLDOWN = GeminiTextCooldown()


class GeminiTextFailover:
    """Bounded text-provider calls with one-way Groq/Gemini handoff.

    No server/app state, embeddings, routing decisions, response parsing, or
    provider-to-provider retry loops live here. Inject a cooldown using the same
    clock when testing; production instances share a process-wide registry.
    """

    def __init__(
        self, *, groq_client: GroqClientWrapper | None = None,
        policy: RetryPolicy | None = None, cooldown: GeminiTextCooldown | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_time: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        self.groq = groq_client if groq_client is not None else get_default_groq_client()
        self.policy = policy if policy is not None else RetryPolicy.from_env()
        self.cooldown = cooldown if cooldown is not None else _TEXT_COOLDOWN
        self.clock, self.wall_time, self.sleep, self.random = clock, wall_time, sleep, random_fn

    def _check(self, deadline: float, cancel_event: threading.Event | None) -> float:
        if cancel_event is not None and cancel_event.is_set():
            raise FailoverCancelled("Text generation cancelled")
        remaining = deadline - self.clock()
        if remaining <= 0:
            raise FailoverDeadlineExceeded("Text generation deadline exceeded")
        return remaining

    def _call(
        self,
        call: Callable[..., str],
        deadline: float,
        cancel_event: threading.Event | None,
        *,
        request_deadline: float | None = None,
    ) -> str:
        self._check(deadline, cancel_event)
        request_end = min(deadline, request_deadline) if request_deadline is not None else deadline
        done = threading.Event()
        result: list[str] = []
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                # Recheck in the worker: cancellation may occur during dispatch.
                result.append(call(timeout=self._check(request_end, cancel_event)))
            except BaseException as exc:
                errors.append(exc)
            finally:
                done.set()

        threading.Thread(target=worker, daemon=True).start()
        while not done.is_set():
            remaining = self._check(deadline, cancel_event)
            request_remaining = request_end - self.clock()
            if request_remaining <= 0:
                if request_end >= deadline:
                    raise FailoverDeadlineExceeded("Text generation deadline exceeded")
                raise TimeoutError("Provider request timed out.")
            done.wait(min(0.05, remaining, request_remaining))
        self._check(deadline, cancel_event)  # Late success/failure cannot revive the call.
        if self.clock() >= request_end and request_end < deadline:
            raise TimeoutError("Provider request timed out.")
        if errors:
            raise errors[0]
        return result[0]

    def _backoff(self, attempt: int, exc: Exception) -> float:
        # Equal jitter: [half, full] of capped exponential delay; Retry-After is
        # a lower bound and is never shortened to squeeze in another attempt.
        ceiling = min(60.0, self.policy.base_ms / 1000 * 2 ** min(attempt, 30))
        delay = ceiling * (0.5 + 0.5 * self.random())
        return max(delay, retry_after_seconds(exc, wall_time=self.wall_time) or 0)

    def _wait(self, delay: float, deadline: float, cancel_event: threading.Event | None) -> None:
        until = self.clock() + delay
        while self.clock() < until:
            self.sleep(min(0.05, until - self.clock(), self._check(deadline, cancel_event)))
        self._check(deadline, cancel_event)

    def generate_text(
        self, gemini_call: Callable[..., str], *, prompt: str,
        model: str, credential_context: str, timeout: float = 30,
        deadline: float | None = None, cancel_event: threading.Event | None = None,
        stage: str | None = None, groq_options: Mapping[str, Any] | None = None,
        primary_provider: str = "gemini",
        output_validator: Callable[[str], bool] | None = None,
    ) -> str:
        """Generate text within one budget, optionally shortened by a shared deadline.

        ``gemini_call(timeout=seconds)`` must make one request and return text.
        An optional validator lets malformed structured output hand off to the
        other provider. Groq is eligible only when BOTH enabled and available.
        """
        if primary_provider not in {"gemini", "groq"}:
            raise ValueError("primary_provider must be 'gemini' or 'groq'.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        self.cooldown._key(model, credential_context)
        options = dict(groq_options or {})
        if {"prompt", "timeout", "stage"} & options.keys():
            raise ValueError("prompt, timeout and stage must use the explicit arguments")
        end = min(self.clock() + timeout, deadline) if deadline is not None else self.clock() + timeout
        remaining = self._check(end, cancel_event)

        groq_enabled = self.groq.enabled and self.groq.available
        gemini_minimum = MIN_GEMINI_TIMEOUT_SECONDS

        def validate(text: str, *, check_schema: bool) -> str:
            if not isinstance(text, str):
                raise ProviderOutputInvalid("Provider returned a non-text response.")
            if check_schema and not text.strip():
                raise ProviderOutputInvalid("Provider returned an empty response.")
            if check_schema and output_validator is not None and not output_validator(text):
                raise ProviderOutputInvalid("Provider returned output that failed validation.")
            return text

        def groq_request(*, timeout: float) -> str:
            if timeout < MIN_TIMEOUT_SECONDS:
                raise FailoverDeadlineExceeded("Insufficient time for Groq's minimum timeout")
            return validate(
                self.groq.generate(prompt, timeout=timeout, stage=stage, **options),
                check_schema=True,
            )

        def gemini_requests(
            request_end: float,
            *,
            fallback: bool,
            check_schema: bool,
            handoff_on_rate_limit: bool = False,
        ) -> str:
            if fallback and self.cooldown.remaining(model, credential_context) > 0:
                raise FailoverDeadlineExceeded("Gemini fallback is temporarily cooled down.")
            last_error: Exception | None = None
            for attempt in range(self.policy.attempts):
                remaining_gemini = min(request_end, end) - self.clock()
                if remaining_gemini < gemini_minimum:
                    if last_error is not None:
                        raise last_error
                    raise FailoverDeadlineExceeded(
                        "Insufficient time for Gemini's minimum 10-second request timeout."
                    )
                try:
                    text = self._call(
                        gemini_call,
                        end,
                        cancel_event,
                        request_deadline=request_end,
                    )
                    return validate(text, check_schema=check_schema)
                except (FailoverDeadlineExceeded, FailoverCancelled):
                    raise
                except Exception as exc:
                    self._check(end, cancel_event)
                    last_error = exc
                    if not is_transient_error(exc) or attempt + 1 == self.policy.attempts:
                        raise
                    rate_limited = status_code(exc) == 429 or (
                        status_code(exc) is None and bool(re.search(
                            r"\b(rate limit exceeded|too many requests|resource_exhausted)\b", str(exc), re.I,
                        ))
                    )
                    if rate_limited and (fallback or handoff_on_rate_limit):
                        cooldown = max(
                            self.policy.cooldown_seconds,
                            retry_after_seconds(exc, wall_time=self.wall_time) or 0,
                        )
                        self.cooldown.open(model, credential_context, cooldown)
                        raise
                    delay = self._backoff(attempt, exc)
                    if delay + gemini_minimum > min(request_end, end) - self.clock():
                        raise
                    self._wait(delay, end, cancel_event)
            raise AssertionError("unreachable")

        if primary_provider == "groq" and groq_enabled:
            # Reserve enough time for a valid Google GenAI request before
            # dispatching Groq; never hand Gemini a sub-10-second deadline.
            reserve = min(
                max(self.policy.gemini_fallback_reserve_seconds, gemini_minimum),
                max(0.0, remaining - MIN_TIMEOUT_SECONDS),
            )
            groq_end = end - reserve if reserve >= gemini_minimum else end
            if groq_end - self.clock() >= MIN_TIMEOUT_SECONDS:
                try:
                    return self._call(
                        groq_request,
                        end,
                        cancel_event,
                        request_deadline=groq_end,
                    )
                except (FailoverDeadlineExceeded, FailoverCancelled):
                    if cancel_event is not None and cancel_event.is_set():
                        raise
                    if self.clock() >= end:
                        raise
                except Exception:
                    self._check(end, cancel_event)
            return gemini_requests(end, fallback=True, check_schema=False)

        if primary_provider == "groq":
            return gemini_requests(end, fallback=False, check_schema=False)

        fallback = groq_enabled and remaining > gemini_minimum + MIN_TIMEOUT_SECONDS
        reserve = (
            min(self.policy.fallback_reserve_seconds, max(MIN_TIMEOUT_SECONDS, remaining / 2))
            if fallback else 0
        )
        primary_end = end - reserve

        def groq_fallback() -> str:
            if self._check(end, cancel_event) < MIN_TIMEOUT_SECONDS:
                raise FailoverDeadlineExceeded("Insufficient time for Groq's minimum timeout")
            return self._call(groq_request, end, cancel_event)

        if fallback and self.cooldown.remaining(model, credential_context) > 0:
            return groq_fallback()
        if fallback and primary_end - self.clock() < gemini_minimum:
            return groq_fallback()
        try:
            return gemini_requests(
                primary_end,
                fallback=False,
                check_schema=fallback,
                handoff_on_rate_limit=fallback,
            )
        except Exception as exc:
            self._check(end, cancel_event)
            should_fallback = fallback and (
                isinstance(exc, ProviderOutputInvalid)
                or (
                    not isinstance(exc, (FailoverDeadlineExceeded, FailoverCancelled))
                    and is_transient_error(exc)
                )
            )
            if should_fallback:
                rate_limited = status_code(exc) == 429 or (
                    status_code(exc) is None and bool(re.search(
                        r"\b(rate limit exceeded|too many requests|resource_exhausted)\b", str(exc), re.I,
                    ))
                )
                if rate_limited:
                    cooldown = max(
                        self.policy.cooldown_seconds,
                        retry_after_seconds(exc, wall_time=self.wall_time) or 0,
                    )
                    self.cooldown.open(model, credential_context, cooldown)
                return groq_fallback()
            raise
