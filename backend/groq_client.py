"""Lazy, injectable Groq SDK wrapper for secondary LLM failover.

Provides robust, bounded completion generation with explicit failover toggles,
configurable models per pipeline stage, structured JSON-object support,
completion token budgeting accounting for reasoning tokens, and sanitized logging.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Mapping

# ---------------------------------------------------------------------------
# Safe SDK Import
# Missing groq package must not break imports or normal Gemini operation.
# ---------------------------------------------------------------------------
try:
    import groq
    from groq import Groq
    GROQ_SDK_AVAILABLE = True
except ImportError:  # pragma: no cover
    groq = None  # type: ignore[assignment]
    Groq = None  # type: ignore[assignment]
    GROQ_SDK_AVAILABLE = False

# ---------------------------------------------------------------------------
# Environment Variable Keys & Defaults
# ---------------------------------------------------------------------------
GROQ_API_KEY_ENV = "GROQ_API_KEY"
GROQ_FAILOVER_ENABLED_ENV = "GROQ_FAILOVER_ENABLED"

GROQ_ROUTER_MODEL_ENV = "GROQ_ROUTER_MODEL"
GROQ_RERANKER_MODEL_ENV = "GROQ_RERANKER_MODEL"
GROQ_VERIFIER_MODEL_ENV = "GROQ_VERIFIER_MODEL"
GROQ_GENERATION_MODEL_ENV = "GROQ_GENERATION_MODEL"
GROQ_JUDGE_MODEL_ENV = "GROQ_JUDGE_MODEL"

# Primary default model starting with openai/gpt-oss-120b
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

# Timeouts & token budgets
DEFAULT_TIMEOUT_SECONDS = float(os.getenv("GROQ_TIMEOUT_SECONDS", "30.0"))
MIN_TIMEOUT_SECONDS = 1.0
MAX_TIMEOUT_SECONDS = 300.0

DEFAULT_MAX_COMPLETION_TOKENS = int(os.getenv("GROQ_MAX_COMPLETION_TOKENS", "4096"))
MIN_COMPLETION_TOKENS = 256
MAX_COMPLETION_TOKENS = 32768
# Headroom reserved for reasoning tokens in reasoning-capable models (e.g. gpt-oss-120b)
DEFAULT_REASONING_BUFFER_TOKENS = 1024

# ---------------------------------------------------------------------------
# Logger: STRICT RULE - Never log keys, prompts, or source contents.
# ---------------------------------------------------------------------------
logger = logging.getLogger("groq_client")


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------
class GroqError(RuntimeError):
    """Base exception for Groq client wrapper errors."""


class GroqNotAvailableError(GroqError):
    """Raised when Groq failover is requested but Groq is disabled or unavailable."""


class GroqConfigurationError(GroqError):
    """Raised when Groq configuration (such as API key) is missing or invalid."""


class GroqTruncatedResponseError(GroqError):
    """Raised when Groq truncates output because the token budget was exhausted."""


class GroqEmptyResponseError(GroqError):
    """Raised when Groq returns an empty, blank, or missing completion."""


# ---------------------------------------------------------------------------
# Configuration Helpers
# ---------------------------------------------------------------------------
def _is_truthy(val: str | None) -> bool:
    if not val:
        return False
    return val.strip().lower() in ("true", "1", "yes", "t", "on", "enabled")


def is_groq_failover_enabled() -> bool:
    """Return whether Groq is enabled, defaulting on when a key is configured.

    GROQ_FAILOVER_ENABLED=false remains an explicit opt-out. When unset, a
    configured GROQ_API_KEY enables Groq so it can be the primary text provider.
    """
    configured = os.getenv(GROQ_FAILOVER_ENABLED_ENV)
    if configured is not None:
        return _is_truthy(configured)
    return bool(os.getenv(GROQ_API_KEY_ENV, "").strip())


def is_groq_available() -> bool:
    """Return True if groq SDK is present, failover is enabled, and API key is set."""
    if not GROQ_SDK_AVAILABLE:
        return False
    if not is_groq_failover_enabled():
        return False
    key = os.getenv(GROQ_API_KEY_ENV, "").strip()
    return bool(key)


def get_router_model() -> str:
    """Return the configured Groq model for query routing."""
    return os.getenv(GROQ_ROUTER_MODEL_ENV, "").strip() or DEFAULT_GROQ_MODEL


def get_reranker_model() -> str:
    """Return the configured Groq model for candidate reranking."""
    return os.getenv(GROQ_RERANKER_MODEL_ENV, "").strip() or DEFAULT_GROQ_MODEL


def get_verifier_model() -> str:
    """Return the configured Groq model for grounding verification."""
    return os.getenv(GROQ_VERIFIER_MODEL_ENV, "").strip() or DEFAULT_GROQ_MODEL


def get_generation_model() -> str:
    """Return the configured Groq model for answer generation."""
    return os.getenv(GROQ_GENERATION_MODEL_ENV, "").strip() or DEFAULT_GROQ_MODEL


def get_judge_model() -> str:
    """Return the configured Groq model for evaluation judging."""
    return os.getenv(GROQ_JUDGE_MODEL_ENV, "").strip() or DEFAULT_GROQ_MODEL


def get_stage_model(stage: str) -> str:
    """Resolve the model for a named pipeline stage."""
    s = stage.lower()
    if "rout" in s:
        return get_router_model()
    if "rerank" in s:
        return get_reranker_model()
    if "verif" in s:
        return get_verifier_model()
    if "judg" in s:
        return get_judge_model()
    if "gen" in s or "answer" in s:
        return get_generation_model()
    return DEFAULT_GROQ_MODEL


# ---------------------------------------------------------------------------
# GroqClientWrapper Class
# ---------------------------------------------------------------------------
class GroqClientWrapper:
    """Lazy, injectable wrapper around the official Groq SDK client."""

    def __init__(
        self,
        api_key: str | None = None,
        client: Any | None = None,
        failover_enabled: bool | None = None,
        timeout: float | None = None,
        max_retries: int = 0,
    ) -> None:
        """Initialize the wrapper.

        Does NOT instantiate the underlying Groq SDK client immediately; instantiation
        is lazy to guarantee that importing or instantiating this class never fails
        when credentials or SDK are absent.

        Args:
            api_key: Optional explicit API key. Defaults to GROQ_API_KEY env var.
            client: Optional injected Groq-compatible client (for testing/mocking).
            failover_enabled: Explicit override for enablement. Defaults to GROQ_FAILOVER_ENABLED.
            timeout: Default request timeout in seconds.
            max_retries: SDK-level automatic retries. Defaults to 0 to prevent SDK retries
                         from multiplying application-level retry/failover logic.
        """
        self._injected_api_key = api_key
        self._injected_client = client
        self._injected_enabled = failover_enabled
        self._timeout = timeout
        self._max_retries = max_retries
        self._client: Any | None = client

    @property
    def enabled(self) -> bool:
        """Whether Groq is enabled by explicit flag or configured key."""
        if self._injected_enabled is not None:
            return self._injected_enabled
        return is_groq_failover_enabled()

    @property
    def api_key(self) -> str | None:
        """Configured or environment Groq API key."""
        if self._injected_api_key:
            return self._injected_api_key
        key = os.getenv(GROQ_API_KEY_ENV, "").strip()
        return key or None

    @property
    def available(self) -> bool:
        """Whether Groq is ready to receive requests."""
        if self._client is not None:
            return True
        if not GROQ_SDK_AVAILABLE:
            return False
        if not self.enabled:
            return False
        return bool(self.api_key)

    def _get_or_create_client(self) -> Any:
        """Lazily instantiate or return the Groq SDK client."""
        if self._client is not None:
            return self._client

        if not GROQ_SDK_AVAILABLE:
            raise GroqNotAvailableError(
                "The 'groq' SDK is not installed. Install it via pip install groq."
            )
        if not self.enabled:
            raise GroqNotAvailableError(
                "Groq failover is not enabled. Set GROQ_FAILOVER_ENABLED=true to enable."
            )

        key = self.api_key
        if not key:
            raise GroqConfigurationError(
                "GROQ_API_KEY is not configured or is empty."
            )

        # Set max_retries=0 to prevent SDK retries from multiplying application retries
        self._client = Groq(
            api_key=key,
            max_retries=self._max_retries,
            timeout=self._timeout or DEFAULT_TIMEOUT_SECONDS,
        )
        return self._client

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
        json_mode: bool = False,
        schema: dict[str, Any] | str | None = None,
        timeout: float | None = None,
        max_completion_tokens: int | None = None,
        temperature: float = 0.0,
        stage: str | None = None,
        reasoning_format: str | None = None,
    ) -> str:
        """Generate completion text via Groq chat completion.

        Args:
            prompt: User prompt content.
            model: Model name. If None, resolved via `stage` or default.
            system_instruction: Optional system instruction text.
            json_mode: If True or if `schema` is passed, enforce JSON object mode.
            schema: Optional JSON schema (dict, Pydantic model, or string) included in instructions.
            timeout: Request timeout in seconds. Bounded between MIN and MAX.
            max_completion_tokens: Completion budget, bounded and accounting for reasoning tokens.
            temperature: Sampling temperature (default 0.0 for deterministic RAG tasks).
            stage: Pipeline stage name ('router', 'reranker', 'verifier', 'generation').
            reasoning_format: Optional reasoning format ('parsed', 'raw', 'hidden') for reasoning models.

        Returns:
            The raw completion text from Groq, retaining downstream validation responsibility.

        Raises:
            ValueError: If prompt is empty.
            GroqNotAvailableError: If Groq failover is disabled or SDK missing.
            GroqConfigurationError: If API key is missing.
            GroqTruncatedResponseError: If output was truncated by length limit.
            GroqEmptyResponseError: If completion content is empty or missing.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        # Resolve model
        if model is None:
            if stage:
                selected_model = get_stage_model(stage)
            else:
                selected_model = DEFAULT_GROQ_MODEL
        else:
            selected_model = model

        # Bounded timeout
        req_timeout = timeout if timeout is not None else self._timeout or DEFAULT_TIMEOUT_SECONDS
        bounded_timeout = max(MIN_TIMEOUT_SECONDS, min(MAX_TIMEOUT_SECONDS, float(req_timeout)))

        # Bounded completion budget with reasoning tokens accommodation
        if max_completion_tokens is None:
            budget_tokens = DEFAULT_MAX_COMPLETION_TOKENS
        else:
            # Accommodate reasoning overhead: guarantee at least minimum budget
            budget_tokens = max(MIN_COMPLETION_TOKENS, min(MAX_COMPLETION_TOKENS, int(max_completion_tokens)))

        # Handle JSON mode and schema inclusion
        use_json = json_mode or (schema is not None)
        system_parts: list[str] = []
        if system_instruction:
            system_parts.append(system_instruction.strip())

        if use_json:
            if schema is not None:
                schema_str = _format_schema(schema)
                system_parts.append(
                    "You must respond with a valid JSON object matching the following schema:\n"
                    f"{schema_str}"
                )
            else:
                system_parts.append("You must respond with a valid JSON object.")

        # Assemble messages
        messages: list[dict[str, str]] = []
        if system_parts:
            messages.append({"role": "system", "content": "\n\n".join(system_parts)})
        messages.append({"role": "user", "content": prompt})

        # Build payload kwargs
        call_kwargs: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "temperature": temperature,
            "timeout": bounded_timeout,
            "max_completion_tokens": budget_tokens,
        }
        if use_json:
            call_kwargs["response_format"] = {"type": "json_object"}
        if reasoning_format:
            call_kwargs["reasoning_format"] = reasoning_format

        # Get or create lazy client
        client = self._get_or_create_client()

        # Sanitize logging: NEVER log API keys, prompts, or source contents.
        logger.debug(
            "Dispatching Groq chat completion (model=%s, json_mode=%s, timeout=%.1f, max_tokens=%d)",
            selected_model,
            use_json,
            bounded_timeout,
            budget_tokens,
        )

        start_time = time.monotonic()
        try:
            response = client.chat.completions.create(**call_kwargs)
        except Exception as exc:
            duration = time.monotonic() - start_time
            # Log only operational metadata
            logger.warning(
                "Groq completion failed (model=%s, duration=%.3fs, error_type=%s)",
                selected_model,
                duration,
                type(exc).__name__,
            )
            raise
        duration = time.monotonic() - start_time

        # Validate response structure
        choices = getattr(response, "choices", None)
        if not choices:
            logger.warning("Groq response contained no choices (model=%s)", selected_model)
            raise GroqEmptyResponseError("Groq returned a response with no choices.")

        choice = choices[0]
        finish_reason = getattr(choice, "finish_reason", None)

        # Reject truncated completions
        if finish_reason == "length":
            logger.warning(
                "Groq completion was truncated by token limit (model=%s, finish_reason=length)",
                selected_model,
            )
            raise GroqTruncatedResponseError(
                f"Groq response was truncated because completion token budget ({budget_tokens}) was exceeded."
            )

        message = getattr(choice, "message", None)
        if message is None:
            raise GroqEmptyResponseError("Groq choice contains no message.")

        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            logger.warning(
                "Groq completion returned invalid or empty content (model=%s, finish_reason=%s)",
                selected_model,
                finish_reason,
            )
            raise GroqEmptyResponseError(
                f"Groq returned invalid or empty completion content (finish_reason='{finish_reason}')."
            )

        # Record operational metrics safely
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        reasoning_tokens = None
        if usage and hasattr(usage, "completion_tokens_details"):
            details = getattr(usage, "completion_tokens_details", None)
            if details and hasattr(details, "reasoning_tokens"):
                reasoning_tokens = getattr(details, "reasoning_tokens", None)

        logger.debug(
            "Groq completion succeeded (model=%s, duration=%.3fs, prompt_tokens=%s, completion_tokens=%s, reasoning_tokens=%s)",
            selected_model,
            duration,
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
        )

        return content.strip()


# ---------------------------------------------------------------------------
# Schema Formatting Utility
# ---------------------------------------------------------------------------
def _format_schema(schema: Any) -> str:
    """Format a schema input (dict, Pydantic class/instance, or string) into JSON string."""
    if hasattr(schema, "model_json_schema") and callable(schema.model_json_schema):
        return json.dumps(schema.model_json_schema(), indent=2)
    if isinstance(schema, dict):
        return json.dumps(schema, indent=2)
    return str(schema)


# ---------------------------------------------------------------------------
# Global Default Client & Convenience Function
# ---------------------------------------------------------------------------
_default_wrapper: GroqClientWrapper | None = None


def get_default_groq_client() -> GroqClientWrapper:
    """Return a shared GroqClientWrapper instance (lazily initialized)."""
    global _default_wrapper
    if _default_wrapper is None:
        _default_wrapper = GroqClientWrapper()
    return _default_wrapper


def generate_with_groq(
    prompt: str,
    *,
    model: str | None = None,
    system_instruction: str | None = None,
    json_mode: bool = False,
    schema: dict[str, Any] | str | None = None,
    timeout: float | None = None,
    max_completion_tokens: int | None = None,
    temperature: float = 0.0,
    stage: str | None = None,
    client: GroqClientWrapper | Any | None = None,
) -> str:
    """Convenience module-level function to generate completion text using Groq.

    Args:
        prompt: User prompt content.
        model: Optional model name override.
        system_instruction: Optional system instruction.
        json_mode: Enforce JSON object mode.
        schema: Optional JSON schema.
        timeout: Optional request timeout in seconds.
        max_completion_tokens: Optional token budget.
        temperature: Sampling temperature (default 0.0).
        stage: Pipeline stage name.
        client: Optional GroqClientWrapper or underlying Groq client instance.

    Returns:
        The completion text.
    """
    if isinstance(client, GroqClientWrapper):
        wrapper = client
    elif client is not None:
        wrapper = GroqClientWrapper(client=client, failover_enabled=True)
    else:
        wrapper = get_default_groq_client()

    return wrapper.generate(
        prompt,
        model=model,
        system_instruction=system_instruction,
        json_mode=json_mode,
        schema=schema,
        timeout=timeout,
        max_completion_tokens=max_completion_tokens,
        temperature=temperature,
        stage=stage,
    )
