"""Mocked unit tests for backend/groq_client.py.

Validates:
- Explicit enablement requirement (defaults to False)
- Lazy initialization and client dependency injection
- Configurable models per pipeline stage starting with openai/gpt-oss-120b
- Plain text and JSON mode with schema instruction injection
- Bounded timeouts and completion token budgeting (accounting for reasoning tokens)
- Rejection of truncated (finish_reason='length') and empty completions
- SDK automatic retries disabled (max_retries=0)
- Zero-leak logging policy (no keys, prompts, or source contents)
- Safe behavior when SDK or configuration is missing
"""

import json
import logging
from unittest.mock import MagicMock, patch

import pytest

import groq_client
from groq_client import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_TIMEOUT_SECONDS,
    GroqClientWrapper,
    GroqConfigurationError,
    GroqEmptyResponseError,
    GroqNotAvailableError,
    GroqTruncatedResponseError,
    generate_with_groq,
    get_generation_model,
    get_reranker_model,
    get_router_model,
    get_stage_model,
    get_verifier_model,
    is_groq_available,
    is_groq_failover_enabled,
)


# ---------------------------------------------------------------------------
# Test Helpers & Mock Classes
# ---------------------------------------------------------------------------
class _FakeChoiceMessage:
    def __init__(self, content: str | None, reasoning: str | None = None) -> None:
        self.content = content
        self.reasoning = reasoning


class _FakeChoice:
    def __init__(
        self,
        content: str | None,
        finish_reason: str = "stop",
        reasoning: str | None = None,
    ) -> None:
        self.message = _FakeChoiceMessage(content, reasoning)
        self.finish_reason = finish_reason


class _FakeTokensDetails:
    def __init__(self, reasoning_tokens: int = 128) -> None:
        self.reasoning_tokens = reasoning_tokens


class _FakeUsage:
    def __init__(self, prompt: int = 50, completion: int = 150, reasoning: int = 64) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = prompt + completion
        self.completion_tokens_details = _FakeTokensDetails(reasoning)


class _FakeResponse:
    def __init__(
        self,
        content: str | None,
        finish_reason: str = "stop",
        reasoning: str | None = None,
        choices: list[_FakeChoice] | None = None,
    ) -> None:
        if choices is not None:
            self.choices = choices
        else:
            self.choices = [_FakeChoice(content, finish_reason=finish_reason, reasoning=reasoning)]
        self.usage = _FakeUsage()


def _make_mock_client(
    content: str | None = "Grounded response from Groq.",
    finish_reason: str = "stop",
    reasoning: str | None = None,
    choices: list[_FakeChoice] | None = None,
) -> MagicMock:
    client = MagicMock()
    fake_resp = _FakeResponse(content, finish_reason=finish_reason, reasoning=reasoning, choices=choices)
    client.chat.completions.create.return_value = fake_resp
    return client


# ---------------------------------------------------------------------------
# 1. Enablement & Configuration Defaults
# ---------------------------------------------------------------------------
def test_groq_failover_disabled_by_default(monkeypatch):
    """GROQ_FAILOVER_ENABLED defaults to False when unset or empty."""
    monkeypatch.delenv("GROQ_FAILOVER_ENABLED", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    assert is_groq_failover_enabled() is False
    assert is_groq_available() is False

    wrapper = GroqClientWrapper()
    assert wrapper.enabled is False
    assert wrapper.available is False


@pytest.mark.parametrize("falsy_val", ["false", "0", "no", "off", "disabled", ""])
def test_groq_failover_falsy_values(monkeypatch, falsy_val):
    """Falsy string values evaluate to disabled."""
    monkeypatch.setenv("GROQ_FAILOVER_ENABLED", falsy_val)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_12345")
    assert is_groq_failover_enabled() is False
    assert is_groq_available() is False


@pytest.mark.parametrize("truthy_val", ["true", "True", "TRUE", "1", "yes", "on", "enabled"])
def test_groq_failover_explicitly_enabled(monkeypatch, truthy_val):
    """Explicit truthy values enable failover when API key is also present."""
    monkeypatch.setenv("GROQ_FAILOVER_ENABLED", truthy_val)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_12345")
    assert is_groq_failover_enabled() is True
    assert is_groq_available() is True


def test_groq_unavailable_without_api_key_even_if_enabled(monkeypatch):
    """If failover is enabled but GROQ_API_KEY is missing/empty, available is False."""
    monkeypatch.setenv("GROQ_FAILOVER_ENABLED", "true")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert is_groq_available() is False

    monkeypatch.setenv("GROQ_API_KEY", "   ")
    assert is_groq_available() is False


def test_generate_raises_when_disabled(monkeypatch):
    """Attempting to generate when disabled raises GroqNotAvailableError."""
    monkeypatch.delenv("GROQ_FAILOVER_ENABLED", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    wrapper = GroqClientWrapper()
    with pytest.raises(GroqNotAvailableError, match="Groq failover is not enabled"):
        wrapper.generate("test prompt")


def test_generate_raises_when_enabled_but_no_key(monkeypatch):
    """Attempting to generate when enabled with no key raises GroqConfigurationError."""
    monkeypatch.setenv("GROQ_FAILOVER_ENABLED", "true")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    wrapper = GroqClientWrapper()
    with pytest.raises(GroqConfigurationError, match="GROQ_API_KEY is not configured"):
        wrapper.generate("test prompt")


# ---------------------------------------------------------------------------
# 2. Lazy Initialization & Dependency Injection
# ---------------------------------------------------------------------------
def test_lazy_instantiation_does_not_call_groq_on_init(monkeypatch):
    """Wrapper creation does NOT instantiate groq.Groq until generate() is invoked."""
    groq_init_mock = MagicMock()
    monkeypatch.setattr(groq_client, "Groq", groq_init_mock)

    wrapper = GroqClientWrapper(api_key="test-key", failover_enabled=True)
    assert wrapper._client is None
    groq_init_mock.assert_not_called()


def test_instantiation_sets_max_retries_zero(monkeypatch):
    """Groq client must be initialized with max_retries=0 to prevent retry multiplication."""
    mock_groq_cls = MagicMock()
    monkeypatch.setattr(groq_client, "Groq", mock_groq_cls)

    wrapper = GroqClientWrapper(api_key="test-key", failover_enabled=True)
    wrapper._get_or_create_client()

    mock_groq_cls.assert_called_once_with(
        api_key="test-key",
        max_retries=0,
        timeout=DEFAULT_TIMEOUT_SECONDS,
    )


def test_dependency_injection_uses_provided_client():
    """An injected client is used directly without looking up env vars."""
    mock_client = _make_mock_client(content="Injected response text.")
    wrapper = GroqClientWrapper(client=mock_client)

    assert wrapper.available is True
    res = wrapper.generate("Injected prompt")
    assert res == "Injected response text."
    mock_client.chat.completions.create.assert_called_once()


def test_generate_with_groq_module_function_supports_injected_client():
    """generate_with_groq() module helper supports passing an injected client or wrapper."""
    mock_client = _make_mock_client(content="Module helper response.")
    res = generate_with_groq("Hello", client=mock_client)
    assert res == "Module helper response."


# ---------------------------------------------------------------------------
# 3. Model Configuration & Pipeline Stage Resolution
# ---------------------------------------------------------------------------
def test_default_model_is_gpt_oss_120b(monkeypatch):
    """Default model across all stages is openai/gpt-oss-120b."""
    for env in ("GROQ_ROUTER_MODEL", "GROQ_RERANKER_MODEL", "GROQ_VERIFIER_MODEL", "GROQ_GENERATION_MODEL"):
        monkeypatch.delenv(env, raising=False)

    assert get_router_model() == "openai/gpt-oss-120b"
    assert get_reranker_model() == "openai/gpt-oss-120b"
    assert get_verifier_model() == "openai/gpt-oss-120b"
    assert get_generation_model() == "openai/gpt-oss-120b"
    assert get_stage_model("router") == "openai/gpt-oss-120b"
    assert get_stage_model("reranker") == "openai/gpt-oss-120b"
    assert get_stage_model("verifier") == "openai/gpt-oss-120b"
    assert get_stage_model("generation") == "openai/gpt-oss-120b"


def test_stage_specific_model_overrides(monkeypatch):
    """Each pipeline stage model can be independently configured via env vars."""
    monkeypatch.setenv("GROQ_ROUTER_MODEL", "custom/router-model")
    monkeypatch.setenv("GROQ_RERANKER_MODEL", "custom/reranker-model")
    monkeypatch.setenv("GROQ_VERIFIER_MODEL", "custom/verifier-model")
    monkeypatch.setenv("GROQ_GENERATION_MODEL", "custom/generation-model")

    assert get_stage_model("router") == "custom/router-model"
    assert get_stage_model("reranker") == "custom/reranker-model"
    assert get_stage_model("verifier") == "custom/verifier-model"
    assert get_stage_model("generation") == "custom/generation-model"


def test_generate_passes_configured_stage_model():
    """generate(..., stage='reranker') automatically selects the reranker model."""
    mock_client = _make_mock_client("ok")
    wrapper = GroqClientWrapper(client=mock_client)

    with patch.dict("os.environ", {"GROQ_RERANKER_MODEL": "test/rerank-v1"}):
        wrapper.generate("prompt", stage="reranker")
        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "test/rerank-v1"


def test_explicit_model_overrides_stage_model():
    """Explicitly specified `model` parameter overrides stage-based model."""
    mock_client = _make_mock_client("ok")
    wrapper = GroqClientWrapper(client=mock_client)

    wrapper.generate("prompt", model="explicit/override-model", stage="router")
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    assert call_kwargs["model"] == "explicit/override-model"


# ---------------------------------------------------------------------------
# 4. Plain Text and JSON Mode with Schema
# ---------------------------------------------------------------------------
def test_plain_text_mode_payload():
    """Plain text generation passes prompt without response_format."""
    mock_client = _make_mock_client("Plain text answer.")
    wrapper = GroqClientWrapper(client=mock_client)

    result = wrapper.generate("What is Aether?")
    assert result == "Plain text answer."

    call_kwargs = mock_client.chat.completions.create.call_args[1]
    assert "response_format" not in call_kwargs
    assert call_kwargs["messages"] == [{"role": "user", "content": "What is Aether?"}]


def test_json_mode_without_schema():
    """json_mode=True sets response_format and injects JSON instruction."""
    mock_client = _make_mock_client('{"result": "success"}')
    wrapper = GroqClientWrapper(client=mock_client)

    result = wrapper.generate("Route this question.", json_mode=True)
    assert result == '{"result": "success"}'

    call_kwargs = mock_client.chat.completions.create.call_args[1]
    assert call_kwargs["response_format"] == {"type": "json_object"}
    messages = call_kwargs["messages"]
    assert any("valid JSON object" in m["content"] for m in messages)


def test_json_mode_with_dict_schema():
    """Passing a dict schema formats schema into instructions and sets response_format."""
    mock_client = _make_mock_client('{"strategy": "STANDARD"}')
    wrapper = GroqClientWrapper(client=mock_client)

    schema = {
        "type": "object",
        "properties": {"strategy": {"type": "string"}},
        "required": ["strategy"],
    }
    result = wrapper.generate("Classify query", schema=schema)
    assert result == '{"strategy": "STANDARD"}'

    call_kwargs = mock_client.chat.completions.create.call_args[1]
    assert call_kwargs["response_format"] == {"type": "json_object"}
    messages = call_kwargs["messages"]
    system_msg = next(m for m in messages if m["role"] == "system")
    assert '"strategy"' in system_msg["content"]
    assert "matching the following schema" in system_msg["content"]


def test_json_mode_with_system_instruction_combination():
    """Custom system instruction is preserved when JSON schema instructions are added."""
    mock_client = _make_mock_client('{"ok": true}')
    wrapper = GroqClientWrapper(client=mock_client)

    wrapper.generate(
        "query",
        system_instruction="You are a strict RAG router.",
        schema={"type": "object"},
    )
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    system_msg = next(m for m in call_kwargs["messages"] if m["role"] == "system")
    assert "You are a strict RAG router." in system_msg["content"]
    assert "matching the following schema" in system_msg["content"]


# ---------------------------------------------------------------------------
# 5. Bounded Timeouts, Budgets & Reasoning Tokens
# ---------------------------------------------------------------------------
def test_timeout_bounding():
    """Timeouts are clamped between MIN (1.0) and MAX (300.0)."""
    mock_client = _make_mock_client("ok")
    wrapper = GroqClientWrapper(client=mock_client)

    # Clamped to min
    wrapper.generate("prompt", timeout=0.1)
    assert mock_client.chat.completions.create.call_args[1]["timeout"] == 1.0

    # Clamped to max
    wrapper.generate("prompt", timeout=9999.0)
    assert mock_client.chat.completions.create.call_args[1]["timeout"] == 300.0


def test_max_completion_tokens_bounding_and_reasoning_headroom():
    """Completion budgets default to 4096 (headroom for reasoning tokens) and clamp safely."""
    mock_client = _make_mock_client("ok")
    wrapper = GroqClientWrapper(client=mock_client)

    # Default budget
    wrapper.generate("prompt")
    assert mock_client.chat.completions.create.call_args[1]["max_completion_tokens"] == DEFAULT_MAX_COMPLETION_TOKENS

    # Clamped to min 256
    wrapper.generate("prompt", max_completion_tokens=10)
    assert mock_client.chat.completions.create.call_args[1]["max_completion_tokens"] == 256

    # Clamped to max 32768
    wrapper.generate("prompt", max_completion_tokens=50000)
    assert mock_client.chat.completions.create.call_args[1]["max_completion_tokens"] == 32768


def test_reasoning_format_passthrough():
    """reasoning_format parameter is passed to Groq API call if specified."""
    mock_client = _make_mock_client("ok")
    wrapper = GroqClientWrapper(client=mock_client)

    wrapper.generate("prompt", reasoning_format="parsed")
    assert mock_client.chat.completions.create.call_args[1]["reasoning_format"] == "parsed"


# ---------------------------------------------------------------------------
# 6. Rejection of Truncated and Empty Completions
# ---------------------------------------------------------------------------
def test_reject_truncated_completion():
    """finish_reason='length' must raise GroqTruncatedResponseError."""
    mock_client = _make_mock_client("Partial cut-off sentence...", finish_reason="length")
    wrapper = GroqClientWrapper(client=mock_client)

    with pytest.raises(GroqTruncatedResponseError, match="truncated because completion token budget"):
        wrapper.generate("prompt")


@pytest.mark.parametrize("bad_content", ["", "   ", "\n\t", None])
def test_reject_empty_or_whitespace_completion(bad_content):
    """Empty or whitespace-only content must raise GroqEmptyResponseError."""
    mock_client = _make_mock_client(content=bad_content)
    wrapper = GroqClientWrapper(client=mock_client)

    with pytest.raises(GroqEmptyResponseError, match="empty completion"):
        wrapper.generate("prompt")


def test_reject_empty_choices_list():
    """An empty choices list must raise GroqEmptyResponseError."""
    mock_client = _make_mock_client(choices=[])
    wrapper = GroqClientWrapper(client=mock_client)

    with pytest.raises(GroqEmptyResponseError, match="no choices"):
        wrapper.generate("prompt")


def test_reject_empty_prompt():
    """Calling generate with an empty or whitespace prompt raises ValueError."""
    wrapper = GroqClientWrapper(client=MagicMock())
    with pytest.raises(ValueError, match="Prompt must not be empty"):
        wrapper.generate("")
    with pytest.raises(ValueError, match="Prompt must not be empty"):
        wrapper.generate("   ")


# ---------------------------------------------------------------------------
# 7. Sanitized Zero-Leak Logging Policy
# ---------------------------------------------------------------------------
def test_zero_leak_logging(caplog):
    """Never log API keys, user prompts, system instructions, or source evidence."""
    secret_key = "gsk_SUPER_SECRET_KEY_NEVER_LOG_THIS"
    secret_prompt = "CONFIDENTIAL_USER_QUERY_ABOUT_TOP_SECRET"
    secret_evidence = "CONFIDENTIAL_RETRIEVED_CHROMA_EVIDENCE"

    mock_client = _make_mock_client(content=secret_evidence)
    wrapper = GroqClientWrapper(client=mock_client, api_key=secret_key)

    with caplog.at_level(logging.DEBUG, logger="groq_client"):
        wrapper.generate(secret_prompt)

    log_text = caplog.text

    # Verify sensitive data is NOT present in any log record
    assert secret_key not in log_text
    assert secret_prompt not in log_text
    assert secret_evidence not in log_text

    # Verify operational metadata IS present
    assert DEFAULT_GROQ_MODEL in log_text
    assert "duration" in log_text or "Dispatching" in log_text


# ---------------------------------------------------------------------------
# 8. Import & Operation Safety when Groq SDK Missing
# ---------------------------------------------------------------------------
def test_missing_sdk_raises_informative_error_on_use(monkeypatch):
    """If groq SDK is not installed, wrapper raises GroqNotAvailableError when used."""
    monkeypatch.setattr(groq_client, "GROQ_SDK_AVAILABLE", False)
    monkeypatch.setenv("GROQ_FAILOVER_ENABLED", "true")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    wrapper = GroqClientWrapper()
    assert wrapper.available is False

    with pytest.raises(GroqNotAvailableError, match="groq.*SDK is not installed"):
        wrapper.generate("test prompt")
