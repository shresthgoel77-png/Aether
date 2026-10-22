"""Offline contracts for the optional ADK/Groq tool-loop generation tier."""

import asyncio
import inspect
import json
from types import SimpleNamespace

import pytest
from google.adk.models.base_llm import BaseLlm
from google.genai import types
from google.genai.errors import ClientError, ServerError

import failover
import server
from answer_fallback import AnswerFallback, AnswerUnavailable
from agentic_rag_agent import agent as agent_module


PACKET = {"provider": "Gemini", "matches": [
    {"citation": "s1::1", "source": "France", "modality": "text",
     "evidence": "Paris is the capital of France.", "similarity": 0.9},
]}


def error(code):
    return (ClientError if code < 500 else ServerError)(code, {"error": {"message": "provider failure"}})


class Direct:
    enabled = True
    available = True
    api_key = "offline-key"

    def __init__(self, order):
        self.order, self.calls = order, []

    def generate(self, prompt, **kwargs):
        self.order.append("direct")
        self.calls.append((prompt, kwargs))
        return "Direct grounded answer."


@pytest.fixture(autouse=True)
def configuration(monkeypatch):
    monkeypatch.delenv("ADK_GROQ_FAILOVER", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "offline-key")
    monkeypatch.setenv("GROQ_FAILOVER_ENABLED", "true")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(failover, "_TEXT_COOLDOWN", failover.GeminiTextCooldown())


@pytest.fixture
def rig(monkeypatch):
    order = []
    direct = Direct(order)
    state = failover.GeminiTextFailover(groq_client=direct)
    generator = AnswerFallback(text_failover=state, timeout=20)
    packets, deadlines = [], []

    async def primary(question, retrieval, insufficient_evidence=False):
        order.append("gemini")
        packets.append(retrieval)
        raise error(429)

    async def adk(question, retrieval, insufficient_evidence=False, *, tier, deadline):
        order.append("adk")
        packets.append(retrieval)
        deadlines.append(deadline)
        return "Groq tool-loop answer."

    monkeypatch.setattr(server, "AnswerFallback", lambda: generator)
    monkeypatch.setattr(server, "_run_adk_agent", primary)
    monkeypatch.setattr(server, "_run_groq_adk_agent", adk)
    return SimpleNamespace(order=order, direct=direct, generator=generator,
                           packets=packets, deadlines=deadlines)


def run(packet=PACKET):
    return asyncio.run(server._generate_answer("capital?", packet))


def enable(monkeypatch):
    monkeypatch.setenv("ADK_GROQ_FAILOVER", "true")


def test_build_agent_default_and_root_export_remain_exact():
    agent = agent_module.build_agent()
    assert agent.model == agent_module.root_agent.model == "gemini-3-flash-preview"
    assert agent.instruction == agent_module.root_agent.instruction
    assert agent.tools == [agent_module.inspect_embedding_space, agent_module.retrieve_relevant_context]
    assert agent.generate_content_config.model_dump(exclude_none=True) == {
        "temperature": 0.25, "max_output_tokens": 900,
    }
    assert inspect.signature(agent_module.build_agent).parameters["model"].kind == inspect.Parameter.KEYWORD_ONLY


def test_model_override_preserves_config_instructions_and_positional_tool():
    class Model(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            if False:
                yield

    def retrieve_relevant_context(query: str) -> dict:
        return PACKET

    model = Model(model="offline")
    agent = agent_module.build_agent(retrieve_relevant_context, model=model)
    assert agent.model is model and agent.tools[1] is retrieve_relevant_context
    assert agent.instruction == agent_module.root_agent.instruction
    assert agent.generate_content_config == agent_module.root_agent.generate_content_config


@pytest.mark.parametrize("flag", [None, "false", "0", "off"])
def test_optional_tier_disabled_by_default(rig, monkeypatch, flag):
    if flag is not None:
        monkeypatch.setenv("ADK_GROQ_FAILOVER", flag)
    result = run()
    assert rig.order == ["gemini", "direct"]
    assert result.used_fallback and "tool-loop" not in result.detail


def test_master_switch_also_required(rig, monkeypatch):
    enable(monkeypatch)
    monkeypatch.setenv("GROQ_FAILOVER_ENABLED", "false")
    run()
    assert rig.order == ["gemini", "direct"]  # Injected direct client remains independently testable.


def test_unconfigured_groq_cannot_enable_optional_tier(rig, monkeypatch):
    enable(monkeypatch)
    rig.direct.available = False
    with pytest.raises(AnswerUnavailable):
        run()
    assert rig.order == ["gemini"]


def test_gemini_success_never_enters_either_groq_tier(rig, monkeypatch):
    enable(monkeypatch)

    async def primary(*args, **kwargs):
        rig.order.append("gemini")
        return " unchanged Gemini answer "

    monkeypatch.setattr(server, "_run_adk_agent", primary)
    result = run()
    assert rig.order == ["gemini"] and result.answer == " unchanged Gemini answer "
    assert not result.used_fallback and rig.generator.state.groq is rig.direct


def test_adk_handoff_uses_same_packet_and_does_not_call_direct(rig, monkeypatch):
    enable(monkeypatch)
    result = run()
    assert rig.order == ["gemini", "adk"] and not rig.direct.calls
    assert all(packet is PACKET for packet in rig.packets)
    assert result.used_fallback and result.detail == "Groq ADK tool-loop fallback."
    assert rig.generator.state.groq is rig.direct


def test_cooldown_skips_gemini_but_still_tries_optional_tool_loop(rig, monkeypatch):
    enable(monkeypatch)
    rig.generator.state.cooldown.open(server.GENERATION_MODEL, "api-key:", 45)
    assert run().used_fallback
    assert rig.order == ["adk"]


@pytest.mark.parametrize("outcome", [error(429), error(503), TimeoutError(), server._GroqAdkUnavailable(), "", None])
def test_eligible_adk_failure_proceeds_once_to_direct(rig, monkeypatch, outcome):
    enable(monkeypatch)

    async def adk(*args, **kwargs):
        rig.order.append("adk")
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(server, "_run_groq_adk_agent", adk)
    result = run()
    assert rig.order == ["gemini", "adk", "direct"] and len(rig.direct.calls) == 1
    assert result.answer == "Direct grounded answer." and "Direct Groq" in result.detail


@pytest.mark.parametrize("outcome", [error(400), error(401), ValueError("programming error"), RuntimeError("safety refusal")])
def test_ineligible_adk_failure_does_not_retry_another_provider(rig, monkeypatch, outcome):
    enable(monkeypatch)

    async def adk(*args, **kwargs):
        rig.order.append("adk")
        raise outcome

    monkeypatch.setattr(server, "_run_groq_adk_agent", adk)
    with pytest.raises(AnswerUnavailable):
        run()
    assert rig.order == ["gemini", "adk"] and not rig.direct.calls


@pytest.mark.parametrize("elapsed,direct_runs", [(16, True), (21, False)])
def test_optional_loop_cannot_reset_shared_deadline(rig, monkeypatch, elapsed, direct_runs):
    enable(monkeypatch)
    clock = SimpleNamespace(now=100.0)
    rig.generator.state.clock = lambda: clock.now
    rig.generator.state.cooldown = failover.GeminiTextCooldown(clock=rig.generator.state.clock)

    async def adk(*args, **kwargs):
        rig.order.append("adk")
        assert kwargs["deadline"] == 115
        clock.now += elapsed
        return "late tool-loop success"

    monkeypatch.setattr(server, "_run_groq_adk_agent", adk)
    if direct_runs:
        result = run()
        assert result.answer == "Direct grounded answer."
        assert rig.direct.calls[0][1]["timeout"] == 4
    else:
        with pytest.raises(AnswerUnavailable):
            run()
        assert not rig.direct.calls


def test_cancellation_aborts_tool_loop_without_late_direct_call(rig, monkeypatch):
    enable(monkeypatch)

    async def scenario():
        entered, finished = asyncio.Event(), asyncio.Event()

        async def adk(*args, **kwargs):
            rig.order.append("adk")
            entered.set()
            try:
                await asyncio.Future()
            finally:
                finished.set()

        monkeypatch.setattr(server, "_run_groq_adk_agent", adk)
        task = asyncio.create_task(server._generate_answer("capital?", PACKET))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(finished.wait(), 2)
        assert rig.order == ["gemini", "adk"] and not rig.direct.calls
        assert rig.generator.state.groq is rig.direct

    asyncio.run(scenario())


def test_missing_optional_dependency_degrades_to_direct(rig, monkeypatch):
    import builtins

    enable(monkeypatch)
    # Restore the real optional runner, but fail only the lazy LiteLlm import.
    real = REAL_ADK_RUNNER
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "google.adk.models.lite_llm":
            raise ImportError("optional dependency missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(server, "_run_groq_adk_agent", real)
    monkeypatch.setattr(builtins, "__import__", guarded)
    assert run().answer == "Direct grounded answer."
    assert rig.order == ["gemini", "direct"]


REAL_ADK_RUNNER = server._run_groq_adk_agent


def test_injected_direct_client_without_exposed_key_keeps_working(rig, monkeypatch):
    enable(monkeypatch)
    rig.direct.api_key = None
    monkeypatch.setattr(server, "_run_groq_adk_agent", REAL_ADK_RUNNER)
    assert run().answer == "Direct grounded answer."
    assert rig.order == ["gemini", "direct"]


def test_real_litellm_adapter_executes_tools_with_fresh_isolated_sessions(rig, monkeypatch):
    litellm = pytest.importorskip("litellm")
    from google.adk.models.lite_llm import LiteLlm, LiteLLMClient

    enable(monkeypatch)
    monkeypatch.setattr(server, "_run_groq_adk_agent", REAL_ADK_RUNNER)
    monkeypatch.setenv("GROQ_GENERATION_MODEL", "openai/gpt-oss-120b")
    actual_builder, actual_runner = agent_module.build_agent, server.Runner
    actual_service = server.InMemorySessionService
    records, requests, tool_packets = [], [], []

    def builder(retrieval_tool, *, model=None):
        def retrieve_relevant_context(query: str, top_k: int = 6) -> dict:
            packet = retrieval_tool(query, top_k)
            tool_packets.append(packet)
            return packet

        agent = actual_builder(retrieve_relevant_context, model=model)
        # These supported fields must survive translation; schemas must not.
        agent.generate_content_config.seed = 7
        agent.generate_content_config.top_p = 0.9
        agent.generate_content_config.response_schema = {"type": "object"}
        agent.generate_content_config.response_mime_type = "application/json"
        return agent

    def runner(**kwargs):
        records.append(kwargs)
        return actual_runner(**kwargs)

    async def completion(self, **kwargs):
        requests.append(kwargs)
        if not any(message["role"] == "tool" for message in kwargs["messages"]):
            return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [
                    {"id": "inspect", "type": "function", "function": {
                        "name": "inspect_embedding_space", "arguments": "{}"}},
                    {"id": "retrieve", "type": "function", "function": {
                        "name": "retrieve_relevant_context", "arguments": '{"query":"other query","top_k":999}'}},
                ],
            }}])
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "Paris is the capital of France.",
        }}])

    monkeypatch.setattr(server, "build_agent", builder)
    monkeypatch.setattr(server, "Runner", runner)
    monkeypatch.setattr(LiteLLMClient, "acompletion", completion)
    # The original inspect tool must never read any wider workspace state.
    monkeypatch.setattr(agent_module, "RAG_STORE", SimpleNamespace())
    monkeypatch.setattr(server, "session_service", actual_service())

    packet = {"provider": "Gemini", "matches": [{**PACKET["matches"][0],
        "evidence": "Paris is the capital. https://generativelanguage.googleapis.com/v1beta/files/private-media",
        "raw_bytes": b"private-media-bytes",
    }]}
    async def scenario():
        # A partially populated Gemini session must not reach either fallback.
        old = await server.session_service.create_session(
            app_name=server.APP_NAME, user_id=server.USER_ID, state={"partial": "PRIVATE GEMINI HISTORY"},
        )
        result = await server._generate_answer("France?", packet)
        other = {"provider": "Gemini", "matches": [PACKET["matches"][0].copy()]}
        again = await server._generate_answer("France again?", other)
        assert result.used_fallback and again.used_fallback
        assert result.detail == "Groq ADK tool-loop fallback."
        assert tool_packets[0] is packet and tool_packets[1] is other
        assert records[0]["session_service"] is not server.session_service
        assert records[1]["session_service"] is not records[0]["session_service"]
        first = await records[0]["session_service"].list_sessions(app_name=server.APP_NAME, user_id=server.USER_ID)
        second = await records[1]["session_service"].list_sessions(app_name=server.APP_NAME, user_id=server.USER_ID)
        assert first.sessions[0].id != old.id and second.sessions[0].id != first.sessions[0].id

    asyncio.run(scenario())
    assert len(requests) == 4 and not rig.direct.calls
    assert all(isinstance(record["agent"].model, LiteLlm) for record in records)
    for request in requests:
        assert request["model"] == "groq/openai/gpt-oss-120b"
        assert request["temperature"] == 0.25 and request["max_completion_tokens"] == 900
        assert request["seed"] == 7 and request["top_p"] == 0.9
        assert request.get("response_format") is None and request["tools"]
        assert request["num_retries"] == 0 and 0 < request["timeout"] <= 15
        outgoing = json.dumps(request["messages"], default=str)
        assert not any(secret in outgoing for secret in ("PRIVATE GEMINI HISTORY", "private-media", "private-media-bytes"))
    assert packet["matches"][0]["raw_bytes"] == b"private-media-bytes"
    assert "googleapis.com" in packet["matches"][0]["evidence"]
