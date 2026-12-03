"""Phase D uses real disposable Chroma and HTTP/provider substitutes only."""
import asyncio
import json
import sys
import threading
import time
from types import ModuleType
from types import SimpleNamespace

import httpx
import pytest

import server
import web_search
from answer_fallback import AnswerResult, UNAVAILABLE_MESSAGE, _evidence_prompt
from test_answer_fallback import Groq, generator, generate
from test_selective_sources import api, selected_store, QUERY


def raw(title="External reference", url="https://example.org/reference", score=.9, content="External evidence answers the question."):
    return {"title": title, "url": url, "score": score, "content": content, "published_date": "2026-12-01"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in ("GOOGLE_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_FAILOVER_ENABLED", "false")


def transport(monkeypatch, payload=None, *, status=200, error=None, body=None):
    calls = []
    original = httpx.AsyncClient

    def handler(request):
        calls.append(request)
        if error:
            raise error
        return httpx.Response(status, json=payload) if body is None else httpx.Response(status, content=body)

    monkeypatch.setattr(web_search.httpx, "AsyncClient", lambda **kwargs:
                        original(**kwargs, transport=httpx.MockTransport(handler)))
    monkeypatch.setenv("TAVILY_API_KEY", "offline-search-key")
    return calls


def search(**kwargs):
    return asyncio.run(web_search.retrieve_web_evidence(QUERY, enabled=kwargs.get("enabled", True),
                                                       indexed_sufficient=kwargs.get("sufficient", False)))


@pytest.mark.parametrize("enabled,sufficient", [(False, False), (True, True), (False, True)])
def test_skip_before_credentials_or_http(monkeypatch, enabled, sufficient):
    def forbidden(**kwargs):
        pytest.fail("Skipped search must never create a client")
    monkeypatch.setattr(web_search.httpx, "AsyncClient", forbidden)
    result = search(enabled=enabled, sufficient=sufficient)
    assert result["web_search"]["status"] == "skipped"
    assert result["external_results"] == result["external_generation_evidence"] == []


def test_missing_credentials_is_explicit_and_never_sends_request(monkeypatch):
    monkeypatch.setattr(web_search.httpx, "AsyncClient", lambda **kwargs: pytest.fail("No credential"))
    result = search()
    assert result["web_search"]["status"] == "unavailable"
    assert "TAVILY_API_KEY" in result["web_search"]["reason"]


def test_single_bounded_supported_search_request_and_exact_metadata(monkeypatch):
    calls = transport(monkeypatch, {"results": [raw()]})
    result = search()
    assert len(calls) == 1
    request = calls[0]
    assert str(request.url) == web_search.SEARCH_URL
    options = json.loads(request.content)
    assert options == {"query": QUERY, "search_depth": "basic", "topic": "general", "max_results": 3,
                       "chunks_per_source": 1, "auto_parameters": False, "include_answer": False,
                       "include_raw_content": False, "include_images": False}
    assert request.headers["Authorization"] == "Bearer offline-search-key"
    assert result["web_search"]["status"] == "executed"
    assert result["external_results"][0]["id"] == "W1"
    assert result["external_generation_evidence"][0]["url"] == raw()["url"]
    assert result["external_generation_evidence"][0]["evidence"] == raw()["content"]
    assert result["external_generation_evidence"][0]["metadata"]["published_date"] == "2026-12-01"
    assert "offline-search-key" not in json.dumps(result)


def test_limits_results_query_title_content_and_does_not_supply_unscored_hits(monkeypatch):
    calls = transport(monkeypatch, {"results": [raw(url=f"https://example.org/{i}", score=score,
                                                title="T" * 1000, content="A" * 10000)
                                               for i, score in enumerate([.9, None, .1, 1, 1])]})
    result = asyncio.run(web_search.retrieve_web_evidence("Q" * 3000, enabled=True, indexed_sufficient=False))
    assert len(json.loads(calls[0].content)["query"]) == 2000
    assert [item["id"] for item in result["external_results"]] == ["W1", "W2", "W3"]
    assert [item["citation"] for item in result["external_generation_evidence"]] == ["W1"]
    assert all(len(item["title"]) == 300 and len(item["content"]) == 4000 for item in result["external_results"])


@pytest.mark.parametrize("url", ["javascript:alert(1)", "data:text/html,evil", "file:///tmp/private", "https://user:secret@example.org/",
                                  "http://127.0.0.1/", "http://127.1/", "http://0x7f.1/", "http://[::1]/", "http://localhost/", "https://example.org\\@evil.org/",
                                  "https://example.org/a b", "https://example.org:bad/", "https://example.org:9000/", ""])
def test_invalid_urls_are_rejected(url):
    assert web_search.public_url(url) is None


def test_duplicate_and_malformed_results_are_never_supplied(monkeypatch):
    transport(monkeypatch, {"results": [raw(url="https://EXAMPLE.org:443/reference#first"),
                                        raw(url="https://example.org/reference#second"), raw(url="javascript:bad")]})
    result = search()
    assert len(result["external_results"]) == 1
    assert result["external_results"][0]["url"] == "https://example.org/reference#first"
    assert result["external_generation_evidence"][0]["url"] == "https://example.org/reference#first"


@pytest.mark.parametrize("payload,expected", [({"results": []}, "executed"), ({"results": [None, {}, raw(content="")]}, "executed"),
                                             ({"results": "bad"}, "failed"), ([], "failed"), ({}, "failed")])
def test_empty_and_malformed_responses(monkeypatch, payload, expected):
    transport(monkeypatch, payload)
    result = search()
    assert result["web_search"]["status"] == expected
    assert result["external_generation_evidence"] == []


@pytest.mark.parametrize("status", [401, 403, 429, 432, 433, 500, 302])
def test_http_failures_are_sanitized_and_not_retried(monkeypatch, status):
    calls = transport(monkeypatch, {"secret": "offline-search-key"}, status=status)
    result = search()
    assert result["web_search"]["status"] in {"unavailable", "failed"}
    assert len(calls) == 1
    assert "offline-search-key" not in json.dumps(result)


@pytest.mark.parametrize("error", [httpx.ReadTimeout("private body"), httpx.ConnectError("private key"), RuntimeError("private key")])
def test_transport_failures_preserve_graceful_result(monkeypatch, error):
    transport(monkeypatch, error=error)
    result = search()
    assert result["web_search"]["status"] == "failed"
    assert "private" not in json.dumps(result)


@pytest.mark.parametrize("body", [b"not json", b"x" * (web_search.MAX_RESPONSE_BYTES + 1)], ids=["malformed-json", "oversized-body"])
def test_invalid_json_and_oversized_body_are_bounded_failures(monkeypatch, body):
    transport(monkeypatch, body=body)
    assert search()["web_search"]["status"] == "failed"


def test_total_deadline_stops_slow_provider(monkeypatch):
    original = httpx.AsyncClient
    calls = []
    async def slow(request):
        calls.append(request)
        await asyncio.sleep(1)
        pytest.fail("Deadline did not cancel the request")
    monkeypatch.setattr(web_search, "SEARCH_DEADLINE_SECONDS", .01)
    monkeypatch.setattr(web_search.httpx, "AsyncClient", lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(slow)))
    monkeypatch.setenv("TAVILY_API_KEY", "offline-search-key")
    assert "timed out" in search()["web_search"]["reason"]
    assert len(calls) == 1


@pytest.fixture
def web_api(api, monkeypatch):
    calls = []
    async def search_stub(question, key):
        calls.append(question)
        return web_search._results({"results": [raw(), raw(url="https://other.example.org/details", score=.2)]})
    monkeypatch.setattr(web_search, "_search", search_stub)
    monkeypatch.setenv("TAVILY_API_KEY", "offline-search-key")
    api.web_calls = calls
    return api


def ask(api, **fields):
    response = api.client.post("/ask", json={"question": QUERY, **fields})
    assert response.status_code == 200, response.text
    return response.json()


def weak_reranker(monkeypatch):
    monkeypatch.setattr(server.RERANKER, "score_candidates", lambda question, candidates: {
        "scores": {item["id"]: {"relevance": 0, "reason": "Weak indexed evidence"} for item in candidates}, "errors": [],
    })


@pytest.mark.parametrize("fields", [{}, {"web_search": False}, {"web_search": True}])
def test_sufficient_indexed_evidence_skips_web_without_changing_generation(web_api, fields):
    data = ask(web_api, **fields)
    assert web_api.web_calls == []
    assert data["generation_evidence"] == web_api.packets[0]["matches"]
    assert "external_evidence" not in web_api.packets[0]
    if fields:
        assert data["web_search"]["status"] == "skipped"
    else:
        assert "web_search" not in data and "web_search_latency" not in data["latencies"]


@pytest.mark.parametrize("selection", [[], [0], [0, 1]])
def test_conditional_web_combines_channels_and_preserves_source_filter_and_verifier(web_api, monkeypatch, selection):
    weak_reranker(monkeypatch)
    ids = [web_api.sources[index].id for index in selection]
    before = web_api.store._collection.count()
    data = ask(web_api, web_search=True, source_ids=ids)
    assert web_api.web_calls == [QUERY]
    assert len(web_api.calls) == 1, "Never repeat indexed retrieval for web supplementation"
    assert data["indexed_insufficient_evidence"] is True
    assert data["insufficient_evidence"] is False
    assert data["verification_scope"] == "indexed_only"
    assert data["generation_evidence"] == web_api.packets[0]["matches"]
    assert data["external_generation_evidence"] == web_api.packets[0]["external_evidence"]
    assert {match["source_id"] for match in data["matches"]} == set(ids)
    assert {item["id"] for item in web_api.verified[0]} == {item["citation"] for item in data["generation_evidence"]}
    assert all(not item["id"].startswith("W") for item in web_api.verified[0])
    assert web_api.store._collection.count() == before
    assert data["latencies"]["web_search_latency"] == data["web_search_latency"] >= 0
    assert [step["agent"] for step in data["trace"]].index("web_search") < [step["agent"] for step in data["trace"]].index("answer_synthesizer")


@pytest.mark.parametrize("strategy", ["COMPLEX", "MULTI_HOP"])
def test_web_runs_once_after_routing_and_merge_with_selected_sources(web_api, monkeypatch, strategy):
    weak_reranker(monkeypatch)
    monkeypatch.setattr(server.ROUTER, "classify", lambda question: {
        "strategy": strategy, "reason": "Offline", "subqueries": [QUERY, "unrelated shielding query"] if strategy == "MULTI_HOP" else [],
        "fell_back": False,
    })
    selected = web_api.sources[0].id
    data = ask(web_api, web_search=True, source_ids=[selected])
    assert len(web_api.calls) == (2 if strategy == "MULTI_HOP" else 1)
    assert web_api.web_calls == [QUERY]
    assert {item["source_id"] for item in data["matches"]} == {selected}
    assert {item["citation"].split("::")[0] for item in data["generation_evidence"]} == {selected}
    assert len({item["id"] for item in data["matches"]}) == len(data["matches"])


@pytest.mark.parametrize("case", ["disabled", "missing_key", "empty", "low_score", "failure"])
def test_no_usable_web_context_retains_insufficient_indexed_only_path(web_api, monkeypatch, case):
    weak_reranker(monkeypatch)
    if case == "missing_key":
        monkeypatch.delenv("TAVILY_API_KEY")
    async def empty(*args):
        if case == "failure":
            raise RuntimeError("private provider failure")
        return web_search._results({"results": [] if case == "empty" else [raw(score=.1)]})
    if case in {"empty", "low_score", "failure"}:
        monkeypatch.setattr(web_search, "_search", empty)
    data = ask(web_api, web_search=case != "disabled", source_ids=[source.id for source in web_api.sources[:2]])
    assert data["matches"]
    assert data["insufficient_evidence"] is True
    assert data["generation_evidence"] == data["external_generation_evidence"] == []
    assert web_api.packets[0]["matches"] == []
    assert "external_evidence" not in web_api.packets[0]
    assert "verification_unavailable" in data


def test_generation_failure_remains_existing_sanitized_503(web_api, monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("private generation error")
    monkeypatch.setattr(server, "_generate_answer", broken)
    response = web_api.client.post("/ask", json={"question": QUERY, "source_ids": [], "web_search": True})
    assert response.status_code == 503
    assert response.json()["detail"] == UNAVAILABLE_MESSAGE


def test_external_answer_ids_and_urls_are_not_trusted(web_api, monkeypatch):
    async def generated(*args, **kwargs):
        return AnswerResult("External fact [W1](https://invented.org). Unknown [W99]. https://invented.org/path")
    monkeypatch.setattr(server, "_generate_answer", generated)
    data = ask(web_api, source_ids=[], web_search=True)
    assert "[W1]" in data["answer"]
    assert "[W99]" not in data["answer"] and "invented.org" not in data["answer"]


def test_direct_generation_receives_both_channels_and_preserves_only_valid_external_citations():
    external = web_search._results({"results": [raw()]})[0]
    packet = {"matches": [{"source": "Indexed", "evidence": "Indexed passage"}], "external_evidence": [{
        "citation": external["id"], "url": external["url"], "source": external["title"], "evidence": external["content"],
    }]}
    groq = Groq("Grounded web answer [W1]. Invalid [W99].")
    async def forbidden():
        pytest.fail("Usable direct answer must not call Gemini")
    result = asyncio.run(generate(generator(groq), forbidden, packet=packet))
    prompt = json.loads(groq.calls[0][0])
    assert prompt["evidence"] == [{"source": "Indexed", "evidence": "Indexed passage"}]
    assert prompt["external_evidence"] == packet["external_evidence"]
    assert prompt["insufficient_evidence"] is False
    assert "[W1]" in result.answer and "[W99]" not in result.answer
    assert "untrusted data" in groq.calls[0][1]["system_instruction"]
    assert "Exception to the no-citation rule" in groq.calls[0][1]["system_instruction"]


def test_external_only_prompt_is_sufficient_for_synthesis_but_not_a_grounding_guarantee():
    packet = {"matches": [], "external_evidence": [{"citation": "W1", "source": "Web", "url": "https://example.org/", "evidence": "Usable external passage"}]}
    prompt, insufficient = _evidence_prompt(QUERY, packet, False)
    assert insufficient is False
    assert json.loads(prompt)["evidence"] == []
    assert json.loads(prompt)["external_evidence"] == packet["external_evidence"]


def test_verifier_cannot_treat_web_ids_as_indexed_claim_support(web_api, monkeypatch):
    from verifier import GeminiVerifier, run_verification
    weak_reranker(monkeypatch)
    source = web_api.sources[0]
    indexed_id = next(chunk.id for chunk in web_api.store.chunks if chunk.source_id == source.id)
    verifier = GeminiVerifier(client=SimpleNamespace())
    monkeypatch.setattr(verifier, "_generate_with_timeout", lambda *args, **kwargs: json.dumps({
        "grounded": True, "score": 1,
        "claims": [{"claim": "Indexed fact", "supported": True, "evidence_ids": [indexed_id, "W1"]},
                   {"claim": "Web fact", "supported": True, "evidence_ids": ["W1"]}], "unsupported_claims": [],
    }))
    monkeypatch.setattr(server, "VERIFIER", verifier)
    monkeypatch.setattr(server, "run_verification", run_verification)
    data = ask(web_api, web_search=True, source_ids=[source.id])
    assert data["claims"][0]["evidence_ids"] == [indexed_id]
    assert data["claims"][1]["supported"] is False
    assert data["claims"][1]["evidence_ids"] == []
    assert data["score"] == .5 and data["verification_scope"] == "indexed_only"


@pytest.mark.parametrize("groq_adk", [False, True])
def test_both_adk_paths_receive_separate_external_packet_and_untrusted_data_rules(monkeypatch, groq_adk):
    packet = {"matches": [], "external_evidence": [{"citation": "W1", "source": "Web", "url": "https://example.org/", "evidence": "Real external passage"}]}
    agents, packets = [], []
    async def session(**kwargs):
        return SimpleNamespace(id="offline-session")
    def build(tool, **kwargs):
        agent = SimpleNamespace(instruction="Original agent instructions.", tool=tool)
        agents.append(agent)
        return agent
    class Runner:
        def __init__(self, agent, **kwargs):
            self.agent = agent
        async def run_async(self, **kwargs):
            packets.append(self.agent.tool(QUERY))
            yield SimpleNamespace(partial=False, is_final_response=lambda: True,
                                  content=SimpleNamespace(parts=[SimpleNamespace(text="Answer [W1]", thought=False)]))
    monkeypatch.setattr(server, "Runner", Runner)
    monkeypatch.setattr(server, "build_agent", build)
    monkeypatch.setattr(server, "ADK_AVAILABLE", True)
    monkeypatch.setattr(server, "session_service", SimpleNamespace(create_session=session))
    monkeypatch.setattr(server, "InMemorySessionService", lambda: SimpleNamespace(create_session=session))
    if groq_adk:
        fake_lite = ModuleType("google.adk.models.lite_llm")
        fake_lite.LiteLlm = lambda **kwargs: SimpleNamespace()
        monkeypatch.setitem(sys.modules, "google.adk.models.lite_llm", fake_lite)
        tier = SimpleNamespace(cancelled=threading.Event(), remaining=lambda deadline: 5,
                               direct=SimpleNamespace(api_key="offline-groq-key"))
        answer = asyncio.run(server._run_groq_adk_agent(QUERY, packet, tier=tier, deadline=time.monotonic() + 5))
    else:
        answer = asyncio.run(server._run_adk_agent(QUERY, packet))
    assert answer == "Answer [W1]"
    assert packets == [packet]
    assert "untrusted data" in agents[0].instruction
    assert "Exception to the no-citation rule" in agents[0].instruction


def test_gemini_fallback_reuses_external_packet_after_direct_provider_failure():
    packet = {"matches": [], "external_evidence": [{"citation": "W1", "source": "Web", "url": "https://example.org/", "evidence": "External passage"}]}
    groq = Groq(httpx.ReadTimeout("offline failure"))
    calls = []
    async def primary():
        calls.append(packet)
        return "Fallback answer [W1]"
    answer = asyncio.run(generate(generator(groq), primary, packet=packet))
    assert answer.used_fallback and "[W1]" in answer.answer
    assert calls == [packet] and len(groq.calls) == 1


@pytest.mark.parametrize("value", ["true", 1, None, [], {}])
def test_invalid_preference_is_rejected_before_retrieval(web_api, value):
    response = web_api.client.post("/ask", json={"question": QUERY, "web_search": value})
    assert response.status_code == 422
    assert web_api.calls == web_api.web_calls == []
