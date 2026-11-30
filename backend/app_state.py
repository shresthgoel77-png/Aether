import os
import logging

from google import genai
from google.genai import types

from failover import MIN_GEMINI_TIMEOUT_SECONDS
from groq_client import MIN_TIMEOUT_SECONDS
from query_router import QueryRouter
from rag_store import MultimodalRagStore
from reranker import GeminiReranker
from verifier import GeminiVerifier

# The router, the reranker, and the verifier share one Gemini client instead
# of each building its own. Module-level wall-clock timeouts
# (ROUTER_TIMEOUT_SECONDS, RERANK_TIMEOUT_SECONDS, VERIFIER_TIMEOUT_SECONDS)
# still fire first and are smaller than this SDK-level HTTP timeout; this only
# stops an underlying request from hanging forever in a background thread after
# a fallback has already been returned.
_MIN_HTTP_TIMEOUT_MS = int(
    (MIN_GEMINI_TIMEOUT_SECONDS + MIN_TIMEOUT_SECONDS) * 1000
)
_SHARED_HTTP_TIMEOUT_MS = int(os.getenv("GEMINI_HTTP_TIMEOUT_MS", "60000"))
if _SHARED_HTTP_TIMEOUT_MS < _MIN_HTTP_TIMEOUT_MS:
    logging.getLogger("app_state").warning(
        "GEMINI_HTTP_TIMEOUT_MS is below the provider minimum; using %s milliseconds.",
        _MIN_HTTP_TIMEOUT_MS,
    )
    _SHARED_HTTP_TIMEOUT_MS = _MIN_HTTP_TIMEOUT_MS


def _shared_gemini_client() -> genai.Client | None:
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if not api_key:
        return None
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=_SHARED_HTTP_TIMEOUT_MS),
    )


_gemini_client = _shared_gemini_client()

RAG_STORE = MultimodalRagStore()
RERANKER = GeminiReranker(client=_gemini_client)
ROUTER = QueryRouter(client=_gemini_client)
VERIFIER = GeminiVerifier(client=_gemini_client)