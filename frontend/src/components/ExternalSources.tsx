import { Globe } from "lucide-react";
import type { AskResponse } from "../types";
import { externalUrl } from "../lib/externalSources";
import { finite } from "../lib/attribution";

export function WebSearchStatus({ response }: { response: AskResponse }) {
  const state = response.web_search;
  return <p className="web-search-status" role="status">
    <strong>Web search: {state?.status ?? "not recorded"}</strong>
    {" · "}{state?.reason || "Web-search execution was not recorded for this answer."}
  </p>;
}

export function ExternalSources({ response, compact = false }: { response: AskResponse | null; compact?: boolean }) {
  const results = response?.external_results ?? [];
  const supplied = new Map((response?.external_generation_evidence ?? []).map(item => [item.citation, item]));
  const known = Array.isArray(response?.external_generation_evidence);
  return <section className={compact ? "workspace-external" : "panel sources-section sources-external"} aria-label="External web sources">
    <h3><Globe size={18} /> External web sources</h3>
    {compact && <p>Web support is not independently verified.</p>}
    {response ? <WebSearchStatus response={response} /> : <p>Ask a question with Web Search enabled to inspect external sources.</p>}
    {!compact && <p>URLs added to the index are indexed documents. These external results are separate and never saved to the document index. The existing verifier checks indexed evidence only; it does not verify external claims.</p>}
    {results.length === 0 && <p>No external search results for this answer.</p>}
    {results.map(result => {
      const url = externalUrl(result.url);
      const evidence = supplied.get(result.id);
      return <article key={result.id} className="external-source" id={compact ? undefined : `external-source-${result.id}`}>
        <span className="source-badge external">External web · {result.id}</span>
        <span className="source-badge">{evidence ? "Supplied to generation" : known ? "Returned by search only" : "Generation evidence unknown"}</span>
        <h4>{result.title}</h4>
        {url ? <a href={url} target="_blank" rel="noopener noreferrer">{result.url}</a> : <p>Invalid source URL; link unavailable.</p>}
        {!compact && <>
          <p>Provider: {response?.web_search?.provider || "Not recorded"} · Search relevance: {finite(result.score) ? result.score.toFixed(4) : "Unavailable"}</p>
          <p>Retrieved: {result.retrieved_at || "Not recorded"} · Published: {result.published_date || "Not recorded"}</p>
          <details><summary>Inspect search passage</summary><blockquote>{result.content}</blockquote>
            {evidence && evidence.evidence !== result.content && <><h4>Generation passage</h4><blockquote>{evidence.evidence}</blockquote></>}
          </details>
        </>}
      </article>;
    })}
    {results.length > 0 && !compact && <p>Search relevance is a provider heuristic. Returned results need a score of at least 0.5 to be supplied to generation. Citations show references made by the answer, not independently verified support.</p>}
  </section>;
}
