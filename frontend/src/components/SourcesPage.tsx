import { BookOpen, Layers } from "lucide-react";
import type { AskResponse, GenerationEvidence, Match, RackSource } from "../types";
import { evidenceAnchor, evidenceWeight, finite, groupEvidence, pageLabel } from "../lib/attribution";
import { AnswerContent } from "./AnswerContent";
import { ExternalSources } from "./ExternalSources";

function score(value: unknown) {
  return finite(value) ? value.toFixed(4) : "Unavailable";
}

function EvidenceCard({ match, supplied, known }: { match: Match; supplied?: GenerationEvidence; known: boolean }) {
  const weight = evidenceWeight(match);
  return <details className="source-evidence" id={evidenceAnchor(match.id)} tabIndex={-1}>
    <summary>
      <span className="source-evidence-id">{match.id}</span>
      <span>{pageLabel(match.metadata)}</span>
      <span className={`source-badge ${supplied ? "supplied" : ""}`}>
        {supplied ? "Supplied to generation" : known ? "Retrieval only" : "Generation evidence unknown"}
      </span>
    </summary>
    <div className="source-evidence-body">
      <p><strong>{match.title}</strong> · {match.modality} · Source ID: {match.source_id}</p>
      <dl className="source-scores">
        <div><dt>Retrieval similarity</dt><dd>{score(match.similarity)}</dd></div>
        <div><dt>Reranker relevance</dt><dd>{score(match.relevance)}</dd></div>
        <div><dt>Share weight</dt><dd>{weight ? `${score(weight.value)} (${weight.basis})` : "Unavailable"}</dd></div>
      </dl>
      <p>Reranker reason: {match.reason || "Not recorded"}</p>
      <h4>Original retrieved chunk</h4>
      <blockquote>{match.text}</blockquote>
      {supplied && supplied.evidence !== match.text && <>
        <h4>Serialized generation passage</h4><blockquote>{supplied.evidence}</blockquote>
      </>}
    </div>
  </details>;
}

export function ClaimAttribution({ response }: { response: AskResponse }) {
  const supplied = new Map((response.generation_evidence ?? []).map(item => [item.citation, item]));
  const claims = response.claims ?? [];
  const available = !response.verification_unavailable && Array.isArray(response.claims);
  return <section className="panel sources-section" aria-labelledby="claim-attribution-heading">
    <h3 id="claim-attribution-heading">Claim-to-evidence attribution</h3>
    <p>These are the existing verifier’s heuristic claim records. They do not prove correctness or establish sentence-level causal attribution.</p>
    {response.verification_scope === "indexed_only" && <p className="sources-notice">Indexed-only verification: these claims and scores do not validate external web sources. A claim unsupported by indexed evidence may still cite unverified web evidence.</p>}
    {!available ? <p className="sources-notice">Verification unavailable: {response.verification_unavailable || "No verification records returned for this answer."}</p>
      : claims.length === 0 ? <p className="sources-notice">No claim records returned. No claim-to-source relationships can be established.</p>
      : <ol className="source-claims">{claims.map((claim, index) => {
        const passages = claim.evidence_ids.map(id => supplied.get(id));
        const linked = claim.supported && passages.length > 0 && passages.every(Boolean);
        return <li key={index}>
          <span className={`source-badge ${linked ? "supplied" : "unverified"}`}>
            {!claim.supported ? "Unsupported claim" : linked ? "Supported by verifier" : "Support unavailable"}
          </span>
          <p>{claim.claim}</p>
          {linked ? <details className="source-claim-passages">
            <summary>Inspect {passages.length} supporting passage{passages.length === 1 ? "" : "s"}</summary>
            {passages.map((passage, passageIndex) => <div key={passageIndex}>
              <a href={`#${evidenceAnchor(passage!.citation)}`} onClick={event => {
                const card = event.currentTarget.ownerDocument.getElementById(evidenceAnchor(passage!.citation));
                if (card) { card.setAttribute("open", ""); card.focus(); }
              }}>{passage!.source} · {passage!.citation}</a>
              <p>{pageLabel(passage!.metadata)}</p>
              <blockquote>{passage!.evidence}</blockquote>
            </div>)}
          </details> : <p>{claim.supported
            ? "The recorded evidence IDs could not be resolved against the explicit generation packet. No supporting passages are inferred."
            : "The verifier did not establish evidence support for this claim."}</p>}
        </li>;
      })}</ol>}
    {(response.unsupported_claims ?? []).filter(claim => !claims.some(record => record.claim === claim && !record.supported)).map((claim, index) =>
      <p className="sources-notice" key={index}><strong>Unsupported claim:</strong> {claim}</p>)}
  </section>;
}

export function SourcesPage({ active, response, sources, isAsking = false, error = "" }: {
  active: boolean;
  response: AskResponse | null;
  sources: RackSource[] | null;
  isAsking?: boolean;
  error?: string;
}) {
  const groups = groupEvidence(response?.matches ?? []);
  const generation = response?.generation_evidence;
  const known = Array.isArray(generation);
  const supplied = new Map((generation ?? []).map(item => [item.citation, item]));
  return <section className="sources-page" id="sources-page" role="tabpanel" aria-labelledby="sources-tab" hidden={!active}>
    <header className="sources-page-heading">
      <span className="evaluation-eyebrow"><Layers size={14} /> Answer transparency</span>
      <h2>Sources & answer attribution</h2>
      <p>Inspect the current answer’s indexed evidence, generation packet, and verified claim links.</p>
    </header>
    {!response ? <section className="panel sources-section">
      <h3>{isAsking ? "Preparing answer evidence…" : error ? "No completed answer for this request" : "Ask a question to inspect its sources"}</h3>
      <p>{isAsking ? "Attribution will appear when the current request completes." : error || "Open Workspace, select indexed sources, and ask a question. This page will show that answer’s evidence."}</p>
    </section> : <>
      <section className="panel sources-section sources-answer" aria-labelledby="source-answer-heading">
        <h3 id="source-answer-heading">Current answer</h3>
        <p><strong>Submitted question:</strong> {response.query || "Not recorded"}</p>
        <AnswerContent answer={response.answer} externalEvidence={response.external_generation_evidence} />
        <div className="sources-counts">
          <span>{groups.length} indexed documents</span>
          <span>{response.matches.length} final retrieved chunks</span>
          <span>{known ? generation.length : "Unknown"} indexed chunks supplied to generation</span>
          {response.external_generation_evidence && <span>{response.external_generation_evidence.length} external passages supplied to generation</span>}
        </div>
        <p>The generation packet is the evidence handed to answer synthesis, including its ADK retrieval tool. Provider adapters may sanitize text; this does not prove the model consumed or used every passage.</p>
        {response.indexed_insufficient_evidence && !response.insufficient_evidence && <p className="sources-notice">Indexed evidence alone was insufficient. External evidence was supplied as supplemental context alongside any selected indexed passages.</p>}
        {response.insufficient_evidence && <p className="sources-notice">Insufficient evidence. Retrieved chunks were withheld from answer generation and must not be treated as support for this answer.</p>}
        {!known && <p className="sources-notice">Generation evidence was not recorded by this backend. Retrieved evidence is not assumed to have reached generation.</p>}
        {known && generation.length === 0 && !(response.external_generation_evidence?.length) && <p className="sources-notice">No evidence was supplied to answer generation.</p>}
      </section>

      <section className="panel sources-section" aria-labelledby="indexed-utilization-heading">
        <h3 id="indexed-utilization-heading"><BookOpen size={18} /> Indexed-source utilization</h3>
        <p>Retrieval evidence share measures each document’s relative weight in the final retrieved/reranked evidence set. It is not actual causal contribution to generated text.</p>
        <details className="sources-method"><summary>How retrieval evidence share is calculated</summary>
          <p>For each final retrieved chunk, use finite reranker relevance in [0, 1]. If unavailable, use finite retrieval similarity in [−1, 1], clamped at zero. A real relevance of zero stays zero. A document’s share is 100 × its summed weights ÷ the summed weights of all final chunks. Scores from these different stages are a retrieval proxy, not calibrated probabilities.</p>
          <p>If any chunk has no usable score, or the total weight is zero, all percentages are unavailable. Counts never substitute for scores. Percentages are rounded to one decimal and may not sum to exactly 100%.</p>
        </details>
        {groups.length === 0 ? <p className="sources-notice">No final retrieved evidence for this answer.</p> : <>
          <div className="sources-utilization">{groups.map(group => <article key={group.sourceId}>
            <div className="source-utilization-heading"><h4>{group.title}</h4><strong>{group.share === null ? "Unavailable" : `${group.share.toFixed(1)}%`}</strong></div>
            <p className="source-badge">Indexed document · {group.modality}</p>
            <p className="source-evidence-id">Source ID: {group.sourceId}</p>
            <p>{group.matches.length} retrieved chunks · {known ? group.matches.filter(match => supplied.has(match.id)).length : "Unknown"} supplied to generation</p>
            <p>Retrieval evidence share</p>
            {group.share !== null && <div className="source-share-track" aria-hidden="true"><div style={{ width: `${group.share}%` }} /></div>}
            {sources !== null && !sources.some(source => source.id === group.sourceId) && <p className="sources-notice">Source no longer indexed. Evidence below is the retained answer snapshot.</p>}
          </article>)}</div>
          {groups.some(group => group.share === null) && <p className="sources-notice">Share unavailable: one or more scores are missing, or all evidence weights are zero.</p>}
        </>}
      </section>

      <section className="panel sources-section" aria-labelledby="retrieved-evidence-heading">
        <h3 id="retrieved-evidence-heading">Retrieved evidence explorer</h3>
        <p>Final retrieved/reranked chunks, grouped by indexed document. Expand a chunk to inspect its original text and scores.</p>
        {groups.length === 0 && <p className="sources-notice">No retrieved chunks to inspect.</p>}
        {groups.map(group => <section className="source-document" key={group.sourceId} aria-label={`Evidence from ${group.title}`}>
          <h4>{group.title}</h4>
          {group.matches.map(match => <EvidenceCard key={match.id} match={match} supplied={supplied.get(match.id)} known={known} />)}
        </section>)}
      </section>
      <ClaimAttribution response={response} />
    </>}
    <ExternalSources response={response} />
  </section>;
}
