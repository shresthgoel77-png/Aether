import {
  Activity,
  Bot,
  Box,
  BrainCircuit,
  FileText,
  Link,
  Loader2,
  MessageSquare,
  Plus,
  RadioTower,
  Send,
  Sparkles,
  Upload,
  Video,
  ChevronDown,
  ChevronUp,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { API } from "./lib/api";
import { formatBytes, formatScore, scorePct } from "./lib/format";
import { sampleText } from "./lib/constants";
import { modalityIcon } from "./lib/modalityIcon";
import { AnswerContent } from "./components/AnswerContent";
import { EvaluationPage } from "./components/EvaluationPage";
import { PipelinePanel } from "./components/PipelinePanel";
import { SourceRow } from "./components/SourceRow";
import { SourcesPage } from "./components/SourcesPage";
import { ExternalSources, WebSearchStatus } from "./components/ExternalSources";
import type { AskResponse, Latencies, Match, RackSource, SpaceSnapshot, VerificationState } from "./types";

export default function App() {
  const [space, setSpace] = useState<SpaceSnapshot | null>(null);
  const [selectedSourceIds, setSelectedSourceIds] = useState<string[] | null>(null);
  const [tab, setTab] = useState<"text" | "url" | "file">("text");
  const [title, setTitle] = useState("Gemini Embedding 2 field note");
  const [text, setText] = useState(sampleText);
  const [url, setUrl] = useState("https://developers.googleblog.com/building-with-gemini-embedding-2/");
  const [notes, setNotes] = useState("Uploaded multimodal source for the agentic RAG workspace.");
  const [question, setQuestion] = useState("How does Gemini Embedding 2 help agentic RAG across modalities?");
  const [answer, setAnswer] = useState("");
  const [attribution, setAttribution] = useState<AskResponse | null>(null);
  const [webSearchEnabled, setWebSearchEnabled] = useState(false);
  const [matches, setMatches] = useState<Match[]>([]);
  const [trace, setTrace] = useState<AskResponse["trace"]>([]);
  const [strategy, setStrategy] = useState<string | null>(null);
  const [routerReason, setRouterReason] = useState("");
  const [routerFellBack, setRouterFellBack] = useState(false);
  const [subqueries, setSubqueries] = useState<string[]>([]);
  const [candidateCount, setCandidateCount] = useState<number | null>(null);
  const [latencies, setLatencies] = useState<Latencies | null>(null);
  const [reranked, setReranked] = useState<boolean | null>(null);
  const [rerankFallback, setRerankFallback] = useState<boolean | null>(null);
  const [rerankReason, setRerankReason] = useState("");
  const [verification, setVerification] = useState<VerificationState | null>(null);
  const [insufficient, setInsufficient] = useState<boolean | null>(null);
  const [hasAsked, setHasAsked] = useState(false);
  const [isAddingSource, setIsAddingSource] = useState(false);
  const [isAsking, setIsAsking] = useState(false);
  const [removingSourceId, setRemovingSourceId] = useState<string | null>(null);
  const [sourceStatus, setSourceStatus] = useState("");
  const [sourceError, setSourceError] = useState("");
  const [qaStatus, setQaStatus] = useState("");
  const [qaError, setQaError] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [activeView, setActiveView] = useState<"workspace" | "sources" | "evaluation">("workspace");
  const [sourceListHeight, setSourceListHeight] = useState<number | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isAddSourceCollapsed, setIsAddSourceCollapsed] = useState(false);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const railRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const handleWindowResize = () => {
      const rail = railRef.current;
      if (!rail) return;
      const rect = rail.getBoundingClientRect();
      const resizerH = 14;
      const minSourceH = 140;
      const minAddH = 140;
      const maxSourceH = Math.max(minSourceH, rect.height - minAddH - resizerH);

      setSourceListHeight((prev) => {
        if (prev === null) return null;
        if (prev > maxSourceH) return maxSourceH;
        if (prev < minSourceH) return minSourceH;
        return prev;
      });
    };

    window.addEventListener("resize", handleWindowResize);
    return () => window.removeEventListener("resize", handleWindowResize);
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (isAddSourceCollapsed) return;
    if (e.button !== 0) return;
    e.preventDefault();
    setIsDragging(true);

    const onPointerMove = (moveEvent: PointerEvent) => {
      const rail = railRef.current;
      if (!rail) return;
      const rect = rail.getBoundingClientRect();
      const availableHeight = rect.height;
      const resizerH = 14;
      const minSourceH = 140;
      const minAddH = 140;

      const maxSourceH = Math.max(minSourceH, availableHeight - minAddH - resizerH);
      const rawH = moveEvent.clientY - rect.top - resizerH / 2;
      const clampedH = Math.round(Math.max(minSourceH, Math.min(rawH, maxSourceH)));
      setSourceListHeight(clampedH);
    };

    const onPointerUp = () => {
      setIsDragging(false);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
    };

    document.body.style.cursor = "row-resize";
    document.body.style.userSelect = "none";
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (isAddSourceCollapsed) return;
    const rail = railRef.current;
    if (!rail) return;
    const rect = rail.getBoundingClientRect();
    const resizerH = 14;
    const minSourceH = 140;
    const minAddH = 140;
    const maxSourceH = Math.max(minSourceH, rect.height - minAddH - resizerH);
    const currentH = sourceListHeight ?? (rect.height - resizerH) / 2;
    const step = 20;

    if (e.key === "ArrowUp") {
      e.preventDefault();
      setSourceListHeight(Math.round(Math.max(minSourceH, Math.min(currentH - step, maxSourceH))));
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setSourceListHeight(Math.round(Math.max(minSourceH, Math.min(currentH + step, maxSourceH))));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSourceListHeight(minSourceH);
    } else if (e.key === "End") {
      e.preventDefault();
      setSourceListHeight(maxSourceH);
    }
  };

  const sourceCount = space?.sources.length ?? 0;
  const pointCount = space?.points.length ?? 0;
  const provider = space?.provider ?? "loading";

  useEffect(() => {
    if (!space) return;
    const currentIds = new Set(space.sources.map((source) => source.id));
    setSelectedSourceIds((current) => current === null ? null : current.filter((id) => currentIds.has(id)));
  }, [space]);

  function toggleSource(sourceId: string) {
    setSelectedSourceIds((current) => {
      const ids = current ?? space?.sources.map((source) => source.id) ?? [];
      return ids.includes(sourceId) ? ids.filter((id) => id !== sourceId) : [...ids, sourceId];
    });
  }

  async function refreshSpace() {
    const res = await fetch(`${API}/space`);
    setSpace(await res.json());
  }

  useEffect(() => {
    refreshSpace().catch(() => undefined);
  }, []);

  async function addSource() {
    setIsAddingSource(true);
    setSourceError("");
    setSourceStatus(tab === "file" ? "Uploading and embedding media..." : "Embedding source...");
    try {
      let res: Response;
      if (tab === "text") {
        res = await fetch(`${API}/sources/text`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title, text, modality: "text" }),
        });
      } else if (tab === "url") {
        res = await fetch(`${API}/sources/url`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url, title: title || undefined }),
        });
      } else {
        const file = fileRef.current?.files?.[0];
        if (!file) {
          setSourceError("Choose a file first.");
          return;
        }
        const form = new FormData();
        form.append("title", title || file.name);
        form.append("file", file);
        form.append("notes", notes);
        res = await fetch(`${API}/sources/file`, { method: "POST", body: form });
      }

      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Source ingestion failed.");
      setSpace(data.space);
      setSourceStatus(`${data.source?.title || "Source"} embedded into the map.`);
    } catch (error) {
      setSourceError(error instanceof Error ? error.message : "Source ingestion failed.");
    } finally {
      setIsAddingSource(false);
    }
  }

  async function removeSource(source: RackSource) {
    const confirmed = window.confirm(`Remove "${source.title}" from this local vector space?`);
    if (!confirmed) return;

    setRemovingSourceId(source.id);
    setSourceError("");
    try {
      const res = await fetch(`${API}/sources/${source.id}`, { method: "DELETE" });
      if (!res.ok) throw new Error("Delete failed");
      const data = await res.json();
      setSpace(data.space);
      setMatches((current) => current.filter((match) => match.source_id !== source.id));
      setSourceStatus(`${source.title} removed.`);
    } catch (error) {
      setSourceError(error instanceof Error ? error.message : "Delete failed.");
    } finally {
      setRemovingSourceId(null);
    }
  }

  async function askQuestion() {
    if (!question.trim()) return;
    setIsAsking(true);
    setQaError("");
    setQaStatus("Retrieving evidence and asking the ADK coordinator...");
    setAnswer("");
    setAttribution(null);
    try {
      const res = await fetch(`${API}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: 6, source_ids: selectedSourceIds, web_search: webSearchEnabled }),
      });
      const data: AskResponse = await res.json();
      if (!res.ok) throw new Error((data as unknown as { detail?: string }).detail || "Question failed.");
      setAnswer(data.answer);
      setAttribution({ ...data, query: data.query ?? question });
      setMatches(data.matches ?? []);
      setTrace(data.trace ?? []);
      setStrategy(typeof data.strategy === "string" ? data.strategy : null);
      setRouterReason(data.router_reason ?? "");
      setRouterFellBack(Boolean(data.router_fell_back));
      setSubqueries(Array.isArray(data.subqueries) ? data.subqueries : []);
      setCandidateCount(
        typeof data.candidate_count === "number"
          ? data.candidate_count
          : Array.isArray(data.candidates)
            ? data.candidates.length
            : null,
      );
      setLatencies(data.latencies ?? {
        retrieval_latency: data.retrieval_latency,
        reranking_latency: data.reranking_latency,
        web_search_latency: data.web_search_latency,
        generation_latency: data.generation_latency,
        verification_latency: data.verification_latency,
        total_latency: data.total_latency,
      });
      setReranked(typeof data.reranked === "boolean" ? data.reranked : null);
      setRerankFallback(typeof data.rerank_fallback === "boolean" ? data.rerank_fallback : null);
      setRerankReason(data.rerank_reason ?? "");
      setInsufficient(typeof data.insufficient_evidence === "boolean" ? data.insufficient_evidence : null);
      if (typeof data.verification_unavailable === "string") {
        setVerification({ unavailable: true, reason: data.verification_unavailable });
      } else if (typeof data.grounded === "boolean" || typeof data.score === "number") {
        setVerification({
          unavailable: false,
          grounded: data.grounded ?? null,
          score: data.score ?? null,
          claims: Array.isArray(data.claims) ? data.claims : [],
          unsupported_claims: Array.isArray(data.unsupported_claims) ? data.unsupported_claims : [],
        });
      } else {
        setVerification({ unavailable: true, reason: "Verification did not run for this answer." });
      }
      setHasAsked(true);
      setSpace(data.space);
      setQaStatus(`Retrieved ${data.matches.length} citation${data.matches.length === 1 ? "" : "s"}.`);
    } catch (error) {
      setQaError(error instanceof Error ? error.message : "Something went wrong.");
    } finally {
      setIsAsking(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <BrainCircuit size={22} />
          </div>
          <div>
            <h1>Multi-modal Agentic RAG</h1>
            <p>Gemini Embedding 2 · Google ADK</p>
          </div>
        </div>

        <nav className="app-nav" role="tablist" aria-label="Workspace sections">
          <button
            type="button"
            role="tab"
            aria-selected={activeView === "workspace"}
            className={activeView === "workspace" ? "active" : ""}
            onClick={() => setActiveView("workspace")}
          >
            Workspace
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeView === "sources"}
            id="sources-tab"
            aria-controls="sources-page"
            className={activeView === "sources" ? "active" : ""}
            onClick={() => setActiveView("sources")}
          >
            Sources
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeView === "evaluation"}
            id="evaluation-tab"
            aria-controls="evaluation-page"
            className={activeView === "evaluation" ? "active" : ""}
            onClick={() => setActiveView("evaluation")}
          >
            Evaluation
          </button>
        </nav>

        <div className="status-strip">
          <span><RadioTower size={14} /> {provider}</span>
          <span><Box size={14} /> {pointCount} points</span>
          <span><Activity size={14} /> {sourceCount} sources</span>
        </div>
      </header>

      <EvaluationPage active={activeView === "evaluation"} />
      <SourcesPage active={activeView === "sources"} response={attribution}
        sources={space?.sources ?? null} isAsking={isAsking} error={qaError} />

      <section className="workspace" hidden={activeView !== "workspace"}>
        <aside className="left-rail" ref={railRef}>
          <section
            className="panel source-list"
            style={
              !isAddSourceCollapsed && sourceListHeight !== null
                ? { height: `${sourceListHeight}px`, flex: "0 0 auto" }
                : undefined
            }
          >
            <div className="panel-heading source-list-heading">
              <div>
                <h2>Indexed sources</h2>
                <p>
                  {selectedSourceIds === null
                    ? "Using all sources for the next question."
                    : `${selectedSourceIds.length} of ${sourceCount} selected for the next question.`}
                </p>
              </div>
              <button type="button" className="use-all-sources" onClick={() => setSelectedSourceIds(null)}>
                Use All Sources
              </button>
            </div>
            <div className="source-list-scroll">
              {space?.sources.map((source) => (
                <SourceRow
                  source={source}
                  key={source.id}
                  isRemoving={removingSourceId === source.id}
                  isSelected={selectedSourceIds === null || selectedSourceIds.includes(source.id)}
                  onToggle={toggleSource}
                  onRemove={removeSource}
                />
              ))}
            </div>
          </section>

          <div
            role="separator"
            aria-orientation="horizontal"
            aria-label="Resize panels"
            tabIndex={isAddSourceCollapsed ? -1 : 0}
            hidden={isAddSourceCollapsed}
            className={`sidebar-resizer ${isDragging ? "dragging" : ""}`}
            onPointerDown={handlePointerDown}
            onKeyDown={handleKeyDown}
            onDoubleClick={() => setSourceListHeight(null)}
            title="Drag vertically to resize. Double-click to reset."
          >
            <div className="resizer-handle-bar" />
          </div>

          <section
            className={`panel source-panel ${isAddSourceCollapsed ? "collapsed" : ""}`}
            style={
              !isAddSourceCollapsed && sourceListHeight !== null
                ? { flex: "1 1 0", height: "auto", maxHeight: "none" }
                : undefined
            }
          >
            <div className="panel-heading source-panel-heading">
              <div
                className="source-panel-heading-info"
                onClick={() => setIsAddSourceCollapsed((prev) => !prev)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setIsAddSourceCollapsed((prev) => !prev);
                  }
                }}
                aria-expanded={!isAddSourceCollapsed}
                aria-controls="add-source-content"
                style={{ cursor: "pointer", userSelect: "none", flex: 1 }}
              >
                <h2>Add source</h2>
                <p>Embed new evidence into the shared vector space.</p>
              </div>
              <div className="panel-heading-actions">
                <button
                  type="button"
                  className="icon-button"
                  onClick={refreshSpace}
                  aria-label="Refresh embedding space"
                  title="Refresh embedding space"
                >
                  <Activity size={16} />
                </button>
                <button
                  type="button"
                  className="icon-button collapse-toggle"
                  onClick={() => setIsAddSourceCollapsed((prev) => !prev)}
                  aria-expanded={!isAddSourceCollapsed}
                  aria-controls="add-source-content"
                  aria-label={isAddSourceCollapsed ? "Expand Add source" : "Collapse Add source"}
                  title={isAddSourceCollapsed ? "Expand Add source" : "Collapse Add source"}
                >
                  {isAddSourceCollapsed ? <ChevronDown size={16} /> : <ChevronUp size={16} />}
                </button>
              </div>
            </div>

            <div
              id="add-source-content"
              className="source-panel-body"
              hidden={isAddSourceCollapsed}
            >
              <div className="tabs" role="tablist">
                <button className={tab === "text" ? "active" : ""} onClick={() => setTab("text")}><FileText size={14} /> Text</button>
                <button className={tab === "url" ? "active" : ""} onClick={() => setTab("url")}><Link size={14} /> URL</button>
                <button className={tab === "file" ? "active" : ""} onClick={() => setTab("file")}><Upload size={14} /> File</button>
              </div>

              <label className="field-label">Title</label>
              <input value={title} onChange={(event) => setTitle(event.target.value)} aria-label="Source title" />

              {tab === "text" && (
                <>
                  <label className="field-label">Source text</label>
                  <textarea value={text} onChange={(event) => setText(event.target.value)} aria-label="Source text" />
                </>
              )}

              {tab === "url" && (
                <>
                  <label className="field-label">URL</label>
                  <input value={url} onChange={(event) => setUrl(event.target.value)} aria-label="URL source" />
                </>
              )}

              {tab === "file" && (
                <>
                  <label className="field-label">File</label>
                  <input
                    ref={fileRef}
                    type="file"
                    accept=".txt,.md,.pdf,image/*,audio/*,video/*"
                    onChange={(event) => {
                      const file = event.target.files?.[0] ?? null;
                      setSelectedFile(file);
                      if (file && title === "Gemini Embedding 2 field note") setTitle(file.name);
                    }}
                  />
                  {selectedFile && (
                    <div className="file-preview">
                      <Video size={15} />
                      <span title={selectedFile.name}>{selectedFile.name}</span>
                      <strong>{selectedFile.type || "file"} · {formatBytes(selectedFile.size)}</strong>
                    </div>
                  )}
                  <label className="field-label">Notes</label>
                  <textarea value={notes} onChange={(event) => setNotes(event.target.value)} aria-label="File notes" />
                </>
              )}

              <button className="primary-button" onClick={addSource} disabled={isAddingSource}>
                {isAddingSource ? <Loader2 className="spin" size={16} /> : <Plus size={16} />} Add source
              </button>
              {(sourceStatus || sourceError) && (
                <div className={`inline-status ${sourceError ? "error" : "success"}`} role="status">
                  {sourceError || sourceStatus}
                </div>
              )}
            </div>
          </section>
        </aside>

        <section className="panel qa-panel qa-with-web">
          <div className="panel-heading">
            <div>
              <h2>Q&A</h2>
              <p>Ask a question and read the grounded answer here.</p>
            </div>
            <Bot size={18} />
          </div>
          <label className="field-label">Question</label>
          <textarea className="question-box" value={question} onChange={(event) => setQuestion(event.target.value)} aria-label="Question" />
          <label className="web-search-control">
            <input type="checkbox" checked={webSearchEnabled} onChange={event => setWebSearchEnabled(event.target.checked)} />
            <span>Web Search <small>Only if indexed evidence is insufficient; sends your question to the search provider.</small></span>
          </label>
          <button className="primary-button" onClick={askQuestion} disabled={isAsking}>
            {isAsking ? <Loader2 className="spin" size={16} /> : <Send size={16} />} Ask question
          </button>
          {(qaStatus || qaError) && (
            <div className={`inline-status ${qaError ? "error" : "success"}`} role="status">
              {qaError || qaStatus}
            </div>
          )}
          {attribution && <WebSearchStatus response={attribution} />}
          <div className="answer-box prominent-answer">
            <MessageSquare size={16} />
            <div>
              <AnswerContent answer={answer} externalEvidence={attribution?.external_generation_evidence} />
              {attribution && (attribution.external_results?.length ?? 0) > 0 && <ExternalSources response={attribution} compact />}
            </div>
          </div>
        </section>

        <aside className="right-rail">
          <section className="panel trace-panel">
            <div className="panel-heading">
              <div>
                <h2>Agent Trace</h2>
                <p>Google ADK tool path</p>
              </div>
              <Sparkles size={18} />
            </div>
            <div className="trace-list">
              {(trace.length ? trace : [
                { agent: "source_ingestor", status: "ready", detail: "Waiting for a question" },
                { agent: "retrieval_tool", status: "ready", detail: "Nearest-neighbor evidence will appear here" },
                { agent: "answer_synthesizer", status: "ready", detail: "Cited answer stream target" },
              ]).map((step) => (
                <div className="trace-row" key={step.agent}>
                  <span>{step.agent}</span>
                  <p>{step.detail}</p>
                </div>
              ))}
            </div>
          </section>

          <PipelinePanel
            strategy={strategy}
            routerReason={routerReason}
            routerFellBack={routerFellBack}
            subqueries={subqueries}
            candidateCount={candidateCount}
            latencies={latencies}
            reranked={reranked}
            rerankFallback={rerankFallback}
            rerankReason={rerankReason}
            verification={verification}
            verificationScope={attribution?.verification_scope}
            insufficient={insufficient}
            hasAsked={hasAsked}
          />

          <section className="panel citations-panel">
            <div className="panel-heading">
              <div>
                <h2>Citations</h2>
                <p>Sources used for this answer</p>
              </div>
            </div>
            <div className="citation-list">
              {matches.length === 0 && <div className="empty-state">No query yet. Add a source, then ask a question.</div>}
              {matches.map((match) => {
                const Icon = modalityIcon[match.modality] || FileText;
                return (
                  <button
                    className="citation-row"
                    key={match.id}
                  >
                    <div className="citation-top">
                      <span><Icon size={14} /> {match.title}</span>
                      <strong>{scorePct(match.score)}</strong>
                    </div>
                    <div className="score-track" aria-hidden="true"><div style={{ width: scorePct(match.score) }} /></div>
                    <p>{match.text}</p>
                    {(typeof match.similarity === "number" || typeof match.relevance === "number") && (
                      <div className="source-meta">
                        sim {formatScore(match.similarity ?? match.score)} · rerank{" "}
                        {typeof match.relevance === "number" ? formatScore(match.relevance) : "fallback"}
                        {match.reason ? ` · ${match.reason}` : ""}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </section>

        </aside>
      </section>
    </main>
  );
}
