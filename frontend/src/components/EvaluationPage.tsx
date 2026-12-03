import { useState } from "react";
import { BrainCircuit } from "lucide-react";
import { EvaluationPanel } from "./EvaluationPanel";
import type { EvalJudge, EvalPipeline, EvalQuestion, EvalRetrieval, EvalSummary } from "../types";

const retrievalMetrics = [
  ["recall_at_5", "Recall@5", "Expected sources found in the first 5 ranked sources."],
  ["recall_at_10", "Recall@10", "Expected sources found in the first 10 ranked sources."],
  ["mrr", "MRR", "Reciprocal rank of the first expected source; 0 when none is found."],
  ["precision_at_5", "Precision@5", "Relevant sources divided by the number of returned sources, up to 5."],
  ["precision_at_10", "Precision@10", "Relevant sources divided by the number of returned sources, up to 10."],
] as const;
const judgeMetrics = [
  ["correctness_mean", "correctness", "Correctness", "Agreement with the expected benchmark answer."],
  ["groundedness_mean", "groundedness", "Groundedness", "Support for the answer in the supplied evidence."],
  ["citation_correctness_mean", "citation_correctness", "Citation correctness", "Whether citations support the answer's claims."],
] as const;

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}
function count(value: unknown) {
  return finite(value) && Number.isInteger(value) && value >= 0 ? String(value) : "—";
}
function text(value: unknown, fallback = "—"): string {
  return typeof value === "string" && value ? value : fallback;
}
function score(value: unknown) {
  return finite(value) && value >= 0 && value <= 1 ? value.toFixed(4) : "—";
}
function timestamp(value: unknown) {
  if (typeof value !== "string" || !Number.isFinite(Date.parse(value))) return "Timestamp unavailable";
  return new Date(value).toLocaleString();
}
function flags(value: unknown, yes: string, no: string) {
  return value === true ? yes : value === false ? no : "Not recorded";
}
function Strings({ values, empty = "None recorded" }: { values?: string[] | null; empty?: string }) {
  return !Array.isArray(values) ? <>Not recorded</> : values.length === 0 ? <>{empty}</> :
    <ul className="evaluation-strings">{values.map((value, index) => <li key={index}>{value}</li>)}</ul>;
}
function Metric({ label, value, explanation }: { label: string; value: unknown; explanation?: string }) {
  return <div className="evaluation-metric"><span>{label}</span><strong>{score(value)}</strong>{explanation && <p>{explanation}</p>}</div>;
}
function retrievalValue(pipeline: EvalPipeline | null | undefined, key: keyof EvalRetrieval) {
  return pipeline?.retrieval?.answerable_count === 0 ? null : pipeline?.retrieval?.[key];
}
function judgeValue(judge: EvalJudge | null | undefined, key: keyof EvalJudge) {
  return judge?.available === 0 ? null : judge?.[key];
}
function Delta({ baseline, improved, difference }: { baseline: unknown; improved: unknown; difference: unknown }) {
  if (score(baseline) === "—" || score(improved) === "—" || !finite(difference)) return <>—</>;
  return <span className={`evaluation-delta ${difference > 0 ? "positive" : difference < 0 ? "negative" : ""}`}>
    {difference > 0 ? "+" : ""}{difference.toFixed(4)} {difference > 0 ? "increase" : difference < 0 ? "decrease" : "unchanged"}
  </span>;
}
function Judgments({ judge }: { judge?: EvalJudge | null }) {
  return <p>Judgments available: {count(judge?.available)} · unavailable: {count(judge?.unavailable)} · recorded total: {count(judge?.total)}</p>;
}

export function QuestionDetails({ question: q }: { question: EvalQuestion }) {
  const judge = q.metrics?.judge;
  const verification = q.verification;
  const unanswerable = q.unanswerable === true;
  return <details className="evaluation-question">
    <summary><span className="evaluation-question-id">{q.question_id}</span><span>{text(q.question, "Question text unavailable")}</span>
      <span className="evaluation-tag">{text(q.outcome, "Status not recorded")}</span></summary>
    <div className="evaluation-question-body">
      <p>{text(q.category)} · {text(q.difficulty)} · strategy {text(q.strategy)} · generation {text(q.generation_status)}</p>
      {q.error && <p className="evaluation-warning" role="note">Execution error: {q.error}</p>}
      <div className="evaluation-detail-grid">
        <div><h4>Expected sources</h4><Strings values={q.expected_sources} empty="No expected sources" /></div>
        <div><h4>Retrieved sources, in rank order</h4><Strings values={q.retrieved_source_ids} empty="No sources retrieved" /></div>
        <div><h4>Final evidence chunks</h4><Strings values={q.final_evidence_ids} empty="No evidence chunks" /></div>
      </div>
      <h4>Retrieval metrics</h4>
      {unanswerable && <p>Excluded from answerable retrieval metrics; recorded retrieval scores are not applicable.</p>}
      <div className="evaluation-metrics compact">
        {retrievalMetrics.map(([key, label]) => <Metric key={key} label={label} value={unanswerable ? null : q.metrics?.retrieval?.[key]} />)}
      </div>
      <h4>LLM judge · {text(judge?.status, "Not recorded")}</h4>
      <p>{text(judge?.reason, "Scores are shown only for a successful judgment.")}</p>
      <div className="evaluation-metrics compact">
        {judgeMetrics.map(([, key, label]) => <Metric key={key} label={label} value={judge?.status === "ok" ? judge[key] : null} />)}
      </div>
      {!!judge?.errors?.length && <Strings values={judge.errors} />}
      <h4>Internal heuristic verification</h4>
      <p>{flags(verification?.unavailable, "Unavailable", "Available")} · {text(verification?.reason, "No reason recorded")}</p>
      <p>Grounded: {verification?.unavailable === false ? flags(verification.grounded, "Yes", "No") : "—"} · heuristic score: {score(verification?.unavailable === false ? verification.score : null)}</p>
      <p>Recorded unsupported claims:</p><Strings values={verification?.unsupported_claims} />
      {!!verification?.errors?.length && <Strings values={verification.errors} />}
      <div className="evaluation-detail-grid">
        <div><h4>Expected answer</h4><p>{text(q.expected_answer, "Not recorded")}</p></div>
        <div><h4>Generated answer</h4><p className="evaluation-answer">{text(q.answer, "Not recorded")}</p></div>
      </div>
      <h4>Reliability and latency</h4>
      <p>Insufficient evidence: {flags(q.insufficient_evidence, "Yes", "No")}</p>
      {unanswerable && <p>Unanswerable handling: {flags(q.unanswerable_result?.passed, "Passed", "Missed")}</p>}
      <p>Corpus drift: {flags(q.corpus_drift?.present, "Detected", "Not detected")}</p>
      {q.corpus_drift?.present && <Strings values={q.corpus_drift.missing_sources} />}
      <dl className="evaluation-latencies">
        {(["router_ms", "retrieval_ms", "rerank_ms", "generation_ms", "verification_ms", "judge_ms", "total_ms"] as const).map(key =>
          <div key={key}><dt>{key.replace("_ms", "")}</dt><dd>{finite(q.latency_ms?.[key]) && q.latency_ms[key]! >= 0 ? `${q.latency_ms[key]!.toFixed(1)} ms` : "—"}</dd></div>)}
      </dl>
    </div>
  </details>;
}

export function QuestionBrowser({ summary }: { summary: EvalSummary }) {
  const [dataset, setDataset] = useState(() => summary.latest_run?.per_question?.length ? "run" :
    summary.latest_comparison?.per_question?.improved?.length ? "improved" :
    summary.latest_comparison?.per_question?.baseline?.length ? "baseline" : "run");
  const [category, setCategory] = useState("all");
  const datasets = [
    { id: "run", label: "Latest run", file: summary.latest_run?.file, questions: summary.latest_run?.per_question },
    { id: "baseline", label: "Comparison · baseline", file: summary.latest_comparison?.file, questions: summary.latest_comparison?.per_question?.baseline },
    { id: "improved", label: "Comparison · improved", file: summary.latest_comparison?.file, questions: summary.latest_comparison?.per_question?.improved },
  ];
  const selected = datasets.find(item => item.id === dataset)!;
  const questions = selected.questions ?? [];
  const categories = [...new Set(questions.map(q => text(q.category, "Unrecorded")))];
  const activeCategory = categories.includes(category) ? category : "all";
  const filtered = activeCategory === "all" ? questions : questions.filter(q => text(q.category, "Unrecorded") === activeCategory);
  return <section className="panel evaluation-section" aria-labelledby="evaluation-questions">
    <h3 id="evaluation-questions">Per-question evaluation</h3>
    <p>Expand a question to inspect its recorded sources, scores, verification, errors, and stage latency.</p>
    <div className="evaluation-filters">
      <label>Dataset<select value={dataset} onChange={event => { setDataset(event.target.value); setCategory("all"); }}>
        {datasets.map(item => <option key={item.id} value={item.id}>{item.label} ({count(item.questions?.length)})</option>)}
      </select></label>
      <label>Category<select value={activeCategory} onChange={event => setCategory(event.target.value)}>
        <option value="all">All categories</option>{categories.map(value => <option key={value} value={value}>{value}</option>)}
      </select></label>
    </div>
    <p>{text(selected.file, "No saved dataset")} · {filtered.length} of {questions.length} available records</p>
    {selected.questions == null && <div className="empty-state">Question details are unavailable for this dataset.</div>}
    {selected.questions?.length === 0 && <div className="empty-state">No question records in this dataset.</div>}
    {questions.length > 0 && filtered.length === 0 && <div className="empty-state">No questions match this category.</div>}
    {filtered.map((question, index) => <QuestionDetails key={`${dataset}-${question.question_id}-${index}`} question={question} />)}
  </section>;
}

export function EvaluationDashboard({ summary }: { summary: EvalSummary }) {
  const { benchmark, latest_run: run, latest_comparison: comparison } = summary;
  const questions = run?.per_question;
  const verifications = questions?.map(q => q.verification);
  const available = verifications?.filter(v => v?.unavailable === false);
  const unsupported = available?.filter(v => Array.isArray(v?.unsupported_claims));
  const partial = finite(run?.question_count) && finite(benchmark?.question_count) && run.question_count < benchmark.question_count;
  const categories = Object.entries(benchmark?.counts_by_category ?? {}).filter(([, value]) => finite(value) && value >= 0);
  const notes = [...(summary.notes ?? []), ...(run?.detail_notes ?? []), ...(comparison?.detail_notes ?? [])];
  return <div className="evaluation-dashboard">
    {!!notes.length && <div className="evaluation-notice" role="status"><Strings values={notes} /></div>}
    <section className="panel evaluation-section evaluation-overview" aria-labelledby="evaluation-overview">
      <h3 id="evaluation-overview">Evaluation overview</h3>
      <div className="evaluation-overview-grid">
        <div><span className="evaluation-eyebrow">Fixed benchmark</span><h4>{text(benchmark?.name, "Benchmark unavailable")}</h4>
          <p>Version {text(benchmark?.version)} · {count(benchmark?.question_count)} questions</p>
          <div className="evaluation-tags">{categories.map(([label, value]) => <span className="evaluation-tag" key={label}>{label.replaceAll("_", " ")} · {count(value)}</span>)}</div>
        </div>
        <div><span className="evaluation-eyebrow">Latest persisted run</span><h4>{run ? timestamp(run.timestamp) : "No run available"}</h4>
          <p>{text(run?.file)} · {count(run?.question_count)} questions</p>
          <p className={partial ? "evaluation-warning" : ""}>{!run ? "Results unavailable" : partial ? "Partial benchmark coverage" : "Stored run; inspect coverage and errors below"}</p>
          {!!run?.errors?.length && <p className="evaluation-warning">Execution errors recorded; inspect reliability and question details.</p>}
          {run && <p>Run benchmark: {text(run.benchmark_name)} v{text(run.benchmark_version)}</p>}
          {run && benchmark && (run.benchmark_name !== benchmark.name || run.benchmark_version !== benchmark.version) &&
            <p className="evaluation-warning">This run's benchmark metadata differs from the current benchmark.</p>}
          {run && finite(run.question_count) && questions && questions.length !== run.question_count &&
            <p className="evaluation-warning">Question details are incomplete: {questions.length} records for {run.question_count} reported questions.</p>}
        </div>
        <div><span className="evaluation-eyebrow">Recorded execution environment</span>
          <h4>{text(run?.embedding?.embedding_provider, "Embedding provider not recorded")}</h4>
          <p>{count(run?.embedding?.dimensions)} dimensions</p>
          <p>Answer API at run time: {flags(run?.api_available, "available", "unavailable")}</p>
          <p>Judge: {text(run?.judge_model, "model not recorded")} · {flags(run?.skip_judge, "skipped", "enabled")}</p>
          <p>Historical availability does not describe the current API connection.</p>
        </div>
      </div>
    </section>
    <section className="panel evaluation-section" aria-labelledby="evaluation-retrieval">
      <h3 id="evaluation-retrieval">Retrieval performance</h3>
      <p>Latest run · source-level rankings, averaged over {count(run?.retrieval?.answerable_count)} answerable questions. Unanswerable questions are excluded.</p>
      <div className="evaluation-metrics">{retrievalMetrics.map(([key, label, explanation]) =>
        <Metric key={key} label={label} explanation={explanation} value={retrievalValue(run, key)} />)}</div>
    </section>
    <section className="panel evaluation-section" aria-labelledby="evaluation-judge">
      <h3 id="evaluation-judge">Answer quality · LLM judge</h3>
      <p>Scores range from 0 (poor) to 1 (strong). Means include successful judgments only; unavailable judgments contribute no score.</p>
      <Judgments judge={run?.judge} />
      <div className="evaluation-metrics">{judgeMetrics.map(([key, , label, explanation]) =>
        <Metric key={key} label={label} explanation={explanation} value={judgeValue(run?.judge, key)} />)}</div>
      {run?.judge?.available === 0 && <p className="evaluation-warning">No successful judgments are available for this run.</p>}
    </section>
    <section className="panel evaluation-section" aria-labelledby="evaluation-comparison">
      <h3 id="evaluation-comparison">Baseline vs. improved</h3>
      {comparison ? <>
        <p>{text(comparison.file)} · {timestamp(comparison.timestamp)} · {count(comparison.question_count)} questions per pipeline</p>
        <p>Benchmark: {text(comparison.benchmark_name)} v{text(comparison.benchmark_version)} · embedding {text(comparison.embedding?.embedding_provider)} · API at run time: {flags(comparison.api_available, "available", "unavailable")}</p>
        <p>This comparison is a separate saved execution from the latest run above. Differences are the persisted improved-minus-baseline values.</p>
        <p className={comparison.corpus_mismatch ? "evaluation-warning" : ""}>Corpus check: {flags(comparison.corpus_mismatch, "mismatch detected; interpret comparisons with caution", "no mismatch recorded")}</p>
        {comparison.corpus_warning && <p className="evaluation-warning">{comparison.corpus_warning}</p>}
        <div className="evaluation-table-scroll"><table className="evaluation-comparison-table">
          <caption>Recorded comparison scores (0–1); — means unavailable or not applicable.</caption>
          <thead><tr><th scope="col">Metric</th><th scope="col">Baseline</th><th scope="col">Improved</th><th scope="col">Change</th></tr></thead>
          <tbody>
            {retrievalMetrics.map(([key, label]) => {
              const baseline = retrievalValue(comparison.baseline, key), improved = retrievalValue(comparison.improved, key);
              return <tr key={key}><th scope="row">{label}</th><td>{score(baseline)}</td><td>{score(improved)}</td><td><Delta baseline={baseline} improved={improved} difference={comparison.differences_improved_minus_baseline?.[key]} /></td></tr>;
            })}
            {judgeMetrics.map(([key, , label]) => {
              const baseline = judgeValue(comparison.baseline?.judge, key), improved = judgeValue(comparison.improved?.judge, key);
              return <tr key={key}><th scope="row">Judge {label.toLowerCase()}</th><td>{score(baseline)}</td><td>{score(improved)}</td><td><Delta baseline={baseline} improved={improved} difference={comparison.differences_improved_minus_baseline?.[key]} /></td></tr>;
            })}
          </tbody>
        </table></div>
        <div className="evaluation-detail-grid">{(["baseline", "improved"] as const).map(side => <div key={side}>
          <h4>{side === "baseline" ? "Baseline" : "Improved"} coverage and reliability</h4>
          <p>Answerable retrieval questions: {count(comparison[side]?.retrieval?.answerable_count)}</p><Judgments judge={comparison[side]?.judge} />
          <p>Question records: {count(comparison.per_question?.[side]?.length)} / {count(comparison.question_count)}</p>
          {finite(comparison.question_count) && comparison.per_question?.[side] && comparison.per_question[side]!.length !== comparison.question_count &&
            <p className="evaluation-warning">Incomplete question records for this pipeline.</p>}
          <p>Unanswerable handled: {count(comparison[side]?.unanswerable?.correctly_handled)} / {count(comparison[side]?.unanswerable?.count)} · missed: {count(comparison[side]?.unanswerable?.miscount)}</p>
          <p>Corpus-drift questions: {count(comparison[side]?.corpus_drift?.count)}</p>
          <p>Execution failures:</p><Strings values={comparison[side]?.failed_questions} />
          <p>Generation failures:</p><Strings values={comparison[side]?.generation_failed_questions} />
        </div>)}</div>
        <p>Unanswerable-handling change: {finite(comparison.baseline?.unanswerable?.correctly_handled) && finite(comparison.improved?.unanswerable?.correctly_handled) && finite(comparison.differences_improved_minus_baseline?.unanswerable_correctly_handled)
          ? `${comparison.differences_improved_minus_baseline.unanswerable_correctly_handled > 0 ? "+" : ""}${comparison.differences_improved_minus_baseline.unanswerable_correctly_handled} correctly handled questions` : "—"}</p>
        <p>Comparison execution errors:</p><Strings values={comparison.errors} />
      </> : <div className="empty-state">No persisted comparison is available.</div>}
    </section>
    <section className="panel evaluation-section" aria-labelledby="evaluation-reliability">
      <h3 id="evaluation-reliability">Reliability and grounding</h3>
      <p>Latest run only. The internal verifier is a heuristic check, separate from LLM-judge groundedness; neither guarantees factual correctness.</p>
      <div className="evaluation-detail-grid">
        <div><h4>Internal verifier records</h4>
          <p>Available: {count(available?.length)} · unavailable: {count(verifications?.filter(v => v?.unavailable === true).length)} · not recorded: {count(verifications?.filter(v => typeof v?.unavailable !== "boolean").length)}</p>
          <p>Grounded: {count(available?.filter(v => v?.grounded === true).length)} · not grounded: {count(available?.filter(v => v?.grounded === false).length)}</p>
          <p>Unsupported claims recorded: {unsupported?.length ? unsupported.reduce((total, v) => total + v!.unsupported_claims!.length, 0) : "—"} across {count(unsupported?.length)} verifier records</p>
        </div>
        <div><h4>Unanswerable handling</h4><p>Correctly handled: {count(run?.unanswerable?.correctly_handled)} / {count(run?.unanswerable?.count)}</p><p>Missed: {count(run?.unanswerable?.miscount)}</p>
          <p>The harness counts an unanswerable question as handled when the pipeline reports insufficient evidence.</p>
        </div>
        <div><h4>Corpus and execution</h4><p>Questions with corpus drift: {count(run?.corpus_drift?.count)}</p><Strings values={run?.corpus_drift?.questions} />
          <p>Run execution errors:</p><Strings values={run?.errors} />
        </div>
      </div>
    </section>
    <QuestionBrowser summary={summary} />
    <section className="panel evaluation-section" aria-labelledby="evaluation-methodology">
      <h3 id="evaluation-methodology">Metric documentation and limitations</h3>
      <p>Retrieval uses unique source IDs in rank order, not individual chunks. Recall@K divides expected sources found by the number of expected sources. This evaluator's Precision@K divides relevant sources by the actual number returned within the first K, so fewer than K results use a smaller denominator. MRR averages the reciprocal rank of the first expected source. Only answerable benchmark questions enter retrieval aggregates.</p>
      <p>Judge correctness, groundedness, and citation correctness use the existing LLM judge and a 0–1 scale. Unavailable, failed, or skipped judgments are not zero scores. A recorded zero is displayed as 0.0000. “—” means a score is missing, unavailable, malformed, or not applicable.</p>
      <p>The fixed benchmark is small. Partial runs, deterministic embeddings, unavailable APIs, source drift, and execution errors limit what a result demonstrates. Comparison values come from their own saved run; increases do not establish improvements when coverage or corpus conditions differ.</p>
      <p>Context relevance, context utilization, answer relevance, and independent hallucination detection are not measured by this evaluator. They are potential future capabilities and are not included in these results.</p>
    </section>
  </div>;
}

export function EvaluationPage({ active }: { active: boolean }) {
  return <section id="evaluation-page" role="tabpanel" aria-labelledby="evaluation-tab" className="evaluation-page" hidden={!active}>
    <div className="evaluation-page-heading"><div><span className="evaluation-eyebrow">Aether · evaluation</span><h2>Evaluation</h2><p>Inspect retrieval, answer quality, and reliability from saved benchmark runs.</p></div><BrainCircuit size={28} aria-hidden="true" /></div>
    <EvaluationPanel active={active}>{summary => <EvaluationDashboard summary={summary} />}</EvaluationPanel>
  </section>;
}
