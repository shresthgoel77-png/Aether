export type Modality = "text" | "url" | "pdf" | "image" | "audio" | "video" | "query";

export type RackPoint = {
  id: string;
  source_id: string;
  title: string;
  modality: Modality;
  projection: { x: number; y: number; z: number };
  color: string;
  preview?: string;
  score?: number;
};

export type RackSource = {
  id: string;
  title: string;
  modality: Modality;
  summary: string;
  chunks: number;
  created_at: number;
  metadata?: Record<string, unknown>;
};

export type SpaceSnapshot = {
  sources: RackSource[];
  points: RackPoint[];
  events: Array<Record<string, unknown>>;
  provider: string;
  dimensions: number;
  model: string;
  projection?: { method: string; basis: string };
};

export type Match = {
  id: string;
  source_id: string;
  title: string;
  modality: Modality;
  text: string;
  score: number;
  similarity?: number;
  relevance?: number | null;
  reason?: string | null;
  metadata?: Record<string, unknown>;
  projection: { x: number; y: number; z: number };
};

// The serialized packet passed to answer synthesis, not inferred from matches.
export type GenerationEvidence = {
  citation: string;
  source: string;
  modality: Modality;
  similarity?: number | null;
  evidence: string;
  metadata?: Record<string, unknown>;
};

export type Latencies = {
  routing_latency?: number;
  retrieval_latency?: number;
  reranking_latency?: number;
  web_search_latency?: number;
  generation_latency?: number;
  verification_latency?: number;
  total_latency?: number;
};

export type ExternalResult = {
  id: string;
  title: string;
  url: string;
  content: string;
  score?: number | null;
  retrieved_at?: string;
  published_date?: string;
};

export type ExternalGenerationEvidence = {
  citation: string;
  source: string;
  url: string;
  evidence: string;
  metadata?: Record<string, unknown>;
};

export type WebSearchState = {
  enabled: boolean;
  provider: string;
  status: "skipped" | "executed" | "unavailable" | "failed";
  reason: string;
};

export type CandidateScore = {
  id: string;
  source_id: string;
  title: string;
  similarity: number;
};

export type VerificationState = {
  unavailable: boolean;
  reason?: string;
  grounded?: boolean | null;
  score?: number | null;
  claims?: Array<{ claim: string; supported: boolean; evidence_ids: string[] }>;
  unsupported_claims?: string[];
};

export type AskResponse = {
  answer: string;
  query?: string;
  matches: Match[];
  generation_evidence?: GenerationEvidence[];
  web_search?: WebSearchState;
  external_results?: ExternalResult[];
  external_generation_evidence?: ExternalGenerationEvidence[];
  indexed_insufficient_evidence?: boolean;
  verification_scope?: "indexed_only";
  candidates?: CandidateScore[];
  candidate_count?: number;
  reranked?: boolean;
  rerank_fallback?: boolean;
  rerank_reason?: string;
  strategy?: string;
  router_reason?: string;
  subqueries?: string[];
  router_fell_back?: boolean;
  insufficient_evidence?: boolean;
  query_point: RackPoint;
  trace: Array<{ agent: string; status: string; detail: string }>;
  space: SpaceSnapshot;
  latencies?: Latencies;
  retrieval_latency?: number;
  reranking_latency?: number;
  web_search_latency?: number;
  generation_latency?: number;
  verification_latency?: number;
  total_latency?: number;
  grounded?: boolean;
  score?: number;
  claims?: VerificationState["claims"];
  unsupported_claims?: string[];
  verification_unavailable?: string;
};

export type EvalRetrieval = {
  answerable_count?: number | null;
  recall_at_5?: number | null;
  recall_at_10?: number | null;
  mrr?: number | null;
  precision_at_5?: number | null;
  precision_at_10?: number | null;
};

export type EvalJudge = {
  total?: number | null;
  available?: number | null;
  unavailable?: number | null;
  correctness_mean?: number | null;
  groundedness_mean?: number | null;
  citation_correctness_mean?: number | null;
};

export type EvalPipeline = {
  retrieval?: EvalRetrieval | null;
  judge?: EvalJudge | null;
  unanswerable?: { count?: number | null; correctly_handled?: number | null; miscount?: number | null } | null;
  corpus_drift?: { count?: number | null; questions?: string[] | null } | null;
  failed_questions?: string[] | null;
  generation_failed_questions?: string[] | null;
};

export type EvalQuestion = {
  question_id: string;
  question?: string | null;
  category?: string | null;
  difficulty?: string | null;
  expected_answer?: string | null;
  answer?: string | null;
  expected_sources?: string[] | null;
  retrieved_source_ids?: string[] | null;
  final_evidence_ids?: string[] | null;
  unanswerable?: boolean | null;
  insufficient_evidence?: boolean | null;
  strategy?: string | null;
  generation_status?: string | null;
  outcome?: string | null;
  error?: string | null;
  metrics?: {
    retrieval?: EvalRetrieval | null;
    judge?: {
      status?: string | null;
      reason?: string | null;
      correctness?: number | null;
      groundedness?: number | null;
      citation_correctness?: number | null;
      errors?: string[] | null;
    } | null;
  } | null;
  verification?: {
    unavailable?: boolean | null;
    reason?: string | null;
    grounded?: boolean | null;
    score?: number | null;
    unsupported_claims?: string[] | null;
    errors?: string[] | null;
  } | null;
  latency_ms?: Partial<Record<"router_ms" | "retrieval_ms" | "rerank_ms" | "generation_ms" | "verification_ms" | "judge_ms" | "total_ms", number | null>> | null;
  corpus_drift?: { present?: boolean | null; missing_sources?: string[] | null } | null;
  unanswerable_result?: { passed?: boolean | null; insufficient_evidence?: boolean | null } | null;
};

type EvalRunMetadata = {
  file?: string | null;
  timestamp?: string | null;
  benchmark_name?: string | null;
  benchmark_version?: string | null;
  question_count?: number | null;
  api_available?: boolean | null;
  embedding?: { embedding_provider?: string | null; dimensions?: number | null } | null;
  errors?: string[] | null;
  detail_notes?: string[];
};

export type EvalSummary = {
  benchmark: {
    name?: string | null;
    version?: string | null;
    question_count?: number;
    counts_by_category?: Record<string, number | null> | null;
  } | null;
  latest_run: (EvalRunMetadata & EvalPipeline & {
    skip_judge?: boolean | null;
    judge_model?: string | null;
    per_question?: EvalQuestion[] | null;
  }) | null;
  latest_comparison: (EvalRunMetadata & {
    baseline?: EvalPipeline | null;
    improved?: EvalPipeline | null;
    differences_improved_minus_baseline?: Partial<Record<keyof EvalRetrieval | keyof EvalJudge | "unanswerable_correctly_handled", number | null>> | null;
    corpus_mismatch?: boolean | null;
    corpus_warning?: string | null;
    per_question?: { baseline?: EvalQuestion[] | null; improved?: EvalQuestion[] | null } | null;
  }) | null;
  notes: string[];
};
