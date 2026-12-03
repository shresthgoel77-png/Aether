import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Loader2, RefreshCw } from "lucide-react";
import { API } from "../lib/api";
import type { EvalSummary } from "../types";

/** Evaluation loading stays independent of Q&A and source state. */
export function EvaluationPanel({ active, children }: {
  active: boolean;
  children: (summary: EvalSummary) => ReactNode;
}) {
  const [summary, setSummary] = useState<EvalSummary | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const request = useRef<AbortController | null>(null);

  const load = useCallback(async () => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    const timer = window.setTimeout(() => controller.abort(), 15000);
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API}/evaluation/summary`, { signal: controller.signal });
      if (!res.ok) throw new Error(`Evaluation endpoint returned ${res.status}.`);
      const data: EvalSummary = await res.json();
      if (!data || typeof data !== "object" || Array.isArray(data) || !("latest_run" in data)) {
        throw new Error("Evaluation endpoint returned malformed summary data.");
      }
      setSummary(data);
    } catch (err) {
      setError(controller.signal.aborted ? "Loading timed out. Try refreshing." :
        err instanceof Error ? err.message : "Could not load evaluation results.");
    } finally {
      window.clearTimeout(timer);
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (active && !summary && !loading && !error) void load();
  }, [active, summary, loading, error, load]);

  useEffect(() => () => request.current?.abort(), []);

  return (
    <>
      <div className="evaluation-toolbar">
        <p>Stored results only. Refresh reads saved files; it never runs a benchmark.</p>
        <button type="button" className="primary-button" onClick={load} disabled={loading}>
          {loading ? <Loader2 className="spin" size={16} /> : <RefreshCw size={16} />}
          {error ? "Retry" : "Refresh results"}
        </button>
      </div>
      {loading && <div className="inline-status" role="status">Loading stored evaluation results…</div>}
      {error && <div className="inline-status error" role="alert">
        {error}{summary ? " Showing previously loaded results." : ""}
      </div>}
      {summary && !summary.latest_run && !summary.latest_comparison && (
        <div className="empty-state">No evaluation results yet. Saved run and comparison files will appear here when available.</div>
      )}
      {summary && children(summary)}
    </>
  );
}
