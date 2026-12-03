import type { Match } from "../types";

export function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function evidenceWeight(match: Match): { value: number; basis: "relevance" | "similarity" } | null {
  if (finite(match.relevance) && match.relevance >= 0 && match.relevance <= 1) {
    return { value: match.relevance, basis: "relevance" };
  }
  if (finite(match.similarity) && match.similarity >= -1 && match.similarity <= 1) {
    return { value: Math.max(0, match.similarity), basis: "similarity" };
  }
  return null;
}

export type EvidenceGroup = {
  sourceId: string;
  title: string;
  modality: Match["modality"];
  matches: Match[];
  share: number | null;
};

// Normalize across the complete final retrieval set, never by retrieval count.
// If a weight is missing, the denominator is unknown: withhold all percentages.
export function groupEvidence(matches: Match[]): EvidenceGroup[] {
  const groups = new Map<string, EvidenceGroup>();
  const weights = matches.map(evidenceWeight);
  const total = weights.reduce((sum, weight) => sum + (weight?.value ?? 0), 0);
  const available = weights.every(weight => weight !== null) && total > 0;
  for (const match of matches) {
    let group = groups.get(match.source_id);
    if (!group) {
      group = { sourceId: match.source_id, title: match.title, modality: match.modality, matches: [], share: null };
      groups.set(match.source_id, group);
    }
    group.matches.push(match);
  }
  for (const group of groups.values()) {
    if (available) group.share = 100 * group.matches.reduce((sum, match) => sum + evidenceWeight(match)!.value, 0) / total;
  }
  return [...groups.values()];
}

export function pageLabel(metadata?: Record<string, unknown>): string {
  const page = metadata?.page_number;
  return finite(page) && Number.isInteger(page) && page > 0 ? `Page ${page}` : "Page not recorded";
}

export function evidenceAnchor(id: string): string {
  return `source-evidence-${encodeURIComponent(id)}`;
}
