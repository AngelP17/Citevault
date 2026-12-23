export type Citation = { number: number; source: string; heading: string; quote: string };

export type Answer = {
  answer_id: string;
  timestamp: string;
  query: string;
  answer: string;
  answered_by: "quotes" | "model";
  citations: Citation[];
  route: { domain: string; reason: string };
  confidence: number;
  confidence_behavior: "answer" | "answer_with_caveat" | "clarify" | "insufficient_context" | "refuse_secret";
  confidence_reason: string[];
  retrieval: { dense: string[]; keyword: string[]; links: string[]; final: { source: string; score: number }[] };
};

export type Status = {
  vault: string;
  is_demo: boolean;
  notes: number;
  held_back: number;
  domains: string[];
  answers: string;
  embeddings: string;
  vector_store: string;
  memory_capture: boolean;
};

export type NoteGraph = {
  nodes: { id: string; title: string; domain: string }[];
  edges: { source: string; target: string }[];
};

export type Security = {
  seen: number;
  held_back: { path: string; reason: string; stage: string }[];
  policy: { path_fragments: string[]; security_scopes: string[]; content_patterns: number };
};

export type Memory = {
  memory_id: string;
  text: string;
  status: string;
  memory_type: string;
  scope: string;
  created: string;
  rationale: string;
};

export type Evals = {
  retrieval: {
    queries?: number;
    notes?: number;
    pipelines?: { pipeline: string; found_in_top_5: number; mrr: number; wrong_domain: number }[];
  };
  answers: {
    passed?: number;
    total?: number;
    cases?: { id: string; query: string; expect: string; passed: boolean; problems: string[] }[];
  };
};

export type IndexStats = { scanned: number; indexed_files: number; skipped_files: number };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new Error("Citevault is not running. Start it again, then retry.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : `error ${response.status}`;
    throw new Error(`Citevault could not do that: ${detail}`);
  }
  return response.json();
}

export const api = {
  status: () => request<Status>("/api/status"),
  ask: (query: string) =>
    request<Answer>("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query })
    }),
  history: () => request<Answer[]>("/api/traces?limit=50"),
  graph: () => request<NoteGraph>("/api/graph"),
  security: () => request<Security>("/api/security"),
  memories: () => request<Memory[]>("/api/memory"),
  decide: (id: string, decision: "approve" | "reject" | "forget") =>
    request<Memory>(`/api/memory/${encodeURIComponent(id)}/${decision}`, { method: "POST" }),
  evals: () => request<Evals>("/api/evals"),
  reindex: () => request<IndexStats>("/api/index", { method: "POST" })
};
