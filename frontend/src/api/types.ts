/** Shapes of the backend's JSON. They were written from REAL responses (see tests/fixtures), not guessed. */

export type DocStatus = "uploaded" | "processing" | "extracted" | "indexed" | "failed";

export interface DocumentOut {
  document_id: string;
  filename: string;
  file_type: string;
  size_bytes: number;
  status: DocStatus;
  uploaded_at: string;
  page_count: number | null;
  doc_type: string | null;
  chunk_count: number | null;
  error: string | null;
}

export interface StatusOut {
  workspace: string;
  documents: number;
  indexed_documents: number;
  vectors: number;
  embedder: string;
  llm: string;
  answer_mode: "llm" | "extractive";
}

export interface Citation {
  label: string;
  document_id?: string | null;
  document_name: string;
  page: number;
  section: string | null;
  excerpt: string;
  chunk_id?: string | null;
  score?: number | null;
}

export interface Verification {
  supported_ratio: number;
  invalid_labels: string[];
  uncited_sentences: string[];
  unsupported_sentences: string[];
  cleaned_answer: string;
}

export interface RagAnswer {
  question: string;
  answer: string;
  found: boolean;
  mode: string;
  pipeline: string;
  confidence: number;
  citations: Citation[];
  verification: Verification | null;
  warnings: string[];
  injection_flags: string[];
  rewritten_query: string;
}

export interface Side { page: number; section: string | null; text: string }
export interface DiffOp { op: string; old?: string; new?: string }
export interface ValueChange { kind: string; unit: string | null; before: string | number | null; after: string | number | null }

export interface Change {
  kind: "modified" | "added" | "removed" | "unchanged";
  topic: string;
  priority: "high" | "medium" | "low";
  headline: string;
  a: Side | null;
  b: Side | null;
  similarity: number | null;
  diff: DiffOp[];
  value_changes: ValueChange[];
  flags: string[];
}

export interface FieldChange {
  field: string;
  status: string;
  before: string | null;
  after: string | null;
  page_a: number | null;
  page_b: number | null;
  evidence_a: string | null;
  evidence_b: string | null;
}

export interface CompareResult {
  a: { document_id: string; filename: string; clauses: number; doc_type: string };
  b: { document_id: string; filename: string; clauses: number; doc_type: string };
  summary: { unchanged: number; modified: number; added: number; removed: number; high_priority: number; unchanged_share_of_a: number };
  changes: Change[];
  field_changes: FieldChange[];
  warnings: string[];
}

export interface TraceStep { node: string; ms: number; note: string }

export interface AgentAnswer {
  question: string;
  intent: string;
  answer: string;
  found: boolean;
  mode: string;
  citations: Citation[];
  caveats: string[];
  warnings: string[];
  data: { comparison?: CompareResult } & Record<string, unknown>;
  attempts: number;
  trace: TraceStep[];
}

export interface ReportSummary { report_id: string; kind: string; title: string; created_at: string; sources: number }

export interface HistoryEntry {
  entry_id: string;
  created_at: string | null;
  question: string;
  intent: string;
  answer: string;
  found: boolean;
  mode: string;
  citations: Citation[];
  caveats: string[];
}

export type ReportFormat = "pdf" | "html" | "md" | "json";

/** Events of POST /api/v1/ask/stream (server-sent events). */
export type StreamEvent =
  | { type: "status"; stage: string; hits: number; confidence: number }
  | { type: "token"; text: string }
  | { type: "final"; data: RagAnswer }
  | { type: "error"; detail?: string; error?: string };
