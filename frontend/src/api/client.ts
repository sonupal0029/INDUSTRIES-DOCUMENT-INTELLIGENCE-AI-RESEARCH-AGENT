import { SseParser } from "./sse";
import type {
  AgentAnswer, CompareResult, DocumentOut, HistoryEntry, RagAnswer, ReportFormat, ReportSummary, StatusOut, StreamEvent,
} from "./types";

/** An error from the backend (its JSON error body) or from the network. `status` 0 = the server could not be reached. */
export class ApiError extends Error {
  constructor(public status: number, public kind: string, message: string, public requestId?: string) {
    super(message);
    this.name = "ApiError";
  }
}

export interface DownloadedReport { blob: Blob; filename: string; reportId: string | null; warning: string | null }

type Fetch = typeof fetch;

export class ApiClient {
  /** `fetchImpl` is injectable so tests can use recorded responses instead of a network. */
  constructor(private baseUrl: string, private apiKey: string, private fetchImpl: Fetch = (...a) => fetch(...a)) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  private headers(extra: Record<string, string> = {}): Record<string, string> {
    return { "X-API-Key": this.apiKey, ...extra };
  }

  private async request(path: string, init: RequestInit = {}): Promise<Response> {
    let res: Response;
    try {
      res = await this.fetchImpl(this.baseUrl + path, { ...init, headers: { ...this.headers(), ...(init.headers as Record<string, string> | undefined) } });
    } catch (e) {
      if ((e as Error).name === "AbortError") throw e;
      throw new ApiError(0, "NetworkError", this.baseUrl ? `Cannot reach the server at ${this.baseUrl}. Is the backend running, and is this origin in CORS_ORIGINS?` : "Cannot reach the server. Is the backend running?");
    }
    if (!res.ok) throw await toApiError(res);
    return res;
  }

  private async json<T>(path: string, init?: RequestInit): Promise<T> {
    return (await this.request(path, init)).json() as Promise<T>;
  }

  private post(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
    return this.request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  }

  status = () => this.json<StatusOut>("/api/v1/status");

  async listDocuments(): Promise<DocumentOut[]> {
    return (await this.json<{ documents: DocumentOut[] }>("/api/v1/documents")).documents;
  }

  uploadDocument(file: File): Promise<DocumentOut> {
    const form = new FormData();
    form.append("file", file);                                   // no Content-Type: the browser adds the multipart boundary itself
    return this.json<DocumentOut>("/api/v1/documents", { method: "POST", body: form });
  }

  async deleteDocument(id: string): Promise<void> {
    await this.request(`/api/v1/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
  }

  async ask(question: string, documentIds?: string[], signal?: AbortSignal): Promise<RagAnswer> {
    return (await this.post("/api/v1/ask", { question, document_ids: documentIds?.length ? documentIds : null }, signal)).json();
  }

  async agent(question: string, documentIds?: string[], signal?: AbortSignal): Promise<AgentAnswer> {
    return (await this.post("/api/v1/agent", { question, document_ids: documentIds?.length ? documentIds : null }, signal)).json();
  }

  /** Streams events as they arrive. Ends when the server closes the stream. */
  async *askStream(question: string, documentIds?: string[], signal?: AbortSignal): AsyncGenerator<StreamEvent> {
    const res = await this.post("/api/v1/ask/stream", { question, document_ids: documentIds?.length ? documentIds : null }, signal);
    if (!res.body) throw new ApiError(0, "StreamError", "The browser did not provide a readable response stream.");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();                           // stream:true keeps multi-byte characters that are split across chunks intact
    const parser = new SseParser();
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        for (const ev of parser.push(decoder.decode(value, { stream: true }))) yield ev as StreamEvent;
      }
      for (const ev of parser.push(decoder.decode() + "\n\n")) yield ev as StreamEvent;      // flush a last event that had no blank line
    } finally {
      reader.releaseLock();
    }
  }

  compare = (documentA: string, documentB: string): Promise<CompareResult> =>
    this.post("/api/v1/compare", { document_a: documentA, document_b: documentB }).then((r) => r.json());

  async createReport(kind: "document" | "comparison", documentIds: string[], format: ReportFormat, save: boolean): Promise<DownloadedReport> {
    return toDownload(await this.post("/api/v1/reports", { kind, document_ids: documentIds, format, save }));
  }

  listReports = () => this.json<ReportSummary[]>("/api/v1/reports");

  async downloadReport(id: string, format: ReportFormat): Promise<DownloadedReport> {
    return toDownload(await this.request(`/api/v1/reports/${encodeURIComponent(id)}?format=${format}`));
  }

  async deleteReport(id: string): Promise<void> {
    await this.request(`/api/v1/reports/${encodeURIComponent(id)}`, { method: "DELETE" });
  }

  listHistory = (limit = 50, offset = 0) => this.json<HistoryEntry[]>(`/api/v1/history?limit=${limit}&offset=${offset}`);

  async clearHistory(): Promise<number> {
    return (await this.json<{ deleted: number }>("/api/v1/history", { method: "DELETE" })).deleted;
  }
}

async function toApiError(res: Response): Promise<ApiError> {
  let kind = "HttpError", detail = `The server answered ${res.status}.`, requestId: string | undefined;
  try {
    const body = await res.json();
    if (body && typeof body === "object") {
      kind = body.error ?? kind;
      requestId = body.request_id;
      // our errors: {error, detail}; FastAPI validation errors: {detail: [{msg, loc}]}
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg?: string }) => d.msg).filter(Boolean).join("; ") || detail;
    }
  } catch { /* not JSON: keep the generic message */ }
  return new ApiError(res.status, kind, detail, requestId);
}

export function filenameFromDisposition(header: string | null, fallback: string): string {
  const m = header?.match(/filename="?([^";]+)"?/i);
  return m ? m[1] : fallback;
}

async function toDownload(res: Response): Promise<DownloadedReport> {
  return {
    blob: await res.blob(),
    filename: filenameFromDisposition(res.headers.get("content-disposition"), "report"),
    reportId: res.headers.get("x-report-id"),
    warning: res.headers.get("x-report-warning"),
  };
}
