import { vi } from "vitest";
import type { DocumentOut, HistoryEntry, ReportSummary } from "../api/types";
import { fx, fxJson } from "./fixtures";

export const GOOD_KEY = "dev-key-0123456789abcdef";

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const err = (status: number, error: string, detail: string) => json({ error, detail, request_id: "req-fake-1" }, status);

export interface FakeOptions {
  uploadFails?: string;
  /** "found" (default) | "notfound": what the question endpoints return */
  answer?: "found" | "notfound";
  /** the stream sends one status event and then waits until the request is aborted */
  hangStream?: boolean;
  /** the stream ends with an error event */
  streamError?: string;
  /** every question endpoint answers with this HTTP error */
  askHttpError?: { status: number; error: string; detail: string };
  /** make the history longer than one page */
  historyCount?: number;
}

/** A stand-in for the backend that speaks in REAL recorded responses and keeps a little state.
 *  `calls` records every request so tests can assert what the UI actually sent. */
export function fakeBackend(opts: FakeOptions = {}) {
  let docs: DocumentOut[] = fxJson<{ documents: DocumentOut[] }>("documents.json").documents.map((d) => ({ ...d }));
  let reports: ReportSummary[] = fxJson<ReportSummary[]>("reports.json");
  const baseHistory = fxJson<HistoryEntry[]>("history.json");
  let history: HistoryEntry[] = opts.historyCount
    ? Array.from({ length: opts.historyCount }, (_, i) => ({ ...baseHistory[i % baseHistory.length], entry_id: `h${i}`, question: `Question number ${i}` }))
    : baseHistory.map((h) => ({ ...h }));
  const calls: { rawUrl: string; method: string; path: string; query: string; key: string | null; body: unknown }[] = [];
  let nextReport = 1;

  const stream = (signal?: AbortSignal | null): Response => {
    const enc = new TextEncoder();
    const sse = (o: unknown) => enc.encode(`data: ${JSON.stringify(o)}\n\n`);
    const body = new ReadableStream<Uint8Array>({
      start(ctrl) {
        if (opts.hangStream) {
          ctrl.enqueue(sse({ type: "status", stage: "retrieved", hits: 3, confidence: 0.9 }));
          signal?.addEventListener("abort", () => ctrl.error(new DOMException("aborted", "AbortError")));
          return;
        }
        if (opts.streamError) { ctrl.enqueue(sse({ type: "error", detail: opts.streamError })); ctrl.close(); return; }
        if (opts.answer === "notfound") {
          ctrl.enqueue(sse({ type: "status", stage: "retrieved", hits: 0, confidence: 0.1 }));
          ctrl.enqueue(sse({ type: "final", data: fxJson("ask_not_found.json") }));
          ctrl.close();
          return;
        }
        ctrl.enqueue(enc.encode(fx("ask_stream.txt")));
        ctrl.close();
      },
    });
    return new Response(body, { headers: { "content-type": "text/event-stream" } });
  };

  const fetchFn = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const rawUrl = String(input);
    const url = new URL(rawUrl, "http://same-origin.test");        // relative URLs = the same-origin (Docker) setup
    const method = (init.method ?? "GET").toUpperCase();
    const headers = (init.headers ?? {}) as Record<string, string>;
    const path = url.pathname;
    calls.push({ rawUrl, method, path, query: url.search, key: headers["X-API-Key"] ?? null, body: typeof init.body === "string" ? JSON.parse(init.body) : init.body });
    if (headers["X-API-Key"] !== GOOD_KEY) return json(fxJson("error_401.json"), 401);

    if (path === "/api/v1/status" && method === "GET") return json(fxJson("status.json"));
    if (path === "/api/v1/documents" && method === "GET") return json({ documents: docs });
    if (path === "/api/v1/documents" && method === "POST") {
      if (opts.uploadFails) return err(400, "ValidationError", opts.uploadFails);
      const file = (init.body as FormData).get("file") as File;
      const doc: DocumentOut = { ...fxJson<DocumentOut>("upload.json"), document_id: `new-${docs.length}`, filename: file.name };
      docs = [...docs, doc];
      return json(doc, 201);
    }
    const del = path.match(/^\/api\/v1\/documents\/(.+)$/);
    if (del && method === "DELETE") {
      docs = docs.filter((d) => d.document_id !== decodeURIComponent(del[1]));
      return new Response(null, { status: 204 });
    }

    if (["/api/v1/ask", "/api/v1/ask/stream", "/api/v1/agent"].includes(path) && opts.askHttpError) {
      return err(opts.askHttpError.status, opts.askHttpError.error, opts.askHttpError.detail);
    }
    if (path === "/api/v1/ask") return json(fxJson(opts.answer === "notfound" ? "ask_not_found.json" : "ask.json"));
    if (path === "/api/v1/ask/stream") return stream(init.signal);
    if (path === "/api/v1/agent") return json(fxJson("agent.json"));
    if (path === "/api/v1/compare") return json(fxJson("compare.json"));

    if (path === "/api/v1/reports" && method === "GET") return json(reports);
    if (path === "/api/v1/reports" && method === "POST") {
      const body = JSON.parse(String(init.body));
      const headersOut: Record<string, string> = {
        "content-disposition": `attachment; filename="${body.kind}-report.${body.format}"`, "content-type": "application/octet-stream",
      };
      if (body.save) {
        const id = `rep-new-${nextReport++}`;
        reports = [{ report_id: id, kind: body.kind, title: `New ${body.kind} report`, created_at: new Date().toISOString(), sources: 3 }, ...reports];
        headersOut["x-report-id"] = id;
      }
      if (body.format === "pdf") headersOut["x-report-warning"] = "No Unicode font found; some characters may be replaced.";
      return new Response(body.format === "md" ? fx("report.md") : "REPORT-BYTES", { headers: headersOut });
    }
    const rep = path.match(/^\/api\/v1\/reports\/(.+)$/);
    if (rep && method === "GET") {
      const fmt = url.searchParams.get("format") ?? "pdf";
      return new Response("REPORT-AGAIN", { headers: { "content-disposition": `attachment; filename="saved.${fmt}"`, "x-report-id": decodeURIComponent(rep[1]) } });
    }
    if (rep && method === "DELETE") {
      reports = reports.filter((r) => r.report_id !== decodeURIComponent(rep[1]));
      return new Response(null, { status: 204 });
    }

    if (path === "/api/v1/history" && method === "GET") {
      const limit = Number(url.searchParams.get("limit") ?? 50), offset = Number(url.searchParams.get("offset") ?? 0);
      return json(history.slice(offset, offset + limit));
    }
    if (path === "/api/v1/history" && method === "DELETE") { const n = history.length; history = []; return json({ deleted: n }); }
    return err(404, "NotFoundError", `no fake route for ${method} ${path}`);
  });

  return { fetchFn, calls, get docs() { return docs; }, get reports() { return reports; }, get history() { return history; } };
}
