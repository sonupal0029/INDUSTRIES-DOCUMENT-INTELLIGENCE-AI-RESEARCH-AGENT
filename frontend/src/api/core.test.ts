import { describe, expect, it, vi } from "vitest";
import { fx, fxJson as json } from "../test/fixtures";
import { splitAnswer } from "../lib/answer";
import { formatBytes } from "../lib/format";
import { ApiClient, ApiError, filenameFromDisposition } from "./client";
import { SseParser } from "./sse";


function respond(body: BodyInit | null, init: ResponseInit = {}): Response {
  return new Response(body, { status: 200, headers: { "content-type": "application/json" }, ...init });
}

describe("SseParser (real recorded stream)", () => {
  const raw = fx("ask_stream.txt");
  const events = (chunks: string[]) => {
    const p = new SseParser();
    const out = chunks.flatMap((c) => p.push(c));
    out.push(...p.push("\n\n"));
    return out as { type: string }[];
  };

  it("parses the whole recorded stream in one chunk", () => {
    expect(events([raw]).map((e) => e.type)).toEqual(["status", "token", "final"]);
  });

  it("gives identical results however the network splits the bytes (every split point)", () => {
    const whole = JSON.stringify(events([raw]));
    for (let i = 1; i < raw.length; i += 7) expect(JSON.stringify(events([raw.slice(0, i), raw.slice(i)]))).toBe(whole);
    expect(JSON.stringify(events(raw.split("")))).toBe(whole);                       // one character at a time
  });

  it("handles CRLF, ignores comments/unknown lines and skips broken JSON without dying", () => {
    const p = new SseParser();
    const out = p.push(': keep-alive\r\n\r\ndata: {not json}\r\n\r\nevent: x\r\ndata: {"type":"token","text":"ok"}\r\n\r\n');
    expect(out).toEqual([{ type: "token", text: "ok" }]);
  });

  it("does not emit an event until its blank line arrives", () => {
    const p = new SseParser();
    expect(p.push('data: {"a":1}')).toEqual([]);
    expect(p.push("\n\n")).toEqual([{ a: 1 }]);
  });
});

describe("splitAnswer", () => {
  it("turns [S1] markers into cite parts and keeps all other text", () => {
    expect(splitAnswer("Pay in 45 days [S1]. Renews yearly [S2][S3].")).toEqual([
      { type: "text", text: "Pay in 45 days " }, { type: "cite", label: "S1" }, { type: "text", text: ". Renews yearly " },
      { type: "cite", label: "S2" }, { type: "cite", label: "S3" }, { type: "text", text: "." },
    ]);
  });
  it("leaves lookalikes alone, and HTML stays inert text", () => {
    expect(splitAnswer("[S] [Sx] [S1234] <img src=x onerror=alert(1)>")).toEqual([{ type: "text", text: "[S] [Sx] [S1234] <img src=x onerror=alert(1)>" }]);
    expect(splitAnswer("")).toEqual([]);
  });
  it("round-trips the real answer", () => {
    const a = json("ask.json").answer as string;
    const rebuilt = splitAnswer(a).map((p) => (p.type === "text" ? p.text : `[${p.label}]`)).join("");
    expect(rebuilt).toBe(a);
    expect(splitAnswer(a).some((p) => p.type === "cite")).toBe(true);
  });
});

describe("ApiClient", () => {
  it("sends the key header and base URL, and returns recorded documents", async () => {
    const f = vi.fn().mockResolvedValue(respond(fx("documents.json")));
    const docs = await new ApiClient("http://x:8000/", "KEY123", f).listDocuments();
    expect(docs).toHaveLength(2);
    const [url, init] = f.mock.calls[0];
    expect(url).toBe("http://x:8000/api/v1/documents");                                  // trailing slash removed
    expect((init.headers as Record<string, string>)["X-API-Key"]).toBe("KEY123");
  });

  it("maps the backend error body to ApiError (real 401 and 404 bodies)", async () => {
    for (const [file, status] of [["error_401.json", 401], ["error_404.json", 404]] as const) {
      const f = vi.fn().mockResolvedValue(respond(fx(file), { status }));
      const err = await new ApiClient("http://x", "k", f).status().catch((e) => e);
      expect(err).toBeInstanceOf(ApiError);
      expect(err.status).toBe(status);
      expect(err.message).toBe(json(file).detail);
      expect(err.requestId).toBe(json(file).request_id);
    }
  });

  it("turns FastAPI validation errors into readable text", async () => {
    const body = JSON.stringify({ detail: [{ msg: "List should have at least 1 item", loc: ["body", "document_ids"] }] });
    const err = await new ApiClient("http://x", "k", vi.fn().mockResolvedValue(respond(body, { status: 422 }))).listReports().catch((e) => e);
    expect(err.message).toContain("at least 1 item");
  });

  it("reports an unreachable server clearly (status 0), and non-JSON error pages safely", async () => {
    const down = await new ApiClient("http://x", "k", vi.fn().mockRejectedValue(new TypeError("Failed to fetch"))).status().catch((e) => e);
    expect(down.status).toBe(0);
    expect(down.message).toContain("CORS_ORIGINS");
    const html = await new ApiClient("http://x", "k", vi.fn().mockResolvedValue(new Response("<html>502</html>", { status: 502 }))).status().catch((e) => e);
    expect(html.status).toBe(502);
    expect(html.message).toBe("The server answered 502.");
  });

  it("sends ask as JSON, with null (not []) when no documents are selected", async () => {
    const f = vi.fn().mockResolvedValue(respond(fx("ask.json")));
    const c = new ApiClient("http://x", "k", f);
    const ans = await c.ask("How many days?", []);
    expect(ans.citations[0].label).toBe("S1");
    expect(JSON.parse(f.mock.calls[0][1].body)).toEqual({ question: "How many days?", document_ids: null });
    expect(f.mock.calls[0][1].headers["Content-Type"]).toBe("application/json");
  });

  it("uploads as multipart WITHOUT forcing a content type", async () => {
    const f = vi.fn().mockResolvedValue(respond(fx("upload.json")));
    await new ApiClient("http://x", "k", f).uploadDocument(new File(["hello"], "a.txt"));
    const init = f.mock.calls[0][1];
    expect(init.body).toBeInstanceOf(FormData);
    expect(init.headers["Content-Type"]).toBeUndefined();
  });

  it("encodes ids in paths", async () => {
    const f = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
    await new ApiClient("http://x", "k", f).deleteDocument("a/b?c");
    expect(f.mock.calls[0][0]).toBe("http://x/api/v1/documents/a%2Fb%3Fc");
  });

  it("streams recorded events through askStream even when bytes arrive in tiny pieces", async () => {
    const bytes = new TextEncoder().encode(fx("ask_stream.txt"));
    const body = new ReadableStream<Uint8Array>({
      start(ctrl) { for (let i = 0; i < bytes.length; i += 5) ctrl.enqueue(bytes.slice(i, i + 5)); ctrl.close(); },
    });
    const f = vi.fn().mockResolvedValue(new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } }));
    const types: string[] = [];
    let final: { answer?: string } = {};
    for await (const ev of new ApiClient("http://x", "k", f).askStream("q")) {
      types.push(ev.type);
      if (ev.type === "final") final = ev.data;
    }
    expect(types).toEqual(["status", "token", "final"]);
    expect(final.answer).toContain("45 days");
  });

  it("keeps multi-byte characters intact when a chunk boundary splits them", async () => {
    const text = 'data: {"type":"token","text":"₹ 日本語 ü"}\n\n';
    const bytes = new TextEncoder().encode(text);
    const cut = bytes.indexOf(0xe2) + 1;                                               // inside the 3-byte "₹"
    const body = new ReadableStream<Uint8Array>({ start(c) { c.enqueue(bytes.slice(0, cut)); c.enqueue(bytes.slice(cut)); c.close(); } });
    const out = [];
    for await (const ev of new ApiClient("http://x", "k", vi.fn().mockResolvedValue(new Response(body))).askStream("q")) out.push(ev);
    expect(out).toEqual([{ type: "token", text: "₹ 日本語 ü" }]);
  });

  it("exposes report id and filename from headers", async () => {
    const f = vi.fn().mockResolvedValue(new Response("# Report", { headers: { "content-disposition": 'attachment; filename="Contract_summary.md"', "x-report-id": "r-1", "x-report-warning": "font fallback" } }));
    const r = await new ApiClient("http://x", "k", f).createReport("document", ["d1"], "md", true);
    expect([r.filename, r.reportId, r.warning, await r.blob.text()]).toEqual(["Contract_summary.md", "r-1", "font fallback", "# Report"]);
    expect(JSON.parse(f.mock.calls[0][1].body)).toEqual({ kind: "document", document_ids: ["d1"], format: "md", save: true });
  });
});

describe("helpers", () => {
  it("parses Content-Disposition with and without quotes", () => {
    expect(filenameFromDisposition('attachment; filename="a b.pdf"', "x")).toBe("a b.pdf");
    expect(filenameFromDisposition("attachment; filename=a.pdf", "x")).toBe("a.pdf");
    expect(filenameFromDisposition(null, "fallback")).toBe("fallback");
  });
  it("formats sizes", () => {
    expect([formatBytes(10), formatBytes(2048), formatBytes(5 * 1024 * 1024)]).toEqual(["10 B", "2.0 KB", "5.0 MB"]);
  });
});
