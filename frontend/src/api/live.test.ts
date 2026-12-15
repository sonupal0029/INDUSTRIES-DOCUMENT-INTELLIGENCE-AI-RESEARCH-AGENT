// @vitest-environment node
/** Talks to a REAL running backend. Skipped unless you set both variables (PowerShell):
 *    $env:EDI_LIVE_URL="http://localhost:8000"; $env:EDI_LIVE_KEY="your-key"; npm test
 *  It uploads a small text file into your workspace and deletes it again; it touches nothing else. */
import { describe, expect, it } from "vitest";
import { ApiClient, ApiError } from "./client";

const URL_ = process.env.EDI_LIVE_URL, KEY = process.env.EDI_LIVE_KEY;

describe.skipIf(!URL_ || !KEY)("live backend", () => {
  const client = () => new ApiClient(URL_!, KEY!);

  it("full cycle: upload, list, ask, stream, delete", async () => {
    const c = client();
    const text = `Live test ${Date.now()}. The supplier shall pay all invoices within 77 days of receipt. Either party may terminate with 12 days notice.`;
    const doc = await c.uploadDocument(new File([text], `live_${Date.now()}.txt`, { type: "text/plain" }));
    try {
      expect(doc.status).toBe("indexed");
      expect((await c.listDocuments()).some((d) => d.document_id === doc.document_id)).toBe(true);
      expect((await c.status()).workspace).toBeTruthy();

      const answer = await c.ask("How many days to pay an invoice?", [doc.document_id]);
      expect(answer.found).toBe(true);
      expect(answer.answer).toContain("77 days");
      expect(answer.citations[0].document_id).toBe(doc.document_id);

      const kinds: string[] = [];
      let finalAnswer = "";
      for await (const ev of c.askStream("How many days to pay an invoice?", [doc.document_id])) {
        kinds.push(ev.type);
        if (ev.type === "final") finalAnswer = ev.data.answer;
      }
      expect(kinds[0]).toBe("status");
      expect(kinds.at(-1)).toBe("final");
      expect(finalAnswer).toContain("77 days");
    } finally {
      await c.deleteDocument(doc.document_id);
    }
    expect((await c.listDocuments()).some((d) => d.document_id === doc.document_id)).toBe(false);
  });

  it("a wrong key is a clean 401 ApiError", async () => {
    const err = await new ApiClient(URL_!, "definitely-wrong-key").status().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(401);
  });

  it("a missing document is a clean 404", async () => {
    const err = await client().deleteDocument("does-not-exist").catch((e) => e);
    expect(err.status).toBe(404);
  });

  it("agent, compare, saved reports and history against the real server", async () => {
    const c = client();
    const stamp = Date.now();
    const v1 = await c.uploadDocument(new File([`Agreement ${stamp}. Effective Date: 1 January 2025. The supplier shall pay all invoices within 30 days of receipt.`], `live_a_${stamp}.txt`));
    const v2 = await c.uploadDocument(new File([`Agreement ${stamp}. Effective Date: 1 January 2026. The supplier shall pay all invoices within 60 days of receipt.`], `live_b_${stamp}.txt`));
    let reportId: string | null = null;
    try {
      const cmp = await c.compare(v1.document_id, v2.document_id);
      expect(cmp.summary.modified).toBeGreaterThan(0);
      expect(cmp.changes.some((ch) => ch.value_changes.some((v) => String(v.after).includes("60") || String(v.after).includes("2026")))).toBe(true);

      const agent = await c.agent("Compare these two agreements", [v1.document_id, v2.document_id]);
      expect(agent.intent).toBe("compare");
      expect(agent.data.comparison?.summary.modified).toBeGreaterThan(0);

      const rep = await c.createReport("comparison", [v1.document_id, v2.document_id], "md", true);
      reportId = rep.reportId;
      expect(reportId).toBeTruthy();                       // proves the browser-readable header is present on the wire
      expect(rep.filename).toMatch(/\.md$/);
      expect(await rep.blob.text()).toContain("Comparison report");
      expect((await c.listReports()).some((r) => r.report_id === reportId)).toBe(true);
      const again = await c.downloadReport(reportId!, "html");
      expect((await again.blob.text()).toLowerCase()).toContain("<html");

      const hist = await c.listHistory(5, 0);
      expect(hist.some((h) => h.intent === "compare")).toBe(true);
    } finally {
      if (reportId) await c.deleteReport(reportId);
      await c.deleteDocument(v1.document_id);
      await c.deleteDocument(v2.document_id);
    }
    expect((await c.listReports()).some((r) => r.report_id === reportId)).toBe(false);
  });
});
