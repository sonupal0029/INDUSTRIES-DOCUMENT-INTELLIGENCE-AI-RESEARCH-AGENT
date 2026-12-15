import { useCallback, useEffect, useState } from "react";
import type { ReportFormat, ReportSummary } from "../api/types";
import type { DownloadedReport } from "../api/client";
import { formatWhen, saveBlob } from "../lib/format";
import type { Connection } from "../state/connection";
import { DocScope } from "./DocScope";
import { ErrorBanner } from "./ErrorBanner";

const FORMATS: { id: ReportFormat; label: string }[] = [
  { id: "pdf", label: "PDF" }, { id: "html", label: "Web page (HTML)" }, { id: "md", label: "Markdown" }, { id: "json", label: "JSON data" },
];

export function ReportsPage({ conn, active }: { conn: Connection; active: boolean }) {
  const client = conn.client!;
  const docs = conn.documents.filter((d) => d.status === "indexed");
  const [kind, setKind] = useState<"document" | "comparison">("document");
  const [picked, setPicked] = useState<string[]>([]);
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const [format, setFormat] = useState<ReportFormat>("pdf");
  const [save, setSave] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [notice, setNotice] = useState<{ text: string; warning: string | null } | null>(null);
  const [saved, setSaved] = useState<ReportSummary[]>([]);

  const reload = useCallback(async () => {
    try { setSaved(await client.listReports()); } catch (e) { setError(e); }
  }, [client]);
  useEffect(() => { if (active) void reload(); }, [active, reload]);              // refresh whenever the tab is opened

  const exists = (id: string) => docs.some((d) => d.document_id === id);
  const ids = kind === "document" ? picked.filter(exists) : [a, b].filter(exists);
  const ready = kind === "document" ? ids.length >= 1 : ids.length === 2 && a !== b;

  async function generate() {
    setBusy(true); setError(null); setNotice(null);
    try {
      const r = await client.createReport(kind, ids, format, save);
      saveBlob(r.blob, r.filename);
      setNotice({ text: `Downloaded ${r.filename}${r.reportId ? " and saved it below." : "."}`, warning: r.warning });
      if (r.reportId) await reload();
    } catch (e) { setError(e); } finally { setBusy(false); }
  }

  async function again(rep: ReportSummary, fmt: ReportFormat) {
    setError(null);
    try { const r: DownloadedReport = await client.downloadReport(rep.report_id, fmt); saveBlob(r.blob, r.filename); } catch (e) { setError(e); }
  }

  async function remove(rep: ReportSummary) {
    if (!window.confirm(`Delete the saved report "${rep.title}"?`)) return;
    setError(null);
    try { await client.deleteReport(rep.report_id); await reload(); } catch (e) { setError(e); }
  }

  const pick = (label: string, value: string, set: (v: string) => void) => (
    <label>{label}
      <select value={exists(value) ? value : ""} onChange={(e) => set(e.target.value)}>
        <option value="">Choose a document…</option>
        {docs.map((d) => <option key={d.document_id} value={d.document_id}>{d.filename}</option>)}
      </select>
    </label>
  );

  return (
    <section aria-labelledby="rep-h">
      <h2 id="rep-h">Reports</h2>
      <div className="modes" role="radiogroup" aria-label="Report type">
        <label className="check"><input type="radio" name="rkind" checked={kind === "document"} onChange={() => setKind("document")} /> Document report <span className="muted small">(key facts, dates, amounts, with sources)</span></label>
        <label className="check"><input type="radio" name="rkind" checked={kind === "comparison"} onChange={() => setKind("comparison")} /> Comparison report <span className="muted small">(what changed between two versions)</span></label>
      </div>
      {kind === "document"
        ? <DocScope docs={conn.documents} selected={picked.filter(exists)} onChange={setPicked} max={5} legend="Documents to include (1–5)" />
        : docs.length < 2 ? <p className="muted">Upload at least two indexed documents.</p>
          : <div className="row">{pick("A (before)", a, setA)}{pick("B (after)", b, setB)}</div>}
      <div className="row">
        <label>Format
          <select value={format} onChange={(e) => setFormat(e.target.value as ReportFormat)} aria-label="Format">
            {FORMATS.map((f) => <option key={f.id} value={f.id}>{f.label}</option>)}
          </select>
        </label>
        <label className="check"><input type="checkbox" checked={save} onChange={(e) => setSave(e.target.checked)} /> Keep a copy in “Saved reports”</label>
        <button type="button" onClick={() => void generate()} disabled={busy || !ready}>{busy ? "Building…" : "Create report"}</button>
      </div>
      {notice && <p className="banner ok" role="status">{notice.text}{notice.warning && <span className="muted"> Note: {notice.warning}</span>}</p>}
      <ErrorBanner error={error} />

      <h3>Saved reports</h3>
      {saved.length === 0 ? <p className="muted">Nothing saved yet.</p> : (
        <ul className="saved">
          {saved.map((r) => (
            <li key={r.report_id}>
              <div><strong>{r.title}</strong> <span className="muted small">{r.kind} · {r.sources} sources · {formatWhen(r.created_at)}</span></div>
              <div className="row">
                {FORMATS.map((f) => <button key={f.id} type="button" onClick={() => void again(r, f.id)} aria-label={`Download ${r.title} as ${f.label}`}>{f.id.toUpperCase()}</button>)}
                <button type="button" className="danger" onClick={() => void remove(r)} aria-label={`Delete ${r.title}`}>Delete</button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
