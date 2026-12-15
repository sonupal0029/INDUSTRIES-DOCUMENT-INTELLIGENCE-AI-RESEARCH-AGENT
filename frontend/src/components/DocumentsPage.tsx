import { useRef, useState } from "react";
import type { DocumentOut } from "../api/types";
import { formatBytes, formatWhen } from "../lib/format";
import type { Connection } from "../state/connection";
import { ErrorBanner } from "./ErrorBanner";

interface UploadItem { name: string; state: "uploading" | "done" | "failed"; message?: string }

export function DocumentsPage({ conn }: { conn: Connection }) {
  const input = useRef<HTMLInputElement>(null);
  const [items, setItems] = useState<UploadItem[]>([]);
  const [error, setError] = useState<unknown>(null);
  const [over, setOver] = useState(false);
  const client = conn.client!;

  async function upload(files: File[]) {
    setError(null);
    setItems(files.map((f) => ({ name: f.name, state: "uploading" as const })));
    for (const [i, file] of files.entries()) {                                  // one at a time: indexing is CPU heavy and the server rate-limits
      const set = (patch: Partial<UploadItem>) => setItems((cur) => cur.map((it, j) => (j === i ? { ...it, ...patch } : it)));
      try {
        const doc = await client.uploadDocument(file);
        set({ state: "done", message: `${doc.status}, ${doc.page_count ?? "?"} page(s), ${doc.chunk_count ?? "?"} chunk(s)` });
      } catch (e) {
        set({ state: "failed", message: e instanceof Error ? e.message : String(e) });
      }
    }
    try { await conn.refreshDocuments(); } catch (e) { setError(e); }
  }

  async function remove(doc: DocumentOut) {
    if (!window.confirm(`Delete "${doc.filename}"? Its text and search entries are removed too.`)) return;
    setError(null);
    try { await client.deleteDocument(doc.document_id); await conn.refreshDocuments(); } catch (e) { setError(e); }
  }

  return (
    <section aria-labelledby="docs-h">
      <h2 id="docs-h">Documents</h2>
      <div
        className={`drop ${over ? "over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); void upload([...e.dataTransfer.files]); }}
      >
        <p>Drop files here, or</p>
        <input ref={input} type="file" multiple hidden data-testid="file-input" onChange={(e) => { const f = [...(e.target.files ?? [])]; e.target.value = ""; if (f.length) void upload(f); }} />
        <button type="button" onClick={() => input.current?.click()}>Choose files</button>
        <p className="muted">PDF, Word, text, CSV, Excel, scanned images. Duplicates of a file you already uploaded are refused.</p>
      </div>
      {items.length > 0 && (
        <ul className="uploads" aria-live="polite">
          {items.map((it, i) => (
            <li key={i} className={it.state}><strong>{it.name}</strong> — {it.state === "uploading" ? "uploading and indexing…" : it.message}</li>
          ))}
        </ul>
      )}
      <ErrorBanner error={error} />
      {conn.documents.length === 0 ? (
        <p className="muted">No documents yet.</p>
      ) : (
        <table>
          <thead><tr><th>File</th><th>Type</th><th>Size</th><th>Pages</th><th>Chunks</th><th>Status</th><th>Uploaded</th><th /></tr></thead>
          <tbody>
            {conn.documents.map((d) => (
              <tr key={d.document_id}>
                <td>{d.filename}</td>
                <td>{d.doc_type ?? d.file_type}</td>
                <td>{formatBytes(d.size_bytes)}</td>
                <td>{d.page_count ?? "–"}</td>
                <td>{d.chunk_count ?? "–"}</td>
                <td><span className={`badge ${d.status}`}>{d.status}</span>{d.error && <div className="muted small">{d.error}</div>}</td>
                <td>{formatWhen(d.uploaded_at)}</td>
                <td><button type="button" className="danger" onClick={() => void remove(d)} aria-label={`Delete ${d.filename}`}>Delete</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
