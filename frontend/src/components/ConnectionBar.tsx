import { useState } from "react";
import type { Connection } from "../state/connection";
import { ErrorBanner } from "./ErrorBanner";

export function ConnectionBar({ conn }: { conn: Connection }) {
  const [base, setBase] = useState(conn.baseUrl);
  const [key, setKey] = useState(conn.savedKey);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  async function submit(ev: React.FormEvent) {
    ev.preventDefault();
    setBusy(true); setError(null);
    try { await conn.connect(base, key); } catch (e) { setError(e); } finally { setBusy(false); }
  }

  if (conn.client && conn.status) {
    const s = conn.status;
    return (
      <div className="connbar connected">
        <span className="dot ok" aria-hidden /> Connected to {conn.baseUrl ? <code>{conn.baseUrl}</code> : <code>this site</code>} as workspace <strong>{s.workspace}</strong>
        <span className="chips">
          <span className="chip">{s.indexed_documents}/{s.documents} documents indexed</span>
          <span className="chip" title="extractive = answers are sentences quoted from your documents; AI-written = a language model writes them (then verified)">answers: {s.answer_mode === "llm" ? "AI-written" : "extractive"}</span>
        </span>
        <button type="button" onClick={() => { setKey(""); conn.disconnect(); }}>Disconnect</button>
      </div>
    );
  }
  return (
    <form className="connbar" onSubmit={submit}>
      <label>Backend address
        <input value={base} onChange={(e) => setBase(e.target.value)} aria-label="Backend address" placeholder="empty = this site" />
      </label>
      <label>API key
        <input type="password" value={key} onChange={(e) => setKey(e.target.value)} autoComplete="off" aria-label="API key" placeholder="your key from API_KEYS" />
      </label>
      <button type="submit" disabled={busy || !key.trim()}>{busy ? "Connecting…" : "Connect"}</button>
      <ErrorBanner error={error} />
    </form>
  );
}
