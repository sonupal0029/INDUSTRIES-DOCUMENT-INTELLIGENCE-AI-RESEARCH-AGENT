import { useState } from "react";
import type { CompareResult } from "../api/types";
import type { Connection } from "../state/connection";
import { ComparisonView } from "./ComparisonView";
import { ErrorBanner } from "./ErrorBanner";

export function ComparePage({ conn }: { conn: Connection }) {
  const docs = conn.documents.filter((d) => d.status === "indexed");
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<CompareResult | null>(null);
  // a selection that no longer exists (document deleted) counts as "not chosen"
  const validA = docs.some((d) => d.document_id === a) ? a : "";
  const validB = docs.some((d) => d.document_id === b) ? b : "";

  async function run() {
    setBusy(true); setError(null); setResult(null);
    try { setResult(await conn.client!.compare(validA, validB)); } catch (e) { setError(e); } finally { setBusy(false); }
  }

  const select = (label: string, value: string, set: (v: string) => void) => (
    <label>{label}
      <select value={value} onChange={(e) => set(e.target.value)}>
        <option value="">Choose a document…</option>
        {docs.map((d) => <option key={d.document_id} value={d.document_id}>{d.filename}</option>)}
      </select>
    </label>
  );

  return (
    <section aria-labelledby="cmp-h">
      <h2 id="cmp-h">Compare two documents</h2>
      {docs.length < 2 ? <p className="muted">Upload at least two indexed documents to compare them.</p> : (
        <div className="row">
          {select("A (earlier / before)", validA, setA)}
          <button type="button" onClick={() => { setA(validB); setB(validA); }} aria-label="Swap A and B" disabled={!validA && !validB}>⇄</button>
          {select("B (later / after)", validB, setB)}
          <button type="button" onClick={() => void run()} disabled={busy || !validA || !validB || validA === validB}>{busy ? "Comparing…" : "Compare"}</button>
        </div>
      )}
      {validA && validA === validB && <p className="muted">Choose two different documents.</p>}
      <ErrorBanner error={error} />
      {result && <ComparisonView result={result} />}
    </section>
  );
}
