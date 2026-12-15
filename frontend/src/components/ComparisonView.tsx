import { useMemo, useState } from "react";
import type { Change, CompareResult, FieldChange } from "../api/types";

const KIND_LABEL: Record<string, string> = { modified: "Changed", added: "Only in B (new)", removed: "Only in A (removed)", unchanged: "Unchanged" };

function Diff({ change }: { change: Change }) {
  const ops = change.diff.filter((d) => d.op !== "equal");
  if (ops.length === 0) return null;
  return (
    <p className="diff" aria-label="Word changes">
      {ops.map((d, i) => (
        <span key={i} className="diffop">
          {d.old ? <del>{d.old}</del> : null}{d.old && d.new ? " → " : ""}{d.new ? <ins>{d.new}</ins> : null}
        </span>
      ))}
    </p>
  );
}

function ChangeCard({ c }: { c: Change }) {
  return (
    <li className={`change ${c.priority}`}>
      <div className="change-head">
        <span className={`badge prio-${c.priority}`}>{c.priority}</span>
        <span className="badge">{KIND_LABEL[c.kind] ?? c.kind}</span>
        <strong>{c.headline}</strong>
        <span className="muted small">topic: {c.topic}</span>
      </div>
      {c.value_changes.length > 0 && (
        <p className="chips">{c.value_changes.map((v, i) => (
          <span key={i} className="chip">{v.kind}: {String(v.before ?? "—")} → {String(v.after ?? "—")}{v.unit ? ` ${v.unit}` : ""}</span>
        ))}</p>
      )}
      {c.flags.length > 0 && <p className="chips">{c.flags.map((f) => <span key={f} className="chip flag">{f.replace(/_/g, " ")}</span>)}</p>}
      <Diff change={c} />
      <div className="sides">
        <div><div className="muted small">A (before){c.a ? ` · page ${c.a.page}${c.a.section ? ` · ${c.a.section}` : ""}` : ""}</div><blockquote>{c.a?.text ?? "—"}</blockquote></div>
        <div><div className="muted small">B (after){c.b ? ` · page ${c.b.page}${c.b.section ? ` · ${c.b.section}` : ""}` : ""}</div><blockquote>{c.b?.text ?? "—"}</blockquote></div>
      </div>
    </li>
  );
}

function FieldTable({ fields }: { fields: FieldChange[] }) {
  if (fields.length === 0) return null;
  return (
    <>
      <h3>Key terms</h3>
      <table aria-label="Key term comparison">
        <thead><tr><th>Term</th><th>A (before)</th><th>B (after)</th><th>Result</th></tr></thead>
        <tbody>
          {fields.map((f) => (
            <tr key={f.field}>
              <td>{f.field.replace(/_/g, " ")}</td>
              <td>{f.before ?? "—"}{f.page_a ? <span className="muted small"> (p.{f.page_a})</span> : null}</td>
              <td>{f.after ?? "—"}{f.page_b ? <span className="muted small"> (p.{f.page_b})</span> : null}</td>
              <td><span className={`badge ${f.status === "changed" ? "prio-high" : ""}`}>{f.status.replace(/_/g, " ")}</span></td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

export function ComparisonView({ result }: { result: CompareResult }) {
  const [onlyHigh, setOnlyHigh] = useState(false);
  const [kind, setKind] = useState("all");
  const shown = useMemo(
    () => result.changes.filter((c) => (!onlyHigh || c.priority === "high") && (kind === "all" || c.kind === kind)),
    [result.changes, onlyHigh, kind]);
  const s = result.summary;
  return (
    <div className="comparison">
      <p><strong>A (before):</strong> {result.a.filename} · <strong>B (after):</strong> {result.b.filename}</p>
      <ul className="summary" aria-label="Summary">
        <li><strong>{s.modified}</strong> changed</li>
        <li><strong>{s.removed}</strong> only in A</li>
        <li><strong>{s.added}</strong> only in B</li>
        <li><strong>{s.unchanged}</strong> unchanged</li>
        <li className={s.high_priority ? "alert" : ""}><strong>{s.high_priority}</strong> high priority</li>
      </ul>
      {result.warnings.map((w) => <p key={w} className="banner warn">{w}</p>)}
      <div className="filters">
        <label className="check"><input type="checkbox" checked={onlyHigh} onChange={(e) => setOnlyHigh(e.target.checked)} /> High priority only</label>
        <label>Show <select value={kind} onChange={(e) => setKind(e.target.value)} aria-label="Kind of change">
          <option value="all">all changes</option><option value="modified">changed</option><option value="removed">only in A</option><option value="added">only in B</option>
        </select></label>
        <span className="muted small">{shown.length} of {result.changes.length} shown</span>
      </div>
      {shown.length === 0 ? <p className="muted">No changes match this filter.</p> : <ul className="changes">{shown.map((c, i) => <ChangeCard key={i} c={c} />)}</ul>}
      <FieldTable fields={result.field_changes} />
    </div>
  );
}
