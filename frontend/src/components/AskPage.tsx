import { useEffect, useRef, useState } from "react";
import type { AgentAnswer, Citation, RagAnswer } from "../api/types";
import type { Connection } from "../state/connection";
import { AnswerText, CitationList, VerificationNotes } from "./AnswerView";
import { ComparisonView } from "./ComparisonView";
import { DocScope } from "./DocScope";
import { ErrorBanner } from "./ErrorBanner";

type Mode = "answer" | "agent";
type Result = { kind: "answer"; data: RagAnswer } | { kind: "agent"; data: AgentAnswer };

const NOT_FOUND_HELP = "The documents you selected do not contain enough evidence, so nothing is claimed. Try different words, or select more documents.";

export function AskPage({ conn, initialQuestion = "" }: { conn: Connection; initialQuestion?: string }) {
  const [mode, setMode] = useState<Mode>("answer");
  const [question, setQuestion] = useState(initialQuestion);
  const [scope, setScope] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [stage, setStage] = useState("");
  const [streamed, setStreamed] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [highlighted, setHighlighted] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [stopped, setStopped] = useState(false);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => { if (initialQuestion) setQuestion(initialQuestion); }, [initialQuestion]);
  useEffect(() => () => abort.current?.abort(), []);                          // leaving the page stops a running request
  const validScope = scope.filter((id) => conn.documents.some((d) => d.document_id === id));

  async function submit(ev?: React.FormEvent) {
    ev?.preventDefault();
    const q = question.trim();
    if (!q || busy) return;
    const ctl = new AbortController();
    abort.current = ctl;
    setBusy(true); setError(null); setResult(null); setStreamed(""); setStage(""); setHighlighted(null); setStopped(false);
    const client = conn.client!;
    try {
      if (mode === "agent") {
        setStage("The agent is working…");
        setResult({ kind: "agent", data: await client.agent(q, validScope, ctl.signal) });
      } else {
        for await (const e of client.askStream(q, validScope, ctl.signal)) {
          if (e.type === "status") setStage(`Found ${e.hits} passage(s) · retrieval coverage ${(e.confidence * 100).toFixed(0)}%`);
          else if (e.type === "token") setStreamed((s) => s + e.text);
          else if (e.type === "final") setResult({ kind: "answer", data: e.data });
          else if (e.type === "error") throw new Error(e.detail ?? e.error ?? "The server reported an error while answering.");
        }
      }
    } catch (e) {
      if ((e as Error).name === "AbortError") setStopped(true); else setError(e);
    } finally {
      setBusy(false); setStage(""); abort.current = null;
    }
  }

  function cite(label: string) {
    setHighlighted(label);
    document.getElementById(`cite-${label}`)?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
  }

  const data = result?.data;
  const citations: Citation[] = data?.citations ?? [];
  const agent = result?.kind === "agent" ? result.data : null;
  const answer = result?.kind === "answer" ? result.data : null;

  return (
    <section aria-labelledby="ask-h">
      <h2 id="ask-h">Ask a question</h2>
      <form onSubmit={(e) => void submit(e)}>
        <div className="modes" role="radiogroup" aria-label="How to answer">
          <label className="check"><input type="radio" name="mode" checked={mode === "answer"} onChange={() => setMode("answer")} /> Answer from documents <span className="muted small">(streams as it is written)</span></label>
          <label className="check"><input type="radio" name="mode" checked={mode === "agent"} onChange={() => setMode("agent")} /> Agent <span className="muted small">(also handles “compare…” and “summarize…” requests)</span></label>
        </div>
        <DocScope docs={conn.documents} selected={validScope} onChange={setScope} legend="Only search these documents (none selected = all)" />
        <textarea value={question} onChange={(e) => setQuestion(e.target.value)} rows={3} maxLength={10000} placeholder="e.g. How many days does the vendor have to pay an invoice?" aria-label="Your question"
          onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void submit(); }} />
        <div className="row">
          <button type="submit" disabled={busy || !question.trim()}>{busy ? "Working…" : "Ask"}</button>
          {busy && <button type="button" onClick={() => abort.current?.abort()}>Stop</button>}
          <span className="muted small">Ctrl+Enter to send</span>
        </div>
      </form>

      <div aria-live="polite">
        {busy && <p className="muted">{stage || "Searching…"}</p>}
        {busy && streamed && <p className="answer streaming">{streamed}</p>}
        {stopped && <p className="muted">Stopped.</p>}
      </div>
      <ErrorBanner error={error} />

      {result && data && (
        <div className="result">
          {agent && (
            <p className="chips">
              <span className="chip">understood as: <strong>{agent.intent}</strong></span>
              {agent.attempts > 1 && <span className="chip">{agent.attempts} attempts</span>}
            </p>
          )}
          {!data.found && <p className="banner warn">{NOT_FOUND_HELP}</p>}
          <AnswerText text={data.answer} onCite={cite} />
          {answer && <p className="chips"><span className="chip">retrieval coverage {(answer.confidence * 100).toFixed(0)}%</span><span className="chip">{answer.mode}</span></p>}
          {answer && <VerificationNotes v={answer.verification} flags={answer.injection_flags} />}
          {agent?.caveats.map((c) => <p key={c} className="banner warn">{c}</p>)}
          {(agent?.warnings ?? answer?.warnings ?? []).map((w) => <p key={w} className="muted small">{w}</p>)}
          <CitationList citations={citations} highlighted={highlighted} />
          {agent?.data?.comparison && <><h3>Comparison details</h3><ComparisonView result={agent.data.comparison} /></>}
          {agent && agent.trace.length > 0 && (
            <details><summary>How the agent got here ({agent.trace.length} steps)</summary>
              <ol className="trace">{agent.trace.map((t, i) => <li key={i}><code>{t.node}</code> · {t.ms.toFixed(1)} ms · {t.note}</li>)}</ol>
            </details>
          )}
        </div>
      )}
    </section>
  );
}
