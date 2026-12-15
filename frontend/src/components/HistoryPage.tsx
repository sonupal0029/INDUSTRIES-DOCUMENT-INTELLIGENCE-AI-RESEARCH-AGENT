import { useCallback, useEffect, useState } from "react";
import type { HistoryEntry } from "../api/types";
import { formatWhen } from "../lib/format";
import type { Connection } from "../state/connection";
import { AnswerText, CitationList } from "./AnswerView";
import { ErrorBanner } from "./ErrorBanner";

const PAGE = 20;

export function HistoryPage({ conn, active, onAskAgain }: { conn: Connection; active: boolean; onAskAgain: (q: string) => void }) {
  const client = conn.client!;
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [more, setMore] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const load = useCallback(async (offset: number) => {
    setError(null);
    try {
      const page = await client.listHistory(PAGE, offset);
      setEntries((cur) => (offset === 0 ? page : [...cur, ...page]));
      setMore(page.length === PAGE);
      setLoaded(true);
    } catch (e) { setError(e); }
  }, [client]);
  useEffect(() => { if (active) void load(0); }, [active, load]);

  async function clear() {
    if (!window.confirm("Delete the whole history of this workspace? This cannot be undone.")) return;
    setError(null);
    try { await client.clearHistory(); setEntries([]); setMore(false); } catch (e) { setError(e); }
  }

  return (
    <section aria-labelledby="hist-h">
      <h2 id="hist-h">History</h2>
      <div className="row">
        <button type="button" onClick={() => void load(0)}>Refresh</button>
        <button type="button" className="danger" onClick={() => void clear()} disabled={entries.length === 0}>Clear history</button>
      </div>
      <ErrorBanner error={error} />
      {loaded && entries.length === 0 && <p className="muted">No questions asked yet.</p>}
      <ul className="history">
        {entries.map((e) => (
          <li key={e.entry_id}>
            <details>
              <summary>
                <strong>{e.question}</strong>
                <span className="muted small"> · {formatWhen(e.created_at)} · {e.intent}</span>
                {!e.found && <span className="badge failed">no answer found</span>}
              </summary>
              <AnswerText text={e.answer} onCite={() => undefined} />
              <CitationList citations={e.citations} highlighted={null} />
              {e.caveats.map((c) => <p key={c} className="banner warn">{c}</p>)}
              <button type="button" onClick={() => onAskAgain(e.question)}>Ask again</button>
            </details>
          </li>
        ))}
      </ul>
      {more && <button type="button" onClick={() => void load(entries.length)}>Load more</button>}
    </section>
  );
}
