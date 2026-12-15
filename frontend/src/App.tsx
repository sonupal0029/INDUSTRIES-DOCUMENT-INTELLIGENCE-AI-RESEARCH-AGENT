import { useState } from "react";
import { AskPage } from "./components/AskPage";
import { ComparePage } from "./components/ComparePage";
import { ConnectionBar } from "./components/ConnectionBar";
import { DocumentsPage } from "./components/DocumentsPage";
import { HistoryPage } from "./components/HistoryPage";
import { ReportsPage } from "./components/ReportsPage";
import { useConnection } from "./state/connection";

const TABS = [
  { id: "documents", label: "Documents" }, { id: "ask", label: "Ask" }, { id: "compare", label: "Compare" },
  { id: "reports", label: "Reports" }, { id: "history", label: "History" },
] as const;
type TabId = (typeof TABS)[number]["id"];

export function App() {
  const conn = useConnection();
  const [tab, setTab] = useState<TabId>("documents");
  const [prefill, setPrefill] = useState("");

  return (
    <div className="app">
      <header>
        <h1>Document Intelligence</h1>
        <p className="muted">Upload documents, then ask questions with page-level citations.</p>
      </header>
      <ConnectionBar conn={conn} />
      {conn.client ? (
        <>
          <nav aria-label="Sections" role="tablist">
            {TABS.map((t) => (
              <button key={t.id} role="tab" aria-selected={tab === t.id} className={tab === t.id ? "active" : ""} onClick={() => setTab(t.id)}>{t.label}</button>
            ))}
          </nav>
          {/* All pages stay mounted so an answer or comparison is still there when you come back; hidden ones are just not shown. */}
          <main>
            <div hidden={tab !== "documents"}><DocumentsPage conn={conn} /></div>
            <div hidden={tab !== "ask"}><AskPage conn={conn} initialQuestion={prefill} /></div>
            <div hidden={tab !== "compare"}><ComparePage conn={conn} /></div>
            <div hidden={tab !== "reports"}><ReportsPage conn={conn} active={tab === "reports"} /></div>
            <div hidden={tab !== "history"}><HistoryPage conn={conn} active={tab === "history"} onAskAgain={(q) => { setPrefill(q); setTab("ask"); }} /></div>
          </main>
        </>
      ) : (
        <main className="welcome">
          <h2>Getting started</h2>
          <ol>
            <li>Start the backend (<code>uvicorn app.main:create_app --factory --port 8000</code>).</li>
            <li>Enter the address and one of the keys from the backend's <code>API_KEYS</code> setting, then press Connect.</li>
          </ol>
          <p className="muted">Your key stays in this browser tab only and is sent only to the backend address above.</p>
        </main>
      )}
    </div>
  );
}
