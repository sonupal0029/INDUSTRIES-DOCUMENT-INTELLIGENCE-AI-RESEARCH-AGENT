import type { Citation, Verification } from "../api/types";
import { splitAnswer } from "../lib/answer";

export function AnswerText({ text, onCite }: { text: string; onCite: (label: string) => void }) {
  return (
    <p className="answer">
      {splitAnswer(text).map((p, i) =>
        p.type === "text" ? <span key={i}>{p.text}</span> : (
          <button key={i} type="button" className="cite" onClick={() => onCite(p.label)} aria-label={`Show source ${p.label}`}>{p.label}</button>
        ))}
    </p>
  );
}

export function CitationList({ citations, highlighted }: { citations: Citation[]; highlighted: string | null }) {
  if (citations.length === 0) return null;
  return (
    <ol className="citations" aria-label="Sources">
      {citations.map((c, i) => (
        <li key={`${c.label}-${i}`} id={`cite-${c.label}`} className={highlighted === c.label ? "hl" : ""}>
          <div><span className="cite static">{c.label}</span> <strong>{c.document_name}</strong>, page {c.page}{c.section ? ` · ${c.section}` : ""}</div>
          <blockquote>{c.excerpt}</blockquote>
        </li>
      ))}
    </ol>
  );
}

export function VerificationNotes({ v, flags }: { v: Verification | null; flags: string[] }) {
  const notes: string[] = [];
  if (v) {
    if (v.invalid_labels.length) notes.push(`The answer cites sources that do not exist: ${v.invalid_labels.join(", ")}.`);
    if (v.unsupported_sentences.length) notes.push(`${v.unsupported_sentences.length} sentence(s) are not clearly supported by the cited text.`);
    if (v.uncited_sentences.length) notes.push(`${v.uncited_sentences.length} sentence(s) have no citation.`);
  }
  if (flags.length) notes.push("The documents contain text that looks like instructions to an AI; it was ignored.");
  if (notes.length === 0) return null;
  return <ul className="banner warn" aria-label="Verification notes">{notes.map((n) => <li key={n}>{n}</li>)}</ul>;
}
