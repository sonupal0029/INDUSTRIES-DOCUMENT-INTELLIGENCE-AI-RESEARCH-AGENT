import type { DocumentOut } from "../api/types";

/** Checkboxes for choosing which documents a question or report covers. Only indexed documents can be searched. */
export function DocScope({ docs, selected, onChange, max, legend }: {
  docs: DocumentOut[]; selected: string[]; onChange: (ids: string[]) => void; max?: number; legend: string;
}) {
  const usable = docs.filter((d) => d.status === "indexed");
  if (usable.length === 0) return <p className="muted">No indexed documents yet. Upload some on the Documents tab.</p>;
  const toggle = (id: string) => {
    if (selected.includes(id)) onChange(selected.filter((x) => x !== id));
    else if (!max || selected.length < max) onChange([...selected, id]);
  };
  return (
    <fieldset className="scope">
      <legend>{legend}</legend>
      {usable.map((d) => (
        <label key={d.document_id} className="check">
          <input type="checkbox" checked={selected.includes(d.document_id)} onChange={() => toggle(d.document_id)}
            disabled={!selected.includes(d.document_id) && !!max && selected.length >= max} />
          {d.filename}
        </label>
      ))}
    </fieldset>
  );
}
