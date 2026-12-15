/** The backend writes citations as [S1], [S2] inside the answer text. We turn them into clickable parts.
 *  Everything stays plain text: React escapes it, and we never use dangerouslySetInnerHTML for model output. */
export type AnswerPart = { type: "text"; text: string } | { type: "cite"; label: string };

export function splitAnswer(answer: string): AnswerPart[] {
  const parts: AnswerPart[] = [];
  const re = /\[(S\d{1,3})\]/g;
  let last = 0;
  for (let m = re.exec(answer); m; m = re.exec(answer)) {
    if (m.index > last) parts.push({ type: "text", text: answer.slice(last, m.index) });
    parts.push({ type: "cite", label: m[1] });
    last = m.index + m[0].length;
  }
  if (last < answer.length) parts.push({ type: "text", text: answer.slice(last) });
  return parts;
}
