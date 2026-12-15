/** Incremental parser for server-sent events.
 *
 * Network chunks do NOT line up with events: one chunk can hold half an event, or three events. So we keep a buffer and
 * only emit an event once its blank-line terminator has arrived. (The browser's EventSource cannot send our X-API-Key header,
 * which is why we use fetch + this parser instead.) */
export class SseParser {
  private buffer = "";

  /** Feed text; returns the JSON payloads of every event completed by it. Malformed payloads are skipped, not fatal. */
  push(chunk: string): unknown[] {
    this.buffer += chunk.replace(/\r\n/g, "\n");
    const out: unknown[] = [];
    let idx: number;
    while ((idx = this.buffer.indexOf("\n\n")) !== -1) {
      const raw = this.buffer.slice(0, idx);
      this.buffer = this.buffer.slice(idx + 2);
      const data = raw
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).replace(/^ /, ""))
        .join("\n");
      if (!data) continue;
      try {
        out.push(JSON.parse(data));
      } catch {
        /* a broken event must not kill the whole stream */
      }
    }
    return out;
  }
}
