import { ApiError } from "../api/client";

export function describeError(e: unknown): string {
  if (e instanceof ApiError) {
    const hint = e.status === 401 ? " Check the API key." : e.status === 429 ? " You are sending requests too quickly; wait a moment." : "";
    return `${e.message}${hint}`;
  }
  return e instanceof Error ? e.message : String(e);
}

export function ErrorBanner({ error }: { error: unknown }) {
  if (!error) return null;
  const id = error instanceof ApiError ? error.requestId : undefined;
  return (
    <div className="banner error" role="alert">
      {describeError(error)}
      {id && <span className="muted"> (request id {id})</span>}
    </div>
  );
}
