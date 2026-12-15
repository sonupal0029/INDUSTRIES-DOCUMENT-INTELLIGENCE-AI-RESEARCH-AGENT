import { useCallback, useMemo, useState } from "react";
import { ApiClient } from "../api/client";
import type { DocumentOut, StatusOut } from "../api/types";

export const DEFAULT_BASE_URL: string = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
const KEY = "edi.apiKey";
const BASE = "edi.baseUrl";

/** sessionStorage, not localStorage: the key disappears when the tab closes. It can still be read by any script running on this page,
 *  which is why the page never renders model output as HTML (see lib/answer.ts). The key is never part of the built bundle. */
function readRaw(name: string): string | null {
  try { return sessionStorage.getItem(name); } catch { return null; }
}
function read(name: string): string {
  return readRaw(name) ?? "";
}
function write(name: string, value: string | null): void {
  try { value === null ? sessionStorage.removeItem(name) : sessionStorage.setItem(name, value); } catch { /* storage blocked: stay connected for this page view only */ }
}

export interface Connection {
  baseUrl: string;
  client: ApiClient | null;
  status: StatusOut | null;
  documents: DocumentOut[];
  connect(baseUrl: string, apiKey: string): Promise<void>;
  disconnect(): void;
  refreshDocuments(): Promise<void>;
  savedKey: string;
}

export function useConnection(clientFactory: (base: string, key: string) => ApiClient = (b, k) => new ApiClient(b, k)): Connection {
  const [baseUrl, setBaseUrl] = useState(readRaw(BASE) ?? DEFAULT_BASE_URL)      // "" is a real choice: the same site that served this page (the Docker setup);
  const [client, setClient] = useState<ApiClient | null>(null);
  const [status, setStatus] = useState<StatusOut | null>(null);
  const [documents, setDocuments] = useState<DocumentOut[]>([]);

  const refreshDocuments = useCallback(async () => {
    if (!client) return;
    const [docs, st] = await Promise.all([client.listDocuments(), client.status()]);
    setDocuments(docs);
    setStatus(st);
  }, [client]);

  const connect = useCallback(async (base: string, apiKey: string) => {
    const c = clientFactory(base, apiKey.trim());
    const st = await c.status();                                 // throws ApiError for a wrong key / unreachable server: nothing is stored then
    setClient(c); setStatus(st); setBaseUrl(base);
    write(KEY, apiKey.trim()); write(BASE, base);
    setDocuments(await c.listDocuments());
  }, [clientFactory]);

  const disconnect = useCallback(() => {
    setClient(null); setStatus(null); setDocuments([]);
    write(KEY, null);
  }, []);

  return useMemo(() => ({ baseUrl, client, status, documents, connect, disconnect, refreshDocuments, savedKey: read(KEY) }),
    [baseUrl, client, status, documents, connect, disconnect, refreshDocuments]);
}
