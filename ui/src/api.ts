const API_BASE: string =
  (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://localhost:8000";

const KEY_STORAGE = "ghostwire_api_key";

export const DEFAULT_API_KEY: string =
  (import.meta.env.VITE_API_KEY as string | undefined) ?? "gw_admin_demo_key";

export function getApiKey(): string {
  return localStorage.getItem(KEY_STORAGE) ?? DEFAULT_API_KEY;
}

export function setApiKey(key: string): void {
  localStorage.setItem(KEY_STORAGE, key);
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export interface ApiOptions {
  method?: string;
  body?: unknown;
  idempotencyKey?: string;
}

export async function api<T>(path: string, options: ApiOptions = {}): Promise<T> {
  const headers: Record<string, string> = { "X-API-Key": getApiKey() };
  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (options.idempotencyKey) {
    headers["Idempotency-Key"] = options.idempotencyKey;
  }
  const response = await fetch(`${API_BASE}${path}`, {
    method: options.method ?? "GET",
    headers,
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const parsed: unknown = await response.json();
      if (parsed && typeof parsed === "object" && "detail" in parsed) {
        const raw = (parsed as { detail: unknown }).detail;
        detail = typeof raw === "string" ? raw : JSON.stringify(raw);
      }
    } catch {
      // keep statusText
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return `${error.status}: ${error.message}`;
  if (error instanceof Error) return error.message;
  return String(error);
}
