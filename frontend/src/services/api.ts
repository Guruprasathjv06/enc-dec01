import type {
  AppSettings,
  AttentionResponse,
  DecodingMethod,
  EvaluationResponse,
  HealthResponse,
  HistoryItem,
  LanguagesResponse,
  ModelInfoResponse,
  TransliterateResponse,
} from "../types/api";

const isLocalHost =
  typeof window !== "undefined" &&
  (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost");

const API_BASE =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") ||
  (isLocalHost ? "http://127.0.0.1:8000" : "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const payload = await res.json();
      if (typeof payload?.detail === "string") {
        detail = payload.detail;
      } else if (Array.isArray(payload?.detail)) {
        detail = payload.detail.map((d: { msg?: string }) => d.msg).join(", ");
      }
    } catch {
      // ignore non-json body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => request<HealthResponse>("/api/health"),
  getLanguages: () => request<LanguagesResponse>("/api/languages"),
  getModelInfo: () => request<ModelInfoResponse>("/api/model-info"),
  getEvaluation: () => request<EvaluationResponse>("/api/evaluation"),
  transliterate: (payload: {
    text: string;
    target_language: string;
    decoding: DecodingMethod;
    beam_width: number;
    save_history?: boolean;
  }) =>
    request<TransliterateResponse>("/api/transliterate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  inspectAttention: (payload: {
    text: string;
    target_language: string;
    decoding: DecodingMethod;
    beam_width: number;
  }) =>
    request<AttentionResponse>("/api/attention", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getHistory: (limit = 50) => request<HistoryItem[]>(`/api/history?limit=${limit}`),
  clearHistory: () =>
    request<{ deleted: number }>("/api/history", { method: "DELETE" }),
  getSettings: () => request<AppSettings>("/api/settings"),
  updateSettings: (payload: AppSettings) =>
    request<AppSettings>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
};
