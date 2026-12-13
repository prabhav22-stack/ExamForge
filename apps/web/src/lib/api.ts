import type {
  PerformanceFocusResponse,
  PracticeFilters,
  PracticeSession,
  SettingsPayload,
  SubmitSessionResponse,
  VaultItem,
  WorkspaceOverview,
} from "./types";

const API_BASE = "/api/v1";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore non-json errors
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getOverview: () => apiFetch<WorkspaceOverview>("/workspace/overview"),
  getPracticeFilters: () => apiFetch<PracticeFilters>("/practice/filters"),
  startSession: (payload: {
    mode?: string;
    pool?: string;
    subject_id?: string | null;
    unit_id?: string | null;
    exam_cycle?: string | null;
    difficulty?: string | null;
    question_ids?: string[] | null;
    count?: number;
    timed?: boolean;
    duration_minutes?: number | null;
    shuffle_options?: boolean;
  }) =>
    apiFetch<PracticeSession>("/practice/session/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  saveDraft: (payload: Record<string, unknown>) =>
    apiFetch<{ saved: boolean }>("/practice/session/draft", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  clearDraft: () =>
    apiFetch<{ cleared: boolean }>("/practice/session/draft", {
      method: "DELETE",
    }),
  submitSession: (payload: Record<string, unknown>) =>
    apiFetch<SubmitSessionResponse>("/practice/session/submit", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getConnectedConcepts: (questionId: string, topK = 6) =>
    apiFetch<{ edges?: Record<string, unknown>[]; neighbors?: Record<string, unknown>[] }>(
      `/concepts/connected?question_id=${encodeURIComponent(questionId)}&top_k=${topK}`
    ),
  getPerformanceFocus: (params: {
    pool: string;
    level: string;
    subject_id?: string;
    historical?: boolean;
  }) => {
    const qs = new URLSearchParams({
      pool: params.pool,
      level: params.level,
      historical: String(params.historical ?? true),
    });
    if (params.subject_id && params.subject_id !== "ALL") {
      qs.set("subject_id", params.subject_id);
    }
    return apiFetch<PerformanceFocusResponse>(`/performance/focus?${qs.toString()}`);
  },
  getErrorForensics: (subjectId?: string) => {
    const qs = subjectId && subjectId !== "ALL" ? `?subject_id=${encodeURIComponent(subjectId)}` : "";
    return apiFetch<Record<string, unknown>>(`/errors/forensics${qs}`);
  },
  getCaThemes: () => apiFetch<Record<string, unknown>>("/errors/ca-themes"),
  getRevisionVault: (filterKind: "due" | "bookmarked" | "all" = "due", subjectId?: string) => {
    const qs = new URLSearchParams({ filter_kind: filterKind });
    if (subjectId && subjectId !== "ALL") qs.set("subject_id", subjectId);
    return apiFetch<{ items: VaultItem[]; counts: { due: number; bookmarked: number; all: number } }>(
      `/revision/vault?${qs.toString()}`
    );
  },
  upsertVault: (payload: {
    question_id: string;
    bookmarked?: boolean;
    personal_note?: string;
    error_tag?: string;
    mark_mastered?: boolean;
  }) =>
    apiFetch<{ updated: boolean }>("/revision/vault/upsert", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  synthesizeStudy: (payload: { question_ids?: string[]; subject_id?: string; days_window?: number }) =>
    apiFetch<Record<string, unknown>>("/study/synthesize", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  exportApkg: async (deckName: string, cards: unknown[]): Promise<Blob> => {
    const res = await fetch(`${API_BASE}/study/export-apkg`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ deck_name: deckName, cards }),
    });
    if (!res.ok) throw new Error(`Export failed: ${res.status}`);
    return res.blob();
  },
  searchQbFacts: (q: string, subjectId?: string) => {
    const qs = new URLSearchParams({ q });
    if (subjectId && subjectId !== "ALL") qs.set("subject_id", subjectId);
    return apiFetch<{ facts: Record<string, string>[] }>(`/qb/facts?${qs.toString()}`);
  },
  getSyllabusPriorities: (level: "unit" | "subtopic" = "unit", subjectId?: string) => {
    const qs = new URLSearchParams({ level });
    if (subjectId && subjectId !== "ALL") qs.set("subject_id", subjectId);
    return apiFetch<{
      level: string;
      subject: string;
      cycles: string[];
      rows: Record<string, unknown>[];
      summary: Record<string, unknown>[];
    }>(`/syllabus/priorities?${qs.toString()}`);
  },
  getSettings: () => apiFetch<SettingsPayload>("/settings"),
  updateSettings: (payload: Partial<SettingsPayload>) =>
    apiFetch<SettingsPayload>("/settings", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  syncLedger: () => apiFetch<{ status: string; save_status: string }>("/settings/sync", { method: "POST" }),
};
