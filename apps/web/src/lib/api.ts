import type { Assessment } from "@/components/TutorAssessment";
import type {
  PerformanceFocusResponse,
  PracticeFilters,
  PracticeSession,
  QuestionCard,
  SettingsPayload,
  SubmitSessionResponse,
  VaultItem,
  WorkspaceOverview,
} from "./types";

const API_BASE = "/api/v1";

// Share in-flight reads and cache short-lived GETs within this tab; any write invalidates.
const READ_TTL_MS = 25_000;
const NO_CACHE_PREFIXES = ["/practice/session/resume", "/practice/search"];
const PERSIST_KEYS: Record<string, string> = {
  "/workspace/overview": "examforge.swr.overview",
  "/practice/filters": "examforge.swr.filters",
};
const reads = new Map<string, Promise<unknown>>();
const readCache = new Map<string, { ts: number; data: unknown }>();

function readPersist<T>(path: string): T | null {
  if (typeof window === "undefined") return null;
  const key = PERSIST_KEYS[path];
  if (!key) return null;
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { data?: T };
    return parsed?.data ?? null;
  } catch {
    return null;
  }
}

function writePersist(path: string, data: unknown): void {
  if (typeof window === "undefined") return;
  const key = PERSIST_KEYS[path];
  if (!key) return;
  try {
    window.localStorage.setItem(key, JSON.stringify({ ts: Date.now(), data }));
  } catch {
    // ignore quota errors
  }
}

function clearPersist(): void {
  if (typeof window === "undefined") return;
  try {
    for (const key of Object.values(PERSIST_KEYS)) {
      window.localStorage.removeItem(key);
    }
  } catch {
    // ignore
  }
}

function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  if (init?.method && init.method !== "GET") {
    reads.clear();
    readCache.clear();
    clearPersist();
    return request<T>(path, init).finally(() => {
      reads.clear();
      readCache.clear();
      clearPersist();
    });
  }
  const cacheable = !NO_CACHE_PREFIXES.some((p) => path.startsWith(p));
  if (cacheable) {
    const hit = readCache.get(path);
    if (hit && Date.now() - hit.ts < READ_TTL_MS) {
      return Promise.resolve(hit.data as T);
    }
  }
  const existing = reads.get(path);
  if (existing) return existing as Promise<T>;
  const pending = request<T>(path, init)
    .then((data) => {
      if (cacheable) {
        readCache.set(path, { ts: Date.now(), data });
        writePersist(path, data);
      }
      return data;
    })
    .finally(() => {
      if (reads.get(path) === pending) reads.delete(path);
    });
  reads.set(path, pending);
  return pending;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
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
      if (Array.isArray(body?.detail)) detail = body.detail.map((d: {msg: string}) => d.msg).join(". ");
      else if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore
    }
    throw Object.assign(new Error(detail), { savedId: res.headers.get("X-Saved-Session") });
  }
  return res.json() as Promise<T>;
}

export const api = {
  reflect: (data: Record<string,string>) => apiFetch("/review/reflection", {method:"POST",body:JSON.stringify(data)}),
  debrief: (id:string) => apiFetch<Record<string,string>>("/ai/debrief?session_id="+encodeURIComponent(id),{method:"POST"}),
  getCachedOverview: () => readPersist<WorkspaceOverview>("/workspace/overview"),
  getOverview: () => apiFetch<WorkspaceOverview>("/workspace/overview"),
  getCachedPracticeFilters: () => readPersist<PracticeFilters>("/practice/filters"),
  getPracticeFilters: () => apiFetch<PracticeFilters>("/practice/filters"),
  prefetchPracticeFilters: () => {
    apiFetch<PracticeFilters>("/practice/filters").catch(() => {});
  },
  searchQuestions: (q: string, source = "PYQs and QB") =>
    apiFetch<{ total_matches: number; results: QuestionCard[] }>(
      `/practice/search?q=${encodeURIComponent(q)}&source=${encodeURIComponent(source)}`
    ),
  startSession: (payload: {
    keep_session_id?: string;
    mode?: string;
    pool?: string;
    subject_id?: string | null;
    subjects?: string[] | null;
    branches?: string[] | null;
    unit_id?: string | null;
    units?: string[] | null;
    exam_cycle?: string | null;
    ca_scope?: string | null;
    difficulty?: string | null;
    question_ids?: string[] | null;
    count?: number;
    timed?: boolean;
    duration_minutes?: number | null;
    shuffle_options?: boolean | null;
    unseen_first?: boolean | null;
    enforce_blank_penalty?: boolean | null;
    feedback?: boolean | null;
    watchlist_only?: boolean;
  }) =>
    apiFetch<PracticeSession>("/practice/session/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  resumeSession: () => apiFetch<PracticeSession>("/practice/session/resume"),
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
    apiFetch<{
      direct_connected_pyqs?: Record<string, unknown>[];
      possible_adjacent_angles?: Record<string, unknown>[];
    }>(`/concepts/connected?question_id=${encodeURIComponent(questionId)}&top_k=${topK}`),
  getPerformanceFocus: (params: {
    pool: string;
    level: string;
    subject_id?: string;
    branch_id?: string;
    historical?: boolean;
  }) => {
    const qs = new URLSearchParams({
      pool: params.pool,
      level: params.level,
      historical: String(params.historical ?? true),
    });
    if (params.subject_id && params.subject_id !== "ALL") qs.set("subject_id", params.subject_id);
    if (params.branch_id && params.branch_id !== "All branches") qs.set("branch_id", params.branch_id);
    return apiFetch<PerformanceFocusResponse>(`/performance/focus?${qs.toString()}`);
  },
  getPerformanceTrends: () => apiFetch<Record<string, unknown>>("/performance/trends"),
  getErrorForensics: (daysWindow?: number | null, subjectId?: string) => {
    const qs = new URLSearchParams();
    if (daysWindow) qs.set("days_window", String(daysWindow));
    if (subjectId && subjectId !== "ALL") qs.set("subject_id", subjectId);
    const qStr = qs.toString();
    return apiFetch<Record<string, unknown>>(`/errors/forensics${qStr ? `?${qStr}` : ""}`);
  },
  getErrorFocusRecommendations: (subjectId?: string) => {
    const qs = subjectId && subjectId !== "ALL" ? `?subject_id=${encodeURIComponent(subjectId)}` : "";
    return apiFetch<Record<string, unknown>>(`/errors/focus-recommendations${qs}`);
  },
  getCaThemes: () => apiFetch<Record<string, unknown>>("/errors/ca-themes"),
  getRevisionVault: (filterKind: "due" | "bookmarked" | "notes" | "all" = "due", subjectId?: string) => {
    const qs = new URLSearchParams({ filter_kind: filterKind });
    if (subjectId && subjectId !== "ALL") qs.set("subject_id", subjectId);
    return apiFetch<{
      items: VaultItem[];
      counts: {
        due: number;
        overdue: number;
        unresolved: number;
        bookmarked: number;
        mastered: number;
        repeated: number;
        all: number;
      };
    }>(`/revision/vault?${qs.toString()}`);
  },
  upsertVault: (payload: {
    question_id: string;
    bookmarked?: boolean;
    personal_note?: string;
    error_tag?: string;
    ca_update_note?: string;
    is_ca_update_hook?: boolean;
    mark_mastered?: boolean;
  }) =>
    apiFetch<{ updated: boolean }>("/revision/vault/upsert", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  synthesizeStudy: (payload: { scope?: string; question_ids?: string[]; subject_id?: string; days_window?: number }) =>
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
  searchQbFacts: (q: string, subjectId?: string, page = 0) => {
    const qs = new URLSearchParams({ q, page: String(page), limit: "20" });
    if (subjectId && subjectId !== "All") qs.set("subject_id", subjectId);
    return apiFetch<{ facts: Record<string, string>[]; total: number; pages: number }>(`/qb/facts?${qs.toString()}`);
  },
  getSyllabusPriorities: (level: "unit" | "subtopic" = "unit", subjectId?: string, budget?: number) => {
    const qs = new URLSearchParams({ level });
    if (subjectId && subjectId !== "ALL") qs.set("subject_id", subjectId);
    if (budget) qs.set("budget", String(budget));
    return apiFetch<Record<string, unknown>>(`/syllabus/priorities?${qs.toString()}`);
  },
  getSettings: () => apiFetch<SettingsPayload>("/settings"),
  updateSettings: (payload: Partial<SettingsPayload>) =>
    apiFetch<SettingsPayload>("/settings", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  syncLedger: () => apiFetch<{ status: string; save_status: string; last_sync_at: string }>("/settings/sync", { method: "POST" }),
  clearAiCache: () => apiFetch<{ cleared: boolean }>("/settings/clear-ai-cache", { method: "POST" }),
  aiExecutiveBrief: (regenerate = false) =>
    apiFetch<Record<string, unknown>>(`/ai/executive-brief?regenerate=${regenerate}`, { method: "POST" }),
  aiMistakeAutopsy: (regenerate = false) =>
    apiFetch<Record<string, unknown>>(`/ai/mistake-autopsy?regenerate=${regenerate}`, { method: "POST" }),
  aiTrapTwins: (questionId: string, userWrongPick = "") =>
    apiFetch<Record<string, unknown>>("/ai/trap-twins", {
      method: "POST",
      body: JSON.stringify({ question_id: questionId, user_wrong_pick: userWrongPick }),
    }),
  aiCaUpdate: (questionId: string) =>
    apiFetch<Record<string, unknown>>("/ai/ca-update", {
      method: "POST",
      body: JSON.stringify({ question_id: questionId }),
    }),
  assessmentScopes: (source: string) => apiFetch<string[]>("/ai/scopes?source="+encodeURIComponent(source)),
  assessment: (sessionId:string) => apiFetch<Assessment>("/ai/assessment?session_id="+encodeURIComponent(sessionId)),
  guide: (question: string, context: string, mode: string, source: string) =>
    apiFetch<{
      assessment?: Assessment;
      diagnostic?: boolean;
      start_now?: boolean;
      answer: string;
      kind: string;
      limit?: number;
      items: {id:string; source:string; stem:string; unit:string}[];
      cards?: {front:string; back:string}[];
      sources?: {title:string; url:string}[];
    }>(
      "/ai/guide", {method:"POST", signal: AbortSignal.timeout(90000), body:JSON.stringify({question, context, mode, source})}
    ),
  aiAskLedger: (question: string, chatHistory: { role: string; content: string }[]) =>
    apiFetch<{ answer: string }>("/ai/ask-ledger", {
      method: "POST",
      signal: AbortSignal.timeout(90000),
      body: JSON.stringify({ question, chat_history: chatHistory }),
    }),
};
