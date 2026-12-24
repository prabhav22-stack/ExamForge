import type {
  AgenticActionProposal,
  AgenticActionResult,
  AssessmentReport,
  GuideRequestPayload,
  GuideResponse,
  GuideStreamEvent,
  PerformanceFocusResponse,
  PracticeFilters,
  PracticeSession,
  QuestionCard,
  SavedFlashcard,
  ScheduledRetest,
  SettingsPayload,
  SubmitSessionResponse,
  TeachBackState,
  TestBlueprint,
  TutorBankSource,
  TutorLanguage,
  TutorMode,
  VaultItem,
  WorkspaceOverview,
} from "./types";

const API_BASE = "/api/v1";

// The practice catalogue is independent of personal writes.
const CATALOGUE = "/practice/filters";
const READ_TTL_MS = 25_000;
const MAX_READS = 48;
let revision = 0;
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
    const parsed = JSON.parse(raw) as { ts: number; data?: T };
    const age = Date.now() - parsed?.ts;
    if (!(age >= 0 && age < (path === CATALOGUE ? 3_600_000 : 300_000))) return null;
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

function invalidatePersonalReads(): void {
  revision++;
  for (const path of reads.keys()) if (path !== CATALOGUE) reads.delete(path);
  for (const path of readCache.keys()) if (path !== CATALOGUE) readCache.delete(path);
  if (typeof window === "undefined") return;
  try {
    for (const [path, key] of Object.entries(PERSIST_KEYS)) {
      if (path !== CATALOGUE) window.localStorage.removeItem(key);
    }
  } catch {
    // ignore
  }
}

function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  if (init?.method && init.method !== "GET") {
    invalidatePersonalReads();
    return request<T>(path, init).finally(invalidatePersonalReads);
  }
  const cacheable = !NO_CACHE_PREFIXES.some((p) => path.startsWith(p));
  if (cacheable) {
    const hit = readCache.get(path);
    if (hit && Date.now() - hit.ts < READ_TTL_MS) {
      return Promise.resolve(hit.data as T);
    }
  }
  const canDedup = !init?.signal;
  const existing = canDedup ? reads.get(path) : undefined;
  if (existing) return existing as Promise<T>;
  const startedAt = revision;
  const pending = request<T>(path, init)
    .then((data) => {
      // A response from before a grade/save must never replace the new overview.
      if (cacheable && (path === CATALOGUE || startedAt === revision)) {
        readCache.delete(path);
        if (readCache.size >= MAX_READS) readCache.delete(readCache.keys().next().value!);
        readCache.set(path, { ts: Date.now(), data });
        writePersist(path, data);
      }
      return data;
    })
    .finally(() => {
      if (canDedup && reads.get(path) === pending) reads.delete(path);
    });
  if (canDedup) reads.set(path, pending);
  return pending;
}

async function parseErrorDetail(res: Response): Promise<string> {
  let detail = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    if (Array.isArray(body?.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join(". ");
    else if (body?.detail) detail = String(body.detail);
  } catch {
    // ignore non-JSON error payloads
  }
  return detail;
}

function withTimeoutAndAbort(timeoutMs: number, externalSignal?: AbortSignal): {
  signal: AbortSignal;
  cleanup: () => void;
} {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    const err = new Error("Request timed out");
    err.name = "TimeoutError";
    controller.abort(err);
  }, timeoutMs);

  const onExternalAbort = () => {
    clearTimeout(timer);
    controller.abort(externalSignal?.reason);
  };

  if (externalSignal) {
    if (externalSignal.aborted) {
      onExternalAbort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    cleanup: () => {
      clearTimeout(timer);
      if (externalSignal && !timedOut) {
        externalSignal.removeEventListener("abort", onExternalAbort);
      }
    },
  };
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
    const detail = await parseErrorDetail(res);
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
    plan_day?: number;
    plan_slot?: number;
    keep_session_id?: string;
    mode?: string;
    pool?: string;
    subject_id?: string | null;
    subjects?: string[] | null;
    branches?: string[] | null;
    unit_id?: string | null;
    units?: string[] | null;
    subtopic_id?: string | null;
    subtopics?: string[] | null;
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
  resumeSession: async (id?:string) => {
    const session=await apiFetch<PracticeSession>("/practice/session/resume"+(id?"?session_id="+encodeURIComponent(id):""));
    try { return await (await import("./memory")).restore(session); }
    catch { return session; }
  },
  saveDraft: (payload: Record<string, unknown>) =>
    apiFetch<{ saved: boolean }>("/practice/session/draft", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  clearDraft: (id?:string) =>
    apiFetch<{ cleared: boolean }>("/practice/session/draft"+(id?"?session_id="+encodeURIComponent(id):""), {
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
  getRevisionVault: (
    filterKind: "due" | "bookmarked" | "notes" | "all" = "due",
    subjectId?: string,
    limit = 100,
    offset = 0,
  ) => {
    const qs = new URLSearchParams({
      filter_kind: filterKind,
      limit: String(limit),
      offset: String(offset),
    });
    if (subjectId && subjectId !== "ALL") qs.set("subject_id", subjectId);
    return apiFetch<{
      items: VaultItem[];
      total_filtered?: number;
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
  getRetests: (status?: string) => {
    const qs = status ? `?status=${encodeURIComponent(status)}` : "";
    return apiFetch<{ items: ScheduledRetest[] }>(`/revision/retests${qs}`);
  },
  upsertRetest: (payload: Partial<ScheduledRetest>) =>
    apiFetch<{ retest: ScheduledRetest; items: ScheduledRetest[] }>("/revision/retests", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteRetest: (retestId: string) =>
    apiFetch<{ deleted: boolean }>(`/revision/retests/${encodeURIComponent(retestId)}`, {
      method: "DELETE",
    }),
  getSavedFlashcards: (unitId?: string) => {
    const qs = unitId ? `?unit_id=${encodeURIComponent(unitId)}` : "";
    return apiFetch<{ items: SavedFlashcard[] }>(`/revision/flashcards${qs}`);
  },
  saveFlashcards: (cards: SavedFlashcard[]) =>
    apiFetch<{ saved: number; items: SavedFlashcard[] }>("/revision/flashcards", {
      method: "POST",
      body: JSON.stringify({ cards }),
    }),
  deleteSavedFlashcard: (cardId: string) =>
    apiFetch<{ deleted: boolean }>(`/revision/flashcards/${encodeURIComponent(cardId)}`, {
      method: "DELETE",
    }),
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
    if (!res.ok) throw new Error(await parseErrorDetail(res));
    return res.blob();
  },
  searchQbFacts: (q: string, subjectId?: string, page = 0, signal?: AbortSignal) => {
    const qs = new URLSearchParams({ q, page: String(page), limit: "20" });
    if (subjectId && subjectId !== "All") qs.set("subject_id", subjectId);
    return apiFetch<{ facts: Record<string, string>[]; total: number; pages: number }>(`/qb/facts?${qs.toString()}`, { signal });
  },
  getReadiness: (accuracy: number, signal: AbortSignal) =>
    apiFetch<import("@/app/syllabus/Readiness").ReadinessReport>("/syllabus/readiness?accuracy="+accuracy, {signal}),
  getScorePlan: (hours: number, correct: number, skips: number, includeMocks: boolean, signal: AbortSignal) => {
    const qs = new URLSearchParams({ hours: String(hours), correct: String(correct), skips: String(skips), include_mocks: String(includeMocks) });
    return apiFetch<import("@/app/syllabus/ScorePlan").ScoreReport>("/syllabus/score-plan?" + qs, {signal});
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
  assessmentScopes: (source: string, signal?: AbortSignal) =>
    apiFetch<string[]>("/ai/scopes?source=" + encodeURIComponent(source), signal ? { signal } : undefined),
  assessment: (sessionId: string, signal?: AbortSignal) =>
    apiFetch<AssessmentReport>("/ai/assessment?session_id=" + encodeURIComponent(sessionId), signal ? { signal } : undefined),
  guide: async (
    question: string,
    context: string,
    mode: TutorMode | string,
    source: TutorBankSource | string,
    options?: {
      signal?: AbortSignal;
      language?: TutorLanguage;
      teach_back_state?: TeachBackState;
      session_id?: string;
      question_id?: string;
    }
  ): Promise<GuideResponse> => {
    const { signal, cleanup } = withTimeoutAndAbort(90_000, options?.signal);
    try {
      return await apiFetch<GuideResponse>("/ai/guide", {
        method: "POST",
        signal,
        body: JSON.stringify({
          question,
          context,
          mode,
          source,
          ...(options?.language ? { language: options.language } : {}),
          ...(options?.teach_back_state ? { teach_back_state: options.teach_back_state } : {}),
          ...(options?.session_id ? { session_id: options.session_id } : {}),
          ...(options?.question_id ? { question_id: options.question_id } : {}),
        }),
      });
    } finally {
      cleanup();
    }
  },
  guideStream: async (
    req: GuideRequestPayload,
    onEvent: (event: GuideStreamEvent) => void,
    externalSignal?: AbortSignal
  ): Promise<GuideResponse> => {
    const fallback = async (): Promise<GuideResponse> => {
      const res = await api.guide(req.question, req.context, req.mode, req.source, {
        signal: externalSignal,
        language: req.language,
        teach_back_state: req.teach_back_state,
        session_id: req.session_id,
        question_id: req.question_id,
      });
      onEvent({ type: "done", data: res });
      return res;
    };

    const { signal, cleanup } = withTimeoutAndAbort(90_000, externalSignal);
    try {
      const res = await fetch(`${API_BASE}/ai/guide/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        cache: "no-store",
        signal,
        body: JSON.stringify(req),
      });

      if (!res.ok) {
        if (res.status === 404 || res.status === 405 || res.status === 501) {
          cleanup();
          return await fallback();
        }
        throw new Error(await parseErrorDetail(res));
      }

      if (!res.body) {
        cleanup();
        return await fallback();
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let doneResponse: GuideResponse | null = null;
      let streamedText = "";

      const processBlock = (rawBlock: string) => {
        const lines = rawBlock.split("\n");
        let eventName = "message";
        const dataLines: string[] = [];
        for (const line of lines) {
          if (!line || line.startsWith(":")) continue;
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trimStart());
          }
        }
        if (!dataLines.length) return;
        const rawData = dataLines.join("\n");
        let parsed: unknown = rawData;
        try {
          parsed = JSON.parse(rawData);
        } catch {
          // treat as raw text if non-JSON
        }

        const evtType = eventName as GuideStreamEvent["type"];
        if (evtType === "token" && typeof parsed === "object" && parsed !== null && "text" in parsed) {
          streamedText += String((parsed as { text: string }).text || "");
        }
        if (evtType === "error") {
          const msg =
            typeof parsed === "object" && parsed !== null && "message" in parsed
              ? String((parsed as { message: string }).message)
              : "Study Tutor failed while streaming.";
          const errEvt = { type: "error", data: { message: msg } } as GuideStreamEvent;
          onEvent(errEvt);
          throw new Error(msg);
        }
        if (evtType === "done" && typeof parsed === "object" && parsed !== null) {
          doneResponse = parsed as GuideResponse;
        }
        onEvent({ type: evtType, data: parsed } as GuideStreamEvent);
      };

      while (true) {
        const { done, value } = await reader.read();
        if (value) {
          buffer += decoder.decode(value, { stream: true }).replaceAll("\r\n", "\n");
          let splitIdx = buffer.indexOf("\n\n");
          while (splitIdx !== -1) {
            const block = buffer.slice(0, splitIdx).trim();
            buffer = buffer.slice(splitIdx + 2);
            if (block) processBlock(block);
            splitIdx = buffer.indexOf("\n\n");
          }
        }
        if (done) break;
      }

      if (buffer.trim()) {
        processBlock(buffer.trim());
      }

      if (doneResponse) return doneResponse;
      if (!streamedText) {
        cleanup();
        return await fallback();
      }
      return {
        answer: streamedText,
        kind: "answer",
        items: [],
      };
    } finally {
      cleanup();
    }
  },
  rebuildTestBlueprint: (blueprint: TestBlueprint, signal?: AbortSignal) =>
    apiFetch<TestBlueprint>("/ai/test-blueprint/rebuild", {
      method: "POST",
      ...(signal ? { signal } : {}),
      body: JSON.stringify(blueprint),
    }),
  executeTutorAction: (action: AgenticActionProposal, signal?: AbortSignal) =>
    apiFetch<AgenticActionResult>("/ai/actions/execute", {
      method: "POST",
      ...(signal ? { signal } : {}),
      body: JSON.stringify(action),
    }),
  aiAskLedger: async (
    question: string,
    chatHistory: { role: string; content: string }[],
    options?: { signal?: AbortSignal }
  ): Promise<{ answer: string }> => {
    const { signal, cleanup } = withTimeoutAndAbort(90_000, options?.signal);
    try {
      return await apiFetch<{ answer: string }>("/ai/ask-ledger", {
        method: "POST",
        signal,
        body: JSON.stringify({ question, chat_history: chatHistory }),
      });
    } finally {
      cleanup();
    }
  },
};
