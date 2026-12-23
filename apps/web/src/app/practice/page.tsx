"use client";

import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import { Search, BookOpen, Clock3, FileCheck2, Timer, Library, Newspaper, ChevronDown } from "lucide-react";
import { clockLabel, countMatches, wholeNumber } from "@/lib/practicePlan";
import { api } from "@/lib/api";
import type { PracticeFilters, PracticeSession, QuestionCard } from "@/lib/types";
import { Routine } from "@/components/Routine";
import { ExamRunner } from "@/components/ExamRunner";

type PracticeModeTab = "Learn" | "Timed" | "Mock" | "Mini Mock (QB)" | "QB Practice" | "Current affairs";

const languages = ["English", "Hindi", "Both"] as const;
type Language = typeof languages[number];

const modes = {
  Learn: [BookOpen, "Past papers, optional feedback"],
  Timed: [Clock3, "Timed set, review at the end"],
  Mock: [FileCheck2, "Full exam or past paper"],
  "Mini Mock (QB)": [Timer, "50 timed bank questions"],
  "QB Practice": [Library, "Choose topic and difficulty"],
  "Current affairs": [Newspaper, "Recent events and updates"],
} as const;

function PracticeStudioInner() {
  const searchParams = useSearchParams();
  const drillParam = searchParams.get("drill");
  const quickParam = searchParams.get("quick");

  const initialQuery = searchParams.get("q")?.trim() || "";
  const [tab, setTab] = useState<PracticeModeTab>(
    quickParam === "Mock tests" || quickParam === "Past papers" ? "Mock" : "Learn");
  const [filters, setFilters] = useState<PracticeFilters | null>(null);
  const [language, setLanguage] = useState<Language>("English");
  const [unitSearch,setUnitSearch] = useState("");
  const [selectedSubjects, setSelectedSubjects] = useState<string[]>([]);
  const [selectedBranches, setSelectedBranches] = useState<string[]>([]);
  const [selectedUnits, setSelectedUnits] = useState<string[]>([]);
  const [examCycle, setExamCycle] = useState("ALL");
  const [paper, setMockChoice] = useState("");
  const mockChoice = paper || (quickParam === "Mock tests" ? "Reconstructed" : filters?.mock_cycles[0]?.cycle || "Reconstructed");
  const [difficulty, setDifficulty] = useState("All");
  const [caScope, setCaScope] = useState<"72nd Updated" | "Bihar CA">("72nd Updated");
  const [caUnits, setCaUnits] = useState<string[]>([]);
  const [countInput, setCountInput] = useState("20");
  const [minutes, setMinutes] = useState("");
  const count = wholeNumber(countInput, 150);
  const customMinutes = wholeNumber(minutes, 180);
  const timerValid = minutes === "" || customMinutes > 0;
  const seconds = customMinutes ? customMinutes * 60 : Math.max(600, count * 48);
  const edited = useRef(false);
  const defaults = useRef({ unseen: true, penalty: false, subjects: [] as string[] });
  const [watchlistOnly, setWatchlistOnly] = useState(false);
  const [unseenFirst, setUnseenFirst] = useState(true);
  const [blankPenalty, setBlankPenalty] = useState(false);
  const [instantFeedback, setInstantFeedback] = useState(true);
  const [session, setSession] = useState<PracticeSession | null>(null);
  const [loading, setLoading] = useState(Boolean(drillParam?.split(",").some(id => id.trim())));
  const [error, setError] = useState("");
  const [paused, setPaused] = useState(false);
  const resumeButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (paused && !session && !loading) resumeButton.current?.focus();
  }, [paused, session, loading]);

  const handleStartError = useCallback((e: unknown) => {
    if (e instanceof Error && "savedId" in e && e.savedId) {
      setPaused(true);
    } else {
      setError(e instanceof Error ? e.message : "Failed to start session");
    }
  }, [setPaused, setError]);

  async function resume() {
    setLoading(true);
    setError("");
    try {
      setSession(await api.resumeSession());
      setPaused(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not resume this session.");
    } finally {
      setLoading(false);
    }
  }

  // Find a question state
  const [searchQ, setSearchQ] = useState(initialQuery);
  const [searchSource, setSearchSource] = useState("PYQs and QB");
  const [searchRes, setSearchRes] = useState<{ total_matches: number; results: QuestionCard[] } | null>(null);
  const [pickedSearchIdx, setPickedSearchIdx] = useState(0);

  // Facts to Remember state
  const [factSubj, setFactSubj] = useState("All");
  const [factQuery, setFactQuery] = useState("");
  const [factPage, setFactPage] = useState(0);
  const [factsOpen, setFactsOpen] = useState(false);
  const [factsStatus, setFactsStatus] = useState<"loading" | "ready" | "error">("loading");
  const [factsRetry, setFactsRetry] = useState(0);
  const [factsData, setFactsData] = useState<{ facts: Record<string, string>[]; total: number; pages: number }>({
    facts: [],
    total: 0,
    pages: 0,
  });

  const restorePreferences = useCallback((mode: PracticeModeTab) => {
    let saved;
    try {
      saved = JSON.parse(localStorage.getItem("examforge.practice." + mode) || "{}");
    } catch {
      saved = {};
    }
    const list = (value: unknown, fallback: string[] = []) =>
      Array.isArray(value) && value.every(item => typeof item === "string") ? value : fallback;
    const learn = mode === "Learn";
    setSelectedSubjects(list(saved?.subjects, learn ? defaults.current.subjects : []));
    setSelectedUnits(list(saved?.units));
    setSelectedBranches(list(saved?.branches));
    setCountInput(String(wholeNumber(String(saved?.count), 150) || (mode === "Timed" ? 50 : 20)));
    setMinutes(mode === "Timed" && wholeNumber(String(saved?.minutes), 180) ? String(saved.minutes) : "");
    setExamCycle(learn && typeof saved?.cycle === "string" ? saved.cycle : "ALL");
    setWatchlistOnly(learn && saved?.watchlist === true);
    setDifficulty(mode === "QB Practice" && typeof saved?.difficulty === "string" ? saved.difficulty : "All");
    setInstantFeedback(saved?.feedback !== false);
    setUnseenFirst(defaults.current.unseen);
    setBlankPenalty(defaults.current.penalty);
  }, [setSelectedSubjects, setSelectedUnits, setSelectedBranches, setCountInput, setMinutes,
    setExamCycle, setWatchlistOnly, setDifficulty, setInstantFeedback, setUnseenFirst, setBlankPenalty]);

  function rememberPreferences() {
    try {
      localStorage.setItem("examforge.practice." + tab, JSON.stringify({
        subjects: selectedSubjects, branches: selectedBranches, units: selectedUnits,
        difficulty, count, feedback: instantFeedback, minutes, cycle: examCycle, watchlist: watchlistOnly,
      }));
      localStorage.setItem("examforge.practice.language", language);
    } catch {
      // Private browsing can disable storage.
    }
  }

  function resetFilters() {
    setSelectedSubjects([]);
    setSelectedBranches([]);
    setSelectedUnits([]);
    setUnitSearch("");
    setExamCycle("ALL");
    setDifficulty("All");
    setWatchlistOnly(false);
  }

  useEffect(() => {
    let active = true;
    const cached = api.getCachedPracticeFilters();
    if (cached) queueMicrotask(() => setFilters(current => current ?? cached));
    api
      .getPracticeFilters()
      .then((f) => {
        if (!active) return;
        setFilters(f);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load filters"));

    api.getSettings().catch(() => null).then((s) => {
      if (!active) return;
      if (s) defaults.current = {
        unseen: s.default_unseen_first, penalty: s.default_blank_penalty, subjects: s.today_subjects,
      };
      if (edited.current) return;
      let preferred = s?.stem_language;
      try {
        preferred = localStorage.getItem("examforge.practice.language") || preferred;
      } catch { /* Use the workspace default when storage is unavailable. */ }
      setLanguage(languages.find(l => l === preferred) ?? "English");
      restorePreferences(quickParam === "Mock tests" || quickParam === "Past papers" ? "Mock" : "Learn");
    });
    return () => { active = false; };
  }, [quickParam, restorePreferences]);

  useEffect(() => {
    if (!drillParam) return;
    const ids = drillParam
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (!ids.length) return;
    api
      .startSession({ mode: "TARGETED_DRILL", question_ids: ids, feedback: true })
      .then(setSession)
      .catch(handleStartError)
      .finally(() => setLoading(false));
  }, [drillParam, handleStartError]);

  useEffect(() => {
    if (tab !== "QB Practice" || !factsOpen || session) return;
    const controller = new AbortController();
    const { signal } = controller;
    queueMicrotask(() => { if (!signal.aborted) setFactsStatus("loading"); });
    const timer = setTimeout(() => {
      api.searchQbFacts(factQuery, factSubj, factPage, signal)
        .then(data => {
          if (signal.aborted) return;
          setFactsData(data);
          setFactsStatus("ready");
        })
        .catch(() => { if (!signal.aborted) setFactsStatus("error"); });
    }, 200);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [tab, factQuery, factSubj, factPage, factsOpen, factsRetry, session]);

  const searchVersion = useRef(0);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const findQuestions = useCallback(async (query: string, source: string) => {
    const version = ++searchVersion.current;
    setSearching(true);
    setSearchError("");
    setSearchRes(null);
    try {
      const results = await api.searchQuestions(query, source);
      if (version === searchVersion.current) {
        setPickedSearchIdx(0);
        setSearchRes(results);
      }
    } catch {
      if (version === searchVersion.current) setSearchError("Search failed. Try again.");
    } finally {
      if (version === searchVersion.current) setSearching(false);
    }
  }, []);

  useEffect(() => {
    if (initialQuery.length < 2) return;
    const timer = setTimeout(() => void findQuestions(initialQuery, "PYQs and QB"), 0);
    return () => clearTimeout(timer);
  }, [initialQuery, findQuestions]);

  const runSearch = (e: React.FormEvent) => {
    e.preventDefault();
    if (searchQ.trim().length >= 2) void findQuestions(searchQ.trim(), searchSource);
  };

  const toggleInList = (arr: string[], val: string) =>
    arr.includes(val) ? arr.filter((x) => x !== val) : [...arr, val];

  const [lastPlanDay,setLastPlanDay]=useState<number>();
  const launch = async (payload: Parameters<typeof api.startSession>[0]) => {
    setLoading(true);
    setError("");
    try {
      rememberPreferences();
      const sess = await api.startSession(payload);
      if(payload.plan_day) setLastPlanDay(payload.plan_day);
      setPaused(false);
      setSession(sess);
    } catch (e) {
      handleStartError(e);
    } finally {
      setLoading(false);
    }
  };

  if (session) {
    return (
      <ExamRunner key={session.session_id}
        session={session}
        initialLanguage={language}
        onExit={() => setSession(null)}
        onPaused={() => { setPaused(true); setSession(null); }}
        onLaunchIds={(ids) => launch({ mode: "DAILY_SUBJECT_DRILL", question_ids: ids })}
      />
    );
  }

  const subjList = tab === "QB Practice" ? filters?.qb_subjects || [] : filters?.pyq_subjects || [];
  const unitsMap =
    tab === "QB Practice" ? filters?.qb_units_by_subject || {} : filters?.pyq_units_by_subject || {};
  const branchesMap =
    tab === "QB Practice" ? filters?.qb_branches_by_subject || {} : filters?.pyq_branches_by_subject || {};

  const availUnits = selectedSubjects.length
    ? selectedSubjects.flatMap((s) => unitsMap[s] || [])
    : Object.values(unitsMap).flat();
  const matchingUnits = availUnits.filter(u=>unitSearch.toLowerCase().trim().split(/\s+/).every(word=>u.label.toLowerCase().includes(word)));
  const availBranches = Array.from(
    new Set(
      (selectedSubjects.length ? selectedSubjects : subjList.map((s) => s.id)).flatMap((s) => branchesMap[s] || [])
    )
  ).sort();

  const rows = tab === "QB Practice" ? filters?.qb_counts : filters?.pyq_counts;
  const estimatedPoolCount = (() => {
    if (rows && (tab === "Learn" || tab === "QB Practice")) {
      return countMatches(rows, selectedSubjects, selectedBranches, selectedUnits,
        tab === "Learn" ? examCycle : difficulty, tab === "Learn" && watchlistOnly);
    }
    if (tab === "Current affairs") {
      const src = filters?.ca_sources?.[caScope];
      if (!src) return 0;
      if (caUnits.length) return caUnits.reduce((a, uid) => a + (src.units.find((u) => u.id === uid)?.count || 0), 0);
      return src.total;
    }
    if (tab === "Mock") {
      if (mockChoice === "Reconstructed") return 150;
      return filters?.mock_cycles.find((c) => c.cycle === mockChoice)?.count || 0;
    }
    if (selectedUnits.length) return selectedUnits.reduce((a, uid) => a + (availUnits.find((u) => u.id === uid)?.count || 0), 0);
    if (selectedSubjects.length) return selectedSubjects.reduce((a, sid) => a + (subjList.find((s) => s.id === sid)?.count || 0), 0);
    return subjList.reduce((a, s) => a + s.count, 0);
  })();
  const sessionSize = Math.min(count, estimatedPoolCount);
  const emptyPool = filters && estimatedPoolCount === 0;
  const adjustable = tab === "Learn" || tab === "Timed" || tab === "QB Practice";
  const presets = tab === "Timed" ? [10, 20, 30, 50, 75, 100] :
    tab === "QB Practice" ? [5, 10, 20, 30, 50, 100] : [5, 10, 20, 30, 50, 150];

  return (
    <div className="space-y-5">
      <header className="ef-page-heading">
        <h1>Practice</h1>
        <p>Follow the revision plan or build a custom session.</p>
      </header>

      {!initialQuery && !quickParam && !drillParam && <Routine initialDay={lastPlanDay??Number(searchParams.get("day"))} paused={paused} busy={loading || paused} start={launch}/>}
      {/* Find a question expander */}
      <details className="ef-surface p-4" open={Boolean(initialQuery)}>
        <summary className="ef-disclosure"><Search size={17}/>Find a question<ChevronDown size={16}/></summary>
        <form onSubmit={runSearch} className="mt-3 grid grid-cols-1 sm:grid-cols-[2fr_1fr_auto] gap-3 items-end">
          <div>
            <label htmlFor="question-search" className="block text-xs font-semibold mb-1">Question ID or keywords</label>
            <input
              id="question-search" type="search" minLength={2} required
              value={searchQ}
              onChange={(e) => setSearchQ(e.target.value)}
              placeholder="68th_Q150, Article 32, or keyword"
              className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label htmlFor="question-source" className="block text-xs font-semibold mb-1">Question bank</label>
            <select
              id="question-source" value={searchSource}
              onChange={(e) => setSearchSource(e.target.value)}
              className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-2 text-sm"
            >
              <option value="PYQs and QB">PYQs and QB</option>
              <option value="PYQs">PYQs</option>
              <option value="QB">QB</option>
            </select>
          </div>
          <button type="submit" className="ef-btn-secondary inline-flex items-center gap-1.5 text-sm">
            <Search className="w-4 h-4" />
            <span>{searching ? "Searching…" : "Search"}</span>
          </button>
        </form>
        {searchError && <p role="alert" className="mt-3">{searchError}</p>}
        {searchRes && (
          <div className="mt-4 space-y-2.5">
            {searchRes.total_matches === 0 ? (
              <div className="text-xs text-[var(--ef-muted)]">No matching playable questions. Try fewer keywords or search both banks.</div>
            ) : (
              <>
                <div className="text-xs text-[var(--ef-muted)]">
                  {searchRes.total_matches.toLocaleString()} {searchRes.total_matches === 1 ? "match" : "matches"} · Showing up to 50
                </div>
                <select
                  aria-label="Matching questions" value={pickedSearchIdx}
                  onChange={(e) => setPickedSearchIdx(Number(e.target.value))}
                  className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-2 text-xs sm:text-sm"
                >
                  {searchRes.results.map((r, i) => (
                    <option key={r.question_id} value={i}>
                      {r.question_id} · {r.subject_name} · {r.stem_en.slice(0, 110)}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => {
                    const picked = searchRes.results[pickedSearchIdx];
                    if (picked) launch({ mode: "DAILY_SUBJECT_DRILL", question_ids: [picked.question_id] });
                  }}
                  className="ef-btn-secondary text-xs"
                >
                  Practise selected question
                </button>
                {searchRes.results[pickedSearchIdx] && <Link className="ef-btn-secondary text-xs" href={`/guide?qid=${encodeURIComponent(searchRes.results[pickedSearchIdx].question_id)}`}>Explain with Study Tutor</Link>}
              </>
            )}
          </div>
        )}
      </details>

      {paused && (
        <section className="ef-resume-practice" aria-label="Paused session">
          <div>
            <strong>You have an unfinished session</strong>
            <p>Continue where you left off or manage your saved session on <Link href="/">Today</Link>.</p>
          </div>
          <button className="ef-btn-primary" ref={resumeButton} disabled={loading} onClick={resume}>
            Resume session
          </button>
        </section>
      )}
      {error && (
        <div role="alert" className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Session Builder (.st-key-session_builder) */}
      <div className="ef-builder ef-surface p-5 sm:p-6 space-y-5"
        onChangeCapture={() => { edited.current = true; }}
        onClickCapture={() => { edited.current = true; }}>
        <div>
          <div className="ef-mode-head">
            <h2>Choose a session</h2>
            {(selectedSubjects.length>0 || selectedBranches.length>0 || selectedUnits.length>0 || examCycle!=="ALL" || difficulty!=="All" || watchlistOnly) &&
              (tab === "Learn" || tab === "QB Practice") &&
              <button type="button" onClick={resetFilters}>Reset all filters</button>}
          </div>
          <div className="ef-modes" role="group" aria-label="Practice mode">
            {(Object.keys(modes) as PracticeModeTab[]).map(t => {
              const [Icon,detail] = modes[t];
              return (
              <button
                key={t}
                aria-pressed={tab===t}
                type="button"
                onClick={() => {
                  if (t === tab) return;
                  setUnitSearch("");
                  setFactsOpen(false);
                  rememberPreferences();
                  setTab(t);
                  restorePreferences(t);
                }}
                aria-label={t}
              >
                <Icon size={19}/><span>{t}<small>{detail}</small></span>
              </button>
              );
            })}
          </div>
        </div>

        <div className="ef-setup">
          {adjustable && (
            <div>
              <div className="ef-setup-label">
                <label htmlFor="session-count">Questions</label>
                <input id="session-count" type="number" inputMode="numeric" min="1" max="150"
                  value={countInput} onChange={e => setCountInput(e.target.value)}
                  aria-invalid={!count} aria-describedby="session-pace" />
              </div>
              <div className="ef-question-count" role="group" aria-label="Question count">
                {presets.map(n => (
                  <button key={n} type="button" aria-pressed={count === n}
                    onClick={() => setCountInput(String(n))}>{n}</button>
                ))}
              </div>
              <p id="session-pace" role="status">
                {!count ? "Enter 1 to 150 whole questions." : tab === "Timed" ?
                  "Choose a preset or enter your own number." :
                  !filters ? "Checking availability…" : emptyPool ? "No questions match these filters." :
                  `${sessionSize < count ? "Only " + sessionSize + " available · " : ""}About ${Math.ceil(sessionSize * 0.8)} min at exam pace, plus review.`}
              </p>
            </div>
          )}
          <div>
            <div className="ef-setup-label">Question language</div>
            <div className="ef-languages" role="group" aria-label="Question language">
              {languages.map(l => (
                <button key={l} type="button" aria-pressed={language === l}
                  onClick={() => setLanguage(l)}>{l}</button>
              ))}
            </div>
            <p>{language === "English" ? "Applies to questions and answer options." :
              "English is shown when Hindi is unavailable."}</p>
          </div>
        </div>

        {/* MOCK MODE */}
        {tab === "Mock" && (
          <div className="space-y-4">
            <div>
              <label htmlFor="paper-choice" className="block text-xs font-semibold mb-1.5">Paper</label>
              <select id="paper-choice"
                value={mockChoice}
                onChange={(e) => setMockChoice(e.target.value)}
                className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-2.5 text-sm"
              >
                {(filters?.mock_cycles || []).map((m) => (
                  <option key={m.cycle} value={m.cycle}>
                    {m.label} ({m.count} Qs)
                  </option>
                ))}
                <option value="Reconstructed">Reconstructed · mixed years</option>
              </select>
            </div>
            <h3 className="text-lg font-bold">
              {estimatedPoolCount} questions &middot; {Math.floor((estimatedPoolCount * 48) / 60)} min{" "}
              {String((estimatedPoolCount * 48) % 60).padStart(2, "0")}s
            </h3>
            <p className="text-xs text-[var(--ef-muted)]">
              {mockChoice === "Reconstructed"
                ? "Mixed years, balanced by subject. Unseen questions come first within each subject. A full mock with at least 75 first attempts updates your score plan."
                : "Past paper in original order. Only available, complete questions are included."}
            </p>
            <div className="text-sm">Practice scoring &middot; +1 correct &middot; −⅓ wrong or blank &middot; Explicit skip scores zero</div>
            <button
              disabled={loading || !estimatedPoolCount}
              onClick={() => launch({ pool: "MOCK", exam_cycle: mockChoice, timed: true })}
              className="ef-btn-primary text-sm"
            >
              {loading ? "Starting…" : "Start mock"}
            </button>
          </div>
        )}

        {/* TIMED MODE */}
        {tab === "Timed" && (
          <div className="space-y-4">
            <div className="ef-clock-options">
              <Clock3 size={21} aria-hidden="true" />
              <div role="status">
                <strong>{!timerValid ? "Enter 1 to 180 whole minutes." : !count ? "Choose a question count" :
                  `${clockLabel(seconds)} · ${Math.round(seconds / count * 10) / 10} sec per question`}</strong>
                <p>{minutes ? "Custom time limit" : "Automatic time limit · 48 sec each, 10 min minimum"}</p>
              </div>
              <label htmlFor="timer-minutes">Minutes</label>
              <input id="timer-minutes" type="number" inputMode="numeric" min="1" max="180" placeholder="Auto"
                aria-invalid={!timerValid} value={minutes} onChange={e => setMinutes(e.target.value)} />
              {minutes && <button type="button" onClick={() => setMinutes("")}>Use auto</button>}
            </div>
            <div className="text-sm">
              Mixed subjects &middot; −⅓ for wrong or blank &middot; Review at the end
            </div>
            <button
              disabled={loading || !count || !timerValid}
              onClick={() =>
                launch({
                  mode: "DAILY_MIXED_CAPSULE",
                  pool: "PYQ",
                  count,
                  duration_minutes: customMinutes || undefined,
                  timed: true,
                  feedback: false,
                  enforce_blank_penalty: true,
                })
              }
              className="ef-btn-primary text-sm"
            >
              {loading ? "Starting…" : "Start timed set"}
            </button>
          </div>
        )}

        {/* MINI MOCK (QB) MODE */}
        {tab === "Mini Mock (QB)" && (
          <div className="space-y-4">
            <div className="text-sm">
              50 questions from QB only &middot; 40 minutes &middot; −⅓ for wrong or blank &middot; Full-paper subject ratios &middot; Review at the end
            </div>
            <button
              disabled={loading}
              onClick={() =>
                launch({
                  mode: "QB_MINI_MOCK",
                  pool: "QB",
                  count: 50,
                  timed: true,
                  feedback: false,
                  enforce_blank_penalty: true,
                })
              }
              className="ef-btn-primary text-sm"
            >
              {loading ? "Starting…" : "Start Mini Mock (QB) · 50 questions"}
            </button>
          </div>
        )}

        {/* CURRENT AFFAIRS MODE */}
        {tab === "Current affairs" && (
          <div className="space-y-4">
            <div>
              <div className="text-xs font-semibold mb-1.5">Question source</div>
              <div className="flex gap-2">
                {(["72nd Updated", "Bihar CA"] as const).map((sc) => (
                  <button
                    key={sc}
                    type="button"
                    onClick={() => {
                      setCaScope(sc);
                      setCaUnits([]);
                    }}
                    className={`px-3.5 py-2 rounded-xl text-xs font-semibold border ${
                      caScope === sc
                        ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                        : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                    }`}
                  >
                    {sc}
                  </button>
                ))}
              </div>
              <p className="text-xs text-[var(--ef-muted)] mt-1.5">
                Events from the past 365 days &middot; Sources checked within 90 days
              </p>
            </div>

            <details className="rounded-xl border border-[var(--ef-line)] p-3.5 text-xs">
              <summary className="cursor-pointer font-semibold">
                Current affairs &middot; recurring themes and coverage gaps
              </summary>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[var(--ef-line)] text-[var(--ef-muted)]">
                    <tr>
                      <th className="py-1.5 pr-3">Rank</th>
                      <th className="py-1.5 pr-3">Theme</th>
                      <th className="py-1.5 pr-3">Mean Q</th>
                      <th className="py-1.5 pr-3">Fresh Q</th>
                      <th className="py-1.5">Last checked</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--ef-line)]">
                    {(filters?.ca_themes || []).map((r) => (
                      <tr key={r.rank}>
                        <td className="py-1.5 pr-3">{r.rank}</td>
                        <td className="py-1.5 pr-3 font-medium">{r.theme}</td>
                        <td className="py-1.5 pr-3 font-mono">{r.mean_q}</td>
                        <td className="py-1.5 pr-3 font-mono">{r.fresh_q}</td>
                        <td className="py-1.5">{r.last_checked}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>

            <details className="rounded-xl border border-[var(--ef-line)] p-3.5 text-xs">
              <summary className="cursor-pointer font-semibold">Primary sources - all current affairs</summary>
              <div className="mt-3 space-y-2 max-h-60 overflow-y-auto">
                {(filters?.ca_events || []).map((ev, i) => (
                  <div key={i} className="border-b border-[var(--ef-line)] pb-1.5">
                    <div className="font-medium">{String(ev.summary || "")}</div>
                    <div className="text-[var(--ef-muted)]">
                      {String(ev.topic || "")} · Event {String(ev.event_date || "")} ·{" "}
                      {Boolean(ev.url) && (
                        <a href={String(ev.url)} target="_blank" rel="noreferrer" className="underline">
                          Source
                        </a>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </details>

            {(filters?.ca_sources?.[caScope]?.units || []).length > 0 && (
              <div>
                <div className="text-xs font-semibold mb-1.5">Topics</div>
                <div className="flex flex-wrap gap-1.5">
                  {(filters?.ca_sources?.[caScope]?.units || []).map((u) => (
                    <button
                      key={u.id}
                      aria-pressed={caUnits.includes(u.id)}
                      type="button"
                      onClick={() => setCaUnits((prev) => toggleInList(prev, u.id))}
                      className={`px-3 py-1.5 rounded-full text-xs border ${
                        caUnits.includes(u.id)
                          ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)] font-semibold"
                          : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                      }`}
                    >
                      <span>{u.label}</span> <small>{u.count}</small>
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="text-xs text-[var(--ef-muted)]">Review mode &middot; Excluded from timed performance</div>
            <button
              disabled={loading || !estimatedPoolCount}
              onClick={() =>
                launch({
                  pool: "CA",
                  ca_scope: caScope,
                  units: caUnits,
                  count: Math.min(15, estimatedPoolCount),
                })
              }
              className="ef-btn-primary text-sm"
            >
              {loading ? "Starting…" : `Start current affairs · ${Math.min(15, estimatedPoolCount)} questions`}
            </button>
          </div>
        )}

        {/* LEARN (PYQ) & QB PRACTICE */}
        {(tab === "Learn" || tab === "QB Practice") && (
          <div className="space-y-4">
            {tab === "QB Practice" && <h3 className="text-lg font-bold">Build a question set</h3>}

            <div>
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-sm font-semibold">Subjects · {selectedSubjects.length || "All"}</h3>
                <button type="button" className="text-sm text-[var(--st-primary-color)]" onClick={()=>{
                  setSelectedSubjects([]);setSelectedUnits([]);setSelectedBranches([]);setUnitSearch("");
                }}>Use all subjects</button>
              </div>
              <div className="ef-subject-list">
                {subjList.map((s) => (
                  <button
                    key={s.id}
                    aria-pressed={selectedSubjects.includes(s.id)}
                    type="button"
                    onClick={() => {
                      setUnitSearch("");
                      setSelectedSubjects((prev) => toggleInList(prev, s.id));
                      setSelectedUnits([]);
                      setSelectedBranches([]);
                    }}
                    className={`px-3 py-1.5 rounded-full text-xs border ${
                      selectedSubjects.includes(s.id)
                        ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)] font-semibold"
                        : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                    }`}
                  >
                    <span>{s.label}</span> <small>{s.count}</small>
                  </button>
                ))}
              </div>
            </div>

            <details className="ef-scope" key={tab}>
              <summary>Focus on branches or units <span>{selectedBranches.length+selectedUnits.length ? (selectedBranches.length+selectedUnits.length)+" selected" : "Optional"}</span></summary>
            {availBranches.length > 1 && (
              <div>
                <div className="text-xs font-semibold mb-1.5">Branches</div>
                <div className="flex flex-wrap gap-1.5">
                  {availBranches.map((b) => (
                    <button
                      key={b}
                      aria-pressed={selectedBranches.includes(b)}
                      type="button"
                      onClick={() => setSelectedBranches((prev) => toggleInList(prev, b))}
                      className={`px-3 py-1.5 rounded-full text-xs border ${
                        selectedBranches.includes(b)
                          ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)] font-semibold"
                          : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                      }`}
                    >
                      {b}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {availUnits.length > 0 && (
              <div>
                <div className="flex items-center gap-3 my-3">
                  <input type="search" className="ef-unit-search" placeholder="Filter units by name" aria-label="Filter units by name" value={unitSearch} onChange={e=>setUnitSearch(e.target.value)}/>
                  <button type="button" className="text-sm shrink-0" onClick={()=>{setSelectedUnits([]);setSelectedBranches([]);setUnitSearch("");}} title="Clear unit, branch and keyword filters">Clear filters</button>
                </div>
                {matchingUnits.length===0 && <p role="status">No units match. Try a shorter keyword or use all subjects.</p>}
                <div className="ef-subject-list max-h-64 overflow-y-auto">
                  {matchingUnits.map((u) => (
                    <button
                      key={u.id}
                      aria-pressed={selectedUnits.includes(u.id)}
                      type="button"
                      onClick={() => setSelectedUnits((prev) => toggleInList(prev, u.id))}
                      className={`px-2.5 py-1 rounded-full text-xs border ${
                        selectedUnits.includes(u.id)
                          ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)] font-semibold"
                          : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                      }`}
                    >
                      <span>{u.label}</span> <small>{u.count}</small>
                    </button>
                  ))}
                </div>
              </div>
            )}

            </details>
            {tab === "QB Practice" ? (
              <div className="max-w-xs">
                <label htmlFor="difficulty" className="block text-xs font-semibold mb-1.5">Difficulty</label>
                <select id="difficulty"
                  value={difficulty}
                  onChange={(e) => setDifficulty(e.target.value)}
                  className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-2 text-sm"
                >
                  <option value="All">All difficulties</option>
                  {(filters?.qb_difficulties || []).map((d) => (
                    <option key={d} value={d}>
                      {d}
                    </option>
                  ))}
                </select>
              </div>
            ) : (
              <>
                <div className="max-w-xs">
                  <label htmlFor="cycle" className="block text-xs font-semibold mb-1.5">Exam cycle</label>
                  <select id="cycle"
                    value={examCycle}
                    onChange={(e) => setExamCycle(e.target.value)}
                    className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-2 text-sm"
                  >
                    <option value="ALL">All cycles</option>
                    {(filters?.mock_cycles || []).map((c) => (
                      <option key={c.cycle} value={c.cycle}>
                        {c.label}
                      </option>
                    ))}
                  </select>
                </div>

                <details className="rounded-xl border border-[var(--ef-line)] p-3.5 text-xs space-y-2">
                  <summary className="cursor-pointer font-semibold">Custom test options</summary>
                  <div className="pt-2 space-y-2">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input type="checkbox" checked={watchlistOnly} onChange={(e) => setWatchlistOnly(e.target.checked)} />
                      <span>Only common confusing options</span>
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input type="checkbox" checked={unseenFirst} onChange={(e) => setUnseenFirst(e.target.checked)} />
                      <span>Unseen first</span>
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input type="checkbox" checked={blankPenalty} onChange={(e) => setBlankPenalty(e.target.checked)} />
                      <span>Deduct ⅓ for blanks</span>
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={instantFeedback}
                        onChange={(e) => setInstantFeedback(e.target.checked)}
                      />
                      <span>Check answers during practice</span>
                    </label>
                  </div>
                </details>
              </>
            )}

            <div className="ef-launch">
            {emptyPool ? (
              <span role="status" className="ef-empty-selection">No matching questions</span>
            ) : (
              <div aria-live="polite" className="ef-match-count text-sm text-[var(--ef-muted)]">
                {filters ? `${estimatedPoolCount.toLocaleString()} ${rows ? "matching" : "potential"} ${estimatedPoolCount === 1 ? "question" : "questions"}` : "Checking availability…"}
              </div>
            )}

            {emptyPool ? (
              <button type="button" className="ef-btn-secondary" onClick={resetFilters}>Clear all filters</button>
            ) : (
            <button
              disabled={loading || !sessionSize}
              onClick={() =>
                launch({
                  pool: tab === "QB Practice" ? "QB" : "PYQ",
                  subjects: selectedSubjects,
                  branches: selectedBranches,
                  units: selectedUnits,
                  exam_cycle: tab === "Learn" ? examCycle : null,
                  difficulty: tab === "QB Practice" ? difficulty : null,
                  count: sessionSize,
                  unseen_first: unseenFirst,
                  enforce_blank_penalty: blankPenalty,
                  feedback: instantFeedback,
                  watchlist_only: watchlistOnly,
                })
              }
              className="ef-btn-primary text-sm"
            >
              {loading ? "Starting…" : !count ? "Choose 1–150 questions" :
                `${tab === "QB Practice" ? "Start QB Practice" : "Start practice"}${sessionSize ? " · " + sessionSize + (sessionSize === 1 ? " question" : " questions") : ""}`}
            </button>
            )}
            </div>
            {/* Facts to Remember Expander (inside QB Practice, matching page_test_studio.py) */}
            {tab === "QB Practice" && (
              <details className="rounded-xl border border-[var(--ef-line)] p-4 space-y-3 mt-4"
                open={factsOpen} onToggle={e => setFactsOpen(e.currentTarget.open)}>
                <summary className="cursor-pointer text-sm font-semibold">Facts to Remember</summary>
                <div className="grid sm:grid-cols-2 gap-3 pt-2">
                  <select aria-label="Filter facts by subject"
                    value={factSubj}
                    onChange={(e) => {
                      setFactSubj(e.target.value);
                      setFactPage(0);
                    }}
                    className="rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-2 text-xs"
                  >
                    <option value="All">All</option>
                    {(filters?.fact_subjects || []).map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                  <input
                    value={factQuery}
                    onChange={(e) => {
                      setFactQuery(e.target.value);
                      setFactPage(0);
                    }}
                    aria-label="Search facts" type="search" placeholder="Search by keyword"
                    className="rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-2 text-xs"
                  />
                </div>
                {factsStatus === "loading" ? <p role="status">Loading facts…</p> :
                 factsStatus === "error" ? <p role="alert">Couldn’t load facts.{" "}
                   <button type="button" className="ef-text-action" onClick={() => setFactsRetry(n => n + 1)}>Try again</button>
                 </p> : !factsData.total ? <p role="status">No facts found. Try another keyword or subject.</p> : <>
                <div role="status" className="text-xs text-[var(--ef-muted)]">
                  Showing {factsData.facts.length ? factPage * 20 + 1 : 0}–{factPage * 20 + factsData.facts.length} of{" "}
                  {factsData.total.toLocaleString()} facts
                </div>
                <div className="space-y-2 max-h-96 overflow-y-auto">
                  {factsData.facts.map((f, i) => (
                    <div key={i} className="rounded-lg border border-[var(--ef-line)] p-2.5 text-xs">
                      {f.heading && <strong className="text-[var(--st-primary-color)]">{f.heading}: </strong>}
                      <span>{f.fact || f.fact_text || ""}</span>
                    </div>
                  ))}
                </div>
                {factsData.pages > 1 && (
                  <div className="flex items-center gap-2 text-xs">
                    <button
                      type="button"
                      disabled={factPage === 0}
                      onClick={() => setFactPage((p) => Math.max(0, p - 1))}
                      className="ef-btn-secondary !min-h-8 !px-3 text-xs"
                    >
                      Prev
                    </button>
                    <span>
                      Page {factPage + 1} of {factsData.pages}
                    </span>
                    <button
                      type="button"
                      disabled={factPage + 1 >= factsData.pages}
                      onClick={() => setFactPage((p) => p + 1)}
                      className="ef-btn-secondary !min-h-8 !px-3 text-xs"
                    >
                      Next
                    </button>
                  </div>
                )}
                </>}
              </details>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function PracticeRoute() {
  const params = useSearchParams();
  return <PracticeStudioInner key={params.toString()} />;
}

export default function PracticePage() {
  return (
    <Suspense fallback={<div className="text-sm text-[var(--ef-muted)]">Loading Practice…</div>}>
      <PracticeRoute />
    </Suspense>
  );
}
