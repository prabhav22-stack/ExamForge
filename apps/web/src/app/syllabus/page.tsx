"use client";

import { Suspense, useEffect, useMemo, useState } from "react";
import { ScorePlan } from "./ScorePlan";
import { AppearanceForecast, type ForecastData } from "./AppearanceForecast";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { BookOpen, ChevronRight, Layers, Play, Search, ShieldAlert, Sparkles, Target } from "lucide-react";
import { api } from "@/lib/api";
import type { PracticeSession } from "@/lib/types";
import { MultiSeriesLineChart } from "@/components/Charts";
import { ExamRunner } from "@/components/ExamRunner";

interface SubjectRow {
  subject_id: string;
  subject_name: string;
  rank: number;
  mean: number;
  appearances: number;
  curated_rank?: number;
}

interface BranchRow {
  subject_id: string;
  branch_name: string;
  rank: number;
  mean: number;
  appearances: number;
}

interface UnitRow {
  subject_id: string;
  unit_id: string;
  unit_name: string;
  branch: string;
  rank: number;
  mean: number;
  appearances: number;
}

interface SubtopicRow {
  subject_id: string;
  unit_id: string;
  subtopic_id: string;
  subtopic_name: string;
  rank: number;
  mean: number;
  appearances: number;
}

interface PlanRow {
  id: string;
  name: string;
  subject: string;
  subject_name: string;
  rank: number;
  last_rank: number;
  status: "Included" | "Tied" | "Outside" | string;
  mean: number;
  seen: number;
  latest: number;
  certain: number;
  possible: number;
  playable: number;
  missed_q: number;
  shrunk_mastery?: number;
  attempted?: number;
  gap_score?: number;
  gap_tier?: "HIGH_YIELD_GAP" | "UNMEASURED_HIGH_YIELD" | "CLOSING" | "COVERED" | string;
}

interface FoldRow {
  cycle: string;
  method: string;
  available: number;
  covered: number;
  tie_low: number;
  tie_high: number;
  unseen: number;
}

const TABS = [
  "72nd forecast",
  "Score plan",
  "Subjects",
  "Study planner",
  "Missing from booklets",
  "Common confusing options",
] as const;

type SyllabusTab = (typeof TABS)[number];

function SyllabusInner() {
  const searchParams = useSearchParams();
  const initialTab = (searchParams.get("tab") as SyllabusTab) || "72nd forecast";

  const tab = TABS.includes(initialTab) ? initialTab : "72nd forecast";
  function setTab(next: SyllabusTab) {
    if (next === tab) return;
    const url = new URL(window.location.href);
    url.searchParams.set("tab", next);
    window.history.pushState(null, "", url);
  }
  const [level, setLevel] = useState<"unit" | "subtopic">("unit");
  const [subjectId, setSubjectId] = useState<string>("ALL");
  const [budget, setBudget] = useState<number | undefined>(undefined);
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  // Filters for tabs 3 & 4
  const [blindQuery, setBlindQuery] = useState("");
  const [blindSubject, setBlindSubject] = useState("ALL");
  const [watchQuery, setWatchQuery] = useState("");
  const [watchSubject, setWatchSubject] = useState("ALL");
  const [session, setSession] = useState<PracticeSession | null>(null);
  const [launching, setLaunching] = useState(false);

  useEffect(() => {
    let active = true;
    const timer = setTimeout(() => {
      setLoading(true);
      setError("");
      api
        .getSyllabusPriorities(level, subjectId, budget)
        .then((res) => {
          if (!active) return;
          setData(res);
          if (budget === undefined && typeof res.budget === "number") {
            setBudget(res.budget);
          }
        })
        .catch((e) => {
          if (active) setError(e instanceof Error ? e.message : "Failed to load syllabus priorities");
        })
        .finally(() => {
          if (active) setLoading(false);
        });
    }, budget === undefined ? 0 : 180);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [level, subjectId, budget, loadAttempt]);

  const usable = Number(data?.usable || 0);
  const papers = Object.keys(data?.papers ?? {});
  const cycles = (data?.cycles as string[]) || [];
  const audit = (data?.audit as Record<string, number>) || {};
  const subjects = (data?.subjects as SubjectRow[]) || [];
  const branches = (data?.branches as BranchRow[]) || [];
  const units = (data?.units as UnitRow[]) || [];
  const subtopics = (data?.subtopics as SubtopicRow[]) || [];
  const unitCitations = (data?.unit_citations as Record<string, string>) || {};
  const subjectCoverage = (data?.subject_coverage as Record<string, { pct?: number }>) || {};
  const rows = (data?.rows as PlanRow[]) || [];
  const folds = (data?.folds as FoldRow[]) || [];
  const fixed = (data?.fixed as string[]) || [];
  const tied = (data?.tied as string[]) || [];
  const defaultBudget = Number(data?.default_budget || 1);
  const currentBudget = Number(data?.budget || budget || defaultBudget || 1);
  const curve = useMemo(() => (data?.curve as Record<string, number>[]) || [], [data]);
  const blindSpots = useMemo(
    () => (data?.blind_spots as Record<string, unknown>[]) || [],
    [data]
  );
  const watchlist = useMemo(
    () => (data?.watchlist as Record<string, unknown>[]) || [],
    [data]
  );

  // Build MultiSeriesLineChart input from budget curve
  const curveSeries = useMemo(() => {
    if (!curve.length) return {};
    const keys = Object.keys(curve[0] || {}).filter((k) => k !== "Topics" && k !== "topics");
    const map: Record<string, { x: string; score: number }[]> = {};
    for (const k of keys) {
      map[k] = curve.map((pt) => ({
        x: String(pt.Topics ?? pt.topics ?? ""),
        score: Number(pt[k] ?? 0),
      }));
    }
    return map;
  }, [curve]);

  const filteredBlindSpots = useMemo(() => {
    const q = blindQuery.trim().toLowerCase();
    return blindSpots.filter((item) => {
      if (blindSubject !== "ALL" && String(item.subject_id || "") !== blindSubject) return false;
      if (!q) return true;
      return (
        String(item.entity_or_theme || "").toLowerCase().includes(q) ||
        String(item.unit_id || "").toLowerCase().includes(q) ||
        String(item.item_type || "").toLowerCase().includes(q)
      );
    });
  }, [blindSpots, blindQuery, blindSubject]);

  const filteredWatchlist = useMemo(() => {
    const q = watchQuery.trim().toLowerCase();
    return watchlist.filter((item) => {
      if (watchSubject !== "ALL" && String(item.subject_id || "") !== watchSubject) return false;
      if (!q) return true;
      return (
        String(item.entity || "").toLowerCase().includes(q) ||
        String(item.unit_id || "").toLowerCase().includes(q) ||
        String(item.subtopic_id || "").toLowerCase().includes(q)
      );
    });
  }, [watchlist, watchQuery, watchSubject]);

  const launchWatchlist = async () => {
    setLaunching(true);
    setError("");
    try {
      const sess = await api.startSession({
        mode: "DISTRACTOR_WATCHLIST",
        watchlist_only: true,
        count: 30,
      });
      setSession(sess);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to launch distractor watchlist drill");
    } finally {
      setLaunching(false);
    }
  };

  const launchTopicDrill = async (topicId: string, subjId?: string, overrideLevel?: "unit" | "subtopic") => {
    setLaunching(true);
    setError("");
    const effectiveLevel = overrideLevel ?? (tab === "Subjects" ? "unit" : level);
    try {
      const sess = await api.startSession({
        mode: "DAILY_SUBJECT_DRILL",
        unit_id: effectiveLevel === "unit" ? topicId : undefined,
        subtopic_id: effectiveLevel === "subtopic" ? topicId : undefined,
        subject_id: subjId && subjId !== "ALL" ? subjId : undefined,
        count: tab === "Score plan" ? 10 : 20,
        feedback: true,
      });
      setSession(sess);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start topic drill");
    } finally {
      setLaunching(false);
    }
  };

  return (
    <>
    {session && <ExamRunner key={session.session_id} session={session} onExit={() => {
      setSession(null);
      setLoadAttempt(v => v + 1);
    }} />}
    <div hidden={!!session} className="space-y-4">
      <div>
        <h1 className="text-[2.15rem] font-extrabold tracking-tight leading-tight">Syllabus</h1>
        <p className="text-sm text-[var(--ef-muted)] mt-1">
          72nd BPSC Prelims · Choose what to revise and practise.
        </p>
      </div>

      {/* Tab bar matching st.tabs */}
      <div className="ef-sections">
        {TABS.map((t) => (
          <button
            key={t}
            type="button"
            aria-pressed={tab === t}
            onClick={() => setTab(t)}
            className={`px-3.5 py-2 rounded-t-lg text-sm font-semibold transition-colors border-b-2 -mb-[5px] ${
              tab === t
                ? "border-[var(--st-primary-color)] text-[var(--st-text-color)] bg-[var(--ef-wash)]"
                : "border-transparent text-[var(--ef-muted)] hover:text-[var(--st-text-color)]"
            }`}
          >
            {t === "72nd forecast" ? "Forecast" : t === "Missing from booklets" ? "Booklet gaps" : t === "Common confusing options" ? "Tricky options" : t}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
          {!data && <button className="ef-btn-secondary ml-2" onClick={() => setLoadAttempt(n => n + 1)}>Retry loading syllabus</button>}
        </div>
      )}

      {loading && !data ? (
        <div className="ef-surface p-6 text-sm text-[var(--ef-muted)]">Loading syllabus priorities…</div>
      ) : null}

      {tab === "Score plan" && <ScorePlan drill={launchTopicDrill} busy={launching} refresh={loadAttempt} />}

      {tab === "72nd forecast" && data && (
        <AppearanceForecast data={data as ForecastData} busy={launching} drill={launchTopicDrill} />
      )}

      {/* TAB 1: Subjects */}
      {tab === "Subjects" && data && (
        <div className="space-y-4">
          <p className="text-xs text-[var(--ef-muted)]">
            {usable} usable questions across {papers.length} papers ({cycles.join(", ")}).
            {audit && typeof audit.cancelled === "number"
              ? ` ${audit.cancelled} cancelled, ${audit.deleted ?? 0} deleted, ${audit.curated ?? 0} curated, ${audit.corpus_only ?? 0} corpus-only.`
              : ""}
          </p>

          <div className="space-y-3">
            {subjects.map((subj, idx) => {
              const sBranches = branches.filter((b) => b.subject_id === subj.subject_id);
              const sUnits = units.filter((u) => u.subject_id === subj.subject_id);
              const sSubtopics = subtopics.filter((st) => st.subject_id === subj.subject_id);
              const pct = Math.round(subjectCoverage[subj.subject_id]?.pct ?? 0);

              return (
                <details
                  key={subj.subject_id}
                  open={idx === 0}
                  className="ef-surface overflow-hidden group"
                >
                  <summary className="px-5 py-4 cursor-pointer list-none flex flex-wrap items-center justify-between gap-3 hover:bg-[var(--ef-wash)]/40 transition-colors">
                    <div className="flex items-center gap-3">
                      <ChevronRight className="w-4 h-4 text-[var(--ef-muted)] transition-transform group-open:rotate-90" />
                      <span className="font-bold text-base">{subj.subject_name}</span>
                      <span className="ef-badge ef-badge-accent">Rank #{subj.rank}</span>
                      <span className="text-xs text-[var(--ef-muted)]">
                        {Number(subj.mean || 0).toFixed(1)} Q/paper · {subj.appearances} cycles
                      </span>
                    </div>
                    <div className="flex items-center gap-3">
                      <div className="w-28 h-2 rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-emerald-500 rounded-full"
                          style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                        />
                      </div>
                      <span className="text-xs font-semibold text-emerald-300 tabular-nums">
                        {pct}% practiced
                      </span>
                    </div>
                  </summary>

                  <div className="px-5 pb-5 pt-2 border-t border-[var(--ef-line)] space-y-4">
                    {sBranches.length > 0 && (
                      <div className="flex flex-wrap gap-2">
                        {sBranches.map((br) => (
                          <span key={br.branch_name} className="ef-badge">
                            {br.branch_name} · {Number(br.mean || 0).toFixed(1)}/p (#{br.rank})
                          </span>
                        ))}
                      </div>
                    )}

                    <div className="overflow-x-auto rounded-xl border border-[var(--ef-line)]">
                      <table className="w-full text-left text-xs sm:text-sm">
                        <thead className="bg-slate-900/60 text-[var(--ef-muted)] border-b border-[var(--ef-line)]">
                          <tr>
                            <th className="px-3.5 py-2.5">Rank</th>
                            <th className="px-3.5 py-2.5">Unit</th>
                            <th className="px-3.5 py-2.5">Branch</th>
                            <th className="px-3.5 py-2.5">Mean / paper</th>
                            <th className="px-3.5 py-2.5">Booklet reference</th>
                            <th className="px-3.5 py-2.5 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--ef-line)]">
                          {sUnits.map((u) => (
                            <tr key={u.unit_id} className="hover:bg-[var(--ef-wash)]/30">
                              <td className="px-3.5 py-2.5 font-mono text-[var(--ef-muted)]">#{u.rank}</td>
                              <td className="px-3.5 py-2.5 font-semibold">{u.unit_name}</td>
                              <td className="px-3.5 py-2.5 text-[var(--ef-muted)]">{u.branch || "—"}</td>
                              <td className="px-3.5 py-2.5 font-mono text-indigo-300">
                                {Number(u.mean || 0).toFixed(1)}
                              </td>
                              <td className="px-3.5 py-2.5 text-xs text-[var(--ef-muted)]">
                                {unitCitations[u.unit_id] || "—"}
                              </td>
                              <td className="px-3.5 py-2.5 text-right">
                                <div className="inline-flex items-center gap-2">
                                  <Link
                                    href={`/guide?subject_id=${encodeURIComponent(subj.subject_id)}&unit_id=${encodeURIComponent(u.unit_id)}&topic=${encodeURIComponent(u.unit_name)}&mode=Notes`}
                                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold border border-[var(--ef-line)] hover:border-indigo-400 text-indigo-300"
                                  >
                                    <Sparkles className="w-3 h-3" /> Ask Tutor
                                  </Link>
                                  <button
                                    type="button"
                                    disabled={launching}
                                    onClick={() => launchTopicDrill(u.unit_id, subj.subject_id, "unit")}
                                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold border border-[var(--ef-line)] hover:border-[var(--st-primary-color)] hover:bg-[var(--ef-wash)]"
                                  >
                                    <Play className="w-3 h-3" /> Practise
                                  </button>
                                </div>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {sSubtopics.length > 0 && (
                      <details className="rounded-xl border border-[var(--ef-line)] px-4 py-2.5">
                        <summary className="text-xs font-semibold cursor-pointer text-[var(--ef-muted)] hover:text-[var(--st-text-color)]">
                          Subtopics ({sSubtopics.length})
                        </summary>
                        <div className="mt-3 grid grid-cols-1 md:grid-cols-2 gap-2 text-xs">
                          {sSubtopics.map((st) => (
                            <div
                              key={st.subtopic_id}
                              className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-[var(--ef-wash)]/40"
                            >
                              <span className="truncate font-medium">
                                #{st.rank} {st.subtopic_name}
                              </span>
                              <span className="font-mono text-indigo-300 shrink-0">
                                {Number(st.mean || 0).toFixed(1)}/p
                              </span>
                            </div>
                          ))}
                        </div>
                      </details>
                    )}
                  </div>
                </details>
              );
            })}
          </div>
        </div>
      )}

      {/* TAB 2: Study planner */}
      {tab === "Study planner" && data && (
        <div className="space-y-5">
          <div className="ef-surface p-5 grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
            <div>
              <label className="block text-xs font-semibold text-[var(--ef-muted)] mb-1.5">
                Granularity
              </label>
              <div className="inline-flex rounded-xl border border-[var(--ef-line)] p-0.5 bg-[var(--st-background-color)]">
                {(["unit", "subtopic"] as const).map((lv) => (
                  <button
                    key={lv}
                    type="button"
                    onClick={() => {
                      setBudget(undefined);
                      setLevel(lv);
                    }}
                    className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold capitalize ${
                      level === lv
                        ? "bg-[var(--st-primary-color)] text-[#082c25]"
                        : "text-[var(--ef-muted)] hover:text-[var(--st-text-color)]"
                    }`}
                  >
                    {lv}s
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-[var(--ef-muted)] mb-1.5">
                Subject scope
              </label>
              <select
                value={subjectId}
                onChange={(e) => {
                  setBudget(undefined);
                  setSubjectId(e.target.value);
                }}
                className="w-full px-3 py-2 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-sm"
              >
                <option value="ALL">All subjects</option>
                {subjects.map((s) => (
                  <option key={s.subject_id} value={s.subject_id}>
                    {s.subject_name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs text-[var(--ef-muted)] mb-1.5">
                <span className="font-semibold">Topic budget</span>
                <span className="font-mono font-bold text-[var(--st-text-color)]">
                  {currentBudget} / {Math.max(rows.length, currentBudget)}
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={Math.max(10, rows.length)}
                value={currentBudget}
                onChange={(e) => setBudget(Number(e.target.value))}
                className="w-full accent-[var(--st-primary-color)]"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="ef-metric-card">
              <div className="text-xs text-[var(--ef-muted)]">Included in plan</div>
              <div className="text-2xl font-extrabold text-emerald-300 mt-1">{fixed.length}</div>
            </div>
            <div className="ef-metric-card">
              <div className="text-xs text-[var(--ef-muted)]">Tied at cutoff</div>
              <div className="text-2xl font-extrabold text-amber-300 mt-1">{tied.length}</div>
            </div>
            <div className="ef-metric-card">
              <div className="text-xs text-[var(--ef-muted)]">Total ranked {level}s</div>
              <div className="text-2xl font-extrabold mt-1">{rows.length}</div>
            </div>
          </div>

          <button className="ef-btn-secondary" disabled={!fixed.length} onClick={() => {
            const csv = [["Rank","Topic","Subject","Mean","Playable","Missed"],
              ...rows.filter(row => row.status === "Included").map(row => [row.rank,row.name || row.id,row.subject_name || row.subject,row.mean,row.playable,row.missed_q])]
              .map(fields => fields.map(v => '"'+String(v ?? "").replaceAll('"','""')+'"').join(",")).join("\r\n");
            const url = URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
            const link = document.createElement("a");
            link.href=url;
            link.download="examforge-study-plan.csv";
            link.click();
            URL.revokeObjectURL(url);
          }}>Download selection</button>
          {Object.keys(curveSeries).length > 0 && (
            <div className="ef-surface p-5">
              <MultiSeriesLineChart
                seriesMap={curveSeries}
                title="Coverage curve across topic budgets"
              />
            </div>
          )}

          <div className="ef-surface overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs sm:text-sm">
                <thead className="bg-slate-900/70 text-[var(--ef-muted)] border-b border-[var(--ef-line)]">
                  <tr>
                    <th className="px-4 py-3">Rank</th>
                    <th className="px-4 py-3">Topic</th>
                    <th className="px-4 py-3">Subject</th>
                    <th className="px-4 py-3">Mean / Paper</th>
                    <th className="px-4 py-3">Latest</th>
                    <th className="px-4 py-3">Playable</th>
                    <th className="px-4 py-3">Missed</th>
                    <th className="px-4 py-3">Yield Gap</th>
                    <th className="px-4 py-3">Status</th>
                    <th className="px-4 py-3 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--ef-line)]">
                  {rows.map((r) => {
                    const gapTier =
                      r.gap_tier ||
                      (r.missed_q > 0 && Number(r.mean || 0) >= 1.0
                        ? "HIGH_YIELD_GAP"
                        : r.attempted === 0 && Number(r.mean || 0) >= 1.0
                        ? "UNMEASURED_HIGH_YIELD"
                        : "");
                    return (
                    <tr key={r.id} className="hover:bg-[var(--ef-wash)]/30">
                      <td className="px-4 py-3 font-mono text-[var(--ef-muted)]">#{r.rank}</td>
                      <td className="px-4 py-3 font-semibold">{r.name || r.id}</td>
                      <td className="px-4 py-3 text-[var(--ef-muted)]">{r.subject_name || r.subject}</td>
                      <td className="px-4 py-3 font-mono text-indigo-300">{Number(r.mean || 0).toFixed(2)}</td>
                      <td className="px-4 py-3 font-mono">{r.latest}</td>
                      <td className="px-4 py-3 font-mono">{r.playable}</td>
                      <td className="px-4 py-3 font-mono text-rose-300">{r.missed_q}</td>
                      <td className="px-4 py-3">
                        {gapTier === "HIGH_YIELD_GAP" ? (
                          <span className="ef-badge ef-badge-danger">High-Yield Gap</span>
                        ) : gapTier === "UNMEASURED_HIGH_YIELD" ? (
                          <span className="ef-badge ef-badge-warn">Untested Yield</span>
                        ) : typeof r.shrunk_mastery === "number" ? (
                          <span className="font-mono text-xs text-[var(--ef-muted)]">
                            {Math.round(r.shrunk_mastery * 100)}%
                          </span>
                        ) : (
                          <span className="text-[var(--ef-muted)]">—</span>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`ef-badge ${
                            r.status === "Included"
                              ? "ef-badge-success"
                              : r.status === "Tied"
                              ? "ef-badge-warn"
                              : ""
                          }`}
                        >
                          {r.status}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right">
                        <div className="inline-flex items-center gap-3">
                          <Link
                            href={`/guide?subject_id=${encodeURIComponent(r.subject)}&${level === "unit" ? "unit_id" : "topic"}=${encodeURIComponent(level === "unit" ? r.id : r.name || r.id)}&topic=${encodeURIComponent(r.name || r.id)}&mode=Notes`}
                            className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-300 hover:underline"
                          >
                            <Sparkles className="w-3 h-3" /> Tutor
                          </Link>
                          <button
                            type="button"
                            disabled={launching}
                            onClick={() => launchTopicDrill(r.id, r.subject)}
                            className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-300 hover:underline"
                          >
                            Practise <ChevronRight className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {folds.length > 0 && (
            <details className="ef-surface p-5">
              <summary className="text-sm font-bold cursor-pointer flex items-center gap-2">
                <Target className="w-4 h-4 text-indigo-300" />
                Cycle-by-cycle rolling validation ({folds.length} folds)
              </summary>
              <div className="mt-4 overflow-x-auto rounded-xl border border-[var(--ef-line)]">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-900/70 text-[var(--ef-muted)] border-b border-[var(--ef-line)]">
                    <tr>
                      <th className="px-3 py-2">Cycle</th>
                      <th className="px-3 py-2">Method</th>
                      <th className="px-3 py-2">Available</th>
                      <th className="px-3 py-2">Covered</th>
                      <th className="px-3 py-2">Unseen</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--ef-line)]">
                    {folds.map((f, i) => (
                      <tr key={i}>
                        <td className="px-3 py-2 font-semibold">{f.cycle}</td>
                        <td className="px-3 py-2">{f.method}</td>
                        <td className="px-3 py-2 font-mono">{f.available}</td>
                        <td className="px-3 py-2 font-mono text-emerald-300">{f.covered}</td>
                        <td className="px-3 py-2 font-mono text-[var(--ef-muted)]">{f.unseen}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </div>
      )}

      {/* TAB 3: Missing from booklets */}
      {tab === "Missing from booklets" && (
        <div className="space-y-4">
          <div className="ef-surface p-4 flex flex-wrap items-center gap-3 justify-between">
            <div className="flex items-center gap-2 text-sm text-[var(--ef-muted)]">
              <BookOpen className="w-4 h-4 text-amber-300" />
              <span>
                PYQ entities & distractors with zero booklet mentions ({filteredBlindSpots.length} shown).
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-[var(--ef-muted)] absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="search" aria-label="Search booklet blind spots" value={blindQuery}
                  onChange={(e) => setBlindQuery(e.target.value)}
                  placeholder="Search entity or unit…"
                  className="pl-8 pr-3 py-1.5 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-xs"
                />
              </div>
              <select
                aria-label="Filter booklet blind spots by subject" value={blindSubject}
                onChange={(e) => setBlindSubject(e.target.value)}
                className="px-3 py-1.5 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-xs"
              >
                <option value="ALL">All subjects</option>
                {subjects.map((s) => (
                  <option key={s.subject_id} value={s.subject_id}>
                    {s.subject_name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="ef-surface overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs sm:text-sm">
                <thead className="bg-slate-900/70 text-[var(--ef-muted)] border-b border-[var(--ef-line)]">
                  <tr>
                    <th className="px-4 py-3">Entity / Theme</th>
                    <th className="px-4 py-3">Type</th>
                    <th className="px-4 py-3">Subject</th>
                    <th className="px-4 py-3">Unit</th>
                    <th className="px-4 py-3">Signal</th>
                    <th className="px-4 py-3">Mentions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--ef-line)]">
                  {filteredBlindSpots.map((b, idx) => (
                    <tr key={idx} className="hover:bg-[var(--ef-wash)]/30">
                      <td className="px-4 py-2.5 font-semibold capitalize">{String(b.entity_or_theme || "")}</td>
                      <td className="px-4 py-2.5">
                        <span className="ef-badge">{String(b.item_type || "")}</span>
                      </td>
                      <td className="px-4 py-2.5 text-[var(--ef-muted)]">{String(b.subject_id || "")}</td>
                      <td className="px-4 py-2.5 font-mono text-xs">{String(b.unit_id || "")}</td>
                      <td className="px-4 py-2.5 font-mono text-amber-300">{String(b.signal_strength ?? "")}</td>
                      <td className="px-4 py-2.5 font-mono">{String(b.booklet_mentions ?? 0)}</td>
                    </tr>
                  ))}
                  {filteredBlindSpots.length === 0 && (
                    <tr>
                      <td colSpan={6} className="px-4 py-6 text-center text-sm text-[var(--ef-muted)]">
                        No booklet blind spots match your filter. {(blindQuery || blindSubject !== "ALL") && <button className="ef-btn-secondary" onClick={() => { setBlindQuery(""); setBlindSubject("ALL"); }}>Clear filters</button>}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: Common confusing options */}
      {tab === "Common confusing options" && (
        <div className="space-y-4">
          <div className="ef-surface p-4 flex flex-wrap items-center gap-3 justify-between">
            <div className="flex items-center gap-2 text-sm text-[var(--ef-muted)]">
              <ShieldAlert className="w-4 h-4 text-rose-300" />
              <span>
                High-frequency distractors across recent BPSC cycles ({filteredWatchlist.length} entities).
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-[var(--ef-muted)] absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="search" aria-label="Search watchlist entries" value={watchQuery}
                  onChange={(e) => setWatchQuery(e.target.value)}
                  placeholder="Filter entity or subtopic…"
                  className="pl-8 pr-3 py-1.5 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-xs"
                />
              </div>
              <select
                aria-label="Filter watchlist entries by subject" value={watchSubject}
                onChange={(e) => setWatchSubject(e.target.value)}
                className="px-3 py-1.5 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-xs"
              >
                <option value="ALL">All subjects</option>
                {subjects.map((s) => (
                  <option key={s.subject_id} value={s.subject_id}>
                    {s.subject_name}
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={launching}
                onClick={launchWatchlist}
                className="ef-btn-primary text-xs inline-flex items-center gap-1.5"
              >
                <Layers className="w-3.5 h-3.5" />
                {launching ? "Starting…" : "Practise Distractor Watchlist"}
              </button>
            </div>
          </div>

          <div className="ef-surface overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs sm:text-sm">
                <thead className="bg-slate-900/70 text-[var(--ef-muted)] border-b border-[var(--ef-line)]">
                  <tr>
                    <th className="px-4 py-3">Entity</th>
                    <th className="px-4 py-3">Subject</th>
                    <th className="px-4 py-3">Unit / Subtopic</th>
                    <th className="px-4 py-3">Tier</th>
                    <th className="px-4 py-3">Appearances</th>
                    <th className="px-4 py-3">Cycles seen</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--ef-line)]">
                  {filteredWatchlist.map((w, idx) => (
                    <tr key={idx} className="hover:bg-[var(--ef-wash)]/30">
                      <td className="px-4 py-2.5 font-semibold capitalize">{String(w.entity || "")}</td>
                      <td className="px-4 py-2.5 text-[var(--ef-muted)]">{String(w.subject_id || "")}</td>
                      <td className="px-4 py-2.5 font-mono text-xs">
                        {String(w.unit_id || "")}
                        {w.subtopic_id ? ` · ${String(w.subtopic_id)}` : ""}
                      </td>
                      <td className="px-4 py-2.5">
                        <span className="ef-badge ef-badge-accent">{String(w.subtopic_tier || "—")}</span>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-amber-300">
                        {String(w.distractor_appearances ?? "")}
                      </td>
                      <td className="px-4 py-2.5 text-xs text-[var(--ef-muted)]">
                        {String(w.cycles_seen || w.exam_cycle || "")}
                      </td>
                    </tr>
                  ))}
                  {filteredWatchlist.length === 0 && (
                    <tr>
                      <td colSpan={6} className="px-4 py-6 text-center text-sm text-[var(--ef-muted)]">
                        No watchlist entries match your filter. {(watchQuery || watchSubject !== "ALL") && <button className="ef-btn-secondary" onClick={() => { setWatchQuery(""); setWatchSubject("ALL"); }}>Clear filters</button>}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
    </>
  );
}

export default function SyllabusPage() {
  return (
    <Suspense fallback={<div className="ef-surface p-6 text-sm text-[var(--ef-muted)]">Loading syllabus…</div>}>
      <SyllabusInner />
    </Suspense>
  );
}
