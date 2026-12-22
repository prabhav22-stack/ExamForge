"use client";

import { Suspense, useEffect, useMemo, useState } from "react";
import { ScorePlan } from "./ScorePlan";
import { AppearanceForecast } from "./AppearanceForecast";
import { UnitIndex, type Syllabus } from "./UnitIndex";
import styles from "./syllabus.module.css";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { BookOpen, ChevronRight, Layers, Search, ShieldAlert, Sparkles, Target, ListOrdered, ChartNoAxesColumn, CalendarRange } from "lucide-react";
import { api } from "@/lib/api";
import type { PracticeSession } from "@/lib/types";
import { MultiSeriesLineChart } from "@/components/Charts";
import { ExamRunner } from "@/components/ExamRunner";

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
  "Subjects",
  "Score plan",
  "Study planner",
  "72nd forecast",
  "Missing from booklets",
  "Common confusing options",
] as const;

type SyllabusTab = (typeof TABS)[number];

const sections = {
  "Subjects": [ListOrdered,"Unit priorities","Compare all units by question volume and likelihood of appearing."],
  "Score plan": [Target,"Score plan","Choose a marks target and test how much to cover."],
  "Study planner": [CalendarRange,"Study planner","Build a shortlist from past question counts. This planner uses historical averages alone."],
  "72nd forecast": [ChartNoAxesColumn,"Forecast lab","Explore subtopics, compare question counts and plan study time."],
  "Missing from booklets": [BookOpen,"Booklet gaps","Check which recurring topics need another source."],
  "Common confusing options": [ShieldAlert,"Option traps","Review frequently repeated answer choices before your next test."],
} as const;

function SyllabusInner() {
  const searchParams = useSearchParams();
  const initialTab = (searchParams.get("tab") as SyllabusTab) || "Subjects";

  const tab = TABS.includes(initialTab) ? initialTab : "Subjects";
  function setTab(next: SyllabusTab) {
    if (next === tab) return;
    const url = new URL(window.location.href);
    url.searchParams.set("tab", next);
    window.history.pushState(null, "", url);
  }
  const [level, setLevel] = useState<"unit" | "subtopic">("unit");
  const [subjectId, setSubjectId] = useState<string>("ALL");
  const [budget, setBudget] = useState<number | undefined>(undefined);
  const [data, setData] = useState<(Syllabus & Record<string,unknown>) | null>(null);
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
          setData(res as Syllabus & Record<string,unknown>);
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

  const subjects = data?.subjects || [];
  const unitTitles = new Map(data?.units.map(u=>[u.unit_id, u.unit_name]));
  const subjectTitles = new Map(subjects.map(s=>[s.subject_id, s.subject_name]));
  const topicTitles = new Map(data?.subtopics.map(t=>[t.subtopic_id,t.subtopic_name]));
  const rows = (data?.rows as PlanRow[]) || [];
  const folds = (data?.folds as FoldRow[]) || [];
  const fixed = (data?.fixed as string[]) || [];
  const tied = (data?.tied as string[]) || [];
  const defaultBudget = Number(data?.default_budget || 1);
  const currentBudget = Math.min(budget ?? Number(data?.budget || defaultBudget || 1), Math.max(1, rows.length));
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
        String(data?.units.find(u=>u.unit_id===item.unit_id)?.unit_name || item.unit_id || "").toLowerCase().includes(q) ||
        String(item.item_type || "").toLowerCase().includes(q)
      );
    });
  }, [blindSpots, blindQuery, blindSubject,data]);

  const filteredWatchlist = useMemo(() => {
    const q = watchQuery.trim().toLowerCase();
    return watchlist.filter((item) => {
      if (watchSubject !== "ALL" && String(item.subject_id || "") !== watchSubject) return false;
      if (!q) return true;
      return (
        String(item.entity || "").toLowerCase().includes(q) ||
        String(data?.units.find(u=>u.unit_id===item.unit_id)?.unit_name || item.unit_id || "").toLowerCase().includes(q) ||
        String(data?.subtopics.find(t=>t.subtopic_id===item.subtopic_id)?.subtopic_name || item.subtopic_id || "").toLowerCase().includes(q)
      );
    });
  }, [watchlist, watchQuery, watchSubject,data]);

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
    <div hidden={!!session} className={styles.workspace}>
      <header className={styles.title}>
        <div><span>72nd BPSC · Prelims</span><h1>Syllabus</h1></div>
        {data && <p>{data.units.length} units · {subjects.length} subjects · {data.cycles.length} exam cycles</p>}
      </header>
      <nav className={"ef-sections "+styles.tabs} aria-label="Syllabus sections">
        {TABS.map(t=>{
          const [Icon,label]=sections[t];
          return <button key={t} type="button" aria-pressed={tab===t} onClick={()=>setTab(t)}>
            <Icon size={16}/>{label}
          </button>;
        })}
      </nav>
      {tab!=="Subjects" && <p className={styles.help}>{sections[tab][2]}</p>}

      {error && (
        <div role="alert" className={styles.error}>
          {error}
          {!data && <button className="ef-btn-secondary ml-2" onClick={() => setLoadAttempt(n => n + 1)}>Retry loading syllabus</button>}
        </div>
      )}

      {loading && !data ? (
        <div className="ef-surface p-6 text-sm text-[var(--ef-muted)]">Loading syllabus priorities…</div>
      ) : null}

      {tab === "Score plan" && <ScorePlan drill={launchTopicDrill} busy={launching} refresh={loadAttempt} />}

      {tab === "72nd forecast" && data && (
        <AppearanceForecast data={data} busy={launching} drill={launchTopicDrill} />
      )}

      {tab==="Subjects" && data && <UnitIndex key={searchParams.get("q")} initialSearch={searchParams.get("q") || ""} data={data} busy={launching} drill={launchTopicDrill}/>}

      {/* TAB 2: Study planner */}
      {tab === "Study planner" && data && (
        <div className="space-y-5">
          <div className="ef-surface p-5 grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
            <div>
              <label className="block text-xs font-semibold text-[var(--ef-muted)] mb-1.5">
                Choose a level
              </label>
              <div className="inline-flex rounded-xl border border-[var(--ef-line)] p-0.5 bg-[var(--st-background-color)]">
                {(["unit", "subtopic"] as const).map((lv) => (
                  <button
                    key={lv}
                    aria-pressed={level===lv}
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
                <span className="font-semibold">Number to study</span>
                <span className="font-mono font-bold text-[var(--st-text-color)]">
                  {currentBudget} / {Math.max(rows.length, currentBudget)}
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={Math.max(1, rows.length)} aria-label="Topics to study"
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

          <div className={styles.list} aria-busy={loading}>
            {rows.map(r=><article className={styles.reference} key={r.id}>
              <div>
                <small>#{r.rank} · {r.subject_name || r.subject} · {r.status}</small>
                <h3>{r.name || r.id}</h3>
                <p>{r.mean.toFixed(2)} Q/cycle · {r.latest} latest · {r.playable} available · {r.missed_q} missed</p>
                <p>{r.gap_tier==="HIGH_YIELD_GAP" ? "High priority for revision" : !r.attempted ? "Not yet tested" :
                    r.shrunk_mastery!=null ? Math.round(r.shrunk_mastery*100)+"% estimated mastery" : ""}</p>
              </div>
              <div className={styles.actions}>
                <Link href={"/guide?mode=Notes&topic="+encodeURIComponent(r.name || r.id)}><Sparkles size={15}/>Tutor</Link>
                <button disabled={loading || launching || !r.playable} onClick={()=>launchTopicDrill(r.id,r.subject)}>Practise <ChevronRight size={14}/></button>
              </div>
            </article>)}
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

      {(tab==="Missing from booklets" || tab==="Common confusing options") && data && (()=>{
        const gaps=tab==="Missing from booklets";
        const entries=gaps ? filteredBlindSpots : filteredWatchlist;
        const changeSubject=gaps ? setBlindSubject : setWatchSubject;
        const changeQuery=gaps ? setBlindQuery : setWatchQuery;
        return <>
          <div className={styles.filters}>
            <label><Search size={17}/><input type="search" value={gaps?blindQuery:watchQuery}
              aria-label={gaps?"Search booklet blind spots":"Search watchlist entries"} placeholder="Find a topic or unit"
              onChange={e=>changeQuery(e.target.value)}/></label>
            <select aria-label="Filter entries by subject" value={gaps?blindSubject:watchSubject} onChange={e=>changeSubject(e.target.value)}>
              <option value="ALL">All subjects</option>
              {subjects.map(s=><option key={s.subject_id} value={s.subject_id}>{s.subject_name}</option>)}
            </select>
            {!gaps && <button disabled={launching} onClick={launchWatchlist}><Layers size={15}/>Practise all traps</button>}
          </div>
          <p className={styles.help}>{entries.length} matching entries</p>
          <div className={styles.list}>
            {entries.map((r,i)=>{
              const id=String(r.unit_id || "");
              const title=String(r.entity_or_theme || r.entity || unitTitles.get(id) || "Topic");
              return <article className={styles.reference} key={i}>
                <div><small>{subjectTitles.get(String(r.subject_id)) || String(r.subject_id || "")} · {gaps ? String(r.item_type || "").replaceAll("_"," ").toLowerCase() : "Tier "+String(r.subtopic_tier || "—")}</small>
                  <h3>{title}</h3>
                  <p>{unitTitles.get(id) || id} {topicTitles.get(String(r.subtopic_id))}</p>
                  <p>{gaps ? "Signal "+String(r.signal_strength ?? "—")+" · "+String(r.booklet_mentions ?? 0)+" booklet mentions" :
                    String(r.distractor_appearances ?? 0)+" appearances · "+String(r.cycles_seen || r.exam_cycle || "").replaceAll("_reexam"," re-exam").replaceAll(",",", ")}</p>
                </div>
                <div className={styles.actions}><Link href={"/guide?mode=Notes&topic="+encodeURIComponent(title)}><BookOpen size={16}/>Notes</Link></div>
              </article>;
            })}
            {!entries.length && <div className={styles.empty}>No entries found. <button className="ef-btn-secondary" onClick={()=>{changeQuery("");changeSubject("ALL");}}>Clear filters</button></div>}
          </div>
        </>;
      })()}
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
