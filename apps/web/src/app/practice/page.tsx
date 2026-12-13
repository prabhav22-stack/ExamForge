"use client";

import { Suspense, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { BookOpen, Play, Search } from "lucide-react";
import { api } from "@/lib/api";
import type { PracticeFilters, PracticeSession } from "@/lib/types";
import { ExamRunner } from "@/components/ExamRunner";

type PracticeModeTab = "LEARN" | "TIMED" | "MOCK" | "QB" | "CA" | "FACTS";

function PracticeStudioInner() {
  const searchParams = useSearchParams();
  const drillParam = searchParams.get("drill");

  const [tab, setTab] = useState<PracticeModeTab>("LEARN");
  const [filters, setFilters] = useState<PracticeFilters | null>(null);
  const [subjectId, setSubjectId] = useState("ALL");
  const [unitId, setUnitId] = useState("ALL");
  const [examCycle, setExamCycle] = useState("");
  const [difficulty, setDifficulty] = useState("ALL");
  const [count, setCount] = useState(25);
  const [shuffleOptions, setShuffleOptions] = useState(false);
  const [session, setSession] = useState<PracticeSession | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Facts to Remember search state
  const [factQuery, setFactQuery] = useState("");
  const [facts, setFacts] = useState<Record<string, string>[]>([]);

  useEffect(() => {
    api
      .getPracticeFilters()
      .then((f) => {
        setFilters(f);
        if (f.mock_cycles[0]) setExamCycle(f.mock_cycles[0].cycle);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load filters"));
    api
      .getSettings()
      .then((s) => setShuffleOptions(s.shuffle_options))
      .catch(() => {});
  }, []);

  // Auto-launch targeted drill if ?drill=id1,id2... is present
  useEffect(() => {
    if (!drillParam) return;
    const ids = drillParam
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (!ids.length) return;
    setLoading(true);
    api
      .startSession({ mode: "TARGETED_DRILL", question_ids: ids, timed: false })
      .then(setSession)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load targeted drill"))
      .finally(() => setLoading(false));
  }, [drillParam]);

  useEffect(() => {
    if (tab !== "FACTS") return;
    const t = setTimeout(() => {
      api
        .searchQbFacts(factQuery, subjectId)
        .then((res) => setFacts(res.facts))
        .catch(() => {});
    }, 200);
    return () => clearTimeout(t);
  }, [tab, factQuery, subjectId]);

  const handleTabChange = (next: PracticeModeTab) => {
    setTab(next);
    setSubjectId("ALL");
    setUnitId("ALL");
  };

  const launch = async () => {
    setLoading(true);
    setError("");
    try {
      const pool =
        tab === "QB" ? "QB" : tab === "MOCK" ? "MOCK" : tab === "CA" ? "CA" : "PYQ";
      const timed = tab === "TIMED" || tab === "MOCK";
      const sess = await api.startSession({
        mode: tab === "TIMED" ? "TIMED_PRACTICE" : tab === "MOCK" ? "RECONSTRUCTED_MOCK" : tab === "QB" ? "QB_PRACTICE" : tab === "CA" ? "CA_PATTERN_LAB" : "DAILY_SUBJECT_DRILL",
        pool,
        subject_id: subjectId,
        unit_id: unitId,
        exam_cycle: tab === "MOCK" ? examCycle : null,
        difficulty: tab === "QB" ? difficulty : null,
        count,
        timed,
        shuffle_options: shuffleOptions,
      });
      setSession(sess);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start session");
    } finally {
      setLoading(false);
    }
  };

  if (session) {
    return <ExamRunner session={session} onExit={() => setSession(null)} />;
  }

  const activeSubjects = tab === "QB" ? filters?.qb_subjects || [] : filters?.pyq_subjects || [];
  const activeUnitsMap =
    tab === "QB" ? filters?.qb_units_by_subject || {} : filters?.pyq_units_by_subject || {};
  const activeUnits = subjectId !== "ALL" ? activeUnitsMap[subjectId] || [] : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">Practice Studio</h1>
        <p className="text-sm text-slate-400">
          Instant browser CBT runner · Zero page reruns on clicks, timers, or palette switches
        </p>
      </div>

      {/* Mode Switcher */}
      <div className="flex flex-wrap gap-2">
        {(
          [
            ["LEARN", "Learn (PYQ)"],
            ["TIMED", "Timed (PYQ)"],
            ["MOCK", "Past-Paper Mock"],
            ["QB", "EduTeria QB"],
            ["CA", "Current Affairs"],
            ["FACTS", "Facts to Remember"],
          ] as [PracticeModeTab, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            onClick={() => handleTabChange(id)}
            className={`px-3.5 py-2 rounded-xl text-sm font-medium border transition-colors ${
              tab === id
                ? "bg-indigo-600 border-indigo-500 text-white"
                : "bg-[#0f172a] border-slate-800 text-slate-300 hover:bg-slate-800"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {tab === "FACTS" ? (
        <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-5 space-y-4">
          <div className="flex flex-wrap gap-3">
            <div className="relative flex-1 min-w-56">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
              <input
                value={factQuery}
                onChange={(e) => setFactQuery(e.target.value)}
                placeholder="Search 2,176 EduTeria facts…"
                className="w-full pl-9 pr-3 py-2 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white focus:outline-none focus:border-indigo-500"
              />
            </div>
            <select
              value={subjectId}
              onChange={(e) => setSubjectId(e.target.value)}
              className="px-3 py-2 rounded-xl bg-slate-900 border border-slate-800 text-sm text-slate-200"
            >
              <option value="ALL">All subjects</option>
              {(filters?.qb_subjects || []).map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-2 max-h-[60vh] overflow-y-auto pr-1">
            {facts.map((f, i) => (
              <div key={i} className="rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-sm text-slate-200">
                <div className="flex items-center gap-2 text-xs text-indigo-300 mb-1">
                  <BookOpen className="w-3.5 h-3.5" />
                  <span>{f.subject_id || f.topic || "Fact"}</span>
                </div>
                <p>{f.fact_text || f.text || Object.values(f).join(" · ")}</p>
              </div>
            ))}
            {facts.length === 0 && (
              <p className="text-sm text-slate-400">No facts matched your query.</p>
            )}
          </div>
        </div>
      ) : (
        <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-6 space-y-5">
          {tab === "MOCK" ? (
            <div className="grid sm:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs text-slate-400 mb-1.5">BPSC Exam Paper</label>
                <select
                  value={examCycle}
                  onChange={(e) => setExamCycle(e.target.value)}
                  className="w-full px-3 py-2.5 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white"
                >
                  {(filters?.mock_cycles || []).map((m) => (
                    <option key={m.cycle} value={m.cycle}>
                      {m.cycle} ({m.count} questions)
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex items-end text-xs text-slate-400 pb-2">
                Full paper in original sequence with official BPSC −1/3 marking.
              </div>
            </div>
          ) : tab === "CA" ? (
            <div className="grid sm:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs text-slate-400 mb-1.5">CA Topic (available in 72nd Updated)</label>
                <select
                  value={unitId}
                  onChange={(e) => setUnitId(e.target.value)}
                  className="w-full px-3 py-2.5 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white"
                >
                  <option value="ALL">All available topics ({filters?.ca_total ?? 0})</option>
                  {(filters?.ca_units || []).map((u) => (
                    <option key={u.id} value={u.id}>
                      {u.label} ({u.count})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1.5">Questions</label>
                <select
                  value={count}
                  onChange={(e) => setCount(Number(e.target.value))}
                  className="w-full px-3 py-2.5 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white"
                >
                  {[10, 15, 25, 40].map((n) => (
                    <option key={n} value={n}>
                      {n} questions
                    </option>
                  ))}
                </select>
              </div>
            </div>
          ) : (
            <div className="grid sm:grid-cols-3 gap-4">
              <div>
                <label className="block text-xs text-slate-400 mb-1.5">Subject</label>
                <select
                  value={subjectId}
                  onChange={(e) => {
                    setSubjectId(e.target.value);
                    setUnitId("ALL");
                  }}
                  className="w-full px-3 py-2.5 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white"
                >
                  <option value="ALL">All subjects</option>
                  {activeSubjects.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.label} ({s.count})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs text-slate-400 mb-1.5">Unit / Topic</label>
                <select
                  value={unitId}
                  onChange={(e) => setUnitId(e.target.value)}
                  disabled={subjectId === "ALL"}
                  className="w-full px-3 py-2.5 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white disabled:opacity-50"
                >
                  <option value="ALL">All units</option>
                  {activeUnits.map((u) => (
                    <option key={u.id} value={u.id}>
                      {u.label} ({u.count})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs text-slate-400 mb-1.5">Question Count</label>
                <select
                  value={count}
                  onChange={(e) => setCount(Number(e.target.value))}
                  className="w-full px-3 py-2.5 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white"
                >
                  {[10, 20, 25, 30, 50, 75].map((n) => (
                    <option key={n} value={n}>
                      {n} questions
                    </option>
                  ))}
                </select>
              </div>

              {tab === "QB" && (filters?.qb_difficulties.length || 0) > 0 && (
                <div>
                  <label className="block text-xs text-slate-400 mb-1.5">Difficulty</label>
                  <select
                    value={difficulty}
                    onChange={(e) => setDifficulty(e.target.value)}
                    className="w-full px-3 py-2.5 rounded-xl bg-slate-900 border border-slate-800 text-sm text-white"
                  >
                    <option value="ALL">Any difficulty</option>
                    {filters?.qb_difficulties.map((d) => (
                      <option key={d} value={d}>
                        {d}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
          )}

          <div className="pt-2 flex flex-wrap items-center justify-between gap-4 border-t border-slate-800">
            <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={shuffleOptions}
                onChange={(e) => setShuffleOptions(e.target.checked)}
                className="rounded border-slate-700 bg-slate-900"
              />
              <span>Safe option shuffle (mocks stay in original order)</span>
            </label>

            <button
              onClick={launch}
              disabled={loading}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold disabled:opacity-50"
            >
              <Play className="w-4 h-4" />
              <span>{loading ? "Preparing Session…" : "Start Session"}</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default function PracticePage() {
  return (
    <Suspense fallback={<div className="text-sm text-slate-400">Loading Practice Studio…</div>}>
      <PracticeStudioInner />
    </Suspense>
  );
}
