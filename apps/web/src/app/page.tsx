"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, BookOpen, Flame, PlayCircle, Target } from "lucide-react";
import { api } from "@/lib/api";
import type { PracticeSession, WorkspaceOverview } from "@/lib/types";
import { ExamRunner } from "@/components/ExamRunner";

export default function TodayPage() {
  const [data, setData] = useState<WorkspaceOverview | null>(null);
  const [error, setError] = useState("");
  const [activeSession, setActiveSession] = useState<PracticeSession | null>(null);
  const [launching, setLaunching] = useState(false);

  const load = () => {
    api
      .getOverview()
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load overview"));
  };

  useEffect(() => {
    load();
  }, []);

  const quickLaunch = async (pool: "PYQ" | "REVISION" | "CA", count: number) => {
    setLaunching(true);
    try {
      const sess = await api.startSession({ pool, count, timed: false });
      setActiveSession(sess);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start session");
    } finally {
      setLaunching(false);
    }
  };

  if (activeSession) {
    return (
      <ExamRunner
        session={activeSession}
        onExit={() => {
          setActiveSession(null);
          load();
        }}
      />
    );
  }

  const maxWeek = Math.max(1, data?.daily_target || 50, ...(data?.activity_7d.map((d) => d.count) || [0]));
  const pctToday = data ? Math.min(100, Math.round((data.today_count / Math.max(1, data.daily_target)) * 100)) : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Today&apos;s Workspace</h1>
          <p className="text-sm text-slate-400">
            {data ? `${data.days_left} days to 72nd BPSC Prelims · Ledger: ${data.backend_mode}` : "Loading workspace…"}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Link
            href="/practice"
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-medium"
          >
            <PlayCircle className="w-4 h-4" />
            <span>Open Practice Studio</span>
          </Link>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          Backend error: {error}. Ensure FastAPI is running on port 8000 (`uvicorn backend.api:app --port 8000`).
        </div>
      )}

      {/* Top KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Today&apos;s Goal</span>
            <Target className="w-4 h-4 text-indigo-400" />
          </div>
          <div className="text-2xl font-bold text-white mt-2">
            {data?.today_count ?? "—"} <span className="text-sm font-normal text-slate-400">/ {data?.daily_target ?? 50}</span>
          </div>
          <div className="w-full h-1.5 bg-slate-800 rounded-full mt-2 overflow-hidden">
            <div className="h-full bg-indigo-500" style={{ width: `${pctToday}%` }} />
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Active Streak</span>
            <Flame className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-2xl font-bold text-white mt-2">{data?.streak_days ?? "—"} days</div>
          <div className="text-xs text-slate-400 mt-1">{data?.week_count ?? 0} questions in 7 days</div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Due Revision</span>
            <BookOpen className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-bold text-white mt-2">{data?.due_revision_count ?? "—"}</div>
          <div className="text-xs text-slate-400 mt-1">{data?.bookmark_count ?? 0} bookmarked</div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-4">
          <div className="text-xs text-slate-400">Playable Question Pool</div>
          <div className="text-2xl font-bold text-white mt-2">
            {data ? (data.pyq_bank_size + data.qb_bank_size).toLocaleString() : "—"}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {data?.pyq_bank_size ?? 0} PYQ · {data?.qb_bank_size ?? 0} QB
          </div>
        </div>
      </div>

      {/* Quick Launch Actions */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <button
          disabled={launching}
          onClick={() => quickLaunch("PYQ", 25)}
          className="text-left rounded-2xl border border-indigo-500/30 bg-indigo-500/10 hover:bg-indigo-500/15 p-5 transition-colors"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-indigo-300">Daily PYQ Capsule</span>
            <ArrowRight className="w-4 h-4 text-indigo-300" />
          </div>
          <div className="text-lg font-semibold text-white mt-1">Start 25 PYQ Questions</div>
          <div className="text-xs text-slate-400 mt-1">Exposure-balanced sampler · Instant browser CBT</div>
        </button>

        <button
          disabled={launching || !data?.due_revision_count}
          onClick={() => quickLaunch("REVISION", 20)}
          className="text-left rounded-2xl border border-emerald-500/30 bg-emerald-500/10 hover:bg-emerald-500/15 p-5 transition-colors disabled:opacity-50"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-emerald-300">Spaced Re-drill</span>
            <ArrowRight className="w-4 h-4 text-emerald-300" />
          </div>
          <div className="text-lg font-semibold text-white mt-1">
            Revise {data?.due_revision_count ?? 0} Due Mistakes
          </div>
          <div className="text-xs text-slate-400 mt-1">Oldest due first from your Mistake Vault</div>
        </button>

        <button
          disabled={launching || !data?.fresh_ca_count}
          onClick={() => quickLaunch("CA", 15)}
          className="text-left rounded-2xl border border-amber-500/30 bg-amber-500/10 hover:bg-amber-500/15 p-5 transition-colors disabled:opacity-50"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-amber-300">Current Affairs</span>
            <ArrowRight className="w-4 h-4 text-amber-300" />
          </div>
          <div className="text-lg font-semibold text-white mt-1">
            CA Pattern Lab ({data?.fresh_ca_count ?? 0} fresh)
          </div>
          <div className="text-xs text-slate-400 mt-1">Excluded from timed score pace</div>
        </button>
      </div>

      {/* 7-Day Activity & 12-Week Heatmap */}
      <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-5 space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">Study Activity</h2>
            <p className="text-xs text-slate-400">Last 7 days & 12-week consistency</p>
          </div>
          <span className="text-xs text-slate-400">Daily goal: {data?.daily_target ?? 50}</span>
        </div>

        <div className="grid grid-cols-7 gap-3 items-end h-32 pt-4">
          {(data?.activity_7d || []).map((d) => {
            const h = Math.max(4, Math.round((d.count / maxWeek) * 100));
            return (
              <div key={d.date} className="flex flex-col items-center gap-1.5 h-full justify-end">
                <span className="text-[11px] font-mono text-slate-300">{d.count}</span>
                <div className="w-full max-w-10 bg-slate-800/80 rounded-md h-20 flex items-end overflow-hidden">
                  <div className="w-full bg-indigo-500 rounded-md transition-all" style={{ height: `${h}%` }} />
                </div>
                <span className="text-[11px] text-slate-400">{d.label}</span>
              </div>
            );
          })}
        </div>

        <details className="pt-2 border-t border-slate-800/80">
          <summary className="cursor-pointer text-xs text-slate-300 hover:text-white">
            12-week history ({data?.total_attempts ?? 0} total logged attempts)
          </summary>
          <div className="grid grid-cols-12 gap-1 mt-3">
            {(data?.activity_84d || []).map((d) => {
              const lvl =
                d.count === 0
                  ? "bg-slate-800/70"
                  : d.count >= (data?.daily_target || 50)
                  ? "bg-emerald-400"
                  : d.count >= 15
                  ? "bg-indigo-400"
                  : "bg-indigo-700";
              return (
                <div
                  key={d.date}
                  title={`${d.date}: ${d.count} questions`}
                  className={`h-3 rounded-sm ${lvl}`}
                />
              );
            })}
          </div>
        </details>
      </div>
    </div>
  );
}
