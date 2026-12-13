"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Play, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import type { PerformanceFocusResponse } from "@/lib/types";

type PerfTab = "focus" | "errors" | "history" | "coach";

export default function PerformancePage() {
  const [tab, setTab] = useState<PerfTab>("focus");
  const [pool, setPool] = useState<"PYQ" | "QB" | "CA">("PYQ");
  const [level, setLevel] = useState<"subject" | "branch" | "unit" | "subtopic">("unit");
  const [historical, setHistorical] = useState(true);
  const [data, setData] = useState<PerformanceFocusResponse | null>(null);
  const [forensics, setForensics] = useState<Record<string, unknown> | null>(null);
  const [caThemes, setCaThemes] = useState<Record<string, unknown> | null>(null);
  const [coachBrief, setCoachBrief] = useState<string>("");
  const [loadingCoach, setLoadingCoach] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setError("");
    api
      .getPerformanceFocus({ pool, level, historical })
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load performance"));
  }, [pool, level, historical]);

  useEffect(() => {
    if (tab !== "errors") return;
    api.getErrorForensics().then(setForensics).catch(() => {});
    api.getCaThemes().then(setCaThemes).catch(() => {});
  }, [tab]);

  const askCoach = async () => {
    setLoadingCoach(true);
    try {
      const res = await fetch("/api/v1/ai/executive-brief", { method: "POST" });
      if (!res.ok) {
        const b = await res.json().catch(() => ({}));
        throw new Error(b.detail || `Coach unavailable (${res.status})`);
      }
      const brief = await res.json();
      setCoachBrief(JSON.stringify(brief, null, 2));
    } catch (e) {
      setCoachBrief(e instanceof Error ? e.message : "AI Coach failed");
    } finally {
      setLoadingCoach(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Performance Intelligence</h1>
          <p className="text-sm text-slate-400">
            First-attempt accuracy, 95% Wilson intervals, retention checks & targeted drills
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {(
            [
              ["focus", "Study Focus"],
              ["errors", "Error & CA Themes"],
              ["history", "Session History"],
              ["coach", "AI Coach"],
            ] as [PerfTab, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={`px-3 py-1.5 rounded-xl text-xs sm:text-sm font-medium border ${
                tab === id
                  ? "bg-indigo-600 border-indigo-500 text-white"
                  : "bg-[#0f172a] border-slate-800 text-slate-300 hover:bg-slate-800"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {tab === "focus" && (
        <div className="space-y-4">
          <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex rounded-xl border border-slate-800 bg-slate-900 p-0.5 text-xs">
                {(["PYQ", "QB", "CA"] as const).map((p) => (
                  <button
                    key={p}
                    onClick={() => setPool(p)}
                    className={`px-3 py-1.5 rounded-lg font-medium ${
                      pool === p ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
                    }`}
                  >
                    {p}
                  </button>
                ))}
              </div>

              <select
                value={level}
                onChange={(e) => setLevel(e.target.value as typeof level)}
                className="px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-800 text-xs sm:text-sm text-white"
              >
                <option value="subject">Subject</option>
                <option value="branch">Branch</option>
                <option value="unit">Unit</option>
                <option value="subtopic">Subtopic</option>
              </select>
            </div>

            {pool === "PYQ" && (
              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={historical}
                  onChange={(e) => setHistorical(e.target.checked)}
                />
                <span>Weight by historical BPSC frequency</span>
              </label>
            )}
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0f172a] overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs sm:text-sm">
                <thead className="bg-slate-900/90 text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="px-4 py-3 font-medium">Topic</th>
                    <th className="px-4 py-3 font-medium">First-Attempt Acc</th>
                    <th className="px-4 py-3 font-medium">Wilson 95%</th>
                    <th className="px-4 py-3 font-medium">Open Errors</th>
                    <th className="px-4 py-3 font-medium">Sure / Guessed</th>
                    <th className="px-4 py-3 font-medium text-right">Drill</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {(data?.topics || []).slice(0, 40).map((t) => (
                    <tr key={t.path.join("|")} className="hover:bg-slate-900/40">
                      <td className="px-4 py-3">
                        <div className="font-medium text-white">{t.name}</div>
                        <div className="text-[11px] text-slate-400">
                          {t.subject} · {t.seen}/{t.total} seen
                        </div>
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-200">
                        {t.accuracy !== null ? `${Math.round(t.accuracy * 100)}% (${t.correct}/${t.n})` : "—"}
                      </td>
                      <td className="px-4 py-3 font-mono text-xs text-slate-400">
                        {t.low !== null && t.high !== null
                          ? `${Math.round(t.low * 100)}–${Math.round(t.high * 100)}%`
                          : "—"}
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`px-2 py-0.5 rounded text-xs font-medium ${
                            t.open > 0
                              ? "bg-rose-500/15 text-rose-300"
                              : "bg-slate-800 text-slate-400"
                          }`}
                        >
                          {t.open}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-300">
                        {t.sure} sure · {t.guessed} guess
                      </td>
                      <td className="px-4 py-3 text-right">
                        {t.drill_ids.length > 0 && (
                          <Link
                            href={`/practice?drill=${encodeURIComponent(t.drill_ids.join(","))}`}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-indigo-600/20 border border-indigo-500/40 text-indigo-300 hover:bg-indigo-600/30 text-xs"
                          >
                            <Play className="w-3 h-3" />
                            <span>Drill ({t.drill_ids.length})</span>
                          </Link>
                        )}
                      </td>
                    </tr>
                  ))}
                  {(!data || data.topics.length === 0) && (
                    <tr>
                      <td colSpan={6} className="px-4 py-8 text-center text-slate-400">
                        No topic evidence found yet. Start a Practice session to populate diagnostics.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {tab === "errors" && (
        <div className="grid md:grid-cols-2 gap-4">
          <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-5 space-y-2">
            <h2 className="text-base font-semibold text-white">Error Forensics</h2>
            <pre className="text-xs text-slate-300 bg-slate-900/80 rounded-xl p-3 overflow-x-auto max-h-96">
              {forensics ? JSON.stringify(forensics, null, 2) : "Loading forensics…"}
            </pre>
          </div>
          <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-5 space-y-2">
            <h2 className="text-base font-semibold text-white">CA Theme Analysis</h2>
            <pre className="text-xs text-slate-300 bg-slate-900/80 rounded-xl p-3 overflow-x-auto max-h-96">
              {caThemes ? JSON.stringify(caThemes, null, 2) : "Loading CA themes…"}
            </pre>
          </div>
        </div>
      )}

      {tab === "history" && (
        <div className="rounded-2xl border border-slate-800 bg-[#0f172a] overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs sm:text-sm">
              <thead className="bg-slate-900/90 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-4 py-3">Completed</th>
                  <th className="px-4 py-3">Mode</th>
                  <th className="px-4 py-3">Subject</th>
                  <th className="px-4 py-3">Correct / Total</th>
                  <th className="px-4 py-3">Net Score</th>
                  <th className="px-4 py-3">Scaled /150</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {(data?.sessions || []).map((s, i) => (
                  <tr key={i} className="hover:bg-slate-900/40">
                    <td className="px-4 py-3 text-slate-300 font-mono text-xs">
                      {String(s.completed_at || "").slice(0, 16).replace("T", " ")}
                    </td>
                    <td className="px-4 py-3 text-white">{String(s.mode || "")}</td>
                    <td className="px-4 py-3 text-slate-300">{String(s.subject_filter || "ALL")}</td>
                    <td className="px-4 py-3 font-mono text-slate-200">
                      {String(s.correct ?? 0)} / {String(s.total_questions ?? 0)}
                    </td>
                    <td className="px-4 py-3 font-mono text-indigo-300">{String(s.net_score ?? 0)}</td>
                    <td className="px-4 py-3 font-mono text-emerald-300">{String(s.scaled_150_score ?? 0)}</td>
                  </tr>
                ))}
                {(data?.sessions || []).length === 0 && (
                  <tr>
                    <td colSpan={6} className="px-4 py-8 text-center text-slate-400">
                      No completed sessions yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {tab === "coach" && (
        <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-6 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-white">AI Prescription Coach</h2>
              <p className="text-xs text-slate-400">Synthesizes an executive study brief from your ledger.</p>
            </div>
            <button
              onClick={askCoach}
              disabled={loadingCoach}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-medium disabled:opacity-50"
            >
              <Sparkles className="w-4 h-4" />
              <span>{loadingCoach ? "Generating…" : "Generate Executive Brief"}</span>
            </button>
          </div>
          {coachBrief && (
            <pre className="text-xs text-slate-200 bg-slate-900 border border-slate-800 rounded-xl p-4 overflow-x-auto whitespace-pre-wrap">
              {coachBrief}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
