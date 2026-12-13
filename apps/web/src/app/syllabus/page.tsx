"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";

export default function SyllabusPage() {
  const [level, setLevel] = useState<"unit" | "subtopic">("unit");
  const [rows, setRows] = useState<Record<string, unknown>[]>([]);
  const [cycles, setCycles] = useState<string[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .getSyllabusPriorities(level)
      .then((res) => {
        setRows(res.rows);
        setCycles(res.cycles);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load syllabus priorities"));
  }, [level]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Syllabus & Historical Priorities</h1>
          <p className="text-sm text-slate-400">
            Empirical BPSC cycle-weighted rankings across {cycles.join(", ") || "historical cycles"}
          </p>
        </div>

        <div className="flex rounded-xl border border-slate-800 bg-[#0f172a] p-0.5 text-xs">
          {(["unit", "subtopic"] as const).map((lv) => (
            <button
              key={lv}
              onClick={() => setLevel(lv)}
              className={`px-3.5 py-1.5 rounded-lg font-medium capitalize ${
                level === lv ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              {lv}s
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="rounded-2xl border border-slate-800 bg-[#0f172a] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead className="bg-slate-900/90 text-slate-400 border-b border-slate-800">
              <tr>
                <th className="px-4 py-3">Rank</th>
                <th className="px-4 py-3">Topic</th>
                <th className="px-4 py-3">Subject</th>
                <th className="px-4 py-3">Mean / Paper</th>
                <th className="px-4 py-3">Latest</th>
                <th className="px-4 py-3">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {rows.map((r, i) => (
                <tr key={String(r.id || i)} className="hover:bg-slate-900/40">
                  <td className="px-4 py-3 font-mono text-slate-400">#{String(r.rank ?? i + 1)}</td>
                  <td className="px-4 py-3 font-medium text-white">{String(r.name || r.id)}</td>
                  <td className="px-4 py-3 text-slate-300">{String(r.subject || "")}</td>
                  <td className="px-4 py-3 font-mono text-indigo-300">
                    {typeof r.mean === "number" ? r.mean.toFixed(2) : String(r.mean || "")}
                  </td>
                  <td className="px-4 py-3 font-mono text-slate-300">{String(r.latest ?? "")}</td>
                  <td className="px-4 py-3">
                    <span
                      className={`px-2 py-0.5 rounded text-xs font-medium ${
                        r.status === "Included"
                          ? "bg-emerald-500/15 text-emerald-300"
                          : r.status === "Tied"
                          ? "bg-amber-500/15 text-amber-300"
                          : "bg-slate-800 text-slate-400"
                      }`}
                    >
                      {String(r.status || "")}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
