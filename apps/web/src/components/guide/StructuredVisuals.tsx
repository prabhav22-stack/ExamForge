"use client";

import { AlertTriangle, Calendar, Columns3 } from "lucide-react";
import type { ChronologicalTimeline, ComparisonMatrix } from "@/lib/types";

export function ComparisonMatrixTable({ matrix }: { matrix: ComparisonMatrix }) {
  if (!matrix?.rows?.length) return null;
  const cols = Array.isArray(matrix.columns) ? matrix.columns : [];

  return (
    <section className="ef-metric-card space-y-3">
      <div className="flex items-center gap-2 text-sm font-bold">
        <Columns3 size={16} className="text-[var(--st-primary-color)]" />
        <span>{matrix.title}</span>
      </div>

      <div className="overflow-x-auto rounded-xl border border-[var(--ef-line)]">
        <table className="w-full text-left text-xs sm:text-sm">
          <thead className="bg-[var(--ef-wash)]/50 border-b border-[var(--ef-line)]">
            <tr>
              <th className="px-3 py-2 font-semibold">Aspect</th>
              {cols.map((col, idx) => (
                <th key={idx} className="px-3 py-2 font-semibold">
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--ef-line)]">
            {matrix.rows.map((row, rIdx) => (
              <tr key={rIdx}>
                <td className="px-3 py-2.5 font-semibold align-top">
                  <div>{row.aspect}</div>
                  {row.exam_trap && (
                    <div className="mt-1 inline-flex items-start gap-1 text-[11px] font-normal text-amber-300">
                      <AlertTriangle size={12} className="shrink-0 mt-0.5" />
                      <span>Trap: {row.exam_trap}</span>
                    </div>
                  )}
                </td>
                {cols.map((_, cIdx) => (
                  <td key={cIdx} className="px-3 py-2.5 align-top leading-relaxed">
                    {row.cells?.[cIdx] ?? "—"}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function ChronologicalTimelineView({
  timeline,
  onDiscussQid,
}: {
  timeline: ChronologicalTimeline;
  onDiscussQid?: (qid: string) => void;
}) {
  if (!timeline?.events?.length) return null;

  return (
    <section className="ef-metric-card space-y-3">
      <div className="flex items-center gap-2 text-sm font-bold">
        <Calendar size={16} className="text-[var(--st-primary-color)]" />
        <span>{timeline.title}</span>
      </div>

      <ol className="relative border-l border-[var(--ef-line)] ml-2 space-y-3 pl-4">
        {timeline.events.map((ev, idx) => (
          <li key={`${ev.date}-${idx}`} className="relative space-y-1">
            <span className="absolute -left-[21px] top-1.5 h-2.5 w-2.5 rounded-full bg-[var(--st-primary-color)]" />
            <div className="flex flex-wrap items-center gap-2">
              <span className="ef-badge ef-badge-accent font-mono">{ev.date}</span>
              <strong className="text-sm">{ev.title}</strong>
              {ev.ca_link_qid && (
                <button
                  type="button"
                  onClick={() => onDiscussQid?.(ev.ca_link_qid!)}
                  className="text-[11px] font-mono underline text-[var(--st-primary-color)]"
                >
                  {ev.ca_link_qid}
                </button>
              )}
            </div>
            <p className="text-xs sm:text-sm text-[var(--ef-muted)] leading-relaxed">{ev.detail}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}
