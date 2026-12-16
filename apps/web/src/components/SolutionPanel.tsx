"use client";

import { useState } from "react";
import Link from "next/link";
import { ExternalLink, Network, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import type { QuestionCard } from "@/lib/types";

function cleanText(val?: string): string {
  const s = String(val || "").trim();
  if (!s || ["nan", "none", "external_prep"].includes(s.toLowerCase())) return "";
  return s.replace(/【[^】]*†[^】]*】/g, "").trim();
}

function previewExplanation(text: string, limit = 700): { summary: string; isLong: boolean } {
  const full = text.trim();
  if (full.length <= limit) return { summary: full, isLong: false };
  let cut = full.lastIndexOf(". ", limit);
  if (cut < limit / 2) cut = limit;
  return { summary: `${full.slice(0, cut).trimEnd()} …`, isLong: true };
}

function reasonLabel(reason: string): string {
  if (reason.startsWith("DISTRACTOR_BRIDGE:")) return `Distractor Bridge · ${reason.split(":", 2)[1]}`;
  if (reason.startsWith("SAME_BOOKLET_PAGE:")) return "Same Booklet Page";
  if (reason.startsWith("SEMANTIC_DIRECT_REPEAT:")) return `Direct Repeat · TF-IDF ${reason.split(":", 2)[1]}`;
  if (reason.startsWith("SEMANTIC_SIBLING_CONCEPT:")) return "Sibling Concept";
  if (reason === "SAME_SUBTOPIC") return "Same Subtopic";
  if (reason.startsWith("ARTICLE_ADJACENCY:")) return "Adjacent Articles";
  if (reason === "CHRONOLOGY_ADJACENT") return "Chronology Adjacent";
  return reason;
}

export function SolutionPanel({
  q,
  allowPractise = false,
  onPractiseIds,
  language = "English",
}: {
  q: QuestionCard;
  allowPractise?: boolean;
  onPractiseIds?: (ids: string[]) => void;
  language?: "English" | "Hindi" | "Both";
}) {
  const [showHindiStem, setShowHindiStem] = useState(language === "Hindi" || language === "Both");
  const [connLoading, setConnLoading] = useState(false);
  const [connData, setConnData] = useState<{
    direct_connected_pyqs?: Record<string, unknown>[];
    possible_adjacent_angles?: Record<string, unknown>[];
  } | null>(null);

  const structured = q.explanation_structured;
  const rawText = cleanText(q.explanation_text);
  const core = structured?.core_answer ? cleanText(structured.core_answer) : rawText;

  let sourceLabel = q.question_id.startsWith("QB_") ? "Question bank key" : `${q.exam_cycle} · Answer key`;
  if (cleanText(q.booklet_keys)) {
    sourceLabel = "68th BPSC · 2023 · Series A · Final key";
  }
  if (q.is_72nd_ca_counterpart && q.question_id.startsWith("CA72_")) {
    sourceLabel = `Editorial current affairs · Event ${cleanText(q.ca_event_date)}`;
  } else if (q.subject_id === "CURRENT_AFFAIRS") {
    sourceLabel += " · Historical answer at exam time";
  }
  if (cleanText(q.verified_as_of)) {
    sourceLabel += ` · Verified ${cleanText(q.verified_as_of)}`;
  }

  let heading = "Why this answer";
  if (q.subject_id === "MENTAL_ABILITY") heading = "Worked solution";
  else if (q.stem_en.toLowerCase().includes("statement")) heading = "Statement analysis";
  else if (q.subject_id === "POLITY") heading = "Governing rule";

  const { summary, isLong } = previewExplanation(core);
  const facts = Array.from(new Set((structured?.key_facts || []).map(cleanText).filter(Boolean)));
  const hook = cleanText(structured?.memory_hook);
  const optionElim = structured?.option_elimination || [];

  const loadConnected = async (open: boolean) => {
    if (!open || connData || connLoading) return;
    setConnLoading(true);
    try {
      const res = await api.getConnectedConcepts(q.question_id, 5);
      setConnData(res);
    } catch {
      setConnData({ direct_connected_pyqs: [], possible_adjacent_angles: [] });
    } finally {
      setConnLoading(false);
    }
  };

  let hostLabel = "";
  try {
    if (q.ca_source_url) {
      const u = new URL(q.ca_source_url);
      if (u.protocol === "http:" || u.protocol === "https:") {
        hostLabel = u.hostname.replace(/^www\./, "");
      }
    }
  } catch {
    hostLabel = "";
  }

  return (
    <div className="ef-surface p-5 space-y-3 text-sm">
      {structured || rawText ? (
        <>
          <h4 className="text-base font-bold">{heading}</h4>
          <p className="text-[var(--st-text-color)] leading-relaxed whitespace-pre-wrap max-w-[76ch]">{summary}</p>
          {isLong && (
            <details className="rounded-xl border border-[var(--ef-line)] px-3.5 py-2">
              <summary className="cursor-pointer font-semibold text-xs">Full explanation</summary>
              <p className="mt-2 text-sm leading-relaxed whitespace-pre-wrap text-[var(--st-text-color)]">{core}</p>
            </details>
          )}
          <div className="text-xs text-[var(--ef-muted)]">{sourceLabel} · Editorial explanation</div>

          {(facts.length > 0 || hook) && (
            <details className="rounded-xl border border-[var(--ef-line)] px-3.5 py-2">
              <summary className="cursor-pointer font-semibold text-xs">Key exam facts and memory hook</summary>
              <div className="mt-2 space-y-2 text-xs text-[var(--st-text-color)]">
                {facts.length > 0 && (
                  <ul className="list-disc pl-5 space-y-1">
                    {facts.map((f, i) => (
                      <li key={i}>{f}</li>
                    ))}
                  </ul>
                )}
                {hook && <p className="text-amber-300 font-medium">{hook}</p>}
              </div>
            </details>
          )}

          {optionElim.length > 0 && !q.option_order && (
            <details className="rounded-xl border border-[var(--ef-line)] px-3.5 py-2">
              <summary className="cursor-pointer font-semibold text-xs">Compare the other options</summary>
              <ul className="mt-2 list-disc pl-5 space-y-1 text-xs">
                {optionElim.map((e, i) => (
                  <li key={i}>{cleanText(e)}</li>
                ))}
              </ul>
            </details>
          )}
        </>
      ) : (
        <div className="text-xs text-[var(--ef-muted)]">{sourceLabel} · Explanation pending</div>
      )}

      {cleanText(q.distractor_explanation) && (
        <details className="rounded-xl border border-[var(--ef-line)] px-3.5 py-2">
          <summary className="cursor-pointer font-semibold text-xs">Why the other options are incorrect</summary>
          <p className="mt-2 text-xs whitespace-pre-wrap">{cleanText(q.distractor_explanation)}</p>
        </details>
      )}

      {cleanText(q.key_takeaway) && (
        <details className="rounded-xl border border-[var(--ef-line)] px-3.5 py-2">
          <summary className="cursor-pointer font-semibold text-xs">Key takeaway</summary>
          <p className="mt-2 text-xs whitespace-pre-wrap">{cleanText(q.key_takeaway)}</p>
        </details>
      )}

      {cleanText(q.booklet_keys) && (
        <details className="rounded-xl border border-[var(--ef-line)] px-3.5 py-2">
          <summary className="cursor-pointer font-semibold text-xs">Original booklet keys</summary>
          <p className="mt-2 text-xs font-mono">{cleanText(q.booklet_keys)}</p>
          <p className="mt-1 text-[11px] text-[var(--ef-muted)]">
            Letters refer to the original booklets. Shuffled practice uses the displayed order.
          </p>
        </details>
      )}

      {!q.question_id.startsWith("QB_") && (
        <details
          className="rounded-xl border border-[var(--ef-line)] px-3.5 py-2"
          onToggle={(e) => loadConnected((e.currentTarget as HTMLDetailsElement).open)}
        >
          <summary className="cursor-pointer font-semibold text-xs inline-flex items-center gap-1.5">
            <Network className="w-3.5 h-3.5" />
            <span>Connected Concepts &amp; Possible 72nd Angles</span>
          </summary>
          <div className="mt-2.5 space-y-2 text-xs">
            {connLoading && <div className="text-[var(--ef-muted)]">Loading concept graph…</div>}
            {connData &&
              (connData.direct_connected_pyqs || []).length === 0 &&
              (connData.possible_adjacent_angles || []).length === 0 && (
                <div className="text-[var(--ef-muted)]">No connected questions available.</div>
              )}
            {connData && (connData.direct_connected_pyqs || []).length > 0 && (
              <div className="space-y-1.5">
                <div className="font-semibold">Directly Connected PYQs</div>
                {(connData.direct_connected_pyqs || []).map((d, i) => {
                  const reasons = ((d.edge_reasons as string[]) || []).map(reasonLabel).join(" · ");
                  return (
                    <div key={i} className="border-l-2 border-[var(--st-primary-color)] pl-2.5 py-0.5">
                      <div>
                        <strong>{String(d.question_id || "")}</strong> ({String(d.exam_cycle || "PYQ")}) — {reasons}
                      </div>
                      {Boolean(d.one_line_takeaway) && (
                        <div className="text-[var(--ef-muted)]">{String(d.one_line_takeaway)}</div>
                      )}
                    </div>
                  );
                })}
                {allowPractise && onPractiseIds && (
                  <button
                    type="button"
                    onClick={() =>
                      onPractiseIds((connData.direct_connected_pyqs || []).map((x) => String(x.question_id)))
                    }
                    className="ef-btn-secondary text-xs w-full mt-2"
                  >
                    Practise Connected Set
                  </button>
                )}
              </div>
            )}
            {connData && (connData.possible_adjacent_angles || []).length > 0 && (
              <div className="space-y-1 pt-1">
                <div className="font-semibold">Possible 72nd Angles</div>
                <ul className="list-disc pl-5 space-y-1">
                  {(connData.possible_adjacent_angles || []).slice(0, 5).map((a, i) => (
                    <li key={i}>
                      <strong>{String(a.angle_title || "")}</strong> — {String(a.why_likely || "")}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </details>
      )}

      {hostLabel && (
        <div>
          <a
            href={q.ca_source_url}
            target="_blank"
            rel="noreferrer"
            className="ef-btn-secondary inline-flex items-center gap-1.5 text-xs"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            <span>Source · {hostLabel}</span>
          </a>
        </div>
      )}

      {q.booklet_label && <div className="text-xs text-[var(--ef-muted)]">{q.booklet_label}</div>}

      {q.stem_hi && showHindiStem && (
        <div className="rounded-xl border border-[var(--ef-line)] px-3.5 py-2.5 text-xs text-[var(--ef-muted)] whitespace-pre-wrap">
          <strong className="block text-[var(--st-text-color)] mb-1">Hindi Stem</strong>
          {q.stem_hi}
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2 pt-1">
        <Link
          href={`/guide?qid=${encodeURIComponent(q.question_id)}&mode=Auto`}
          className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1.5"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>Discuss with Tutor</span>
        </Link>
        <Link
          href={`/guide?qid=${encodeURIComponent(q.question_id)}&action=eliminate&mode=Notes`}
          className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1.5"
        >
          <span>How to Eliminate Options</span>
        </Link>
        {q.stem_hi && (
          <button
            type="button"
            onClick={() => setShowHindiStem((v) => !v)}
            className="ef-btn-secondary !min-h-8 !px-3 text-xs"
          >
            {showHindiStem ? "Hide Hindi stem" : "Show Hindi stem"}
          </button>
        )}
      </div>
    </div>
  );
}
