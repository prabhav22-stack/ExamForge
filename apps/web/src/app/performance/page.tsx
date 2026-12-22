"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Download, Play, Send, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import type { PerformanceFocusResponse, TopicFocusRow } from "@/lib/types";
import {
  AreaLineChart,
  HorizontalBarChart,
  MultiSeriesLineChart,
  ScatterPaceChart,
} from "@/components/Charts";

type PerfTab = "Study focus" | "Trends & pace" | "Error & CA Themes" | "AI coach" | "History";

function pct(v: number | null) {
  return v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`;
}

function rangeStr(r: TopicFocusRow) {
  return r.n ? `${pct(r.low)}–${pct(r.high)}` : "No answers";
}

function actionAdvice(r: TopicFocusRow): [string, string] {
  if (r.repeated) return ["Relearn the concept", "You missed the same question more than once. Work through the solution, then try a different question."];
  if (r.sure) return ["Check your reasoning", "You marked a wrong answer as sure. Explain why your choice failed before checking the key."];
  if (r.open > 1) return ["Review mistakes", "Review the missed questions, then test yourself again after a day."];
  if (r.open) return ["Check one miss", "One miss is a lead. Try fresh questions before treating this as a weak area."];
  if (r.guessed) return ["Check a guess", "You got the answer right by guessing. Try recalling the rule without looking at the choices."];
  if (r.blanks || r.skips) return ["Revisit unanswered questions", "Try these without a timer to distinguish pacing issues from gaps in recall."];
  if (!r.n) return ["Take a baseline", "Try a few questions here. There is no evidence of weakness yet."];
  return ["Extend your coverage", "No outstanding errors here. Try unseen questions to check transfer."];
}

export default function PerformancePage() {
  const [tab, setTab] = useState<PerfTab>("Study focus");
  const [pool, setPool] = useState<"PYQ" | "QB" | "CA">("PYQ");
  const [subjectId, setSubjectId] = useState("ALL");
  const [branchId, setBranchId] = useState("All branches");
  const [level, setLevel] = useState<"subject" | "branch" | "unit" | "subtopic">("subtopic");
  const [historical, setHistorical] = useState(false);
  const [topicView, setTopicView] = useState<"Priority order" | "Open mistakes" | "Unanswered" | "Untested">("Priority order");
  const [pickedTopicIdx, setPickedTopicIdx] = useState(0);
  const [drillKind, setDrillKind] = useState("");
  const [drillLimit, setDrillLimit] = useState(10);

  const focusKey = JSON.stringify([pool, level, subjectId, branchId, historical]);
  const [focus, setFocus] = useState<{ key: string; data: PerformanceFocusResponse }>();
  const focusData = focus?.key === focusKey ? focus.data : null;
  const [trendsData, setTrendsData] = useState<Record<string, unknown> | null>(null);
  const [explorePanel, setExplorePanel] = useState("Accuracy");
  const [errWindow, setErrWindow] = useState<number | null>(null);
  const [errSubj, setErrSubj] = useState("ALL");
  const [forensics, setForensics] = useState<Record<string, unknown> | null>(null);
  const [focusRecs, setFocusRecs] = useState<Record<string, unknown> | null>(null);
  const [caThemes, setCaThemes] = useState<Record<string, unknown> | null>(null);

  // AI Coach state
  const [execBrief, setExecBrief] = useState<Record<string, unknown> | null>(null);
  const [autopsy, setAutopsy] = useState<Record<string, unknown> | null>(null);
  const [aiBusy, setAiBusy] = useState("");
  const [chatHist, setChatHist] = useState<{ role: string; content: string }[]>([]);
  const [chatInput, setChatInput] = useState("");

  // History filters
  const [histSubj, setHistSubj] = useState("ALL");
  const [histOutcome, setHistOutcome] = useState("ALL");

  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    api
      .getPerformanceFocus({ pool, level, subject_id: subjectId, branch_id: branchId, historical })
      .then((d) => {
        if (!active) return;
        setError("");
        setFocus({ key: focusKey, data: d });
        setPickedTopicIdx(0);
      })
      .catch((e) => active && setError(e instanceof Error ? e.message : "Failed to load study focus"));
    return () => { active = false; };
  }, [focusKey, pool, level, subjectId, branchId, historical]);

  useEffect(() => {
    let active = true;
    if (tab === "Trends & pace" || tab === "History") {
      api
        .getPerformanceTrends()
        .then((d) => { if (active) setTrendsData(d); })
        .catch((e) => { if (active) setError(e instanceof Error ? e.message : "Failed to load performance trends"); });
    }
    if (tab === "Error & CA Themes") {
      Promise.all([
        api.getErrorForensics(errWindow, errSubj),
        api.getErrorFocusRecommendations(errSubj),
        api.getCaThemes(),
      ])
        .then(([f, r, c]) => {
          if (!active) return;
          setForensics(f);
          setFocusRecs(r);
          setCaThemes(c);
        })
        .catch((e) => { if (active) setError(e instanceof Error ? e.message : "Failed to load error forensics"); });
    }
    return () => { active = false; };
  }, [tab, errWindow, errSubj]);

  const rawTopics = focusData?.topics || [];
  const filteredTopics = rawTopics.filter((r) => {
    if (topicView === "Open mistakes") return r.open > 0;
    if (topicView === "Unanswered") return r.blanks > 0 || r.skips > 0;
    if (topicView === "Untested") return r.n === 0;
    return true;
  });
  const selectedTopic = filteredTopics[pickedTopicIdx] || filteredTopics[0];
  const drillOptions = selectedTopic?.drill_options || {};
  const availableDrillKinds = Object.keys(drillOptions);
  const activeDrillKind = availableDrillKinds.includes(drillKind) ? drillKind : availableDrillKinds[0] || "";
  const activeDrillIds = (activeDrillKind ? drillOptions[activeDrillKind] : []).slice(0, drillLimit);

  const downloadTopicsCsv = () => {
    const header = ["Topic", "Subject", "First answer %", "Answered", "Open", "Repeated", "Sure wrong", "Guessed", "Blank", "Skipped", "95% range", "Unseen"];
    const lines = [header.join(",")].concat(
      filteredTopics.map((r) =>
        [
          `"${r.name.replaceAll('"', '""')}"`,
          `"${r.subject_name}"`,
          r.n ? ((r.accuracy || 0) * 100).toFixed(1) : "",
          r.n,
          r.open,
          r.repeated,
          r.sure,
          r.guessed,
          r.blanks,
          r.skips,
          `"${rangeStr(r)}"`,
          r.total - r.seen,
        ].join(",")
      )
    );
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "study-focus.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const runCoachBrief = async (regen = false) => {
    setAiBusy("brief");
    setError("");
    try {
      setExecBrief(await api.aiExecutiveBrief(regen));
    } catch (e) {
      setError(e instanceof Error ? e.message : "AI Brief failed");
    } finally {
      setAiBusy("");
    }
  };

  const runAutopsy = async () => {
    setAiBusy("autopsy");
    setError("");
    try {
      setAutopsy(await api.aiMistakeAutopsy(false));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Autopsy failed");
    } finally {
      setAiBusy("");
    }
  };

  const sendChat = async (qText: string) => {
    const q = qText.trim();
    if (!q) return;
    setChatInput("");
    const prev = [...chatHist];
    setChatHist([...prev, { role: "user", content: q }]);
    setAiBusy("chat");
    try {
      const res = await api.aiAskLedger(q, prev);
      setChatHist([...prev, { role: "user", content: q }, { role: "assistant", content: res.answer }]);
    } catch (e) {
      setChatHist([
        ...prev,
        { role: "user", content: q },
        { role: "assistant", content: e instanceof Error ? e.message : "AI Coach error" },
      ]);
    } finally {
      setAiBusy("");
    }
  };

  return (
    <div className="space-y-5">
      <header className="ef-page-heading">
        <h1>Performance</h1>
        <p>Find patterns in your answers and choose what to practise next.</p>
      </header>

      {/* 5 Tabs matching st.tabs */}
      <div className="ef-sections" role="group" aria-label="Performance views">
        {(["Study focus", "Trends & pace", "Error & CA Themes", "AI coach", "History"] as PerfTab[]).map((t) => (
          <button
            key={t}
            type="button"
            aria-pressed={tab===t}
            onClick={() => setTab(t)}
            className={`pb-3 text-sm font-semibold whitespace-nowrap border-b-2 transition-colors ${
              tab === t
                ? "border-[var(--st-primary-color)] text-[var(--st-primary-color)]"
                : "border-transparent text-[var(--ef-muted)] hover:text-[var(--st-text-color)]"
            }`}
          >
            {t}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* TAB 1: STUDY FOCUS */}
      {tab === "Study focus" && (
        <div className="space-y-5">
          <div className="ef-analysis-filters grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div>
              <label htmlFor="analysis-0" className="block text-xs font-semibold mb-1.5">Question source</label>
              <select id="analysis-0"
                value={pool}
                onChange={(e) => {
                  const p = e.target.value as typeof pool;
                  setPool(p);
                  setSubjectId("ALL");
                  setBranchId("All branches");
                  if (p === "QB" && level === "unit") setLevel("subtopic");
                }}
                className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--ef-panel)] px-3 py-2 text-sm"
              >
                <option value="PYQ">Past papers</option>
                <option value="QB">QB Practice</option>
                <option value="CA">Current affairs</option>
              </select>
            </div>
            <div>
              <label htmlFor="analysis-1" className="block text-xs font-semibold mb-1.5">Subject</label>
              <select id="analysis-1"
                value={subjectId}
                onChange={(e) => {
                  setSubjectId(e.target.value);
                  setBranchId("All branches");
                }}
                className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--ef-panel)] px-3 py-2 text-sm"
              >
                <option value="ALL">All subjects</option>
                {(focusData?.subjects || []).map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="analysis-2" className="block text-xs font-semibold mb-1.5">Compare by</label>
              <select id="analysis-2"
                value={level}
                onChange={(e) => { setLevel(e.target.value as typeof level); setBranchId("All branches"); }}
                className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--ef-panel)] px-3 py-2 text-sm"
              >
                <option value="subject">Subject</option>
                <option value="branch">Branch</option>
                {pool !== "QB" && <option value="unit">Unit</option>}
                <option value="subtopic">Subtopic</option>
              </select>
            </div>
          </div>

          {subjectId !== "ALL" && (level === "unit" || level === "subtopic") && (focusData?.branches || []).length > 1 && (
            <div className="max-w-xs">
              <label htmlFor="analysis-3" className="block text-xs font-semibold mb-1">Branch</label>
              <select id="analysis-3"
                value={branchId}
                onChange={(e) => setBranchId(e.target.value)}
                className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--ef-panel)] px-3 py-2 text-sm"
              >
                <option value="All branches">All branches</option>
                {(focusData?.branches || []).map((b) => (
                  <option key={b} value={b}>
                    {b}
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Headline 4-Card Strip (.ef-performance-stats) */}
          {focusData && (
            <>
              {focusData.headline.seen===0 && <div className="ef-start"><div><strong>Start with a practice set</strong><p>Your first set will unlock accuracy, mistakes and retest results here.</p></div><Link className="ef-btn-secondary" href="/practice">Go to practice →</Link></div>}
              {focusData.headline.seen>0 && <>
              <div className="ef-performance-stats">
                <div>
                  <span>First answers</span>
                  <strong>{pct(focusData.headline.accuracy)}</strong>
                  <small>
                    {focusData.headline.correct} of {focusData.headline.n} correct
                  </small>
                </div>
                <div>
                  <span>Open mistakes</span>
                  <strong>{focusData.headline.open}</strong>
                  <small>{focusData.headline.sure} marked sure</small>
                </div>
                <div>
                  <span>Correct guesses</span>
                  <strong>{focusData.headline.guessed}</strong>
                  <small>Latest actual choice</small>
                </div>
                <div>
                  <span>Cleared on retest</span>
                  <strong>
                    {focusData.headline.recovered} / {focusData.headline.delayed}
                  </strong>
                  <small>At least 24 hours later</small>
                </div>
              </div>
              <details className="ef-breakdown">
                <summary>Coverage and accuracy details</summary>
              <p className="text-sm text-[var(--ef-muted)]">
                {focusData.headline.seen.toLocaleString()} of {focusData.headline.total.toLocaleString()} questions seen ·{" "}
                {focusData.headline.blanks} last left blank · {focusData.headline.skips} last skipped. Blanks and skips
                are excluded from accuracy.
              </p>
              {focusData.missing_label_count > 0 && (
                <p className="text-xs text-[var(--ef-muted)]">
                  {focusData.missing_label_count} questions ({focusData.unassigned_seen_count} seen) have no reliable{" "}
                  {level} label. They count above. Choose Subject to include them in the ranking.
                </p>
              )}
              </details>
              </>}
            </>
          )}

          {/* Where to Focus */}
          <div className="space-y-3">
            <h3 className="text-lg font-bold">Where to focus</h3>
            <div className="flex flex-wrap items-end justify-between gap-4">
              {pool === "PYQ" && !!focusData?.headline.seen && (
                <div className="flex gap-2 text-xs">
                  {[
                    { val: false, label: "Your mistakes" },
                    { val: true, label: "Mistakes × past frequency" },
                  ].map((opt) => (
                    <button
                      key={opt.label}
                      aria-pressed={historical===opt.val}
                      type="button"
                      onClick={() => setHistorical(opt.val)}
                      className={`px-3 py-1.5 rounded-lg border font-semibold ${
                        historical === opt.val
                          ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                          : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              )}

              <div className="flex items-center gap-2 text-xs">
                <label htmlFor="drill-length" className="font-semibold">Drill length</label>
                <select id="drill-length"
                  value={drillLimit}
                  onChange={(e) => setDrillLimit(Number(e.target.value))}
                  className="rounded-lg border border-[var(--ef-line)] bg-[var(--ef-panel)] px-2.5 py-1.5"
                >
                  {[5, 10, 15, 20].map((n) => (
                    <option key={n} value={n}>
                      Up to {n} questions
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="ef-choice-grid flex flex-wrap gap-1.5">
              {(["Priority order", "Open mistakes", "Unanswered", "Untested"] as const).map((v) => (
                <button
                  key={v}
                  type="button"
                  aria-pressed={topicView===v}
                  onClick={() => {
                    setTopicView(v);
                    setPickedTopicIdx(0);
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold border ${
                    topicView === v
                      ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                      : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                  }`}
                >
                  {v}
                </button>
              ))}
            </div>

            {filteredTopics.length > 0 && selectedTopic ? (
              <div className="space-y-4">
                <div>
                  <label htmlFor="focus-topic" className="block text-xs font-semibold mb-1">Choose a topic</label>
                  <select id="focus-topic"
                    value={pickedTopicIdx}
                    onChange={(e) => setPickedTopicIdx(Number(e.target.value))}
                    className="w-full rounded-xl border border-[var(--ef-line)] bg-[var(--ef-panel)] px-3 py-2 text-sm"
                  >
                    {filteredTopics.map((r, i) => (
                      <option key={r.path.join("|")} value={i}>
                        {i + 1}. {r.name} · {r.open} open · {r.n} answered
                      </option>
                    ))}
                  </select>
                </div>

                {/* Focus Detail Gradient Card (.st-key-focus_detail) */}
                {(() => {
                  const [act, tip] = actionAdvice(selectedTopic);
                  return (
                    <div
                      className="ef-surface p-6 space-y-3"
                      style={{
                        background: "linear-gradient(110deg, var(--ef-wash), var(--ef-panel) 80%)",
                      }}
                    >
                      <div className="text-xs font-semibold uppercase tracking-wider text-[var(--st-primary-color)]">
                        {selectedTopic.subject_name} &nbsp;/&nbsp; {act}
                      </div>
                      <h3 className="text-xl sm:text-2xl font-bold">{selectedTopic.name}</h3>
                      <p className="text-sm text-[var(--st-text-color)] max-w-[76ch]">{tip}</p>
                      {selectedTopic.n>0 && <>
                      <div className="text-xs text-[var(--ef-muted)]">
                        {selectedTopic.correct} of {selectedTopic.n} first answers correct · {selectedTopic.open} open
                        mistakes · {selectedTopic.repeated} missed repeatedly
                        {focusData?.historical_applied && selectedTopic.mean !== null
                          ? ` · ${selectedTopic.mean.toFixed(2)} historical questions per cycle`
                          : ""}
                      </div>
                      <div className="text-xs text-[var(--ef-muted)]">
                        Estimated accuracy range (95% Wilson interval) · {rangeStr(selectedTopic)}
                      </div>
                      </>}

                      {availableDrillKinds.length > 0 && (
                        <div className="pt-2 space-y-2.5">
                          <div className="flex flex-wrap gap-2">
                            {availableDrillKinds.map((dk) => (
                              <button
                                key={dk}
                                aria-pressed={activeDrillKind===dk}
                                type="button"
                                onClick={() => setDrillKind(dk)}
                                className={`px-3 py-1.5 rounded-lg text-xs font-semibold border ${
                                  activeDrillKind === dk
                                    ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                                    : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                                }`}
                              >
                                {dk} ({drillOptions[dk].length})
                              </button>
                            ))}
                          </div>
                          <div className="flex flex-wrap gap-2">
                            {activeDrillIds.length > 0 && (
                              <Link
                                href={`/practice?drill=${encodeURIComponent(activeDrillIds.join(","))}`}
                                className="ef-btn-primary inline-flex items-center gap-1.5 text-sm"
                              >
                                <Play className="w-4 h-4" />
                                <span>
                                  Practise {activeDrillIds.length} question{activeDrillIds.length === 1 ? "" : "s"}
                                </span>
                              </Link>
                            )}
                            <Link
                              href={`/guide?topic=${encodeURIComponent(selectedTopic.name)}&subject_id=${encodeURIComponent(selectedTopic.subject)}&mode=Notes`}
                              className="ef-btn-secondary inline-flex items-center gap-1.5 text-sm"
                            >
                              <Sparkles className="w-4 h-4" />
                              <span>Ask Tutor</span>
                            </Link>
                          </div>
                        </div>
                      )}

                      <details className="pt-2 border-t border-[var(--ef-line)]">
                        <summary className="cursor-pointer text-xs font-semibold">See the evidence</summary>
                        <div className="mt-3 space-y-2 text-xs">
                          <div>
                            <strong>First-answer accuracy:</strong> {pct(selectedTopic.accuracy)} · 95% Wilson range{" "}
                            {rangeStr(selectedTopic)}
                          </div>
                          <div className="text-[var(--ef-muted)]">
                            {selectedTopic.seen} of {selectedTopic.total} questions seen · {selectedTopic.skips} skipped ·{" "}
                            {selectedTopic.blanks} left blank · {selectedTopic.sure} confident misses ·{" "}
                            {selectedTopic.guessed} correct guesses
                          </div>
                          {selectedTopic.samples.length > 0 && (
                            <div className="overflow-x-auto">
                              <table className="w-full text-left text-xs mt-2">
                                <thead className="border-b border-[var(--ef-line)] text-[var(--ef-muted)]">
                                  <tr>
                                    <th className="py-1.5 pr-3">Question</th>
                                    <th className="py-1.5 pr-3">First</th>
                                    <th className="py-1.5 pr-3">Latest</th>
                                    <th className="py-1.5 pr-3">Misses</th>
                                    <th className="py-1.5">Tag</th>
                                  </tr>
                                </thead>
                                <tbody className="divide-y divide-[var(--ef-line)]">
                                  {selectedTopic.samples.map((s) => (
                                    <tr key={s.question_id}>
                                      <td className="py-1.5 pr-3 font-mono">{s.question_id}</td>
                                      <td className="py-1.5 pr-3">{s.first_answer}</td>
                                      <td className="py-1.5 pr-3">{s.latest}</td>
                                      <td className="py-1.5 pr-3">{s.misses}</td>
                                      <td className="py-1.5">{s.error_tag || "—"}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </div>
                      </details>
                    </div>
                  );
                })()}

                {/* Full Comparison Table */}
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-lg font-bold">
                      Compare {filteredTopics.length} {level}
                      {filteredTopics.length === 1 ? "" : level === "branch" ? "es" : "s"}
                    </h3>
                    <button onClick={downloadTopicsCsv} className="ef-btn-secondary text-xs inline-flex items-center gap-1.5">
                      <Download className="w-3.5 h-3.5" />
                      <span>Download topic comparison</span>
                    </button>
                  </div>
                  <div className="ef-surface overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-[var(--ef-line)] text-[var(--ef-muted)]">
                        <tr>
                          <th className="px-3 py-2.5">Topic</th>
                          <th className="px-3 py-2.5">Subject</th>
                          <th className="px-3 py-2.5">First answer</th>
                          <th className="px-3 py-2.5">Answered</th>
                          <th className="px-3 py-2.5">Open</th>
                          <th className="px-3 py-2.5">Sure wrong</th>
                          <th className="px-3 py-2.5">95% range</th>
                          <th className="px-3 py-2.5">Unseen</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--ef-line)]">
                        {filteredTopics.map((r) => (
                          <tr key={r.path.join("|")} className="hover:bg-[var(--ef-wash)]/40">
                            <td className="px-3 py-2 font-medium">{r.name}</td>
                            <td className="px-3 py-2 text-[var(--ef-muted)]">{r.subject_name}</td>
                            <td className="px-3 py-2 font-mono">{pct(r.accuracy)}</td>
                            <td className="px-3 py-2 font-mono">{r.n}</td>
                            <td className="px-3 py-2 font-mono">{r.open}</td>
                            <td className="px-3 py-2 font-mono">{r.sure}</td>
                            <td className="px-3 py-2 font-mono text-[var(--ef-muted)]">{rangeStr(r)}</td>
                            <td className="px-3 py-2 font-mono">{r.total - r.seen}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Personal Backtesting Expander */}
                <details className="ef-surface p-4 text-xs space-y-2">
                  <summary className="cursor-pointer font-semibold text-sm">
                    Did past priorities flag harder questions for me?
                  </summary>
                  <div className="pt-2 space-y-2">
                    {focusData && focusData.backtest?.days > 0 ? (
                      <div className="grid sm:grid-cols-2 gap-3">
                        <div className="ef-metric-card">
                          <div className="text-xs text-[var(--ef-muted)]">Top priorities</div>
                          <div className="text-xl font-bold mt-1">
                            {Math.round((focusData.backtest.focus_wrong / Math.max(1, focusData.backtest.focus_n)) * 100)}% missed
                          </div>
                          <div className="text-xs text-[var(--ef-muted)]">
                            {focusData.backtest.focus_wrong} of {focusData.backtest.focus_n} fresh questions
                          </div>
                        </div>
                        <div className="ef-metric-card">
                          <div className="text-xs text-[var(--ef-muted)]">Other tested topics</div>
                          <div className="text-xl font-bold mt-1">
                            {Math.round((focusData.backtest.other_wrong / Math.max(1, focusData.backtest.other_n)) * 100)}% missed
                          </div>
                          <div className="text-xs text-[var(--ef-muted)]">
                            {focusData.backtest.other_wrong} of {focusData.backtest.other_n} fresh questions
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="text-[var(--ef-muted)]">
                        No comparable days yet. Try new questions from both flagged and other previously tested topics.
                      </div>
                    )}
                  </div>
                </details>
              </div>
            ) : (
              <div className="ef-surface p-6 text-sm text-[var(--ef-muted)]">
                No matching topics. {topicView !== "Priority order" && <button className="ef-btn-secondary" onClick={() => setTopicView("Priority order")}>Show priority order</button>}
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: TRENDS & PACE */}
      {tab === "Trends & pace" && trendsData && (
        <div className="space-y-5">
          <p className="text-xs text-[var(--ef-muted)]">
            All attempts, including retries. First answers and delayed retests are on Study focus.
          </p>
          <div className="ef-surface p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <label htmlFor="trend-chart" className="text-xs font-semibold">Explore performance</label>
              <select
                id="trend-chart" value={explorePanel}
                onChange={(e) => setExplorePanel(e.target.value)}
                className="rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-1.5 text-sm"
              >
                {["Accuracy", "Subjects", "Pace", "Mistakes", "Penalties", "Coverage", "Mocks"].map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </div>

            {explorePanel === "Accuracy" && (
              <AreaLineChart
                points={((trendsData.trends as Record<string, unknown>)?.accuracy_daily as { day: string; accuracy_pct: number; count: number }[] || []).map(
                  (d) => ({ label: d.day, value: d.accuracy_pct, note: `${d.count} answers` })
                )}
              />
            )}
            {explorePanel === "Subjects" && (
              <HorizontalBarChart
                rows={((trendsData.trends as Record<string, unknown>)?.subject_scores as { subject_name: string; accuracy_pct: number; count: number }[] || []).map(
                  (s) => ({ label: s.subject_name, value: s.accuracy_pct, note: `${s.count} answers` })
                )}
              />
            )}
            {explorePanel === "Pace" && (
              <ScatterPaceChart
                points={((trendsData.trends as Record<string, unknown>)?.pace_sessions as { session_id: string; seconds: number; accuracy_pct: number; answers: number }[] || []).map(
                  (p) => ({ label: p.session_id, ...p })
                )}
              />
            )}
            {explorePanel === "Mistakes" && (
              <HorizontalBarChart
                xMax={5}
                xSuffix=""
                defaultColor="#FB7185"
                rows={((trendsData.error_tag_split as { error_tag: string; count: number }[]) || []).map((e) => ({
                  label: e.error_tag,
                  value: e.count,
                }))}
              />
            )}
            {explorePanel === "Penalties" && (
              <HorizontalBarChart
                xMax={5}
                xSuffix=" marks"
                defaultColor="#FB7185"
                rows={((trendsData.penalties as { outcome: string; marks: number }[]) || []).map((p) => ({
                  label: p.outcome,
                  value: p.marks,
                }))}
              />
            )}
            {explorePanel === "Coverage" && (
              <div className="max-h-72 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[var(--ef-line)] text-[var(--ef-muted)]">
                    <tr>
                      <th className="py-1.5 pr-3">Subject</th>
                      <th className="py-1.5 pr-3">Topic</th>
                      <th className="py-1.5 pr-3">Seen</th>
                      <th className="py-1.5 pr-3">Available</th>
                      <th className="py-1.5">Coverage %</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--ef-line)]">
                    {((trendsData.coverage_table as { subject: string; topic: string; seen: number; available: number; coverage: number }[]) || []).map(
                      (c, i) => (
                        <tr key={i}>
                          <td className="py-1.5 pr-3">{c.subject}</td>
                          <td className="py-1.5 pr-3">{c.topic}</td>
                          <td className="py-1.5 pr-3 font-mono">{c.seen}</td>
                          <td className="py-1.5 pr-3 font-mono">{c.available}</td>
                          <td className="py-1.5 font-mono">{c.coverage}%</td>
                        </tr>
                      )
                    )}
                  </tbody>
                </table>
              </div>
            )}
            {explorePanel === "Mocks" && (
              <MultiSeriesLineChart
                seriesMap={{
                  "Past papers": ((trendsData.mode_series as Record<string, { x: string; score: number }[]>)?.["Past papers"] || []),
                }}
              />
            )}
          </div>

          <div className="ef-surface p-5">
            <MultiSeriesLineChart
              title="Net scores scaled to 150"
              seriesMap={(trendsData.mode_series as Record<string, { x: string; score: number }[]>) || {}}
              targetLine={trendsData.safety_net_target as number | null}
            />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="ef-surface p-4 space-y-2">
              <strong className="text-sm">Confidence and accuracy</strong>
              <table className="w-full text-xs text-left">
                <tbody>
                  {((trendsData.guessing_tiers as Record<string, unknown>[]) || []).map((t, i) => (
                    <tr key={i} className="border-t border-[var(--ef-line)]">
                      <td className="py-1.5 font-medium">{String(t.tier || "")}</td>
                      <td className="py-1.5 font-mono">{String(t.attempted ?? 0)}</td>
                      <td className="py-1.5 font-mono text-right">{String(t.accuracy_pct ?? 0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="ef-surface p-4 space-y-2">
              <strong className="text-sm">Error-Tag Split</strong>
              <table className="w-full text-xs text-left">
                <tbody>
                  {((trendsData.error_tag_split as { error_tag: string; count: number; penalty_marks: number }[]) || []).map((e, i) => (
                    <tr key={i} className="border-t border-[var(--ef-line)]">
                      <td className="py-1.5">{e.error_tag}</td>
                      <td className="py-1.5 font-mono">{e.count}</td>
                      <td className="py-1.5 font-mono text-right">-{e.penalty_marks}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="ef-surface p-4 space-y-2">
              <strong className="text-sm">Pacing</strong>
              {(() => {
                const pf = (trendsData.pacing_fatigue as Record<string, unknown>) || {};
                return (
                  <div className="space-y-1">
                    <div className="text-xs text-[var(--ef-muted)]">Rushed Mistakes (&lt;12s &amp; Wrong)</div>
                    <div className="text-xl font-bold">
                      {String(pf.rushed_mistake_count ?? 0)} ({String(pf.rushed_error_rate_pct ?? 0)}%)
                    </div>
                  </div>
                );
              })()}
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: ERROR & CA THEMES */}
      {tab === "Error & CA Themes" && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex gap-1.5">
              {[
                { label: "All Time", val: null },
                { label: "Last 7 Days", val: 7 },
                { label: "Last 14 Days", val: 14 },
              ].map((w) => (
                <button
                  key={w.label}
                  type="button"
                  onClick={() => setErrWindow(w.val)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold border ${
                    errWindow === w.val
                      ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                      : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                  }`}
                >
                  {w.label}
                </button>
              ))}
            </div>
            <select
              value={errSubj}
              onChange={(e) => setErrSubj(e.target.value)}
              className="rounded-xl border border-[var(--ef-line)] bg-[var(--ef-panel)] px-3 py-1.5 text-sm"
            >
              <option value="ALL">All subjects</option>
              {(focusData?.subjects || []).map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>

          {forensics && (
            <>
              <h4 className="font-bold text-base">Patterns in your mistakes</h4>
              {(() => {
                const elim = (forensics.elimination_forensics as Record<string, number>) || {};
                const wrongTot = Number(forensics.total_wrong || 0) + Number(forensics.total_blank_penalized || 0);
                const clusters = (forensics.behavioral_clusters as {
                  cluster_id: string;
                  label: string;
                  count: number;
                  marks_lost: number;
                  question_ids: string[];
                  recommended_fix: string;
                }[]) || [];
                const evRows = (forensics.mark_ev_table as {
                  tier: string;
                  attempted: number;
                  correct: number;
                  wrong: number;
                  accuracy: number;
                  expected_mark_yield: number;
                  breakeven_accuracy: number;
                  should_skip_e: boolean;
                  net_gain_vs_skip_e: number;
                }[]) || [];
                return (
                  <div className="space-y-4">
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                      <div className="ef-metric-card">
                        <div className="text-xs text-[var(--ef-muted)]">Wrong + penalised blanks</div>
                        <div className="text-2xl font-bold mt-1">{wrongTot}</div>
                        <div className="text-xs text-rose-400">
                          -{Number(forensics.total_negative_bleed || 0).toFixed(2)} marks lost
                        </div>
                      </div>
                      <div className="ef-metric-card">
                        <div className="text-xs text-[var(--ef-muted)]">Confident misses</div>
                        <div className="text-2xl font-bold mt-1">{String(forensics.overconfident_sure_misses || 0)}</div>
                        <div className="text-xs text-[var(--ef-muted)]">needs concept re-read</div>
                      </div>
                      <div className="ef-metric-card">
                        <div className="text-xs text-[var(--ef-muted)]">Premature eliminations</div>
                        <div className="text-2xl font-bold mt-1">{elim.premature_correct_eliminations || 0}</div>
                        <div className="text-xs text-[var(--ef-muted)]">correct option struck out</div>
                      </div>
                      <div className="ef-metric-card">
                        <div className="text-xs text-[var(--ef-muted)]">50-50 conversion</div>
                        <div className="text-2xl font-bold mt-1">
                          {Math.round((elim.fifty_fifty_conversion_rate || 0) * 100)}%
                        </div>
                        <div className="text-xs text-[var(--ef-muted)]">{elim.fifty_fifty_miss_count || 0} misses</div>
                      </div>
                    </div>

                    {clusters.length > 0 && (
                      <div className="ef-surface p-5 space-y-3">
                        <h4 className="font-bold text-base">Behavioral Mistake Clusters</h4>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          {clusters.map((cl) => (
                            <div key={cl.cluster_id} className="ef-metric-card space-y-2 text-xs">
                              <div className="flex items-center justify-between gap-2">
                                <strong className="text-sm">{cl.label}</strong>
                                <span className="font-mono text-rose-400">
                                  {cl.count} miss{cl.count === 1 ? "" : "es"} · -{Number(cl.marks_lost || 0).toFixed(2)} marks
                                </span>
                              </div>
                              <p className="text-[var(--ef-muted)]">{cl.recommended_fix}</p>
                              <div className="flex flex-wrap gap-2 pt-1">
                                {cl.question_ids?.length > 0 && (
                                  <Link
                                    href={`/practice?drill=${encodeURIComponent(cl.question_ids.slice(0, 15).join(","))}`}
                                    className="ef-btn-secondary !min-h-7 !px-2.5 text-xs"
                                  >
                                    Drill ({Math.min(15, cl.question_ids.length)})
                                  </Link>
                                )}
                                {cl.question_ids?.length > 0 && (
                                  <Link
                                    href={`/guide?qid=${encodeURIComponent(cl.question_ids[0])}&mode=Auto`}
                                    className="ef-btn-secondary !min-h-7 !px-2.5 text-xs"
                                  >
                                    Review with Tutor
                                  </Link>
                                )}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {evRows.length > 0 && (
                      <div className="ef-surface p-5 space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h4 className="font-bold text-base">BPSC -1/3 Negative-Marking Yield Calibration</h4>
                          <span className="text-xs text-[var(--ef-muted)]">Breakeven: 25.0% accuracy</span>
                        </div>
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-xs">
                            <thead className="border-b border-[var(--ef-line)] text-[var(--ef-muted)]">
                              <tr>
                                <th className="py-2 pr-3">Confidence</th>
                                <th className="py-2 pr-3">Attempted</th>
                                <th className="py-2 pr-3">Accuracy</th>
                                <th className="py-2 pr-3">Expected Yield / Q</th>
                                <th className="py-2 pr-3">Recommendation</th>
                                <th className="py-2 text-right">Recoverable via Option E</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-[var(--ef-line)]">
                              {evRows.map((row) => (
                                <tr key={row.tier}>
                                  <td className="py-2 pr-3 font-medium">{row.tier}</td>
                                  <td className="py-2 pr-3 font-mono">{row.attempted}</td>
                                  <td className="py-2 pr-3 font-mono">{(row.accuracy * 100).toFixed(1)}%</td>
                                  <td className={`py-2 pr-3 font-mono ${row.expected_mark_yield < 0 ? "text-rose-400" : "text-emerald-400"}`}>
                                    {row.expected_mark_yield >= 0 ? "+" : ""}
                                    {row.expected_mark_yield.toFixed(3)}
                                  </td>
                                  <td className="py-2 pr-3">
                                    <span className={`ef-badge ${row.should_skip_e ? "ef-badge-danger" : "ef-badge-success"}`}>
                                      {row.attempted === 0 ? "No data" : row.should_skip_e ? "Skip via Option E" : "Positive yield"}
                                    </span>
                                  </td>
                                  <td className="py-2 text-right font-mono">
                                    {row.net_gain_vs_skip_e > 0 ? `+${row.net_gain_vs_skip_e.toFixed(2)}` : "0.00"}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })()}
            </>
          )}

          {focusRecs && (
            <div className="ef-surface p-5 space-y-3">
              <h4 className="font-bold text-base">Priority Units &amp; Subtopics — From Your Mistakes</h4>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[var(--ef-line)] text-[var(--ef-muted)]">
                    <tr>
                      <th className="py-2 pr-3">Unit</th>
                      <th className="py-2 pr-3">Why focus</th>
                      <th className="py-2 pr-3">Dominant trap</th>
                      <th className="py-2 text-right">Drill</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--ef-line)]">
                    {((focusRecs.top_focus_units as Record<string, unknown>[]) || []).map((u, i) => {
                      const dIds = (u.drill_question_ids as string[]) || [];
                      return (
                        <tr key={i} className="border-t border-[var(--ef-line)]">
                          <td className="py-2 pr-3 font-medium">{String(u.unit_id || "")}</td>
                          <td className="py-2 pr-3 text-[var(--ef-muted)]">{String(u.why_focus || "")}</td>
                          <td className="py-2 pr-3">{String(u.dominant_error_tag || "").replaceAll("_", " ")}</td>
                          <td className="py-2 text-right">
                            {dIds.length > 0 && (
                              <Link
                                href={`/practice?drill=${encodeURIComponent(dIds.join(","))}`}
                                className="ef-btn-secondary !min-h-7 !px-2.5 text-xs"
                              >
                                Drill ({dIds.length})
                              </Link>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {caThemes && (
            <div className="ef-surface p-5 space-y-4">
              <h4 className="font-bold text-base">Current Affairs Theme Focus</h4>
              <HorizontalBarChart
                xMax={5}
                xSuffix=" priority"
                defaultColor="#8B5CF6"
                rows={((caThemes.themes as Record<string, unknown>[]) || []).map((t) => ({
                  label: String(t.theme_label || t.theme_id || ""),
                  value: Number(t.priority_score || 0),
                  color:
                    t.priority_tier === "CRITICAL_THEME"
                      ? "#DC2626"
                      : t.priority_tier === "HIGH_FOCUS"
                      ? "#D97706"
                      : t.priority_tier === "BLINDSPOT_UNTOUCHED"
                      ? "#8B5CF6"
                      : "#059669",
                }))}
              />
            </div>
          )}
        </div>
      )}

      {/* TAB 4: AI COACH */}
      {tab === "AI coach" && (
        <div className="space-y-6">
          <div className="ef-surface p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h4 className="font-bold text-base">Section A — 3-Day Executive Prescription Brief</h4>
              <div className="flex gap-2">
                <button disabled={aiBusy === "brief"} onClick={() => runCoachBrief(false)} className="ef-btn-primary text-xs">
                  {aiBusy === "brief" ? "Generating…" : "Build a three-day plan"}
                </button>
                <button disabled={aiBusy === "brief"} onClick={() => runCoachBrief(true)} className="ef-btn-secondary text-xs">
                  Regenerate
                </button>
              </div>
            </div>
            {execBrief && (
              <div className="space-y-4">
                <div className="rounded-xl bg-emerald-500/15 border border-emerald-500/40 px-4 py-3 text-sm">
                  <strong>Readiness:</strong> {String(execBrief.readiness_headline || "")}
                </div>
                <div className="grid md:grid-cols-3 gap-4 text-xs">
                  <div className="ef-metric-card space-y-2">
                    <strong>Strengths to Protect</strong>
                    {((execBrief.strengths_to_protect as Record<string, string>[]) || []).map((s, i) => (
                      <div key={i}>
                        • <strong>{s.unit_or_theme}</strong>: {s.evidence_metric}
                      </div>
                    ))}
                  </div>
                  <div className="ef-metric-card space-y-2">
                    <strong>Top High-Yield Fixes</strong>
                    {((execBrief.priority_weaknesses as Record<string, string>[]) || []).slice(0, 3).map((w, i) => (
                      <div key={i}>
                        • <strong>{w.unit_id}</strong> ({w.expected_mark_recovery}): {w.concrete_48h_action}
                      </div>
                    ))}
                  </div>
                  <div className="ef-metric-card space-y-2">
                    <strong>Stop-Doing Habit</strong>
                    <div className="text-amber-300">
                      {String((execBrief.stop_doing_habit as Record<string, string>)?.habit || "")} →{" "}
                      {String((execBrief.stop_doing_habit as Record<string, string>)?.replacement_rule || "")}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="ef-surface p-5 space-y-4">
            <div className="flex items-center justify-between gap-3">
              <h4 className="font-bold text-base">Section B — Semantic Mistake Autopsy &amp; Elimination Forensics</h4>
              <button disabled={aiBusy === "autopsy"} onClick={runAutopsy} className="ef-btn-secondary text-xs">
                {aiBusy === "autopsy" ? "Analyzing…" : "Analyse the last 30 mistakes"}
              </button>
            </div>
            {autopsy && (
              <div className="space-y-3 text-xs">
                {((autopsy.clusters as Record<string, unknown>[]) || []).map((cl, i) => (
                  <div key={i} className="ef-metric-card space-y-1">
                    <div className="font-bold">
                      {String(cl.cluster_name)} · <code>{String(cl.pattern_type)}</code> (Freq: {String(cl.frequency)})
                    </div>
                    <div>{String(cl.why_it_happens)}</div>
                    <div className="text-[var(--ef-muted)]">Fix Rule: {String(cl.fix_rule)}</div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="ef-surface p-5 space-y-4">
            <h4 className="font-bold text-base">Section C — Ask My Ledger</h4>
            <div className="grid sm:grid-cols-2 gap-2">
              {[
                "Which 2 subjects should I pair tomorrow and why?",
                "Where am I bleeding the most -1/3 marks right now?",
                "Audit my 50-50 and Guess decisions vs Option E",
                "Build a 3-day rescue plan for my weakest unit",
              ].map((stTxt) => (
                <button
                  key={stTxt}
                  type="button"
                  onClick={() => sendChat(stTxt)}
                  className="ef-btn-secondary text-xs text-left !px-3"
                >
                  {stTxt}
                </button>
              ))}
            </div>
            {chatHist.length > 0 && (
              <div className="space-y-2.5 max-h-80 overflow-y-auto">
                {chatHist.map((m, i) => (
                  <div
                    key={i}
                    className={`rounded-xl p-3 text-xs whitespace-pre-wrap ${
                      m.role === "user"
                        ? "bg-[var(--ef-wash)] border border-[var(--st-primary-color)]/30"
                        : "bg-[var(--st-background-color)] border border-[var(--ef-line)]"
                    }`}
                  >
                    <strong className="block mb-1">{m.role === "user" ? "You" : "AI Coach"}</strong>
                    {m.content}
                  </div>
                ))}
              </div>
            )}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendChat(chatInput);
              }}
              className="flex gap-2"
            >
              <input
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Ask about your weak units, pacing, or tomorrow's plan…"
                className="flex-1 rounded-xl border border-[var(--ef-line)] bg-[var(--st-background-color)] px-3 py-2 text-sm"
              />
              <button disabled={aiBusy === "chat"} type="submit" className="ef-btn-primary inline-flex items-center gap-1.5 text-sm">
                <Send className="w-4 h-4" />
              </button>
            </form>
          </div>
        </div>
      )}

      {/* TAB 5: HISTORY */}
      {tab === "History" && (
        <div className="space-y-5">
          <div className="flex flex-wrap gap-3">
            <a href="/api/v1/settings/export-ledger-csv" className="ef-btn-secondary inline-flex items-center gap-1.5 text-xs">
              <Download className="w-3.5 h-3.5" />
              <span>Download Ledger CSV</span>
            </a>
          </div>

          <div className="ef-surface p-5 space-y-3">
            <h4 className="font-bold text-base">Completed Sessions</h4>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[var(--ef-line)] text-[var(--ef-muted)]">
                  <tr>
                    <th className="py-2 pr-3">Started</th>
                    <th className="py-2 pr-3">Mode</th>
                    <th className="py-2 pr-3">Subject</th>
                    <th className="py-2 pr-3">Correct / Total</th>
                    <th className="py-2 pr-3">Net Score</th>
                    <th className="py-2">Scaled /150</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--ef-line)]">
                  {(focusData?.sessions || []).map((s, i) => (
                    <tr key={i}>
                      <td className="py-2 pr-3 font-mono">{String(s.started_at || "").slice(0, 16).replace("T", " ")}</td>
                      <td className="py-2 pr-3">{String(s.mode || "")}</td>
                      <td className="py-2 pr-3">{String(s.subject_filter || "ALL")}</td>
                      <td className="py-2 pr-3 font-mono">
                        {String(s.correct ?? 0)} / {String(s.total_questions ?? 0)}
                      </td>
                      <td className="py-2 pr-3 font-mono">{String(s.net_score ?? 0)}</td>
                      <td className="py-2 font-mono">{String(s.scaled_150_score ?? 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {trendsData && (
            <div className="ef-surface p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="font-bold text-base">Searchable Question Ledger</h4>
                <div className="flex gap-2 text-xs">
                  <select
                    value={histSubj}
                    onChange={(e) => setHistSubj(e.target.value)}
                    className="rounded-lg border border-[var(--ef-line)] bg-[var(--st-background-color)] px-2.5 py-1"
                  >
                    <option value="ALL">All subjects</option>
                    {(focusData?.subjects || []).map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.label}
                      </option>
                    ))}
                  </select>
                  <select
                    value={histOutcome}
                    onChange={(e) => setHistOutcome(e.target.value)}
                    className="rounded-lg border border-[var(--ef-line)] bg-[var(--st-background-color)] px-2.5 py-1"
                  >
                    <option value="ALL">All outcomes</option>
                    {["CORRECT", "WRONG", "SKIPPED_E", "BLANK_PENALTY"].map((o) => (
                      <option key={o} value={o}>
                        {o}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="overflow-x-auto max-h-96">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[var(--ef-line)] text-[var(--ef-muted)]">
                    <tr>
                      <th className="py-1.5 pr-3">Question ID</th>
                      <th className="py-1.5 pr-3">Subject</th>
                      <th className="py-1.5 pr-3">Pick / Key</th>
                      <th className="py-1.5 pr-3">Outcome</th>
                      <th className="py-1.5">Tag</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--ef-line)]">
                    {((trendsData.recent_attempts as Record<string, string>[]) || [])
                      .filter((a) => (histSubj === "ALL" || a.subject_id === histSubj) && (histOutcome === "ALL" || a.outcome === histOutcome))
                      .slice(0, 100)
                      .map((a, i) => (
                        <tr key={i}>
                          <td className="py-1.5 pr-3 font-mono">{a.question_id}</td>
                          <td className="py-1.5 pr-3">{a.subject_id}</td>
                          <td className="py-1.5 pr-3 font-mono">
                            {a.selected_option || "—"} / {a.correct_option}
                          </td>
                          <td className="py-1.5 pr-3">{a.outcome}</td>
                          <td className="py-1.5">{a.error_tag}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
