"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Flag,
  Network,
  SkipForward,
  Sparkles,
  XCircle,
} from "lucide-react";
import { api } from "@/lib/api";
import type { PracticeSession, QuestionCard, SubmitSessionResponse } from "@/lib/types";

interface ExamRunnerProps {
  session: PracticeSession;
  onExit: () => void;
  onCompleted?: (result: SubmitSessionResponse) => void;
}

const CONFIDENCE_LEVELS = [
  { id: "SURE", label: "Sure" },
  { id: "FIFTY_FIFTY", label: "50-50" },
  { id: "GUESS", label: "Guess" },
];

export function ExamRunner({ session, onExit, onCompleted }: ExamRunnerProps) {
  const questions = session.questions;
  const total = questions.length;
  const isLearn = !session.timed && session.mode !== "RECONSTRUCTED_MOCK";

  const [idx, setIdx] = useState(0);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [marked, setMarked] = useState<Record<string, boolean>>({});
  const [visited, setVisited] = useState<Record<string, boolean>>(() =>
    questions[0] ? { [questions[0].question_id]: true } : {}
  );
  const [struck, setStruck] = useState<Record<string, string[]>>({});
  const [confidence, setConfidence] = useState<Record<string, string>>({});
  const [checked, setChecked] = useState<Record<string, boolean>>({});
  const [bookmarked, setBookmarked] = useState<Record<string, boolean>>({});
  const [timeSpent, setTimeSpent] = useState<Record<string, number>>({});
  const [elapsedSec, setElapsedSec] = useState(0);
  const [paletteOpen, setPaletteOpen] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [confirmSubmit, setConfirmSubmit] = useState(false);
  const [report, setReport] = useState<SubmitSessionResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [connected, setConnected] = useState<Record<string, Record<string, unknown>[]>>({});
  const [loadingConn, setLoadingConn] = useState(false);

  const lastTickRef = useRef<number>(Date.now());
  const currentQ: QuestionCard | undefined = questions[idx];

  // Mark current question visited + accumulate per-question seconds cleanly
  useEffect(() => {
    if (!currentQ) return;
    setVisited((prev) => (prev[currentQ.question_id] ? prev : { ...prev, [currentQ.question_id]: true }));
  }, [currentQ]);

  useEffect(() => {
    if (report) return;
    const timer = setInterval(() => {
      const now = Date.now();
      const delta = Math.max(1, Math.round((now - lastTickRef.current) / 1000));
      lastTickRef.current = now;
      setElapsedSec((prev) => prev + delta);
      if (currentQ) {
        setTimeSpent((prev) => ({
          ...prev,
          [currentQ.question_id]: (prev[currentQ.question_id] || 0) + delta,
        }));
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [currentQ, report]);

  // Debounced 15s background draft autosave (non-blocking)
  useEffect(() => {
    if (report || total === 0) return;
    const t = setTimeout(() => {
      api
        .saveDraft({
          session_id: session.session_id,
          mode: session.mode,
          pool: session.pool,
          subject_filter: session.subject_filter,
          question_ids: questions.map((q) => q.question_id),
          answers,
          marked: Object.keys(marked).filter((k) => marked[k]),
          struck,
          confidence,
          current_index: idx,
          elapsed_sec: elapsedSec,
          duration_limit_sec: session.duration_limit_sec,
        })
        .catch(() => {});
    }, 15000);
    return () => clearTimeout(t);
  }, [answers, marked, struck, confidence, idx, elapsedSec, report, session, questions, total]);

  const handleSubmit = useCallback(async () => {
    if (submitting || report) return;
    setSubmitting(true);
    setErrorMsg("");
    try {
      const payload = {
        session_id: session.session_id,
        mode: session.mode,
        subject_filter: session.subject_filter,
        started_at: session.started_at,
        duration_sec: elapsedSec,
        answers: questions.map((q) => ({
          question_id: q.question_id,
          selected_option: answers[q.question_id] || "",
          correct_option: q.correct_option,
          option_order: q.option_order,
          option_e_substantive: q.option_e_substantive,
          confidence_tag: confidence[q.question_id] || "NONE",
          error_tag: "NONE",
          time_spent_sec: timeSpent[q.question_id] || 0,
          struck_options: struck[q.question_id] || [],
        })),
      };
      const res = await api.submitSession(payload);
      setReport(res);
      setConfirmSubmit(false);
      onCompleted?.(res);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to submit session");
    } finally {
      setSubmitting(false);
    }
  }, [submitting, report, session, elapsedSec, questions, answers, confidence, timeSpent, struck, onCompleted]);

  // Auto-submit when timed limit reached
  useEffect(() => {
    if (session.timed && session.duration_limit_sec > 0 && elapsedSec >= session.duration_limit_sec && !report) {
      handleSubmit();
    }
  }, [elapsedSec, session.timed, session.duration_limit_sec, report, handleSubmit]);

  // Keyboard shortcuts for zero-lag CBT flow
  useEffect(() => {
    if (report || !currentQ) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const k = e.key.toUpperCase();
      if (k === "ARROWRIGHT" || k === "N") {
        setIdx((i) => Math.min(total - 1, i + 1));
      } else if (k === "ARROWLEFT" || k === "P") {
        setIdx((i) => Math.max(0, i - 1));
      } else if (k === "M") {
        setMarked((prev) => ({ ...prev, [currentQ.question_id]: !prev[currentQ.question_id] }));
      } else if (k === "S") {
        setAnswers((prev) => ({ ...prev, [currentQ.question_id]: "SKIP" }));
      } else if (["1", "2", "3", "4", "5"].includes(k)) {
        const letters = Object.keys(currentQ.options);
        const letter = letters[Number(k) - 1];
        if (letter) setAnswers((prev) => ({ ...prev, [currentQ.question_id]: letter }));
      } else if (currentQ.options[k]) {
        setAnswers((prev) => ({ ...prev, [currentQ.question_id]: k }));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [currentQ, total, report]);

  const counts = useMemo(() => {
    let answered = 0;
    let skipped = 0;
    let markedC = 0;
    let seenBlank = 0;
    for (const q of questions) {
      const sel = answers[q.question_id];
      if (marked[q.question_id]) markedC++;
      if (sel === "SKIP") skipped++;
      else if (sel) answered++;
      else if (visited[q.question_id]) seenBlank++;
    }
    return { answered, skipped, marked: markedC, seenBlank, unvisited: Math.max(0, total - answered - skipped - seenBlank) };
  }, [questions, answers, marked, visited, total]);

  const formatTimer = (sec: number) => {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  };

  const toggleStrike = (qid: string, letter: string) => {
    setStruck((prev) => {
      const cur = prev[qid] || [];
      const next = cur.includes(letter) ? cur.filter((x) => x !== letter) : [...cur, letter];
      return { ...prev, [qid]: next };
    });
  };

  const toggleBookmark = async (qid: string) => {
    const next = !bookmarked[qid];
    setBookmarked((prev) => ({ ...prev, [qid]: next }));
    try {
      await api.upsertVault({ question_id: qid, bookmarked: next });
    } catch {
      // keep optimistic UI
    }
  };

  const loadConnected = async (qid: string) => {
    if (connected[qid]) return;
    setLoadingConn(true);
    try {
      const res = await api.getConnectedConcepts(qid, 6);
      setConnected((prev) => ({ ...prev, [qid]: res.neighbors || res.edges || [] }));
    } catch {
      setConnected((prev) => ({ ...prev, [qid]: [] }));
    } finally {
      setLoadingConn(false);
    }
  };

  if (total === 0) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-8 text-center">
        <p className="text-slate-300 mb-4">No questions matched this filter combination.</p>
        <button onClick={onExit} className="px-4 py-2 rounded-lg bg-indigo-600 text-white text-sm font-medium">
          Back to Practice
        </button>
      </div>
    );
  }

  // Report Card after Submission
  if (report) {
    const s = report.summary;
    const acc = s.attempted > 0 ? Math.round((s.correct / s.attempted) * 100) : 0;
    return (
      <div className="space-y-6">
        <div className="rounded-2xl border border-slate-800 bg-[#0f172a] p-6">
          <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
            <div>
              <div className="text-xs uppercase tracking-wider text-indigo-400 font-semibold">Session Report Card</div>
              <h2 className="text-2xl font-bold text-white mt-1">
                {s.net_score.toFixed(2)} / {s.total_questions} net marks
              </h2>
              <p className="text-sm text-slate-400">
                Scaled /150: <span className="text-slate-200 font-semibold">{s.scaled_150_score}</span> · Duration{" "}
                {formatTimer(elapsedSec)}
              </p>
            </div>
            <button
              onClick={onExit}
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-medium"
            >
              Finish & Return
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            {[
              { label: "Correct", val: s.correct, cls: "text-emerald-400" },
              { label: "Wrong", val: s.wrong, cls: "text-rose-400" },
              { label: "Skipped", val: s.skipped_e, cls: "text-amber-300" },
              { label: "Blank Penalty", val: s.blank_penalized, cls: "text-orange-400" },
              { label: "Accuracy", val: `${acc}%`, cls: "text-indigo-300" },
            ].map((m) => (
              <div key={m.label} className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
                <div className="text-xs text-slate-400">{m.label}</div>
                <div className={`text-xl font-bold mt-0.5 ${m.cls}`}>{m.val}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-3">
          {questions.map((q, i) => {
            const res = report.results.find((r) => r.question_id === q.question_id);
            const ok = res?.outcome === "CORRECT";
            const skipped = res?.outcome === "SKIPPED_E";
            return (
              <details
                key={q.question_id}
                className="rounded-xl border border-slate-800 bg-[#0f172a] p-4"
                open={!ok}
              >
                <summary className="cursor-pointer flex items-center justify-between gap-3 text-sm font-medium">
                  <span className="flex items-center gap-2 text-slate-200">
                    {ok ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                    ) : (
                      <XCircle className={`w-4 h-4 shrink-0 ${skipped ? "text-amber-400" : "text-rose-400"}`} />
                    )}
                    <span>
                      Q{i + 1}. {q.stem_en.slice(0, 120)}
                      {q.stem_en.length > 120 ? "…" : ""}
                    </span>
                  </span>
                  <span className="text-xs font-mono text-slate-400 shrink-0">
                    Pick: {res?.selected_option || "—"} · Key: {q.correct_option}
                  </span>
                </summary>
                <div className="mt-3 pt-3 border-t border-slate-800/80 text-sm space-y-2">
                  <p className="text-slate-200 whitespace-pre-wrap">{q.stem_en}</p>
                  <div className="grid sm:grid-cols-2 gap-2">
                    {Object.entries(q.options).map(([letter, txt]) => {
                      const isKey = letter === q.correct_option;
                      const isPick = letter === res?.selected_option;
                      return (
                        <div
                          key={letter}
                          className={`rounded-lg px-3 py-2 border text-xs ${
                            isKey
                              ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-200"
                              : isPick
                              ? "border-rose-500/50 bg-rose-500/10 text-rose-200"
                              : "border-slate-800 bg-slate-900/50 text-slate-300"
                          }`}
                        >
                          <strong className="mr-1.5">{letter}.</strong>
                          {txt}
                        </div>
                      );
                    })}
                  </div>
                  {q.explanation_text && (
                    <div className="rounded-lg bg-slate-900/90 border border-slate-800 p-3 text-xs text-slate-300 whitespace-pre-wrap">
                      <div className="font-semibold text-indigo-300 mb-1">Explanation</div>
                      {q.explanation_text}
                    </div>
                  )}
                </div>
              </details>
            );
          })}
        </div>
      </div>
    );
  }

  const displayTime =
    session.timed && session.duration_limit_sec > 0
      ? formatTimer(session.duration_limit_sec - elapsedSec)
      : formatTimer(elapsedSec);

  const selected = currentQ ? answers[currentQ.question_id] || "" : "";
  const isChecked = currentQ ? Boolean(checked[currentQ.question_id]) : false;
  const struckList = currentQ ? struck[currentQ.question_id] || [] : [];

  return (
    <div className="space-y-4">
      {/* Sticky Top Session Bar */}
      <div className="sticky top-0 z-20 rounded-xl border border-slate-800 bg-[#0f172a]/95 backdrop-blur px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            onClick={onExit}
            className="text-xs px-2.5 py-1.5 rounded-lg border border-slate-700 hover:bg-slate-800 text-slate-300"
          >
            Exit
          </button>
          <div>
            <div className="text-xs text-slate-400">
              {session.mode.replaceAll("_", " ")} · Q {idx + 1} of {total}
            </div>
            <div className="w-40 sm:w-56 h-1.5 bg-slate-800 rounded-full mt-1 overflow-hidden">
              <div
                className="h-full bg-indigo-500 transition-all duration-150"
                style={{ width: `${Math.round(((counts.answered + counts.skipped) / total) * 100)}%` }}
              />
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 font-mono text-sm text-indigo-300">
            <Clock className="w-3.5 h-3.5" />
            <span>{displayTime}</span>
          </div>
          <button
            onClick={() => setPaletteOpen((v) => !v)}
            className="lg:hidden px-3 py-1.5 rounded-lg border border-slate-700 text-xs text-slate-200"
          >
            Palette
          </button>
          <button
            onClick={() => setConfirmSubmit(true)}
            className="px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs sm:text-sm font-medium"
          >
            Submit Test
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-sm text-rose-200">
          {errorMsg}
        </div>
      )}

      {confirmSubmit && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 flex flex-wrap items-center justify-between gap-3">
          <div className="text-sm text-amber-100">
            Submit test? <strong>{counts.answered}</strong> answered · <strong>{counts.skipped}</strong> skipped ·{" "}
            <strong>{total - counts.answered - counts.skipped}</strong> blank.
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => setConfirmSubmit(false)}
              className="px-3 py-1.5 rounded-lg border border-slate-700 text-xs text-slate-200"
            >
              Continue Practising
            </button>
            <button
              onClick={handleSubmit}
              disabled={submitting}
              className="px-4 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold disabled:opacity-50"
            >
              {submitting ? "Submitting…" : "Confirm Submit"}
            </button>
          </div>
        </div>
      )}

      {/* Main Split: Question Card + Palette */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Question Card */}
        {currentQ && (
          <div className="lg:col-span-8 rounded-2xl border border-slate-800 bg-[#0f172a] p-5 sm:p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
              <div className="flex flex-wrap items-center gap-2">
                <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 font-medium">
                  {currentQ.subject_name}
                </span>
                {currentQ.unit_name && (
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300">{currentQ.unit_name}</span>
                )}
                {currentQ.exam_cycle && <span>{currentQ.exam_cycle}</span>}
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={() => toggleBookmark(currentQ.question_id)}
                  className={`flex items-center gap-1 px-2.5 py-1 rounded-md border text-xs ${
                    bookmarked[currentQ.question_id]
                      ? "border-amber-400/50 bg-amber-500/15 text-amber-300"
                      : "border-slate-700 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  <Bookmark className="w-3.5 h-3.5" />
                  <span>{bookmarked[currentQ.question_id] ? "Saved" : "Save"}</span>
                </button>
                <button
                  onClick={() =>
                    setMarked((prev) => ({ ...prev, [currentQ.question_id]: !prev[currentQ.question_id] }))
                  }
                  className={`flex items-center gap-1 px-2.5 py-1 rounded-md border text-xs ${
                    marked[currentQ.question_id]
                      ? "border-violet-400/50 bg-violet-500/15 text-violet-300"
                      : "border-slate-700 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  <Flag className="w-3.5 h-3.5" />
                  <span>{marked[currentQ.question_id] ? "Marked" : "Mark"}</span>
                </button>
              </div>
            </div>

            <div className="text-base sm:text-[17px] leading-relaxed text-slate-100 whitespace-pre-wrap font-normal">
              {currentQ.stem_en}
            </div>

            {/* Options */}
            <div className="space-y-2.5">
              {Object.entries(currentQ.options).map(([letter, text]) => {
                const isSelected = selected === letter;
                const isStruck = struckList.includes(letter);
                const isKey = letter === currentQ.correct_option;
                let style =
                  "border-slate-800 bg-slate-900/70 hover:border-slate-600 text-slate-200";
                if (isChecked) {
                  if (isKey) style = "border-emerald-500/60 bg-emerald-500/15 text-emerald-100";
                  else if (isSelected) style = "border-rose-500/60 bg-rose-500/15 text-rose-100";
                } else if (isSelected) {
                  style = "border-indigo-500 bg-indigo-500/20 text-white ring-1 ring-indigo-500/50";
                }

                return (
                  <div key={letter} className="flex items-stretch gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        setAnswers((prev) => ({ ...prev, [currentQ.question_id]: letter }))
                      }
                      className={`flex-1 text-left px-4 py-3 rounded-xl border transition-all flex items-start gap-3 ${style} ${
                        isStruck ? "opacity-45 line-through" : ""
                      }`}
                    >
                      <span
                        className={`inline-flex items-center justify-center w-6 h-6 rounded-md text-xs font-bold shrink-0 mt-0.5 ${
                          isSelected
                            ? "bg-indigo-500 text-white"
                            : "bg-slate-800 text-slate-300"
                        }`}
                      >
                        {letter}
                      </span>
                      <span className="text-sm sm:text-[15px] leading-snug">{text}</span>
                    </button>
                    <button
                      type="button"
                      title="Strike / cross out option"
                      onClick={() => toggleStrike(currentQ.question_id, letter)}
                      className={`px-2.5 rounded-xl border text-xs transition-colors ${
                        isStruck
                          ? "border-slate-600 bg-slate-800 text-slate-200"
                          : "border-slate-800/80 text-slate-500 hover:text-slate-300 hover:border-slate-700"
                      }`}
                    >
                      ✕
                    </button>
                  </div>
                );
              })}
            </div>

            {/* Confidence & Action Row */}
            <div className="pt-2 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-1.5">
                <span className="text-xs text-slate-400 mr-1">Confidence:</span>
                {CONFIDENCE_LEVELS.map((c) => {
                  const active = confidence[currentQ.question_id] === c.id;
                  return (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() =>
                        setConfidence((prev) => ({
                          ...prev,
                          [currentQ.question_id]: active ? "NONE" : c.id,
                        }))
                      }
                      className={`px-2.5 py-1 rounded-md text-xs border ${
                        active
                          ? "border-indigo-400 bg-indigo-500/20 text-indigo-200"
                          : "border-slate-800 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {c.label}
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    setAnswers((prev) => ({ ...prev, [currentQ.question_id]: "SKIP" }))
                  }
                  className={`flex items-center gap-1 px-3 py-1.5 rounded-lg border text-xs ${
                    selected === "SKIP"
                      ? "border-amber-400/50 bg-amber-500/15 text-amber-200"
                      : "border-slate-700 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  <SkipForward className="w-3.5 h-3.5" />
                  <span>Skip</span>
                </button>
                {selected && (
                  <button
                    type="button"
                    onClick={() =>
                      setAnswers((prev) => {
                        const copy = { ...prev };
                        delete copy[currentQ.question_id];
                        return copy;
                      })
                    }
                    className="px-2.5 py-1.5 rounded-lg border border-slate-700 text-xs text-slate-400 hover:text-white"
                  >
                    Clear
                  </button>
                )}
                {isLearn && (
                  <button
                    type="button"
                    onClick={() =>
                      setChecked((prev) => ({ ...prev, [currentQ.question_id]: !prev[currentQ.question_id] }))
                    }
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600/20 border border-emerald-500/40 text-emerald-200 text-xs font-medium hover:bg-emerald-600/30"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>{isChecked ? "Hide Answer" : "Check Answer"}</span>
                  </button>
                )}
              </div>
            </div>

            {/* Instant Solution Reveal (Learn mode) */}
            {isLearn && isChecked && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
                    Correct Answer: {currentQ.correct_option}
                  </span>
                  <button
                    type="button"
                    onClick={() => loadConnected(currentQ.question_id)}
                    className="flex items-center gap-1 text-xs text-indigo-300 hover:text-indigo-200"
                  >
                    <Network className="w-3.5 h-3.5" />
                    <span>{loadingConn ? "Loading..." : "Connected Concepts"}</span>
                  </button>
                </div>

                {currentQ.explanation_structured?.core_answer ? (
                  <div className="space-y-2 text-sm text-slate-200">
                    <p>{currentQ.explanation_structured.core_answer}</p>
                    {currentQ.explanation_structured.key_facts && (
                      <ul className="list-disc pl-5 text-xs text-slate-300 space-y-1">
                        {currentQ.explanation_structured.key_facts.map((f, i) => (
                          <li key={i}>{f}</li>
                        ))}
                      </ul>
                    )}
                    {currentQ.explanation_structured.memory_hook && (
                      <div className="text-xs text-amber-200/90 bg-amber-500/10 border border-amber-500/20 rounded-md px-3 py-2">
                        <strong>Memory hook:</strong> {currentQ.explanation_structured.memory_hook}
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="text-sm text-slate-300 whitespace-pre-wrap">
                    {currentQ.explanation_text || "No detailed explanation stored for this question yet."}
                  </p>
                )}

                {connected[currentQ.question_id] && (
                  <div className="pt-2 border-t border-slate-800 text-xs text-slate-400 space-y-1">
                    <div className="font-semibold text-slate-300">Connected PYQs (Concept Graph):</div>
                    {connected[currentQ.question_id].length === 0 ? (
                      <div>No direct graph neighbors found.</div>
                    ) : (
                      connected[currentQ.question_id].slice(0, 4).map((n, i) => (
                        <div key={i} className="text-slate-300">
                          • {String(n.question_id || "")} — {String(n.stem_en || n.reason || "").slice(0, 90)}
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Navigation Footer */}
            <div className="flex items-center justify-between pt-2">
              <button
                type="button"
                disabled={idx === 0}
                onClick={() => setIdx((i) => Math.max(0, i - 1))}
                className="flex items-center gap-1.5 px-4 py-2 rounded-lg border border-slate-700 text-sm text-slate-200 disabled:opacity-40 hover:bg-slate-800"
              >
                <ChevronLeft className="w-4 h-4" />
                <span>Previous</span>
              </button>
              <span className="hidden sm:inline text-xs text-slate-500">
                Shortcuts: A–E pick · ←/→ navigate · M mark · S skip
              </span>
              {idx < total - 1 ? (
                <button
                  type="button"
                  onClick={() => setIdx((i) => Math.min(total - 1, i + 1))}
                  className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-sm font-medium text-white"
                >
                  <span>Next</span>
                  <ChevronRight className="w-4 h-4" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => setConfirmSubmit(true)}
                  className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-sm font-medium text-white"
                >
                  Review & Submit
                </button>
              )}
            </div>
          </div>
        )}

        {/* Question Palette */}
        <aside
          className={`lg:col-span-4 rounded-2xl border border-slate-800 bg-[#0f172a] p-4 space-y-4 h-fit ${
            paletteOpen ? "block" : "hidden lg:block"
          }`}
        >
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Question Palette</h3>
            <span className="text-xs text-slate-400">
              {counts.answered}/{total} done
            </span>
          </div>

          <div className="grid grid-cols-2 gap-1.5 text-[11px] text-slate-300">
            <span className="flex items-center gap-1.5">
              <i className="w-2.5 h-2.5 rounded-sm bg-emerald-500/80 inline-block" /> Answered ({counts.answered})
            </span>
            <span className="flex items-center gap-1.5">
              <i className="w-2.5 h-2.5 rounded-sm bg-violet-500/80 inline-block" /> Marked ({counts.marked})
            </span>
            <span className="flex items-center gap-1.5">
              <i className="w-2.5 h-2.5 rounded-sm bg-amber-500/70 inline-block" /> Skipped ({counts.skipped})
            </span>
            <span className="flex items-center gap-1.5">
              <i className="w-2.5 h-2.5 rounded-sm bg-rose-500/60 inline-block" /> Seen blank ({counts.seenBlank})
            </span>
          </div>

          <div className="grid grid-cols-5 sm:grid-cols-6 gap-2 max-h-[48vh] overflow-y-auto pr-1">
            {questions.map((q, i) => {
              const sel = answers[q.question_id];
              const isMarked = marked[q.question_id];
              const isVis = visited[q.question_id];
              const isCur = i === idx;

              let tile = "bg-slate-800/70 border-slate-700 text-slate-300";
              if (isMarked) tile = "bg-violet-600/25 border-violet-400/60 text-violet-200";
              else if (sel === "SKIP") tile = "bg-amber-500/20 border-amber-400/60 border-dashed text-amber-200";
              else if (sel) tile = "bg-emerald-500/20 border-emerald-400/60 text-emerald-200";
              else if (isVis) tile = "bg-rose-500/15 border-rose-400/40 text-rose-200";

              return (
                <button
                  key={q.question_id}
                  type="button"
                  onClick={() => setIdx(i)}
                  className={`h-9 rounded-lg border text-xs font-semibold transition-transform hover:-translate-y-0.5 ${tile} ${
                    isCur ? "ring-2 ring-indigo-400 ring-offset-1 ring-offset-[#0f172a]" : ""
                  }`}
                >
                  {i + 1}
                </button>
              );
            })}
          </div>
        </aside>
      </div>
    </div>
  );
}
