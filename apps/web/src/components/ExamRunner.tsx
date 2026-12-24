"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark, Strikethrough, LayoutGrid,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Flag,
  Pause,
  SkipForward,
  Sparkles,
  XCircle,
} from "lucide-react";
import { StudyControls, useReading, Report } from "./StudyControls";
import {toast} from "sonner";
import { api } from "@/lib/api";
import type { PracticeSession, QuestionCard, SubmitSessionResponse } from "@/lib/types";
import { SessionAssessment } from "./TutorAssessment";
import { ReviewTools, Debrief } from "./ReviewTools";
import { printPaper, answerSheet } from "@/lib/paper";
import { AnswerCode, QuestionText } from "./QuestionText";
import { parseQuestion } from "@/lib/questionFormat";
import { SolutionPanel } from "@/components/SolutionPanel";
import { ErrorBoundary } from "@/components/ErrorBoundary";

function examLabel(mode:string) {
  const plan=mode.match(/^PLAN_(\d+)_(.*)$/);
  if(plan) return "Day "+Number(plan[1])+" · "+(plan[2]==="SCIENCE"?"General Science":plan[2].toLowerCase().replaceAll("_"," ").replace(/\b\w/g,c=>c.toUpperCase()));
  const labels: Record<string,string> = {
    DAILY_SUBJECT_DRILL:"Subject practice", SAME_DAY_TWO_SUBJECT:"Two-subject check",
    DAILY_MIXED_CAPSULE:"Timed mix", QB_MINI_MOCK:"Mini mock", TARGETED_DRILL:"Focused practice",
    CA_PATTERN_LAB:"Current affairs", DISTRACTOR_WATCHLIST:"Option traps",
  };
  return labels[mode] || mode.charAt(0)+mode.slice(1).toLowerCase().replaceAll("_"," ");
}

interface LocalExamDraft {
  current_index: number;
  elapsed_sec: number;
  language: "English" | "Hindi" | "Both";
  answers: Record<string, string>;
  confidence: Record<string, string>;
  struck: Record<string, string[]>;
  error_tags: Record<string, string>;
  notes: Record<string, string>;
  q_times: Record<string, number>;
  rough_work: Record<string, string>;
  highlights: Record<string, string>;
  marked: string[];
  visited: string[];
  checked: string[];
  bookmarked: string[];
  updated_at: number;
}

function draftStorageKey(sessionId: string): string {
  return `examforge.draft.${sessionId}`;
}

function readLocalDraft(sessionId: string): LocalExamDraft | null {
  if (typeof window === "undefined" || !sessionId) return null;
  try {
    const raw = window.localStorage.getItem(draftStorageKey(sessionId));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as LocalExamDraft;
    if (!parsed || typeof parsed !== "object") return null;
    return parsed;
  } catch {
    return null;
  }
}

function writeLocalDraft(sessionId: string, draft: LocalExamDraft): void {
  if (typeof window === "undefined" || !sessionId) return;
  void import("@/lib/memory").then(m=>m.backup(sessionId,draft)).catch(()=>{});
  try {
    window.localStorage.setItem(draftStorageKey(sessionId), JSON.stringify(draft));
  } catch {
    // ignore storage quota / private mode errors
  }
}

function clearLocalDraft(sessionId: string): void {
  if (typeof window === "undefined" || !sessionId) return;
  void import("@/lib/memory").then(m=>m.forget(sessionId)).catch(()=>{});
  try {
    window.localStorage.removeItem(draftStorageKey(sessionId));
  } catch {
    // ignore
  }
}

interface ExamRunnerProps {
  session: PracticeSession;
  initialLanguage?: "English" | "Hindi" | "Both";
  onExit: () => void;
  onPaused?: () => void;
  onLaunchIds?: (ids: string[]) => void;
  onCompleted?: (result: SubmitSessionResponse) => void;
}

const CONFIDENCE_LEVELS = [
  { id: "SURE", label: "Sure" },
  { id: "FIFTY_FIFTY", label: "50-50" },
  { id: "GUESS", label: "Guess" },
];

const ERROR_TAGS = ["NONE", "FACT_GAP", "CONCEPT_TRAP", "SILLY_MISTAKE", "CA_MISS"];

export function ExamRunner({
  session,
  initialLanguage = "English",
  onExit,
  onPaused,
  onLaunchIds,
  onCompleted,
}: ExamRunnerProps) {
  const questions = session.questions;
  const total = questions.length;
  const isLearn = session.instant_feedback;

  const serverDraft = session.resume;
  const draft = useMemo(() => {
    const local = readLocalDraft(session.session_id);
    if (!local) return serverDraft;
    if (!serverDraft) return local;
    const localAnswerCount = Object.keys(local.answers || {}).length;
    const serverAnswerCount = Object.keys(serverDraft.answers || {}).length;
    if (local.elapsed_sec > (serverDraft.elapsed_sec ?? 0) || localAnswerCount > serverAnswerCount) {
      return local;
    }
    return serverDraft;
  }, [session.session_id, serverDraft]);

  const flags = (ids?: string[]) => Object.fromEntries((ids || []).map((id) => [id, true]));
  const [largePrint, setLargePrint] = useState(false);
  const reading=useReading();
  const {prefs}=reading;
  const [quiet,setQuiet]=useState<boolean>();
  const [idx, setIdx] = useState(Math.min(Math.max(0, draft?.current_index ?? 0), Math.max(0, total - 1)));
  const [roughWork, setRoughWork] = useState<Record<string, string>>(draft?.rough_work || {});
  const [highlights, setHighlights] = useState<Record<string, string>>(draft?.highlights || {});
  const [saveState, setSaveState] = useState("Pending");
  const [pausing, setPausing] = useState(false);
  const saving = useRef(Promise.resolve());
  const stem = useRef<HTMLDivElement>(null);
  const autoSubmitted = useRef(false);
  const [submitFailed, setSubmitFailed] = useState(false);
  const [lang, setLang] = useState<"English" | "Hindi" | "Both">(draft?.language ?? initialLanguage);
  const [answers, setAnswers] = useState<Record<string, string>>(draft?.answers || {});
  const [marked, setMarked] = useState<Record<string, boolean>>(flags(draft?.marked));
  const [visited, setVisited] = useState<Record<string, boolean>>(() => flags(draft?.visited));
  const [struck, setStruck] = useState<Record<string, string[]>>(draft?.struck || {});
  const [confidence, setConfidence] = useState<Record<string, string>>(draft?.confidence || {});
  const [errorTags, setErrorTags] = useState<Record<string, string>>(draft?.error_tags || {});
  const [checked, setChecked] = useState<Record<string, boolean>>(flags(draft?.checked));
  const [bookmarked, setBookmarked] = useState<Record<string, boolean>>(flags(draft?.bookmarked));
  const [notes, setNotes] = useState<Record<string, string>>(draft?.notes || {});
  const [timeSpent, setTimeSpent] = useState<Record<string, number>>(draft?.q_times || {});
  const [elapsedSec, setElapsedSec] = useState(draft?.elapsed_sec || 0);
  const [paletteFilter, setPaletteFilter] = useState<"all" | "unanswered" | "marked" | "skipped" | "markedBlank" | "answered">("all");
  const [preferences, setPreferences] = useState({default_palette_expanded:true, practice_pace:false, focus_mode:false});
  useEffect(() => {
    api.getSettings().then(setPreferences).catch(() => {});
  }, []);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const paletteButton = useRef<HTMLButtonElement>(null);
  const palette = useRef<HTMLElement>(null);
  const [desktopPalette, setDesktopPalette] = useState<boolean>();
  const [range, setRange] = useState(Math.floor(idx / 25));
  const [previousIndex, setPreviousIndex] = useState(idx);
  if (idx !== previousIndex) {
    setPreviousIndex(idx);
    setRange(Math.floor(idx / 25));
  }
  useEffect(() => {
    stem.current?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }, [idx]);
  const [submitting, setSubmitting] = useState(false);
  const [confirmSubmit, setConfirmSubmit] = useState(false);
  const reviewDialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (confirmSubmit) reviewDialog.current?.showModal();
  }, [confirmSubmit]);
  const [report, setReport] = useState<SubmitSessionResponse | null>(null);
  const [solutionIndex, setSolutionIndex] = useState(0);
  const [reportFilter, setReportFilter] = useState<"ALL" | "WRONG" | "SKIPPED" | "BLANK" | "MARKED" | "CORRECT">("ALL");
  const [errorMsg, setErrorMsg] = useState("");

  const lastTickRef = useRef<number>(0);
  const currentQ: QuestionCard | undefined = questions[idx];

  // Hide sidebar while exam runner is active (exact match to app.py line 263)
  useEffect(() => {
    window.dispatchEvent(new CustomEvent("examforge:runner-state", { detail: { active: !report } }));
    return () => {
      window.dispatchEvent(new CustomEvent("examforge:runner-state", { detail: { active: false } }));
    };
  }, [report]);

  if (currentQ && !visited[currentQ.question_id]) {
    setVisited({ ...visited, [currentQ.question_id]: true });
  }

  useEffect(() => {
    if (report || pausing || submitting) return;
    lastTickRef.current = Date.now();
    const tick = () => {
      const now = Date.now();
      const delta = Math.max(0, (now - lastTickRef.current) / 1000);
      lastTickRef.current = now;
      setElapsedSec((prev) => prev + delta);
      if (currentQ) {
        setTimeSpent((prev) => ({
          ...prev,
          [currentQ.question_id]: (prev[currentQ.question_id] || 0) + delta,
        }));
      }
    };
    const timer = setInterval(tick, 1000);
    return () => { clearInterval(timer); tick(); };
  }, [currentQ, report, pausing, submitting]);

  const liveStateRef = useRef({
    idx,
    roughWork,
    highlights,
    answers,
    marked,
    visited,
    struck,
    confidence,
    errorTags,
    checked,
    bookmarked,
    notes,
    timeSpent,
    elapsedSec,
    lang,
  });
  useEffect(() => {
    liveStateRef.current = {
      idx,
      roughWork,
      highlights,
      answers,
      marked,
      visited,
      struck,
      confidence,
      errorTags,
      checked,
      bookmarked,
      notes,
      timeSpent,
      elapsedSec,
      lang,
    };
  });

  const buildLocalSnapshot = useCallback((): LocalExamDraft => {
    const enabled = (map: Record<string, boolean>) => Object.keys(map).filter((id) => map[id]);
    const st = liveStateRef.current;
    return {
      current_index: st.idx,
      elapsed_sec: st.elapsedSec,
      language: st.lang,
      answers: st.answers,
      confidence: st.confidence,
      struck: st.struck,
      error_tags: st.errorTags,
      notes: st.notes,
      q_times: st.timeSpent,
      rough_work: st.roughWork,
      highlights: st.highlights,
      marked: enabled(st.marked),
      visited: enabled(st.visited),
      checked: enabled(st.checked),
      bookmarked: enabled(st.bookmarked),
      updated_at: Date.now(),
    };
  }, []);

  useEffect(() => {
    if (report || !total) return;
    writeLocalDraft(session.session_id, buildLocalSnapshot());
  }, [
    session.session_id,
    report,
    total,
    buildLocalSnapshot,
    highlights,
    roughWork,
    answers,
    idx,
    marked,
    checked,
    visited,
    bookmarked,
    struck,
    confidence,
    notes,
    errorTags,
    lang,
  ]);

  useEffect(() => {
    if (report || !total) return;
    const syncLocal = () => writeLocalDraft(session.session_id, buildLocalSnapshot());
    const timer = setInterval(syncLocal, 5000);
    window.addEventListener("beforeunload", syncLocal);
    return () => {
      clearInterval(timer);
      window.removeEventListener("beforeunload", syncLocal);
    };
  }, [session.session_id, report, total, buildLocalSnapshot]);

  const flushDraft = useCallback(() => {
    const enabled = (map: Record<string, boolean>) => Object.keys(map).filter((id) => map[id]);
    const st = liveStateRef.current;
    setSaveState("Saving...");
    const request = saving.current.then(async () => {
      await api.saveDraft({
        session_id: session.session_id,
        mode: session.mode,
        pool: session.pool,
        subject_filter: session.subject_filter,
        started_at: session.started_at,
        timed: session.timed,
        instant_feedback: isLearn,
        enforce_blank_penalty: session.enforce_blank_penalty,
        duration_limit_sec: session.duration_limit_sec,
        question_ids: questions.map((q) => q.question_id),
        option_orders: Object.fromEntries(questions.map((q) => [q.question_id, q.option_order])),
        rough_work: st.roughWork,
        highlights: st.highlights,
        answers: st.answers,
        marked: enabled(st.marked),
        checked: enabled(st.checked),
        visited: enabled(st.visited),
        bookmarked: enabled(st.bookmarked),
        notes: st.notes,
        error_tags: st.errorTags,
        q_times: st.timeSpent,
        struck: st.struck,
        confidence: st.confidence,
        current_index: st.idx,
        elapsed_sec: st.elapsedSec,
        language: st.lang,
      });
    });
    saving.current = request.catch(() => {});
    return request.then(
      () => {
        setSaveState("Saved");
        return true;
      },
      (error) => {
        setSaveState("Save failed");
        setErrorMsg(error instanceof Error ? error.message : "Unable to save. Progress is backed up locally.");
        return false;
      }
    );
  }, [session, questions, isLearn]);

  const latestSave = useRef(flushDraft);
  useEffect(() => {
    latestSave.current = flushDraft;
  }, [flushDraft]);
  useEffect(() => {
    if (report || submitting || pausing || !total) return;
    const timer = setInterval(() => void latestSave.current(), 30000);
    return () => clearInterval(timer);
  }, [report, submitting, pausing, total]);
  useEffect(() => {
    if (report || submitting || pausing || !total) return;
    const pending = setTimeout(() => setSaveState("Pending"), 100);
    const timer = setTimeout(() => void latestSave.current(), 1200);
    return () => { clearTimeout(pending); clearTimeout(timer); };
  }, [highlights, roughWork, answers, idx, marked, checked, struck, confidence, notes, errorTags, lang, report, submitting, pausing, total]);

  const submittingRef = useRef(false);
  const handleSubmit = useCallback(async () => {
    if (submittingRef.current || report) return;
    submittingRef.current = true;
    setSubmitting(true);
    setSubmitFailed(false);
    setErrorMsg("");
    try {
      const st = liveStateRef.current;
      const payload = {
        session_id: session.session_id,
        mode: session.mode,
        subject_filter: session.subject_filter,
        started_at: session.started_at,
        duration_sec: st.elapsedSec,
        enforce_blank_penalty: session.enforce_blank_penalty,
        answers: questions.map((q) => ({
          question_id: q.question_id,
          selected_option: st.answers[q.question_id] || "",
          correct_option: q.correct_option,
          option_order: q.option_order,
          option_e_substantive: q.option_e_substantive,
          confidence_tag: st.confidence[q.question_id] || "NONE",
          error_tag: st.errorTags[q.question_id] || "NONE",
          time_spent_sec: st.timeSpent[q.question_id] || 0,
          struck_options: st.struck[q.question_id] || [],
        })),
      };
      await saving.current;
      const res = await api.submitSession(payload);
      clearLocalDraft(session.session_id);
      void import("@/lib/memory").then(m=>m.remember(session,res,st.confidence)).catch(()=>{});
      setReport(res);
      setConfirmSubmit(false);
      onCompleted?.(res);
    } catch (e) {
      setConfirmSubmit(false);
      setSubmitFailed(true);
      setErrorMsg(e instanceof Error ? e.message : "Failed to submit session");
    } finally {
      submittingRef.current = false;
      setSubmitting(false);
    }
  }, [report, session, questions, onCompleted]);

  useEffect(() => {
    if (
      session.timed &&
      session.duration_limit_sec > 0 &&
      elapsedSec >= session.duration_limit_sec &&
      !report &&
      !autoSubmitted.current
    ) {
      autoSubmitted.current = true;
      void handleSubmit();
    }
  }, [elapsedSec, session.timed, session.duration_limit_sec, report, handleSubmit]);

  useEffect(() => {
    if (paletteOpen) {
      const desktop = window.matchMedia("(min-width:1024px)");
      const dismiss = () => {
        setPaletteOpen(false);
        paletteButton.current?.focus({preventScroll:true});
      };
      const keys = (e: KeyboardEvent) => {
        if (e.key === "Escape") dismiss();
        if (e.key !== "Tab") return;
        const controls = palette.current?.querySelectorAll<HTMLElement>("button:enabled,select:enabled");
        if (!controls?.length) return;
        const first=controls[0], last=controls[controls.length-1];
        if (e.shiftKey && document.activeElement === first) {e.preventDefault();last.focus();}
        if (!e.shiftKey && document.activeElement === last) {e.preventDefault();first.focus();}
      };
      palette.current?.querySelector("button")?.focus({preventScroll:true});
      desktop.addEventListener("change", dismiss);
      window.addEventListener("keydown",keys);
      return () => {
        desktop.removeEventListener("change",dismiss);
        window.removeEventListener("keydown",keys);
      };
    }
    if (report || !currentQ || pausing || submitting || confirmSubmit) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) {
        return;
      }
      if (document.querySelector(".study-pop") || e.repeat || e.metaKey || e.ctrlKey || e.altKey || document.documentElement.dataset.shortcuts === "off") return;
      const k = e.key.toUpperCase();
      if (k === "ARROWRIGHT" || k === prefs.next) setIdx((i) => Math.min(total - 1, i + 1));
      else if (k === "ARROWLEFT" || k === prefs.previous) setIdx((i) => Math.max(0, i - 1));
      else if (k === prefs.mark) setMarked((prev) => ({ ...prev, [currentQ.question_id]: !prev[currentQ.question_id] }));
      else if (checked[currentQ.question_id]) return;
      else if (k === prefs.skip) setAnswers((prev) => ({ ...prev, [currentQ.question_id]: "SKIP" }));
      else if (["1", "2", "3", "4", "5"].includes(k)) {
        const letter = Object.keys(currentQ.options)[Number(k) - 1];
        if (letter) setAnswers((prev) => ({ ...prev, [currentQ.question_id]: letter }));
      } else if (currentQ.options[k]) {
        setAnswers((prev) => ({ ...prev, [currentQ.question_id]: k }));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [prefs, paletteOpen, currentQ, total, report, checked, pausing, submitting, confirmSubmit]);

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
    return {
      answered,
      skipped,
      marked: markedC,
      seenBlank,
      toVisit: Math.max(0, total - answered - skipped - seenBlank),
    };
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
      if(!next) toast("Bookmark removed",{action:{label:"Undo",onClick:async()=>{
        if(liveStateRef.current.bookmarked[qid]||submittingRef.current)return;
        try{
          await api.upsertVault({question_id:qid,bookmarked:true});
          setBookmarked(prev=>({...prev,[qid]:true}));
        }catch{toast.error("Could not restore bookmark.")}
      }}});
      else toast.success("Saved for revision");
    } catch {
      setBookmarked(prev => ({ ...prev, [qid]: !next }));
      setErrorMsg("Bookmark save failed. Try again.")
    }
  };

  const saveNote = async (qid: string, text: string) => {
    setNotes((prev) => ({ ...prev, [qid]: text }));
    try {
      await api.upsertVault({ question_id: qid, personal_note: text });
    } catch {
      setErrorMsg("Note save failed. Edit the note to retry.")
    }
  };

  if (total === 0) {
    return (
      <div className="ef-surface p-8 text-center space-y-4">
        <p className="text-[var(--ef-muted)]">No eligible questions matched this selection.</p>
        <button onClick={onExit} className="ef-btn-primary">
          Back to Practice
        </button>
      </div>
    );
  }

  // Post-Test Report Card (matches ui/components/report_card.py)
  if (report) {
    const s = report.summary;
    const gaps = new Map<string,number>();
    const repeats = report.results.filter(r=>r.prior_miss);
    for (const item of report.results) {
      if (item.outcome === "CORRECT") continue;
      const q = questions.find(q=>q.question_id===item.question_id);
      const topic = q?.unit_name || q?.subject_name || "Other";
      gaps.set(topic,(gaps.get(topic)||0)+1);
    }
    const focus = [...gaps].sort((a,b)=>b[1]-a[1]).slice(0,3);
    const acc = s.attempted > 0 ? Math.round((s.correct / s.attempted) * 100) : 0;
    const resMap = Object.fromEntries(report.results.map((r) => [r.question_id, r]));

    const filteredQs = questions.filter((q) => {
      const res = resMap[q.question_id];
      const out = res?.outcome || "";
      if (reportFilter === "WRONG") return out === "WRONG";
      if (reportFilter === "SKIPPED") return res?.selected_option === "SKIP";
      if (reportFilter === "BLANK") return !res?.selected_option;
      if (reportFilter === "MARKED") return Boolean(marked[q.question_id]);
      if (reportFilter === "CORRECT") return out === "CORRECT";
      return true;
    });

    return (
      <div className="space-y-6">
        <div className="ef-surface p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <div className="text-xs uppercase tracking-wider text-[var(--st-primary-color)] font-semibold">
                {examLabel(session.mode)} · Scorecard
              </div>
              <h2 className="text-2xl font-bold mt-1">
                {s.net_score.toFixed(2)} / {s.total_questions} net marks
              </h2>
              <p className="text-sm text-[var(--ef-muted)]">
                Scaled /150: <strong className="text-[var(--st-text-color)]">{s.scaled_150_score}</strong> · Time{" "}
                {formatTimer(Math.floor(elapsedSec))}
              </p>
            </div>
            <button onClick={onExit} className="ef-btn-primary">
              Return to Studio
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            {[
              { label: "Correct", val: s.correct, cls: "text-emerald-400" },
              { label: "Incorrect", val: s.wrong, cls: "text-rose-400" },
              { label: "Skipped", val: counts.skipped, cls: "text-amber-300" },
              { label: "Left blank", val: total - counts.skipped - counts.answered, cls: "text-orange-400" },
              { label: "Accuracy", val: `${acc}%`, cls: "text-[var(--st-primary-color)]" },
            ].map((m) => (
              <div key={m.label} className="ef-metric-card">
                <div className="text-xs text-[var(--ef-muted)]">{m.label}</div>
                <div className={`text-xl font-bold mt-0.5 ${m.cls}`}>{m.val}</div>
              </div>
            ))}
          </div>
        </div>

        <section className="ef-surface p-5 space-y-2">
          <h3 className="font-bold">What to focus on next</h3>
          {focus.length ? <p>Review these topics in order, then retry the questions you missed or left unanswered.</p> :
            <p>All correct. Check your guesses before moving to the next subject.</p>}
          {focus.map(([topic,n])=><p key={topic}>{topic} · {n} to review</p>)}
          {!!repeats.length && <aside className="ef-review-alert">
            Previously missed · {repeats.filter(r=>r.outcome==="CORRECT").length} of {repeats.length} corrected.
            {repeats.some(r=>r.outcome!=="CORRECT") && <span>Review again · {repeats.filter(r=>r.outcome!=="CORRECT").map(r=>"Q"+(questions.findIndex(q=>q.question_id===r.question_id)+1)).join(", ")}</span>}
          </aside>}
          <a className="ef-text-action" href={"/ledger#"+session.session_id}>View mistakes in test ledger →</a>
        </section>
        {session.mode === "DIAGNOSTIC" && (
          <ErrorBoundary title="Diagnostic report unavailable">
            <SessionAssessment sessionId={session.session_id} />
          </ErrorBoundary>
        )}
        <Debrief session={session.session_id} />
        {/* Subject-wise breakdown */}
        {report.subject_breakdown && report.subject_breakdown.length > 0 && (
          <div className="ef-surface p-5 space-y-3">
            <h3 className="font-bold text-base">Subject Breakdown</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs sm:text-sm">
                <thead className="border-b border-[var(--ef-line)] text-[var(--ef-muted)]">
                  <tr>
                    <th className="py-2 pr-4">Subject</th>
                    <th className="py-2 pr-4">Questions</th>
                    <th className="py-2 pr-4">Correct</th>
                    <th className="py-2 pr-4">Incorrect</th>
                    <th className="py-2 pr-4">Skipped</th>
                    <th className="py-2 pr-4">Blank</th>
                    <th className="py-2 text-right">Net Marks</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--ef-line)]">
                  {report.subject_breakdown.map((sb) => (
                    <tr key={sb.subject_id}>
                      <td className="py-2 pr-4 font-medium">{sb.subject_name}</td>
                      <td className="py-2 pr-4">{sb.total}</td>
                      <td className="py-2 pr-4 text-emerald-400">{sb.correct}</td>
                      <td className="py-2 pr-4 text-rose-400">{sb.wrong}</td>
                      <td className="py-2 pr-4 text-amber-300">{sb.skipped}</td>
                      <td>{sb.total - sb.correct - sb.wrong - sb.skipped}</td>
                      <td className="py-2 text-right font-mono">{sb.marks.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Filter Pills */}
        <div className="flex flex-wrap gap-2">
          {(
            [
              ["ALL", `All (${total})`],
              ["WRONG", `Incorrect (${s.wrong})`],
              ["SKIPPED", `Skipped (${counts.skipped})`],
              ["BLANK", `Blank (${total - counts.skipped - counts.answered})`],
              ["MARKED", `Marked (${counts.marked})`],
              ["CORRECT", `Correct (${s.correct})`],
            ] as [typeof reportFilter, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              aria-pressed={reportFilter===id}
              onClick={() => { setReportFilter(id); setSolutionIndex(0); }}
              className={`px-3.5 py-2 rounded-xl text-xs font-semibold border transition-colors ${
                reportFilter === id
                  ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                  : "border-[var(--ef-line)] text-[var(--ef-muted)] hover:text-[var(--st-text-color)]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Solution Explorer */}
        <div className="space-y-4">
          {filteredQs.length ? <div className="flex flex-wrap items-center gap-2">
            <button className="ef-btn-secondary" disabled={!solutionIndex} onClick={() => setSolutionIndex(i => i-1)}>Previous</button>
            <select aria-label="Choose solution" className="ef-btn-secondary min-w-0 flex-1" value={solutionIndex}
              onChange={e => setSolutionIndex(Number(e.target.value))}>
              {filteredQs.map((q,i) => <option key={q.question_id} value={i}>{i+1} of {filteredQs.length} - Q{questions.indexOf(q)+1} - {q.subject_name}</option>)}
            </select>
            <button className="ef-btn-secondary" disabled={solutionIndex+1 >= filteredQs.length} onClick={() => setSolutionIndex(i => i+1)}>Next</button>
            {onLaunchIds && <button className="ef-btn-primary" onClick={() => onLaunchIds(filteredQs.map(q => q.question_id))}>Retry these questions</button>}
          </div> : <p>No questions match this filter.</p>}
          {filteredQs.slice(solutionIndex, solutionIndex+1).map((q) => {
            const origIdx = questions.findIndex((x) => x.question_id === q.question_id);
            const res = resMap[q.question_id];
            const ok = res?.outcome === "CORRECT";
            const sk = !res?.selected_option || res.selected_option === "SKIP";
            return (
              <details key={q.question_id} className="ef-surface p-5" open>
                <summary className="cursor-pointer flex items-center justify-between gap-3 text-sm font-semibold">
                  <span className="flex items-center gap-2">
                    {ok ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                    ) : (
                      <XCircle className={`w-4 h-4 shrink-0 ${sk ? "text-amber-400" : "text-rose-400"}`} />
                    )}
                    <span>
                      Q{origIdx + 1} · {q.subject_name} · {q.stem_en.slice(0, 110)}
                      {q.stem_en.length > 110 ? "…" : ""}
                    </span>
                  </span>
                  <span className="text-xs font-mono text-[var(--ef-muted)] shrink-0">
                    Pick: {res?.selected_option || "—"} · Key: {q.correct_option} ({res?.marks ?? 0})
                  </span>
                </summary>
                <div className="mt-4 pt-4 border-t border-[var(--ef-line)] space-y-4">
                  {(lang === "English" || lang === "Both" || !q.stem_hi) && (
                    <QuestionText text={q.stem_en}/>
                  )}
                  <Report id={q.question_id}/>
                  {(lang === "Hindi" || lang === "Both") && q.stem_hi && (
                    <p className="text-sm leading-relaxed whitespace-pre-wrap text-[var(--ef-muted)]">{q.stem_hi}</p>
                  )}
                  <div className="ef-response">
                    <div>
                      <small>Your answer</small>
                      {res?.selected_option === "SKIP" ? "Explicitly skipped" : res?.selected_option
                        ? `${res.selected_option}. ${q.options[res.selected_option] || res.selected_option}`
                        : "Blank"}
                    </div>
                    <div>
                      <small>Correct answer</small>
                      {q.correct_option}. {q.options[q.correct_option] || ""}
                    </div>
                  </div>
                  <details>
                    <summary className="cursor-pointer">View all {Object.keys(q.options).length} options</summary>
                    {Object.entries(q.options).map(([key,text]) =>
                      <p key={key} className="py-2">{key}. {text} {key === q.correct_option && "(Key)"} {key === res?.selected_option && "(Your choice)"}</p>)}
                  </details>
                  <SolutionPanel q={q} allowPractise={Boolean(onLaunchIds)} onPractiseIds={onLaunchIds} language={lang} />
                  <ReviewTools q={q} session={session.session_id} language={lang} answer={res?.selected_option || ""}/>
                </div>
              </details>
            );
          })}
        </div>
      </div>
    );
  }

  // Active CBT Runner
  const parsed = parseQuestion(currentQ?.stem_en || "");
  const focus=quiet??preferences.focus_mode;
  const expanded = !focus && (desktopPalette ?? preferences.default_palette_expanded);
  const remainSec = session.timed && session.duration_limit_sec > 0 ? session.duration_limit_sec - elapsedSec : elapsedSec;
  const blanks = total - counts.answered - counts.skipped;
  const timerCls =
    session.timed && session.duration_limit_sec > 0
      ? remainSec <= 120
        ? "ef-timer-chip ef-timer-crit"
        : remainSec <= 300
        ? "ef-timer-chip ef-timer-warn"
        : "ef-timer-chip"
      : "ef-timer-chip";

  const selected = currentQ ? answers[currentQ.question_id] || "" : "";
  const isChecked = currentQ ? Boolean(checked[currentQ.question_id]) : false;
  const struckList = currentQ ? struck[currentQ.question_id] || [] : [];

  const highlightText = (text: string) => {
    const selection = currentQ ? highlights[currentQ.question_id] : "";
    if (!text || !selection || !text.includes(selection)) return text;
    const parts = text.split(selection);
    return (
      <>
        {parts.map((part, i) => (
          <span key={i}>
            {part}
            {i < parts.length - 1 && <mark>{selection}</mark>}
          </span>
        ))}
      </>
    );
  };

  const filteredPalette = questions
    .map((q, i) => ({ q, i }))
    .filter(({ q, i }) => {
      if (paletteFilter === "all" && total > 30 && Math.floor(i / 25) !== range) return false;
      const sel = answers[q.question_id];
      if (paletteFilter === "markedBlank") return !sel && marked[q.question_id];
      if (paletteFilter === "skipped") return sel === "SKIP";
      if (paletteFilter === "unanswered") return !sel;
      if (paletteFilter === "marked") return Boolean(marked[q.question_id]);
      if (paletteFilter === "answered") return Boolean(sel && sel !== "SKIP");
      return true;
    });

  return (
    <div inert={pausing || submitting} className="exam-desk" data-large={largePrint} data-focus={focus} data-wide={prefs.wide} data-contrast={prefs.contrast}>
      {/* Top Exam Header Bar — matches .ef-exam-topbar */}
      <div className="ef-exam-topbar sticky top-0 z-20 backdrop-blur">
        <div className="ef-pacing-meta">
          <button
            type="button"
            disabled={submitting || pausing}
            onClick={async () => {
              setPausing(true);
              if (await flushDraft()) {
                clearLocalDraft(session.session_id);
                (onPaused ?? onExit)();
              } else {
                setPausing(false);
              }
            }}
            className="ef-btn-secondary inline-flex items-center gap-1.5 text-xs !min-h-9 !px-3"
          >
            <Pause className="w-3.5 h-3.5" />
            <span>{pausing ? "Saving..." : "Pause"}</span>
          </button>
          <small role="status" title="Session autosave">{saveState==="Pending" ? "Unsaved" : saveState}</small>
          <span className="font-semibold">
            Q {idx + 1} of {total}
          </span>
          <span className="hidden sm:inline text-xs text-[var(--ef-muted)]">
            · {examLabel(session.mode)}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {preferences.practice_pace && !session.timed && <span className="text-xs">
            {Math.round(elapsedSec / Math.max(1, counts.answered + counts.skipped))}s per response
          </span>}
          <button className="hidden lg:block ef-btn-secondary" aria-expanded={expanded}
            onClick={() => {setQuiet(false);setDesktopPalette(!expanded)}}>{expanded ? "Hide grid" : "Show questions"}</button>
          <div className={timerCls}>
            <Clock className="w-3.5 h-3.5" />
            <span>{formatTimer(Math.floor(Math.max(0, remainSec)))}</span>
          </div>

          <button
            type="button"
            ref={paletteButton} aria-expanded={paletteOpen} aria-controls="exam-grid"
            onClick={() => setPaletteOpen((v) => !v)}
            className="lg:hidden ef-btn-secondary text-xs !min-h-9 !px-3"
          >
            Questions {idx + 1}/{total}
          </button>

          <button
            type="button"
            onClick={() => { setConfirmSubmit(true); window.scrollTo(0, 0); }}
            className="ef-btn-primary text-xs sm:text-sm !min-h-9 !px-2"
          >
            <span className="sm:hidden">Review</span><span className="hidden sm:inline">Review &amp; submit</span>
          </button>
        </div>
      </div>
      <div className="ef-response-progress">
        {!!session.plan_repeats && <strong>{session.plan_repeats} earlier misses to revisit</strong>}
        <div role="progressbar" aria-label="Questions answered or skipped" aria-valuemin={0}
          aria-valuenow={counts.answered+counts.skipped} aria-valuemax={total}>
          <i style={{width:(100*counts.answered/total)+"%"}}/>
          <i style={{width:(100*counts.skipped/total)+"%"}}/>
        </div>
        <span>{counts.answered} answered · {counts.skipped} skipped · {total-counts.answered-counts.skipped} left</span>
        <span className="ef-keys hidden lg:inline">← → Move　1–5 Answer　{prefs.mark} Mark　{prefs.skip} Skip</span>
      </div>

      {errorMsg && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200 flex flex-wrap items-center justify-between gap-2" role="alert">
          <span>{errorMsg}</span>
          {submitFailed && (
            <button
              type="button"
              disabled={submitting}
              onClick={() => void handleSubmit()}
              className="ef-btn-primary !min-h-8 !px-3 text-xs"
            >
              {submitting ? "Submitting…" : "Retry submission"}
            </button>
          )}
        </div>
      )}

      {!confirmSubmit && session.timed && session.duration_limit_sec > 0 && session.enforce_blank_penalty &&
        remainSec <= Math.min(600, session.duration_limit_sec / 5) && blanks > 0 && (
        <div className="ef-review-alert" role="status">
          <span>{blanks} blank · −{(blanks / 3).toFixed(2)} marks if submitted now. Explicit skips score 0.</span>
          <button onClick={() => setIdx(questions.findIndex(q => !answers[q.question_id]))}>Review blanks →</button>
        </div>
      )}

      {confirmSubmit && (
        <dialog className="ef-submit" ref={reviewDialog} aria-labelledby="submit-title"
          onCancel={event=>{event.preventDefault();if(!submitting) setConfirmSubmit(false);}}>
          <h2 id="submit-title">Ready to submit?</h2>
          <div className="ef-submit-stats">
            <div><strong>{counts.answered}</strong>Answered</div>
            <div><strong>{counts.skipped}</strong>Skipped</div>
            <div><strong>{blanks}</strong>Blank</div>
            <div><strong>{counts.marked}</strong>Marked</div>
          </div>
          <div className="text-sm space-y-2">
            <p>Correct +1 · Incorrect −⅓ · Skip 0 · Blank {session.enforce_blank_penalty ? "−⅓" : "0"}</p>
            {session.enforce_blank_penalty && blanks > 0 && <p className="text-amber-300">Blanks will cost {(blanks / 3).toFixed(2)} marks. Use Skip to leave an item unanswered without penalty.</p>}
            <div className="flex flex-wrap gap-3">
              {blanks > 0 && <button disabled={submitting} className="ef-text-action"
                onClick={() => { setIdx(questions.findIndex(q => !answers[q.question_id])); setConfirmSubmit(false); }}>
                First unanswered
              </button>}
              {counts.marked > 0 && <button disabled={submitting} className="ef-text-action"
                onClick={() => { setIdx(questions.findIndex(q => marked[q.question_id])); setConfirmSubmit(false); }}>
                First marked question
              </button>}
            </div>
          </div>
          <div className="flex gap-2">
            <button disabled={submitting} onClick={() => setConfirmSubmit(false)} className="ef-btn-secondary text-xs">
              Return to questions
            </button>
            <button onClick={handleSubmit} disabled={submitting} className="ef-btn-primary text-xs">
              {submitting ? "Submitting…" : "Confirm & Grade"}
            </button>
          </div>
        </dialog>
      )}

      {/* Split Layout: Question Card + Palette Drawer */}
      <div className="exam-layout grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Question Card */}
        {currentQ && (
          <div className={`ef-live-card ef-surface p-4 sm:p-6 space-y-5 ${expanded ? "lg:col-span-8" : "lg:col-span-12"}`}>
            <div className="exam-tools">
              <div hidden={focus} className="exam-topic">
                <strong>{currentQ.subject_name}</strong>
                <span>{[currentQ.unit_name, currentQ.cycle_label?.replace(/^QB_PRACTICE.*/, "Question bank").replaceAll("_"," "),
                  currentQ.question_format && examLabel(currentQ.question_format),
                  currentQ.repeat_cycle_count>1 && "Repeated "+currentQ.repeat_cycle_count+"×"].filter(Boolean).join(" · ")}</span>
              </div>
              <div className="exam-actions">
                <StudyControls {...reading} id={currentQ.question_id} focus={focus} toggle={()=>setQuiet(!focus)}/>
                <button type="button" aria-label="Larger question text" title="Larger question text"
                  aria-pressed={largePrint} onClick={()=>setLargePrint(v=>!v)}>Aa</button>
                <select aria-label="Question language" value={lang}
                  className="ef-exam-language"
                  onChange={event => setLang(event.target.value as typeof lang)}>
                  <option>English</option>
                  <option>Hindi</option>
                  <option>Both</option>
                </select>
                <button
                  type="button"
                  title="Save for revision" aria-label="Save for revision" aria-pressed={!!bookmarked[currentQ.question_id]} onClick={() => toggleBookmark(currentQ.question_id)}
                  className={`ef-btn-secondary !min-h-9 !px-3 text-xs inline-flex items-center gap-1.5 ${
                    bookmarked[currentQ.question_id]
                      ? "!border-amber-400 !bg-amber-500/15 text-amber-300"
                      : ""
                  }`}
                >
                  <Bookmark className="w-3.5 h-3.5" />
                  <span>{bookmarked[currentQ.question_id] ? "Saved" : "Save"}</span>
                </button>
                <button
                  type="button"
                  title={"Mark for this test ("+prefs.mark+")"} aria-label="Mark for this test" aria-pressed={!!marked[currentQ.question_id]}
                  onClick={() =>
                    setMarked((prev) => ({ ...prev, [currentQ.question_id]: !prev[currentQ.question_id] }))
                  }
                  className={`ef-btn-secondary !min-h-9 !px-3 text-xs inline-flex items-center gap-1.5 ${
                    marked[currentQ.question_id]
                      ? "!border-violet-400 !bg-violet-500/15 text-violet-300"
                      : ""
                  }`}
                >
                  <Flag className="w-3.5 h-3.5" />
                  <span>{marked[currentQ.question_id] ? "Marked" : "Mark"}</span>
                </button>
              </div>
            </div>

            {/* Stem (English / Hindi / Both) */}
            <div ref={stem} tabIndex={-1} className="ef-live-stem space-y-3 outline-none" aria-label={`Question ${idx + 1}`}>
              {(lang === "English" || lang === "Both" || !currentQ.stem_hi) && (
                <div className="text-[1.08rem] leading-[1.7] font-medium whitespace-pre-wrap max-w-[78ch]">
                  <QuestionText text={currentQ.stem_en} render={highlightText}/>
                </div>
              )}
              {(lang === "Hindi" || lang === "Both") && currentQ.stem_hi && (
                <div lang="hi" className={`text-[0.95rem] leading-[1.6] whitespace-pre-wrap max-w-[78ch] ${lang === "Both" ? "text-[var(--ef-muted)]" : ""}`}>
                  <QuestionText text={currentQ.stem_hi} render={highlightText}/>
                </div>
              )}
            </div>

            {/* Tactile Options */}
            <div className="space-y-2.5">
              {Object.entries(currentQ.options).map(([letter, text]) => {
                const isSelected = selected === letter;
                const isStruck = struckList.includes(letter);
                const isKey = letter === currentQ.correct_option;
                const hiTxt = currentQ.options_hi?.[letter];
                const displayTxt =
                  lang === "Hindi" && hiTxt
                    ? hiTxt
                    : lang === "Both" && hiTxt
                    ? `${text}\n${hiTxt}`
                    : text;

                let cardStyle =
                  "border-[var(--ef-line)] bg-[var(--ef-panel)] hover:border-[var(--st-primary-color)]";
                if (isChecked) {
                  if (isKey) cardStyle = "border-emerald-500 bg-emerald-500/15";
                  else if (isSelected) cardStyle = "border-rose-500 bg-rose-500/15";
                } else if (isSelected) {
                  cardStyle =
                    "border-[var(--st-primary-color)] bg-[var(--ef-wash)] shadow-[inset_0_0_0_1px_var(--st-primary-color)]";
                }

                return (
                  <div key={letter} className="ef-answer-row">
                    <button
                      type="button"
                      aria-pressed={isSelected}
                      disabled={isChecked}
                      onClick={() =>
                        setAnswers((prev) => ({ ...prev, [currentQ.question_id]: letter }))
                      }
                      className={`text-left px-4 py-3 rounded-[0.9rem] border transition-all grid grid-cols-[1.85rem_minmax(0,1fr)] items-baseline gap-3.5 min-h-[3.5rem] ${cardStyle}`}
                    >
                      <strong
                        className={`text-center leading-7 rounded-[0.52rem] text-xs font-bold ${
                          isSelected
                            ? "bg-[#5447cb] text-white"
                            : "bg-[var(--ef-wash)] text-[var(--st-primary-color)]"
                        }`}
                      >
                        {letter}
                      </strong>
                      <span
                        className={`text-[0.96rem] leading-snug whitespace-pre-wrap ${
                          isStruck ? "line-through opacity-50" : ""
                        }`}
                      >
                        <AnswerCode text={displayTxt} question={parsed}/>
                      </span>
                    </button>
                    <button
                      type="button"
                      title={isStruck ? "Restore option" : "Cross out option"}
                      aria-label={`${isStruck ? "Restore" : "Cross out"} option ${letter}`}
                      disabled={isChecked}
                      onClick={() => toggleStrike(currentQ.question_id, letter)}
                      className="ef-strike"
                    >
                      <Strikethrough size={16}/>
                    </button>
                  </div>
                );
              })}
            </div>

            {total<=150 && <details className="print-tools">
              <summary>Paper practice</summary>
              <p>Print in English with the current option order. The timer continues while printing.</p>
              <button className="ef-btn-secondary" onClick={()=>{try{printPaper(session);}catch{setErrorMsg("Allow pop-ups to print the question paper.");}}}>Print questions</button>
              <button className="ef-btn-secondary" onClick={()=>answerSheet(session).catch(()=>setErrorMsg("Unable to create answer sheet."))}>OMR sheet · PDF</button>
            </details>}
            <div className="exam-notes flex items-center flex-wrap gap-4 text-sm">
              <button type="button" className="underline underline-offset-4"
                onMouseDown={event => event.preventDefault()}
                onClick={() => {
                  const selection = window.getSelection();
                  const value = selection?.toString().trim() || "";
                  if (!highlights[currentQ.question_id] && (!value || !stem.current?.contains(selection?.anchorNode || null))) {
                    setErrorMsg("Select text in the question first.");
                    return;
                  }
                  setErrorMsg("");
                  setHighlights(prev => ({...prev, [currentQ.question_id]: prev[currentQ.question_id] ? "" : value}));
                  selection?.removeAllRanges();
                }}>{highlights[currentQ.question_id] ? "Clear highlight" : "Highlight selection"}</button>
              <details className="grow" key={currentQ.question_id}>
                <summary className="cursor-pointer">Rough work</summary>
                <textarea aria-label="Rough work" rows={4} value={roughWork[currentQ.question_id] || ""}
                  className="w-full p-3 rounded-xl mt-2 bg-[var(--st-background-color)]"
                  onChange={event => setRoughWork(prev => ({...prev, [currentQ.question_id]: event.target.value}))}/>
              </details>
            </div>
            {/* Skip / Clear / Confidence / Check Answer */}
            <div className="exam-confidence pt-3 border-t border-[var(--ef-line)] flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-xs text-[var(--ef-muted)] mr-1">Confidence:</span>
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
                      className={`px-2.5 py-1.5 rounded-lg text-xs border transition-colors ${
                        active
                          ? "border-[var(--st-primary-color)] bg-[var(--ef-wash)] text-[var(--st-primary-color)] font-semibold"
                          : "border-[var(--ef-line)] text-[var(--ef-muted)] hover:text-[var(--st-text-color)]"
                      }`}
                    >
                      {c.label}
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={isChecked}
                  onClick={() => setAnswers((prev) => ({ ...prev, [currentQ.question_id]: "SKIP" }))}
                  className={`px-3 py-1.5 rounded-lg border border-dashed text-xs inline-flex items-center gap-1.5 ${
                    selected === "SKIP"
                      ? "border-amber-500 bg-amber-500/15 text-amber-300 font-semibold"
                      : "border-[var(--ef-line)] text-[var(--ef-muted)]"
                  }`}
                >
                  <SkipForward className="w-3.5 h-3.5" />
                  <span>Skip</span>
                </button>

                {selected && !isChecked && (
                  <button
                    type="button"
                    onClick={() => {
                      const id=currentQ.question_id;
                      const saved=answers[id];
                      setAnswers(prev=>{const copy={...prev};delete copy[id];return copy});
                      toast("Question "+(idx+1)+" cleared",{action:{label:"Undo",onClick:()=>{
                        if(liveStateRef.current.checked[id]||submittingRef.current)return;
                        setAnswers(prev=>prev[id]?prev:{...prev,[id]:saved});
                      }}});
                    }}
                    className="px-2.5 py-1.5 rounded-lg border border-[var(--ef-line)] text-xs text-[var(--ef-muted)]"
                  >
                    Clear
                  </button>
                )}

                {isLearn && (
                  <button
                    type="button"
                    disabled={isChecked || !selected || selected === "SKIP"}
                    onClick={() =>
                      setChecked((prev) => ({ ...prev, [currentQ.question_id]: !prev[currentQ.question_id] }))
                    }
                    className="ef-btn-primary text-xs !min-h-9 inline-flex items-center gap-1.5"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>{isChecked ? "Answer checked" : "Check Answer"}</span>
                  </button>
                )}
              </div>
            </div>

            {/* Instant Check Answer Panel + Personal Note + Error Tag */}
            {isLearn && isChecked && (
              <div className="space-y-4 pt-2">
                <div
                  className={`ef-reviewed p-3.5 border border-[var(--ef-line)] text-sm ${
                    selected === currentQ.correct_option
                      ? "bg-emerald-500/10"
                      : "incorrect"
                  }`}
                >
                  <b>{selected === currentQ.correct_option ? "Correct" : selected === "SKIP" ? "Skipped" : "Incorrect"}</b>{" "}
                  · Key: <strong>{currentQ.correct_option}</strong>
                </div>

                <div className="ef-response">
                  <div>
                    <small>Your answer</small>
                    {selected && selected !== "SKIP"
                      ? `${selected}. ${currentQ.options[selected] || selected}`
                      : selected === "SKIP"
                      ? "Skipped"
                      : "Unanswered"}
                  </div>
                  <div>
                    <small>Correct answer</small>
                    {currentQ.correct_option}. {currentQ.options[currentQ.correct_option] || ""}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-[var(--ef-muted)]">Tag mistake cause:</span>
                  <select
                    value={errorTags[currentQ.question_id] || "NONE"}
                    onChange={(e) =>
                      setErrorTags((prev) => ({ ...prev, [currentQ.question_id]: e.target.value }))
                    }
                    className="rounded-lg border border-[var(--ef-line)] bg-[var(--ef-panel)] px-2.5 py-1.5 text-xs"
                  >
                    {ERROR_TAGS.map((t) => (
                      <option key={t} value={t}>
                        {t === "NONE" ? "None" : t.replaceAll("_", " ")}
                      </option>
                    ))}
                  </select>
                </div>

                {selected === currentQ.correct_option && <label className="flex items-center gap-2">
                  <input type="checkbox" checked={confidence[currentQ.question_id] === "GUESS"}
                    onChange={e => setConfidence(prev => ({...prev,[currentQ.question_id]:e.target.checked ? "GUESS" : "NONE"}))}/>
                  I guessed
                </label>}
                <SolutionPanel key={currentQ.question_id} q={currentQ} language={lang} />
                <ReviewTools key={"review"+currentQ.question_id} q={currentQ} session={session.session_id} language={lang} answer={selected}/>

                <details className="rounded-xl border border-[var(--ef-line)] p-3 text-xs">
                  <summary className="cursor-pointer font-semibold">Personal note</summary>
                  <textarea
                    rows={2}
                    value={notes[currentQ.question_id] || ""}
                    onChange={e => setNotes(prev => ({ ...prev, [currentQ.question_id]: e.target.value }))}
                    onBlur={e => void saveNote(currentQ.question_id, e.target.value)}
                    placeholder="Write a quick personal mnemonic or trap note…"
                    className="mt-2 w-full rounded-lg border border-[var(--ef-line)] bg-[var(--st-background-color)] p-2 text-xs"
                  />
                </details>
              </div>
            )}

            {/* Navigation Footer */}
            <div className="exam-bottom flex items-center justify-between pt-2">
              <button
                type="button"
                disabled={idx === 0}
                onClick={() => setIdx((i) => Math.max(0, i - 1))}
                className="ef-btn-secondary inline-flex items-center gap-1.5 text-sm"
              >
                <ChevronLeft className="w-4 h-4" />
                <span>Previous</span>
              </button>
              <span className="reading-index">{idx+1} / {total}</span>
              {idx < total - 1 ? (
                <button
                  type="button"
                  onClick={() => setIdx((i) => Math.min(total - 1, i + 1))}
                  className="ef-btn-primary inline-flex items-center gap-1.5 text-sm"
                >
                  <span>Next</span>
                  <ChevronRight className="w-4 h-4" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => { setConfirmSubmit(true); window.scrollTo(0, 0); }}
                  className="ef-btn-primary text-sm"
                >
                  Review &amp; Submit
                </button>
              )}
            </div>
          </div>
        )}

        {paletteOpen && <button aria-label="Dismiss question list" className="fixed inset-0 z-30 lg:hidden" onClick={() => {setPaletteOpen(false);paletteButton.current?.focus({preventScroll:true});}}/>}
        {/* Question Palette Drawer */}
        <aside ref={palette} id="exam-grid" aria-label="Question navigator"
          role={paletteOpen?"dialog":undefined} aria-modal={paletteOpen || undefined}
          className={`ef-navigator lg:col-span-4 ef-surface p-4 space-y-3.5 ${
            paletteOpen ? "ef-palette-open" : expanded ? "hidden lg:block" : "hidden"
          }`}
        >
          <div className="flex items-center gap-2">
            <LayoutGrid size={17} className="text-[var(--st-primary-color)]"/>
            <h3 className="font-semibold flex-1">Questions</h3>
            <span className="text-sm font-semibold tabular-nums">{counts.answered} / {total} answered</span>
            <button className="lg:hidden ef-btn-secondary" onClick={() => {setPaletteOpen(false);paletteButton.current?.focus({preventScroll:true});}}>Close</button>
          </div>
          <div className="ef-completion" role="img" aria-label={`${counts.answered} answered, ${counts.skipped} skipped, ${counts.seenBlank} seen blank, ${counts.toVisit} unvisited`}>
            <i style={{width: counts.answered/total*100+"%"}}/>
            <i style={{width: counts.skipped/total*100+"%"}}/>
          </div>
          <div className="ef-counts" aria-label="Filter questions by status">
            {([["answered","Answered",counts.answered],["marked","Marked",counts.marked],
               ["unanswered","Unanswered",counts.seenBlank+counts.toVisit],["skipped","Skipped",counts.skipped]] as const)
              .map(([id,label,count]) => <button key={id} aria-pressed={paletteFilter===id}
                onClick={()=>setPaletteFilter(paletteFilter===id?"all":id)}>
                <span>{label}</span><b>{count}</b>
              </button>)}
          </div>
          <div className="flex gap-2">
            <select aria-label="Filter questions" className="ef-btn-secondary min-w-0 flex-1" value={paletteFilter}
              onChange={event=>setPaletteFilter(event.target.value as typeof paletteFilter)}>
              <option value="all">All questions</option>
              <option value="unanswered">Unanswered</option>
              <option value="marked">Marked</option>
              <option value="markedBlank">Marked and unanswered</option>
              <option value="skipped">Skipped</option>
              <option value="answered">Answered</option>
            </select>
          {total > 30 && paletteFilter === "all" && (
            <select aria-label="Question range" className="ef-btn-secondary" value={range}
              onChange={event => setRange(Number(event.target.value))}>
              {Array.from({length: Math.ceil(total / 25)}, (_, n) =>
                <option key={n} value={n}>{25*n+1} - {Math.min(total,25*n+25)}</option>)}
            </select>
          )}
          </div>
          {!filteredPalette.length && <p role="status">No questions match this filter.</p>}
          <div className="ef-numbers grid grid-cols-5 gap-2 max-h-[54vh] overflow-y-auto p-1.5">
            {filteredPalette.map(({ q, i }) => {
              const sel = answers[q.question_id];
              const isMarked = marked[q.question_id];
              const isVis = visited[q.question_id];
              const isCur = i === idx;

              let tile = "bg-[var(--ef-panel)] border-[var(--ef-line)] text-[var(--ef-muted)]";
              if (sel === "SKIP") {
                tile = "border-[#c78418] border-dashed bg-[#f0ac2417] text-amber-300";
              } else if (sel) {
                tile = "border-[#34b899] bg-[color-mix(in_srgb,#13b894_16%,var(--ef-panel))] text-[var(--st-text-color)]";
              } else if (isVis && !isCur) {
                tile = "border-rose-400/50 bg-rose-500/10 text-rose-300";
              }
              if (isMarked) {
                tile += " border-[#aa82ed] shadow-[inset_0_-3px_#aa82ed]";
              }

              return (
                <button
                  key={q.question_id}
                  type="button"
                  aria-label={[`Question ${i+1}`, sel === "SKIP" ? "skipped" : sel ? "answered" : isVis ? "blank" : "unvisited", isMarked && "marked"].filter(Boolean).join(", ")}
                  onClick={() => { setIdx(i); setPaletteOpen(false); stem.current?.focus(); }}
                  aria-current={isCur ? "step" : undefined}
                  className={`relative h-11 rounded-[0.7rem] border text-sm font-semibold transition-transform hover:-translate-y-0.5 ${tile} ${
                    isCur ? "outline-2 outline-[var(--st-primary-color)] outline-offset-2" : ""
                  }`}
                >
                  {i + 1}
                  {isMarked && <Flag size={12} className="absolute top-1 right-1 text-violet-400"/>}
                  {sel && sel !== "SKIP" && <CheckCircle2 size={12} className="absolute left-1 bottom-1 text-emerald-400"/>}
                </button>
              );
            })}
          </div>

          <button type="button" className="ef-btn-secondary w-full"
            disabled={counts.answered + counts.skipped === total}
            onClick={() => {
              const next = questions.findIndex((q,i) => i > idx && !answers[q.question_id]);
              setIdx(next < 0 ? questions.findIndex(q => !answers[q.question_id]) : next);
              setPaletteOpen(false);
            }}>Next unanswered</button>
        </aside>
      </div>
    </div>
  );
}
