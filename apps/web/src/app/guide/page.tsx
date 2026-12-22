"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { takeQuestion } from "@/lib/tutorNavigation";
import { useSearchParams } from "next/navigation";
import {
  ArrowUpRight, ClipboardCheck, FileText, MessagesSquare, Layers, Telescope,
  BookOpen,
  Download,
  ListChecks,
  RotateCcw,
  Sparkles,
  TrendingUp,
  X,
} from "lucide-react";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { ExamRunner } from "@/components/ExamRunner";
import { AssessmentPanel } from "@/components/TutorAssessment";
import { AgenticActionCard } from "@/components/guide/AgenticActionCard";
import { FlashcardDeckPanel } from "@/components/guide/FlashcardDeckPanel";
import {
  ChronologicalTimelineView,
  ComparisonMatrixTable,
} from "@/components/guide/StructuredVisuals";
import { StudySprintCard } from "@/components/guide/StudySprintCard";
import { TeachBackHud } from "@/components/guide/TeachBackHud";
import { TestBlueprintCard } from "@/components/guide/TestBlueprintCard";
import { TutorRichAnswer } from "@/components/guide/TutorRichAnswer";
import { api } from "@/lib/api";
import type {
  AgenticActionProposal,
  GuideResponse,
  GuideStreamEvent,
  PracticeSession,
  TeachBackState,
  TestBlueprint,
  TutorBankSource,
  TutorLanguage,
  TutorMode,
} from "@/lib/types";
import styles from "./guide.module.css";

const MODES: TutorMode[] = [
  "Auto",
  "Assess",
  "Notes",
  "Test",
  "Teach back",
  "Flashcards",
  "Research",
  "My progress",
];

const modeTools = {
  Auto: [Sparkles, "How should I approach negative marking in BPSC Prelims?"],
  Assess: [ClipboardCheck, "All subjects"],
  Notes: [FileText, "Reverse engineer PYQs on Bihar modern history and list common traps."],
  Test: [ListChecks, "10 questions on the Indian Constitution"],
  "Teach back": [MessagesSquare, "The Champaran Satyagraha"],
  Flashcards: [Layers, "Rivers and tributaries of Bihar"],
  Research: [Telescope, "Which articles of the Constitution govern the State Public Service Commission?"],
  "My progress": [TrendingUp, "Which topics cost me the most marks in recent practice?"],
} as const;

const modeHelp: Record<TutorMode, string> = {
  Auto: "Ask about exam rules, eligibility, preparation or a topic. Follow up in the same chat.",
  Assess: "Choose a topic to check your strengths and find gaps.",
  Notes: "Name a concept for revision notes, a comparison or a worked example.",
  Test: "Choose a topic, question count and difficulty for a custom practice set.",
  "Teach back": "Explain a concept in your own words and get feedback on your reasoning.",
  Flashcards: "Choose a topic to turn into recall cards you can review or export.",
  Research: "Ask a current-affairs question and review the sources in the answer.",
  "My progress": "Ask which mistakes or topics deserve your next study session.",
};

const essentials: typeof examples = [
  { mode: "Auto", icon: BookOpen, title: "Exam format", prompt: "How many questions are there in BPSC Prelims?" },
  { mode: "Auto", icon: TrendingUp, title: "Calculate marks", prompt: "100 correct, 30 wrong, 15 skipped, 5 blank" },
  { mode: "Auto", icon: ListChecks, title: "Eligibility", prompt: "How do I check eligibility for the 72nd BPSC?" },
  { mode: "Auto", icon: TrendingUp, title: "Cutoff history", prompt: "Show me the last four BPSC Prelims UR cutoffs" },
  { mode: "Auto", icon: BookOpen, title: "What to cover", prompt: "Walk me through the BPSC Prelims syllabus" },
  { mode: "Auto", icon: Sparkles, title: "Study routine", prompt: "How do I start preparing for BPSC in one hour a day?" },
];

const examples: { mode: TutorMode; icon: typeof TrendingUp; title: string; prompt: string }[] = [
  { mode: "Assess", icon: TrendingUp, title: "Assess a subject", prompt: "Assess my Modern History strength" },
  { mode: "Assess", icon: TrendingUp, title: "Overall diagnostic", prompt: "All subjects" },
  { mode: "Test", icon: ListChecks, title: "Mistake drill", prompt: "Retry 10 of my latest mistakes" },
  {
    mode: "Teach back",
    icon: BookOpen,
    title: "Teach back",
    prompt: "Ask me about Bihar’s role in the Champaran Satyagraha. Let me explain first.",
  },
  {
    mode: "Notes",
    icon: BookOpen,
    title: "Worked example",
    prompt: "Teach me time and work with one solved example, then give me a similar problem to solve.",
  },
  {
    mode: "Research",
    icon: Sparkles,
    title: "Current affairs",
    prompt: "Which Bihar government schemes were announced in the past month? Check official publications.",
  },
  {
    mode: "Test",
    icon: ListChecks,
    title: "Custom multi-subject mix",
    prompt: "Start a 60-question test: 30 Modern History + 20 Bihar Special + 10 Polity",
  },
  {
    mode: "Notes",
    icon: BookOpen,
    title: "Guided 45-min sprint",
    prompt: "I have 45 minutes for Indian Polity. Build me a focused study sprint.",
  },
  {
    mode: "Notes",
    icon: BookOpen,
    title: "Revision notes",
    prompt: "Compare the Brahmo Samaj and Arya Samaj. Include founders, dates and common exam traps.",
  },
  {
    mode: "My progress",
    icon: TrendingUp,
    title: "Where to focus",
    prompt: "Which three topics cost me the most marks? Explain the evidence and suggest a revision plan.",
  },
];

type Turn = { role: string; content: string };

function conversationContext(history: Turn[]): string {
  const turns = history.slice(-6).map(turn => ({ ...turn, content: turn.content.slice(0, 1000) }));
  while (turns.length > 2 && JSON.stringify(turns).length > 3000) turns.splice(0, 2);
  while (JSON.stringify(turns).length > 3000) {
    const longest = turns.reduce((a, b) => a.content.length >= b.content.length ? a : b);
    longest.content = longest.content.slice(0, Math.floor(longest.content.length * 0.8));
  }
  return JSON.stringify(turns);
}

function inferPool(selected: string[]): "QB" | "PYQ" | "BOTH" {
  if (!selected.length) return "PYQ";
  const qbCount = selected.filter((id) => id.startsWith("QB_")).length;
  if (qbCount === selected.length) return "QB";
  if (qbCount > 0) return "BOTH";
  return "PYQ";
}

function buildDeepLinkPrompt(params: URLSearchParams): {
  mode: TutorMode;
  prompt: string;
  qid?: string;
} | null {
  const qid = params.get("qid")?.trim() || "";
  const action = params.get("action")?.trim() || "";
  const topic = params.get("topic")?.trim() || "";
  const unitId = params.get("unit_id")?.trim() || "";
  const subjectId = params.get("subject_id")?.trim() || "";
  const explicitPrompt = params.get("prompt")?.trim() || "";
  const rawMode = params.get("mode")?.trim() || "";
  const mode: TutorMode = MODES.includes(rawMode as TutorMode) ? (rawMode as TutorMode) : "Auto";

  if (explicitPrompt) {
    return { mode, prompt: explicitPrompt, qid: qid || undefined };
  }
  if (qid) {
    const prompt =
      action === "eliminate"
        ? `Show how to eliminate the wrong options for question ${qid}, what distractor traps exist, and why the key holds.`
        : `Discuss question ${qid}: explain the core concept, why the other options fail, and related BPSC angles.`;
    return { mode: action === "eliminate" ? "Notes" : mode, prompt, qid };
  }
  const focusName = topic || unitId || subjectId;
  if (focusName) {
    return {
      mode,
      prompt: `Give me high-yield revision notes, PYQ traps, and a short drill on ${focusName}.`,
    };
  }
  return null;
}

function StudyTutorInner() {
  const searchParams = useSearchParams();
  const initialDeepLink = buildDeepLinkPrompt(searchParams);

  const draftEligible = searchParams.size === 0;
  const [draft] = useState(() => {
    if (!draftEligible) return null;
    try {
      const saved = JSON.parse(sessionStorage.getItem("examforge.tutor.draft") || "null");
      if (typeof saved?.question === "string" && MODES.includes(saved.mode)) {
        return { question: saved.question.slice(0, 1200) as string, mode: saved.mode as TutorMode,
          source: (["QB", "PYQ", "Both"].includes(saved.source) ? saved.source : "Both") as TutorBankSource };
      }
    } catch {}
    return null;
  });
  const [mode, setMode] = useState<TutorMode>(initialDeepLink?.mode || draft?.mode || MODES.find(value => value === searchParams.get("mode")) || "Auto");
  const [source, setSource] = useState<TutorBankSource>(draft?.source || "Both");
  const [language, setLanguage] = useState<TutorLanguage>("en");
  const [group, setGroup] = useState("BPSC essentials");
  const reader = useRef<HTMLDialogElement>(null);
  const [reading,setReading] = useState(false);
  useEffect(()=>{if(reading) reader.current?.showModal();},[reading]);
  const [copyLabel, setCopyLabel] = useState("Copy answer");
  const [question, setQuestion] = useState(initialDeepLink?.prompt || draft?.question || "");

  useEffect(() => {
    if (!draftEligible) return;
    try {
      if (question.trim()) sessionStorage.setItem("examforge.tutor.draft", JSON.stringify({ question, mode, source }));
      else sessionStorage.removeItem("examforge.tutor.draft");
    } catch {}
  }, [question, mode, source, draftEligible]);

  const [activeQid, setActiveQid] = useState<string | undefined>(initialDeepLink?.qid);
  const [lastPrompt, setLastPrompt] = useState("");
  const [history, setHistory] = useState<Turn[]>([]);
  const [result, setResult] = useState<GuideResponse>();
  const [teachBackState, setTeachBackState] = useState<TeachBackState | undefined>();
  const [streamStage, setStreamStage] = useState("");
  const [streamText, setStreamText] = useState("");
  const [streamPartial, setStreamPartial] = useState<Partial<GuideResponse> | null>(null);
  const [ids, setIds] = useState<string[]>([]);
  const [timed, setTimed] = useState(false);
  const [session, setSession] = useState<PracticeSession>();
  const [busy, setBusy] = useState(false);
  const [busyKind, setBusyKind] = useState<"ask" | "launch" | "export" | "">("");
  const [error, setError] = useState("");
  const [availableSubjects, setAvailableSubjects] = useState<{ id: string; label: string }[]>([]);

  const [blocked, setBlocked] = useState<{
    selected: string[];
    diagnostic: boolean;
    savedId: string;
    clock: boolean;
    durationMinutes?: number;
    negativeMarking?: boolean;
  }>();

  const composerInput = useRef<HTMLTextAreaElement>(null);
  const answerPanel = useRef<HTMLElement>(null);
  const notice = useRef<HTMLDivElement>(null);
  const asking = useRef(false);
  const launching = useRef(false);
  const exporting = useRef(false);
  const askAbort = useRef<AbortController | null>(null);
  const mounted = useRef(true);
  const deepLinkedRef = useRef(false);

  useEffect(() => {
    mounted.current = true;
    api
      .getSettings()
      .then((s) => {
        if (!mounted.current) return;
        if (Array.isArray(s.available_subjects)) {
          setAvailableSubjects(s.available_subjects);
        }
      })
      .catch(() => {});

    return () => {
      mounted.current = false;
      askAbort.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (error || blocked) notice.current?.scrollIntoView({ block: "center" });
    if (session) window.scrollTo(0, 0);
  }, [error, blocked, session]);

  useEffect(() => {
    if (result && !session && !blocked && !error && !busy) {
      const panel = answerPanel.current;
      if (panel && panel.getBoundingClientRect().top > window.innerHeight * .45) {
        panel.scrollIntoView({ block: "start" });
      }
    }
  }, [result, session, blocked, error, busy]);

  const [scopeState, setScopeState] = useState<{ source: TutorBankSource; options: string[] } | null>(null);
  const prevScopesRef = useRef<string[]>([]);

  useEffect(() => {
    if (mode !== "Assess") return;
    const controller = new AbortController();
    let active = true;

    api
      .assessmentScopes(source, controller.signal)
      .then((options) => {
        if (!active) return;
        setScopeState({ source, options });
        setQuestion((prevQ) => {
          if (prevScopesRef.current.includes(prevQ) && !options.includes(prevQ)) {
            return "";
          }
          return prevQ;
        });
        prevScopesRef.current = options;
      })
      .catch((err) => {
        if (!active || (err instanceof Error && err.name === "AbortError")) return;
        setScopeState({ source, options: [] });
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [mode, source]);

  const scopes = mode === "Assess" && scopeState?.source === source ? scopeState.options : [];
  const scopesLoading = mode === "Assess" && scopeState?.source !== source;

  function resetChat() {
    askAbort.current?.abort();
    askAbort.current = null;
    asking.current = false;
    setBlocked(undefined);
    setHistory([]);
    setResult(undefined);
    setTeachBackState(undefined);
    setStreamStage("");
    setStreamText("");
    setStreamPartial(null);
    setIds([]);
    setTimed(false);
    setQuestion("");
    setActiveQid(undefined);
    setLastPrompt("");
    setError("");
    setMode("Auto");
    setSource("Both");
    setScopeState(null);
    prevScopesRef.current = [];
    setBusy(false);
    setBusyKind("");
  }

  function cancelAsk() {
    askAbort.current?.abort();
  }

  async function ask(overridePrompt?: string, overrideMode?: TutorMode, overrideQid?: string) {
    const prompt = (overridePrompt ?? question).trim();
    const effMode = overrideMode ?? mode;
    const effQid = overrideQid ?? activeQid;
    if (!prompt || asking.current || launching.current) return;

    const controller = new AbortController();
    askAbort.current = controller;
    asking.current = true;
    setBusy(true);
    setBusyKind("ask");
    setError("");
    setBlocked(undefined);
    setQuestion(prompt);
    setLastPrompt(prompt);
    setStreamStage("Connecting to Study Tutor…");
    setStreamText("");
    setStreamPartial(null);

    try {
      const context = conversationContext(history);
      const effectiveSource: TutorBankSource =
        effMode === "Research" || effMode === "My progress" ? "Both" : source;
      const activeTeachBack = effMode === "Teach back" ? teachBackState : undefined;

      const onStreamEvent = (evt: GuideStreamEvent) => {
        if (!mounted.current || controller.signal.aborted) return;
        if (evt.type === "status") {
          setStreamStage(evt.data.message);
        } else if (evt.type === "token") {
          setStreamText((prev) => prev + evt.data.text);
        } else if (evt.type === "blueprint") {
          setStreamPartial((prev) => ({ ...(prev || {}), blueprint: evt.data }));
        } else if (evt.type === "sprint") {
          setStreamPartial((prev) => ({ ...(prev || {}), sprint: evt.data }));
        } else if (evt.type === "matrix") {
          setStreamPartial((prev) => ({ ...(prev || {}), matrix: evt.data }));
        } else if (evt.type === "timeline") {
          setStreamPartial((prev) => ({ ...(prev || {}), timeline: evt.data }));
        } else if (evt.type === "cards") {
          setStreamPartial((prev) => ({ ...(prev || {}), cards: evt.data }));
        } else if (evt.type === "items") {
          setStreamPartial((prev) => ({
            ...(prev || {}),
            items: evt.data.items,
            limit: evt.data.limit,
            diagnostic: evt.data.diagnostic,
            start_now: evt.data.start_now,
          }));
        } else if (evt.type === "assessment") {
          setStreamPartial((prev) => ({ ...(prev || {}), assessment: evt.data }));
        } else if (evt.type === "teach_back") {
          setTeachBackState(evt.data);
          setStreamPartial((prev) => ({ ...(prev || {}), teach_back: evt.data }));
        } else if (evt.type === "action") {
          setStreamPartial((prev) => {
            const existing = (prev?.actions || []) as AgenticActionProposal[];
            return { ...(prev || {}), actions: [...existing, evt.data] };
          });
        } else if (evt.type === "sources") {
          setStreamPartial((prev) => ({ ...(prev || {}), sources: evt.data }));
        }
      };

      const response = await api.guideStream(
        {
          question: prompt,
          context,
          mode: effMode,
          source: effectiveSource,
          language,
          ...(activeTeachBack ? { teach_back_state: activeTeachBack } : {}),
          ...(effQid ? { question_id: effQid } : {}),
        },
        onStreamEvent,
        controller.signal
      );

      if (!mounted.current || controller.signal.aborted) return;

      setCopyLabel("Copy answer");
      setResult(response);
      setStreamStage("");
      setStreamText("");
      setStreamPartial(null);
      if (response.teach_back) {
        setTeachBackState(response.teach_back);
      } else if (effMode !== "Teach back") {
        setTeachBackState(undefined);
      }
      setHistory((prev) => [
        ...prev,
        { role: "user", content: prompt },
        { role: "assistant", content: response.answer },
      ]);

      const rawItems = Array.isArray(response.items) ? response.items : [];
      const limit = typeof response.limit === "number" && response.limit > 0 ? response.limit : rawItems.length;
      const selected = response.blueprint?.candidate_ids?.length
        ? response.blueprint.candidate_ids
        : rawItems.slice(0, limit).map((item) => item.id);
      setIds(selected);
      setQuestion("");
      setActiveQid(undefined);

      const clock =
        response.blueprint?.timed ??
        (prompt === "Pace drill" ||
          /\btimed\b/i.test(prompt) ||
          (Boolean(response.diagnostic) && !/\buntimed\b/i.test(prompt)));
      setTimed(clock);

      if (response.start_now) {
        if (selected.length > 0) {
          await launch(selected, true, undefined, clock, {
            durationMinutes: response.blueprint?.duration_min,
            negativeMarking: response.blueprint?.negative_marking,
          });
        } else {
          setError(
            "No playable questions matched this request to start right away. Try broadening your topic or switching banks."
          );
        }
      }
    } catch (e) {
      if (!mounted.current || askAbort.current !== controller) return;
      if (e instanceof Error && e.name === "AbortError") {
        setError("Request cancelled. Your question is still in the box.");
      } else if (e instanceof Error && e.name === "TimeoutError") {
        setError("The tutor took too long. Your question is still here. Retry or choose a shorter topic.");
      } else {
        setError(e instanceof Error ? e.message : "Please try again.");
      }
    } finally {
      if (askAbort.current === controller) {
        askAbort.current = null;
        asking.current = false;
        if (mounted.current) {
          setStreamStage("");
          setBusy(false);
          setBusyKind("");
        }
      }
    }
  }

  useEffect(() => {
    const pending = searchParams.get("ask");
    if (deepLinkedRef.current || (!initialDeepLink?.prompt && !pending)) return;
    const timer = setTimeout(() => {
      deepLinkedRef.current = true;
      const prompt = pending ? takeQuestion(pending) : initialDeepLink?.prompt;
      if (prompt) {
        const sourceMode = pending ? (searchParams.get("mode")==="Notes" ? "Notes" : "Auto") : initialDeepLink?.mode;
        if (sourceMode) setMode(sourceMode);
        void ask(prompt, sourceMode, initialDeepLink?.qid);
      }
    }, 0);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function launch(
    selected: string[],
    diagnostic = false,
    savedId?: string,
    clock = false,
    opts?: { durationMinutes?: number; negativeMarking?: boolean }
  ) {
    if (launching.current) return;
    if (!selected.length) {
      setError("Select at least one question to start a test.");
      return;
    }
    launching.current = true;
    setBusy(true);
    setBusyKind("launch");
    setError("");
    setBlocked(undefined);
    try {
      const next = await api.startSession({
        mode: diagnostic ? "DIAGNOSTIC" : "TARGETED_DRILL",
        keep_session_id: savedId,
        question_ids: selected,
        timed: clock,
        duration_minutes: clock ? opts?.durationMinutes : undefined,
        enforce_blank_penalty: opts?.negativeMarking,
        feedback: !diagnostic && !clock,
        pool: inferPool(selected),
      });
      if (!next.questions.length) {
        throw new Error("No playable questions. Try a different selection.");
      }
      if (mounted.current) setSession(next);
    } catch (e) {
      if (!mounted.current) return;
      if (e instanceof Error && "savedId" in e && typeof e.savedId === "string" && e.savedId) {
        setBlocked({
          selected,
          diagnostic,
          clock,
          savedId: e.savedId,
          durationMinutes: opts?.durationMinutes,
          negativeMarking: opts?.negativeMarking,
        });
      } else {
        setError(e instanceof Error ? e.message : "Could not start your test.");
      }
    } finally {
      launching.current = false;
      if (mounted.current) {
        setBusy(false);
        setBusyKind("");
      }
    }
  }

  async function exportCards() {
    if (exporting.current || busy) return;
    const cards = result?.cards || streamPartial?.cards;
    if (!cards?.length) return;
    exporting.current = true;
    setBusy(true);
    setBusyKind("export");
    setError("");
    setBlocked(undefined);
    try {
      const deck = cards.map((card, i) => ({
        card_id: card.card_id || `tutor-${i}-${card.front.slice(0, 32)}`,
        card_type: card.card_type || "CONTRAST_QA",
        front: card.front,
        back: card.back,
        tags: card.tags?.length ? card.tags : ["ExamForge", "Tutor"],
      }));
      const file = await api.exportApkg("ExamForge Tutor", deck);
      const url = URL.createObjectURL(file);
      const link = document.createElement("a");
      link.href = url;
      link.download = "ExamForge-Tutor.apkg";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } catch (e) {
      if (mounted.current) {
        setError(e instanceof Error ? e.message : "Anki export failed. Please retry.");
      }
    } finally {
      exporting.current = false;
      if (mounted.current) {
        setBusy(false);
        setBusyKind("");
      }
    }
  }

  if (session) {
    const runnerLang = language === "hi" ? "Hindi" : language === "both" ? "Both" : "English";
    return (
      <ExamRunner
        key={session.session_id}
        session={session}
        initialLanguage={runnerLang}
        onExit={() => {
          setSession(undefined);
          setTimed(false);
        }}
        onLaunchIds={(nextIds) => void launch(nextIds, false, undefined, false)}
      />
    );
  }

  const showBankSource = mode !== "Research" && mode !== "My progress";
  const lastUserPrompt = [...history].reverse().find((t) => t.role === "user")?.content;
  const isStreaming = busy && busyKind === "ask";
  const displayResult: Partial<GuideResponse> | undefined = isStreaming
    ? {
        ...(streamPartial || {}),
        answer: streamText,
        kind: "answer",
      }
    : result;

  const examHelp = ["bpsc_help", "bpsc_notice"].includes(displayResult?.telemetry?.intent || "");
  const displayAnswer = displayResult?.answer || "";
  const displayItems = Array.isArray(displayResult?.items) ? displayResult.items : [];
  const displayBlueprint = displayResult?.blueprint;
  const displaySprint = displayResult?.sprint;
  const displayMatrix = displayResult?.matrix;
  const displayTimeline = displayResult?.timeline;
  const displayCards = displayResult?.cards;
  const displayActions = displayResult?.actions;
  const displayAssessment = displayResult?.assessment;
  const displaySources = displayResult?.sources;
  const activeTeachBack = displayResult?.teach_back || (mode === "Teach back" ? teachBackState : undefined);

  return (
    <div className={styles.guide}>
      <header>
        <Sparkles aria-hidden="true"/>
        <div className="ef-page-heading">
          <h1>Study Tutor</h1>
          <p>Ask a question, study a topic or test your recall.</p>
        </div>
        <div className="flex items-center gap-2 ml-auto">
          {(result || history.length > 0 || isStreaming) && (
            <button
              type="button"
              disabled={busy && busyKind !== "ask"}
              className="ef-btn-secondary"
              onClick={resetChat}
            >
              New chat
            </button>
          )}
        </div>
      </header>

      <form
        className={styles.composer+" ef-compose"}
        onSubmit={(event) => {
          event.preventDefault();
          void ask();
        }}
      >
        <div className={styles.row+" ef-tools"} role="group" aria-label="Tutor mode">
          {MODES.map((value) => {
            const Icon = modeTools[value][0];
            return (
            <button
              type="button"
              key={value}
              disabled={busy}
              aria-pressed={value === mode}
              onClick={() => {
                setMode(value);
                if (value !== "Teach back") setTeachBackState(undefined);
              }}
            >
              <Icon size={17}/>{value}
            </button>
          );})}
        </div>

        <div className="ef-hint-row">
          <p id="tutor-mode-help" className={styles.modeHelp}>{modeHelp[mode]}</p>
          {!question && !busy && <button type="button" onClick={()=>{
            setQuestion(modeTools[mode][1]);
            composerInput.current?.focus();
          }}>Try an example</button>}
        </div>

        {mode === "Assess" && (
          <select
            className="ef-btn-secondary w-full mt-3"
            aria-label="Assessment topic"
            disabled={busy || scopesLoading}
            value={scopes.includes(question) || question === "All subjects" ? question : ""}
            onChange={(event) => setQuestion(event.target.value)}
          >
            <option value="">
              {scopesLoading ? "Loading topics…" : "Choose a subject or topic"}
            </option>
            <option value="All subjects">All subjects</option>
            {scopes.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        )}

        <textarea
          ref={composerInput}
          aria-label="Ask Study Tutor"
          aria-describedby="tutor-mode-help"
          rows={3}
          maxLength={1200}
          disabled={busy}
          placeholder={
            mode === "Teach back"
              ? "Enter a topic, then answer the tutor’s question or ask for a hint"
              : mode === "Assess"
              ? "Enter All subjects, History, Physics or a topic from Performance"
              : mode === "My progress"
              ? "What should I revise based on my mistakes?"
              : mode === "Notes" ? "Try “Modern Bihar history with PYQs and exam traps”"
              : mode === "Test" ? "Try “10 questions on the Indian Constitution”"
              : mode === "Flashcards" ? "Choose a topic, such as Bihar’s rivers"
              : mode === "Research" ? "What would you like to verify? Include a date or exam cycle."
              : "Ask about BPSC, from the exam pattern to Bihar history…"
          }
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.nativeEvent.isComposing && document.documentElement.dataset.shortcuts !== "off") {
              event.preventDefault();
              event.currentTarget.form?.requestSubmit();
            }
          }}
        />

        <div className={styles.row}>
          <small className={styles.hint}>{question.length}/1200 <span className="ef-keys hidden sm:inline">· Ctrl/⌘ + Enter to send</span></small>
          {question && !busy && <button className="ef-text-action" type="button"
            onClick={()=>{setQuestion("");composerInput.current?.focus();}}>Clear</button>}
          <select aria-label="Answer language" className="ef-btn-secondary" disabled={busy} value={language}
            onChange={e => setLanguage(e.target.value as TutorLanguage)}>
            <option value="en">English</option>
            <option value="hi">हिन्दी</option>
            <option value="both">Bilingual</option>
          </select>
          {showBankSource && (
            <select
              aria-label="Test source"
              disabled={busy}
              className="ef-btn-secondary"
              value={source}
              onChange={(event) => setSource(event.target.value as TutorBankSource)}
            >
              <option value="QB">Question bank</option>
              <option value="PYQ">Past papers</option>
              <option value="Both">Both banks</option>
            </select>
          )}
          <div className="flex items-center gap-2 ml-auto">
            {isStreaming && (
              <button
                type="button"
                className="ef-btn-secondary inline-flex items-center gap-1.5 text-sm"
                onClick={cancelAsk}
              >
                <X size={15} /> Cancel
              </button>
            )}
            <button type="submit" className="ef-btn-primary" disabled={busy || !question.trim()}>
              {busy
                ? busyKind === "launch"
                  ? "Opening test…"
                  : "Working…"
                : mode === "Assess"
                ? "Assess"
                : mode === "Test"
                ? "Find questions"
                : "Ask tutor"}
            </button>
          </div>
        </div>
      </form>

      <p className="text-xs text-[var(--ef-muted)]" role="status">
        {mode === "My progress"
          ? "Uses your performance summary and revision history."
          : "Check official notices for changing rules and dates. Practice questions come from your banks."}
      </p>

      <div ref={notice} aria-live="polite">
        {busy && (
          <p className="text-xs font-medium text-[var(--st-primary-color)]" role="status">
            {busyKind === "launch"
              ? "Opening your test..."
              : busyKind === "export"
              ? "Preparing Anki deck..."
              : streamStage || "Working..."}
          </p>
        )}
        {error && (
          <div
            className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200 flex flex-wrap items-center gap-3"
            role="alert"
          >
            <span className="flex-1">{error}</span>
            {lastPrompt && !busy && (
              <button
                type="button"
                className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1"
                onClick={() => void ask(lastPrompt)}
              >
                <RotateCcw size={13} /> Retry
              </button>
            )}
            <Link className="underline text-xs" href="/">
              Go to Today
            </Link>
          </div>
        )}
        {blocked && (
          <section className="ef-metric-card space-y-3">
            <h3 className="font-semibold">You have an unfinished session</h3>
            <p>
              Keep it on hold while you take this test. It will be back on Today when you submit or discard this test.
            </p>
            <div className={styles.row}>
              <button
                type="button"
                className="ef-btn-primary"
                disabled={busy}
                onClick={() =>
                  void launch(blocked.selected, blocked.diagnostic, blocked.savedId, blocked.clock, {
                    durationMinutes: blocked.durationMinutes,
                    negativeMarking: blocked.negativeMarking,
                  })
                }
              >
                Keep saved session and start {blocked.selected.length} questions
              </button>
              <Link className="ef-btn-secondary" href="/">
                Resume from Today
              </Link>
            </div>
          </section>
        )}
      </div>

      {!displayResult && !isStreaming && (
        <>
          <div className={styles.groups} role="group" aria-label="Suggested prompts">
            {["BPSC essentials", "Learn & revise", "My practice"].map(value =>
              <button type="button" key={value} aria-pressed={group === value} onClick={() => setGroup(value)}>{value}</button>)}
          </div>
          {group === "My practice" && <div className={styles.row}>
            {[
              "Practise my bookmarks",
              "Quiz me on due questions",
              "Delayed retest",
              "Retry confident errors",
              "Quiz me on guessed answers",
              "Pace drill",
              "What can you do?",
            ].map((text) => (
              <button
                type="button"
                className="ef-btn-secondary text-sm"
                key={text}
                disabled={busy}
                onClick={() => {
                  setQuestion(text);
                  setMode("Auto");
                  composerInput.current?.focus();
                }}
              >
                {text}
              </button>
            ))}
          </div>}

          <div className={styles.examples}>
            {(group === "BPSC essentials" ? essentials : examples.filter(example =>
              ["Test", "Assess", "My progress"].includes(example.mode) === (group === "My practice"))).map(({ icon: Icon, title, prompt, mode: choice }) => (
              <button
                type="button"
                key={title}
                disabled={busy}
                onClick={() => {
                  setMode(choice);
                  setQuestion(prompt);
                  composerInput.current?.focus();
                }}
              >
                <b>
                  <Icon size={18} />
                  {title}
                  <ArrowUpRight size={16} className="ml-auto" />
                </b>
                {prompt}
              </button>
            ))}
          </div>
        </>
      )}

      {displayResult && (
        <section ref={answerPanel} className="ef-surface p-5 space-y-4 scroll-mt-5" aria-live="polite">
          {(lastUserPrompt || (isStreaming && lastPrompt)) && (
            <h2 className="font-semibold">{isStreaming ? lastPrompt : lastUserPrompt}</h2>
          )}

          {displayAnswer && !isStreaming && !displayAssessment && <>
            <div className="ef-reading-actions">
              <button type="button" onClick={()=>setReading(true)}><BookOpen size={16}/>Reading view</button>
              <a download="ExamForge-answer.md" href={"data:text/markdown;charset=utf-8,"+encodeURIComponent("# "+lastUserPrompt+"\n\n"+displayAnswer)}><Download size={16}/>Save answer</a>
            </div>
            {reading && <dialog onClose={()=>setReading(false)} ref={reader} className="ef-reader" aria-label="Reading view" onClick={e=>{if(e.target===e.currentTarget)e.currentTarget.close();}}>
              <article>
                <header><strong>Study Tutor</strong><button type="button" aria-label="Close reading view" className="ef-btn-secondary ml-auto" onClick={()=>reader.current?.close()}><X size={18}/></button></header>
                <h2>{lastUserPrompt}</h2>
                <TutorRichAnswer content={displayAnswer} streaming={false}/>
              </article>
            </dialog>}
          </>}
          {activeTeachBack && (
            <TeachBackHud
              state={activeTeachBack}
              busy={busy}
              language={language}
              onVoiceTranscript={(transcript) =>
                setQuestion((prev) => (prev ? `${prev} ${transcript}` : transcript))
              }
              onEndAndSummarize={() =>
                void ask(
                  `End teach-back on ${activeTeachBack.topic} and give me a concise mastery summary with key exam traps.`,
                  "Notes"
                )
              }
              onQuizMe={(topic) => {
                setMode("Test");
                void ask(`Give me 10 targeted practice questions on ${topic}`, "Test");
              }}
            />
          )}

          {!displayAssessment && (
            <TutorRichAnswer content={displayAnswer} streaming={isStreaming} />
          )}

          {displayAssessment && (
            <ErrorBoundary title="Unable to display diagnostic report">
              <AssessmentPanel
                data={displayAssessment}
                busy={busy}
                practise={(nextIds) => void launch(nextIds, false, undefined, false)}
                onRemediate={({ prompt, mode: nextMode }) => {
                  setMode(nextMode);
                  void ask(prompt, nextMode);
                }}
              />
              {Array.isArray(displayAssessment.ids) && displayAssessment.ids.length > 0 && (
                <p className="text-sm">
                  For a broader check, allow {Math.ceil((displayAssessment.ids.length * 48) / 60)} minutes for a timed
                  test across this selection.
                </p>
              )}
              {Array.isArray(displayAssessment.ids) && displayAssessment.ids.length > 0 ? (
                <button
                  type="button"
                  className="ef-btn-primary"
                  disabled={busy}
                  onClick={() => void launch(displayAssessment.ids, true, undefined, true)}
                >
                  Check my level · {displayAssessment.ids.length} questions
                </button>
              ) : (
                <p>No fresh questions remain in this scope. Try a mistake drill or a broader topic.</p>
              )}
            </ErrorBoundary>
          )}

          {displayBlueprint && (
            <TestBlueprintCard
              key={displayBlueprint.blueprint_id}
              blueprint={displayBlueprint}
              busy={busy}
              availableSubjects={availableSubjects}
              onUpdate={(rebuilt: TestBlueprint) => {
                setResult((prev) => (prev ? { ...prev, blueprint: rebuilt } : prev));
                setIds(rebuilt.candidate_ids || []);
                setTimed(rebuilt.timed);
              }}
              onLaunch={(launchIds, opts) =>
                void launch(launchIds, false, undefined, opts.timed, {
                  durationMinutes: opts.durationMinutes,
                  negativeMarking: opts.negativeMarking,
                })
              }
            />
          )}

          {displaySprint && (
            <StudySprintCard
              key={displaySprint.sprint_id}
              sprint={displaySprint}
              busy={busy}
              onLaunchIds={(stepIds) => void launch(stepIds, false, undefined, false)}
              onRunStepPrompt={(stepPrompt, stepMode) => {
                setMode(stepMode);
                void ask(stepPrompt, stepMode);
              }}
            />
          )}

          {displayMatrix && <ComparisonMatrixTable matrix={displayMatrix} />}

          {displayTimeline && (
            <ChronologicalTimelineView
              timeline={displayTimeline}
              onDiscussQid={(qid) => {
                setActiveQid(qid);
                void ask(
                  `Discuss question ${qid}: explain the concept, answer, and current affairs link.`,
                  "Auto",
                  qid
                );
              }}
            />
          )}

          {displayActions && displayActions.length > 0 && (
            <div className="space-y-2.5">
              {displayActions.map((act) => (
                <AgenticActionCard key={act.action_id} action={act} busy={busy} />
              ))}
            </div>
          )}

          {displaySources?.map((src) => src.url.startsWith("#rag:") ? (
            <details key={src.url} className="ef-metric-card text-sm">
              <summary>{src.title}</summary>
              <p className="mt-2">{src.excerpt || "Referenced in your study materials."}</p>
            </details>
          ) : (
            <a
              key={src.url}
              className="block underline text-sm"
              href={src.url}
              target="_blank"
              rel="noopener noreferrer"
            >
              {src.title}
            </a>
          ))}

          {displayCards && displayCards.length > 0 && (
            <FlashcardDeckPanel
              key={JSON.stringify(displayCards.map(c => [c.front, c.back]))}
              cards={displayCards}
              busy={busy}
              language={language}
              topicHint={lastUserPrompt || "Study Tutor"}
              onExportApkg={() => void exportCards()}
            />
          )}

          {displayItems.length > 0 && !displayBlueprint && (
            <>
              <div className={styles.row}>
                <label>
                  <input
                    type="checkbox"
                    checked={timed}
                    onChange={(event) => {
                      setBlocked(undefined);
                      setTimed(event.target.checked);
                    }}
                  />{" "}
                  Timed
                </label>
                <button
                  type="button"
                  className="ef-btn-primary ml-auto"
                  disabled={busy || !ids.length || !!blocked}
                  onClick={() => void launch(ids, Boolean(displayResult?.diagnostic), undefined, timed)}
                >
                  Start {ids.length} questions
                </button>
              </div>
              <details>
                <summary className="cursor-pointer">
                  Edit selection · {displayItems.length} candidates
                </summary>
                <div className={styles.list}>
                  {displayItems.map((item) => (
                    <label key={item.id}>
                      <input
                        type="checkbox"
                        checked={ids.includes(item.id)}
                        disabled={busy}
                        onChange={(event) => {
                          setBlocked(undefined);
                          setIds((prev) =>
                            event.target.checked ? [...prev, item.id] : prev.filter((id) => id !== item.id)
                          );
                        }}
                      />
                      <span>
                        <small>
                          {item.source} · {item.unit}
                        </small>
                        {item.stem}
                      </span>
                    </label>
                  ))}
                </div>
              </details>
            </>
          )}

          {!isStreaming &&
            result &&
            !["test", "cards", "assessment"].includes(result.kind) &&
            !displayBlueprint && (
              <div className={styles.row}>
                <a
                  className="ef-btn-secondary"
                  download="ExamForge-notes.md"
                  href={"data:text/markdown;charset=utf-8," + encodeURIComponent(result.answer)}
                >
                  <Download size={15} /> Save notes
                </a>
                {examHelp ? <>
                  <Link href="/practice?quick=Mock+tests" className="ef-btn-secondary">Try a mock</Link>
                  <Link href="/syllabus?tab=Score+plan" className="ef-btn-secondary">Score plan</Link>
                  <Link href="/syllabus" className="ef-btn-secondary">View syllabus</Link>
                </> : <>
                <button
                  type="button"
                  className="ef-btn-secondary"
                  disabled={busy}
                  onClick={() => {
                    setMode("Test");
                    void ask(`Give me 10 questions on this topic: ${(lastUserPrompt || "").slice(0, 1000)}`, "Test");
                  }}
                >
                  Practise this topic
                </button>
                <button
                  type="button"
                  className="ef-btn-secondary"
                  disabled={busy}
                  onClick={() => {
                    setMode("Flashcards");
                    void ask(`Make recall cards on this topic: ${(lastUserPrompt || "").slice(0, 1000)}`, "Flashcards");
                  }}
                >
                  Make flashcards
                </button>
                </>}
              </div>
            )}

          {displayAnswer && !isStreaming && <div className={styles.row}>
            <button type="button" className="ef-btn-secondary text-sm" onClick={async () => {
              try { await navigator.clipboard.writeText(displayAnswer); setCopyLabel("Copied"); }
              catch { setCopyLabel("Select text to copy"); }
            }}>{copyLabel}</button>
            <button className="ef-btn-secondary text-sm" type="button" onClick={() => {
              setMode("Auto"); composerInput.current?.focus();
            }}>Ask a follow-up ↑</button>
            {lastUserPrompt && <button type="button" className="ef-btn-secondary text-sm" onClick={() => {
              setQuestion(lastUserPrompt); composerInput.current?.focus();
            }}>Edit question</button>}
          </div>}
          {history.length > 0 && !isStreaming && (
            <a className="ef-btn-secondary text-sm" download="ExamForge-study-session.md"
              href={"data:text/markdown;charset=utf-8," + encodeURIComponent(history.map(turn =>
                `## ${turn.role === "user" ? "Your question" : "Study Tutor"}\n\n${turn.content}`
              ).join("\n\n"))}>
              <Download size={15}/> Save conversation
            </a>
          )}
          {history.length > 2 && (
            <details>
              <summary>Earlier messages ({Math.floor((history.length - 2) / 2)})</summary>
              {history.slice(0, -2).map((turn, i) => (
                <p className={styles.answer} key={i}>
                  <strong>{turn.role === "user" ? "You: " : "Tutor: "}</strong>
                  {turn.content}
                </p>
              ))}
            </details>
          )}
        </section>
      )}
    </div>
  );
}

function TutorRoute() {
  const params = useSearchParams();
  return <StudyTutorInner key={params.toString()} />;
}

export default function StudyTutor() {
  return (
    <ErrorBoundary title="Study Tutor encountered an error">
      <Suspense fallback={<div className="text-sm text-[var(--ef-muted)]">Loading Study Tutor…</div>}>
        <TutorRoute />
      </Suspense>
    </ErrorBoundary>
  );
}
