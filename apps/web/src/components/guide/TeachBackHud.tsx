"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Award, BookOpen, ListChecks, Mic, MicOff, Volume2, VolumeX } from "lucide-react";
import type { TeachBackState, TutorLanguage } from "@/lib/types";

interface SpeechRecognitionResultLike {
  transcript: string;
}

interface SpeechRecognitionEventLike {
  results: ArrayLike<ArrayLike<SpeechRecognitionResultLike>>;
}

interface SpeechRecognitionInstance {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionInstance;

const MASTERY_LABELS = ["Baseline", "Developing", "Proficient", "Mastered"] as const;
const subscribeNoop = () => () => {};

function getSpeechCtor(): SpeechRecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return win.SpeechRecognition || win.webkitSpeechRecognition || null;
}

export function TeachBackHud({
  state,
  busy = false,
  language = "both",
  onEndAndSummarize,
  onQuizMe,
  onVoiceTranscript,
}: {
  state: TeachBackState;
  busy?: boolean;
  language?: TutorLanguage;
  onEndAndSummarize: () => void;
  onQuizMe: (topic: string) => void;
  onVoiceTranscript?: (text: string) => void;
}) {
  const isClient = useSyncExternalStore(
    subscribeNoop,
    () => true,
    () => false
  );
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);

  const sttSupported = isClient && getSpeechCtor() !== null;
  const ttsSupported = isClient && typeof window !== "undefined" && "speechSynthesis" in window;

  useEffect(() => {
    return () => {
      try {
        recognitionRef.current?.stop();
      } catch {
        // ignore cleanup error
      }
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  const toggleMic = () => {
    if (listening) {
      try {
        recognitionRef.current?.stop();
      } catch {
        // ignore
      }
      setListening(false);
      return;
    }
    const Ctor = getSpeechCtor();
    if (!Ctor) return;
    const rec = new Ctor();
    rec.lang = language === "hi" ? "hi-IN" : "en-IN";
    rec.interimResults = false;
    rec.continuous = false;
    rec.onresult = (event) => {
      const parts: string[] = [];
      for (let i = 0; i < event.results.length; i++) {
        const alt = event.results[i]?.[0]?.transcript;
        if (alt) parts.push(alt.trim());
      }
      const joined = parts.join(" ").trim();
      if (joined) onVoiceTranscript?.(joined);
    };
    rec.onerror = () => setListening(false);
    rec.onend = () => setListening(false);
    recognitionRef.current = rec;
    setListening(true);
    try {
      rec.start();
    } catch {
      setListening(false);
    }
  };

  const toggleSpeak = () => {
    if (!ttsSupported) return;
    const synth = window.speechSynthesis;
    if (speaking) {
      synth.cancel();
      setSpeaking(false);
      return;
    }
    const textToRead = state.next_prompt || state.topic;
    if (!textToRead) return;
    synth.cancel();
    const utter = new SpeechSynthesisUtterance(textToRead);
    utter.lang = language === "hi" ? "hi-IN" : "en-IN";
    utter.onend = () => setSpeaking(false);
    utter.onerror = () => setSpeaking(false);
    setSpeaking(true);
    synth.speak(utter);
  };

  const levelIdx = Math.max(0, Math.min(3, state.mastery_level ?? 0));
  const pct = Math.max(0, Math.min(100, Math.round(state.score_pct ?? 0)));

  return (
    <section className="ef-metric-card space-y-3 border-[var(--st-primary-color)]/40">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-[var(--st-primary-color)] inline-flex items-center gap-1.5">
            <Award size={13} /> Teach-Back · Turn {state.turn}
          </div>
          <h3 className="text-base font-bold mt-0.5">{state.topic}</h3>
        </div>
        <div className="flex items-center gap-2">
          <span className={`ef-badge ${state.mastery_achieved ? "ef-badge-success" : "ef-badge-accent"}`}>
            Level {levelIdx}/3 · {MASTERY_LABELS[levelIdx]} ({pct}%)
          </span>
        </div>
      </div>

      <div className="w-full h-1.5 rounded-full bg-[var(--ef-line)] overflow-hidden">
        <div
          className={`h-full transition-all ${state.mastery_achieved ? "bg-emerald-400" : "bg-[var(--st-primary-color)]"}`}
          style={{ width: `${pct}%` }}
        />
      </div>

      {state.covered_concepts?.length > 0 && (
        <div className="flex flex-wrap gap-1.5 text-[11px]">
          <span className="text-[var(--ef-muted)] font-semibold mr-1">Covered:</span>
          {state.covered_concepts.map((c, idx) => (
            <span key={idx} className="ef-badge ef-badge-success">
              {c}
            </span>
          ))}
        </div>
      )}

      {state.missing_concepts?.length > 0 && (
        <div className="flex flex-wrap gap-1.5 text-[11px]">
          <span className="text-[var(--ef-muted)] font-semibold mr-1">Still to cover:</span>
          {state.missing_concepts.map((c, idx) => (
            <span key={idx} className="ef-badge ef-badge-warn">
              {c}
            </span>
          ))}
        </div>
      )}

      {state.misconceptions?.length > 0 && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200 space-y-1">
          <strong className="block">Misconceptions flagged:</strong>
          <ul className="list-disc pl-4 space-y-0.5">
            {state.misconceptions.map((m, idx) => (
              <li key={idx}>{m}</li>
            ))}
          </ul>
        </div>
      )}

      {(state.pyq_traps?.length || state.booklet_refs?.length) ? (
        <div className="text-[11px] text-[var(--ef-muted)] space-y-1">
          {state.pyq_traps && state.pyq_traps.length > 0 && (
            <div>
              <strong>PYQ traps:</strong> {state.pyq_traps.join(" · ")}
            </div>
          )}
          {state.booklet_refs && state.booklet_refs.length > 0 && (
            <div>
              <strong>Booklet refs:</strong> {state.booklet_refs.join(" · ")}
            </div>
          )}
        </div>
      ) : null}

      <div className="flex flex-wrap items-center gap-2 pt-1">
        {sttSupported && onVoiceTranscript && (
          <button
            type="button"
            disabled={busy}
            onClick={toggleMic}
            className={`ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1.5 ${
              listening ? "!border-rose-400 text-rose-300" : ""
            }`}
          >
            {listening ? <MicOff size={13} /> : <Mic size={13} />}
            <span>{listening ? "Stop voice" : "Speak answer"}</span>
          </button>
        )}
        {ttsSupported && (
          <button
            type="button"
            onClick={toggleSpeak}
            className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1.5"
          >
            {speaking ? <VolumeX size={13} /> : <Volume2 size={13} />}
            <span>{speaking ? "Stop audio" : "Read prompt"}</span>
          </button>
        )}
        <button
          type="button"
          disabled={busy}
          onClick={onEndAndSummarize}
          className="ef-btn-secondary !min-h-8 !px-3 text-xs inline-flex items-center gap-1.5"
        >
          <BookOpen size={13} /> End &amp; Summarize
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={() => onQuizMe(state.topic)}
          className="ef-btn-primary !min-h-8 !px-3 text-xs inline-flex items-center gap-1.5 ml-auto"
        >
          <ListChecks size={13} /> Quiz Me on This
        </button>
      </div>
    </section>
  );
}
