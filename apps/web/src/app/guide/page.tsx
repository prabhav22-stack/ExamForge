"use client";

import { useState, useEffect, useRef } from "react";
import { ArrowUpRight, BookOpen, Download, ListChecks, Sparkles, TrendingUp } from "lucide-react";
import { AssessmentPanel } from "@/components/TutorAssessment";
import { ExamRunner } from "@/components/ExamRunner";
import { api } from "@/lib/api";
import type { PracticeSession } from "@/lib/types";
import styles from "./guide.module.css";

const examples = [
  { mode: "Assess", icon: TrendingUp, title: "Assess a subject", prompt: "Assess my Modern History strength" },
  { mode: "Assess", icon: TrendingUp, title: "Overall diagnostic", prompt: "All subjects" },
  { mode: "Test", icon: ListChecks, title: "Mistake drill", prompt: "Retry 10 of my latest mistakes" },
  { mode: "Teach back", icon: BookOpen, title: "Teach back", prompt: "Ask me about Bihar’s role in the Champaran Satyagraha. Let me explain first." },
  { mode: "Notes", icon: BookOpen, title: "Worked example", prompt: "Teach me time and work with one solved example, then give me a similar problem to solve." },
  { mode: "Research", icon: Sparkles, title: "Current affairs", prompt: "Which Bihar government schemes were announced in the past month? Check official publications." },
  { mode: "Test", icon: ListChecks, title: "Freedom struggle", prompt: "Give me 10 questions on the Indian independence movement, 1929–1942" },
  { mode: "Test", icon: ListChecks, title: "Modern history", prompt: "Quiz me on socio-religious reform movements in India" },
  { mode: "Notes", icon: BookOpen, title: "Revision notes", prompt: "Compare the Brahmo Samaj and Arya Samaj. Include founders, dates and common exam traps." },
  { mode: "My progress", icon: TrendingUp, title: "Where to focus", prompt: "Which three topics cost me the most marks? Explain the evidence and suggest a revision plan." },
];

type Result = Awaited<ReturnType<typeof api.guide>>;
type Turn = { role: string; content: string };

export default function StudyTutor() {
  const [mode, setMode] = useState("Auto");
  const [source, setSource] = useState("Both");
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState<Turn[]>([]);
  const [result, setResult] = useState<Result>();
  const [ids, setIds] = useState<string[]>([]);
  const [timed, setTimed] = useState(false);
  const [session, setSession] = useState<PracticeSession>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const [blocked, setBlocked] = useState<{selected: string[], diagnostic: boolean, savedId: string, clock: boolean}>();
  const notice = useRef<HTMLDivElement>(null);
  const asking = useRef(false);
  const launching = useRef(false);
  useEffect(() => {
    if (error || blocked) notice.current?.scrollIntoView({block:"center"});
    if (session) window.scrollTo(0, 0);
  }, [error, blocked, session]);

  const [scopes, setScopes] = useState<string[]>([]);
  useEffect(() => {
    if (mode !== "Assess") return;
    let active = true;
    api.assessmentScopes(source).then(options => {
      if (active) setScopes(options);
    }).catch(() => { if (active) setScopes([]); });
    return () => { active = false; };
  }, [mode, source]);

  async function ask() {
    const prompt = question.trim();
    if (!prompt || busy || asking.current) return;
    asking.current = true;
    setBusy(true);
    setError("");
    setBlocked(undefined);
    try {
      const context = history.slice(-6);
      const scoped = /performance in|doing in|strong in|weak in|how am i doing|what should i (study|focus on) in/i.test(prompt);
      const test = /\b(test|quiz|mcqs?|questions|pyqs?|drill)\b/i.test(prompt) && /\b(give|make|start|create|build|generate|prepare|take|want|conduct|launch|set|find|get|quiz me|test me|custom test|\d+[- ]questions?)\b/i.test(prompt);
      const progress = !test && !scoped && (mode === "My progress" || (mode === "Auto" && !/assess|diagnos/i.test(prompt) &&
        /my (progress|performance|accuracy|weaknesses|weak areas|scores)|based on my attempts/i.test(prompt)));
      const response: Result = progress
        ? { ...await api.aiAskLedger(prompt, context), items: [], kind: "answer", limit: 0 }
        : await api.guide(prompt, JSON.stringify(context).slice(-3000), mode === "My progress" ? "Assess" : mode, source);
      setResult(response);
      setHistory([...context, {role:"user", content:prompt}, {role:"assistant", content:response.answer}]);
      const selected = response.items.slice(0, response.limit).map(item => item.id);
      setIds(selected);
      setQuestion("");
      const clock = prompt === "Pace drill" || /\btimed\b/i.test(prompt) || (!!response.diagnostic && !/\buntimed\b/i.test(prompt));
      setTimed(clock);
      if (response.start_now && selected.length) await launch(selected, true, undefined, clock);
    } catch (e) {
      setError(e instanceof Error && e.name === "TimeoutError"
        ? "The tutor took too long. Your question is still here. Try again or choose a shorter topic."
        : e instanceof Error ? e.message : "Please try again.");
    } finally {
      asking.current = false;
      setBusy(false);
    }
  }

  async function launch(selected: string[], diagnostic = false, savedId?: string, clock = diagnostic || timed) {
    if (launching.current || !selected.length) return;
    launching.current = true;
    setBusy(true);
    setError("");
    setBlocked(undefined);
    try {
      const next = await api.startSession({
        mode: diagnostic ? "DIAGNOSTIC" : "TARGETED_DRILL",
        keep_session_id: savedId, question_ids: selected, timed: clock, feedback: !diagnostic && !clock,
        pool: selected.every(id => id.startsWith("QB_")) ? "QB" : "PYQ",
      });
      if (!next.questions.length) throw new Error("No playable questions. Try a different selection.");
      setSession(next);
    } catch (e) {
      if (e instanceof Error && "savedId" in e && typeof e.savedId === "string" && e.savedId) {
        setBlocked({selected, diagnostic, clock, savedId: e.savedId});
      } else setError(e instanceof Error ? e.message : "Could not start your test.");
    } finally {
      launching.current = false;
      setBusy(false);
    }
  }

  async function exportCards() {
    setBusy(true);
    setError("");
    setBlocked(undefined);
    try {
      const escape = (text: string) => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
      const deck = result?.cards?.map(card => ({
        card_id: "tutor-" + card.front,
        card_type: "CONTRAST_QA",
        front: escape(card.front), back: escape(card.back), tags: ["ExamForge", "Tutor"],
      }));
      if (!deck?.length) return;
      const file = await api.exportApkg("ExamForge Tutor", deck);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(file);
      link.download = "ExamForge-Tutor.apkg";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    } catch {
      setError("Anki export failed. Please retry.");
    } finally {
      setBusy(false);
    }
  }

  if (session) return <ExamRunner key={session.session_id} session={session} initialLanguage="Both"
    onExit={() => setSession(undefined)} onLaunchIds={launch}/>;

  return <div className={styles.guide}>
    <header>
      <Sparkles size={28}/>
      <h1>Study Tutor</h1>
      {result && <button disabled={busy} className="ef-btn-secondary ml-auto" onClick={() => {
        setBlocked(undefined); setHistory([]); setResult(undefined); setQuestion(""); setError(""); setMode("Auto");
      }}>New chat</button>}
    </header>
    <form className={styles.composer} onSubmit={event => {event.preventDefault(); ask();}}>
      <div className={styles.row}>
        {["Auto", "Assess", "Notes", "Test", "Teach back", "Flashcards", "Research", "My progress"].map(value =>
          <button type="button" key={value} disabled={busy} aria-pressed={value === mode}
            onClick={() => setMode(value)}>{value}</button>)}
      </div>
      {mode === "Assess" && <select className="ef-btn-secondary w-full mt-3" aria-label="Assessment topic"
        disabled={busy} value={scopes.includes(question) || question === "All subjects" ? question : ""}
        onChange={event => setQuestion(event.target.value)}>
        <option value="">Choose a subject or topic</option>
        <option>All subjects</option>
        {scopes.map(name => <option key={name}>{name}</option>)}
      </select>}
      <textarea aria-label="Ask Study Tutor" rows={3} maxLength={1200} disabled={busy}
        placeholder={mode === "Teach back" ? "Enter a topic, then answer the tutor’s question or ask for a hint" : mode === "Assess" ? "Enter All subjects, History, Physics or a topic from Performance" : mode === "My progress" ? "What should I revise based on my mistakes?" : "Ask a question, request notes or describe a practice test…"}
        value={question} onChange={event => setQuestion(event.target.value)}
        onKeyDown={event => {
          if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) event.currentTarget.form?.requestSubmit();
        }}/>
      <div className={styles.row}>
        {(mode === "Auto" || mode === "Test" || mode === "Assess") && <select aria-label="Test source" disabled={busy}
          className="ef-btn-secondary" value={source} onChange={event=>setSource(event.target.value)}>
          <option value="QB">Question bank</option><option value="PYQ">Past papers</option><option value="Both">Both banks</option>
        </select>}
        <button className="ef-btn-primary ml-auto" disabled={busy || !question.trim()}>
          {busy ? "Working…" : mode === "Assess" ? "Assess" : mode === "Test" ? "Find questions" : "Ask tutor"}
        </button>
      </div>
    </form>
    <p className="text-xs text-[var(--ef-muted)]" role="status">
      {mode === "My progress" ? "Uses your performance summary and revision history." : "Gemini can make mistakes. Verify dates and current affairs. Tests use existing bank questions."}
    </p>
    <div ref={notice} aria-live="polite">
      {busy && <p role="status">{launching.current ? "Opening your test..." : "Working..."}</p>}
      {error && <p role="alert">{error} <a className="underline" href="/">Go to Today</a></p>}
      {blocked && <section className="ef-metric-card space-y-3">
        <h3 className="font-semibold">You have an unfinished session</h3>
        <p>Keep it on hold while you take this test. It will be back on Today when you submit or discard this test.</p>
        <div className={styles.row}>
          <button className="ef-btn-primary" disabled={busy} onClick={()=>launch(blocked.selected, blocked.diagnostic, blocked.savedId, blocked.clock)}>
            Keep saved session and start {blocked.selected.length} questions
          </button>
          <a className="ef-btn-secondary" href="/">Resume from Today</a>
        </div>
      </section>}
    </div>
    {!result && <div className={styles.row}>
      {["Practise my bookmarks", "Quiz me on due questions", "Delayed retest",
        "Retry confident errors", "Quiz me on guessed answers", "Pace drill", "What can you do?"].map(text =>
        <button className="ef-btn-secondary text-sm" key={text} onClick={() => {
          setQuestion(text); setMode("Auto");
        }}>{text}</button>)}
    </div>}
    {!result ? <div className={styles.examples}>
      {examples.map(({icon:Icon, title, prompt, mode:choice}) =>
        <button key={title} disabled={busy} onClick={() => { setMode(choice); setQuestion(prompt); }}>
          <b><Icon size={18}/>{title}<ArrowUpRight size={16} className="ml-auto"/></b>{prompt}
        </button>)}
    </div> : <section className="ef-surface p-5 space-y-4" aria-live="polite">
      <h2 className="font-semibold">{history.at(-2)?.content}</h2>
      {!result.assessment && <p className={styles.answer}>{result.answer}</p>}
      {result.assessment && <>
        <AssessmentPanel data={result.assessment} busy={busy} practise={ids=>launch(ids)}/>
        {result.assessment.ids.length > 0 && <p className="text-sm">For a broader check, allow {Math.ceil(result.assessment.ids.length * 48 / 60)} minutes for a timed test across this selection.</p>}
        {result.assessment.ids.length ? <button className="ef-btn-primary" disabled={busy}
          onClick={() => launch(result.assessment!.ids, true)}>
          Check my level · {result.assessment.ids.length} questions
        </button> : <p>No fresh questions remain in this scope. Try a mistake drill or a broader topic.</p>}
      </>}
      {result.sources?.map(source => <a key={source.url} className="block underline"
        href={source.url} target="_blank" rel="noopener noreferrer">{source.title}</a>)}
      {result.cards?.map((card,index) => <details key={index} className="ef-metric-card">
        <summary className="cursor-pointer">{card.front}</summary>
        <p className="mt-3">{card.back}</p>
      </details>)}
      {!!result.cards?.length && <button className="ef-btn-secondary" disabled={busy} onClick={exportCards}>
        Download Anki deck
      </button>}
      {result.items.length > 0 && <>
        <div className={styles.row}>
          <label><input type="checkbox" checked={timed} onChange={event=>{setBlocked(undefined); setTimed(event.target.checked)}}/> Timed</label>
          <button className="ef-btn-primary ml-auto" disabled={busy || !ids.length || !!blocked} onClick={()=>launch(ids, result.diagnostic, undefined, timed)}>
            Start {ids.length} questions
          </button>
        </div>
        <details>
          <summary className="cursor-pointer">Edit selection · {result.items.length} candidates</summary>
          <div className={styles.list}>
            {result.items.map(item => <label key={item.id}>
              <input type="checkbox" checked={ids.includes(item.id)} disabled={busy} onChange={event => {
                setBlocked(undefined); setIds(event.target.checked ? [...ids,item.id] : ids.filter(id=>id!==item.id)); }}/>
              <span><small>{item.source} · {item.unit}</small>{item.stem}</span>
            </label>)}
          </div>
        </details>
      </>}
      {!["test", "cards", "assessment"].includes(result.kind) && <div className={styles.row}>
        <a className="ef-btn-secondary" download="ExamForge-notes.md"
          href={"data:text/markdown;charset=utf-8,"+encodeURIComponent(result.answer)}><Download size={15}/> Save notes</a>
        <button className="ef-btn-secondary" onClick={() => {
          setMode("Test"); setQuestion("Give me 10 questions about the topic of the previous answer");
        }}>Practise this topic</button>
        <button className="ef-btn-secondary" onClick={() => {
          setMode("Flashcards"); setQuestion("Make 10 recall cards from your last answer");
        }}>Make flashcards</button>
      </div>}
      {history.length > 2 && <details><summary>Earlier messages</summary>
        {history.slice(0,-2).map((turn,i)=><p className={styles.answer} key={i}>{turn.content}</p>)}
      </details>}
    </section>}
  </div>;
}
