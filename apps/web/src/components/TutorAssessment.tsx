"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";

interface Evidence {
  seen: number;
  n: number;
  correct: number;
  low: number | null;
  high: number | null;
  seconds: number | null;
  open: number;
  repeated: number;
  guessed: number;
  sure: number;
  skips: number;
  blanks: number;
  recovered: number;
}

export interface Assessment {
  cycles: string[];
  focus: (Evidence & {
    topic:string; unit:string; appearances:number | null;
    historyLevel:string; practice:string[];
  })[];
  stats: Evidence;
  ids: string[];
  answer: string;
  scope: string;
  groups: (Evidence & {topic:string; action:string})[];
  available: number;
  by_source: Record<string, Evidence>;
  retests: number;
  planned: number;
  timing: Record<string, {median: number | null; n: number}>;
  confidence: Record<string, {correct: number; n: number}>;
  subjects: Record<string, Evidence>;
}

function accuracy(data: Evidence) {
  return data.n ? Math.round(100 * data.correct / data.n) + "%" : "No choices yet";
}

function pace(data: Evidence) {
  return data.seconds == null ? "Pace unavailable" : Math.round(data.seconds) + "s median";
}

function advice(row: Assessment["focus"][number]) {
  if (row.sure) return "You felt sure about an answer you missed. Check the rule and why the other choices fail.";
  if (row.repeated) return "You missed the same question more than once. Revisit the concept before retrying.";
  if (row.open) return `You have ${row.open} ${row.open === 1 ? "mistake" : "mistakes"} to revisit. Review the explanation, then try another question.`;
  if (row.guessed) return "You guessed correctly. Try explaining the answer before looking at the options.";
  if (row.skips || row.blanks) return "You left questions unanswered here. Try them without a timer.";

  return "Check what you remember with a short follow-up set.";
}

export function AssessmentPanel({data, submitted=false, practise, busy}: {
  data:Assessment; submitted?:boolean; practise?:(ids:string[])=>void; busy?:boolean;
}) {
  const s = data.stats;
  const covered = data.groups.filter(row => row.n > 0);
  const limited = covered.length * 2 < data.available || s.n < 5;
  return <div className="space-y-5">
    <div className="space-y-2">
      <h2 className="text-xl font-bold">{data.answer}</h2>
      <p className="leading-relaxed">
        {s.n === 0 ? "You haven’t answered any questions here yet." :
          <>You got <strong>{s.correct} of {s.n}</strong> right on your first try. </>}
        {covered.length === 1 && <span> Your answers cover just one topic, {covered[0].topic}.</span>}
        {limited && !submitted && s.n > 0 && <> {s.correct === s.n ? "Good start. " : ""}It’s too early to judge your overall strength in this area.</>}
        {!limited && s.open > 0 && <> Focus first on the {s.open} questions you still need to review.</>}
        {!limited && !s.open && !s.guessed && s.n > 0 && <> Check retention later with a fresh set.</>}
      </p>
      {!submitted && <div className="text-sm text-[var(--ef-muted)]">
        {covered.length} of {data.available} topic groups attempted
        <progress aria-label="Topic coverage" className="w-full block mt-2 h-1.5 accent-violet-400" max={data.available} value={covered.length}/>
      </div>}
    </div>
    <h3 className="font-semibold">{submitted ? "What to review" : "Where to focus next"}</h3>
    {data.focus.some(row=>!row.seen) && <p className="text-sm">
      Start with a few questions on each untested topic. Revise the ones you miss.
    </p>}
    {data.focus.map((row,i) => <article key={i} className="ef-metric-card space-y-2">
      <div className="text-xs font-semibold text-[var(--st-primary-color)]">{row.unit}</div>
      <h4 className="font-bold">{row.topic}</h4>
      {row.seen > 0 && <p className="text-sm leading-relaxed">{advice(row)}</p>}
      {row.appearances != null && <p className="text-sm text-[var(--ef-muted)]">
        {!row.seen && "Untested · "}{row.historyLevel === "unit" ? "Unit" : "Topic"} appeared in {row.appearances} of {data.cycles.length} BPSC cycles.
      </p>}
      {practise && <button className="ef-btn-secondary text-sm" disabled={busy}
        onClick={()=>practise(row.practice)}>Practise {row.practice.length} {row.practice.length === 1 ? "question" : "questions"}</button>}
    </article>)}
    <details>
      <summary className="cursor-pointer text-sm">See scores, timing and how priorities are chosen</summary>
      <p className="text-sm my-3">Repeated and confident errors come first. For untested areas, we use average question counts from the {data.cycles[0]} through {data.cycles.at(-1)} BPSC cycles where the topic matches the historical syllabus. A missing history means we only have practice evidence.</p>
    <div className="grid grid-cols-2 gap-3">
      <div className="ef-metric-card">
        <b className="block text-xl">{accuracy(s)}</b>
        {s.correct} correct from {s.n} choices
      </div>
      <div className="ef-metric-card">
        <b className="block text-xl">{pace(s)}</b>
        {data.groups.length} of {data.available} topic groups seen
      </div>
    </div>
    <div className="text-sm space-y-2">
      {s.low != null && s.high != null && <p>95% Wilson range for first choices · {Math.round(s.low*100)}–{Math.round(s.high*100)}%.
        Targeted practice can skew this range. It describes the sampled questions.</p>}
      <p>{s.open} unresolved · {s.sure} confident errors · {s.guessed} guessed correct · {s.skips} skipped · {s.blanks} blank</p>
      {submitted ? <p>{data.retests} previously seen questions</p> : <p>{s.repeated} repeated mistakes · {s.recovered} recovered on a later day</p>}
      {Object.entries(data.by_source).filter(([,row])=>row.seen > 0).map(([pool,stats]) =>
        <p key={pool}><b>{pool}</b> · {stats.correct}/{stats.n} correct · {pace(stats)}</p>)}
    </div>
    {s.n > 0 && <details>
      <summary>Timing and confidence</summary>
      {Object.entries(data.timing).map(([type,row]) => <p key={type}>
        {type === "WRONG" ? "Incorrect" : "Correct"} · {row.median == null ? "No timing data" : Math.round(row.median)+"s median across "+row.n+" choices"}
      </p>)}
      {Object.entries(data.confidence).map(([tag,row]) => <p key={tag}>
        {tag === "FIFTY_FIFTY" ? "50–50" : tag} · {row.correct}/{row.n} correct
      </p>)}
      {!Object.keys(data.confidence).length && <p>Tag your confidence during practice to see calibration.</p>}
      <p>Time includes reading and revisiting each question. Interruptions can affect the result.</p>
    </details>}
    {Object.keys(data.subjects).length > 1 && <details open>
      <summary>Subject breakdown</summary>
      {Object.entries(data.subjects).map(([name,row]) => <p className="py-1 text-sm" key={name}>
        <b>{name}</b> · {row.n ? row.correct+"/"+row.n+" correct" : "No choices yet"} · {row.open} unresolved
      </p>)}
    </details>}
    {data.groups.map((row,i)=><p className="py-2 text-sm" key={i}>{row.topic} · {row.n ? row.correct+"/"+row.n+" correct" : "No answers"} · {pace(row)}</p>)}
    {!submitted && <details className="text-sm">
      <summary>How the test is sized</summary>
      <p>For a starting estimate we aim for 39 distinct choices, about ±15 percentage points under simple random sampling at 50% accuracy. We subtract prior choices and aim for at least 10 new items and one per topic, capped at 50. This gives a study check, not an exam score forecast.</p>
      <p>Requested {data.planned} · available for this test {data.ids.length}. We cycle through topics, starting with recurring errors. Skips and blanks are tracked separately. The mock pace reference is 48 seconds per question.</p>
    </details>}
    </details>
  </div>;
}

export function SessionAssessment({sessionId}: {sessionId:string}) {
  const [data, setData] = useState<Assessment>();
  const [error, setError] = useState(false);
  useEffect(() => {
    let active = true;
    api.assessment(sessionId).then(value => {
      if (active && value.stats) setData(value);
      else if (active) setError(true);
    }).catch(() => {if (active) setError(true);});
    return () => {active = false;};
  }, [sessionId]);
  return <section className="ef-surface p-5 space-y-4">
    <h2 className="font-bold text-xl">Diagnostic report</h2>
    {data ? <AssessmentPanel data={data} submitted/> :
      <p role="status">{error ? "Report unavailable. Check Performance for the saved results." : "Analysing responses…"}</p>}
  </section>;
}
