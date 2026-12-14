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

export function AssessmentPanel({data, submitted=false}: {data:Assessment; submitted?:boolean}) {
  const s = data.stats;
  return <div className="space-y-4">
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
      {Object.entries(data.by_source).map(([pool,stats]) =>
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
    {data.groups.length > 0 && <div className="space-y-3">
      <h3 className="font-bold">What to study next</h3>
      {data.groups.slice(0,5).map((row,i)=><article key={i} className="ef-metric-card space-y-1">
        <h4 className="font-semibold">{row.topic}</h4>
        <p className="text-sm text-[var(--ef-muted)]">{row.correct}/{row.n} correct · {row.open} unresolved · {pace(row)}</p>
        <p>{row.action}</p>
      </article>)}
      {data.groups.length > 5 && <details>
        <summary>Remaining topics</summary>
        {data.groups.slice(5).map((row,i)=><p className="py-2" key={i}>{row.topic} · {row.correct}/{row.n} · {pace(row)} · {row.action}</p>)}
      </details>}
    </div>}
    {!submitted && <details className="text-sm">
      <summary>How the test is sized</summary>
      <p>For a starting estimate we aim for 39 distinct choices, about ±15 percentage points under simple random sampling at 50% accuracy. We subtract prior choices and aim for at least 10 new items and one per topic, capped at 50. This gives a study check, not an exam score forecast.</p>
      <p>Requested {data.planned} · available for this test {data.ids.length}. We cycle through topics, starting with recurring errors. Skips and blanks are tracked separately. The mock pace reference is 48 seconds per question.</p>
    </details>}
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
