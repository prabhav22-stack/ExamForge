import Link from "next/link";
import { useEffect, useState } from "react";
import { ArrowRight, Clock3, Target, Sparkles, Play } from "lucide-react";
import { Readiness } from "./Readiness";
import { api } from "@/lib/api";
import styles from "./scorePlan.module.css";

type Snapshot = { mean: number; central80: number[]; chance: Record<string, number>; draws: number };
type Assignment = { id: string; name: string; unit: string; subject: string; hours: number;
  gain: number; volume: number; accuracy: number; playable: number };
export type ScoreReport = {
  personal: boolean; pooled: boolean; days: number; hours: number; allocated: number;
  slow: number; fast: number; residual: number; unknown: number;
  before: Snapshot; after: Snapshot; rows: Assignment[];
  calendar: {date: string; blocks: {id: string; review: boolean}[]}[];
  targets: {mark: number; hours: number | null; correct: number; baseline: number | null; gap: number}[];
  evidence: { mocks: number; fresh: number; repeats: number; checks: number; loss: number[][] | null;
    calibration: {tag:string; right:number; wrong:number; low:number; high:number; net:number}[]; last: {date: string; fresh: number; blanks: number; score: number} | null };
};

function odds(p: number) {
  if (p === 0) return "No hits";
  if (p === 1) return "All draws";
  return p < .001 ? "<0.1%" : p > .999 ? ">99.9%" : (p*100).toFixed(1) + "%";
}

const one = (n: number) => n.toFixed(1);
const mockUrl = "/practice?quick=Mock+tests";
const confidence: Record<string,string> = { SURE: "Sure", GUESS: "Guess", FIFTY_FIFTY: "50–50" };

function downloadCalendar(data: ScoreReport) {
  const topics = new Map(data.rows.map(r => [r.id, r.name]));
  const lines = data.calendar.flatMap(d => d.blocks.map((b, i) =>
    [d.date, String(i + 1), b.review ? "Closed-book retest" : "Recall and practise",
      topics.get(b.id) || b.id, "30"].map(v => '"' + v.replaceAll('"', '""') + '"').join(",")));
  const url = URL.createObjectURL(new Blob(["\uFEFFDate,Block,Activity,Topic,Minutes\r\n" + lines.join("\r\n")], {type:"text/csv;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "ExamForge-study-plan.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export type ScoreProps = {
  drill: (id: string, subject: string, level: "subtopic" | "unit") => void; busy: boolean; refresh: number;
};

export function ScorePlan(props: ScoreProps) {
  const [timed, setTimed] = useState(false);
  return <div className={styles.panel}>
    <div role="group" aria-label="Score model" className={styles.controls}>
      <button aria-pressed={!timed} onClick={() => setTimed(false)}>Priority units</button>
      <button aria-pressed={timed} onClick={() => setTimed(true)}>Plan with hours</button>
    </div>
    {timed ? <TimePlan {...props}/> : <Readiness {...props}/>}
  </div>;
}

function TimePlan({ drill, busy, refresh }: ScoreProps) {
  const [hours, setHours] = useState("100");
  const [manual, setManual] = useState(false);
  const [correct, setCorrect] = useState("75");
  const [skips, setSkips] = useState("0");
  const [showAll, setShowAll] = useState(false);
  const [day, setDay] = useState(0);
  const [retry, setRetry] = useState(0);
  const [response, setResponse] = useState<{key: string; data?: ScoreReport; error?: string}>();
  const key = [hours, correct, skips, manual, refresh, retry].join("/");
  const data = response?.key === key ? response.data : undefined;
  const invalid = hours === "" || +hours < 0 || +hours > 5000 || (+hours * 2) % 1 !== 0
    ? "Enter 0 to 5,000 hours in half-hour steps."
    : ![correct, skips].every(s => s !== "" && Number.isInteger(+s) && +s >= 0) || +correct + +skips > 150
    ? "Enter whole numbers for correct answers and explicit skips, adding up to at most 150." : "";
  useEffect(() => {
    if (invalid) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      api.getScorePlan(+hours, +correct, +skips, !manual, controller.signal)
        .then(value => { if (!controller.signal.aborted) setResponse({ key, data: value }); })
        .catch(e => { if (!controller.signal.aborted) setResponse({ key, error: e.message || "Could not load score plan" }); });
    }, 250);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [key, hours, correct, skips, manual, invalid]);

  const evidence = data?.evidence;
  const agenda = data?.calendar[day] ?? data?.calendar[0];
  const next = data?.rows.find(r => r.id === agenda?.blocks[0]?.id);
  const hasMocks = Boolean(evidence?.mocks);
  const error = response?.key === key ? response.error : undefined;
  return <section className={styles.panel} aria-label="Score plan">
    <div className="ef-surface p-5 space-y-4">
      <div className={styles.top}>
        <h2><Target size={21}/>Plan for 100 or 110 marks</h2>
        <Link href={mockUrl}>Take a timed mock <ArrowRight size={15}/></Link>
      </div>
      <div className={styles.controls}>
        <label>Study hours
          <input type="number" min="0" max="5000" step="0.5" value={hours} onChange={e => setHours(e.target.value)}/>
        </label>
        <div className="flex gap-2 flex-wrap">
          {[50, 100, 170, 250].map(h => <button key={h} aria-pressed={+hours === h} onClick={() => setHours(String(h))}>{h} h</button>)}
        </div>
        <label className={styles.manual}><input type="checkbox" checked={manual} onChange={e => {
          setManual(e.target.checked);
          if (!e.target.checked) { setCorrect("75"); setSkips("0"); }
        }}/> Try my own numbers</label>
      </div>
      {manual && <div className={styles.controls}>
        <label>Correct<input type="number" min="0" max="150" value={correct} onChange={e => setCorrect(e.target.value)}/></label>
        <label>Explicit skips<input type="number" min="0" max="150" value={skips} onChange={e => setSkips(e.target.value)}/></label>
        {!invalid && <p>{150 - +correct - +skips} wrong or blank · {one(+correct-(150 - +correct - +skips)/3)} net marks</p>}
      </div>}
      {invalid && <p role="alert">{invalid}</p>}
      {error && <p role="alert">{error} <button className="underline" onClick={() => setRetry(v => v+1)}>Retry</button></p>}
      {!invalid && !error && !data && <p role="status">Simulating papers and allocating study blocks…</p>}
      {data && evidence && <p className={styles.note}>
        {data.personal ? <>
          {evidence.mocks} qualifying {evidence.mocks === 1 ? "mock" : "mocks"} · {evidence.fresh} first-seen questions · Last measured {evidence.last?.date}.
          {data.pooled ? " Using your overall rates while unit evidence is limited." : " Unit estimates passed the rolling comparison."}
        </> : manual ? "What-if scenario using the counts above. It won’t change your records." :
          "Example only · 75 correct, 75 wrong. No qualifying full mock found. Enter your own numbers or take a mock to set your baseline."}
        {manual && hasMocks && " Clear the checkbox to return to your mock results."}
      </p>}
    </div>

    {data && evidence && <>
      <div className={styles.hero}>
        <div>
          <span>{data.personal ? "Mock-based estimate" : "Illustrative scenario"}</span>
          <h3 aria-live="polite">{one(data.before.mean)} <ArrowRight/> <b>{one(data.after.mean)}</b> <small>/ 150</small></h3>
          <p>Mean score before and after {data.allocated} study hours. Middle 80% of simulated final scores range from {one(data.after.central80[0])} to {one(data.after.central80[1])}.</p>
        </div>
        <div className={styles.context}>
          <b><Clock3 size={16}/> {data.days ? one(data.hours/data.days)+" h/day over "+data.days+" days" : "Check your target date"}</b>
          <p>With study costs 30% higher or lower, the same plan averages {one(data.slow)} to {one(data.fast)} marks.</p>
          <Link href="/settings#target-date">Review exam date ↗</Link>
        </div>
      </div>
      <p className={styles.caution}>The learning curve is assumed. Check progress with fresh timed papers.
        {data.days > 0 && data.hours/data.days > 10 && " This budget requires over 10 hours per day. Try a smaller budget."}</p>
      <div className={styles.targets}>
        {data.targets.map(t => <article key={t.mark} className="ef-surface p-5">
          <div className={styles.top}><h2>{t.mark}+ marks</h2>
            <strong>{t.gap > 0 ? (t.gap < .1 ? "<0.1" : one(t.gap))+" short of target" : "Mean meets target"}</strong></div>
          <progress aria-label={"Progress to "+t.mark} value={Math.max(0, Math.min(t.mark, data.after.mean))} max={t.mark}/>
          <p>Simulated hits · {odds(data.before.chance[t.mark])} → {odds(data.after.chance[t.mark])}</p>
          <p>{t.hours === null ? "Mean stays below target through 5,000 h." : t.hours === 0 ? "Starting mean is already at target." :
            t.hours+" total hours to reach this mean under the assumed curve."}</p>
          <p>Attempting all 150 takes {t.correct} correct on exam day.
            {t.baseline !== null && " For a uniform starting profile with no skips, the model needs at least "+t.baseline+" correct before "+data.hours+" h of study."}</p>
        </article>)}
      </div>
      {data.personal && evidence.last && <div className="ef-surface p-5 space-y-3">
        <div className={styles.top}><h2>Check your exam strategy</h2>
          <Link href="/guide?prompt=Retry+confident+errors">Review confident errors <ArrowRight size={15}/></Link>
        </div>
        <p>Last qualifying mock · {evidence.last.fresh} fresh questions, {one(evidence.last.score)} marks scaled to 150.
          {evidence.last.blanks ? " Explicit skips on "+evidence.last.blanks+" blanks would have saved "+one(evidence.last.blanks/3)+" marks." : " No blank penalties on those items."}</p>
        {evidence.calibration.map(row => <div key={row.tag}>
          <b>{confidence[row.tag]} · {row.right} correct, {row.wrong} wrong · {one(row.net)} net marks</b>
          <p>90% accuracy interval {Math.floor(row.low*100)}–{Math.ceil(row.high*100)}%. {row.low > .25
            ? "This group clears the 25% break-even level." : row.high < .25
            ? "This group falls below break-even. Practise elimination and use E when uncertain."
            : "Too close to call. Keep tagging decisions during mocks."}</p>
        </div>)}
        <p>Tag answers before checking them. Previous results are a guide for similar questions. They do not determine whether to answer any one question.</p>
      </div>}
      {data.hours > data.days * 24 && <p role="alert">The budget exceeds the time left before the target date. Reduce hours or update the date to generate a calendar.</p>}
      {next && agenda && <div className="ef-surface p-5 space-y-3">
        <div className={styles.top}><h2>Spaced study calendar</h2>
          <button className="ef-btn-secondary" onClick={() => downloadCalendar(data)}>Download CSV</button>
        </div>
        <select className="ef-btn-secondary" aria-label="Study day" value={data.calendar[day] ? day : 0}
          onChange={e => setDay(Number(e.target.value))}>
          {data.calendar.map((d,i) => <option key={d.date} value={i}>{d.date} · {d.blocks.length/2} h</option>)}
        </select>
        <strong className="block">First 30 minutes · {next.name}</strong>
        <p>Spend 10 minutes recalling key facts without notes, 10 answering questions and 10 correcting mistakes. Revisit misses in Revision, then try unfamiliar questions on the same topic.</p>
        <div className="flex flex-wrap gap-2">
          {next.playable > 0 && <button className="ef-btn-primary text-sm" disabled={busy}
            onClick={() => drill(next.id, next.subject, "subtopic")}>Practise now <Play size={14}/></button>}
          <Link className="ef-btn-secondary" href={"/guide?mode=Teach+back&prompt="+encodeURIComponent("Coach me through a BPSC recall exercise on "+next.name+". Ask me one question at a time.")}>
            <Sparkles size={15}/> Teach back</Link>
          <Link className="ef-btn-secondary" href="/revision">Review mistakes</Link>
        </div>
        <details><summary>All {agenda.blocks.length} blocks for this day</summary>
          <ol>{agenda.blocks.map(({id,review},i) => <li key={i}>{i*30}–{(i+1)*30} min · {review ? "Retest" : "Study"} · {data.rows.find(row => row.id === id)?.name}</li>)}</ol>
        </details>
      </div>}
      {data.rows.length > 0 && <div className="ef-surface p-5">
        <div className={styles.top}><h2>Where to spend your time</h2><span>By modeled gain</span></div>
        {(showAll ? data.rows : data.rows.slice(0, 6)).map(row => <div className={styles.line} key={row.id}>
          <div><strong>{row.name}</strong>
            <p>{one(row.volume)} expected questions · {Math.round(row.accuracy*100)}% starting accuracy</p></div>
          <div><b>{row.hours} h</b><p>+{row.gain.toFixed(2)} marks</p></div>
          {row.playable > 0 ? <button disabled={busy} className="ef-btn-secondary" onClick={() => drill(row.id, row.subject, "subtopic")}>Practise</button>
            : <Link className="ef-btn-secondary" href={"/guide?mode=Notes&topic="+encodeURIComponent(row.name)}>Study notes</Link>}
        </div>)}
        {data.rows.length > 6 && <button className="mt-3 underline text-sm" onClick={() => setShowAll(v => !v)}>{showAll ? "Show fewer" : "Show all "+data.rows.length+" topics"}</button>}
      </div>}
      <details className="ef-surface p-5">
        <summary>What the model knows and assumes</summary>
        <p>Only full 150-question mocks with at least 75 first-seen questions qualify. Earlier practice and repeat exposures don’t count toward readiness. {evidence.repeats} repeats excluded. Older mock evidence loses half its weight every 45 days relative to the last mock.</p>
        {evidence.last && <p>Latest qualifying mock · {evidence.last.fresh} fresh questions. {evidence.last.blanks} unmarked rows cost {one(evidence.last.blanks/3)} marks on those questions. Explicit E skips earn zero.</p>}
        {evidence.loss && <p>{evidence.checks} forward checks. Overall versus unit log loss {evidence.loss[0][0].toFixed(3)} / {evidence.loss[1][0].toFixed(3)} and Brier score {evidence.loss[0][1].toFixed(3)} / {evidence.loss[1][1].toFixed(3)}. Lower is better. Both must improve across at least two checks on average.</p>}
        <p>{data.after.draws.toLocaleString("en-IN")} simulated outcomes across 1,024 paper mixes. No hits means the simulation saw none. A wrong or blank response costs ⅓. The expected-value break-even probability for answering instead of skipping is 25%.</p>
        <p>Each half-hour goes to the largest remaining expected gain. The model assumes diminishing returns toward 92% accuracy and 6–24 hours per topic to close roughly 63% of the gap. It assumes gains last through exam day. The central range excludes uncertainty in learning speed and future paper difficulty.</p>
        <p>All 150 slots count. On average {one(data.residual)} questions lack a subtopic, including {one(data.unknown)} without a unit. They receive baseline accuracy and no study boost. This plan always uses the entire syllabus.</p>
      </details>
    </>}
  </section>;
}
