import { useState } from "react";
import { ArrowRight, ChevronDown, Play } from "lucide-react";
import type { Prediction } from "./AppearanceForecast";
import { allocate, type PaperReport } from "./paperPlan";
import styles from "./forecast.module.css";

const percent = (v: number) => Math.round(v * 100) + "%";
const key = (r: Prediction) => r.subtopic_id ?? r.unit_id;
type Level = "unit" | "subtopic";

export function PaperTable({ rows, report, mode, level, cycles, names, units, drill, select, busy, reset }: {
  rows: Prediction[]; report: PaperReport | null; mode: string; level: Level;
  cycles: string[]; names: Map<string,string>; units: Map<string,string | undefined>; busy: boolean;
  select: (unit: string) => void;
  reset?: () => void;
  drill: (id: string, subject: string, level: Level) => void;
}) {
  const [hours, setHours] = useState(10);
  const [learning, setLearning] = useState(15);
  const [cautious, setCautious] = useState(true);
  const [unknown, setUnknown] = useState(false);
  const [rank, setRank] = useState<"expected" | "robust" | "previous">("expected");
  const [expanded, setExpanded] = useState("");
  const [limit, setLimit] = useState(10);
  const model = report?.forecast[level];
  const counts = mode === "counts" && !!model;
  const sortBy = counts ? rank : "expected";
  const ordered = [...rows];
  if (mode !== "appearance" && model)
    ordered.sort((a,b) => model[key(b)][sortBy] - model[key(a)][sortBy]);
  const plan = mode === "plan" && report
    ? allocate(report, level, ordered.map(key), hours, learning/100, cautious, unknown) : null;
  const list = plan ? ordered.filter(r => plan.has(key(r))).sort((a,b) =>
    plan.get(key(b))!.marks - plan.get(key(a))!.marks) : ordered;
  const shown = plan ? list : list.slice(0, limit);
  const noun = level + (list.length === 1 ? "" : "s");
  return <>
    {plan && rows.length > 0 && <div className={styles.planner}>
      <label className="flex flex-wrap items-center gap-3">
        <strong>Time available</strong>
        <input type="range" min="1" max="100" value={hours} onChange={e => setHours(+e.target.value)} />
        <strong>{hours} {hours === 1 ? "hour" : "hours"}</strong>
      </label>
      <label><input type="checkbox" checked={unknown} onChange={e => setUnknown(e.target.checked)} /> Include topics I haven’t practised</label>
      <details>
        <summary>Adjust planning assumptions</summary>
        <div className="grid gap-2 pt-2">
          <label><input type="checkbox" checked={cautious} onChange={e => setCautious(e.target.checked)} /> Use conservative estimates</label>
          <label className="flex flex-wrap items-center gap-2">Share of remaining mistakes avoided per hour
            <input type="range" min="1" max="40" value={learning} onChange={e => setLearning(+e.target.value)} />{learning}%
          </label>
          <p>Each hour is assigned where it could add the most marks, assuming the same number of attempts and no overlap between topics. Untried topics start at 50% accuracy.</p>
          <p>Conservative estimates use the lower of past and predicted question counts and the upper end of your estimated accuracy range. Actual progress will vary.</p>
        </div>
      </details>
    </div>}
    <div className={styles.meta}>
      <span role="status">{plan ? (plan.size ? hours+"h planned across "+list.length+" "+noun : "No hours assigned")
          : shown.length+" of "+list.length+" "+noun}</span>
      {counts && <label>Sort by <select value={rank} onChange={e => setRank(e.target.value as typeof rank)}>
        <option value="expected">Predicted questions</option>
        <option value="robust">Long-term trend</option>
        <option value="previous">Previous forecast</option>
      </select></label>}
      {!plan && !counts && <span>Select a topic to see its history</span>}
      {reset && <button onClick={reset}>Clear filters</button>}
    </div>
    {!list.length && <div className="text-center px-4 py-8">
      {!rows.length ? "No matches. Try a shorter search or clear your filters." :
        !unknown ? <>No eligible practice results in this selection.
          <button className="ef-btn-secondary mx-2" onClick={() => setUnknown(true)}>Include untried topics</button></>
        : "No estimated gains here. Try a broader selection or adjust the planning assumptions."}
    </div>}
    {shown.map((r,i) => {
      const id = key(r);
      const title = r.subtopic_name ?? r.unit_name;
      const estimate = model?.[id];
      const stats = report?.mastery[level][id];
      const allocation = plan?.get(id);
      const open = expanded === id;
      const seen = r.hit_history.filter(v => v > 0).length;
      return <article key={id} className={styles.item}>
        <div className={styles.row}>
          <span className={styles.number}>{i+1}</span>
          <div className="min-w-0">
            <div className={styles.subject}>{names.get(r.subject_id)}</div>
            <button className={styles.title} aria-expanded={open} aria-controls={"info-"+id}
              onClick={() => setExpanded(open ? "" : id)}>
              {title} <ChevronDown size={16} aria-hidden />
            </button>
            {level === "unit" && <button className={styles.more} onClick={() => select(id)}>View subtopics <ArrowRight size={14}/></button>}
          </div>
          <div className={styles.score}>
            {allocation ? <><strong>{allocation.hours} {allocation.hours === 1 ? "hour" : "hours"}</strong>
              <div className={styles.meter}><span style={{width:percent(allocation.hours/hours)}} /></div>
              <small>{stats?.attempts ? percent(stats.shrunk_mastery)+" est. accuracy" : "No practice yet"}</small></>
              : counts && estimate ? <><strong>{estimate[rank].toFixed(1)}</strong>
                <small>{rank === "robust" ? "trend" : rank === "previous" ? "previous" : "questions"}</small></>
              : <><strong>{percent(r.probability)}</strong> chance
                <div className={styles.meter}><span style={{width:percent(r.probability)}} /></div></>}
          </div>
          <button className={i === 0 ? "ef-btn-primary" : "ef-btn-secondary"} disabled={busy}
            aria-label={"Practice "+title} onClick={() => drill(id,r.subject_id,level)}>
            <Play size={14} aria-hidden /> Practice
          </button>
        </div>
        <div id={"info-"+id} hidden={!open} className={styles.info}>
          {level === "subtopic" && <p><b>Unit</b> · {units.get(r.unit_id)}</p>}
          <p>Appeared in {seen} of {cycles.length} exam cycles, averaging {r.mean.toFixed(1)} questions per paper.</p>
          <div className="flex flex-wrap gap-2 my-2">{r.hit_history.map((v,j) =>
            <span key={j} className={styles.cycle} data-hit={v > 0}>{cycles[j]} · {v === 1 ? "Yes" : v ? "One paper" : "No"}</span>)}</div>
          <p>Leaving out one cycle at a time changes the estimated chance to {percent(r.omit_low)}–{percent(r.omit_high)}.</p>
          {allocation && <p>This time could add about {allocation.marks.toFixed(2)} marks under the selected assumptions.</p>}
          {!!stats?.attempts && <p>Estimated accuracy of {percent(stats.shrunk_mastery)} based on {stats.attempts} attempts.</p>}
          {estimate && <details open={counts}>
            <summary>Question count estimates</summary>
            <p>Predicted average of {estimate.expected.toFixed(2)} questions. The model puts 80% of papers in the range of {estimate.intervals["80"].join(" to ")} questions.</p>
            <p>Chance of zero questions · {percent(estimate.zero)}. Chance of three or more · {percent(estimate.three_plus)}.</p>
            <p>Long-term trend · {estimate.robust.toFixed(2)} questions. Previous forecast · {estimate.previous.toFixed(2)}.</p>
          </details>}
          {r.study_concepts?.map(c => <p key={c.question_id}>{c.concept} ({c.question_id})</p>)}
          {level === "unit" && report?.evidence[id]?.map(c =>
            <p key={c.questions.join()}>Possible repeat · {c.theme} · {c.questions.join(", ")}</p>)}
        </div>
      </article>;
    })}
    {shown.length > 0 && !plan && list.length > 10 && <div className="flex justify-center p-4 gap-3">
      {shown.length < list.length && <button className="ef-btn-secondary" onClick={() => setLimit(limit+10)}>Show {Math.min(10,list.length-shown.length)} more</button>}
      {limit > 10 && <button className="ef-btn-secondary" onClick={() => setLimit(10)}>Show top 10</button>}
    </div>}
    {plan && !!plan.size && <p className="p-4 text-sm">Estimated gain of {Array.from(plan.values()).reduce((sum,x)=>sum+x.marks,0).toFixed(2)} marks if the planning assumptions hold.</p>}
  </>;
}
