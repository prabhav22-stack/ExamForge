import { useState } from "react";
import { ArrowRight, ChevronDown, Play } from "lucide-react";
import type { Prediction } from "./AppearanceForecast";
import { defaultEffort, studyPlan, yieldField, type Effort, type PaperReport } from "./paperPlan";
import styles from "./forecast.module.css";

const percent = (v: number) => Math.round(v * 100) + "%";
const probabilityLabel = (p: number) => {
  if (p > 0 && p < .001) return "<0.1%";
  if (p < 1 && p > .999) return ">99.9%";
  return (100*p).toFixed(1) + "%";
};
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
  const [goal, setGoal] = useState<"marks" | "cutoff">("cutoff");
  const [target, setTarget] = useState(97);
  const [costs, setCosts] = useState<Record<string, Effort>>({});
  const [ranking, setRank] = useState("default");
  const labels = { historical: "Historical mean", trend: "Simple trend", pooled: "Pooled rates",
    expected: "Calibrated counts", robust: "Robust trend", previous: "Previous forecast" };
  const preferred = report ? yieldField(report, level) : "historical";
  const rank = ranking === "default" ? preferred : ranking as keyof typeof labels;
  const [expanded, setExpanded] = useState("");
  const [limit, setLimit] = useState(10);
  const model = report?.forecast[level];
  const counts = mode === "counts" && !!model;
  const sortBy = counts ? rank : "expected";
  const ordered = [...rows];
  if (mode !== "appearance" && model)
    ordered.sort((a,b) => model[key(b)][sortBy] - model[key(a)][sortBy]);
  const breadth = new Map<string, number>();
  for (const id of Object.values(report?.parents ?? {})) breadth.set(id, (breadth.get(id) ?? 0) + 1);
  const visibleUnits = Array.from(new Set(rows.map(r => r.unit_id)));
  const effortFor = (id: string) => costs[id] ?? defaultEffort(id, breadth.get(id) ?? 3);
  const scenario = mode === "plan" && report
    ? studyPlan(report, level, ordered.map(key), hours, learning/100, cautious, unknown, {
        effort: Object.fromEntries(rows.map(r => [key(r), effortFor(r.unit_id)])),
        target: goal === "cutoff" ? target : undefined,
      }) : null;
  const plan = scenario?.plan;
  const assigned = plan ? Array.from(plan.values()).reduce((n, row) => n + row.hours, 0) : 0;
  const list = plan ? ordered.filter(r => plan.has(key(r))).sort((a,b) =>
    plan.get(key(b))!.marks - plan.get(key(a))!.marks) : ordered;
  const shown = plan ? list : list.slice(0, limit);
  const noun = level + (list.length === 1 ? "" : "s");
  return <>
    {plan && rows.length > 0 && <div className={styles.planner}>
      <label className="flex flex-wrap items-center gap-3">Planning goal
        <select value={goal} onChange={e => setGoal(e.target.value as typeof goal)}>
          <option value="marks">Expected marks</option>
          <option value="cutoff">Chance of reaching a target</option>
        </select>
      </label>
      {goal === "cutoff" && <>
        <label className="flex flex-wrap items-center gap-3">Target score
          <input type="range" min="50" max="145" value={target} onChange={e => setTarget(+e.target.value)} />
          <strong>{target} / 150</strong>
        </label>
        {scenario?.before !== undefined && scenario.after !== undefined && <p role="status">
          Estimated chance of reaching {target} marks · {probabilityLabel(scenario.before)} before study → {probabilityLabel(scenario.after)} after
        </p>}
        <p className="text-sm">Illustrative estimate from 1,024 simulated papers and a normal approximation to your score.
          The target is yours to set. Filters limit study time only. Current Affairs and unit-only questions contribute through their units. Unseen and unclassified questions use a 50% starting estimate with skipped misses. For full-mock estimates, use Score plan.</p>
      </>}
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
          <label className="flex flex-wrap items-center gap-2">Gap closed per hour at medium effort
            <input type="range" min="1" max="40" value={learning} onChange={e => setLearning(+e.target.value)} />{learning}%
          </label>
          <p>Each hour goes to the topic with the largest estimated improvement in your goal. Correcting a skip adds 1 mark. Correcting a wrong answer or penalized blank adds 1⅓. We use your mock results first, then practice results. Untried topics start at 50% accuracy with skips for misses.</p>
          <p>Conservative planning uses the upper end of your accuracy range to limit potential gains. For expected marks it also caps the trend at the historical average.</p>
        </div>
      </details>
      <details>
        <summary>Adjust effort by unit</summary>
        <p className="text-sm">Small units learn at twice the medium rate. Large units learn at half the rate. Starting estimates use subject and syllabus breadth. Each choice applies to the unit and its subtopics.</p>
        <div className="grid gap-2 max-h-72 overflow-y-auto py-2">
          {visibleUnits.map(id => <label key={id} className="flex items-center justify-between gap-2">
            {units.get(id) ?? id}
            <select value={effortFor(id)} onChange={e => setCosts({...costs, [id]: e.target.value as Effort})}>
              {["Small","Medium","Large"].map(v => <option key={v}>{v}</option>)}
            </select>
          </label>)}
        </div>
        <button className="ef-btn-secondary" onClick={() => setCosts({})}>Reset effort estimates</button>
      </details>
    </div>}
    <div className={styles.meta}>
      <span role="status">{plan ? (plan.size ? assigned+"h planned across "+list.length+" "+noun : "No hours assigned")
          : shown.length+" of "+list.length+" "+noun}</span>
      {counts && <label>Sort by <select value={ranking} onChange={e => setRank(e.target.value)}>
        <option value="default">{labels[preferred]}</option>
        {Object.entries(labels).filter(([id]) => id !== preferred).map(([id, name]) =>
          <option key={id} value={id}>{name}</option>)}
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
            {level === "unit" && r.subject_id !== "CURRENT_AFFAIRS" && <button className={styles.more} onClick={() => select(id)}>View subtopics <ArrowRight size={14}/></button>}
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
          {allocation && stats && <p>{effortFor(r.unit_id)} effort · {stats.observations
            ? `${percent(stats.penalized_rate)} of ${stats.observations} missed ${stats.mock ? "mock" : "practice"} questions carried a penalty.`
            : "No recorded misses. The scenario assumes a skip."}</p>}
          {!!stats?.attempts && <p>Estimated accuracy of {percent(stats.shrunk_mastery)} based on {stats.attempts} attempts.</p>}
          {estimate && <details open={counts}>
            <summary>Question count estimates</summary>
            <p>Calibrated model average of {estimate.expected.toFixed(2)} questions. The model puts 80% of papers in the range of {estimate.intervals["80"].join(" to ")} questions.</p>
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
