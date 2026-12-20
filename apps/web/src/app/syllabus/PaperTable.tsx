import { useState } from "react";
import type { Prediction } from "./AppearanceForecast";
import { allocate, type PaperReport } from "./paperPlan";

const percent = (v: number) => Math.round(v*100)+"%";
const key = (r: Prediction) => r.subtopic_id ?? r.unit_id;
type Level = "unit" | "subtopic";

export function PaperTable({ rows, report, planning, level, cycles, names, drill, select, busy }: {
  rows: Prediction[]; report: PaperReport; planning: boolean; level: Level;
  cycles: string[]; names: Map<string,string>; busy: boolean;
  select: (unit: string) => void;
  drill: (id: string, subject: string, level: Level) => void;
}) {
  const [hours, setHours] = useState(10);
  const [learning, setLearning] = useState(15);
  const [cautious, setCautious] = useState(true);
  const [unknown, setUnknown] = useState(false);
  const [rank, setRank] = useState<"expected" | "robust" | "previous">("expected");
  const model = report.forecast[level];
  const sortBy = planning ? "expected" : rank;
  const ordered = [...rows].sort((a,b) => model[key(b)][sortBy] - model[key(a)][sortBy]);
  const plan = planning ? allocate(report, level, ordered.map(key), hours, learning/100, cautious, unknown) : null;
  if (plan) ordered.sort((a,b) => (plan.get(key(b))?.marks ?? 0) - (plan.get(key(a))?.marks ?? 0));
  return <div className="ef-surface p-4 space-y-4 text-sm">
    {!planning && <div className="flex flex-wrap items-center gap-3">
      <label>Rank by <select className="px-2 py-1 rounded bg-[var(--st-background-color)] border border-[var(--ef-line)]"
        value={sortBy} onChange={e=>setRank(e.target.value as typeof rank)}>
        <option value="expected">New expected counts</option>
        <option value="robust">Robust trend</option>
        <option value="previous">Previous joint model</option>
      </select></label>
      <span>Ranges and probabilities use the new count model.</span>
    </div>}
    {plan && <div className="space-y-3">
      <div className="flex flex-wrap gap-4 items-center">
        <label>Hours · {hours} <input type="range" min="1" max="100" value={hours} onChange={e => setHours(+e.target.value)} /></label>
        <label>Gap closed per hour · {learning}% <input type="range" min="1" max="40" value={learning} onChange={e => setLearning(+e.target.value)} /></label>
        <label><input type="checkbox" checked={cautious} onChange={e=>setCautious(e.target.checked)} /> Cautious</label>
        <label><input type="checkbox" checked={unknown} onChange={e=>setUnknown(e.target.checked)} /> Include unmeasured topics</label>
      </div>
      <p>Allocates whole hours within your filters. Each hour closes the selected share of the remaining accuracy gap,
        assuming unchanged attempts and no overlap. Cautious mode uses the smaller of historical and model yields
        and the upper end of the 80% mastery interval. Unmeasured topics start with a 50% prior.</p>
      <strong>{plan.size ? Array.from(plan.values()).reduce((s,x)=>s+x.marks,0).toFixed(2)+" potential extra marks across "+plan.size+" topics under these assumptions."
        : "No eligible topics. Try a drill first or change the filters and assumptions."}</strong>
    </div>}
    <p>The 80% range estimates usable question counts on a future paper. Check historical coverage at your study budget.
      {level === "unit" && " Expand a unit’s history to inspect possible repeats flagged by text similarity."}</p>
    <div className="overflow-x-auto">
      <table className="w-full text-left tabular-nums">
        <thead><tr>{["Rank",level === "unit" ? "Unit" : "Subtopic", ...(planning ? ["Hours","Gain","Mastery"] : []),
          "Expected Q",...(!planning ? ["Robust Q","Previous Q"] : []),"80% range","Zero Q","3+ Q","Past Q","Practice"].map(h =>
          <th className="p-2 whitespace-nowrap" key={h}>{h}</th>)}</tr></thead>
        <tbody>{ordered.map((r,i) => {
          const id = key(r);
          const estimate = model[id];
          const stats = report.mastery[level][id];
          const allocation = plan?.get(id);
          return <tr key={id} className="border-t border-[var(--ef-line)]">
            <td className="p-2">{i+1}</td>
            <td className="min-w-56 p-2">
              <div className="text-xs text-[var(--ef-muted)]">{names.get(r.subject_id)}</div>
              {level === "unit" ? <button className="text-left font-semibold hover:underline" onClick={()=>select(id)}>{r.unit_name} ›</button> :
                <strong>{r.subtopic_name}</strong>}
              {r.study_concepts?.map(c=><p key={c.question_id} className="text-xs">{c.concept} ({c.question_id})</p>)}
              <details className="text-xs mt-1"><summary className="cursor-pointer">Appearance history</summary>
                <div className="flex flex-wrap gap-1 my-2">{r.hit_history.map((v,j) =>
                  <span key={j} className="p-1 rounded" style={{backgroundColor:"rgba(99,102,241,"+(.06+.25*v)+")"}}>{cycles[j]} · {percent(v)}</span>)}</div>
                {level === "unit" && report.evidence[id]?.map(c =>
                  <p key={c.questions.join()} className="my-1">Possible repeat · {c.theme} · {c.questions.join(", ")}</p>)}
              </details>
            </td>
            {planning && <><td className="p-2 font-bold">{allocation?.hours ?? 0}</td><td className="p-2">{allocation?.marks.toFixed(2) ?? "—"}</td>
              <td className="p-2">{stats.attempts ? percent(stats.shrunk_mastery)+" ("+stats.attempts+")" : "Unmeasured"}</td></>}
            <td className="p-2 font-bold">{estimate.expected.toFixed(2)}</td>
            {!planning && <td className="p-2">{estimate.robust.toFixed(2)}</td>}
            {!planning && <td className="p-2">{estimate.previous.toFixed(2)}</td>}
            <td className="p-2">{estimate.intervals["80"].join("–")}</td>
            <td className="p-2">{percent(estimate.zero)}</td><td className="p-2">{percent(estimate.three_plus)}</td>
            <td className="p-2">{r.mean.toFixed(2)}</td>
            <td><button className="ef-btn-secondary" disabled={busy} onClick={()=>drill(id,r.subject_id,level)}>Drill</button></td>
          </tr>;
        })}</tbody>
      </table>
      {!rows.length && <p className="p-4">No matching topics.</p>}
    </div>
  </div>;
}
