import { useReviewList } from "./useReviewList";
import Link from "next/link";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { ScoreProps } from "./ScorePlan";
import styles from "./scorePlan.module.css";

type Stats = { marks:number; questions:number; chance:number };
type Tail = {chance:number; mean:number; low:number; deficit:number};
type Risk = {rho:number; additions:number[] | null; floor:number; extendedFloor:number;
  fullFloor:number; buffered:Tail; extended:Tail};
type Coverage = {selected:number[]; compact:number[] | null; required:number; feasible:boolean;
  floor:number; fraction:number; score:Tail;
  folds:{cycle:string; size:number; marks:number; counts:number[]; met:boolean; feasible:boolean}[]};
type Lean = {rho:number; order:number[]; minimum:number|null; bound:number|null; fitted:number[]|null;
  replay:{cycle:string; sitting:number; total:number; covered:number[]}[];
  frontier:{size:number; risks?:Record<string,Tail & {independent:number}>; outside:number|null; mock:{weight:number; net:number}|null}[]};
type Unit = { id:string; name:string; group:string; subject:string; volume:number; probability:number; playable:number };
export type ReadinessReport = {
  units: Unit[];
  plans:(Stats & {target:number; selected:number[]; extra:number[]; buffered:Stats; floor:number; risk?:Risk; coverage?:Coverage; lean?:Lean})[];
  evidence:{fresh:number; mocks:number};
  estimate:{mean:number; central80:number[]} | null;
  focus:{id:string; loss:number}[];
};
const pct = (v:number) => (100*v).toFixed(1)+"%";

export function Readiness({drill, busy, refresh}: ScoreProps) {
  const [accuracy,setAccuracy] = useState(90);
  const [strategy,setStrategy] = useState("lean");
  const [budget,setBudget] = useState(0);
  const [outside,setOutside] = useState(0);
  const {reviewed,storageIssue,toggleReviewed} = useReviewList();
  const [filter,setFilter] = useState("");
  const [remaining,setRemaining] = useState(false);
  const [goal,setGoal] = useState(110);
  const [report,setReport] = useState<ReadinessReport>();
  const [error,setError] = useState("");
  const [retry,setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    api.getReadiness(accuracy,controller.signal).then(data => {
      if (!controller.signal.aborted) {setReport(data);setError("");}
    }).catch(e => {if (!controller.signal.aborted) setError(e.message);});
    return () => controller.abort();
  },[accuracy,refresh,retry]);
  const plan = report?.plans.find(p=>p.target===goal);
  const coverage = strategy === "robust" ? plan?.coverage : undefined;
  const lean = strategy === "lean" ? plan?.lean : undefined;
  const match = lean?.frontier.find(f=>f.outside!==null && f.outside<=outside/100+1e-9);
  const size = budget || match?.size || lean?.order.length || 0;
  const profile = lean?.frontier.find(f=>f.size===size);
  const riskAtSize = profile?.risks?.[outside];
  const thresholdPlan = lean?.frontier.find(f=>(f.risks?.[outside]?.chance ?? 0)>=.8);
  const replay = lean?.replay.map(f=>{
    const q = f.covered[size-1];
    const marks = q*(4*accuracy-100)/300 + (f.total-q)*Math.max(0,4*outside-100)/300;
    return {...f,q,marks};
  }) || [];
  const cycles = [...new Set(replay.map(r=>r.cycle))];
  const passed = cycles.filter(c=>replay.filter(r=>r.cycle===c).every(r=>r.marks>=goal-1e-9)).length;
  const selected = (lean?.order.slice(0,size) ?? coverage?.selected ?? plan?.selected)?.map(i=>report!.units[i]) || [];
  const done = selected.filter(r=>reviewed.includes(r.id)).length;
  const filtered = selected.filter(r=>(!remaining || !reviewed.includes(r.id)) &&
    (r.name+" "+r.group).toLowerCase().includes(filter.trim().toLowerCase()));
  const groups = Array.from(new Set(filtered.map(r=>r.group)));
  const extra = coverage || lean ? [] : plan?.extra.map(i=>report!.units[i]) || [];
  const risk = plan?.risk;
  const additions = risk?.additions?.map(i=>report!.units[i]) || [];
  const bufferedSize = selected.length + extra.length;
  function line(r:Unit) {
    const rank = selected.indexOf(r)+1;
    const loss = report?.focus.find(x=>x.id===r.id)?.loss;
    return <div key={r.id} className={styles.line}>
      <div><label className={styles.reviewUnit}>
        <input type="checkbox" aria-label={"Reviewed "+r.name} checked={reviewed.includes(r.id)} onChange={()=>toggleReviewed(r.id)}/>
        <strong>{rank ? "#"+rank+" · " : ""}{r.name}</strong></label>
        <p>{pct(r.probability)} appearance · {r.volume.toFixed(1)} expected questions
          {loss !== undefined && " · "+loss.toFixed(1)+" estimated marks at risk"}</p>
      </div>
      <Link className="ef-btn-secondary" href={"/guide?mode=Notes&prompt="+encodeURIComponent("Reverse engineer PYQs for "+r.name)}>PYQ notes</Link>
      {!!r.playable && <button className="ef-btn-secondary" disabled={busy} onClick={()=>drill(r.id,r.subject,"unit")}>Practise</button>}
    </div>;
  }
  return <>
    <div className="ef-surface p-5 space-y-3">
      <div className={styles.top}><h2>72nd BPSC · Minimum unit list</h2><Link href="/practice?quick=Mock+tests">Check with a mock ↗</Link></div>
      <div className={styles.controls}>
        {[100,110].map(t=><button key={t} aria-pressed={goal===t} onClick={()=>setGoal(t)}>{t}+ marks</button>)}
        <label>Accuracy on covered questions
          <select className="ef-btn-secondary" value={accuracy} onChange={e=>{setReport(undefined);setError("");setOutside(0);setAccuracy(+e.target.value);}}>
            {[70,75,80,85,90,95,100].map(a=><option key={a} value={a}>{a}%</option>)}
          </select>
        </label>
      </div>
      <div className={styles.controls}>
        <button aria-pressed={strategy==="lean"} onClick={()=>setStrategy("lean")}>Compact plan</button>
        <button aria-pressed={strategy==="robust"} onClick={()=>setStrategy("robust")}>Protect against topic shifts</button>
        <button aria-pressed={strategy==="mean"} onClick={()=>setStrategy("mean")}>Minimum forecast mean</button>
      </div>
      <p>Choose an accuracy you can sustain on unfamiliar questions. Answer every covered question. {lean && outside ? "The selected outside accuracy applies to every other mapped question. Skip unmapped questions." : "Explicitly skip everything else."} No study hours are assumed.</p>
      {report && <p>{report.estimate ? "Current mock estimate "+report.estimate.mean.toFixed(1)+" / 150 from "+report.evidence.fresh+" fresh responses." : "No qualifying full mock yet. The selected accuracy is hypothetical."}</p>}
    </div>
    {error ? <button onClick={()=>setRetry(v=>v+1)}>Retry · {error}</button> : !report ? <p role="status">Comparing unit combinations…</p> :
      !plan ? <p>Forecast unavailable. Check the snapshot before planning.</p> : <>
      {lean && profile ? <>
        <section aria-label="Compact plan" className="ef-surface p-5 space-y-3">
          <div className={styles.controls}>
            <label>Study budget
              <select className="ef-btn-secondary" value={budget} onChange={e=>setBudget(+e.target.value)}>
                <option value={0}>Smallest passing size</option>
                {lean.frontier.map(f=><option key={f.size} value={f.size}>{f.size} units</option>)}
              </select>
            </label>
            <label>Accuracy outside your list
              <select className="ef-btn-secondary" value={outside} onChange={e=>setOutside(+e.target.value)}>
                <option value={0}>Skip all</option>
                {[40,45,50,55,60,65,70,75,80].filter(p=>p<accuracy).map(p=><option key={p} value={p}>{p}% scenario</option>)}
              </select>
            </label>
          </div>
          <h2>{size} of {lean.order.length} units · {passed}/{cycles.length} cycles at {goal}+</h2>
          {riskAtSize && <div className={styles.riskPanel}>
            <div className={styles.top}>
              <h3>Chance of {goal}+ on replayed papers</h3>
              {thresholdPlan && thresholdPlan.size !== size && <button onClick={()=>setBudget(thresholdPlan.size)}>
                Try {thresholdPlan.size} units for ≥80% clustered odds ↗
              </button>}
            </div>
            <div className={styles.riskGrid} aria-live="polite">
              <div>Independent errors<strong>{pct(riskAtSize.independent)}</strong>
                <progress value={riskAtSize.independent} max={1} aria-label="Chance with independent errors"/></div>
              <div>Clustered errors<strong>{pct(riskAtSize.chance)}</strong>
                <progress value={riskAtSize.chance} max={1} aria-label="Chance with clustered errors"/></div>
              <div>Lowest 10% average<strong>{riskAtSize.low.toFixed(1)} <small>marks</small></strong></div>
            </div>
            <details><summary>How to read these odds</summary>
              <p>Each cycle has equal weight, split between its sittings. We count a correct answer as +1, a miss as −⅓ and an explicit skip as zero. Unmapped questions are skipped.</p>
              <p>The first estimate treats answers as independent. The second lets errors cluster within each group of questions, with an assumed correlation of {lean.rho}. Covered and outside groups vary independently. The lowest 10% average uses this second model.</p>
              <p>The clustered model averages {riskAtSize.mean.toFixed(1)} marks. The average shortfall is {riskAtSize.deficit.toFixed(1)} marks, counting zero when you reach {goal}. These estimates depend on your chosen accuracy and historical question mixes.</p>
            </details>
          </div>}
          <p>Weakest sitting averaged <strong>{Math.min(...replay.map(r=>r.marks)).toFixed(2)} marks</strong>.
            {match ? " The smallest passing size in this replay is "+match.size+" units." : " Even full coverage falls short. Check the accuracy assumptions."}</p>
          <p className={styles.caution}>Each ranking used earlier cycles only. We chose the ranking method and size after reviewing the results. These are hypothetical means, not observed passes.</p>
          {profile.outside === null ? <p>Even perfect answers elsewhere would leave a gap in this scenario.</p> :
            profile.outside > 0 ? <p>For {size} units to reach {goal}+ in every replay, you would need at least <strong>{(Math.ceil(profile.outside*1000)/10).toFixed(1)}%</strong> accuracy across all remaining mapped questions. Test that separately before cutting your list.</p>
            : <p>These replays need no points from outside your list.</p>}
          {profile.mock && <p>On units outside this list your fresh mock record averages {profile.mock.net.toFixed(2)} net marks per question across {profile.mock.weight.toFixed(1)} recency-weighted responses, including skips. This is descriptive only.</p>}
          <details><summary>Results by sitting</summary>
            {replay.map(f=><div className={styles.line} key={f.cycle+f.sitting}>
              <div><strong>{f.cycle}{f.sitting>1 && " re-exam"}</strong><p>{f.q} covered · {f.total-f.q} outside · {150-f.total} unmapped</p></div>
              <b>{f.marks.toFixed(2)} marks</b></div>)}
          </details>
          <details><summary>How low could the count go in hindsight?</summary>
            {lean.bound ? <p>With {accuracy}% covered accuracy and skips elsewhere, even a solver that sees all test papers needs {lean.bound} units for one fixed list spanning every subject. A rolling list can change between exams.</p> : <p>No fixed list met every sitting with skips elsewhere.</p>}
            {lean.fitted && <p>One {lean.fitted.length}-unit fit to all seven known papers leaves out {report.units.filter((_,i)=>!lean.fitted!.includes(i)).map(u=>u.name).join(" · ") || "nothing"}. This list has no unseen test.</p>}
          </details>
          <details><summary>Outside the {size}-unit study list</summary>
            {lean.order.slice(size).map(i=>line(report.units[i]))}
            {size===lean.order.length && <p>All units included.</p>}
          </details>
        </section>
      </> : coverage ? <>
        <div className={styles.hero}>
          <div><span>{coverage.feasible ? "Minimum under topic shifts" : "Full coverage falls short in past papers"}</span>
            <h3>{selected.length} units <b>{coverage.score.mean.toFixed(1)}</b><small>/ 150</small></h3>
            <p>You need {coverage.required} covered questions for a {goal} mean at {accuracy}% accuracy. The current list covers at least {coverage.floor} in the training papers.</p>
          </div>
          <div className={styles.context}><b>{coverage.folds.filter(f=>f.met).length} of {coverage.folds.length} cycle means reached {goal}+</b>
            <p>Under clustered errors the lowest 10% of modeled scores average {coverage.score.low.toFixed(1)}. Test your accuracy on an unfamiliar mock.</p>
          </div>
        </div>
        <section className="ef-surface p-5 space-y-3" aria-label="Coverage replay">
          <h2>How it held up on earlier exams</h2>
          <p className={styles.caution}>These are conditional means at {accuracy}% accuracy. The rule was designed after seeing past misses. Future results can differ.</p>
          {coverage.folds.map(f=><div key={f.cycle} className={styles.line}>
            <div><strong>{f.cycle} · {f.size} units</strong>
              <p>{f.counts.join(" / ")} covered questions{f.counts.length>1 && " across two sittings"}{!f.feasible && " · full list used"}</p>
            </div><b>{f.marks.toFixed(1)} marks</b>
          </div>)}
          <details><summary>Could I study fewer units?</summary>
            {coverage.compact ? <p>Looking back, {coverage.compact.length} was the smallest fixed list size that met the target mean on every held-out sitting using prior question counts and one unit per subject first. We chose this size after seeing results, so it has no independent test.</p> :
              <p>Even the full list missed the target mean on at least one held-out sitting.</p>}
            {coverage.compact && coverage.compact.length < selected.length &&
              <p>Lower priority in that retrospective comparison · {selected.filter(r=>!coverage.compact!.includes(report.units.indexOf(r))).map(r=>r.name).join(" · ")}</p>}
          </details>
        </section>
      </> : <>
      <div className={styles.hero}>
        <div><span>{plan.marks>=goal ? "Minimum for the target mean" : "Below target even at full coverage"}</span>
          <h3>{selected.length} units <b>{plan.marks.toFixed(1)}</b><small>/ 150</small></h3>
          <p>{plan.questions.toFixed(1)} expected questions · {pct(plan.chance)} modeled chance of {goal}+ at {accuracy}% accuracy.</p></div>
        <div className={styles.context}><b>{extra.length ? "Add "+extra.length+" units for more coverage" : "Target check"}</b>
          <p>{selected.length+extra.length} units · {plan.buffered.marks.toFixed(1)} mean marks · {pct(plan.buffered.chance)} modeled chance.
            {plan.buffered.chance<.8 && " Even the expanded plan falls below 80% modeled odds."}</p>
        </div>
      </div>
      <p className={styles.caution}>These targets are unofficial. At 90% assumed accuracy, the minimum plan reached its target in 0 of 5 historical cycle replays. Extra coverage reached it in 2 of 5 for each target. Treat modeled odds cautiously.</p>
      {risk && <section aria-label="Score stress test" className="ef-surface p-5 space-y-3">
        <h2>How sensitive is the {bufferedSize}-unit plan?</h2>
        <p>When mistakes cluster, the modeled chance of {goal}+ changes from {pct(plan.buffered.chance)} to <strong>{pct(risk.buffered.chance)}</strong>.
          The lowest 10% of simulated outcomes average {risk.buffered.low.toFixed(1)} marks.</p>
        <p>Applying your accuracy to the same units across all six past cycles gives a lowest cycle mean of {risk.floor.toFixed(1)}.</p>
        {risk.additions === null ? <p>Even all units only reach {risk.fullFloor.toFixed(1)} in the weakest historical mix. Check your accuracy on fresh mocks.</p>
          : additions.length ? <>
            <h3>Cover past gaps · {bufferedSize+additions.length} units</h3>
            <p>Keep the {bufferedSize} units and add the following to bring the lowest historical mean to {risk.extendedFloor.toFixed(1)}.
              Under clustered mistakes, the expanded plan has a {pct(risk.extended.chance)} modeled chance and averages {risk.extended.low.toFixed(1)} in the lowest 10%.</p>
            {additions.map(line)}
          </> : <p>This set already reaches the target mean in every historical mix.</p>}
        <details><summary>Assumptions and limits</summary>
          <p>A beta-binomial sensitivity test lets paper difficulty move accuracy across all covered questions together.
            The assumed pairwise correlation is {risk.rho} at non-extreme accuracy. This is an illustrative setting without personal calibration.
            Average marks lost below {goal}, counting zero for scores above target, are {risk.buffered.deficit.toFixed(1)}.</p>
          <p>The optimizer adds the fewest units to cover all past cycle means and breaks ties by forecast question count.
            These cycles informed selection. Their minimum is an in-sample check and cannot guarantee a future result.</p>
        </details>
      </section>}
      </>}
      <section className="ef-surface p-5 space-y-3" aria-label="Study checklist">
        <div className={styles.top}><h2>Study checklist</h2><strong aria-live="polite">{done} of {selected.length} reviewed</strong></div>
        <progress className="w-full h-2 accent-[var(--st-primary-color)]" value={done} max={selected.length} aria-label="Reviewed units"/>
        <p>{storageIssue ? "Browser storage unavailable. Changes last until you leave this page." : "Tick a unit after reviewing it. This checklist stays in this browser and does not affect forecasts."}</p>
        <div className={styles.controls}>
          <input type="search" value={filter} onChange={e=>setFilter(e.target.value)} className="ef-unit-search" placeholder="Find a subject or unit" aria-label="Filter study checklist"/>
          <button type="button" aria-pressed={remaining} onClick={()=>setRemaining(!remaining)}>Only remaining</button>
        </div>
        {!filtered.length && <p>{done===selected.length && remaining ? "You’ve reviewed every unit in this plan." : "No units match. Try a different search or show all units."}</p>}
      </section>
      <div className={styles.targets}>{groups.map(group=>{
        const rows=filtered.filter(r=>r.group===group);
        return <details key={group} className="ef-surface p-4">
          <summary>{group} · {rows.filter(r=>reviewed.includes(r.id)).length}/{rows.length} reviewed</summary>
          {rows.map(line)}
        </details>;
      })}</div>
      {!!filtered.length && <div className="ef-surface p-5">
        <h2>Study order across subjects</h2>
        {filtered.slice(0,5).map(line)}
        {filtered.length>5 && <details><summary className="mt-3">Show {filtered.length-5} more units</summary>{filtered.slice(5).map(line)}</details>}
      </div>}
      {!!extra.length && <div className="ef-surface p-5"><h2>Extra coverage</h2>{extra.map(line)}</div>}
      <details className="ef-surface p-5">
        <summary>Why these units?</summary>
        {lean ? <p>Start with the highest-yield unit in each subject. Then rank by historical question count relative to that subject’s average unit. Each cycle has equal weight. The two 70th sittings must both reach the target. Unmapped questions earn zero. Unit sizes differ, so fewer units may still require substantial work.</p> : coverage ? <>
          <p>We count every possible subset by size and question coverage. To stress-test an unreliable ranking, at least 90% of equally likely subsets of the chosen size must cover {coverage.required} questions on each training paper. This is a sizing rule, not a pass probability.</p>
          <p>The selected list must also cover every subject and meet the question threshold on each paper. We favor higher historical question counts, weighting each cycle equally. If no list qualifies we show every unit. Replay lists use only earlier cycles.</p>
          <p>Forecast marks use 1,024 simulated paper mixes. The lower tail assumes an illustrative 0.02 correlation between answers at non-extreme accuracy.</p>
        </> : <>
        <p>The list covers every subject with the fewest units reaching the target mean. At that size it maximizes the lowest estimated appearance probability ({pct(plan.floor)}), then maximizes expected marks. A unit counts once regardless of its breadth.</p>
        <p>Appearance means at least one question. Expected counts already include absences. Small probability differences are uncertain with six historical cycles. The model combines 1,024 paper mixes with independent correct answers and a one-third penalty. Extra units are added by question yield until modeled odds reach 80% or the syllabus runs out.</p>
        </>}
      </details>
    </>}
  </>;
}
