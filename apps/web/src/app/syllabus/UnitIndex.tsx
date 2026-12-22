import Link from "next/link";
import { useState } from "react";
import { ArrowDown, BookOpen, Check, ChevronDown, Download, Play, Search } from "lucide-react";
import { ForecastAudit, type ForecastData, type Prediction } from "./AppearanceForecast";
import { useReviewList } from "./useReviewList";
import styles from "./syllabus.module.css";

type Unit = Prediction & {
  unit_name:string; branch:string; counts:number[]; priority_score:number;
  priority_rank:number; subject_priority_rank:number; playable:number;
};
type Replay = {cycle:string; hits:number; questions:number};
export type Syllabus = Omit<ForecastData,"units"> & {
  units: Unit[];
  branches: {subject_id:string; branch_name:string; mean:number; rank:number}[];
  unit_citations:Record<string,string>;
  subject_coverage:Record<string,{pct?:number}>;
  appearance_validation: {unit:{priority_replay?:Replay[]}};
};
type Props = {initialSearch:string; data:Syllabus; busy:boolean; drill:(id:string, subject:string, level:"unit"|"subtopic")=>void};
type Sort = "priority"|"probability"|"mean";
const pct = (x:number) => (100*x).toFixed(1)+"%";
const notes = (name:string) => "/guide?mode=Notes&prompt="+encodeURIComponent("Reverse engineer PYQs for "+name);

function History({cycles,unit}:{cycles:string[];unit:Unit}) {
  const peak = Math.max(1,...unit.counts);
  return <div className={styles.history} aria-label="Past question counts">
    {cycles.map((cycle,i)=><div key={cycle}>
      <strong>{unit.counts[i]}</strong>
      <div><i style={{height:unit.counts[i]*100/peak+"%"}}/></div>
      <span>{cycle}</span>
    </div>)}
  </div>;
}

export function UnitIndex({data, busy, drill, initialSearch}: Props) {
  const {reviewed, storageIssue, toggleReviewed} = useReviewList();
  const [query,setQuery] = useState(initialSearch);
  const [scope,setScope] = useState("");
  const [sort,setSort] = useState<Sort>("priority");
  const [remaining,setRemaining] = useState(false);
  const [open,setOpen] = useState("");
  const names = new Map(data.subjects.map(s=>[s.subject_id,s.subject_name]));
  const words = query.toLowerCase().trim().split(/\s+/);
  const topics = new Map<string,Prediction[]>();
  for(const t of data.subtopics) {
    const list = topics.get(t.unit_id) ?? [];
    list.push(t);
    topics.set(t.unit_id,list);
  }
  const all = data.units;
  const scoped = all.filter(u=>!scope || u.subject_id===scope);
  const complete = scoped.filter(u=>reviewed.includes(u.unit_id)).length;
  const sorted = [...scoped].sort((a,b)=>
    (sort==="priority" ? 0 : b[sort]-a[sort]) || a.priority_rank-b.priority_rank);
  const shown = sorted.filter(u=>{
    if (remaining && reviewed.includes(u.unit_id)) return false;
    const text = [u.unit_name, u.branch, names.get(u.subject_id), ...(topics.get(u.unit_id) || []).map(t=>t.subtopic_name)].join(" ").toLowerCase();
    return words.every(word=>text.includes(word));
  });
  const next = shown.find(u=>!reviewed.includes(u.unit_id));
  const selectedSubject = data.subjects.find(s=>s.subject_id===scope);
  const replay = data.appearance_validation.unit.priority_replay ?? [];
  const best = Math.max(...all.map(u=>u.priority_score),1);
  const reset=()=>{setScope("");setQuery("");setRemaining(false);setSort("priority");setOpen("");};
  function download() {
    const rows = [["Overall rank","Subject rank","Subject","Unit","Priority points","Appearance probability","Historical questions per cycle","Reviewed"],
      ...shown.map(u=>[u.priority_rank,u.subject_priority_rank,names.get(u.subject_id),u.unit_name,u.priority_score.toFixed(3),pct(u.probability),u.mean.toFixed(2),reviewed.includes(u.unit_id)?"Yes":"No"])];
    const csv=rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",")).join("\r\n");
    const url=URL.createObjectURL(new Blob(["\uFEFF",csv],{type:"text/csv;charset=utf-8"}));
    const anchor=document.createElement("a");
    anchor.download="ExamForge-72nd-units.csv";anchor.href=url;anchor.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  function actions(u:Unit) {
    return <div className={styles.actions}>
      <Link href={notes(u.unit_name)}><BookOpen size={16}/>PYQ notes</Link>
      <button disabled={busy || !u.playable} onClick={()=>drill(u.unit_id,u.subject_id,"unit")}>
        <Play size={14}/>{u.playable ? "Practise" : "No questions"}
      </button>
    </div>;
  }
  return <div className={styles.index}>
    <div className={styles.filters}>
      <label><Search size={17}/><input type="search" placeholder="Find a unit or subtopic" aria-label="Search syllabus units" value={query} onChange={e=>setQuery(e.target.value)}/></label>
      <select aria-label="Filter units by subject" value={scope} onChange={e=>setScope(e.target.value)}>
        <option value="">All subjects</option>
        {data.subjects.map(s=><option key={s.subject_id} value={s.subject_id}>{s.subject_name}</option>)}
      </select>
      <select aria-label="Order units by" value={sort} onChange={e=>setSort(e.target.value as Sort)}>
        <option value="priority">Priority ↓</option>
        <option value="probability">Appearance ↓</option>
        <option value="mean">Questions ↓</option>
      </select>
      <button aria-pressed={remaining} onClick={()=>setRemaining(v=>!v)}><Check size={16}/>Remaining</button>
    </div>
    {next && <section className={styles.spotlight} aria-label="Next unreviewed unit">
      <div>
        <div className={styles.eyebrow}>Up next <span/> {names.get(next.subject_id)}</div>
        <h2>{next.unit_name}</h2>
        {actions(next)}
      </div>
      <div className={styles.profile}>
        <span>Questions by cycle</span>
        <History cycles={data.cycles} unit={next}/>
      </div>
    </section>}
    <div className={styles.listTitle}>
      <div><h2>{selectedSubject?.subject_name || "All subjects"}</h2>
        <p role="status">{shown.length===scoped.length ? shown.length : shown.length+" of "+scoped.length} units · {complete} reviewed
          {scope && data.subject_coverage[scope]?.pct!=null && " · "+Math.round(data.subject_coverage[scope].pct!)+"% of bank seen"}</p>
      </div>
      <button onClick={download} disabled={!shown.length}><Download size={15}/>Export CSV</button>
    </div>
    {sort!=="priority" && <p className={styles.help}>Rank numbers show the original priority order {scope ? "within this subject" : "across all subjects"}.</p>}
    {storageIssue && <p role="alert">Review ticks will only last until you leave this page. Browser storage is unavailable.</p>}
    {scope && <div className={styles.branches}>
      {data.branches.filter(b=>b.subject_id===scope).map(b=><button key={b.branch_name} aria-pressed={query===b.branch_name}
        onClick={()=>setQuery(query===b.branch_name?"":b.branch_name)}>{b.branch_name} · {b.mean.toFixed(1)} Q</button>)}
    </div>}
    <details className={styles.explainer}>
      <summary>How priority is calculated</summary>
      <p>Appearance is the estimated chance of at least one question in the 72nd prelims. Priority adds that probability to the average number of questions per cycle, including zeroes. For example, 4 questions per cycle and an 80% chance give 4.80 priority points. These points guide study order and do not predict your marks.</p>
      <p>We use {data.usable.toLocaleString()} classified questions over {data.cycles.length} cycles. Each 70th sitting gets half weight. We break ties by appearance chance, then unit ID. The estimated chances are close together, so question counts drive most of the order. Treat small differences as ties. Current affairs estimates apply to broad themes.</p>
      {replay.length>0 && <p>Across {replay.length} forward replays, the top {data.appearance_validation.unit.budget} units covered {(replay.reduce((a,f)=>a+f.questions,0)/replay.length).toFixed(1)} questions per cycle on average. Only earlier papers informed each ranking.</p>}
      <p>Tick units as you review them. Checks are saved in this browser and shared with Score plan. They never change rank.</p>
    </details>
    {shown.length===0 ? <div className={styles.empty}>
      <h3>{remaining && complete===scoped.length ? "All units in this scope reviewed" : "No units match these filters"}</h3>
      <button className="ef-btn-secondary" onClick={reset}>Show all units</button>
    </div> : <div className={styles.list}>
      <div className={styles.columnHead}>
        <span>Rank</span><span>Unit · select for details</span>
        {(["priority","probability","mean"] as Sort[]).map((key,i)=>
          <button key={key} aria-pressed={sort===key} onClick={()=>setSort(key)}>{["Priority","Appearance","Q / cycle"][i]}{sort===key && <ArrowDown size={14}/>}</button>)}
        <span>Done</span>
      </div>
      {shown.map(u=>{
        const id=u.unit_id;
        const expanded=open===id;
        const done=reviewed.includes(id);
        const children=[...(topics.get(id) || [])].sort((a,b)=>b.probability-a.probability || b.mean-a.mean);
        return <article className={styles.item} key={id} data-open={expanded}>
          <div className={styles.unit}>
            <button className={styles.unitButton} aria-expanded={expanded} aria-controls={expanded ? "unit-"+id : undefined} onClick={()=>setOpen(expanded?"":id)}>
              <span className={styles.rank}>#{scope ? u.subject_priority_rank : u.priority_rank}</span>
              <span className={styles.name}><small>{scope ? u.branch || names.get(u.subject_id) : names.get(u.subject_id)}</small>
                <strong>{u.unit_name} <ChevronDown size={15}/></strong></span>
              <span className={styles.stats}>
              <span className={styles.points}>{u.priority_score.toFixed(2)}<em> priority</em><i><b style={{width:(100*u.priority_score/best)+"%"}}/></i></span>
              <span>{pct(u.probability)}<em> chance</em></span>
              <span>{u.mean.toFixed(1)}<em> Q/cycle</em></span>
              </span>
            </button>
            <label className={styles.tick}><input type="checkbox" aria-label={"Reviewed "+u.unit_name} checked={done} onChange={()=>toggleReviewed(id)}/></label>
          </div>
          {next===u && !expanded && <div className={styles.quick}>{actions(u)}</div>}
          {expanded && <div className={styles.detail} id={"unit-"+id}>
            <div>
              <h3>#{u.priority_rank} overall · #{u.subject_priority_rank} in {names.get(u.subject_id)}</h3>
              <p>{u.mean.toFixed(2)} questions per cycle on average. Leaving one cycle out at a time gives an appearance estimate of {pct(u.omit_low)}–{pct(u.omit_high)}.</p>
              <History cycles={data.cycles} unit={u}/>
              {data.unit_citations[id] && <p><b>Booklet</b> · {data.unit_citations[id]}</p>}
              {actions(u)}
            </div>
            <div>
              <h3>{u.subject_id==="CURRENT_AFFAIRS" ? "Themes to follow" : "Subtopics by appearance"}</h3>
              {children.map(t=><Link className={styles.child} href={notes(t.subtopic_name!)} key={t.subtopic_id}>
                <span>{t.subtopic_name}</span>
                {u.subject_id!=="CURRENT_AFFAIRS" && <b>{pct(t.probability)}</b>}<BookOpen size={15}/>
              </Link>)}
              <p>Select a topic for Study Tutor notes.</p>
            </div>
          </div>}
        </article>;
      })}
    </div>}
    <ForecastAudit data={data} level="unit"/>
  </div>;
}
