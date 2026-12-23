"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ArrowRight, ChevronLeft, ChevronRight, History } from "lucide-react";
import { api } from "@/lib/api";

type RecordRow = {id:string; subject:string; date:string; day:number; mode:string; total:number; correct:number; wrong:number; focus:[string,number][]};
type Day = {day:number; date:string; slots:[string,string][]; recall:string};
type Plan = {days:Day[]; today:number; records:RecordRow[]};
type Mistake = {id:string;subject:string;topic:string;stem:string;selected:string;correct:string;explanation:string;tag:string};
type Props = {initialDay?:number;busy:boolean; start:(payload:Parameters<typeof api.startSession>[0])=>void};
const cycle = (d:number) => !d ? 0 : d<=13 ? 1 : d<=20 ? 2 : 3;
const title = (s:string) => s==="SCIENCE" ? "General Science" : s.toLowerCase().replaceAll("_"," ").replace(/\b\w/g,c=>c.toUpperCase());
const subject = (s:string) => s.startsWith("General Science") ? "SCIENCE" : s.split(" (")[0].toUpperCase().replaceAll(" ","_");
const phases = ["", "Foundation", "Consolidation", "Rapid recall"];
const dateTime = new Intl.DateTimeFormat("en-IN",{dateStyle:"medium",timeStyle:"short",timeZone:"Asia/Kolkata"});

function useData<T>(path:string) {
  const [data,setData]=useState<T>();
  const [failed,setFailed]=useState(false);
  const [version,retry]=useState(0);
  useEffect(()=>{
    const controller=new AbortController();
    fetch("/api/v1/practice/"+path,{cache:"no-store",signal:controller.signal}).then(r=>{
      if(!r.ok) throw Error();
      return r.json();
    }).then(d=>{if(!controller.signal.aborted) setData(d);})
      .catch(()=>{if(!controller.signal.aborted) setFailed(true);});
    return ()=>controller.abort();
  },[path,version]);
  return {data,placeholder:failed ? <button className="ef-btn-secondary" onClick={()=>{setFailed(false);retry(v=>v+1);}}>Couldn’t load tests · Retry</button> : <p role="status">Loading tests…</p>};
}

function priorities(rows:RecordRow[]) {
  const scores=new Map<string,number>();
  rows.forEach(row=>row.focus.forEach(([key,n])=>scores.set(key,(scores.get(key)||0)+n)));
  return [...scores].sort((a,b)=>b[1]-a[1]).slice(0,3).map(([name,n])=>name+" ("+n+")").join(" · ");
}

export function Routine({busy,start,initialDay}:Props) {
  const {data,placeholder}=useData<Plan>("plan");
  const [choice,choose]=useState<number | undefined>(initialDay);
  const [count,setCount]=useState(25);
  if (!data) return <section className="ef-surface p-5">{placeholder}</section>;
  const current=Math.min(24,Math.max(1,data.today));
  const n=choice??current;
  const day=data.days[n-1];
  const rev=cycle(n);
  const results=data.records.filter(r=>r.day===n);
  const last=results.filter((r,i)=>results.findIndex(t=>t.subject===r.subject)===i);
  const focus=priorities(last);
  return <section className="routine ef-surface" aria-label="24-day revision plan">
    <div className="routine-head">
      <div><small>72nd BPSC · 23 Dec 2026 – 15 Jan 2027</small>
        <h2>Revision {rev} · {phases[rev]}</h2></div>
      <Link href="/ledger"><History size={16}/> Test ledger</Link>
    </div>
    <div className="routine-controls">
      <button aria-label="Previous day" disabled={n===1} onClick={()=>choose(n-1)}><ChevronLeft size={17}/></button>
      <select aria-label="Plan day" value={n} onChange={e=>choose(+e.target.value)}>
        {data.days.map(d=><option key={d.day} value={d.day}>{d.date} · R{cycle(d.day)}</option>)}
      </select>
      <button aria-label="Next day" disabled={n===24} onClick={()=>choose(n+1)}><ChevronRight size={17}/></button>

      <span className="routine-break"/>
      {n!==current && <button onClick={()=>choose(current)}>{data.today===current?"Today":"Reset"}</button>}
      <select aria-label="Questions per subject" value={count} onChange={e=>setCount(+e.target.value)}>
        {[20,25,30].map(v=><option key={v} value={v}>{v} per test</option>)}
      </select>
    </div>
    <div className="routine-track">{data.days.map(d=><button key={d.day} aria-label={"Day "+d.day} aria-pressed={n===d.day} onClick={()=>choose(d.day)}
      data-rev={cycle(d.day)} title={d.date}>{d.day}</button>)}</div>
    <p>{data.today<1 && n===1 ? "Plan starts 23 Dec · Preview · " : data.today>24 ? "Plan ended · Replay · " : ""}
      {day.recall} · 1 h &nbsp; / &nbsp; {last.length} of {day.slots.length} tests complete</p>
    {rev===2 && <aside>Revision 2 prioritizes missed questions from your first pass. Recheck the topics below before each test.</aside>}
    <div className="routine-slots">{day.slots.map(([name,themes],i)=>{
      const sid=subject(name);
      const result=last.find(r=>r.subject===sid);
      const prior=data.records.filter(r=>r.subject===sid && r.day>0 && cycle(r.day)<rev);
      const gaps=priorities(prior);
      const timed=day.recall==="Test" || (sid==="MENTAL_ABILITY" && [16,22].includes(n));
      return <article key={name}>
        <small>{i===0?"1.5 h":i===4?"Recall block":"2.5 h"} study · {timed?(day.recall==="Test"?15:count*.8)+" min timed":"Untimed"}{result?" · "+result.correct+"/"+result.total+" correct":""}</small>
        <h3>{name}</h3><p>{themes}</p>
        {gaps && <aside>Earlier misses · {gaps}</aside>}
        {result && <Link href={"/ledger#"+result.id}>Review {result.total-result.correct} missed or skipped</Link>}
        <button className="ef-btn-secondary" disabled={busy} onClick={()=>start({plan_day:n,plan_slot:i,count})}>
          {result?"Retake":"Start"} {name.split(" (")[0]} <ArrowRight size={15}/></button>
      </article>;
    })}</div>
    {last.length>0 && <aside><strong>{last.length===day.slots.length?"Day summary":"Focus so far"}</strong> · {focus ? "Review missed and omitted questions in "+focus : "All answered correctly. Revisit low-confidence answers."}</aside>}
    <p>Each subject is graded separately. Topic matches come first, then wider subject review. Current Affairs uses the available dated source records and theme background questions and may repeat across days.</p>
  </section>;
}

function Details({record}:{record:RecordRow}) {
  const {data,placeholder}=useData<Mistake[]>("ledger/"+encodeURIComponent(record.id));
  if(!data) return placeholder;
  return <>{data.filter(m=>m.subject===record.subject).map(m=><article key={m.id}>
    <small>{m.topic} {m.tag && m.tag!=="NONE" ? " · "+title(m.tag):""}</small>
    <h3>{m.stem}</h3><p>Your answer · {m.selected}</p><b>Correct · {m.correct}</b>
    {m.explanation && <p>{m.explanation}</p>}
    <Link href={"/practice?drill="+encodeURIComponent(m.id)}>Retry this question →</Link>
  </article>)}</>;
}

function Test({record:r}:{record:RecordRow}) {
  const [open,setOpen]=useState(false);
  useEffect(()=>{
    if(location.hash==="#"+r.id) {
      document.getElementById(r.id+"-"+r.subject)?.scrollIntoView({block:"center"});
      queueMicrotask(()=>setOpen(true));
    }
  },[r.id,r.subject]);
  return <details id={r.id+"-"+r.subject} open={open} onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary>
      <small>{dateTime.format(new Date(r.date))} IST · {r.day?"Revision "+cycle(r.day)+" · Day "+r.day:title(r.mode)}</small>
      <h3>{title(r.subject)} · {r.correct}/{r.total} correct</h3>
      <p>{r.wrong} wrong · {r.total-r.correct-r.wrong} omitted</p>
      <b>{r.focus.length?"Review "+priorities([r]):"All correct"}</b>
    </summary>
    {open && r.focus.length>0 && <Details record={r}/>}
  </details>;
}

export function Ledger(){
  const {data,placeholder}=useData<Plan>("plan");
  const [filter,setFilter]=useState("");
  const [pass,setPass]=useState("");
  const [oldest,setOldest]=useState(false);
  if(!data) return placeholder;
  const rows=data.records.filter(r=>(!filter||r.subject===filter)&&(!pass||cycle(r.day)===+pass));
  if(oldest) rows.reverse();
  return <section className="routine ledger ef-surface">
    <div className="routine-head"><h1>Test ledger</h1><Link href="/practice">Practice →</Link></div>
    <p>Open any test to compare your answers with the key. Mixed tests appear once per subject.</p>
    <div className="routine-controls">
      <select aria-label="Ledger subject" value={filter} onChange={e=>setFilter(e.target.value)}>
        <option value="">All subjects</option>{[...new Set(data.records.map(r=>r.subject))].sort().map(s=><option key={s} value={s}>{title(s)}</option>)}
      </select>
      <select aria-label="Revision cycle" value={pass} onChange={e=>setPass(e.target.value)}>
        <option value="">All tests</option>{[1,2,3].map(v=><option key={v} value={v}>Revision {v}</option>)}<option value="0">Other practice</option>
      </select>
      <button onClick={()=>setOldest(!oldest)}>{oldest?"Oldest first ↑":"Newest first ↓"}</button>
    </div>
    {!rows.length && <p>No completed tests for this selection.</p>}
    {rows.map(r=><Test key={r.id+r.subject} record={r}/>)}
  </section>;
}
