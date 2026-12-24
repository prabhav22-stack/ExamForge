"use client";

import {toast} from "sonner";
import {useAutoAnimate} from "@formkit/auto-animate/react";
import {useVirtualizer} from "@tanstack/react-virtual";
import type {PracticeSession} from "@/lib/types";
import dynamic from "next/dynamic";
import { QuestionText } from "./QuestionText";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { ArrowRight, ChevronLeft, ChevronRight, History, CalendarDays, Landmark, Atom, Newspaper, MapPin, Scale, Brain, ChartNoAxesCombined, Globe2, BookOpen, ChevronDown, ArrowUpRight, Clock3, Check, Search } from "lucide-react";
import { api } from "@/lib/api";

type RecordRow = {id:string; subject:string; date:string; day:number; mode:string; total:number; correct:number; wrong:number; focus:[string,number][]};
type Day = {day:number; date:string; slots:[string,string][]; recall:string};
type SavedTest = {id:string;mode:string;subject:string;current:number;total:number;answered:number;saved:number|null;elapsed:number;limit:number};
type Plan = {drafts?:SavedTest[];themes:Record<string,{name:string;subject:string;dates:number[]}>;study:Record<number,string[]>;days:Day[]; today:number; records:RecordRow[]};
type Mistake = {id:string;subject:string;topic:string;stem:string;selected:string;correct:string;explanation:string;tag:string};
type Props = {paused?:boolean;initialDay?:number;busy:boolean; start:(payload:Parameters<typeof api.startSession>[0])=>void};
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

const icons = {HISTORY: Landmark, SCIENCE: Atom, CURRENT_AFFAIRS: Newspaper, BIHAR_SPECIAL: MapPin,
  POLITY: Scale, MENTAL_ABILITY: Brain, ECONOMY: ChartNoAxesCombined, GEOGRAPHY: Globe2};

function Topics({text}:{text:string}){
  return <ul className="goal-topics">{text.split(/;\s*/).map((t,i)=>{
    const number=t.match(/^([\d–, ]+)[.:]\s+/);
    return <li key={i}>{number && <b>{number[1]}</b>}{t.slice(number?.[0].length || 0)}</li>;
  })}</ul>;
}

function Contours(){
  return <svg aria-hidden="true" viewBox="0 0 480 156" preserveAspectRatio="none" className="contours">
    {Array.from({length:24},(_,i)=><path key={i} fill="none" stroke="currentColor"
      d={"M0 "+(180+i*5)+" C170 "+(104-i*6)+" 199 "+(257-i*6)+" 340 "+(63-i*4)+" S495 "+(140-i*6)+" 530 "+(43-i*4)}/>)}
  </svg>;
}

function tally(data:Plan,d:Day){
  return (data.study[d.day]||[]).length;
}

function ThemeTracker({data,query}:{data:Plan;query:string}) {
  const rows=Object.entries(data.themes).filter(([id,item])=>
    [id,title(item.subject),item.name,...item.dates.map(n=>data.days[n-1].date)].join(" ").toLowerCase().includes(query.trim().toLowerCase()));
  return <div className="theme-tracker">
    <p>{rows.length} of 105 themes · Checkmarks follow your daily study checklist. Select a date to open practice.</p>
    <div className="tracker-row"><strong>Theme</strong>{[1,2,3].map(rev=><strong key={rev}>Rev {rev}</strong>)}</div>
    {rows.map(([id,item])=><div key={id} className="tracker-row">
      <div><small>{id} · {title(item.subject)}</small>{item.name}</div>
      {[1,2,3].map(rev=><div key={rev}>{item.dates.filter(n=>cycle(n)===rev).map(n=>{
        const checked=data.study[n]?.includes(item.subject);
        return <Link key={n} data-done={checked} href={"/practice?day="+n} title={"Day "+n+" · "+item.name}>
          {checked && <Check size={13} aria-label="Studied"/>}{data.days[n-1].date.slice(0,6)}
        </Link>;
      })}</div>)}
    </div>)}
  </div>;
}

async function calendar(days:Day[]){
  try{
    const {createEvents}=await import("ics");
    const {error,value}=createEvents(days.map(d=>{
      const date=new Date(Date.UTC(2026,11,22+d.day));
      return {
        uid:"examforge-72-day-"+d.day+"@ps-examforge.vercel.app",
        title:"Day "+d.day+" · "+d.slots.map(([name])=>name.split(" (")[0]).join(" / "),
        description:d.slots.map(([name,text],i)=>name+" · "+timeBlock(i)+"\n"+text).join("\n\n")+"\n\n"+d.recall,
        start:[date.getUTCFullYear(),date.getUTCMonth()+1,date.getUTCDate()] as [number,number,number],
        duration:{days:1},busyStatus:"FREE" as const,
        alarms:[{action:"display" as const,description:"Tomorrow · "+d.date,trigger:{hours:4,before:true}}]
      };
    }));
    if(error||!value) throw error;
    const a=document.createElement("a");
    a.download="ExamForge-24-days.ics";
    a.href=URL.createObjectURL(new Blob([value],{type:"text/calendar"}));
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    toast.success("24 study days exported");
  }catch{toast.error("Calendar export failed. Please try again.")}
}

export function Roadmap(){
  const {data,placeholder}=useData<Plan>("plan");
  const [query,search]=useState("");
  const [tracking,setTracking]=useState(false);
  const [phase,setPhase]=useState(0);
  if(!data) return placeholder;
  const done=data.days.filter(d=>tally(data,d)===d.slots.length).length;
  const rows=data.days.filter(d=>(!phase||cycle(d.day)===phase) &&
    [d.date,d.recall,...d.slots.flat()].join(" ").toLowerCase().includes(query.trim().toLowerCase()));
  return <section className="agenda atlas">
    <header className="atlas-cover"><Contours/><small>72nd BPSC Prelims · 2027</small>
      <h1>24-day revision plan</h1>
      <p>23 Dec – 15 Jan · 10 hours a day · {done}/24 days studied</p>
      <button className="calendar-action" onClick={()=>calendar(data.days)}>Export calendar · 24 days</button>
      <div className="atlas-meter">{data.days.map(d=><span key={d.day} title={d.date}
        style={{backgroundSize:100*tally(data,d)/d.slots.length+"% 100%"}}/>)}</div>
    </header>
    <div className="atlas-switch">
      <button aria-pressed={!tracking} onClick={()=>setTracking(false)}>Schedule</button>
      <button aria-pressed={tracking} onClick={()=>setTracking(true)}>105 themes</button>
    </div>
    <div className="atlas-tools">
      {!tracking && <div>{["All days",...phases.slice(1)].map((p,i)=><button key={p} aria-pressed={phase===i} onClick={()=>setPhase(i)}>{p}</button>)}</div>}
      <label><Search size={16}/><input type="search" placeholder="Find a subject, topic or date" aria-label="Search plan" value={query} onChange={e=>search(e.target.value)}/></label>
    </div>
    {tracking?<ThemeTracker data={data} query={query}/>:<>

    {!rows.length && <p>No days match this search. <button onClick={()=>{search("");setPhase(0);}}>Clear filters</button></p>}
    {[1,2,3].map(rev=>{
      const days=rows.filter(d=>cycle(d.day)===rev);
      return !!days.length && <div key={rev} className="atlas-phase">
        <h2><small>Revision {rev}</small> {phases[rev]}</h2>
        {days.map(d=><details key={d.day} open={!!query.trim() || d.day===Math.max(1,Math.min(data.today,24))}>
          <summary><span>Day {d.day}<small>{d.date.split(" •")[0]}</small></span>
            <span>{d.slots.map(s=>s[0].split(" (")[0]).join(" · ")}<small>{d.recall} · 1 h</small></span>
            <strong>{tally(data,d)}/{d.slots.length}</strong><ChevronRight size={18}/></summary>
          {d.slots.map(([name,text],i)=><div key={name}><h3>{data.study[d.day]?.includes(subject(name)) && <Check size={16}/>}{name}
            <small>{timeBlock(i)}</small></h3><Topics text={text}/></div>)}
          <Link href={"/practice?day="+d.day} className="launch-goal">Open day {d.day} <ArrowRight size={16}/></Link>
        </details>)}
      </div>;
    })}</>}
  </section>;
}

const timeBlock=(i:number)=>i===4?"Recall block":i===2?"1 h 30 min":"2 h 30 min";

export function Routine({busy,start,initialDay,paused}:Props) {
  const [progress]=useAutoAnimate<HTMLDivElement>({duration:180});
  const {data,placeholder}=useData<Plan>("plan");
  const [choice,choose]=useState<number | undefined>(initialDay);
  const [count,setCount]=useState(25);
  const [changes,update]=useState<Record<number,string[]>>({});
  const [pending,setPending]=useState(false);
  const [failed,setFailed]=useState(false);
  const saves=useRef(Promise.resolve());
  const confirmed=useRef<Record<number,string[]>>({});
  if (!data) return <section className="ef-surface p-5">{placeholder}</section>;
  const current=Math.min(24,Math.max(1,data.today));
  const n=choice && data.days[choice-1]?choice:current;
  const day=data.days[n-1];
  const rev=cycle(n);
  const results=data.records.filter(r=>r.day===n);
  const last=results.filter((r,i)=>results.findIndex(t=>t.subject===r.subject)===i);
  const focus=priorities(last);
  const done=changes[n]??data.study[n]??[];
  const all=day.slots.map(([name])=>subject(name));
  const remaining=all.reduce((sum,id,i)=>sum+(done.includes(id)?0:[150,150,90,150,60][i]),0);
  const complete=done.length===all.length;
  const first=Math.max(0,Math.min(17,n-4));
  const [date,month,weekday]=day.date.split(" ");

  function save(next:string[]){
    const original=data?.study[n]??[];
    update(old=>({...old,[n]:next}));
    setPending(true);
    setFailed(false);
    const request=saves.current.then(async()=>{
      const res=await fetch("/api/v1/practice/plan/"+n+"/study",{method:"POST",keepalive:true,
        headers:{"Content-Type":"application/json"},body:JSON.stringify({done:next})});
      if(!res.ok) throw Error();
      confirmed.current[n]=next;
    }).catch(()=>{
      update(old=>old[n]===next?{...old,[n]:confirmed.current[n]??original}:old);
      setFailed(true);
    }).finally(()=>{if(saves.current===request)setPending(false);});
    saves.current=request;
  }

  return <section className="agenda ef-surface" aria-label="24-day revision plan">
    <header className="agenda-cover">
      <Contours/>
      <div className="cover-title">
        <div><small>Day {n} of 24　 /　 Revision {rev} · {phases[rev]}</small>
          <h2><label>{n===data.today?"Today":weekday}, {date} {month}<ChevronDown size={19}/>
            <select aria-label="Plan day" value={n} onChange={e=>choose(+e.target.value)}>
              {data.days.map(d=><option key={d.day} value={d.day}>{d.date} · R{cycle(d.day)}</option>)}
            </select></label></h2>
        </div>
        <Link href="/plan"><CalendarDays size={16}/>24-day plan <ArrowUpRight size={15}/></Link>
      </div>
      <div className="week-line">
        <button aria-label="Previous day" disabled={n===1} onClick={()=>choose(n-1)}><ChevronLeft size={18}/></button>
        {data.days.slice(first,first+7).map(d=>{
          const [num,mon,wd]=d.date.split(" ");
          const finished=(changes[d.day]??data.study[d.day]??[]).length===d.slots.length;
          return <button key={d.day} title={d.date} aria-pressed={n===d.day}
            aria-current={d.day===data.today?"date":undefined} onClick={()=>choose(d.day)}>
            {wd} <b>{num}<span> {mon}</span></b><span className="sr-only">Day {d.day}</span>{finished&&<Check size={13}/>}</button>;
        })}
        <button aria-label="Next day" disabled={n===24} onClick={()=>choose(n+1)}><ChevronRight size={18}/></button>
      </div>
    </header>
    <div className="goal-head">
      <div ref={progress}><b>{done.length} of {all.length} studied</b>
        <span key={remaining} role="status">{remaining?Math.floor(remaining/60)+" h "+remaining%60+" min study left":"Study complete"}</span><span>{last.length}/{all.length} tests complete</span>
        {n!==current && <button onClick={()=>choose(current)}>{data.today===current?"Today":"Reset"}</button>}
      </div>
      <div><label><input type="checkbox" checked={complete}
        ref={el=>{if(el)el.indeterminate=!!done.length&&!complete;}}
        onChange={()=>save(complete?[]:all)}/>{complete?"Clear all":"Select all"}</label>
        <select aria-label="Questions per subject" value={count} onChange={e=>setCount(+e.target.value)}>
          {[20,25,30].map(v=><option key={v} value={v}>{v} per test</option>)}
        </select></div>
    </div>
    <div className="goal-meter">{all.map(id=><i key={id} data-active={done.includes(id)}/>)}</div>
    <span role="status" className="sr-only">{pending?"Saving study progress":"Study progress saved"}</span>
    {failed && <aside role="alert">Couldn’t save study progress. Please check the boxes again.</aside>}
    {data.today<1 && <aside>Preview · The plan starts on 23 December 2026.</aside>}
    {data.today>24 && <aside>The plan ended on 15 January 2027. Select a day to revisit it.</aside>}
    {(paused||!!data.drafts?.length) && <aside>Keep studying in any order. <Link href="/ledger">View saved tests →</Link></aside>}
    {rev===2 && <aside>Revision 2 prioritizes wrong answers from your first pass within each scheduled topic.</aside>}
    {day.slots.map(([name,themes],i)=>{
      const sid=subject(name);
      const result=last.find(r=>r.subject===sid);
      const prior=data.records.filter(r=>r.subject===sid && r.day>0 && cycle(r.day)<rev);
      const gaps=priorities(prior);
      const timed=day.recall==="Test" || (sid==="MENTAL_ABILITY" && [16,22].includes(n));
      const Icon=icons[sid as keyof typeof icons]||BookOpen;
      const checked=done.includes(sid);
      return <article key={name} className="goal" data-done={checked}>
        <label className="goal-check">
          <input id={"study-"+sid} type="checkbox" checked={checked} aria-label={name+" studied"}
            onChange={()=>save(checked?done.filter(s=>s!==sid):[...done,sid])}/>
          <span><Icon size={20}/></span>
        </label>
        <div><h3><label htmlFor={"study-"+sid}>{name}</label></h3>
          <Topics text={themes}/>
          {gaps && <p>Earlier misses · {gaps}</p>}
          {result && <Link href={"/ledger#"+result.id}>{result.correct}/{result.total} correct · Review {result.total-result.correct} missed or skipped</Link>}
        </div>
        <div className="goal-time"><b>{timeBlock(i)}</b><span>{timed?(day.recall==="Test"?15:count*.8)+" min timed":"Untimed"}</span></div>
        <button className="launch-goal" aria-label={(result?"Retake ":"Start ")+name.split(" (")[0]+" test"} disabled={busy} onClick={()=>start({plan_day:n,plan_slot:i,count})}>
          {result?"Retake":"Start"} <span className="sr-only">{name.split(" (")[0]} test</span> <ArrowRight size={15}/></button>
      </article>;
    })}
    <footer><span><Clock3 size={16}/>{day.recall} · 1 h</span>
      <Link href="/ledger"><History size={16}/> Test ledger</Link></footer>
    {last.length>0 && <aside><strong>{last.length===day.slots.length?"Day summary":"Focus so far"}</strong> · {focus ? "Review missed and omitted questions in "+focus : "All answered correctly. Revisit low-confidence answers."}</aside>}
  </section>;
}
function Details({record}:{record:RecordRow}) {
  const {data,placeholder}=useData<Mistake[]>("ledger/"+encodeURIComponent(record.id));
  if(!data) return placeholder;
  return <>{data.filter(m=>m.subject===record.subject).map(m=><article key={m.id}>
    <small>{m.topic} {m.tag && m.tag!=="NONE" ? " · "+title(m.tag):""}</small>
    <QuestionText text={m.stem}/><p>Your answer · {m.selected}</p><b>Correct · {m.correct}</b>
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

function Heatmap({records}:{records:RecordRow[]}){
  const totals=new Map<string,number[]>();
  for(const row of records){
    if(!row.day)continue;
    for(const [topic,count] of row.focus){
      const name=title(row.subject)+" · "+topic;
      const counts=totals.get(name)??[0,0,0];
      counts[cycle(row.day)-1]+=count;
      totals.set(name,counts);
    }
  }
  const weight=(a:number[])=>a.filter(Boolean).length*10000+a.reduce((x,y)=>x+y,0);
  const sorted=[...totals].sort((a,b)=>weight(b[1])-weight(a[1]));
  if(!sorted.length)return null;
  return <section className="miss-map" aria-label="Mistake heatmap">
    <h2>Mistake heatmap</h2>
    <p>Recurring topics first · Wrong and skipped answers in each test’s top four focus areas across all cycles.</p>
    <table><thead><tr><th>Focus area</th><th>R1</th><th>R2</th><th>R3</th></tr></thead>
    <tbody>{sorted.slice(0,8).map(([name,counts])=><tr key={name}><th scope="row">{name}</th>
      {counts.map((n,i)=><td key={i} data-level={Math.min(n,3)}>{n||"–"}</td>)}</tr>)}</tbody></table>
  </section>
}

function LongLedger({rows}:{rows:RecordRow[]}){
  const ref=useRef<HTMLDivElement>(null);
  // This component uses TanStack's live measurement callbacks without memoization.
  // eslint-disable-next-line react-hooks/incompatible-library
  const list=useVirtualizer({count:rows.length,getScrollElement:()=>ref.current,estimateSize:()=>124,overscan:5,
    getItemKey:i=>rows[i].id+rows[i].subject});
  return <div ref={ref} style={{height:"65vh",overflow:"auto"}} aria-label="Test results" role="region" tabIndex={0}>
    <div style={{height:list.getTotalSize(),position:"relative"}}>
    {list.getVirtualItems().map(item=><div key={item.key} ref={list.measureElement} data-index={item.index}
      style={{position:"absolute",top:0,width:"100%",transform:"translateY("+item.start+"px)",paddingBottom:12}}>
      <Test record={rows[item.index]}/>
    </div>)}</div>
  </div>
}

const SavedExam=dynamic(()=>import("./ExamRunner").then(m=>m.ExamRunner));

function SavedTests({drafts,resume}:{drafts:SavedTest[];resume:(s:PracticeSession)=>void}){
  const [busy,setBusy]=useState("");
  const [confirm,setConfirm]=useState("");
  const [removed,remove]=useState<string[]>([]);
  const saved=drafts.filter(d=>!removed.includes(d.id));
  if(!saved.length)return null;
  async function act(id:string,discard=false){
    setBusy(id);
    try{
      if(discard){
        await api.clearDraft(id);
        remove(prev=>[...prev,id]);
        setConfirm("");
        toast.success("Discarded one saved test");
      }else resume(await api.resumeSession(id));
    }catch(error){toast.error(error instanceof Error?error.message:"Unable to open saved test.")}
    finally{setBusy("")}
  }
  return <section className="saved-tests" aria-label="Unfinished tests">
    <header><h2>Continue studying</h2><span>{saved.length} saved</span></header>
    {saved.map(d=>{
      const plan=d.mode.match(/^PLAN_(\d+)_(.+)$/);
      const name=plan?"Day "+Number(plan[1])+" · "+title(plan[2]):title(d.mode)+(d.subject&&d.subject!=="ALL"?" · "+title(d.subject):"");
      const seconds=Math.floor(d.limit?Math.max(0,d.limit-d.elapsed):d.elapsed);
      return <article key={d.id}>
        <div><strong>{name}</strong>
          <p>Question {d.current} of {d.total} · {d.answered} answered · {Math.floor(seconds/60)}m {seconds%60}s {d.limit?"left":"spent"}</p>
          <progress aria-label={name+" answered"} value={d.answered} max={d.total}/>
          {d.saved&&<small>Saved {dateTime.format(new Date(d.saved*1000))} IST</small>}
        </div>
        <div>{confirm===d.id?<><button className="ef-btn-secondary" onClick={()=>setConfirm("")}>Cancel</button>
          <button disabled={!!busy} className="ef-btn-secondary" onClick={()=>act(d.id,true)}>Confirm discard</button></>:
          <><button disabled={!!busy} aria-label={"Discard "+name} onClick={()=>setConfirm(d.id)}>Discard</button>
          <button className="ef-btn-primary" aria-label={"Resume "+name} disabled={!!busy} onClick={()=>act(d.id)}>{busy===d.id?"Loading…":"Resume"} <ArrowRight size={15}/></button></>}</div>
      </article>
    })}
  </section>
}

export function Ledger(){
  const [session,setSession]=useState<PracticeSession>();
  if(session)return <SavedExam key={session.session_id} session={session} onExit={()=>setSession(undefined)}
    onLaunchIds={ids=>api.startSession({mode:"DAILY_SUBJECT_DRILL",question_ids:ids}).then(setSession).catch(e=>toast.error(e.message))}/>;
  return <LedgerList resume={setSession}/>;
}

function LedgerList({resume}:{resume:(s:PracticeSession)=>void}){
  const {data,placeholder}=useData<Plan>("plan");
  const [filter,setFilter]=useState("");
  const [pass,setPass]=useState("");
  const [oldest,setOldest]=useState(false);
  if(!data) return placeholder;
  const rows=data.records.filter(r=>(!filter||r.subject===filter)&&(!pass||cycle(r.day)===+pass));
  if(oldest) rows.reverse();
  return <section className="routine ledger ef-surface">
    <div className="routine-head"><h1>Test ledger</h1><Link href="/practice">Practice →</Link></div>
    <SavedTests drafts={data.drafts??[]} resume={resume}/>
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
    <Heatmap records={data.records.filter(r=>!filter||r.subject===filter)}/>
    {!rows.length && <p>No completed tests for this selection.</p>}
    {rows.length>80&&!window.location.hash?<LongLedger key={filter+pass+oldest} rows={rows}/>:rows.map(r=><Test key={r.id+r.subject} record={r}/>)}
  </section>;
}
