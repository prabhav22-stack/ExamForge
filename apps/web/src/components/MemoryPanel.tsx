"use client";
import {useEffect,useState} from "react";
import {reviewTopics,exportReviews} from "@/lib/memory";

export function MemoryPanel(){
  const [info,setInfo]=useState<Awaited<ReturnType<typeof reviewTopics>>>();
  const [failed,fail]=useState(false);
  useEffect(()=>{
    const load=()=>reviewTopics().then(setInfo).catch(()=>fail(true));
    void load();
    const timer=setInterval(load,60000);
    return ()=>clearInterval(timer);
  },[]);
  return <details className="ef-surface p-5 space-y-3">
    <summary className="ef-disclosure">Memory review · {info?.due.reduce((n,t)=>n+t[1],0)??0} due</summary>
    <p className="text-sm text-[var(--ef-muted)]">FSRS estimates from completed tests on this device. Use these topics for extra recall alongside your 24-day plan.</p>
    {failed?<p role="alert">Local review storage unavailable.</p>:!info?.total?<p>Complete a test to begin tracking memory.</p>:<>
      {info.due.slice(0,8).map(([name,n])=><div key={name} className="flex justify-between"><span>{name}</span><strong>{n}</strong></div>)}
      <div className="flex flex-wrap items-center gap-3 text-sm">{info.total} questions tracked
        <button className="ef-btn-secondary" onClick={()=>exportReviews().catch(()=>fail(true))}>Export review history</button></div>
    </>}
  </details>;
}
