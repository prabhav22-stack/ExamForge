import Dexie from "dexie";
import type { Card } from "ts-fsrs";
import type { PracticeSession, SubmitSessionResponse } from "./types";

type Snapshot = NonNullable<PracticeSession["resume"]> & {updated_at:number};
type Memory = {id:string;card:Card;topic:string;missed:boolean};
type Review = {key:string;id:string;time:number;rating:number};

const db=new Dexie("examforge-local-v1");
db.version(1).stores({drafts:"id",cards:"id", reviews:"key,time"});
const cards=db.table<Memory,string>("cards");
const reviews=db.table<Review,string>("reviews");
const drafts=db.table<{id:string;draft:Snapshot},string>("drafts");

export const backup=(id:string,draft:Snapshot)=>drafts.put({id,draft});
export const forget=(id:string)=>drafts.delete(id);
export async function restore(session:PracticeSession){
  const draft=(await drafts.get(session.session_id))?.draft;
  if (!draft || Date.now()-draft.updated_at>7*86400000) return session;
  if (draft.elapsed_sec>(session.resume?.elapsed_sec??-1) &&
      Object.keys(draft.answers).every(id=>session.questions.some(q=>q.question_id===id))) {
    return {...session,resume:draft};
  }
  return session;
}

export async function remember(session:PracticeSession,report:SubmitSessionResponse,confidence:Record<string,string>){
  const {fsrs,Rating,createEmptyCard}=await import("ts-fsrs");
  const scheduler=fsrs({enable_fuzz:false});
  const time=Date.now();
  await db.transaction("rw",cards,reviews,async()=>{
    for(const result of report.results){
      if(!["WRONG","CORRECT"].includes(result.outcome)) continue;
      const id=result.question_id;
      const key=session.session_id+":"+id;
      if(await reviews.get(key)) continue;
      const q=session.questions.find(item=>item.question_id===id);
      if(!q)continue;
      const missed=result.outcome==="WRONG";
      const rating=missed?Rating.Again:confidence[id]==="GUESS"?Rating.Hard:
        confidence[id]==="SURE"?Rating.Easy:Rating.Good;
      const prior=await cards.get(id);
      const {card}=scheduler.next(prior?.card??createEmptyCard(new Date(time)),new Date(time),rating);
      await cards.put({id,card,missed,topic:q.unit_name||q.subject_name});
      await reviews.add({key,id,time,rating});
    }
  });
}

export async function reviewTopics(){
  const rows=await cards.toArray();
  const counts=new Map<string,number>();
  for(const row of rows) if(row.card.due.getTime()<=Date.now())
    counts.set(row.topic,(counts.get(row.topic)||0)+1);
  return {total:rows.length,due:[...counts].sort((a,b)=>b[1]-a[1])};
}
export async function exportReviews(){
  const logs=await reviews.orderBy("time").toArray();
  const url=URL.createObjectURL(new Blob([JSON.stringify(logs)],{type:"application/json"}));
  const link=document.createElement("a");
  link.href=url;link.download="examforge-reviews.json";link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
