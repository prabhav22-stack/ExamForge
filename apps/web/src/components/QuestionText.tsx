import type { ReactNode } from "react";
import { parseQuestion } from "@/lib/questionFormat";

export function QuestionText({text,render=(s)=>s}:{text:string;render?:(s:string)=>ReactNode}){
  const q=parseQuestion(text);
  const prompt=(s:string)=>s.split(/\b(not|incorrect|except|false)\b/gi).map((part,i)=>
    i%2?<strong className="qualifier" key={i}>{render(part)}</strong>:<span key={i}>{render(part)}</span>);
  if(q.kind==="plain") return <div className="question-text">{prompt(q.text)}</div>;
  return <div className="question-text">
    <div>{prompt(q.intro)}</div>
    {q.kind==="match"?<div className="match-lists">
      {q.columns.map((column,c)=><section key={c}>
        <h4>List {c?"II":"I"}{q.titles[c] && " · "}{render(q.titles[c])}</h4>
        <ol>{column.map((cell,i)=><li key={i}><b>{c?i+1:q.letters[i]}</b>{render(cell)}</li>)}</ol>
      </section>)}
    </div>:<>
      <ol className="statements">{q.lines.map((line,i)=><li key={i}><b>{i+1}</b><span>{render(line)}</span></li>)}</ol>
      {q.tail && <div>{prompt(q.tail)}</div>}
    </>}
  </div>;
}

export function AnswerCode({text,letters}:{text:string;letters?:string}){
  if(!letters || !/^\d(?:[\s,–-]+\d)+$/.test(text.trim())) return text;
  const values=text.match(/\d/g)!;
  if(values.length!==letters.length) return text;
  return <span className="match-code">{values.map((value,i)=><span key={i}><small>{letters[i]} → </small>{value}</span>)}</span>;
}
