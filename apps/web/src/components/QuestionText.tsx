import { Formula } from "./Formula";
import type { ReactNode } from "react";
import { parseQuestion, parseCode } from "@/lib/questionFormat";

export function QuestionText({text,render=(s)=>s}:{text:string;render?:(s:string)=>ReactNode}){
  const q=parseQuestion(text);
  const prompt=(value:string)=><Formula text={value} render={s=>s.split(/\b(not|incorrect|except|false)\b/gi).map((part,i)=>
    i%2?<strong className="qualifier" key={i}>{render(part)}</strong>:<span key={i}>{render(part)}</span>)}/>;
  if(q.kind==="plain") return <div className="question-text">{prompt(q.text)}</div>;
  return <div className="question-text">
    <div>{prompt(q.intro)}</div>
    {q.kind==="match"?<div className="match-lists">
      {q.columns.map((column,c)=><section key={c}>
        <h4>List {c?"II":"I"}{q.titles[c] && " · "}{render(q.titles[c])}</h4>
        <ol>{column.map((cell,i)=><li key={i}><b>{c?q.right[i]:q.left[i]}</b><Formula text={cell} render={render}/></li>)}</ol>
      </section>)}
    </div>:<>
      <ol className="statements">{q.lines.map((line,i)=><li key={i}><b>{q.markers[i]}</b><span><Formula text={line} render={render}/></span></li>)}</ol>
      {q.tail && <div>{prompt(q.tail)}</div>}
    </>}
  </div>;
}

export function AnswerCode({text,question}:{text:string;question:ReturnType<typeof parseQuestion>}){
  if(question.kind!=="match") return <Formula text={text}/>;
  const {left,right}=question;
  const direct=parseCode(text,left,right);
  const letters=direct?left:right;
  const values=direct??parseCode(text,right,left);
  if(!values) return text;
  return <span className="match-code">{values.map((value,i)=><span key={i}><small>{letters[i]} → </small>{value}</span>)}</span>;
}
