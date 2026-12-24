"use client";
import {useEffect,useState,type ReactNode} from "react";

function MathSpan({raw}:{raw:string}){
  const [html,setHtml]=useState("");
  useEffect(()=>{
    let active=true;
    import("katex").then(({default:katex})=>{
      const display=raw.startsWith("\\[")||raw.startsWith("$$");
      const expr=raw.startsWith("$")&&!display?raw.slice(1,-1):raw.slice(2,-2);
      const result=katex.renderToString(expr,{displayMode:display,trust:false,maxSize:10,maxExpand:200});
      if(active)setHtml(result);
    }).catch(()=>{ /* Invalid markup stays readable. */ });
    return ()=>{active=false;};
  },[raw]);
  return html?<span className="formula" dangerouslySetInnerHTML={{__html:html}}/>:<>{raw}</>;
}

export function Formula({text,render=(s)=>s}:{text:string;render?:(s:string)=>ReactNode}){
  const source=/\\\(|\\\[|\$/.test(text)?text:text.replace(/\b([a-zA-Z])([²³])/g,(_,x,p)=>"\\("+x+"^"+(p==="²"?2:3)+"\\)");
  return <>{source.split(/(\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\]|\$\$[^$]+\$\$|\$[^$\n]+\$)/g)
    .map((part,i)=>i%2?<MathSpan raw={part} key={i+part}/>:<span key={i}>{render(part)}</span>)}</>;
}
