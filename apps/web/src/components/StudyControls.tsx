"use client";
import {useEffect,useState} from "react";
import {autoUpdate,flip,offset,shift,useFloating,useDismiss,useClick,useInteractions,FloatingPortal,FloatingFocusManager} from "@floating-ui/react";
import {toast} from "sonner";
import {SlidersHorizontal, X} from "lucide-react";

const defaults={wide:false,contrast:false,next:"N",previous:"P",mark:"M",skip:"S"};
type Preferences=typeof defaults;
export function useReading(){
  const [prefs,set]=useState(defaults);
  useEffect(()=>{
    try{
      const saved=JSON.parse(localStorage.getItem("ef.reading")||"null");
      if(saved)queueMicrotask(()=>set({...defaults,...saved}));
    }catch{}
  },[]);
  function update(next:Preferences){
    set(next);
    try{localStorage.setItem("ef.reading",JSON.stringify(next))}
    catch{toast.error("Settings apply to this test only.")}
  }
  return {prefs,update};
}

function reports():{id:string;issue:string;note:string;date:string}[]{
  return JSON.parse(localStorage.getItem("ef.issues")||"[]");
}
export function Report({id}:{id:string}){
  return <details className="issue-box"><summary>Report a question</summary>
  <form key={id} onSubmit={e=>{
    e.preventDefault();
    const form=e.currentTarget;
    const data=new FormData(form);
    try{
      const list=reports();
      list.push({id,issue:String(data.get("issue")),note:String(data.get("note")),date:new Date().toISOString()});
      localStorage.setItem("ef.issues",JSON.stringify(list));
      form.reset();
      toast.success("Report saved on this device");
    }catch{toast.error("Could not save report. Check browser storage.")}
  }}>
    <select name="issue" aria-label="Issue type">{["Incorrect answer","Formatting","Explanation","Translation","Other"].map(t=><option key={t}>{t}</option>)}</select>
    <textarea name="note" aria-label="Report details" placeholder="What needs correcting?" maxLength={1500}/>
    <button type="submit">Save locally</button>
    <button type="button" onClick={()=>{
      try{
        const list=reports();
        if(!list.length){toast.info("No saved reports yet.");return}
        const link=document.createElement("a");
        link.download="examforge-issues.json";
        link.href=URL.createObjectURL(new Blob([JSON.stringify(list,null,2)],{type:"application/json"}));
        link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),1000);
      }catch{toast.error("Could not export reports.")}
    }}>Export reports</button>
  </form></details>
}

export function StudyControls({prefs,update,id,focus,toggle}:ReturnType<typeof useReading>&{id:string;focus:boolean;toggle:()=>void}){
  const [open,setOpen]=useState(false);
  const {refs:{setReference,setFloating},floatingStyles,context}=useFloating({open,onOpenChange:setOpen,placement:"bottom-end",middleware:[offset(8),flip(),shift({padding:12})],whileElementsMounted:autoUpdate});
  const {getReferenceProps,getFloatingProps}=useInteractions([useClick(context),useDismiss(context)]);
  const keys=["next","previous","mark","skip"] as const;
  return <>
    <button ref={setReference} {...getReferenceProps()} aria-label="Study controls" title="Focus, reading, shortcuts and reports"><SlidersHorizontal size={17}/></button>
    {open&&<FloatingPortal><FloatingFocusManager context={context}>
      <section role="dialog" aria-label="Study controls" className="study-pop" ref={setFloating} style={floatingStyles} {...getFloatingProps()}>
        <header><strong>Study controls</strong><button aria-label="Close controls" onClick={()=>setOpen(false)}><X size={16}/></button></header>
        <label>Focus mode<input type="checkbox" checked={focus} onChange={toggle}/></label>
        <label>Extra spacing<input type="checkbox" checked={prefs.wide} onChange={()=>update({...prefs,wide:!prefs.wide})}/></label>
        <label>High contrast<input type="checkbox" checked={prefs.contrast} onChange={()=>update({...prefs,contrast:!prefs.contrast})}/></label>
        <details><summary>Keyboard shortcuts</summary>
          {keys.map(k=><label key={k}>{k}<select value={prefs[k]} onChange={e=>update({...prefs,[k]:e.target.value})}>
            {Array.from("FGHIJKLMNOPQRSTUVWXYZ").map(l=><option key={l} disabled={keys.some(other=>other!==k&&prefs[other]===l)}>{l}</option>)}
          </select></label>)}
          <button onClick={()=>update({...prefs,next:"N",previous:"P",mark:"M",skip:"S"})}>Reset shortcuts</button>
        </details>
        <Report id={id}/>
      </section>
    </FloatingFocusManager></FloatingPortal>}
  </>
}
