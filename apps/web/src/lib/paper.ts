import type {PracticeSession} from "./types";

// Coordinates in A4 points, mirrored by tools/study_lab.py. Scan the whole page.
export async function answerSheet(session:PracticeSession){
  const {jsPDF}=await import("jspdf");
  const doc=new jsPDF({unit:"pt",format:[595,842]});
  doc.setFontSize(18).text("ExamForge   /   Answer sheet",36,40);
  doc.setFontSize(10).text("Session "+session.session_id+"   |   "+session.questions.length+" questions",36,61);
  doc.text("Fill one circle per question. Use E only as specified on the question paper.",36,78);
  for(let col=0;col<3;col++){
    const x=62+col*181;
    if(col*50>=session.questions.length)break;
    doc.setFontSize(9);
    for(let j=0;j<5;j++)doc.text("ABCDE"[j],x+25*j,101,{align:"center"});
    for(let row=0;row<50;row++){
      const n=col*50+row+1;
      if(n>session.questions.length)break;
      const y=115+row*14;
      doc.text(String(n),x-14,y+3,{align:"right"});
      for(let j=0;j<5;j++)doc.circle(x+25*j,y,5);
    }
  }
  doc.save("answer-sheet-"+session.session_id+".pdf");
}

export function printPaper(session:PracticeSession){
  const win=window.open("","_blank");
  if(!win)throw Error("Allow pop-ups to print the paper.");
  win.opener=null;
  const d=win.document;
  d.title="ExamForge question paper";
  function add(parent:HTMLElement,tag:string,text:string){
    const el=d.createElement(tag);
    el.textContent=text;parent.appendChild(el);return el;
  }
  add(d.head,"style","body{font:11pt/1.45 system-ui;margin:2rem}section{break-inside:avoid;margin:1.2rem 0;white-space:pre-wrap}p{margin:.25rem 0}");
  add(d.body,"h2","ExamForge · "+session.questions.length+" questions");
  add(d.body,"p","Session "+session.session_id);
  session.questions.forEach((q,i)=>{
    const section=add(d.body,"section","");
    add(section,"strong",(i+1)+". "+q.stem_en);
    for(const [letter,text] of Object.entries(q.options))add(section,"p",letter+". "+text);
  });
  win.print();
}
