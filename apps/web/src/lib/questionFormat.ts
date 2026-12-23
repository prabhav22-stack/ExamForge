// Parse only complete, sequential lists. Leave ambiguous OCR untouched.
const roman=["I","II","III","IV","V","VI"];

// Rejoin wrapped column fragments in identified OCR layouts before tokenization.
function repairColumns(text:string){
  return text
    .replace("Lord Chelmsford President of Indian National Congress","Lord Chelmsford")
    .replace("First IndianWomen 1.","First Indian woman President of Indian National Congress 1.")
    .replace("at the 2. Sir Maurice Guyer time of Jallianwala Bagh Massacre","at the time of Jallianwala Bagh Massacre 2. Sir Maurice Guyer")
    .replace("of 3. W.W. Hunter Federal Court established in 1935","of Federal Court established in 1935 3. W.W. Hunter")
    .replace("Indian 4. Sarojini Naidu Education Commission formed in 1882","Indian Education Commission formed in 1882 4. Sarojini Naidu")
    .replace("Mughal (b) 1663 Subedar of Deccan by Shivaji","Mughal Subedar of Deccan by Shivaji (b) 1663")
    .replace("Indian Constitution 1. Administration of Second Schedule Scheduled Areas","Second Schedule 1. Administration of Scheduled Areas")
    .replace("Indian Constitution 2. Salaries, Allowances Fifth Schedule and Pensions","Fifth Schedule 2. Salaries, Allowances and Pensions")
    .replace("Indian Constitution 3. Anti-Defection Law Ninth Schedule","Ninth Schedule 3. Anti-Defection Law")
    .replace("Indian Constitution 4. Land Reform Law Tenth Schedule","Tenth Schedule 4. Land Reform Law")
    .replace("accounts of 3. Article 149 Union and States","accounts of Union and States 3. Article 149")
    .replace("carbon D. Water gas monoxide","carbon monoxide D. Water gas")
    .replace("of 1. Summer season land breeze","of land breeze 1. Summer season")
    .replace("of 2. Winter season sea breeze","of sea breeze 2. Winter season")
    .replace("dark 3. Day coloured clothes","dark coloured clothes 3. Day")
    .replace("wearing 4. Night light coloured clothes","wearing light coloured clothes 4. Night")
    .replace("Under 1. Ashok Kumar Das the Mughals","Under the Mughals 1. Ashok Kumar Das")
    .replace("of 2. Moti Chand Mughal India","of Mughal India 2. Moti Chand")
    .replace("of 3. Percy Brown Mughal Painting","of Mughal Painting 3. Percy Brown")
    .replace("During 4. Katherine B. Esher Jahangir Time","During Jahangir Time 4. Katherine B. Esher");
}

export function parseQuestion(text:string) {
  const plain = {kind:"plain" as const, text};
  const match=/\bmatch\b(?! of |,)/i.test(text);
  if(match && !/match in order/i.test(text) && /(?:\([a-f]\)|\b[a-f][.)]|\(P\))/i.test(text)){
    const clean=repairColumns(text).replace("column A. Column","column A — Column")
      .replace("List II. List I List IIi.","List II — List I List II i.")
      .replace("List IIi.","List II i.")
      .replace("3 Balban","3. Balban").replace("a.Lothal","a. Lothal")
      .replace("Part IV (A) of","Part IV-A of")
      .replace(/\s+(?:\(1\)\s*\(2\)\s*\(3\)\s*\(4\)|1 2 3 4|P Q RS)$/i ,"")
      .replace(/\s+(?:Codes?\s*[:–-]?\s*)?\(?a\)?\s*\(?b\)?\s*\(?c\)?\s*\(?d\)?\s*$/i,"")
      .replace(/(below|options|option)a\s*b\s*c\s*d$/i,"$1")
      .replace(/\s+(?:choose|select) the correct (?:answer|option)(?: (?:from|using) the (?:following |given )?(?:options|codes?)(?: (?:given )?below)?)?[\s:.–—-]*$/i,"")
      .replace(/\s+codes?\s*:[\s–—-]*$/i,"");
    // Require two independent ordered sequences, including reversed and unequal columns.
    const items=[...clean.matchAll(/(?:^|\s)(?:\(([a-fp-u1-6]|iv|vi?|i{1,3})\)|([a-fp-u1-6]|iv|vi?|i{1,3})[.)])\s+/gi)]
      .filter(m=>!(m[2]==="B" && clean.slice(m.index!+m[0].length).startsWith("Esher")) && !(/^[A-Z]$/.test(m[2]) && (/\b[A-Z]\.\s*$/.test(clean.slice(0,m.index)) || /^[A-Z]\.\s/.test(clean.slice(m.index!+m[0].length)) || /[a-d]\.\s/.test(clean) && m[2]!=="I" && !/^[IV]+$/.test(m[2]))));
    const groups=[Array.from("ABCDEF"),Array.from("123456"),roman,Array.from("PQRSTU")];
    const labels=items.map(m=>(m[1]||m[2]).toUpperCase());
    const sequences=groups.map(g=>labels.filter(l=>g.includes(l)));
    const used=sequences.filter(seq=>seq.length);
    if(used.length!==2 || sequences.some((seq,k)=>seq.length && (seq.length<2 || seq.some((v,i)=>groups[k][i]!==v)))) return plain;
    const left=used.find(seq=>seq[0]===labels[0])!;
    const right=used.find(seq=>seq!==left)!;
    const letters=left.join("");
    const head=clean.slice(0,items[0].index).trim().replace(/\s+/g," ");
    const cells=items.map((m,i)=>clean.slice(m.index!+m[0].length,items[i+1]?.index).trim());
    if(cells.some(cell=>!cell))return plain;
    let intro=head;
    let titles=["",""];
    const repeated=head.match(/^(.*\bmatch\b.*)\blist\s*[-–—]?\s*(?:I|1)\b\s*(.*?)\s*list\s*[-–—]?\s*(?:II|2|11)\b\s*(.*)$/i);
    if(repeated && !/^match$/i.test(repeated[1].trim())){
      intro=repeated[1].trim();
      titles=repeated.slice(2).map(h=>h.trim().replace(/^\((.*)\)$/,"$1"));
    }
    if(/name of the instrument\)\s*element measured/i.test(head)) titles=["Instrument","What it measures"];
    if(cells.join("|")==="Audiometer|Solar radiation|Photometer|Sound intensity|Pycnometer|Light intensity|Pyrhiliometer|Special gravity of liquids"){
      intro="Match each instrument with the quantity it measures.";
      titles=["Instrument","Quantity"];
      cells[6]="Pyrheliometer";
      cells[7]="Specific gravity of liquids";
    }
    return {kind:"match" as const, intro, titles, letters, left, right,
      columns:[left,right].map(seq=>cells.filter((_,i)=>seq.includes(labels[i])))};
  }
  const body=text.replace("2.In the perspective","2. In the perspective");
  const pattern=/(?:^|\s)(?:\((\d{1,2})\)|(\d{1,2})[.)])(?=\s)/g;
  const numeric=[...body.matchAll(pattern)];
  const nums=numeric.length>=2?numeric.filter(m=>Number(m[1]||m[2])<=numeric.length):[...body.matchAll(/(?:^|\s)(?:\((\d{1,2}|iv|vi?|i{1,3})\)|(\d{1,2}|iv|vi?|i{1,3})[.)])\s+/gi)];
  const markers=nums.map(m=>(m[1]||m[2]).toUpperCase());
  if(nums.length<2 || !markers.every((m,i)=>m===(markers[0]==="I"?roman[i]:String(i+1)))) return plain;
  const intro=body.slice(0,nums[0].index).trim();
  const lines=nums.map((m,i)=>body.slice(m.index!+m[0].length,nums[i+1]?.index).trim());
  const last=lines.at(-1)!;
  const end=last.search(/\s+(?=(?:which\b|how many\b|select\b|choose\b|what\b|codes?\s*:|उपर्युक्त|निम्नलिखित में से))/i);
  if(end>0) lines[lines.length-1]=last.slice(0,end);
  if(lines.some(line=>!line)) return plain;
  return {kind:"list" as const, intro, markers, lines, tail:end>0?last.slice(end).trim():""};
}

// Some scans omit spaces between pairs, e.g. b-ic-iii.
export function parseCode(text:string, letters:string|string[], right:string[]){
  const raw=text.trim().toUpperCase().replace(/^([1-6]),\s*B-/,"A-$1, B-").replace(/\(([A-FP-U1-6IV]+)\)/g,"$1");
  const keys=Array.isArray(letters)?letters:Array.from(letters);
  if(!raw || !keys.length) return null;
  const pairs=[...raw.matchAll(/([A-FP-U1-6]|[IV]+)\s*[-–—:→]\s*([IV]+|[A-FP-U1-6])[\s,;]*/g)];
  if(pairs.length && (pairs.map(m=>m[0]).join("")!==raw ||
      pairs.length!==keys.length || pairs.some((m,i)=>m[1]!==keys[i]))) return null;
  const values=pairs.length?pairs.map(m=>m[2]):right.every(v=>v.length===1) && /^[A-FP-U1-6\s]+$/.test(raw)?Array.from(raw.replace(/\s/g,"")):raw.split(/[\s,–-]+/);
  return values.length===keys.length && values.every(v=>right.includes(v)) ? values : null;
}
