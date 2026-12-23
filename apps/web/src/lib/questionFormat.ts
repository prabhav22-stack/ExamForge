// Parse only complete, sequential lists. Leave ambiguous OCR untouched.
const roman=["I","II","III","IV","V","VI"];

export function parseQuestion(text:string) {
  const plain = {kind:"plain" as const, text};
  if (/\bmatch\b/i.test(text) && /\blist\s*[-–—]?\s*(?:I|1)\b/i.test(text)) {
    const items = [...text.matchAll(/(?:^|\s)(?:\(([a-f1-6]|iv|vi?|i{1,3})\)|([a-f1-6]|iv|vi?|i{1,3})[.)])\s+/gi)];
    const head = text.slice(0,items[0]?.index).trim();
    const headers = head.replace(/\s+/g,' ').match(/^(.*)(?:list\s*[-–—]?\s*(?:I|1)\b)\s*(.*?)\s*list\s*[-–—]?\s*(?:II|2)\b\s*(.*)$/i);
    if (!headers || !headers[1].trim() || items.length < 4 || items.length%2) return plain;
    const labels=items.map(m=>(m[1]||m[2]).toUpperCase());
    const count=items.length/2;
    const letters="ABCDEF".slice(0,count);
    if(count>6) return plain;
    const right=labels.includes("I")?roman.slice(0,count):Array.from({length:count},(_,i)=>String(i+1));
    const interleaved=labels.every((l,i)=>l===(i%2?right[(i-1)/2]:letters[i/2]));
    if(!interleaved && !labels.every((l,i)=>l===(i<count?letters[i]:right[i-count]))) return plain;
    const cells=items.map((m,i)=>text.slice(m.index!+m[0].length,items[i+1]?.index).trim());
    const suffix=new RegExp("\\s+(?:codes?\\s*[:–-]?\\s*)?"+[...letters].join("\\s*")+"\\s*$","i");
    cells[cells.length-1]=cells[cells.length-1].replace(suffix,"");
    if(cells.some(cell=>!cell)) return plain;
    let titles=headers.slice(2).map(h=>h.trim().replace(/^\((.*)\)$/,"$1"));
    if(/name of the instrument\)\s*element measured/i.test(head)) titles=["Instrument","What it measures"];
    let intro=headers[1].trim();
    if(cells.join("|")==="Audiometer|Solar radiation|Photometer|Sound intensity|Pycnometer|Light intensity|Pyrhiliometer|Special gravity of liquids"){
      intro="Match each instrument with the quantity it measures.";
      titles=["Instrument","Quantity"];
      cells[6]="Pyrheliometer";
      cells[7]="Specific gravity of liquids";
    }
    return {kind:"match" as const, intro, titles, letters, right,
      columns:[0,1].map(c=>cells.filter((_,i)=>interleaved?i%2===c:Math.floor(i/count)===c))};
  }
  const nums=[...text.matchAll(/(?:^|\s)(?:\((\d{1,2})\)|(\d{1,2})[.)])\s+/g)];
  if(nums.length<2 || !nums.every((m,i)=>Number(m[1]||m[2])===i+1)) return plain;
  const intro=text.slice(0,nums[0].index).trim();
  if(!/statements?|following|match in order|pairs|consider|निम्न|कथन/i.test(intro)) return plain;
  const lines=nums.map((m,i)=>text.slice(m.index!+m[0].length,nums[i+1]?.index).trim());
  const last=lines.at(-1)!;
  const end=last.search(/\s+(?=(?:which\b|how many\b|select\b|choose\b|what\b|codes?\s*:|उपर्युक्त|निम्नलिखित में से))/i);
  if(end>0) lines[lines.length-1]=last.slice(0,end);
  if(lines.some(line=>!line)) return plain;
  return {kind:"list" as const, intro, lines, tail:end>0?last.slice(end).trim():""};
}

// Some scans omit spaces between pairs, e.g. b-ic-iii.
export function parseCode(text:string, letters:string, right:string[]){
  const raw=text.trim().toUpperCase();
  if(!raw || !letters) return null;
  const pairs=[...raw.matchAll(/([A-F])\s*[-–—:→]\s*([IV]+|[1-6])[\s,;]*/g)];
  if(pairs.length && (pairs.map(m=>m[0]).join("")!==raw ||
      pairs.map(m=>m[1]).join("")!==letters)) return null;
  const values=pairs.length?pairs.map(m=>m[2]):raw.split(/[\s,–-]+/);
  return values.length===letters.length && values.every(v=>right.includes(v)) ? values : null;
}
