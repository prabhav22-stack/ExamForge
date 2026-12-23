// Parse only complete, sequential lists. Leave ambiguous OCR untouched.
export function parseQuestion(text:string) {
  const plain = {kind:"plain" as const, text};
  if (/\bmatch\b/i.test(text) && /\blist\s*[-–]?\s*I/i.test(text)) {
    const items = [...text.matchAll(/(?:^|\s)(?:\(([a-f1-6])\)|([a-f1-6])[.)])\s+/gi)];
    const head = text.slice(0,items[0]?.index).trim();
    const headers = head.replace(/\s+/g,' ').match(/^(.*)(?:list\s*[-–]?\s*I\b)\s*(.*?)\s*list\s*[-–]?\s*II\b\s*(.*)$/i);
    if (!headers || !headers[1].trim() || items.length < 4 || items.length%2) return plain;
    const labels=items.map(m=>(m[1]||m[2]).toUpperCase());
    const count=items.length/2;
    const letters="ABCDEF".slice(0,count);
    const nums="123456".slice(0,count);
    const interleaved=labels.join("")===[...letters].map((l,i)=>l+nums[i]).join("");
    if(!interleaved && labels.join("")!==letters+nums) return plain;
    const cells=items.map((m,i)=>text.slice(m.index!+m[0].length,items[i+1]?.index).trim());
    const suffix=new RegExp("\\s+(?:codes?\\s*[:–-]?\\s*)?"+[...letters].join("\\s*")+"\\s*$","i");
    cells[cells.length-1]=cells[cells.length-1].replace(suffix,"");
    if(cells.some(cell=>!cell)) return plain;
    let titles=headers.slice(2).map(h=>h.trim().replace(/^\((.*)\)$/,"$1"));
    if(/name of the instrument\)\s*element measured/i.test(head)) titles=["Instrument","What it measures"];
    return {kind:"match" as const, intro:headers[1].trim(), titles, letters,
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
