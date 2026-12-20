"""Portable HTML report generated from the same non-personal snapshot as the API."""
from html import escape
from pathlib import Path

from core.forecast_snapshot import load_snapshot
from core.priorities import build_priorities

ROOT = Path(__file__).resolve().parents[1]

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>72nd BPSC | ExamForge</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f0f4f7;color:#112e40;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:clamp(14px,4vw,52px)}header{background:#103247;color:white;padding:26px;border-radius:14px}
header small{color:#78e7c7;letter-spacing:.14em;font-weight:700}h1{margin:.2em 0;font-size:clamp(25px,4vw,40px);letter-spacing:-.04em}
p{margin:.6em 0;max-width:90ch}h2{margin:1.3em 0 .5em;letter-spacing:-.03em}summary{cursor:pointer;font-weight:650}
.grid{display:grid;gap:9px;grid-template-columns:repeat(auto-fit,minmax(205px,1fr))}article,details,.scroll{background:white;border:1px solid #dce4eb;border-radius:10px}
article,details{padding:16px}article b{font-size:25px;display:block}article span,td small{display:block;color:#47647a;font-size:13px}
meter{width:100%;height:14px}details{margin:15px 0}.scroll{overflow:auto;max-height:70vh}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:11px 12px;text-align:right;border-bottom:1px solid #e3ecf0}
th{white-space:nowrap;background:#153d51;color:white;position:sticky;top:0}td:nth-child(2),th:nth-child(2){text-align:left;min-width:215px}
td:nth-child(3){font-weight:700;color:#006954}tr:hover{background:#f0fcf8}
form{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}label{font-size:13px;font-weight:600}
select,input{display:block;max-width:100%;font:inherit;font-size:15px;background:white;border:1px solid #bdceda;color:inherit;padding:10px;border-radius:7px}
#total{font-size:14px;color:#36536a}footer{font-size:13px;padding-top:20px}
@media print{.scroll{max-height:none;overflow:visible}form{display:none}th{position:static}}
</style>
<main><header><small>EXAMFORGE &nbsp; / &nbsp; BPSC PRELIMS</small>
<h1>72nd paper forecast</h1><p>@@date · @@questions usable questions · @@cycles exam cycles</p></header>
<h2>Expected questions by subject</h2><div class="grid">@@cards</div>
<p>@@residual of 150 slots are reserved for excluded or unresolved questions. Ranges are central 80% prediction intervals.</p>
<details open><summary>How well did it work?</summary>
<p>Across five historical tests, subject count error averaged @@error questions. Each test trained only on earlier exams.
The same tests informed model development. Accuracy on a new exam is still unknown.</p>
<div class="scroll"><table><thead><tr><th>#</th><th>Subtopic ranking</th><th>5</th><th>10</th><th>20</th><th>30</th><th>50</th></tr></thead>
<tbody>@@results</tbody></table></div><p>Each cell is the average number of questions covered per paper across all subjects. The best ranking depends on the study budget.</p></details>
<details><summary>Classification audit</summary><p>The full classifier suggests a subject, unit and subtopic. The selective version can abstain at each level. These are agreement rates against reviewed labels on later exam cycles. The registry baseline uses syllabus text alone.</p>
<div class="scroll"><table><thead><tr><th>Level</th><th>Scored</th><th>Registry</th><th>Full model</th><th>Selective coverage</th><th>Agreement when retained</th></tr></thead><tbody>@@labels</tbody></table></div>
<p>@@details unit-only questions have named study concepts. Look under Units to see the question IDs. These topics do not contribute extra questions to the forecasts.</p></details>
<h2>Explore the syllabus</h2>
<p>Current Affairs is shown by unit. Chance estimates whether a topic appears at least once. Expected counts and ranges come from a separate count model. Robust trend reduces the influence of unusually high counts. Previous shows the earlier joint model.</p>
<form onsubmit="return false"><label>Level<select id="level"><option value="subtopic">Subtopics</option><option value="unit">Units</option></select></label>
<label>Subject<select id="subject"><option value="">All subjects</option>@@options</select></label>
<label>Rank by<select id="metric"><option value="2">Expected counts</option><option value="4">Chance</option><option value="7">Robust trend</option><option value="5">Previous counts</option><option value="6">Historical average</option></select></label>
<label>Search<input id="query" type="search" placeholder="Topic or subject"></label></form>
<p id="total" aria-live="polite"></p><div class="scroll"><table><thead><tr><th>#</th><th>Topic</th><th>Expected</th><th>80% range</th><th>Chance</th><th>Previous</th><th>Historical</th><th>Robust</th></tr></thead>
<tbody id="rows">@@rows</tbody></table></div>
<footer>Version 3 · Snapshot @@digest · No student data included. Historical labels were reviewed retrospectively. Estimates do not predict specific events.</footer></main>
<script>
const el=id=>document.getElementById(id), body=el('rows'), rows=Array.from(body.rows);
function refresh(){
 if(el("subject").value==="CURRENT_AFFAIRS") el("level").value="unit";
 const ix=Number(el('metric').value), subject=el('subject').value, query=el('query').value.trim().toLowerCase();
 let n=0;
 for(const row of rows.sort((a,b)=>Number(b.cells[ix].dataset.value)-Number(a.cells[ix].dataset.value))){
   row.hidden=(row.dataset.subject==='CURRENT_AFFAIRS' && row.dataset.level==='subtopic') || row.dataset.level!==el('level').value || (subject!=='' && row.dataset.subject!==subject) ||
     !row.cells[1].textContent.toLowerCase().includes(query);
   if(!row.hidden) row.cells[0].textContent=++n;
   body.appendChild(row);
 }
 el('total').textContent=n+' matching topics';
 body.closest('.scroll').scrollTop=0;
}
document.querySelector('form').addEventListener('input',refresh);
refresh();
</script></html>"""


def export(root):
    master = build_priorities(root)
    d = load_snapshot(root, master)
    if not d:
        raise ValueError("Rebuild the forecast before export")
    names = {r["subject_id"]: escape(r["subject_name"]) for r in master["subject"]}
    html = PAGE.replace("@@questions", f"{master['usable']:,}").replace("@@cycles", str(len(master["cycles"])))
    subjects = d["forecast"]["subject"]
    cards, options, rows, results = [], [], [], []
    for sid, s in sorted(subjects.items(), key=lambda p: -p[1]["expected"]):
        lo, hi = s["intervals"]["80"]
        cards.append(f'<article>{names[sid]}<b>{s["expected"]:.1f}</b><span>80% range · {lo}–{hi}</span>'
                     f'<meter min="0" max="150" value="{s["expected"]}"></meter></article>')
        options.append(f'<option value="{escape(sid)}">{names[sid]}</option>')
    for i, (k, label) in enumerate([("trend_only","Simple trend"),("reconciled","Pooled rates"),("blend","Calibrated counts"),("log","Robust trend"),("stack","Previous joint model"),
                                   ("appearance","Appearance"),("mean","Historical mean")], 1):
        scores = d["metrics"]["subtopic"][k]
        results.append(f"<tr><td>{i}</td><td>{label}</td>" +
                       "".join(f'<td>{scores[f"top{b}"]:.1f}</td>' for b in (5,10,20,30,50))+"</tr>")
    for level in ("subtopic","unit"):
        for r in master[level]:
            s = d["forecast"][level][r[level+"_id"]]
            sid = r["subject_id"]
            lo, hi = s["intervals"]["80"]
            details = "".join(f'<small>{escape(c["concept"])} ({escape(c["question_id"])})</small>'
                              for c in r.get("study_concepts",[]))
            rows.append(f'<tr data-level="{level}" data-subject="{escape(sid)}"><td></td>'
                        f'<td><small>{names[sid]}</small> {escape(r[level+"_name"])}{details}</td>'
                        f'<td data-value="{s["expected"]}">{s["expected"]:.2f}</td><td>{lo}–{hi}</td>'
                        f'<td data-value="{s["appearance"]}">{s["appearance"]:.1%}</td>'
                        f'<td data-value="{s["previous"]}">{s["previous"]:.2f}</td>'
                        f'<td data-value="{s["historical"]}">{s["historical"]:.2f}</td><td data-value="{s["robust"]}">{s["robust"]:.2f}</td></tr>')
    labels = []
    for level in ("subject","unit","subtopic"):
        c = d["classification"]["all"][level+"_id"]
        size = c["scored"]
        kept = c["accepted"]
        labels.append(f'<tr><td>{level.title()}</td><td>{size}</td><td>{c["profile_hits"]/size:.1%}</td>'
                      f'<td>{c["model_hits"]/size:.1%}</td><td>{kept}/{size}</td>'
                      f'<td>{c["accepted_hits"]/max(1,kept):.1%}</td></tr>')
    values = dict(details=str(master["audit"]["study_concepts"]),labels="".join(labels),cards="".join(cards), results="".join(results), rows="".join(rows), options="".join(options),
                  digest=d["inputs"][:12], date=d["as_of"], error=f'{d["metrics"]["subject"]["panel"]["mae"]:.2f}',
                  residual=f'{150-sum(r["expected"] for r in subjects.values()):.1f}')
    for key, value in values.items():
        html = html.replace("@@"+key, value)
    return html


if __name__ == "__main__":
    output = ROOT/"outputs/ExamForge-BPSC-72.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(export(ROOT), encoding="utf8")
    print(output)
