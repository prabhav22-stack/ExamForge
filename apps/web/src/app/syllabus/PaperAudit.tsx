import type { PaperReport } from "./paperPlan";

const names: Record<string, string> = {
  trend_only: "Simple trend", blend: "BPSC calibrated counts", log: "Robust trend", sqrt: "Square-root trend", tilted: "Occurrence adjustment",
  panel: "Pooled regression (v2)", stack: "Previous joint ensemble", appearance: "Appearance rank",
  reconciled: "Reconciled rates", pooled_cmp: "Pooled rates with dispersion", pooled_poisson: "Pooled Poisson", mean: "Historical mean",
  uniform: "Uniform allocation", last: "Previous cycle", last3: "Last three cycles",
  negative_binomial: "Negative binomial", hurdle: "Hurdle", all: "Joint · equal history",
  decay: "Joint · recent emphasis", regime: "Joint · matching rules",
};

export function PaperAudit({ report, level, names: subjects }: { names: Map<string, string>; report: PaperReport; level: "subtopic" | "unit" }) {
  const metrics = report.metrics[level];
  const budgets = level === "subtopic" ? [5,10,20,30,50] : [5,10,20,30];
  const diagnostics = report.diagnostics[level];
  const events = report.events[report.target];
  const allocations = Object.entries(report.forecast.subject).sort((a,b) => b[1].expected-a[1].expected);
  return <>
    <details className="text-sm space-y-3">
      <summary className="cursor-pointer font-semibold">Subject estimates for the {report.target} paper</summary>
      <p>Across subjects, mean absolute error changed from {report.metrics.subject.stack.mae.toFixed(2)}
        {" "}to {report.metrics.subject.blend.mae.toFixed(2)} questions. These ranges describe a single future paper.</p>
      <table className="w-full text-right tabular-nums">
        <thead><tr><th className="text-left">Subject</th><th>Expected</th><th>80% range</th><th>Previous estimate</th></tr></thead>
        <tbody>{allocations.map(([id,row]) => <tr key={id}>
          <td className="text-left py-1">{subjects.get(id) ?? id}</td>
          <td>{row.expected.toFixed(1)}</td><td>{row.intervals["80"].join(" to ")}</td><td>{row.previous.toFixed(1)}</td>
        </tr>)}</tbody>
      </table>
      <p>{(150-allocations.reduce((s,[,r])=>s+r.expected,0)).toFixed(1)} of 150 slots are reserved for deleted or unclassified questions.</p>
    </details>
    <details className="text-sm space-y-3">
    <summary className="cursor-pointer font-semibold">Compare question coverage across study budgets</summary>
    {level === "subtopic" && <div>
      <p>Static subtopics only · questions covered per paper. The time planner uses {names[report.static_choice]} for expected marks. The rolling choice uses only earlier tests to select each ranking by combined Top 30 and Top 50 coverage.</p>
      <table className="w-full text-right"><thead><tr><th className="text-left">Model</th><th>Top 20</th><th>Top 30</th><th>Top 50</th></tr></thead>
        <tbody>{Object.entries(report.metrics.static).map(([id, row]) => <tr key={id}>
          <td className="text-left">{id === "rolling" ? "Rolling choice" : names[id]}</td>{[20,30,50].map(n => <td key={n}>{row["top"+n].toFixed(2)}</td>)}
        </tr>)}</tbody>
      </table>
    </div>}
    <p>Across all subjects, the calibrated count ranking beat historical means in {diagnostics.top10.wins} of {report.folds.length} cycles
      for the top 10 {level}s. These are retrospective tests on a small sample. Filters below do not change this comparison.</p>
    <div className="overflow-x-auto"><table className="w-full text-right whitespace-nowrap">
      <thead><tr><th className="text-left">Ranking</th>{budgets.map(k => <th key={k}>Top {k}</th>)}
        <th>MAE</th><th>CRPS</th><th>80% covered</th></tr></thead>
      <tbody>{Object.keys(names).map(k => <tr key={k} className={k === "blend" ? "font-bold" : ""}>
        <td className="text-left py-1">{names[k]}</td>
        {budgets.map(b => <td key={b}>{metrics[k]["top"+b].toFixed(2)}</td>)}
        <td>{metrics[k].mae?.toFixed(3) ?? "—"}</td>
        <td>{metrics[k].crps?.toFixed(3) ?? "—"}</td>
        <td>{metrics[k].coverage80 == null ? "—" : Math.round(metrics[k].coverage80*100)+"%"}</td>
      </tr>)}</tbody>
    </table></div>
    <p>Across {report.folds.length} retrospective tests, the new count model had lower distribution error than the v2 regression
      in {diagnostics.paired.crps.wins}. The same exams informed model development, so the next paper is the independent check.</p>
    <p>Top columns count questions covered per paper with shared credit for ties. Lower mean absolute error (MAE)
      and distribution error (CRPS) are better. The last column measures how often observed counts fell in the 80% interval.</p>
    <table className="w-full text-right">
      <thead><tr><th className="text-left">Top 10 by cycle</th><th>New</th><th>Robust</th><th>Joint</th><th>Mean</th><th>Appearance</th></tr></thead>
      <tbody>{report.folds.map(f => <tr key={f.cycle}><td className="text-left">{f.cycle}</td>
        <td>{f[level].blend.toFixed(1)}</td><td>{f[level].log.toFixed(1)}</td><td>{f[level].stack.toFixed(1)}</td><td>{f[level].mean.toFixed(1)}</td><td>{f[level].appearance.toFixed(1)}</td></tr>)}</tbody>
    </table>
    <p>Top 10 selections had {Math.round(diagnostics.top10.jaccard*100)}% average overlap between successive forecasts
      using weighted Jaccard similarity. Across five probability bands, the average gap between predicted and observed
      appearance rates was {(diagnostics.ece*100).toFixed(1)} percentage points, weighted by sample size.</p>
    <p>The previous joint model simulates {report.draws_per_variant.toLocaleString()} papers of 150 slots, including unresolved slots.
      Its ensemble weights are {Math.round(report.weights.all*100)}% equal history, {Math.round(report.weights.decay*100)}% recent emphasis
      and {Math.round(report.weights.regime*100)}% matching marking rules. Each fold learns from earlier cycles only.</p>
    <p>As of {report.as_of} · input {report.inputs.slice(0,10)} · {events.sources} dated sources on {events.topics} current
      affairs themes in the prior year. Event coverage is too sparse to use for prediction.</p>
  </details></>;
}
