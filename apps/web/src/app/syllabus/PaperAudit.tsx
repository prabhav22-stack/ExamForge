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
  const candidate = report.v4;
  const research = report.v5;
  return <>
    {research && <details className="ef-surface p-4 space-y-3 text-sm">
      <summary className="cursor-pointer font-semibold">V5 experiment · {Object.values(research.gates).filter(Boolean).length} of 4 checks passed</summary>
      <p>Across five backtests, B covered more questions per study hour but made less accurate forecasts. Your plan is unchanged.</p>
      <table className="w-full text-right">
        <thead><tr><th className="text-left">Measure</th><th>V5-A</th><th>V5-B</th></tr></thead>
        <tbody>{([
          ["Top 30 questions covered", research.metrics.A.top30, research.metrics.B.top30],
          ["Unit energy score ↓", research.metrics.A.unit_energy, research.metrics.B.unit_energy],
          ["Subtopic CRPS ↓", research.metrics.A.crps, research.metrics.B.crps],
          ["Questions per 100 h", research.plan.A.capture100, research.plan.B.capture100],
          ["Simulated marks · 250 h", research.plan.A.score, research.plan.B.score],
          ["Worst regret ↓", research.plan.A.worst_regret, research.plan.B.worst_regret],
        ] as const).map(([label,a,b]) => <tr key={label}><td className="text-left">{label}</td><td>{a.toFixed(3)}</td><td>{b.toFixed(3)}</td></tr>)}</tbody>
      </table>
      <p className="text-xs text-[var(--ef-muted)]">↓ Lower is better. These simulations use assumed learning rates and do not predict your score.</p>
      <a href="/guide?prompt=Explain+the+V5+paper+forecast" className="ef-tutor-link">Explain with Study Tutor ↗</a>
    </details>}
    {candidate && <details className="text-sm space-y-3">
      <summary className="cursor-pointer font-semibold">Version 4 study simulation · {candidate.gates.filter(Boolean).length} of 6 checks passed</summary>
      <p>Version 4 is experimental. Your current planner stays unchanged. Each comparison uses five past exam cycles and only earlier papers for training.</p>
      <ul className="grid gap-2 sm:grid-cols-2">
        {["Repeatable results", "Label accuracy under shifts", "Question coverage", "Prediction intervals and speed", "Study plan performance", "Changes in study effort"].map((label, i) =>
          <li key={label} className="flex justify-between gap-2 rounded border p-2">
            <span>{label}</span><strong>{candidate.gates[i] ? "Passed" : "Failed"}</strong>
          </li>)}
      </ul>
      <table className="w-full text-right tabular-nums">
        <caption className="text-left mb-2">Average questions covered by top subtopics and estimated marks after 250 hours</caption>
        <thead><tr><th className="text-left">Model</th><th>Top 30</th><th>Top 50</th><th>Marks</th></tr></thead>
        <tbody>{Object.entries({v3: "Version 3", mean: "Historical mean", robust: "Robust trend", v4: "Version 4"}).map(([id, label]) =>
          <tr key={id}><th scope="row" className="text-left py-1 font-medium">{label}</th>
            <td>{candidate.metrics[id].subtopic_top30.toFixed(1)}</td>
            <td>{candidate.metrics[id].subtopic_top50.toFixed(1)}</td>
            <td>{candidate.decisions["250"][id].score.toFixed(1)}</td>
          </tr>)}</tbody>
      </table>
      <p>Example allocation for a 250-hour budget, assuming 50% starting accuracy across the syllabus. The model balances average marks with results on the weakest 10% of simulated papers.</p>
      {candidate.plan && <table className="w-full text-right">
        <thead><tr><th className="text-left">Subject</th><th>Hours</th></tr></thead>
        <tbody>{Object.entries(candidate.plan.hours.subject).map(([id,hours]) =>
          <tr key={id}><td className="text-left">{subjects.get(id) ?? id}</td><td>{hours.toFixed(1)}</td></tr>)}</tbody>
      </table>}
    </details>}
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
