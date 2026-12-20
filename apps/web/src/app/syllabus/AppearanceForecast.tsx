import { useState } from "react";

type Level = "unit" | "subtopic";
type Prediction = {
  subject_id: string;
  unit_id: string;
  unit_name?: string;
  subtopic_id?: string;
  subtopic_name?: string;
  mean: number;
  probability: number;
  hit_history: number[];
  omit_low: number;
  omit_high: number;
};
type Score = { brier: number; top_hits: number; top_questions: number };
type Band = { start: number; samples: number; predicted: number; observed: number };
type Validation = { calibration: Band[]; budget: number; folds: unknown[]; average: Record<string, Score> };
export type ForecastData = {
  subjects: { subject_id: string; subject_name: string }[];
  units: Prediction[];
  subtopics: Prediction[];
  cycles: string[];
  usable: number;
  audit: Record<string, number>;
  appearance_validation: Record<Level, Validation>;
};

const percent = (p: number) => Math.round(p * 100) + "%";

export function AppearanceForecast({ data, drill, busy }: {
  data: ForecastData;
  drill: (id: string, subject: string, level: Level) => void;
  busy: boolean;
}) {
  const [level, setLevel] = useState<Level>("subtopic");
  const [subject, setSubject] = useState("");
  const [unit, setUnit] = useState("");
  const [query, setQuery] = useState("");
  const names = new Map(data.subjects.map(s => [s.subject_id, s.subject_name]));
  const units = new Map(data.units.map(u => [u.unit_id, u.unit_name]));
  const validation = data.appearance_validation[level];
  const rows = (level === "unit" ? data.units : data.subtopics)
    .filter(r => (!subject || r.subject_id === subject) && (!unit || r.unit_id === unit))
    .filter(r => [r.subtopic_name, units.get(r.unit_id), names.get(r.subject_id)]
      .join(" ").toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a, b) => b.probability - a.probability || b.mean - a.mean);

  return (
    <section className="space-y-4">
      <div className="ef-surface p-5 space-y-3">
        <h2 className="text-xl font-bold">Chance of at least one question</h2>
        <p className="text-sm text-[var(--ef-muted)]">
          Estimates use {data.usable.toLocaleString()} usable PYQs across {data.cycles.length} cycles.
          Each 70th paper carries half weight. Small differences in rank are uncertain.
          Current affairs estimates apply to themes, not specific events.
        </p>
        <details className="text-sm">
          <summary className="cursor-pointer font-semibold">Question classification audit</summary>
          <p className="mt-2">
            Of the {data.usable.toLocaleString()} questions included, {data.audit.corrections ?? 0} had a label updated.
            We moved {data.audit.to_ca ?? 0} into current affairs and {data.audit.from_ca ?? 0} into static subjects.
            Current affairs includes schemes, appointments and dated economic figures.
            A news reference alone can still test a static concept.
          </p>
          <p className="mt-2">
            {data.audit.missing_topic ?? 0} questions count toward a unit only.
            We excluded {data.audit.outside_taxonomy ?? 0} general knowledge questions that did not fit the syllabus categories,
            along with cancelled, deleted, held and unusable questions.
          </p>
        </details>
        <div className="flex flex-wrap gap-2">
          {(["unit", "subtopic"] as const).map(l =>
            <button key={l} aria-pressed={level === l} className={level === l ? "ef-btn-primary" : "ef-btn-secondary"}
              onClick={() => { setLevel(l); setUnit(""); setQuery(""); }}>
              {l === "unit" ? "Units" : "Subtopics"}
            </button>)}
          <select aria-label="Forecast subject" className="max-w-full px-3 py-2 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-sm" value={subject}
            onChange={e => { setSubject(e.target.value); setUnit(""); }}>
            <option value="">All subjects</option>
            {data.subjects.map(s => <option key={s.subject_id} value={s.subject_id}>{s.subject_name}</option>)}
          </select>
          <input className="max-w-full px-3 py-2 rounded-xl bg-[var(--st-background-color)] border border-[var(--ef-line)] text-sm" aria-label="Search forecasts" placeholder="Search topics"
            value={query} onChange={e => setQuery(e.target.value)} />
        </div>
        {unit && <button className="ef-btn-secondary" onClick={() => setUnit("")}>Clear unit filter · {units.get(unit)} ×</button>}
        {validation.average.pooled && validation.average.pooled.brier >= validation.average.base_rate.brier && (
          <p className="text-sm font-medium">A common probability for all {level}s scored as well or better in past tests.
            Use past question counts to compare volume and open a unit for finer priorities.</p>
        )}
        <details className="text-sm">
          <summary className="cursor-pointer font-semibold">How accurate were the forecasts?</summary>
          <p className="my-3">Across all subjects, each of {validation.folds.length} later cycles was predicted using only earlier papers.
            Lower Brier scores mean better probability estimates. Hits count distinct {level}s in the top {validation.budget}.
            Questions count all matching PYQs. Ties share credit.</p>
          <div className="overflow-x-auto"><table className="w-full text-left">
            <thead><tr><th>Method</th><th>Brier</th><th>Hits</th><th>Questions</th></tr></thead>
            <tbody>{Object.entries(validation.average).map(([key, score]) =>
              <tr key={key}><td className="py-1">{({pooled: "72nd forecast", base_rate: "Common hit rate", poisson: "Mean count (Poisson)", frequency: "Hit rate", jeffreys: "Smoothed hit rate"} as Record<string,string>)[key]}</td>
                <td>{score.brier.toFixed(3)}</td><td>{score.top_hits.toFixed(2)}</td><td>{score.top_questions.toFixed(1)}</td></tr>)}</tbody>
          </table></div>
          <h3 className="mt-4 font-semibold">Predicted vs observed appearances</h3>
          <p className="my-2">Each prediction covers one {level} in one held-out cycle. Predictions from the same paper can be correlated.</p>
          <div className="overflow-x-auto"><table className="w-full text-left">
            <thead><tr><th>Band</th><th>Predictions</th><th>Mean chance</th><th>Observed</th></tr></thead>
            <tbody>{validation.calibration.map(b => <tr key={b.start}>
              <td>{b.start}–{b.start + 20}%</td><td>{b.samples}</td>
              <td>{percent(b.predicted)}</td><td>{percent(b.observed)}</td>
            </tr>)}</tbody>
          </table></div>
          <p className="mt-3">The model averages estimates from repeat appearances and question counts.
            The range shows how the estimate changes when one cycle is omitted. It is a sensitivity check, not a confidence interval.</p>
        </details>
      </div>
      <div className="ef-surface overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="text-xs text-[var(--ef-muted)]"><tr>
            {["Rank", level === "unit" ? "Unit" : "Subtopic", "Chance", "Omit one cycle", "Past Q / paper", "Practice"].map(h =>
              <th className="px-3 py-3" key={h}>{h}</th>)}
          </tr></thead>
          <tbody>{rows.map((r, i) =>
            <tr key={r.subtopic_id ?? r.unit_id} className="border-t border-[var(--ef-line)]">
              <td className="px-3">{i + 1}</td>
              <td className="min-w-56 px-3 py-3">
                <div className="text-xs text-[var(--ef-muted)]">{names.get(r.subject_id)}</div>
                {level === "unit" ? <button className="text-left font-semibold hover:underline"
                  onClick={() => { setUnit(r.unit_id); setLevel("subtopic"); setQuery(""); }}>{r.unit_name} ›</button>
                  : <strong>{r.subtopic_name}</strong>}
                <div className="text-xs text-[var(--ef-muted)]">{r.hit_history.reduce((a,b) => a+b,0)} / {data.cycles.length} weighted cycles</div>
              </td>
              <td className="px-3 font-bold tabular-nums">{percent(r.probability)}
                <div className="mt-1 h-1 w-16 rounded bg-[var(--ef-wash)]"><div className="h-full rounded bg-indigo-400" style={{width: percent(r.probability)}} /></div></td>
              <td className="px-3 whitespace-nowrap">{percent(r.omit_low)} – {percent(r.omit_high)}</td>
              <td className="px-3">{r.mean.toFixed(2)}</td>
              <td className="px-3"><button className="ef-btn-secondary" disabled={busy}
                onClick={() => drill(r.subtopic_id ?? r.unit_id, r.subject_id, level)}>Drill</button></td>
            </tr>)}</tbody>
        </table>
        {!rows.length && <p className="p-4">No matches. Try a broader search or clear the filters.</p>}
      </div>
    </section>
  );
}
