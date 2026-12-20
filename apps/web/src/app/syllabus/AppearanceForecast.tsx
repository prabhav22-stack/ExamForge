import { useState } from "react";
import type { PaperReport } from "./paperPlan";
import { PaperAudit } from "./PaperAudit";
import { PaperTable } from "./PaperTable";

type Level = "unit" | "subtopic";
export type Prediction = {
  subject_id: string;
  unit_id: string;
  unit_name?: string;
  subtopic_id?: string;
  subtopic_name?: string;
  mean: number;
  probability: number;
  study_concepts?: {question_id: string; concept: string}[];
  hit_history: number[];
  omit_low: number;
  omit_high: number;
};
type Score = { brier: number; top_hits: number; top_questions: number };
type Band = { start: number; samples: number; predicted: number; observed: number };
type Validation = { calibration: Band[]; budget: number; folds: unknown[]; average: Record<string, Score> };
export type ForecastData = {
  paper_model?: PaperReport | null;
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
  const [mode, setMode] = useState("appearance");
  const report = data.paper_model?.version === 3 ? data.paper_model : null;
  const joint = mode !== "appearance" && report;
  const names = new Map(data.subjects.map(s => [s.subject_id, s.subject_name]));
  const units = new Map(data.units.map(u => [u.unit_id, u.unit_name]));
  const validation = data.appearance_validation[level];
  const rows = (level === "unit" ? data.units : data.subtopics)
    .filter(r => (!subject || r.subject_id === subject) && (!unit || r.unit_id === unit))
    .filter(r => [r.subtopic_name, units.get(r.unit_id), names.get(r.subject_id), r.study_concepts?.map(c=>c.concept).join(" ")]
      .join(" ").toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a, b) => b.probability - a.probability || b.mean - a.mean);

  return (
    <section className="space-y-4">
      <div className="ef-surface p-5 space-y-3">
        <h2 className="text-xl font-bold">{joint ? mode === "plan" ? "Study hours by topic" : "Expected questions per paper" : "Chance of at least one question"}</h2>
        {report ? <div className="flex flex-wrap gap-2">
          {Object.entries({appearance:"Appearance", counts:"Question yield · experimental", plan:"Study scenario"}).map(([key,label]) =>
            <button key={key} aria-pressed={mode === key} className={mode === key ? "ef-btn-primary" : "ef-btn-secondary"}
              onClick={() => setMode(key)}>{label}</button>)}
        </div> : <p className="text-sm">The question yield snapshot is missing or out of date. Appearance estimates remain available.</p>}
        {report && <PaperAudit report={report} level={level} names={names} />}
        {joint && joint.metrics[level].blend.brier > validation.average.calibrated.brier &&
          <p className="text-sm font-medium">For predicting whether a topic appears, the calibrated appearance model was more accurate.
            Its Brier score was {validation.average.calibrated.brier.toFixed(3)} versus {joint.metrics[level].blend.brier.toFixed(3)} for the count model.
            Use the experimental counts as a rough guide.</p>}
        <p className="text-sm text-[var(--ef-muted)]">
          Estimates use {data.usable.toLocaleString()} usable PYQs across {data.cycles.length} cycles.
          Each 70th paper carries half weight. Small differences in rank are uncertain.
          Current affairs estimates apply to themes, not specific events.
        </p>
        <details className="text-sm">
          <summary className="cursor-pointer font-semibold">Question classification audit</summary>
          {report && <>
            <p>We tested new label suggestions on later cycles using only earlier papers for training.
              Agreement is measured against the current reviewed labels. The classifier can stop at a broader level or abstain.</p>
            <div className="overflow-x-auto"><table className="w-full text-left">
              <thead><tr><th>Level</th><th>Profile only</th><th>Best guess</th><th>Suggested</th><th>Agreed</th></tr></thead>
              <tbody>{["subject","unit","subtopic"].map(k=>{
                const v = report.classification.all[k+"_id"];
                return <tr key={k}><td>{k}</td><td>{percent(v.profile_hits/v.scored)}</td><td>{percent(v.model_hits/v.scored)}</td>
                  <td>{v.accepted}/{v.scored}</td><td>{v.accepted ? percent(v.accepted_hits/v.accepted) : "n/a"}</td></tr>;
              })}</tbody>
            </table></div>
            <p>Only the last column excludes abstentions. Questions with no reviewed subtopic are excluded from subtopic scoring.</p>
          </>}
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
        {unit && data.units.find(r=>r.unit_id===unit)?.study_concepts?.length ? (
          <aside className="text-sm"><strong>Also tested in this unit</strong>
            {data.units.find(r=>r.unit_id===unit)?.study_concepts?.map(c=><p key={c.question_id}>{c.concept} ({c.question_id})</p>)}
            <p>These questions contribute to the unit total only.</p></aside>
        ) : null}
        {unit && <button className="ef-btn-secondary" onClick={() => setUnit("")}>Clear unit filter · {units.get(unit)} ×</button>}
        {!joint && validation.average.calibrated && validation.average.calibrated.brier >= validation.average.base_rate.brier && (
          <p className="text-sm font-medium">A common probability for all {level}s scored as well or better in past tests.
            Use past question counts to compare volume and open a unit for finer priorities.</p>
        )}
        <details className="text-sm">
          <summary className="cursor-pointer font-semibold">How accurate are the appearance probabilities?</summary>
          <p className="my-3">Across all subjects, each of {validation.folds.length} later cycles was predicted using only earlier papers.
            Lower Brier scores mean better probability estimates. Hits count distinct {level}s in the top {validation.budget}.
            Questions count all matching PYQs. Ties share credit.</p>
          <div className="overflow-x-auto"><table className="w-full text-left">
            <thead><tr><th>Method</th><th>Brier</th><th>Hits</th><th>Questions</th></tr></thead>
            <tbody>{Object.entries(validation.average).map(([key, score]) =>
              <tr key={key}><td className="py-1">{({calibrated: "Calibrated forecast", pooled: "Original forecast", base_rate: "Common hit rate", poisson: "Mean count (Poisson)", frequency: "Hit rate", jeffreys: "Smoothed hit rate"} as Record<string,string>)[key]}</td>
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
          <p className="mt-3">The model combines appearances and counts, then adjusts the spread using earlier forecast errors.
            The range shows how the estimate changes when one cycle is omitted. It is a sensitivity check, not a confidence interval.</p>
        </details>
      </div>
      {joint ? <PaperTable rows={rows} level={level} report={joint} cycles={data.cycles} names={names}
        planning={mode === "plan"} busy={busy} drill={drill}
        select={id => {setUnit(id); setLevel("subtopic"); setQuery("");}} /> :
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
                {r.study_concepts?.map(c=><p className="text-xs" key={c.question_id}>{c.concept} ({c.question_id})</p>)}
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
      </div>}
    </section>
  );
}
