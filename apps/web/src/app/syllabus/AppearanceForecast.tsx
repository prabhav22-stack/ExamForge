import { ChartNoAxesColumn, Clock3, Search, Target, X } from "lucide-react";
import styles from "./forecast.module.css";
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
  const validation = data.appearance_validation[level];
  const [subject, setSubject] = useState("");
  const [unit, setUnit] = useState("");
  const [query, setQuery] = useState("");
  const [view, setMode] = useState("appearance");
  const report = data.paper_model && [3,4].includes(data.paper_model.version) ? data.paper_model : null;
  const mode = report ? view : "appearance";
  const selected = data.units.find(u => u.unit_id === unit);
  const names = new Map(data.subjects.map(s => [s.subject_id, s.subject_name]));
  const units = new Map(data.units.map(u => [u.unit_id, u.unit_name]));

  const rows = (level === "unit" ? data.units : data.subtopics)
    .filter(r => level === "unit" || r.subject_id !== "CURRENT_AFFAIRS")
    .filter(r => (!subject || r.subject_id === subject) && (!unit || r.unit_id === unit))
    .filter(r => [r.subtopic_name, units.get(r.unit_id), names.get(r.subject_id), r.study_concepts?.map(c=>c.concept).join(" ")]
      .join(" ").toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a, b) => b.probability - a.probability || b.mean - a.mean);

  const reset = () => { setSubject(""); setUnit(""); setQuery(""); };
  const filtered = Boolean(subject || query || unit);
  const views = [
    { id: "appearance", icon: Target, label: "Most likely" },
    { id: "counts", icon: ChartNoAxesColumn, label: "Question counts" },
    { id: "plan", icon: Clock3, label: "Plan my time" },
  ];
  return (
    <section className={styles.forecast}>
      <div className="ef-surface">
        <div className={styles.tools}>
          {report && <div className={styles.views} role="group" aria-label="Forecast view">
            {views.map(({id, icon: Icon, label}) =>
              <button key={id} aria-pressed={mode === id} onClick={() => setMode(id)}>
                <Icon size={17} aria-hidden />{label}
              </button>)}
          </div>}
          <p className="text-sm text-[var(--ef-muted)]">
            {mode === "plan" ? "Choose your available hours. Your practice results help decide where to spend them."
              : mode === "counts" ? "Compare how many questions each topic might get. These are experimental averages, so the actual paper can differ."
              : "Each percentage estimates the chance of at least one question. Treat close scores as equal priorities."}
          </p>
          {!report && <p className="text-sm">Question counts and time planning are currently unavailable.</p>}
          {mode === "appearance" && validation.average.calibrated.brier >= validation.average.base_rate.brier &&
            <p className="text-sm">Past tests found little difference between topics. Use these rankings cautiously.</p>}
          <div className={styles.filters}>
            <label className={styles.search}><Search size={17} aria-hidden />
              <input type="search" aria-label="Search forecasts" placeholder="Search topics or keywords" value={query}
                onChange={e => setQuery(e.target.value)} />
            </label>
            <select aria-label="Forecast subject" value={subject} onChange={e => {setSubject(e.target.value); setUnit(""); if (e.target.value === "CURRENT_AFFAIRS") setLevel("unit");}}>
              <option value="">All subjects</option>
              {data.subjects.map(s => <option key={s.subject_id} value={s.subject_id}>{s.subject_name}</option>)}
            </select>
            <div className={styles.toggle} role="group" aria-label="Topic detail">
              {(["unit","subtopic"] as const).map(l =>
                <button key={l} aria-pressed={level===l} onClick={() => {setLevel(l); setUnit(""); if (l === "subtopic" && subject === "CURRENT_AFFAIRS") setSubject("");}}>
                  {l === "unit" ? "Units" : "Subtopics"}
                </button>)}
            </div>
          </div>
          {level === "subtopic" && <p className="text-sm text-[var(--ef-muted)]">Static subjects only. <button className="underline" onClick={() => {reset(); setSubject("CURRENT_AFFAIRS"); setLevel("unit");}}>See Current Affairs by unit</button></p>}
          {selected && <div>
            <button className="ef-btn-secondary" onClick={() => setUnit("")}>{selected.unit_name} <X size={15} aria-label="Remove unit filter" /></button>
            {!!selected.study_concepts?.length && <details><summary>Other questions from this unit</summary>
              {selected.study_concepts.map(c => <p key={c.question_id}>{c.concept} ({c.question_id})</p>)}
            </details>}
          </div>}
        </div>
        <PaperTable rows={rows} report={report} mode={mode} level={level} cycles={data.cycles}
          names={names} units={units} busy={busy} drill={drill} reset={filtered ? reset : undefined}
          select={id => {setUnit(id); setLevel("subtopic"); setQuery("");}} />
      </div>
      <ForecastAudit data={data} level={level}/>
    </section>
  );
}

export function ForecastAudit({data, level}: {data: ForecastData; level: Level}) {
  const validation = data.appearance_validation[level];
  const names = new Map(data.subjects.map(s => [s.subject_id, s.subject_name]));
  const report = data.paper_model && [3,4].includes(data.paper_model.version) ? data.paper_model : null;
  return (
      <details className={styles.audit}>
        <summary>How the forecast works · {data.usable.toLocaleString()} past questions</summary>
        <div className="space-y-4 mt-4">
        {report && <PaperAudit report={report} level={level} names={names} />}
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
      </details>
  );
}
