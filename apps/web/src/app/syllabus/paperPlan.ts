export type Topic = {
  robust: number;
  previous: number;
  expected: number;
  zero: number;
  three_plus: number;
  intervals: Record<string, [number, number]>;
  historical: number;
};
type Mastery = { attempts: number; shrunk_mastery: number; ci_high_80: number };
type Level = "unit" | "subtopic";
type Comparison = { blend: number; log: number; panel: number; stack: number; mean: number; appearance: number };
export type PaperReport = {
  version: number;
  classification: {all: Record<string,{scored:number;accepted:number;profile_hits:number;model_hits:number;accepted_hits:number}>};
  forecast: Record<Level, Record<string, Topic>> & {subject: Record<string, Omit<Topic, "historical">>};
  mastery: Record<Level, Record<string, Mastery>>;
  penalty: number;
  as_of: string;
  inputs: string;
  draws_per_variant: number;
  target: string;
  weights: Record<string, number>;
  diagnostics: Record<Level, {paired: {crps: {wins: number}}; ece: number; top10: {wins: number; jaccard: number}}>;
  events: Record<string, { sources: number; topics: number; cutoff: string }>;
  evidence: Record<string, {theme: string; questions: string[]; cycles: string[]}[]>;
  folds: (Record<Level, Comparison> & { cycle: string })[];
  metrics: Record<Level | "subject", Record<string, Record<string, number>>>;
};

// Each hour closes the same fraction of the remaining accuracy gap. For
// separable diminishing returns, taking the best next hour is optimal.
export function allocate(report: PaperReport, level: Level, keys: string[],
  hours: number, learning: number, cautious: boolean, includeUnknown: boolean) {
  const plan = new Map<string, {hours: number; marks: number}>();
  const options = keys.flatMap(key => {
    const stats = report.mastery[level][key];
    if (!stats.attempts && !includeUnknown) return [];
    const topic = report.forecast[level][key];
    const yieldQ = cautious ? Math.min(topic.expected, topic.historical) : topic.expected;
    const accuracy = cautious ? stats.ci_high_80 : stats.shrunk_mastery;
    const gain = yieldQ * (1 - accuracy) * (1 - report.penalty) * learning;
    return gain > 0 ? [{key, gain}] : [];
  });
  for (let i = 0; i < hours && options.length; i++) {
    const best = options.reduce((a, b) => a.gain >= b.gain ? a : b);
    const item = plan.get(best.key) ?? {hours: 0, marks: 0};
    item.hours++;
    item.marks += best.gain;
    plan.set(best.key, item);
    best.gain *= 1 - learning;
  }
  return plan;
}
