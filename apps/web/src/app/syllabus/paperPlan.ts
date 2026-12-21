export type Topic = {
  trend: number;
  pooled: number;
  robust: number;
  previous: number;
  expected: number;
  zero: number;
  three_plus: number;
  intervals: Record<string, [number, number]>;
  historical: number;
};
type Mastery = { attempts: number; shrunk_mastery: number; ci_high_80: number; penalized_rate: number; observations: number; mock: boolean };
type Level = "unit" | "subtopic";
type Comparison = { blend: number; log: number; panel: number; stack: number; mean: number; appearance: number };
const rankingFields = {
  mean: "historical", trend_only: "trend", reconciled: "pooled", blend: "expected", log: "robust",
} as const;
export function yieldField(report: PaperReport, level: Level) {
  return level === "subtopic" ? rankingFields[report.static_choice] : "historical";
}
export type PaperReport = {
  static_choice: keyof typeof rankingFields;
  version: number;
  v5?: {
    metrics: Record<"A" | "B", { top30: number; unit_energy: number; crps: number }>;
    plan: Record<"A" | "B", { capture100: number; score: number; worst_regret: number }>;
    gates: Record<string, boolean>;
  };
  v4?: {
    gates: boolean[];
    decisions: Record<string, Record<string, { score: number; regret: number }>>;
    draws: number;
    metrics: Record<string, Record<string, number>>;
    plan: { hours: Record<Level | 'subject', Record<string, number>>; score: number } | null;
  };
  classification: {all: Record<string,{scored:number;accepted:number;profile_hits:number;model_hits:number;accepted_hits:number}>};
  forecast: Record<Level, Record<string, Topic>> & {subject: Record<string, Omit<Topic, "historical">>};
  mastery: Record<Level, Record<string, Mastery>>;
  parents: Record<string, string>;
  scenarios: Record<Level, Record<string, string>>;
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
  metrics: Record<Level | "subject" | "static", Record<string, Record<string, number>>>;
};

export type Effort = "Small" | "Medium" | "Large";
const cost = { Small: 0.5, Medium: 1, Large: 2 };
export function defaultEffort(unit: string, breadth: number): Effort {
  if (unit.startsWith("MA_")) return "Small";
  if (unit.startsWith("CA_") || unit === "GEO_WORLD_MAPPING" || breadth >= 5) return "Large";
  if (breadth <= 2) return "Small";
  return "Medium";
}

type Score = { mean: number; variance: number };
function score(correct: number, loss: number, penalty: number): Score {
  const penalized = (1 - correct) * loss;
  const mean = correct + penalized * penalty;
  return { mean, variance: Math.max(0, correct + penalized * penalty ** 2 - mean ** 2) };
}

// Normal approximation conditional on each paper. Evaluate the smaller tail
// directly so a low starting chance still distinguishes competing allocations.
function chance(mean: number, variance: number, target: number) {
  if (variance <= 0) return Number(mean >= target);
  const z = (mean - target) / Math.sqrt(variance);
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const tail = Math.exp(-z*z/2) / Math.sqrt(2*Math.PI) * t *
    (0.31938153 + t*(-0.356563782 + t*(1.781477937 + t*(-1.821255978 + t*1.330274429))));
  return z >= 0 ? 1 - tail : tail;
}

function paperScores(report: PaperReport, level: Level) {
  const decode = (data: string) => Uint8Array.from(atob(data), c => c.charCodeAt(0));
  const counts = new Map<string, Uint8Array>();
  const units = new Map(Object.entries(report.scenarios.unit).map(([id, data]) => [id, decode(data)]));
  const size = units.values().next().value!.length;
  const remaining = new Int16Array(size).fill(150);
  for (const column of units.values()) {
    for (let i = 0; i < size; i++) remaining[i] -= column[i];
  }
  const means = new Float64Array(size);
  const variances = new Float64Array(size);
  function add(stats: Mastery, column: Uint8Array) {
    const base = score(stats.shrunk_mastery, stats.penalized_rate ?? 1, report.penalty);
    for (let i = 0; i < size; i++) {
      means[i] += column[i] * base.mean;
      variances[i] += column[i] * base.variance;
    }
  }
  if (level === "subtopic") {
    for (const [key, parent] of Object.entries(report.parents)) {
      const column = decode(report.scenarios.subtopic[key]);
      const residual = units.get(parent)!;
      for (let i = 0; i < size; i++) residual[i] -= column[i];
      counts.set(key, column);
      add(report.mastery.subtopic[key], column);
    }
  }
  // Include unselected topics, current affairs, and unit-only questions exactly once.
  for (const [key, column] of units) {
    if (level === "unit") counts.set(key, column);
    add(report.mastery.unit[key], column);
  }
  // Unclassified slots earn no topic-specific lift. Use the same prior as an unseen unit.
  for (let i = 0; i < size; i++) {
    if (remaining[i] < 0) throw new Error("Forecast exceeds 150 questions");
    means[i] += .5 * remaining[i];
    variances[i] += .25 * remaining[i];
  }
  return { means, variances, counts };
}

type Options = { target?: number; effort?: Record<string, Effort> };
export function studyPlan(report: PaperReport, level: Level, keys: string[],
  hours: number, learning: number, cautious: boolean, includeUnknown: boolean, options: Options = {}) {
  const plan = new Map<string, {hours: number; marks: number}>();
  const target = options.target;
  const papers = target === undefined ? null : paperScores(report, level);
  const field = yieldField(report, level);
  const candidates = [...new Set(keys)].flatMap(key => {
    const stats = report.mastery[level][key];
    if (!stats.attempts && !includeUnknown) return [];
    const topic = report.forecast[level][key];
    const expected = stats.penalized_rate === undefined ? topic.expected : topic[field];
    const yieldQ = cautious ? Math.min(expected, topic.historical) : expected;
    const accuracy = stats.shrunk_mastery;
    const gap = 1 - (cautious ? stats.ci_high_80 : accuracy);
    const rate = Math.min(1, learning / cost[options.effort?.[key] ?? "Medium"]);
    const loss = stats.penalized_rate ?? 1;
    const column = papers?.counts.get(key);
    const count = column ? column.reduce((a,b) => a+b, 0) / column.length : yieldQ;
    if (!count || gap <= 0 || !rate) return [];
    return [{ key, accuracy, gap, rate, loss, count, column }];
  });

  function probability(column?: Uint8Array, delta?: Score, commit = false) {
    if (!papers || target === undefined) return;
    const { means, variances } = papers;
    let total = 0;
    for (let i = 0; i < means.length; i++) {
      const mean = means[i] + (column && delta ? column[i] * delta.mean : 0);
      const variance = variances[i] + (column && delta ? column[i] * delta.variance : 0);
      if (commit) {
        means[i] = mean;
        variances[i] = variance;
      }
      total += chance(mean, variance, target);
    }
    return total / means.length;
  }

  const before = probability();
  let after = before;
  for (let i = 0; i < hours && candidates.length; i++) {
    let best;
    for (const item of candidates) {
      const change = item.gap * item.rate;
      const current = score(item.accuracy, item.loss, report.penalty);
      const next = score(item.accuracy + change, item.loss, report.penalty);
      const delta = {mean: change * (1 - item.loss * report.penalty), variance: next.variance - current.variance};
      const gain = item.count * delta.mean;
      const priority = probability(item.column, delta) ?? gain;
      if (!best || priority > best.priority || (priority === best.priority && gain > best.gain))
        best = { item, change, gain, priority, delta };
    }
    if (!best || (after !== undefined && best.priority < after)) break;
    const {item, change, gain, delta} = best;
    const row = plan.get(item.key) ?? {hours: 0, marks: 0};
    row.hours++;
    row.marks += gain;
    plan.set(item.key, row);
    item.accuracy += change;
    item.gap -= change;
    after = probability(item.column, delta, true);
  }
  return { plan, before, after };
}

export function allocate(...args: Parameters<typeof studyPlan>) {
  return studyPlan(...args).plan;
}
