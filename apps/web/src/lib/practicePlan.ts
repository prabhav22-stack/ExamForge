import type { PoolCount } from "./types";

export function countMatches(rows: PoolCount[], subjects: string[], branches: string[],
  units: string[], facet: string, watchlist: boolean) {
  const filter = facet.toLowerCase();
  let matches = 0;
  for (const [subject, branch, unit, value, total, confusing] of rows) {
    if (subjects.length && !subjects.includes(subject)) continue;
    if (branches.length && !branches.includes(branch)) continue;
    if (units.length && !units.includes(unit)) continue;
    if (filter !== "all" && value.toLowerCase() !== filter) continue;
    matches += watchlist ? confusing : total;
  }
  return matches;
}

export function wholeNumber(value: string, max: number) {
  const n = Number(value);
  return /^\d+$/.test(value) && n >= 1 && n <= max ? n : 0;
}

export function clockLabel(seconds: number) {
  const minutes = Math.floor(seconds / 60);
  return seconds % 60 ? `${minutes} min ${seconds % 60} sec` : `${minutes} min`;
}
