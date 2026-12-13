"use client";

export function AreaLineChart({
  points,
  yMax = 105,
  ySuffix = "%",
  color = "#818CF8",
}: {
  points: { label: string; value: number; note?: string }[];
  yMax?: number;
  ySuffix?: string;
  color?: string;
}) {
  if (!points.length) return null;
  const w = 640;
  const h = 210;
  const padL = 38;
  const padR = 12;
  const padT = 14;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxVal = Math.max(yMax, ...points.map((p) => p.value), 1);

  const coords = points.map((p, i) => {
    const x = padL + (points.length === 1 ? plotW / 2 : (i / (points.length - 1)) * plotW);
    const y = padT + plotH - (Math.max(0, p.value) / maxVal) * plotH;
    return { x, y, ...p };
  });

  const linePath = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const areaPath = `${linePath} L${coords[coords.length - 1].x.toFixed(1)},${(padT + plotH).toFixed(1)} L${coords[0].x.toFixed(1)},${(padT + plotH).toFixed(1)} Z`;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-52 overflow-visible">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = padT + plotH * (1 - t);
        const val = Math.round(maxVal * t);
        return (
          <g key={t}>
            <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="var(--ef-line)" strokeDasharray="3 3" />
            <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="10" fill="var(--ef-muted)">
              {val}
              {ySuffix}
            </text>
          </g>
        );
      })}
      <path d={areaPath} fill={color} fillOpacity="0.14" />
      <path d={linePath} fill="none" stroke={color} strokeWidth="2.8" strokeLinejoin="round" strokeLinecap="round" />
      {coords.map((c, i) => (
        <g key={i}>
          <circle cx={c.x} cy={c.y} r="4" fill={color}>
            <title>
              {c.label} · {c.value}
              {ySuffix}
              {c.note ? ` (${c.note})` : ""}
            </title>
          </circle>
          {(points.length <= 8 || i % Math.ceil(points.length / 6) === 0 || i === points.length - 1) && (
            <text x={c.x} y={h - 6} textAnchor="middle" fontSize="10" fill="var(--ef-muted)">
              {c.label.slice(0, 10)}
            </text>
          )}
        </g>
      ))}
    </svg>
  );
}

export function HorizontalBarChart({
  rows,
  xMax = 100,
  xSuffix = "%",
  defaultColor = "#34D399",
}: {
  rows: { label: string; value: number; note?: string; color?: string }[];
  xMax?: number;
  xSuffix?: string;
  defaultColor?: string;
}) {
  if (!rows.length) return null;
  const maxVal = Math.max(xMax, ...rows.map((r) => r.value), 1);
  return (
    <div className="space-y-2.5">
      {rows.map((r, i) => {
        const pct = Math.max(2, Math.round((r.value / maxVal) * 100));
        return (
          <div key={i} className="grid grid-cols-12 items-center gap-3 text-xs">
            <div className="col-span-4 sm:col-span-3 truncate text-[var(--st-text-color)] font-medium" title={r.label}>
              {r.label}
            </div>
            <div className="col-span-6 sm:col-span-7 h-5 rounded-md bg-[var(--ef-wash)] overflow-hidden">
              <div
                className="h-full rounded-md transition-all"
                style={{ width: `${pct}%`, background: r.color || defaultColor }}
                title={`${r.label}: ${r.value}${xSuffix}${r.note ? ` (${r.note})` : ""}`}
              />
            </div>
            <div className="col-span-2 text-right font-mono text-[var(--ef-muted)]">
              {r.value}
              {xSuffix}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ScatterPaceChart({
  points,
}: {
  points: { label: string; seconds: number; accuracy_pct: number; answers: number }[];
}) {
  if (!points.length) return null;
  const w = 640;
  const h = 210;
  const padL = 42;
  const padR = 16;
  const padT = 14;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxSec = Math.max(30, ...points.map((p) => p.seconds));

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-52 overflow-visible">
      {[0, 25, 50, 75, 100].map((v) => {
        const y = padT + plotH * (1 - v / 100);
        return (
          <g key={v}>
            <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="var(--ef-line)" strokeDasharray="3 3" />
            <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="10" fill="var(--ef-muted)">
              {v}%
            </text>
          </g>
        );
      })}
      {points.map((p, i) => {
        const x = padL + (p.seconds / maxSec) * plotW;
        const y = padT + plotH * (1 - Math.max(0, Math.min(100, p.accuracy_pct)) / 100);
        return (
          <circle key={i} cx={x} cy={y} r="6" fill="#818CF8" fillOpacity="0.88" stroke="#ffffff" strokeWidth="1">
            <title>
              {p.seconds.toFixed(1)}s · {p.accuracy_pct.toFixed(1)}% · {p.answers} answers
            </title>
          </circle>
        );
      })}
      <text x={padL + plotW / 2} y={h - 4} textAnchor="middle" fontSize="10" fill="var(--ef-muted)">
        Seconds per answer (0 – {Math.ceil(maxSec)}s)
      </text>
    </svg>
  );
}

const SERIES_COLORS = ["#818CF8", "#34D399", "#F59E0B", "#EC4899"];

export function MultiSeriesLineChart({
  seriesMap,
  targetLine,
  title,
}: {
  seriesMap: Record<string, { x: string; score: number }[]>;
  targetLine?: number | null;
  title?: string;
}) {
  const entries = Object.entries(seriesMap).filter(([, pts]) => pts.length > 0);
  if (!entries.length) return null;

  const allPts = entries.flatMap(([, pts]) => pts);
  const w = 680;
  const h = 230;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxY = Math.max(150, targetLine || 0, ...allPts.map((p) => p.score));

  return (
    <div className="space-y-2">
      {title && <div className="text-sm font-semibold">{title}</div>}
      <div className="flex flex-wrap gap-4 text-xs text-[var(--ef-muted)]">
        {entries.map(([name], idx) => (
          <span key={name} className="inline-flex items-center gap-1.5">
            <i className="w-2.5 h-2.5 rounded-full inline-block" style={{ background: SERIES_COLORS[idx % SERIES_COLORS.length] }} />
            {name}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-56 overflow-visible">
        {[0, 50, 100, 150].map((v) => {
          const y = padT + plotH * (1 - v / maxY);
          return (
            <g key={v}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="var(--ef-line)" strokeDasharray="3 3" />
              <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="10" fill="var(--ef-muted)">
                {v}
              </text>
            </g>
          );
        })}
        {typeof targetLine === "number" && targetLine > 0 && (
          <g>
            <line
              x1={padL}
              x2={w - padR}
              y1={padT + plotH * (1 - targetLine / maxY)}
              y2={padT + plotH * (1 - targetLine / maxY)}
              stroke="#F59E0B"
              strokeDasharray="5 4"
            />
            <text
              x={w - padR}
              y={padT + plotH * (1 - targetLine / maxY) - 4}
              textAnchor="end"
              fontSize="10"
              fill="#F59E0B"
            >
              Mock target ({targetLine})
            </text>
          </g>
        )}
        {entries.map(([name, pts], sIdx) => {
          const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
          const coords = pts.map((p, i) => ({
            cx: padL + (pts.length === 1 ? plotW / 2 : (i / (pts.length - 1)) * plotW),
            cy: padT + plotH * (1 - Math.max(0, p.score) / maxY),
            label: p.x,
            score: p.score,
          }));
          const path = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.cx.toFixed(1)},${c.cy.toFixed(1)}`).join(" ");
          return (
            <g key={name}>
              <path d={path} fill="none" stroke={color} strokeWidth="2.4" />
              {coords.map((c, i) => (
                <circle key={i} cx={c.cx} cy={c.cy} r="4" fill={color}>
                  <title>
                    {name}: {c.score.toFixed(1)} ({c.label.slice(0, 10)})
                  </title>
                </circle>
              ))}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
