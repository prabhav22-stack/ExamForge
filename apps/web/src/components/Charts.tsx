"use client";

function EmptyChart() {
  return <p className="ef-start" role="status">No results for this view yet. Try a different filter or finish a practice set.</p>;
}

function Values({rows}: {rows: {label:string; value:string}[]}) {
  return <details className="ef-values">
    <summary>View all {rows.length} {rows.length===1?"result":"results"}</summary>
    <dl>{rows.map((row,i) => <div key={i}><dt>{row.label}</dt><dd>{row.value}</dd></div>)}</dl>
  </details>;
}

export function AreaLineChart({
  points,
  yMax = 100,
  ySuffix = "%",
  color = "var(--st-primary-color)",
}: {
  points: { label: string; value: number; note?: string }[];
  yMax?: number;
  ySuffix?: string;
  color?: string;
}) {
  if (!points.length) return <EmptyChart/>;
  const w = 640;
  const h = 210;
  const padL = 43;
  const padR = 34;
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
    <div className="ef-plot"><svg aria-hidden="true" viewBox={`0 0 ${w} ${h}`}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = padT + plotH * (1 - t);
        const val = Math.round(maxVal * t);
        return (
          <g key={t}>
            <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="var(--ef-line)" strokeDasharray="3 3" />
            <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="12" fill="var(--ef-muted)">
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
          {(points.length <= 6 || (i % Math.ceil(points.length / 5) === 0 && i < (points.length - 1)*.89) || i === points.length - 1) && (
            <text x={c.x} y={h - 6} textAnchor="middle" fontSize="12" fill="var(--ef-muted)">
              {c.label.slice(0, 10)}
            </text>
          )}
        </g>
      ))}
    </svg>
    <Values rows={points.map(p => ({label:p.label, value:`${p.value}${ySuffix}${p.note ? " · "+p.note : ""}`}))}/>
    </div>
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
  if (!rows.length) return <EmptyChart/>;
  const maxVal = Math.max(xMax, ...rows.map((r) => Math.abs(r.value)), 1);
  return (
    <div className="space-y-2.5">
      {rows.map((r, i) => {
        const pct = Math.abs(r.value) * 100 / maxVal;
        return (
          <div key={i} className="ef-chart-row">
            <div>{r.label} {r.note && <small>{r.note}</small>}</div>
            <strong>{r.value}{xSuffix}</strong>
            <div className="ef-bar" aria-hidden="true">
              <i style={{width:pct+"%",background:r.color || defaultColor}}/>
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
  if (!points.length) return <EmptyChart/>;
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
    <div className="ef-plot"><svg aria-hidden="true" viewBox={`0 0 ${w} ${h}`}>
      {[0, 25, 50, 75, 100].map((v) => {
        const y = padT + plotH * (1 - v / 100);
        return (
          <g key={v}>
            <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="var(--ef-line)" strokeDasharray="3 3" />
            <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="12" fill="var(--ef-muted)">
              {v}%
            </text>
          </g>
        );
      })}
      {points.map((p, i) => {
        const x = padL + (p.seconds / maxSec) * plotW;
        const y = padT + plotH * (1 - Math.max(0, Math.min(100, p.accuracy_pct)) / 100);
        return (
          <circle key={i} cx={x} cy={y} r="6" fill="var(--st-primary-color)" fillOpacity="0.88" stroke="#ffffff" strokeWidth="1">
            <title>
              {p.seconds.toFixed(1)}s · {p.accuracy_pct.toFixed(1)}% · {p.answers} answers
            </title>
          </circle>
        );
      })}
      <text x={padL + plotW / 2} y={h - 4} textAnchor="middle" fontSize="12" fill="var(--ef-muted)">
        Seconds per answer (0 – {Math.ceil(maxSec)}s)
      </text>
    </svg>
    <Values rows={points.map((p,i) => ({label:`Session ${i+1}`, value:`${p.seconds.toFixed(1)}s · ${p.accuracy_pct.toFixed(1)}% · ${p.answers} answers`}))}/>
    </div>
  );
}

const SERIES_COLORS = ["var(--st-primary-color)", "#34D399", "#F59E0B", "#EC4899"];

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
  if (!entries.length) return <EmptyChart/>;

  const allPts = entries.flatMap(([, pts]) => pts);
  // Map all modes to one chronological axis, including ties at the same minute.
  const dates = [...new Set(allPts.map(p=>p.x))].sort();
  const positions = new Map(dates.map((x,i)=>[x, dates.length===1 ? .5 : i/(dates.length-1)]));
  const w = 680;
  const h = 230;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxY = Math.max(150, targetLine || 0, ...allPts.map((p) => p.score));
  const minY = allPts.some(p=>p.score<0) ? -50 : 0;
  const yAt = (v:number) => padT + plotH * (maxY - v) / (maxY - minY);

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
      <div className="ef-plot"><svg aria-hidden="true" viewBox={`0 0 ${w} ${h}`}>
        {[-50, 0, 50, 100, 150].filter(v=>v>=minY).map((v) => {
          const y = yAt(v);
          return (
            <g key={v}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="var(--ef-line)" strokeDasharray="3 3" />
              <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="12" fill="var(--ef-muted)">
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
              y1={yAt(targetLine)}
              y2={yAt(targetLine)}
              stroke="#F59E0B"
              strokeDasharray="5 4"
            />
            <text
              x={w - padR}
              y={yAt(targetLine) - 4}
              textAnchor="end"
              fontSize="12"
              fill="#F59E0B"
            >
              Mock target ({targetLine})
            </text>
          </g>
        )}
        {entries.map(([name, pts], sIdx) => {
          const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
          const coords = pts.map(p => ({
            cx: padL + positions.get(p.x)! * plotW,
            cy: yAt(p.score),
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
        <text x={padL} y={h-5} fontSize="12" fill="var(--ef-muted)">{dates[0].replace("T"," ")}</text>
        {dates.length>1 && <text x={w-padR} y={h-5} textAnchor="end" fontSize="12" fill="var(--ef-muted)">{dates.at(-1)?.replace("T"," ")}</text>}
      </svg>
      <Values rows={entries.flatMap(([name, pts]) => pts.map(p=>({
        label:p.x.replace("T"," ")+ " · "+name, value:p.score.toFixed(1)+" / 150"
      })))}/>
      </div>
    </div>
  );
}
