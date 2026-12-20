// Small hand-built SVG time-series charts: thin marks, recessive axes, a crosshair
// tooltip on hover, one y-axis per chart (never dual-axis).
import { useEffect, useMemo, useRef, useState } from "react";

export type Pt = { t: number; y: number | null };
export type Series =
  | { kind: "line" | "step"; name: string; color: string; points: Pt[]; dash?: string; width?: number; fmt?: (y: number) => string }
  | { kind: "band"; name: string; color: string; points: { t: number; lo: number | null; hi: number | null }[] }
  | { kind: "bars"; name: string; color: string; points: (Pt & { w: number; color?: string; label?: string })[]; fmt?: (y: number) => string };

type Props = {
  series: Series[];
  height?: number;
  yDomain?: [number, number];
  log?: boolean;
  yTicks?: number[];
  yFormat?: (y: number) => string;
  thresholds?: { y: number; label: string; color?: string }[];
  rightLabels?: { y: number; label: string }[];
  xDomain?: [number, number];
  now?: number;
  ariaLabel: string;
};

function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(640);
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver((e) => setW(Math.max(280, Math.floor(e[0].contentRect.width))));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

const H = 3600_000;
function timeTicks(t0: number, t1: number): { major: number[]; minor: number[] } {
  const span = (t1 - t0) / H;
  const minorStep = span <= 30 ? 3 : span <= 80 ? 6 : span <= 200 ? 12 : 24;
  const majorStep = span <= 30 ? 6 : 24;
  const start = Math.ceil(t0 / (minorStep * H)) * minorStep * H;
  const minor: number[] = [], major: number[] = [];
  for (let t = start; t <= t1; t += minorStep * H) {
    ((t / H) % majorStep === 0 ? major : minor).push(t);
  }
  return { major, minor };
}
const fmtTick = (t: number, span: number) => {
  const d = new Date(t);
  const day = d.toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
  const hh = d.toISOString().slice(11, 13);
  return span <= 30 * H ? (hh === "00" ? day : `${hh}:00`) : day;
};

export function TimeChart({ series, height = 220, yDomain, log, yTicks, yFormat = (y) => `${y}`, thresholds = [],
  rightLabels = [], xDomain, now, ariaLabel }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const m = { l: 44, r: rightLabels.length ? 30 : 12, t: 10, b: 26 };
  const iw = width - m.l - m.r, ih = height - m.t - m.b;

  const allT = useMemo(() => series.flatMap((s) => s.points.map((p) => p.t)), [series]);
  const [t0, t1] = xDomain ?? [Math.min(...allT), Math.max(...allT)];
  const ys = series.flatMap((s) => s.kind === "band" ? s.points.flatMap((p) => [p.lo, p.hi]) : s.points.map((p) => p.y))
    .filter((y): y is number => y != null && Number.isFinite(y) && (!log || y > 0));
  let [y0, y1] = yDomain ?? [Math.min(...ys, ...thresholds.map((t) => t.y)), Math.max(...ys, ...thresholds.map((t) => t.y))];
  if (!Number.isFinite(y0) || !Number.isFinite(y1)) { y0 = 0; y1 = 1; }
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  const tf = log ? Math.log10 : (v: number) => v;
  const X = (t: number) => m.l + ((t - t0) / Math.max(1, t1 - t0)) * iw;
  const Y = (y: number) => m.t + ih - ((tf(Math.max(y, log ? 1e-12 : -Infinity)) - tf(y0)) / (tf(y1) - tf(y0))) * ih;
  const clampY = (y: number) => Math.max(m.t, Math.min(m.t + ih, Y(y)));
  if (!yDomain && !log) {  // round the domain out to "nice" steps (1, 2, 2.5, 5 x 10^k)
    const raw = (y1 - y0) / 4, mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => k >= raw) ?? raw;
    y0 = Math.floor(y0 / step) * step; y1 = Math.ceil(y1 / step) * step;
  }
  const ticksY = yTicks ?? (() => {
    const raw = (y1 - y0) / 4, mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => k >= raw - 1e-12) ?? raw;
    const out: number[] = [];
    for (let v = Math.ceil(y0 / step) * step; v <= y1 + 1e-9; v += step) out.push(+v.toFixed(6));
    return out;
  })();
  const { major, minor } = timeTicks(t0, t1);

  const pathFor = (pts: Pt[], step: boolean) => {
    let d = "", pen = false, prev: Pt | null = null;
    for (const p of pts) {
      if (p.y == null || !Number.isFinite(p.y) || p.t < t0 || p.t > t1) { pen = false; prev = null; continue; }
      const x = X(p.t), y = clampY(p.y);
      if (!pen) d += `M${x},${y}`;
      else d += step && prev ? `H${x}V${y}` : `L${x},${y}`;
      pen = true; prev = p;
    }
    return d;
  };

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
    const x = e.clientX - r.left;
    if (x < m.l || x > m.l + iw) return setHover(null);
    setHover(t0 + ((x - m.l) / iw) * (t1 - t0));
  };
  const nearest = (pts: { t: number }[], t: number, tol: number) => {
    let best: { t: number } | null = null, bd = Infinity;
    for (const p of pts) { const d = Math.abs(p.t - t); if (d < bd) { bd = d; best = p; } }
    return bd <= tol ? best : null;
  };
  const tol = Math.max(H, (t1 - t0) / 60);

  return (
    <div ref={ref} className="chart">
      <svg width={width} height={height} role="img" aria-label={ariaLabel} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        {ticksY.map((y) => (
          <g key={`y${y}`}>
            <line x1={m.l} x2={m.l + iw} y1={Y(y)} y2={Y(y)} className="grid" />
            <text x={m.l - 6} y={Y(y)} dy="0.32em" textAnchor="end" className="tick">{yFormat(y)}</text>
          </g>
        ))}
        {minor.map((t) => <line key={`m${t}`} x1={X(t)} x2={X(t)} y1={m.t + ih} y2={m.t + ih + 3} className="axis" />)}
        {major.map((t) => (
          <g key={`M${t}`}>
            <line x1={X(t)} x2={X(t)} y1={m.t} y2={m.t + ih} className="grid faint" />
            <text x={X(t)} y={height - 8} textAnchor="middle" className="tick">{fmtTick(t, t1 - t0)}</text>
          </g>
        ))}
        <line x1={m.l} x2={m.l + iw} y1={m.t + ih} y2={m.t + ih} className="axis" />
        {series.map((s, i) => {
          if (s.kind === "band") {
            const pts = s.points.filter((p) => p.lo != null && p.hi != null && p.t >= t0 && p.t <= t1);
            if (!pts.length) return null;
            const d = "M" + pts.map((p) => `${X(p.t)},${clampY(p.hi!)}`).join("L") + "L" +
              [...pts].reverse().map((p) => `${X(p.t)},${clampY(p.lo!)}`).join("L") + "Z";
            return <path key={i} d={d} fill={s.color} opacity={0.18} />;
          }
          if (s.kind === "bars") {
            return <g key={i}>{s.points.filter((p) => p.y != null && p.t >= t0 && p.t < t1).map((p) => {
              const x = X(p.t) + 1, w = Math.max(2, X(p.t + p.w) - X(p.t) - 2), y = clampY(p.y!), base = Y(log ? y0 : Math.max(0, y0));
              const h = Math.max(1, base - y);
              return <path key={p.t} fill={p.color ?? s.color}
                d={`M${x},${base}V${y + Math.min(3, h)}q0,-3 3,-3H${x + w - 3}q3,0 3,3V${base}Z`} />;
            })}</g>;
          }
          return <path key={i} d={pathFor(s.points, s.kind === "step")} fill="none" stroke={s.color}
            strokeWidth={s.width ?? 2} strokeDasharray={s.dash} strokeLinejoin="round" />;
        })}
        {thresholds.map((th) => (
          <g key={th.label}>
            <line x1={m.l} x2={m.l + iw} y1={Y(th.y)} y2={Y(th.y)} stroke={th.color ?? "var(--critical)"} strokeDasharray="4 3" strokeWidth={1} />
            <text x={m.l + iw - 4} y={Y(th.y) - 4} textAnchor="end" className="tick strong">{th.label}</text>
          </g>
        ))}
        {rightLabels.map((r) => r.y >= y0 && r.y <= y1 && (
          <text key={r.label} x={m.l + iw + 6} y={Y(r.y)} dy="0.32em" className="tick strong">{r.label}</text>
        ))}
        {now != null && now >= t0 && now <= t1 && (
          <g>
            <line x1={X(now)} x2={X(now)} y1={m.t} y2={m.t + ih} className="nowline" />
            <text x={X(now) + 4} y={m.t + 10} className="tick strong">now</text>
          </g>
        )}
        {hover != null && <line x1={X(hover)} x2={X(hover)} y1={m.t} y2={m.t + ih} className="crosshair" />}
      </svg>
      {hover != null && (() => {
        const rows = series.map((s) => {
          if (s.kind === "band") {
            const p = nearest(s.points, hover, tol) as { lo: number | null; hi: number | null } | null;
            return p && p.lo != null ? { name: s.name, color: s.color, v: `${yFormat(p.lo)}–${yFormat(p.hi!)}` } : null;
          }
          const p = nearest(s.points.filter((q) => q.y != null), hover, tol) as (Pt & { label?: string }) | null;
          const f = ("fmt" in s && s.fmt) || yFormat;
          return p && p.y != null ? { name: s.name, color: ("color" in p && (p as { color?: string }).color) || s.color, v: p.label ?? f(p.y) } : null;
        }).filter(Boolean) as { name: string; color: string; v: string }[];
        if (!rows.length) return null;
        const left = Math.min(X(hover) + 12, width - 190);
        return (
          <div className="tooltip" style={{ left }}>
            <div className="tt-time">{new Date(hover).toISOString().slice(5, 16).replace("T", " ")} UTC</div>
            {rows.map((r) => (
              <div key={r.name} className="tt-row"><i style={{ background: r.color }} />{r.name}<b>{r.v}</b></div>
            ))}
          </div>
        );
      })()}
    </div>
  );
}

export function Legend({ items }: { items: { name: string; color: string; dash?: boolean; area?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((i) => (
        <span key={i.name}>
          <svg width="22" height="10" aria-hidden>
            {i.area ? <rect x="0" y="1" width="22" height="8" rx="2" fill={i.color} opacity="0.25" /> :
              <line x1="1" x2="21" y1="5" y2="5" stroke={i.color} strokeWidth="2" strokeDasharray={i.dash ? "4 3" : undefined} />}
          </svg>
          {i.name}
        </span>
      ))}
    </div>
  );
}

// Reliability diagram: forecast probability vs observed frequency (perfect = diagonal)
export function Reliability({ bins, color, size = 220 }: { bins: { mean_forecast: number; observed_rate: number; n: number }[]; color: string; size?: number }) {
  const m = 30, s = size - m - 8;
  const X = (v: number) => m + v * s, Y = (v: number) => 8 + s - v * s;
  const [hov, setHov] = useState<number | null>(null);
  return (
    <div className="chart" style={{ width: size }}>
      <svg width={size} height={size} role="img" aria-label="Reliability diagram">
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1={X(0)} x2={X(1)} y1={Y(v)} y2={Y(v)} className="grid" />
            <text x={m - 4} y={Y(v)} dy="0.32em" textAnchor="end" className="tick">{v * 100}%</text>
            <text x={X(v)} y={size - 2} textAnchor="middle" className="tick">{v * 100}</text>
          </g>
        ))}
        <line x1={X(0)} y1={Y(0)} x2={X(1)} y2={Y(1)} className="axis" strokeDasharray="3 3" />
        <path d={"M" + bins.map((b) => `${X(b.mean_forecast)},${Y(b.observed_rate)}`).join("L")} stroke={color} strokeWidth={2} fill="none" />
        {bins.map((b, i) => (
          <circle key={i} cx={X(b.mean_forecast)} cy={Y(b.observed_rate)} r={hov === i ? 6 : 4.5} fill={color}
            stroke="var(--surface)" strokeWidth={2} onMouseEnter={() => setHov(i)} onMouseLeave={() => setHov(null)} />
        ))}
      </svg>
      {hov != null && (
        <div className="tooltip" style={{ left: Math.min(X(bins[hov].mean_forecast) + 8, size - 150), top: 10 }}>
          <div className="tt-row">forecast<b>{(bins[hov].mean_forecast * 100).toFixed(0)}%</b></div>
          <div className="tt-row">happened<b>{(bins[hov].observed_rate * 100).toFixed(0)}%</b></div>
          <div className="tt-row">cases<b>{bins[hov].n.toLocaleString()}</b></div>
        </div>
      )}
    </div>
  );
}
