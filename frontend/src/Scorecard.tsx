import { useEffect, useState } from "react";
import { getJSON, num, pct } from "./api";
import { Legend, Reliability, TimeChart } from "./charts";

type Cmp = { pod: number; far: number; tss: number; hss: number; kp_mae?: number; brier?: number; bss_climatology?: number;
  hits?: number; misses?: number; false_alarms?: number };
type LiveRow = { n: number; events: number; solarstorm?: Cmp; noaa?: Cmp; persistence?: Cmp };
type Bin = { mean_forecast: number; observed_rate: number; n: number };
type HorizonRep = { n: number; events: number; event_rate: number; brier: number; bss_climatology: number; roc_auc: number;
  pr_auc: number; tss: number; hss: number; pod: number; far: number; threshold: number; persistence: Cmp;
  kp_regression: { mae: number; persistence_mae: number; coverage_10_90: number }; reliability: Bin[];
  top_features: Record<string, number> };
type BinRep = { brier: number; bss_climatology: number; roc_auc: number; pr_auc: number; n: number; events: number };
type StormReport = { version: string; periods: Record<string, [string, string]>; horizons: Record<string, HorizonRep>;
  walk_forward?: Record<string, { year: string; roc_auc: number; pr_auc: number }[]>;
  benchmark: { deterministic: Record<string, { solarstorm: Cmp; noaa: Cmp; persistence: Cmp; kp_mae: Record<string, number>; n: number; events: number; period: [string, string] }>;
    daily_probability: { solarstorm: BinRep; noaa: BinRep; period: [string, string] } | null } };
type FlareReport = { version: string; periods: { test: [string, string] }; classes: Record<string, HorizonRep>;
  benchmark: { period: [string, string]; m?: { solarstorm: BinRep; noaa: BinRep; n_days: number }; x?: { solarstorm: BinRep; noaa: BinRep; n_days: number } } | null };
type Score = { live: { n_verified: number; period?: [string, string]; storm: Record<string, LiveRow>;
  flare: Record<string, { n: number; m: BinRep; x: BinRep }>;
  timeline_24h?: { t: string; solarstorm?: number; noaa?: number; observed?: number }[];
  timeline_kp_3h?: { t: string; solarstorm?: number; noaa?: number; observed?: number }[] };
  backtest: { storm?: StormReport; flare?: FlareReport } };

const yr = (s: string) => s.slice(0, 10);
const best = (a: number | undefined, b: number | undefined, higher = true) =>
  a != null && b != null && (higher ? a > b : a < b) ? "better" : undefined;

export default function Scorecard() {
  const [s, setS] = useState<Score>();
  const [err, setErr] = useState<string>();
  useEffect(() => { getJSON<Score>("scorecard.json").then(setS).catch((e) => setErr(String(e))); }, []);
  if (err) return <div className="wrap"><div className="banner warn">Couldn't load the scorecard: {err}</div></div>;
  if (!s) return <div className="wrap" style={{ padding: 40 }}>Loading…</div>;
  const st = s.backtest.storm, fl = s.backtest.flare;
  return (
    <div className="wrap">
      <section className="hero" style={{ gridTemplateColumns: "1fr" }}>
        <div>
          <h1 className="verdict" style={{ maxWidth: "22ch" }}>Every forecast, checked against what happened.</h1>
          <p className="sub">Two report cards: a backtest on {st ? `${yr(st.periods.test[0])} to ${yr(st.periods.test[1])}` : "held-out years"} that the
            model never saw while training, and a live record that grows every hour. Both compare Solarstorm with NOAA's official
            forecast and with "persistence" (tomorrow looks like today).</p>
        </div>
      </section>
      <LiveSection live={s.live} />
      {st && <StormBacktest r={st} />}
      {fl && <FlareBacktest r={fl} />}
      <section className="block">
        <h2>How to read these numbers</h2>
        <div className="cols" style={{ marginTop: 10 }}>
          <p><b>BSS (Brier skill score)</b> — how much better the probabilities are than always quoting the long-run storm rate. 0 = no better, 1 = perfect.</p>
          <p><b>TSS (true skill statistic)</b> — hit rate minus false-alarm rate for yes/no calls. Works fairly even though storms are rare; 1 = perfect, 0 = guessing.</p>
          <p><b>POD / FAR</b> — share of storms caught, and share of alarms that were false. Raising the alert threshold trades one for the other.</p>
          <p><b>PR-AUC</b> — ranking quality on the rare class. With ~10% storm windows, random scores ~0.10.</p>
        </div>
      </section>
    </div>
  );
}

function CmpTable({ rows, cols }: { rows: [string, Cmp | undefined][]; cols: [keyof Cmp, string, boolean][] }) {
  const bestOf = (k: keyof Cmp, higher: boolean) => {
    const v = rows.map(([, c]) => c?.[k]).filter((x): x is number => x != null && Number.isFinite(x));
    return v.length ? (higher ? Math.max(...v) : Math.min(...v)) : undefined;
  };
  return (
    <div className="tablewrap"><table>
      <thead><tr><th>Forecast</th>{cols.map(([, label]) => <th key={label} className="num">{label}</th>)}</tr></thead>
      <tbody>{rows.map(([name, c]) => (
        <tr key={name}><td>{name}</td>{cols.map(([k, label, higher]) => {
          const v = c?.[k]; const b = bestOf(k, higher);
          return <td key={label} className={`num ${v != null && v === b ? "better" : ""}`}>{v == null ? "—" : k === "kp_mae" ? num(v as number, 2) : num(v as number, 2)}</td>;
        })}</tr>
      ))}</tbody>
    </table></div>
  );
}

function LiveSection({ live }: { live: Score["live"] }) {
  const t24 = live.timeline_24h ?? [];
  const hs = Object.keys(live.storm ?? {});
  return (
    <section className="block">
      <div className="block-head"><div>
        <h2>Live record</h2>
        <p>{live.n_verified ? `${live.n_verified.toLocaleString()} forecast${live.n_verified === 1 ? "" : "s"} verified so far${live.period ? `, issued ${yr(live.period[0])} to ${yr(live.period[1])}` : ""}.`
          : "Forecasts are verified as soon as NOAA publishes Kp for their whole window — the first 3-hour forecasts verify a few hours after launch, 24-hour ones a day later."}</p>
      </div></div>
      {hs.length > 0 && (
        <div className="cols">
          {hs.map((h) => { const r = live.storm[h]; return (
            <div key={h} className="panel">
              <h3>Next {h} hours <span className="note">· {r.n} forecasts, {r.events} with a storm</span></h3>
              {r.solarstorm ? <CmpTable rows={[["Solarstorm", r.solarstorm], ["NOAA official", r.noaa], ["Persistence", r.persistence]]}
                cols={[["pod", "POD", true], ["far", "FAR", false], ["tss", "TSS", true], ["kp_mae", "Kp error", false]]} />
                : <p className="note">Not enough verified forecasts yet.</p>}
            </div>
          ); })}
        </div>
      )}
      {t24.length > 3 && (
        <div className="panel" style={{ marginTop: 20 }}>
          <h3>24-hour storm probability vs what happened</h3>
          <Legend items={[{ name: "Solarstorm probability", color: "var(--s1)" }, { name: "NOAA (storm predicted = 100%)", color: "var(--s2)", dash: true },
            { name: "A storm happened in the window", color: "var(--serious)", area: true }]} />
          <TimeChart ariaLabel="Live 24-hour storm probability versus observed storms" height={220} yDomain={[0, 1]} yTicks={[0, 0.5, 1]} yFormat={(y) => pct(y)}
            series={[
              { kind: "bars", name: "Storm happened", color: "var(--serious)", points: t24.filter((p) => p.observed).map((p) => ({ t: new Date(p.t).getTime(), y: 1, w: 3600_000 })), fmt: () => "yes" },
              { kind: "line", name: "Solarstorm", color: "var(--s1)", points: t24.map((p) => ({ t: new Date(p.t).getTime(), y: p.solarstorm ?? null })), fmt: (y) => pct(y) },
              { kind: "step", name: "NOAA", color: "var(--s2)", dash: "5 3", points: t24.map((p) => ({ t: new Date(p.t).getTime(), y: p.noaa ?? null })), fmt: (y) => (y ? "storm" : "no storm") },
            ]} />
        </div>
      )}
    </section>
  );
}

function StormBacktest({ r }: { r: StormReport }) {
  const H = Object.keys(r.horizons);
  const det = r.benchmark?.deterministic ?? {};
  const daily = r.benchmark?.daily_probability;
  return (
    <section className="block">
      <div className="block-head"><div>
        <h2>Storm backtest, {yr(r.periods.test[0])} to {yr(r.periods.test[1])}</h2>
        <p>Trained on 1995–2014, tuned on 2015–2018, tested on the years after, which include the May 2024 G5 "Gannon" storm. Model {r.version}.</p>
      </div></div>
      <div className="tablewrap"><table>
        <thead><tr><th>Lead time</th><th className="num">Storm rate</th><th className="num">BSS</th><th className="num">ROC-AUC</th><th className="num">PR-AUC</th>
          <th className="num">TSS</th><th className="num">TSS persistence</th><th className="num">Kp error</th><th className="num">Kp error persistence</th></tr></thead>
        <tbody>{H.map((h) => { const x = r.horizons[h]; return (
          <tr key={h}><td>{h} h</td><td className="num">{pct(x.event_rate, 1)}</td><td className="num">{num(x.bss_climatology, 2)}</td><td className="num">{num(x.roc_auc, 3)}</td>
            <td className="num">{num(x.pr_auc, 2)}</td><td className={`num ${best(x.tss, x.persistence.tss)}`}>{num(x.tss, 2)}</td><td className="num">{num(x.persistence.tss, 2)}</td>
            <td className={`num ${best(x.kp_regression.mae, x.kp_regression.persistence_mae, false)}`}>{num(x.kp_regression.mae, 2)}</td><td className="num">{num(x.kp_regression.persistence_mae, 2)}</td></tr>
        ); })}</tbody>
      </table></div>
      {Object.keys(det).length > 0 && (
        <>
          <h3 style={{ marginTop: 24 }}>Against NOAA's official Kp forecast</h3>
          <p className="note">NOAA issues a 3-hourly Kp forecast, so this compares yes/no storm calls and Kp error on the same issue times
            ({yr(Object.values(det)[0].period[0])} to {yr(Object.values(det)[0].period[1])}, when NOAA's archive is available). Kp error = mean absolute error of Kp at the window's end.</p>
          <div className="cols">
            {Object.entries(det).map(([h, d]) => (
              <div className="panel" key={h}>
                <h3>Next {h} hours <span className="note">· {d.n.toLocaleString()} forecasts, {d.events.toLocaleString()} storms</span></h3>
                <CmpTable rows={[["Solarstorm", { ...d.solarstorm, kp_mae: d.kp_mae.solarstorm }], ["NOAA official", { ...d.noaa, kp_mae: d.kp_mae.noaa }],
                  ["Persistence", { ...d.persistence, kp_mae: d.kp_mae.persistence }]]}
                  cols={[["pod", "POD", true], ["far", "FAR", false], ["tss", "TSS", true], ["hss", "HSS", true], ["kp_mae", "Kp error", false]]} />
              </div>
            ))}
          </div>
        </>
      )}
      <div className="cols" style={{ marginTop: 24 }}>
        {daily && (
          <div className="panel">
            <h3>Daily storm probability vs NOAA</h3>
            <p className="note">NOAA's 22:05 UT geomagnetic forecast for the next UT day vs Solarstorm's 00:00 UT 24-hour forecast, {yr(daily.period[0])} to {yr(daily.period[1])}.</p>
            <table><thead><tr><th>Forecast</th><th className="num">Brier (lower better)</th><th className="num">BSS</th><th className="num">ROC-AUC</th></tr></thead>
              <tbody>
                <tr><td>Solarstorm</td><td className={`num ${best(daily.solarstorm.brier, daily.noaa.brier, false)}`}>{num(daily.solarstorm.brier, 3)}</td><td className="num">{num(daily.solarstorm.bss_climatology, 2)}</td><td className="num">{num(daily.solarstorm.roc_auc, 3)}</td></tr>
                <tr><td>NOAA official</td><td className={`num ${best(daily.noaa.brier, daily.solarstorm.brier, false)}`}>{num(daily.noaa.brier, 3)}</td><td className="num">{num(daily.noaa.bss_climatology, 2)}</td><td className="num">{num(daily.noaa.roc_auc, 3)}</td></tr>
              </tbody></table>
          </div>
        )}
        <div className="panel">
          <h3>Is "30%" really 30%? (24-hour forecasts)</h3>
          <p className="note">Each dot groups forecasts with similar probabilities; on the dashed diagonal means well calibrated.</p>
          <Reliability bins={r.horizons["24"]?.reliability ?? []} color="var(--s1)" />
        </div>
        <div className="panel">
          <h3>What the 24-hour model relies on</h3>
          <p className="note">Top inputs by total gain in the gradient-boosted trees.</p>
          <table><tbody>{Object.entries(r.horizons["24"]?.top_features ?? {}).slice(0, 10).map(([k, v], i, arr) => (
            <tr key={k}><td>{k}</td><td style={{ width: "50%" }}><div style={{ height: 8, borderRadius: 3, background: "var(--s1)", width: `${(100 * v) / (arr[0][1] as number)}%` }} /></td></tr>
          ))}</tbody></table>
        </div>
      </div>
      {r.walk_forward && (
        <p className="note" style={{ marginTop: 12 }}>Stability check (walk-forward: train on all years before, test on one year):{" "}
          {Object.entries(r.walk_forward).map(([h, xs]) => `${h} h ROC-AUC ${xs.map((x) => `${x.year} ${x.roc_auc.toFixed(2)}`).join(", ")}`).join(" · ")}.</p>
      )}
    </section>
  );
}

function FlareBacktest({ r }: { r: FlareReport }) {
  const b = r.benchmark;
  return (
    <section className="block">
      <div className="block-head"><div>
        <h2>Flare backtest, {yr(r.periods.test[0])} to {yr(r.periods.test[1])}</h2>
        <p>Chance of at least one M-class (or X-class) flare in the next 24 hours. Fluxes before GOES-16 are re-scaled to today's calibration so "M1" means the same thing in every year.</p>
      </div></div>
      <div className="cols">
        <div className="panel">
          <h3>Skill on held-out years</h3>
          <table><thead><tr><th>Class</th><th className="num">Event rate</th><th className="num">BSS</th><th className="num">ROC-AUC</th><th className="num">TSS</th></tr></thead>
            <tbody>{Object.entries(r.classes).map(([k, x]) => (
              <tr key={k}><td>{k.toUpperCase()}-class</td><td className="num">{pct(x.event_rate, 1)}</td><td className="num">{num(x.bss_climatology, 2)}</td><td className="num">{num(x.roc_auc, 3)}</td><td className="num">{num(x.tss, 2)}</td></tr>
            ))}</tbody></table>
        </div>
        {b && (b.m || b.x) && (
          <div className="panel">
            <h3>Against NOAA's daily flare probabilities</h3>
            <p className="note">NOAA's 22:00 UT forecast for the next UT day vs Solarstorm's 00:00 UT forecast, {b.period ? `${yr(b.period[0])} to ${yr(b.period[1])}` : ""}.</p>
            <table><thead><tr><th>Class</th><th>Forecast</th><th className="num">Brier</th><th className="num">BSS</th><th className="num">ROC-AUC</th></tr></thead>
              <tbody>{(["m", "x"] as const).flatMap((k) => b[k] ? [
                <tr key={k + "s"}><td>{k.toUpperCase()}</td><td>Solarstorm</td><td className={`num ${best(b[k]!.solarstorm.brier, b[k]!.noaa.brier, false)}`}>{num(b[k]!.solarstorm.brier, 3)}</td><td className="num">{num(b[k]!.solarstorm.bss_climatology, 2)}</td><td className="num">{num(b[k]!.solarstorm.roc_auc, 3)}</td></tr>,
                <tr key={k + "n"}><td></td><td>NOAA official</td><td className={`num ${best(b[k]!.noaa.brier, b[k]!.solarstorm.brier, false)}`}>{num(b[k]!.noaa.brier, 3)}</td><td className="num">{num(b[k]!.noaa.bss_climatology, 2)}</td><td className="num">{num(b[k]!.noaa.roc_auc, 3)}</td></tr>,
              ] : [])}</tbody></table>
          </div>
        )}
        <div className="panel">
          <h3>M-class reliability</h3>
          <Reliability bins={r.classes.m?.reliability ?? []} color="var(--s1)" />
        </div>
      </div>
    </section>
  );
}
