import { useEffect, useMemo, useState } from "react";
import { Conditions, Drag, FlareForecast, G_NAMES, StormForecast, SWPC, fmtUTC, gScale, geomagLat, getJSON,
  kpLabel, kpNeededFor, num, pct } from "./api";
import { Legend, Series, TimeChart } from "./charts";

const H = 3600_000;
const kpColor = (kp: number) => kp >= 6.67 ? "var(--critical)" : kp >= 4.67 ? "var(--serious)" : kp >= 3.67 ? "var(--warning)" : "var(--good)";
const LEVEL_ICON = ["●", "▲", "▲", "■"];

function verdict(s: StormForecast): { head: string; sub: string } {
  const p24 = s.horizons.find((h) => h.hours === 24)?.p_storm ?? null;
  const kpNow = s.kp_estimated_now ?? s.kp_last;
  const g = gScale(kpNow);
  if (s.status === "no-model" || p24 == null) return { head: "Models are warming up.", sub: "Live data is flowing; forecasts appear after the first training run." };
  if (g >= 1) return { head: `A ${G_NAMES[g].toLowerCase()} is under way.`, sub: `Kp is about ${kpLabel(kpNow)} right now. Chance it continues or returns within 24 hours: ${pct(p24)}.` };
  if (p24 >= 0.5) return { head: "A geomagnetic storm is likely within a day.", sub: `The model gives a ${pct(p24)} chance that Kp reaches 5 (G1) in the next 24 hours.` };
  if (p24 >= 0.2) return { head: "Unsettled. A storm is possible.", sub: `${pct(p24)} chance of a G1 storm in the next 24 hours; watch the solar wind's Bz.` };
  return { head: "Quiet. No storm expected.", sub: `Only a ${pct(p24)} chance of a G1 storm in the next 24 hours.` };
}

function useLive() {
  // tiny SWPC summary products (CORS-enabled) refreshed every minute between hourly runs
  const [live, setLive] = useState<{ speed?: number; bz?: number; bt?: number; kp?: number; t?: string }>({});
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        const [w, m, k] = await Promise.all([
          getJSON<{ proton_speed: number; time_tag: string }[]>("/products/summary/solar-wind-speed.json", SWPC),
          getJSON<{ bt: number; bz_gsm: number }[]>("/products/summary/solar-wind-mag-field.json", SWPC),
          getJSON<{ estimated_kp: number; time_tag: string }[]>("/json/planetary_k_index_1m.json", SWPC),
        ]);
        if (alive) setLive({ speed: w[0]?.proton_speed, bz: m[0]?.bz_gsm, bt: m[0]?.bt, kp: k[k.length - 1]?.estimated_kp, t: w[0]?.time_tag });
      } catch { /* keep last values */ }
    };
    tick();
    const id = setInterval(tick, 60_000);
    return () => { alive = false; clearInterval(id); };
  }, []);
  return live;
}

export default function Now() {
  const [storm, setStorm] = useState<StormForecast>();
  const [flare, setFlare] = useState<FlareForecast>();
  const [cond, setCond] = useState<Conditions>();
  const [drag, setDrag] = useState<Drag>();
  const [err, setErr] = useState<string>();
  const live = useLive();
  useEffect(() => {
    const load = () => Promise.all([getJSON<StormForecast>("storm/latest.json"), getJSON<FlareForecast>("flare/latest.json"),
      getJSON<Conditions>("conditions/latest.json"), getJSON<Drag>("drag/latest.json")])
      .then(([s, f, c, d]) => { setStorm(s); setFlare(f); setCond(c); setDrag(d); setErr(undefined); })
      .catch((e) => setErr(String(e)));
    load();
    const id = setInterval(load, 5 * 60_000);
    return () => clearInterval(id);
  }, []);
  if (err && !storm) return <div className="wrap"><div className="banner warn">Could not load the forecast ({err}). The pipeline may be mid-deploy; try again in a minute.</div></div>;
  if (!storm || !cond || !drag) return <div className="wrap" style={{ padding: "60px 20px" }}>Loading the latest forecast…</div>;
  const v = verdict(storm);
  return (
    <div className="wrap">
      <Hero storm={storm} v={v} img={cond.images.sdo_aia_193} fallback={cond.images.goes_suvi_195} />
      <KpBlock cond={cond} drag={drag} />
      <WindBlock cond={cond} live={live} />
      <SunBlock cond={cond} flare={flare} />
      <ImpactBlock cond={cond} />
      <AuroraBlock cond={cond} kpNow={live.kp ?? storm.kp_estimated_now ?? storm.kp_last ?? 0}
        kp24={Math.max(...storm.horizons.map((h) => h.kp_median ?? 0))} />
    </div>
  );
}

function Hero({ storm, v, img, fallback }: { storm: StormForecast; v: { head: string; sub: string }; img: string; fallback: string }) {
  const [src, setSrc] = useState(img);
  return (
    <section className="hero">
      <div>
        <h1 className="verdict">{v.head}</h1>
        <p className="sub">{v.sub}</p>
        <div className="horizons" role="table" aria-label="Storm probability by lead time">
          {storm.horizons.map((h) => (
            <div key={h.hours} role="row">
              <div className="h">Storm chance, next {h.hours} h</div>
              <div className="p">{pct(h.p_storm)}</div>
              <div className="meta">Kp ~{num(h.kp_median, 1)} · NOAA: {h.noaa_storm == null ? "—" : h.noaa_storm ? `storm (Kp ${kpLabel(h.noaa_kp_max)})` : `no storm (Kp ${kpLabel(h.noaa_kp_max)})`}</div>
            </div>
          ))}
        </div>
        <p className="note" style={{ fontSize: "0.85rem", color: "var(--ink-2)", marginTop: 10 }}>
          Storm = Kp reaches 5− or more (NOAA G1) within the window. Issued {fmtUTC(storm.issued)} by model {storm.model.version ?? "—"}
          {storm.status === "degraded" && " · inputs are stale, treat with caution"}.
        </p>
      </div>
      <div className="eyepiece-box">
        <div className="eyepiece"><img src={src} alt="Latest image of the Sun in extreme ultraviolet (193 Å)" onError={() => setSrc(fallback)} /></div>
        <div className="eyepiece-cap">The Sun now in 193 Å extreme ultraviolet (NASA SDO). Dark patches are coronal holes; bright knots are active regions.</div>
      </div>
    </section>
  );
}

function KpBlock({ cond, drag }: { cond: Conditions; drag: Drag }) {
  const now = new Date(cond.updated).getTime();
  const series = useMemo<Series[]>(() => {
    const obs = cond.kp.history.map((k) => ({ t: new Date(k.t).getTime(), y: k.kp, w: 3 * H, color: kpColor(k.kp), label: `Kp ${kpLabel(k.kp)}` }));
    const ours = drag.kp_3h.filter((p) => p.source === "solarstorm");
    const ext = (pts: { t: number; y: number | null }[]) => pts.length ? [...pts, { t: pts[pts.length - 1].t + 3 * H, y: pts[pts.length - 1].y }] : pts;
    const noaa = cond.kp.noaa_forecast.map((k) => ({ t: new Date(k.t).getTime(), y: k.kp }));
    return [
      { kind: "bars", name: "Observed Kp", color: "var(--good)", points: obs },
      { kind: "band", name: "Solarstorm 10–90% range", color: "var(--s1)", points: ours.flatMap((p) => { const t = new Date(p.time).getTime(); return [{ t, lo: p.kp_p10, hi: p.kp_p90 }, { t: t + 3 * H - 1, lo: p.kp_p10, hi: p.kp_p90 }]; }) },
      { kind: "step", name: "Solarstorm median", color: "var(--s1)", points: ext(ours.map((p) => ({ t: new Date(p.time).getTime(), y: p.kp }))), fmt: (y) => kpLabel(y) },
      { kind: "step", name: "NOAA official forecast", color: "var(--s2)", dash: "5 3", points: ext(noaa), fmt: (y) => kpLabel(y) },
    ];
  }, [cond, drag]);
  return (
    <section className="block">
      <div className="block-head">
        <div>
          <h2>Kp index: the last three days and the next three</h2>
          <p>Kp measures how disturbed Earth's magnetic field is, from 0 (calm) to 9 (extreme), in 3-hour blocks. Bars are measured; lines are forecasts.</p>
        </div>
      </div>
      <Legend items={[{ name: "Solarstorm median", color: "var(--s1)" }, { name: "Solarstorm 10–90% range", color: "var(--s1)", area: true },
        { name: "NOAA official forecast", color: "var(--s2)", dash: true }]} />
      <div className="legend" aria-label="Bar colours">
        {[["Quiet (<4)", "var(--good)"], ["Active (4)", "var(--warning)"], ["Storm G1–G2", "var(--serious)"], ["Strong G3+", "var(--critical)"]].map(([n, c]) => (
          <span key={n}><i style={{ width: 10, height: 10, background: c, borderRadius: 2, display: "inline-block" }} />{n}</span>
        ))}
      </div>
      <TimeChart ariaLabel="Kp index observed and forecast" series={series} height={260} yDomain={[0, 9]} yTicks={[0, 3, 5, 7, 9]}
        xDomain={[now - 3 * 24 * H, now + 3 * 24 * H]} now={now} thresholds={[{ y: 4.67, label: "G1 storm (Kp 5−)" }]} yFormat={(y) => `${y}`} />
    </section>
  );
}

function WindBlock({ cond, live }: { cond: Conditions; live: { speed?: number; bz?: number; bt?: number; t?: string } }) {
  const sw = cond.solar_wind;
  const pts = (k: "bz" | "v" | "n") => sw.series.map((p) => ({ t: new Date(p.t).getTime(), y: p[k] }));
  const bz = live.bz ?? sw.bz;
  return (
    <section className="block">
      <div className="block-head">
        <div>
          <h2>Solar wind at L1, 1.5 million km upstream</h2>
          <p>Measured by NOAA's {sw.source === "SOLAR1" ? "SOLAR-1" : sw.source} spacecraft before it reaches Earth
            {sw.l1_to_earth_minutes ? ` — what it sees now arrives in about ${sw.l1_to_earth_minutes} minutes` : ""}. Storms need a southward magnetic field (negative Bz) and fast wind.</p>
        </div>
      </div>
      <div className="readouts">
        <div><div className="k">Bz (north/south field)</div><div className="v" style={{ color: bz < -5 ? "var(--critical)" : undefined }}>{num(bz, 1)}<span className="u">nT</span></div></div>
        <div><div className="k">Total field Bt</div><div className="v">{num(live.bt ?? sw.bt, 1)}<span className="u">nT</span></div></div>
        <div><div className="k">Speed</div><div className="v">{num(live.speed ?? sw.speed, 0)}<span className="u">km/s</span></div></div>
        <div><div className="k">Density</div><div className="v">{num(sw.density, 1)}<span className="u">p/cm³</span></div></div>
        <div><div className="k">Dst (ring current)</div><div className="v">{num(cond.dst_now, 0)}<span className="u">nT</span></div></div>
      </div>
      <div className="cols">
        <div className="panel"><h3>Bz, last 24 h</h3><p className="note">Below zero (south) lets solar wind energy into the magnetosphere.</p>
          <TimeChart ariaLabel="IMF Bz last 24 hours" height={170} series={[{ kind: "line", name: "Bz", color: "var(--s1)", points: pts("bz"), width: 1.5 }]}
            thresholds={[{ y: 0, label: "0", color: "var(--ink-3)" }]} yFormat={(y) => `${y}`} /></div>
        <div className="panel"><h3>Speed, last 24 h</h3><p className="note">Fast streams (&gt;500 km/s) from coronal holes and CMEs drive storms.</p>
          <TimeChart ariaLabel="Solar wind speed last 24 hours" height={170} series={[{ kind: "line", name: "Speed (km/s)", color: "var(--s1)", points: pts("v"), width: 1.5 }]} yFormat={(y) => `${Math.round(y)}`} /></div>
        <div className="panel"><h3>Density, last 24 h</h3><p className="note">A sudden jump with rising speed often marks a CME's shock arriving.</p>
          <TimeChart ariaLabel="Solar wind density last 24 hours" height={170} series={[{ kind: "line", name: "Density (p/cm³)", color: "var(--s1)", points: pts("n"), width: 1.5 }]} yFormat={(y) => `${Math.round(y)}`} /></div>
      </div>
    </section>
  );
}

const IMG_TABS: [string, string, string][] = [
  ["sdo_aia_193", "AIA 193 Å", "Corona at ~1.2 million °C: coronal holes (dark) feed fast solar wind."],
  ["sdo_aia_171", "AIA 171 Å", "Quiet corona and magnetic loops arching over active regions."],
  ["sdo_aia_304", "AIA 304 Å", "Chromosphere and prominences — filaments can erupt as CMEs."],
  ["sdo_hmi_continuum", "Sunspots", "Visible-light photosphere: sunspots are the flare factories."],
  ["sdo_hmi_magnetogram", "Magnetogram", "Magnetic polarity (black/white). Tangled mixed polarity = flare risk."],
  ["soho_lasco_c3", "Coronagraph", "SOHO LASCO C3 blocks the disk to show CMEs flying out."],
  ["goes_suvi_195", "GOES SUVI", "NOAA's own operational EUV imager on GOES."],
];

function SunBlock({ cond, flare }: { cond: Conditions; flare?: FlareForecast }) {
  const [tab, setTab] = useState(IMG_TABS[3][0]);
  const xs = cond.xray.series;
  const classes = [{ y: 1e-8, label: "A" }, { y: 1e-7, label: "B" }, { y: 1e-6, label: "C" }, { y: 1e-5, label: "M" }, { y: 1e-4, label: "X" }];
  return (
    <section className="block">
      <div className="block-head">
        <div>
          <h2>The Sun: flares and active regions</h2>
          <p>Flares are flashes of X-rays from tangled magnetic fields above sunspots. They reach Earth in 8 minutes and can black out HF radio on the day side.</p>
        </div>
      </div>
      <div className="cols">
        <div className="panel">
          <h3>Flare chances, next 24 hours</h3>
          <table>
            <thead><tr><th>Class</th><th className="num">Solarstorm</th><th className="num">NOAA official</th></tr></thead>
            <tbody>
              <tr><td>M-class or stronger</td><td className="num"><b>{pct(flare?.p_m)}</b></td><td className="num">{pct(flare?.noaa_p_m)}</td></tr>
              <tr><td>X-class</td><td className="num"><b>{pct(flare?.p_x, 1)}</b></td><td className="num">{pct(flare?.noaa_p_x)}</td></tr>
            </tbody>
          </table>
          <p className="note" style={{ marginTop: 10 }}>X-rays now: <b>{cond.xray.class}</b> · strongest in 24 h: <b>{cond.xray.max_24h_class}</b>
            {flare?.flares_24h && <> · flares in 24 h: {flare.flares_24h.C} C, {flare.flares_24h.M} M, {flare.flares_24h.X} X</>}</p>
          <h3 style={{ marginTop: 14 }}>GOES X-ray flux, last 24 h</h3>
          <TimeChart ariaLabel="GOES X-ray flux, log scale" height={190} log yDomain={[1e-8, 1e-3]} yTicks={[1e-8, 1e-6, 1e-4]}
            yFormat={(y) => y.toExponential(0)} rightLabels={classes}
            series={[{ kind: "line", name: "0.1–0.8 nm", color: "var(--s1)", width: 1.5, points: xs.map((p) => ({ t: new Date(p.t).getTime(), y: p.long })), fmt: (y) => y.toExponential(1) }]} />
        </div>
        <div className="panel gallery">
          <h3>Latest images</h3>
          <div className="gallery-tabs" role="group" aria-label="Choose image">
            {IMG_TABS.map(([k, label]) => <button key={k} aria-pressed={tab === k} onClick={() => setTab(k)}>{label}</button>)}
          </div>
          <img src={cond.images[tab]} alt={IMG_TABS.find((t) => t[0] === tab)?.[2]} loading="lazy" />
          <p className="note">{IMG_TABS.find((t) => t[0] === tab)?.[2]}</p>
        </div>
      </div>
      <div className="cols" style={{ marginTop: 24 }}>
        <div>
          <h3>Recent flares</h3>
          <div className="tablewrap"><table>
            <thead><tr><th>Peak (UTC)</th><th>Class</th></tr></thead>
            <tbody>{cond.flares_7d.filter((f) => f.flux >= 1e-6).slice(0, 10).map((f) => (
              <tr key={f.peak}><td>{fmtUTC(f.peak)}</td><td><b>{f.class}</b></td></tr>
            ))}</tbody>
          </table></div>
          {!cond.flares_7d.some((f) => f.flux >= 1e-6) && <p className="note">No C-class or larger flares in the past week.</p>}
        </div>
        <div>
          <h3>Sunspot regions today</h3>
          <div className="tablewrap"><table>
            <thead><tr><th>Region</th><th>Location</th><th className="num">Area</th><th>Class</th><th>Magnetic type</th></tr></thead>
            <tbody>{cond.regions.map((r) => (
              <tr key={r.region}><td>AR{r.region}</td><td>{r.location}</td><td className="num">{r.area}</td><td>{r.mcintosh}</td>
                <td>{r.mag.includes("DELTA") ? <b>{r.mag.toLowerCase()}</b> : r.mag.toLowerCase()}</td></tr>
            ))}</tbody>
          </table></div>
          <p className="note">Area in millionths of the visible hemisphere. "Delta" regions — opposite polarities squeezed together — produce most big flares.</p>
        </div>
      </div>
    </section>
  );
}

function ImpactBlock({ cond }: { cond: Conditions }) {
  const rows: [string, keyof Conditions["impacts"]][] = [["Satellites", "satellites"], ["GPS & navigation", "gps"], ["HF radio", "radio"], ["Power grids", "power_grids"]];
  const sc = cond.scales;
  return (
    <section className="block">
      <div className="block-head">
        <div>
          <h2>What it means on Earth and in orbit</h2>
          <p>Risk for the next 24 hours, from the forecast and NOAA's scales. NOAA now: G{sc.current?.G ?? 0} storms · S{sc.current?.S ?? 0} radiation · R{sc.current?.R ?? 0} radio blackout.</p>
        </div>
      </div>
      {cond.satellite_exposure && (
        <p style={{ margin: "0 0 14px" }}>
          <b>{cond.satellite_exposure.below_600km_working.toLocaleString()}</b> working satellites
          ({cond.satellite_exposure.below_600km_starlink.toLocaleString()} of them Starlink) fly below 600 km, where storm-driven drag bites hardest —
          out of {cond.satellite_exposure.on_orbit.toLocaleString()} tracked objects in orbit. Counts from the CelesTrak catalog, using{" "}
          <a href="https://github.com/divensiyal/overhead">Overhead</a>'s catalog code.
        </p>
      )}
      <div className="impacts">
        {rows.map(([name, key]) => {
          const it = cond.impacts[key];
          return (
            <div key={key}>
              <h3>{name}<span className={`chip lvl${it.level}`}><span aria-hidden>{LEVEL_ICON[it.level]}</span>{it.label}</span></h3>
              <p>{it.why}</p>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function AuroraBlock({ cond, kpNow, kp24 }: { cond: Conditions; kpNow: number; kp24: number }) {
  const [mine, setMine] = useState<{ mlat: number; need: number } | null>(null);
  const [msg, setMsg] = useState<string>();
  const locate = () => {
    if (!navigator.geolocation) return setMsg("Location isn't available in this browser.");
    navigator.geolocation.getCurrentPosition(
      (p) => { const mlat = geomagLat(p.coords.latitude, p.coords.longitude); setMine({ mlat, need: kpNeededFor(mlat) }); setMsg(undefined); },
      () => setMsg("Location permission was declined. Find your place in the table instead."));
  };
  return (
    <section className="block">
      <div className="block-head">
        <div>
          <h2>Aurora</h2>
          <p>{cond.aurora.note}</p>
        </div>
      </div>
      <div className="cols">
        <div className="panel">
          <h3>NOAA OVATION aurora forecast</h3>
          <img src={cond.images.aurora_north} alt="Aurora probability over the northern hemisphere" style={{ width: "100%", borderRadius: 6, background: "#000" }} loading="lazy" />
          <p className="note">Valid {cond.aurora.forecast_time ? fmtUTC(cond.aurora.forecast_time) : "—"}. Greener to redder means higher chance of seeing aurora overhead.</p>
        </div>
        <div>
          <h3>Can I see it?</h3>
          <p className="note">Aurora is visible low on the horizon down to about {cond.aurora.view_geomag_lat_now.toFixed(0)}° geomagnetic latitude now,
            and {cond.aurora.view_geomag_lat_24h.toFixed(0)}° if the 24-hour forecast comes true.</p>
          <div className="tablewrap"><table>
            <thead><tr><th>Place</th><th className="num">Geomag. lat.</th><th className="num">Kp needed</th><th>Now</th><th>Next 24 h</th></tr></thead>
            <tbody>{cond.aurora.places.map((p) => (
              <tr key={p.place}><td>{p.place}</td><td className="num">{p.geomag_lat.toFixed(0)}°</td><td className="num">{p.kp_needed == null ? ">9" : p.kp_needed.toFixed(0)}</td>
                <td>{p.possible_now ? "possible" : "no"}</td><td>{p.possible_24h ? "possible" : "no"}</td></tr>
            ))}</tbody>
          </table></div>
          <p style={{ marginTop: 12 }}><button className="link" onClick={locate}>Check my location</button></p>
          {mine && <p>Your geomagnetic latitude is <b>{Math.abs(mine.mlat).toFixed(0)}°</b>. You'd need Kp ≈ <b>{mine.need.toFixed(0)}</b>
            {" "}— {kpNow >= mine.need ? "possible right now!" : kp24 >= mine.need ? "possible within 24 hours." : "not expected in the next 24 hours."}</p>}
          {msg && <p className="note">{msg}</p>}
        </div>
      </div>
    </section>
  );
}
