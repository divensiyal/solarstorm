import { useEffect, useState } from "react";
import { REPO, getJSON } from "./api";
import { Legend, TimeChart } from "./charts";

type Compare = { title: string; note: string; unit: string; log?: boolean;
  series: { name: string; source: "aditya" | "noaa"; points: [string, number | null][] }[] };
type Summary = { generated: string; files: { name: string; payload: string; level: string; rows: number; start: string; end: string }[];
  comparisons: Compare[]; findings: string[] };

const PAYLOADS: [string, string, string, string][] = [
  ["VELC", "Visible Emission Line Coronagraph", "remote sensing", "Blocks the disk to image and take spectra of the corona — where CMEs are born."],
  ["SUIT", "Solar Ultraviolet Imaging Telescope", "remote sensing", "Full-disk near-UV images of the photosphere and chromosphere: sunspots, plages, flare ribbons."],
  ["SoLEXS", "Solar Low Energy X-ray Spectrometer", "remote sensing", "Soft X-rays — the same band NOAA uses to classify flares (C, M, X)."],
  ["HEL1OS", "High Energy L1 Orbiting X-ray Spectrometer", "remote sensing", "Hard X-rays from electrons accelerated in the impulsive phase of flares."],
  ["ASPEX", "Aditya Solar wind Particle EXperiment (SWIS, STEPS)", "in situ", "Solar-wind ions — speed, density, temperature — the inputs our storm model uses."],
  ["PAPA", "Plasma Analyser Package for Aditya", "in situ", "Solar-wind electrons and ions, including their composition."],
  ["MAG", "Magnetometer", "in situ", "The interplanetary magnetic field at L1 — including Bz, the single most important storm driver."],
];

export default function India() {
  const [sum, setSum] = useState<Summary | null>(null);
  useEffect(() => { getJSON<Summary>("aditya/summary.json").then(setSum).catch(() => setSum(null)); }, []);
  return (
    <div className="wrap">
      <section className="hero" style={{ gridTemplateColumns: "1fr" }}>
        <div>
          <h1 className="verdict" style={{ maxWidth: "20ch" }}>Aditya-L1: India's observatory at L1.</h1>
          <p className="sub">ISRO launched Aditya-L1 on 2 September 2023 and placed it in a halo orbit around the Sun–Earth L1 point on 6 January 2024 —
            the same vantage point as the NOAA and NASA spacecraft whose data drive Solarstorm. Here we put its measurements side by side with theirs.</p>
        </div>
      </section>
      <section className="block">
        <h2>Seven instruments, two jobs</h2>
        <p className="note">Four look at the Sun (remote sensing); three sample the solar wind flowing past the spacecraft (in situ).</p>
        <div className="tablewrap"><table>
          <thead><tr><th>Payload</th><th>Name</th><th>Type</th><th>What it tells us — and where it fits in Solarstorm</th></tr></thead>
          <tbody>{PAYLOADS.map(([k, n, t, w]) => <tr key={k}><td><b>{k}</b></td><td>{n}</td><td>{t}</td><td>{w}</td></tr>)}</tbody>
        </table></div>
      </section>
      <section className="block">
        <h2>Aditya-L1 vs NOAA, event by event</h2>
        {sum ? (
          <>
            <p className="note">Generated {sum.generated.slice(0, 10)} from {sum.files.length} PRADAN files ({sum.files.map((f) => f.payload).filter((v, i, a) => a.indexOf(v) === i).join(", ")}).</p>
            {sum.findings.length > 0 && <ul>{sum.findings.map((f) => <li key={f}>{f}</li>)}</ul>}
            <div className="cols">
              {sum.comparisons.map((c) => (
                <div className="panel" key={c.title}>
                  <h3>{c.title}</h3><p className="note">{c.note}</p>
                  <Legend items={c.series.map((s, i) => ({ name: s.name, color: s.source === "aditya" ? "var(--s1)" : "var(--s2)", dash: i > 1 }))} />
                  <TimeChart ariaLabel={c.title} height={220} log={c.log} yFormat={(y) => c.log ? y.toExponential(0) : `${Math.round(y * 10) / 10}`}
                    series={c.series.map((s) => ({ kind: "line" as const, name: s.name, color: s.source === "aditya" ? "var(--s1)" : "var(--s2)", width: 1.5,
                      points: s.points.map(([t, y]) => ({ t: new Date(t).getTime(), y })) }))} />
                </div>
              ))}
            </div>
          </>
        ) : (
          <div className="banner">
            <p><b>Waiting for Aditya-L1 data.</b> ISRO distributes it through the PRADAN portal, which needs a free registration, so these files are downloaded by hand
              and processed by <a href={`${REPO}/blob/main/backend/training/aditya_explore.py`}>aditya_explore.py</a>.</p>
            <p>Once they're in, this section compares, for the 10–12 May 2024 superstorm and the 3 October 2024 X9.0 flare:</p>
            <ul>
              <li>Aditya-L1 <b>MAG</b> Bz and <b>ASPEX-SWIS</b> solar-wind speed vs NOAA's L1 data — did both see the CME arrive at the same time?</li>
              <li>Aditya-L1 <b>SoLEXS</b> soft X-rays vs GOES — the same flare from two observatories, and how their timing and shape agree.</li>
              <li>A <b>SUIT</b> near-UV image of the flaring region.</li>
            </ul>
          </div>
        )}
      </section>
    </div>
  );
}
