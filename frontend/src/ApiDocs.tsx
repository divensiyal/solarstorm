import { useEffect, useState } from "react";
import { REPO, getJSON } from "./api";

type Index = { endpoints: Record<string, string>; base_url: string; update_cadence: string; updated: string };

const PY = `import requests

BASE = "https://divensiyal.github.io/solarstorm/api/v1"

storm = requests.get(f"{BASE}/storm/latest.json", timeout=10).json()
p24 = next(h["p_storm"] for h in storm["horizons"] if h["hours"] == 24)
print(f"P(storm within 24 h) = {p24:.0%}")

# Inputs for an atmospheric-density model (e.g. NRLMSISE-00) when propagating orbits
drag = requests.get(f"{BASE}/drag/latest.json", timeout=10).json()
for point in drag["kp_3h"]:          # observed -> Solarstorm (0-24 h) -> NOAA (to day 3)
    print(point["time"], point["kp"], point["ap"], point["source"])
print("F10.7:", drag["f107_observed"], "81-day mean:", drag["f107_81day_mean"])`;

export default function ApiDocs() {
  const [idx, setIdx] = useState<Index>();
  const [sample, setSample] = useState<string>("");
  useEffect(() => {
    getJSON<Index>("index.json").then(setIdx).catch(() => undefined);
    getJSON<unknown>("storm/latest.json").then((j) => setSample(JSON.stringify(j, null, 2))).catch(() => undefined);
  }, []);
  return (
    <div className="wrap">
      <section className="hero" style={{ gridTemplateColumns: "1fr" }}>
        <div>
          <h1 className="verdict" style={{ maxWidth: "20ch" }}>Use the forecast in your own code.</h1>
          <p className="sub">Plain JSON over HTTPS, updated hourly, no key needed, CORS open. Served from a CDN, so it's up even when nothing else is.
            Schemas are versioned (<code>/v1/</code>); a breaking change would get <code>/v2/</code>.</p>
        </div>
      </section>
      <section className="block">
        <h2>Endpoints</h2>
        <p className="note">Base URL: <code>{idx?.base_url ?? "https://divensiyal.github.io/solarstorm/api/v1/"}</code></p>
        <div className="tablewrap"><table>
          <thead><tr><th>Path</th><th>What you get</th></tr></thead>
          <tbody>{Object.entries(idx?.endpoints ?? {}).map(([p, d]) => (
            <tr key={p}><td><a href={`./api/v1/${p}`}><code>{p}</code></a></td><td>{d}</td></tr>
          ))}</tbody>
        </table></div>
        <p className="note" style={{ marginTop: 10 }}>Need history or queries (e.g. observed Kp over a past window)? The FastAPI service in
          {" "}<a href={`${REPO}/tree/main/backend/solarstorm/api`}>backend/solarstorm/api</a> serves the same schemas plus <code>/v1/storm/history</code> and
          {" "}<code>/v1/kp/observed</code>, with interactive docs at <code>/docs</code>.</p>
      </section>
      <section className="block">
        <h2>Example: Python</h2>
        <pre>{PY}</pre>
      </section>
      <section className="block">
        <h2>Live response: storm/latest.json</h2>
        <pre style={{ maxHeight: 420 }}>{sample || "Loading…"}</pre>
      </section>
    </div>
  );
}
