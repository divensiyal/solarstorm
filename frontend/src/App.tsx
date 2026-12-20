import { useEffect, useState } from "react";
import { REPO, getJSON, timeAgo } from "./api";
import Now from "./Now";
import Scorecard from "./Scorecard";
import Models from "./Models";
import India from "./India";
import ApiDocs from "./ApiDocs";

const ROUTES: [string, string][] = [["", "Now"], ["scorecard", "Scorecard"], ["models", "Models"], ["india", "India's solar mission"], ["api", "API"]];

function useRoute() {
  const get = () => window.location.hash.replace(/^#\/?/, "").split("?")[0];
  const [r, setR] = useState(get());
  useEffect(() => {
    const on = () => { setR(get()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return r;
}

type Health = { run_time: string; status: string; errors: Record<string, string>; store?: string;
  freshness: { solar_wind_last_hour: string | null; kp_last_bin: string | null }; models: { storm: string | null; flare: string | null } };

export default function App() {
  const route = useRoute();
  const [health, setHealth] = useState<Health>();
  useEffect(() => { getJSON<Health>("health.json").then(setHealth).catch(() => undefined); }, [route]);
  const Page = { "": Now, scorecard: Scorecard, models: Models, india: India, api: ApiDocs }[route] ?? Now;
  return (
    <>
      <header className="top">
        <div className="wrap">
          <a className="brand" href="#/"><span className="dot" aria-hidden />Solarstorm</a>
          <nav aria-label="Sections">
            {ROUTES.map(([path, label]) => (
              <a key={path} href={`#/${path}`} aria-current={route === path ? "page" : undefined}>{label}</a>
            ))}
          </nav>
          <span className="updated">{health ? `Updated ${timeAgo(health.run_time)}${health.status !== "ok" ? " · degraded" : ""}` : ""}</span>
        </div>
      </header>
      <main><Page /></main>
      <footer>
        <div className="wrap">
          <div>
            <b>Solarstorm</b> forecasts geomagnetic storms and solar flares with machine learning and checks every forecast
            against what happened and against NOAA's official forecast. Not an official warning service — for decisions, use{" "}
            <a href="https://www.swpc.noaa.gov/">NOAA SWPC</a>.
          </div>
          <div>
            Data: NOAA SWPC (SOLAR-1 solar wind, GOES X-rays and protons, Kp), NASA OMNIWeb (1995–today, training),
            Sun images from NOAA GOES (SUVI, CCOR-2), NASA SDO and ESA/NASA SOHO via SWPC, CelesTrak via <a href="https://github.com/divensiyal/overhead">Overhead</a>.
          </div>
          <div>
            Pipeline {health?.status ?? "—"} · store {health?.store ?? "—"} · storm model {health?.models.storm ?? "—"} · flare model {health?.models.flare ?? "—"}<br />
            <a href={REPO}>Source on GitHub</a> · <a href="#/api">API for developers</a>
          </div>
        </div>
      </footer>
    </>
  );
}
