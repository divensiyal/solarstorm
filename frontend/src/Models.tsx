import { useEffect, useState } from "react";
import { REPO, getJSON, num } from "./api";

type Version = { version: string; created: string; git_sha: string; release_tag: string; metrics: Record<string, number> };
type Registry = { storm: { production: string | null; versions: Version[] }; flare: { production: string | null; versions: Version[] } };
type Run = { experiment: string; name: string; start: string; status: string; metrics: Record<string, number | null>; params: Record<string, string> };
type ModelsJson = { registry: Registry; experiments: Run[] };
type DeepRep = { version: string; device: string; best_arch: string; archs: Record<string, { best_epoch: number; seconds: number; valid_bss_mean: number;
  horizons: Record<string, { bss_climatology: number; roc_auc: number; pr_auc: number; gbt_test?: { bss_climatology: number }; ensemble_weight?: number;
    ensemble_test?: { bss_climatology: number } }> }> };

export default function Models() {
  const [m, setM] = useState<ModelsJson>();
  const [deep, setDeep] = useState<DeepRep>();
  useEffect(() => {
    getJSON<ModelsJson>("models.json").then(setM).catch(() => undefined);
    getJSON<{ backtest: { deep?: DeepRep } }>("scorecard.json").then((s) => setDeep(s.backtest.deep)).catch(() => undefined);
  }, []);
  return (
    <div className="wrap">
      <section className="hero" style={{ gridTemplateColumns: "1fr" }}>
        <div>
          <h1 className="verdict" style={{ maxWidth: "20ch" }}>The models behind the forecast.</h1>
          <p className="sub">A gradient-boosted tree baseline, then an LSTM and a Transformer trained on a GPU. Every run is tracked in MLflow; every model
            version is stored as a GitHub Release; a new model only goes live if it beats the one in production on validation years.</p>
        </div>
      </section>
      {m && (["storm", "flare"] as const).map((fam) => (
        <section className="block" key={fam}>
          <h2>{fam === "storm" ? "Geomagnetic storm models" : "Solar flare models"}</h2>
          <p className="note">In production: <b>{m.registry[fam].production ?? "none yet"}</b></p>
          <div className="tablewrap"><table>
            <thead><tr><th>Version</th><th>Trained</th><th>Status</th><th>Headline test metrics</th><th>Release</th></tr></thead>
            <tbody>{[...m.registry[fam].versions].reverse().map((v) => (
              <tr key={v.version}>
                <td>{v.version}</td><td>{v.created.slice(0, 16).replace("T", " ")}</td>
                <td>{v.version === m.registry[fam].production ? <b>production</b> : "challenger / retired"}</td>
                <td>{Object.entries(v.metrics).filter(([k]) => /bss|tss/.test(k)).slice(0, 6).map(([k, x]) => `${k} ${num(x, 2)}`).join(" · ")}</td>
                <td><a href={`${REPO}/releases/tag/${v.release_tag}`}>{v.release_tag}</a></td>
              </tr>
            ))}</tbody>
          </table></div>
        </section>
      ))}
      {deep && (
        <section className="block">
          <h2>Deep learning vs the tree baseline</h2>
          <p className="note">Trained on {deep.device === "cuda" ? "an NVIDIA GPU (Modal)" : "CPU (GitHub Actions)"}; the same splits and calibration as the trees.
            Ensemble weight is chosen on validation years only. Best architecture: <b>{deep.best_arch}</b>.</p>
          <div className="tablewrap"><table>
            <thead><tr><th>Model</th><th>Lead time</th><th className="num">Test BSS</th><th className="num">GBT test BSS</th><th className="num">Ensemble weight</th><th className="num">Ensemble BSS</th><th className="num">ROC-AUC</th></tr></thead>
            <tbody>{Object.entries(deep.archs).flatMap(([arch, a]) => Object.entries(a.horizons).map(([h, x]) => (
              <tr key={arch + h}><td>{arch}</td><td>{h} h</td><td className="num">{num(x.bss_climatology, 3)}</td><td className="num">{num(x.gbt_test?.bss_climatology, 3)}</td>
                <td className="num">{x.ensemble_weight ?? "—"}</td><td className="num">{num(x.ensemble_test?.bss_climatology, 3)}</td><td className="num">{num(x.roc_auc, 3)}</td></tr>
            )))}</tbody>
          </table></div>
        </section>
      )}
      {m && m.experiments.length > 0 && (
        <section className="block">
          <h2>Experiment log (MLflow)</h2>
          <div className="tablewrap"><table>
            <thead><tr><th>Experiment</th><th>Run</th><th>Started</th><th>Key metrics</th></tr></thead>
            <tbody>{m.experiments.slice(0, 40).map((r, i) => (
              <tr key={i}><td>{r.experiment}</td><td>{r.name}</td><td>{r.start.slice(0, 16)}</td>
                <td>{Object.entries(r.metrics).filter(([k, v]) => v != null && /bss_climatology|roc_auc$/.test(k)).slice(0, 4).map(([k, v]) => `${k.replace("test.", "")} ${num(v, 3)}`).join(" · ")}</td></tr>
            ))}</tbody>
          </table></div>
        </section>
      )}
    </div>
  );
}
