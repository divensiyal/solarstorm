# Solarstorm

**A space-weather forecaster.** Machine-learning forecasts of geomagnetic storms (3, 6, 12 and 24 hours ahead) and solar flares (next 24 hours), refreshed every hour from NOAA's live data, checked against what actually happened, and benchmarked against NOAA's official forecasts.

- **Live dashboard:** https://divensiyal.github.io/solarstorm/
- **JSON API:** https://divensiyal.github.io/solarstorm/api/v1/index.json
- Second project in a three-part ladder: [Overhead](https://github.com/divensiyal/overhead) (satellite tracker) → **Solarstorm** → Kessler (orbital collision prediction, which consumes this project's drag API).

| | |
|---|---|
| **Storm forecast** | P(Kp ≥ 5−, i.e. NOAA G1+) within the next 3/6/12/24 h, plus Kp quantiles (10/50/90%) at each lead time. |
| **Flare forecast** | P(at least one M-class) and P(X-class) flare in the next 24 h. |
| **Dashboard** | Live L1 solar wind (SOLAR-1), Bz/speed/density, GOES X-rays, Kp history + forecasts, Sun images (SUVI, SDO/HMI, CCOR-2, LASCO), aurora outlook with a "check my location" button, risk levels for satellites, GPS, HF radio and power grids. |
| **Scorecard** | Every forecast verified hourly against observed Kp/flares; Solarstorm vs NOAA vs persistence; plus a 2019–2026 backtest. |
| **Telegram bot** | `/start`, `/status`, `/threshold 40`, `/location 32.8 79.0`, `/flares on`; alerts when a storm becomes likely. |
| **India's solar mission** | Aditya-L1 instruments and (once PRADAN data is added) side-by-side comparisons with NOAA/NASA L1 data. |

## Architecture

```mermaid
flowchart LR
  SWPC[(NOAA SWPC live<br/>SOLAR-1, GOES, Kp, NOAA forecasts)] --> H
  CT[(CelesTrak via Overhead)] --> H
  HIST[(NASA OMNI + NOAA archives<br/>1995 to today)] --> D
  subgraph GHA[GitHub Actions]
    H[hourly pipeline<br/>fetch · predict · store · score · publish]
    D[dataset build<br/>monthly] --> T[training<br/>LightGBM + LSTM/Transformer<br/>Modal GPU · MLflow]
    B[Telegram bot<br/>every 10 min]
  end
  T --> R[(GitHub Releases<br/>+ registry.json)] --> H
  H --> P[GitHub Pages<br/>dashboard + /api/v1]
  H --> DB[(Supabase Postgres<br/>or SQLite on data branch)] --> API[FastAPI on Render]
  P --> B --> TG[Telegram]
  P --> K[Kessler]
```

## Results (held-out years 2019–2026)

The scorecard page shows the full, current numbers: [Scorecard](https://divensiyal.github.io/solarstorm/#/scorecard). Highlights from the evaluation report in `backend/reports/storm_latest.json`: the storm model clearly beats persistence at every lead time and beats NOAA's deterministic 3-hourly Kp forecast on yes/no skill (TSS) and Kp error over 2022–2026, while NOAA's coronagraph-based CME tracking still gives it an edge for storms that arrive with little warning in the solar wind.

## Repository layout

```
backend/
  solarstorm/        Python package (sources, physics, features, targets, models, pipeline, api, alerts)
  training/          dataset build, GBT + deep training, Modal GPU app, releases, Aditya-L1 exploration
  tests/             pytest suite on real captured NOAA/NASA payloads (fixtures/)
  models/registry.json, reports/   production model pointer and evaluation reports
  Dockerfile, requirements.txt
frontend/            React + Vite + TypeScript dashboard
render.yaml, docker-compose.yml
.github/workflows/   hourly.yml, train.yml, dataset.yml, bot.yml, ci.yml
```
Data lives on branches: `dataset` (training Parquet), `data` (SQLite forecast store), `gh-pages` (site + API), `mlflow`, `botstate` (encrypted).

## Run it locally

```bash
cd backend && python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,bot,api,train]"
pytest -q
# training data: git fetch origin dataset && git -C .. archive origin/dataset processed | tar -x -C data
python training/train_gbt.py --data data/processed --family all
python -m solarstorm.pipeline.run_hourly --store data/store/solarstorm.sqlite --site site
cd ../frontend && npm ci && npm run dev        # proxies /api to the live site
```
GPU training: `modal run backend/training/modal_app.py --arch "lstm transformer"`.

## Configuration (GitHub → Settings → Secrets and variables → Actions)

| Secret | Used by | Effect |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | bot.yml | turns the Telegram bot on |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | train.yml | deep models train on a Modal T4 GPU (else CPU on Actions) |
| `DATABASE_URL` | hourly.yml, Render | Supabase Postgres store (same project as Overhead, `solarstorm` schema); else SQLite on the `data` branch |
| `MLFLOW_TRACKING_URI` (+ user/password) | train.yml | log runs to a hosted MLflow server; else a SQLite MLflow store on the `mlflow` branch |

The FastAPI service deploys to Render as a Blueprint (`render.yaml`), exactly like Overhead's API.

## Data sources and credits

NOAA Space Weather Prediction Center (real-time products, forecasts, archives), NASA GSFC SPDF OMNIWeb, NOAA NCEI, NASA SDO/HMI and GOES SUVI images via SWPC, ESA/NASA SOHO, CelesTrak, ISRO ISSDC PRADAN (Aditya-L1). Not an official warning service.
