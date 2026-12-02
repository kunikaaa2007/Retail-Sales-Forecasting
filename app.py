"""Local browser demo for the saved retail sales forecasting model."""
from __future__ import annotations

import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
# Use the bundled interpreter with the project's installed packages. The
# archived .venv launcher may still point to the original author's computer.
SITE_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"
if SITE_PACKAGES.exists():
    sys.path.insert(0, str(SITE_PACKAGES))

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import load_daily, prepare_series
from src.train_models import predict_bundle

MODEL_PATH = ROOT / "models" / "best_model_final.joblib"
COMPARISON_PATH = ROOT / "reports" / "tables" / "model_comparison.csv"
FORECAST_PATH = ROOT / "reports" / "tables" / "future_sales_forecast.csv"
HOST = "127.0.0.1"
PORT = 8765


def make_forecast() -> dict:
    """Load the saved model and recompute its seven-day forecast."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Saved model not found: models/best_model_final.joblib")

    daily = load_daily()
    history = prepare_series(daily)
    bundle = joblib.load(MODEL_PATH)
    cutoff = pd.Timestamp(history.index.max())
    if pd.Timestamp(bundle["cutoff"]) != cutoff:
        raise ValueError("Model cutoff does not match the reliable history cutoff.")

    predictions = np.asarray(predict_bundle(bundle, history, horizon=7), dtype=float)
    dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=7, freq="D")

    # Retain the saved support flags and check fresh inference against the
    # archived forecast artifact before presenting the output.
    saved = pd.read_csv(
        FORECAST_PATH,
        dtype={"SalesDate": "string", "Cutoff": "string"},
    )
    # The project CSV is formatted DD-MM-YYYY (for example, 09-12-2011).
    # Parse explicitly so Windows locale/date inference cannot read it as
    # September 12 instead of December 9.
    saved["SalesDate"] = pd.to_datetime(saved["SalesDate"], format="%d-%m-%Y")
    saved["Cutoff"] = pd.to_datetime(saved["Cutoff"], format="%d-%m-%Y")
    if len(saved) != 7 or not np.allclose(
        predictions,
        saved["PredictedSalesQuantity"].to_numpy(dtype=float),
        rtol=1e-7,
        atol=1e-5,
    ):
        raise ValueError("Fresh predictions do not match the saved forecast artifact.")
    if not pd.DatetimeIndex(dates).equals(pd.DatetimeIndex(saved["SalesDate"])):
        raise ValueError("Forecast dates do not match the saved forecast artifact.")

    comparison = pd.read_csv(COMPARISON_PATH)
    selected = comparison.loc[comparison["Model"] == bundle["name"]]
    baseline = comparison.loc[comparison["Model"] == "Seasonal Naive"]
    if selected.empty or baseline.empty:
        raise ValueError("Expected evaluation rows are missing from model_comparison.csv.")
    model_row, baseline_row = selected.iloc[0], baseline.iloc[0]

    rows = []
    for i, (when, value) in enumerate(zip(dates, predictions), start=1):
        support = str(saved.iloc[i - 1]["WeekdayHasObservedHistory"]).lower() == "true"
        rows.append({
            "date": when.strftime("%Y-%m-%d"),
            "horizon": i,
            "predicted_units": round(float(value), 2),
            "weekday_history": support,
        })

    return {
        "model": str(bundle["name"]),
        "cutoff": cutoff.strftime("%Y-%m-%d"),
        "start_date": dates[0].strftime("%Y-%m-%d"),
        "end_date": dates[-1].strftime("%Y-%m-%d"),
        "evaluation": {
            "test_mae": round(float(model_row["Test_MAE"]), 2),
            "test_rmse": round(float(model_row["Test_RMSE"]), 2),
            "test_r2": round(float(model_row["Test_R2"]), 4),
            "test_wape": round(float(model_row["Test_WAPE"]), 2),
            "test_n": int(model_row["Test_N"]),
            "validation_mae": round(float(model_row["Validation_MAE"]), 2),
            "baseline_test_mae": round(float(baseline_row["Test_MAE"]), 2),
        },
        "forecast": rows,
    }


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Retail Sales Forecasting Demo</title>
<style>
:root{--ink:#172a3a;--muted:#637385;--blue:#245b83;--blue2:#eaf3f8;--gold:#d9a441;--line:#dce4ea;--bg:#f3f6f8;--white:#fff;--green:#2b765b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",Arial,sans-serif}
.top{background:linear-gradient(110deg,#173b57,#286b8c);color:white;padding:27px max(24px,calc((100vw - 1120px)/2));display:flex;justify-content:space-between;align-items:center;gap:20px}
.eyebrow{font-size:12px;text-transform:uppercase;letter-spacing:.14em;color:#c9dce8;font-weight:700}.top h1{font-size:26px;margin:4px 0 2px}.top p{margin:0;color:#e1edf3}.pill{border:1px solid #9ebdcc;border-radius:999px;padding:7px 12px;font-size:12px;white-space:nowrap}
main{max-width:1120px;margin:25px auto;padding:0 22px 36px}.intro{display:flex;justify-content:space-between;gap:18px;align-items:end;margin-bottom:18px}.intro h2{margin:0;font-size:20px}.intro p{color:var(--muted);margin:4px 0 0}.button{background:var(--gold);border:0;border-radius:8px;padding:11px 17px;color:#1d2d38;font-weight:700;font-size:14px;cursor:pointer;box-shadow:0 2px 5px #142f3c20}.button:hover{filter:brightness(.96)}.button:disabled{opacity:.6;cursor:wait}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:13px;margin-bottom:15px}.card,.panel{background:var(--white);border:1px solid var(--line);border-radius:12px;box-shadow:0 3px 12px #20384a08}.card{padding:15px 17px}.label{color:var(--muted);font-size:12px;font-weight:650;text-transform:uppercase;letter-spacing:.06em}.value{font-size:22px;font-weight:750;margin-top:6px}.sub{font-size:12px;color:var(--muted);margin-top:2px}
.grid{display:grid;grid-template-columns:1.15fr .85fr;gap:15px}.panel{padding:18px 19px;margin-bottom:15px}.panel h3{font-size:16px;margin:0 0 3px}.panel .hint{color:var(--muted);font-size:13px;margin:0 0 12px}.chart-wrap{width:100%;overflow:hidden}svg{width:100%;height:auto;display:block}.axis{fill:#728394;font:11px "Segoe UI",Arial}.forecast-line{fill:none;stroke:#24658d;stroke-width:3}.forecast-dot{fill:var(--gold);stroke:white;stroke-width:2}.gridline{stroke:#e8edf1;stroke-width:1}
.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th{text-align:left;background:#f1f6f8;color:#536879;font-size:11px;text-transform:uppercase;letter-spacing:.04em}td,th{padding:10px 9px;border-bottom:1px solid var(--line)}td.num{text-align:right;font-variant-numeric:tabular-nums}.badge{display:inline-block;padding:3px 8px;border-radius:999px;background:#e7f3ed;color:var(--green);font-size:11px;font-weight:700}.badge.warn{background:#fff3dc;color:#8b6417}
.metric-list{display:grid;grid-template-columns:1fr auto;gap:9px 14px;font-size:13px}.metric-list span:nth-child(odd){color:var(--muted)}.metric-list span:nth-child(even){font-weight:700;text-align:right;font-variant-numeric:tabular-nums}.callout{background:var(--blue2);border-left:3px solid var(--blue);padding:11px 13px;border-radius:6px;color:#35546a;font-size:13px;margin-top:15px}.limitations{background:#fff9ec;border-color:#ead9b3}.limitations h3{color:#6c511f}.limitations ul{margin:9px 0 0;padding-left:19px;color:#5e5b50;font-size:13px}.limitations li{margin:5px 0}.footer{color:#758493;font-size:12px;text-align:center;margin-top:6px}.status{min-height:20px;color:var(--muted);font-size:13px;margin-top:7px}.error{color:#a22a2a}.empty{border:1px dashed #cbd7df;border-radius:9px;padding:32px;text-align:center;color:var(--muted);background:#fafcfd}
@media(max-width:850px){.cards{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}.intro{align-items:start;flex-direction:column}.top{align-items:start;flex-direction:column}}@media(max-width:480px){.cards{grid-template-columns:1fr 1fr}.value{font-size:18px}.panel{padding:14px}.top h1{font-size:22px}}
</style></head><body>
<header class="top"><div><div class="eyebrow">Data Mining &amp; Data Warehousing · Case Study</div><h1>Retail Sales Forecasting</h1><p>Saved Random Forest model · Seven-day historical forecast</p></div><div class="pill">Local demo · no retraining</div></header>
<main><section class="intro"><div><h2>Forecast dashboard</h2><p>Generate predictions from the fitted model included with this project.</p></div><button class="button" id="run">Generate forecast</button></section>
<section class="cards"><div class="card"><div class="label">Model</div><div class="value" id="model">Ready</div><div class="sub">Selected using validation MAE</div></div><div class="card"><div class="label">Forecast period</div><div class="value" id="period">—</div><div class="sub">7 calendar days</div></div><div class="card"><div class="label">Test MAE</div><div class="value" id="mae">—</div><div class="sub">Units · 48 observed test targets</div></div><div class="card"><div class="label">Cutoff</div><div class="value" id="cutoff">—</div><div class="sub">Last reliable Phase 2 history date</div></div></section>
<div class="grid"><section class="panel"><h3>Seven-day forecast</h3><p class="hint">Predicted positive merchandise units from the saved model.</p><div id="chart" class="empty">Select “Generate forecast” to calculate predictions.</div><div class="status" id="status" aria-live="polite"></div></section><section class="panel"><h3>Forecast values</h3><p class="hint">Fractional values are expected quantities, not actual counts.</p><div id="table" class="empty">Forecast results will appear here.</div><div class="callout">“No observed weekday history” marks an unsupported extrapolation. It does not establish that the retailer was closed.</div></section></div>
<div class="grid"><section class="panel"><h3>Evaluation snapshot</h3><p class="hint">Historical chronological test results from Phase 2.</p><div class="metric-list" id="metrics"><span>Random Forest test RMSE</span><span>—</span><span>Random Forest test WAPE</span><span>—</span><span>Random Forest validation MAE</span><span>—</span><span>Seasonal-naive test MAE</span><span>—</span></div><div class="callout">Evaluation scores use observed targets only; dates with unknown sales are not treated as zero.</div></section><section class="panel limitations"><h3>Interpretation and limitations</h3><ul><li>This output is a historical forecast for December 2011, not a forecast for today.</li><li>The dataset does not verify retailer opening days, holiday closures, or complete source coverage.</li><li>Return-to-sale associations are candidates; the dataset has no authoritative original-invoice reference.</li><li>This educational prototype is not operationally ready for inventory or closure decisions.</li></ul></section></div>
<div class="footer">Forecast values are recomputed from the saved fitted model and checked against the archived output.</div></main>
<script>
const button=document.getElementById('run');const fmt=n=>Number(n).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
function drawChart(rows){const W=720,H=250,L=55,R=18,T=14,B=38,PW=W-L-R,PH=H-T-B;const v=rows.map(r=>r.predicted_units),max=Math.ceil(Math.max(...v)/5000)*5000,x=i=>L+i*PW/(rows.length-1),y=n=>T+PH-(n/max)*PH;let s='';for(let i=0;i<=4;i++){const n=max*i/4,yy=y(n);s+=`<line class="gridline" x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}"/><text class="axis" x="${L-8}" y="${yy+4}" text-anchor="end">${Math.round(n/1000)}k</text>`}s+=`<polyline class="forecast-line" points="${v.map((n,i)=>`${x(i)},${y(n)}`).join(' ')}"/>`;rows.forEach((r,i)=>{s+=`<circle class="forecast-dot" cx="${x(i)}" cy="${y(r.predicted_units)}" r="5"/><text class="axis" x="${x(i)}" y="${H-12}" text-anchor="middle">${r.date.slice(5)}</text>`});const el=document.getElementById('chart');el.className='chart-wrap';el.innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Line chart of seven forecast values">${s}</svg>`}
function drawTable(rows){const body=rows.map(r=>`<tr><td>${r.date}</td><td class="num">${fmt(r.predicted_units)}</td><td class="num">${r.horizon}</td><td>${r.weekday_history?'<span class="badge">History</span>':'<span class="badge warn">Unsupported</span>'}</td></tr>`).join('');const el=document.getElementById('table');el.className='table-wrap';el.innerHTML=`<table><thead><tr><th>Date</th><th>Predicted units</th><th>Day</th><th>Weekday data</th></tr></thead><tbody>${body}</tbody></table>`}
button.addEventListener('click',async()=>{button.disabled=true;button.textContent='Calculating…';const status=document.getElementById('status');status.className='status';status.textContent='Loading the saved model and recomputing predictions…';try{const res=await fetch('/api/forecast',{method:'POST'}),d=await res.json();if(!res.ok)throw new Error(d.error||'Forecast request failed');document.getElementById('model').textContent=d.model;document.getElementById('period').textContent=`${d.start_date} – ${d.end_date}`;document.getElementById('cutoff').textContent=d.cutoff;document.getElementById('mae').textContent=fmt(d.evaluation.test_mae);drawChart(d.forecast);drawTable(d.forecast);const e=d.evaluation;document.getElementById('metrics').innerHTML=`<span>Random Forest test RMSE</span><span>${fmt(e.test_rmse)} units</span><span>Random Forest test WAPE</span><span>${fmt(e.test_wape)}%</span><span>Random Forest validation MAE</span><span>${fmt(e.validation_mae)} units</span><span>Seasonal-naive test MAE</span><span>${fmt(e.baseline_test_mae)} units</span>`;status.textContent=`Model output reproduced successfully (${e.test_n} observed test targets for evaluation).`}catch(err){status.className='status error';status.textContent=`Could not generate forecast: ${err.message}`}finally{button.disabled=false;button.textContent='Generate forecast'}});
</script></body></html>'''


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def send_body(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self.send_body(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/health":
            self.send_body(200, b'{"status":"ready"}', "application/json; charset=utf-8")
        else:
            self.send_body(404, b"Not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/forecast":
            self.send_body(404, b"Not found", "text/plain; charset=utf-8")
            return
        try:
            body = json.dumps(make_forecast()).encode("utf-8")
            self.send_body(200, body, "application/json; charset=utf-8")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"Forecast error: {message}")
            self.send_body(500, json.dumps({"error": message}).encode("utf-8"), "application/json; charset=utf-8")


def main() -> None:
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8765), DemoHandler)
    except OSError:
        # Keep the demo launchable if the default local port is already in use.
        server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print("Retail Sales Forecasting demo is running locally.")
    print(f"Open {url} if your browser does not open automatically.")
    print("Press Ctrl+C here to stop the demo.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping demo…")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
