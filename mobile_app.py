"""Small mobile-friendly web app for single/explain/realtime runs."""

from __future__ import annotations

import argparse
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template_string, request, url_for

from backtest import (
    BacktestConfig,
    explain_forecast_at,
    realtime_single_entry_monitor,
    single_entry_simulation,
)
from data import load_ohlcv_csv
from features import HORIZONS, infer_regime, prepare_feature_bundle
from models import ModelConfig
from policy import PolicyConfig

app = Flask(__name__)


@dataclass
class JobState:
    id: str
    mode: str
    status: str = "queued"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    logs: list[str] = field(default_factory=list)
    result_html: str = ""
    error: str = ""


JOBS: dict[str, JobState] = {}
JOBS_LOCK = threading.Lock()


INDEX_HTML = """
<!doctype html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Trading Agent Mobile</title>
  <style>
    body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 16px; background: #f8fafc; color: #111827; }
    .card { background: #fff; border: 1px solid #d1d5db; border-radius: 12px; padding: 14px; margin-bottom: 12px; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    label { font-size: 13px; display: block; margin-bottom: 4px; }
    input, select, button { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid #9ca3af; font-size: 14px; }
    button { background: #111827; color: #fff; border: none; }
    @media (max-width: 700px) { .row { grid-template-columns: 1fr; } }
    .hint { font-size: 12px; color: #4b5563; }
  </style>
</head>
<body>
  <div class="card">
    <h2 style="margin-top:0;">Trading Agent Mobile</h2>
    <form method="post" action="{{ url_for('start_job') }}">
      <div class="row">
        <div>
          <label>Mode</label>
          <select name="mode">
            <option value="single">Single Entry</option>
            <option value="realtime">Realtime Live Monitor</option>
            <option value="explain">Explain Forecast</option>
          </select>
        </div>
        <div>
          <label>CSV Path</label>
          <input name="csv_path" value="BTCUSDT_1h_binance_vision.csv" />
        </div>
      </div>
      <div class="row">
        <div>
          <label>Timestamp UTC (Single/Explain)</label>
          <input name="timestamp_utc" value="2025-03-25 00:00:00" />
        </div>
        <div>
          <label>Symbol Live</label>
          <input name="symbol" value="BTCUSDT" />
        </div>
      </div>
      <div class="row">
        <div>
          <label>Leverage cap (1..40)</label>
          <input name="lev_cap" value="40.0" />
        </div>
        <div>
          <label>alpha P(liq)</label>
          <input name="alpha_liq" value="0.10" />
        </div>
      </div>
      <div class="row">
        <div>
          <label>poll seconds (Live)</label>
          <input name="poll_seconds" value="20" />
        </div>
        <div>
          <label>max monitor hours (Live)</label>
          <input name="max_monitor_hours" value="24" />
        </div>
      </div>
      <button type="submit">Run</button>
      <p class="hint">Apri questa pagina dal telefono sullo stesso host, oppure deploy su VPS.</p>
    </form>
  </div>
</body>
</html>
"""


JOB_HTML = """
<!doctype html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Job {{ job_id }}</title>
  <style>
    body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 16px; background: #f8fafc; color: #111827; }
    .card { background: #fff; border: 1px solid #d1d5db; border-radius: 12px; padding: 14px; margin-bottom: 12px; }
    pre { white-space: pre-wrap; font-size: 12px; background: #0f172a; color: #e5e7eb; padding: 10px; border-radius: 8px; min-height: 180px; }
    .pill { display: inline-block; padding: 4px 10px; border-radius: 999px; border: 1px solid #9ca3af; font-size: 12px; }
    a { color: #111827; }
    table { border-collapse: collapse; width: 100%; font-size: 12px; }
    td, th { border: 1px solid #d1d5db; padding: 6px; }
  </style>
</head>
<body>
  <div class="card">
    <a href="{{ url_for('index') }}">← New Job</a>
    <h3>Job {{ job_id }}</h3>
    <div>Status: <span id="status" class="pill">loading</span></div>
  </div>
  <div class="card">
    <h4>Logs</h4>
    <pre id="logs"></pre>
  </div>
  <div class="card">
    <h4>Result</h4>
    <div id="result"></div>
    <div id="error" style="color:#b91c1c;"></div>
  </div>
  <script>
    async function poll() {
      const res = await fetch("{{ url_for('job_status', job_id=job_id) }}");
      const data = await res.json();
      document.getElementById("status").textContent = data.status;
      document.getElementById("logs").textContent = data.logs.join("\\n");
      document.getElementById("result").innerHTML = data.result_html || "";
      document.getElementById("error").textContent = data.error || "";
      if (data.status === "queued" || data.status === "running") {
        setTimeout(poll, 2000);
      }
    }
    poll();
  </script>
</body>
</html>
"""


def _append_log(job_id: str, msg: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        job.logs.append(f"[{ts} UTC] {msg}")


def _parse_timestamp_utc(s: str) -> pd.Timestamp:
    ts = pd.Timestamp(s.strip())
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def _run_job(job_id: str, form: dict[str, str]) -> None:
    with JOBS_LOCK:
        JOBS[job_id].status = "running"

    try:
        mode = form.get("mode", "single").strip().lower()
        csv_path = Path(form.get("csv_path", "BTCUSDT_1h_binance_vision.csv").strip())
        symbol = form.get("symbol", "BTCUSDT").strip().upper() or "BTCUSDT"
        lev_cap = max(1.0, min(40.0, float(form.get("lev_cap", "40.0"))))
        alpha_liq = float(form.get("alpha_liq", "0.10"))
        poll_seconds = max(5, int(float(form.get("poll_seconds", "20"))))
        max_monitor_hours = max(1.0, float(form.get("max_monitor_hours", "24")))

        bt_cfg = BacktestConfig(
            horizons=tuple(HORIZONS),
            train_years=2,
            test_months=3,
            step_months=1,
        )
        model_cfg = ModelConfig(max_train_rows=32000, n_neighbors=140)
        policy_cfg = PolicyConfig(
            alpha_liq=alpha_liq,
            leverage_cap=lev_cap,
            fee_bps=bt_cfg.fee_bps,
            slippage_bps=bt_cfg.slippage_bps,
        )

        if mode == "explain":
            _append_log(job_id, f"Loading data: {csv_path}")
            df, rep = load_ohlcv_csv(csv_path)
            _append_log(job_id, f"Loaded rows={rep.rows_final} range={rep.start_ts} -> {rep.end_ts}")
            bundle = prepare_feature_bundle(df, horizons=HORIZONS, dropna=False)
            frame = bundle.frame.copy()
            frame["regime"] = infer_regime(frame)
            ts = _parse_timestamp_utc(form.get("timestamp_utc", "2025-03-25 00:00:00"))
            fc, real_ts = explain_forecast_at(frame, bundle.feature_cols, bundle.horizons, ts, bt_cfg, model_cfg)
            rows = []
            for h in bundle.horizons:
                ret = np.asarray(fc.data[h]["ret"]["samples"], dtype=float)
                rows.append(
                    {
                        "H": h,
                        "q10": float(fc.data[h]["ret"]["q10"]),
                        "q50": float(fc.data[h]["ret"]["q50"]),
                        "q90": float(fc.data[h]["ret"]["q90"]),
                        "P_up": float(np.mean(ret > 0.0)),
                        "P_down": float(np.mean(ret < 0.0)),
                    }
                )
            tab = pd.DataFrame(rows)
            html = f"<p>timestamp used: {real_ts}</p>" + tab.to_html(index=False, border=0)
            with JOBS_LOCK:
                JOBS[job_id].result_html = html

        elif mode == "realtime":
            _append_log(
                job_id,
                f"Realtime monitor start symbol={symbol} poll={poll_seconds}s max_h={max_monitor_hours} "
                "(live-only mode, no local CSV load).",
            )
            res = realtime_single_entry_monitor(
                ohlcv=pd.DataFrame(),
                horizons=HORIZONS,
                bt_cfg=bt_cfg,
                model_cfg=model_cfg,
                policy_cfg=policy_cfg,
                symbol=symbol,
                poll_seconds=poll_seconds,
                max_monitor_hours=max_monitor_hours,
                directional_hold_threshold=0.60,
                directional_exit_threshold=0.45,
                directional_exit_confirm_bars=3,
                log_fn=lambda m: _append_log(job_id, m),
            )
            side_name = "LONG" if res.entry_side > 0 else "SHORT"
            html = (
                f"<p>status={res.status}</p>"
                f"<p>entry={res.entry_ts} side={side_name} lev={res.entry_leverage:.2f} price={res.entry_price:.2f}</p>"
                f"<p>exit={res.exit_ts} price={res.exit_price} reason={res.exit_reason}</p>"
                f"<p>hold_hours={res.hold_hours:.2f} final_equity={res.final_equity:.4f}</p>"
            )
            with JOBS_LOCK:
                JOBS[job_id].result_html = html

        else:
            _append_log(job_id, f"Loading data: {csv_path}")
            df, rep = load_ohlcv_csv(csv_path)
            _append_log(job_id, f"Loaded rows={rep.rows_final} range={rep.start_ts} -> {rep.end_ts}")
            bundle = prepare_feature_bundle(df, horizons=HORIZONS, dropna=False)
            frame = bundle.frame.copy()
            frame["regime"] = infer_regime(frame)
            ts = _parse_timestamp_utc(form.get("timestamp_utc", "2025-03-25 00:00:00"))
            _append_log(job_id, f"Single entry from {ts}")
            sim = single_entry_simulation(
                frame=frame,
                feature_cols=bundle.feature_cols,
                horizons=bundle.horizons,
                entry_ts=ts,
                bt_cfg=bt_cfg,
                model_cfg=model_cfg,
                policy_cfg=policy_cfg,
                log_fn=lambda m: _append_log(job_id, m),
            )
            eq = float(sim.equity_curve.iloc[-1]) if not sim.equity_curve.empty else np.nan
            trades = sim.trade_log.tail(10).to_html(index=False, border=0) if not sim.trade_log.empty else "<p>No trades.</p>"
            html = f"<p>steps={len(sim.step_log)} trades={len(sim.trade_log)} final_equity={eq:.4f}</p>{trades}"
            with JOBS_LOCK:
                JOBS[job_id].result_html = html

        with JOBS_LOCK:
            JOBS[job_id].status = "done"

    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id].status = "error"
            JOBS[job_id].error = str(exc)
        _append_log(job_id, f"ERROR: {exc}")


@app.get("/")
def index():
    return render_template_string(INDEX_HTML)


@app.post("/start")
def start_job():
    mode = request.form.get("mode", "single").strip().lower()
    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = JobState(id=job_id, mode=mode)
    form = {k: v for k, v in request.form.items()}
    th = threading.Thread(target=_run_job, args=(job_id, form), daemon=True)
    th.start()
    return redirect(url_for("job_page", job_id=job_id))


@app.get("/job/<job_id>")
def job_page(job_id: str):
    return render_template_string(JOB_HTML, job_id=job_id)


@app.get("/api/job/<job_id>")
def job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"status": "not_found", "logs": [], "result_html": "", "error": "job not found"}), 404
        return jsonify(
            {
                "id": job.id,
                "mode": job.mode,
                "status": job.status,
                "logs": job.logs[-500:],
                "result_html": job.result_html,
                "error": job.error,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Mobile web app for trading agent")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
