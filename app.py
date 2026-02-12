"""Tkinter app for probabilistic multi-horizon BTCUSDT 1H research/backtest."""

from __future__ import annotations

import queue
import threading
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from backtest import (
    BacktestConfig,
    explain_forecast_at,
    realtime_single_entry_monitor,
    single_entry_simulation,
    walk_forward_backtest,
)
from data import generate_synthetic_btc_1h_csv, load_ohlcv_csv
from features import HORIZONS, infer_regime, prepare_feature_bundle
from metrics import performance_to_lines
from models import ModelConfig
from policy import PolicyConfig, suggest_max_leverage


class ResearchApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Probabilistic Multi-Horizon Trading Research Agent (BTCUSDT 1H)")
        self.geometry("1180x760")

        self.msg_queue: queue.Queue[str] = queue.Queue()
        self.worker: threading.Thread | None = None

        self._build_ui()
        self.after(150, self._poll_queue)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        row1 = ttk.Frame(root)
        row1.pack(fill="x", pady=4)

        ttk.Label(row1, text="CSV Path:").pack(side="left")
        self.path_var = tk.StringVar(value="BTCUSDT_1h_binance_vision.csv")
        ttk.Entry(row1, textvariable=self.path_var, width=80).pack(side="left", padx=6)
        ttk.Button(row1, text="Browse", command=self._browse).pack(side="left")

        row2 = ttk.Frame(root)
        row2.pack(fill="x", pady=4)

        ttk.Label(row2, text="Mode:").pack(side="left")
        self.mode_var = tk.StringVar(value="Explain forecast @ t")
        ttk.Combobox(
            row2,
            textvariable=self.mode_var,
            values=[
                "Explain forecast @ t",
                "Single entry sim",
                "Realtime live monitor",
                "Walk-forward backtest",
            ],
            state="readonly",
            width=28,
        ).pack(side="left", padx=6)

        ttk.Label(row2, text="Timestamp UTC (for Explain/Single):").pack(side="left", padx=(12, 4))
        self.ts_var = tk.StringVar(value="2024-01-01 00:00:00")
        ttk.Entry(row2, textvariable=self.ts_var, width=24).pack(side="left")

        row3 = ttk.Frame(root)
        row3.pack(fill="x", pady=4)

        self.train_years = tk.StringVar(value="2")
        self.test_months = tk.StringVar(value="3")
        self.step_months = tk.StringVar(value="1")
        self.alpha_liq = tk.StringVar(value="0.10")
        self.enter_thr = tk.StringVar(value="0.0004")
        self.tail_thr = tk.StringVar(value="0.22")
        self.lev_cap = tk.StringVar(value="40.0")

        self._param_entry(row3, "Train years", self.train_years, 6)
        self._param_entry(row3, "Test months", self.test_months, 6)
        self._param_entry(row3, "Step months", self.step_months, 6)
        self._param_entry(row3, "alpha P(liq)", self.alpha_liq, 8)
        self._param_entry(row3, "enter thr", self.enter_thr, 8)
        self._param_entry(row3, "tail thr", self.tail_thr, 8)
        self._param_entry(row3, "lev cap", self.lev_cap, 6)

        row4 = ttk.Frame(root)
        row4.pack(fill="x", pady=6)
        ttk.Label(row4, text="Live symbol").pack(side="left")
        self.live_symbol = tk.StringVar(value="BTCUSDT")
        ttk.Entry(row4, textvariable=self.live_symbol, width=10).pack(side="left", padx=(4, 10))
        ttk.Label(row4, text="poll s").pack(side="left")
        self.live_poll_s = tk.StringVar(value="20")
        ttk.Entry(row4, textvariable=self.live_poll_s, width=5).pack(side="left", padx=(4, 10))
        ttk.Label(row4, text="max h").pack(side="left")
        self.live_max_h = tk.StringVar(value="72")
        ttk.Entry(row4, textvariable=self.live_max_h, width=6).pack(side="left", padx=(4, 10))

        self.run_btn = ttk.Button(row4, text="Run", command=self._run)
        self.run_btn.pack(side="left")

        self.log_text = ScrolledText(root, wrap="word", height=34)
        self.log_text.pack(fill="both", expand=True, pady=8)

    def _param_entry(self, parent: ttk.Frame, label: str, var: tk.StringVar, width: int) -> None:
        ttk.Label(parent, text=label).pack(side="left", padx=(8, 2))
        ttk.Entry(parent, textvariable=var, width=width).pack(side="left")

    def _browse(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if p:
            self.path_var.set(p)

    def _log(self, msg: str) -> None:
        self.msg_queue.put(msg)

    def _poll_queue(self) -> None:
        while True:
            try:
                msg = self.msg_queue.get_nowait()
            except queue.Empty:
                break
            self.log_text.insert("end", msg + "\n")
            self.log_text.see("end")
        self.after(150, self._poll_queue)

    def _run(self) -> None:
        if self.worker and self.worker.is_alive():
            self._log("Worker already running.")
            return
        self.run_btn.configure(state="disabled")
        self.log_text.delete("1.0", "end")
        self.worker = threading.Thread(target=self._worker_main, daemon=True)
        self.worker.start()

    def _worker_main(self) -> None:
        try:
            path = Path(self.path_var.get().strip())
            if not path.exists():
                self._log("CSV not found. Generating synthetic BTCUSDT 1H dataset for smoke test...")
                path = generate_synthetic_btc_1h_csv(out_csv="synthetic_btcusdt_1h.csv")

            df, rep = load_ohlcv_csv(path)
            self._log(
                f"Loaded: {rep.path} | rows={rep.rows_final} | range={rep.start_ts} -> {rep.end_ts}"
            )

            bundle = prepare_feature_bundle(df, horizons=HORIZONS, dropna=False)
            frame = bundle.frame.copy()
            frame["regime"] = infer_regime(frame)
            feature_cols = bundle.feature_cols
            horizons = bundle.horizons

            bt_cfg = BacktestConfig(
                horizons=tuple(horizons),
                train_years=int(self.train_years.get()),
                test_months=int(self.test_months.get()),
                step_months=int(self.step_months.get()),
            )
            model_cfg = ModelConfig(max_train_rows=32000, n_neighbors=140)
            lev_cap = float(self.lev_cap.get())
            lev_cap = max(1.0, min(40.0, lev_cap))
            if lev_cap != float(self.lev_cap.get()):
                self._log(f"[INFO] lev cap clamped to {lev_cap:.2f} (allowed range: 1..40)")

            policy_cfg = PolicyConfig(
                alpha_liq=float(self.alpha_liq.get()),
                enter_threshold=float(self.enter_thr.get()),
                tail_risk_threshold=float(self.tail_thr.get()),
                leverage_cap=lev_cap,
                fee_bps=bt_cfg.fee_bps,
                slippage_bps=bt_cfg.slippage_bps,
            )

            mode = self.mode_var.get()
            if mode == "Explain forecast @ t":
                self._run_explain(frame, feature_cols, horizons, bt_cfg, model_cfg, policy_cfg)
            elif mode == "Single entry sim":
                self._run_single(frame, feature_cols, horizons, bt_cfg, model_cfg, policy_cfg)
            elif mode == "Realtime live monitor":
                self._run_realtime(df, horizons, bt_cfg, model_cfg, policy_cfg)
            else:
                self._run_walkforward(frame, feature_cols, horizons, bt_cfg, model_cfg, policy_cfg)

        except Exception as exc:
            self._log("ERROR:\n" + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
        finally:
            self.run_btn.configure(state="normal")

    def _parse_ts(self) -> pd.Timestamp:
        ts = pd.Timestamp(self.ts_var.get().strip())
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts

    def _run_explain(
        self,
        frame: pd.DataFrame,
        feature_cols: list[str],
        horizons: list[int],
        bt_cfg: BacktestConfig,
        model_cfg: ModelConfig,
        policy_cfg: PolicyConfig,
    ) -> None:
        ts = self._parse_ts()
        fc, real_ts = explain_forecast_at(frame, feature_cols, horizons, ts, bt_cfg, model_cfg)

        self._log("[EXPLAIN] every forecast at time t uses only rows <= t.")
        self._log(f"timestamp used: {real_ts}")

        rows = []
        for h in horizons:
            ret_samples = np.asarray(fc.data[h]["ret"]["samples"], dtype=float)
            mae_l = np.asarray(fc.data[h]["mae_long"]["samples"], dtype=float)
            mae_s = np.asarray(fc.data[h]["mae_short"]["samples"], dtype=float)

            lev_long, p_liq_long = suggest_max_leverage(
                mae_l,
                side=1,
                alpha=policy_cfg.alpha_liq,
                cap=policy_cfg.leverage_cap,
                step=policy_cfg.leverage_step,
                buffer=policy_cfg.leverage_buffer,
            )
            lev_short, p_liq_short = suggest_max_leverage(
                mae_s,
                side=-1,
                alpha=policy_cfg.alpha_liq,
                cap=policy_cfg.leverage_cap,
                step=policy_cfg.leverage_step,
                buffer=policy_cfg.leverage_buffer,
            )

            rows.append(
                {
                    "H": h,
                    "q10": float(fc.data[h]["ret"]["q10"]),
                    "q50": float(fc.data[h]["ret"]["q50"]),
                    "q90": float(fc.data[h]["ret"]["q90"]),
                    "P_dir_long": float(np.mean(ret_samples > 0.0)),
                    "P_dir_short": float(np.mean(ret_samples < 0.0)),
                    "E_ret_long": float(np.mean(ret_samples)),
                    "E_ret_short": float(np.mean(-ret_samples)),
                    "maeL_q10": float(np.quantile(mae_l, 0.1)),
                    "maeL_q50": float(np.quantile(mae_l, 0.5)),
                    "maeL_q90": float(np.quantile(mae_l, 0.9)),
                    "maeS_q10": float(np.quantile(mae_s, 0.1)),
                    "maeS_q50": float(np.quantile(mae_s, 0.5)),
                    "maeS_q90": float(np.quantile(mae_s, 0.9)),
                    "lev_long": lev_long,
                    "lev_short": lev_short,
                    "P_liq_long": p_liq_long,
                    "P_liq_short": p_liq_short,
                }
            )

        tab = pd.DataFrame(rows)
        self._log(tab.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    def _run_single(
        self,
        frame: pd.DataFrame,
        feature_cols: list[str],
        horizons: list[int],
        bt_cfg: BacktestConfig,
        model_cfg: ModelConfig,
        policy_cfg: PolicyConfig,
    ) -> None:
        ts = self._parse_ts()
        self._log(
            "[SINGLE] Ingresso forzato al timestamp selezionato; singolo trade senza re-entry/flip; "
            "check direzionale multi-orizzonte ogni ora: si tiene finché il supporto resta favorevole, "
            "si esce su deterioramento confermato."
        )
        sim = single_entry_simulation(
            frame=frame,
            feature_cols=feature_cols,
            horizons=horizons,
            entry_ts=ts,
            bt_cfg=bt_cfg,
            model_cfg=model_cfg,
            policy_cfg=policy_cfg,
            log_fn=self._log,
        )

        if sim.step_log.empty:
            self._log("No steps generated.")
            return

        self._log("\n[Single Entry Summary]")
        self._log(f"steps={len(sim.step_log)} trades={len(sim.trade_log)} final_equity={sim.equity_curve.iloc[-1]:.4f}")

        if not sim.trade_log.empty:
            self._log(sim.trade_log.tail(12).to_string(index=False))

        self._plot_single(frame, sim, ts)

    def _plot_single(self, frame: pd.DataFrame, sim, entry_ts: pd.Timestamp) -> None:
        end_ts = sim.equity_curve.index[-1]
        price_slice = frame[(frame.index >= entry_ts) & (frame.index <= end_ts)]
        step = sim.step_log.set_index("timestamp") if not sim.step_log.empty else pd.DataFrame()

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
        ax1.plot(price_slice.index, price_slice["Close"], label="Close", color="black", linewidth=1.0)

        if not step.empty and "trailing_level" in step.columns:
            tr = step["trailing_level"].astype(float)
            tr = tr.replace([np.inf, -np.inf], np.nan)
            ax1.plot(tr.index, tr.values, label="Trailing", color="tab:orange", linewidth=1.0)

        if not sim.trade_log.empty:
            e = sim.trade_log[sim.trade_log["action"].isin(["ENTER"])]
            x = sim.trade_log[sim.trade_log["action"].isin(["EXIT", "LIQUIDATED"])]
            ax1.scatter(e["timestamp"], frame.reindex(e["timestamp"])["Close"], marker="^", s=40, color="green", label="Entry")
            ax1.scatter(x["timestamp"], frame.reindex(x["timestamp"])["Close"], marker="v", s=40, color="red", label="Exit")

        ax1.set_title("Single Entry Simulation - Price / Trailing")
        ax1.legend(loc="upper left")

        ax2.plot(sim.equity_curve.index, sim.equity_curve.values, color="tab:blue", label="Equity")
        ax2.set_title("Equity Curve")
        ax2.legend(loc="upper left")

        plt.tight_layout()
        plt.show()

    def _run_walkforward(
        self,
        frame: pd.DataFrame,
        feature_cols: list[str],
        horizons: list[int],
        bt_cfg: BacktestConfig,
        model_cfg: ModelConfig,
        policy_cfg: PolicyConfig,
    ) -> None:
        self._log("[WF] Starting walk-forward backtest with strict no-leak decision flow...")
        wf = walk_forward_backtest(
            frame=frame,
            feature_cols=feature_cols,
            horizons=horizons,
            bt_cfg=bt_cfg,
            model_cfg=model_cfg,
            policy_cfg=policy_cfg,
            log_fn=self._log,
        )

        self._log("\n[Performance]")
        for line in performance_to_lines(wf.performance):
            self._log(line)

        self._log("\n[Calibration coverage: actual <= predicted quantile]")
        if wf.calibration.empty:
            self._log("No calibration rows")
        else:
            self._log(wf.calibration.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        plt.figure(figsize=(12, 4))
        plt.plot(wf.sim.equity_curve.index, wf.sim.equity_curve.values, color="tab:blue")
        plt.title("Walk-Forward Equity Curve")
        plt.tight_layout()
        plt.show()

    def _run_realtime(
        self,
        ohlcv: pd.DataFrame,
        horizons: list[int],
        bt_cfg: BacktestConfig,
        model_cfg: ModelConfig,
        policy_cfg: PolicyConfig,
    ) -> None:
        symbol = self.live_symbol.get().strip().upper() or "BTCUSDT"
        poll_s = max(5, int(float(self.live_poll_s.get())))
        max_h = max(1.0, float(self.live_max_h.get()))

        self._log(
            f"[LIVE] Start realtime monitor symbol={symbol} poll={poll_s}s max_h={max_h:.1f}. "
            "Entry is decided now; no future data is used."
        )
        res = realtime_single_entry_monitor(
            ohlcv=ohlcv,
            horizons=horizons,
            bt_cfg=bt_cfg,
            model_cfg=model_cfg,
            policy_cfg=policy_cfg,
            symbol=symbol,
            poll_seconds=poll_s,
            max_monitor_hours=max_h,
            directional_hold_threshold=0.60,
            directional_exit_threshold=0.45,
            directional_exit_confirm_bars=3,
            log_fn=self._log,
        )

        self._log("\n[Live Summary]")
        side_name = "LONG" if res.entry_side > 0 else "SHORT"
        self._log(
            f"status={res.status} side={side_name} lev={res.entry_leverage:.2f} "
            f"entry={res.entry_ts} @ {res.entry_price:.2f}"
        )
        if res.exit_ts is not None and res.exit_price is not None:
            self._log(f"exit={res.exit_ts} @ {res.exit_price:.2f} reason={res.exit_reason}")
        else:
            self._log(f"exit=not_triggered reason={res.exit_reason}")
        self._log(f"hold_hours={res.hold_hours:.2f} final_equity={res.final_equity:.4f}")


def main() -> None:
    app = ResearchApp()
    app.mainloop()


if __name__ == "__main__":
    main()
