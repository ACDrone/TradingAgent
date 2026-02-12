"""Evaluation metrics: calibration, risk, and trading performance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PerformanceSummary:
    total_return: float
    cagr: float
    max_drawdown: float
    sharpe: float
    sortino: float
    tail_loss_1pct: float
    trades: int
    avg_hold_hours: float
    turnover: float


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return np.nan
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    return float(dd.min())


def sharpe_sortino(returns: pd.Series, periods_per_year: float = 24.0 * 365.0) -> tuple[float, float]:
    if returns.empty:
        return np.nan, np.nan
    mu = returns.mean()
    sd = returns.std(ddof=0)
    downside = returns[returns < 0].std(ddof=0)
    sharpe = np.nan if sd <= 0 else float(mu / sd * np.sqrt(periods_per_year))
    sortino = np.nan if downside <= 0 else float(mu / downside * np.sqrt(periods_per_year))
    return sharpe, sortino


def calibration_from_forecasts(
    forecast_rows: pd.DataFrame,
    full_frame: pd.DataFrame,
    horizons: list[int],
) -> pd.DataFrame:
    """
    Coverage check for return quantiles.
    forecast_rows must include: timestamp, H, ret_q10, ret_q50, ret_q90.
    """
    if forecast_rows.empty:
        return pd.DataFrame(columns=["H", "target", "coverage", "samples"])

    idx_map = pd.Series(np.arange(len(full_frame)), index=full_frame.index)
    rows = []
    for h in horizons:
        cur = forecast_rows[forecast_rows["H"] == h].copy()
        if cur.empty:
            continue
        cur["i"] = idx_map.reindex(cur["timestamp"]).values
        cur = cur.dropna(subset=["i"])
        cur["i"] = cur["i"].astype(int)
        cur = cur[cur["i"] + h < len(full_frame)]
        if cur.empty:
            continue

        actual = np.log(full_frame["Close"].shift(-h) / full_frame["Close"]).values[cur["i"].values]
        for q_name, target in [("ret_q10", 0.10), ("ret_q50", 0.50), ("ret_q90", 0.90)]:
            pred = cur[q_name].values
            cov = float(np.mean(actual <= pred))
            rows.append({"H": h, "target": target, "coverage": cov, "samples": int(len(cur))})

    return pd.DataFrame(rows)


def summarize_performance(
    equity_curve: pd.Series,
    position_series: pd.Series,
    trade_log: pd.DataFrame,
) -> PerformanceSummary:
    if equity_curve.empty:
        return PerformanceSummary(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, np.nan, np.nan)

    ret = equity_curve.pct_change().fillna(0.0)
    total_ret = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1.0)

    years = max((len(equity_curve) / (24.0 * 365.0)), 1e-9)
    cagr = float((equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1.0 / years) - 1.0)

    mdd = max_drawdown(equity_curve)
    sharpe, sortino = sharpe_sortino(ret)
    tail_loss = float(np.quantile(ret, 0.01))

    turnover = float(position_series.diff().abs().fillna(0.0).sum())

    closed = trade_log[trade_log["action"].isin(["EXIT", "FLIP"])].copy() if not trade_log.empty else pd.DataFrame()
    if closed.empty:
        avg_hold = 0.0
    else:
        avg_hold = float(closed["hold_hours"].dropna().mean())

    return PerformanceSummary(
        total_return=total_ret,
        cagr=cagr,
        max_drawdown=mdd,
        sharpe=sharpe,
        sortino=sortino,
        tail_loss_1pct=tail_loss,
        trades=int(len(closed)),
        avg_hold_hours=avg_hold,
        turnover=turnover,
    )


def performance_to_lines(p: PerformanceSummary) -> list[str]:
    return [
        f"total_return={p.total_return:.2%}",
        f"cagr={p.cagr:.2%}",
        f"max_drawdown={p.max_drawdown:.2%}",
        f"sharpe={p.sharpe:.3f}",
        f"sortino={p.sortino:.3f}",
        f"tail_loss_1pct={p.tail_loss_1pct:.3%}",
        f"trades={p.trades}",
        f"avg_hold_hours={p.avg_hold_hours:.2f}",
        f"turnover={p.turnover:.2f}",
    ]
