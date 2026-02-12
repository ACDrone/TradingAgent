"""Feature engineering and target construction for multi-horizon BTC research."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

HORIZONS = [12, 24, 48, 72, 96, 168, 336]


@dataclass
class FeatureBundle:
    frame: pd.DataFrame
    feature_cols: list[str]
    horizons: list[int]


def _safe_log_return(s: pd.Series, lag: int = 1) -> pd.Series:
    return np.log(s / s.shift(lag))


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            (df["High"] - df["Low"]).abs(),
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build multi-scale features using only current/past bars."""
    out = df.copy()

    out["log_close"] = np.log(out["Close"])
    out["ret_1"] = _safe_log_return(out["Close"], 1)
    for w in [3, 6, 12, 24, 48, 72, 168]:
        out[f"ret_{w}"] = _safe_log_return(out["Close"], w)
        out[f"vol_{w}"] = out["ret_1"].rolling(w, min_periods=w).std()

    out["ema_12"] = out["Close"].ewm(span=12, adjust=False).mean()
    out["ema_48"] = out["Close"].ewm(span=48, adjust=False).mean()
    out["ema_168"] = out["Close"].ewm(span=168, adjust=False).mean()
    out["trend_fast"] = (out["ema_12"] / out["ema_48"]) - 1.0
    out["trend_slow"] = (out["ema_48"] / out["ema_168"]) - 1.0

    out["atr_14"] = _atr(out, window=14)
    out["atr_rel_14"] = out["atr_14"] / out["Close"]

    out["hl_spread"] = (out["High"] - out["Low"]) / out["Close"]
    out["oc_spread"] = (out["Close"] - out["Open"]) / out["Open"]

    out["vol_log"] = np.log1p(out["Volume"])
    out["vol_z_24"] = (out["vol_log"] - out["vol_log"].rolling(24, min_periods=24).mean()) / (
        out["vol_log"].rolling(24, min_periods=24).std() + 1e-12
    )
    out["vol_z_168"] = (out["vol_log"] - out["vol_log"].rolling(168, min_periods=168).mean()) / (
        out["vol_log"].rolling(168, min_periods=168).std() + 1e-12
    )

    out["hour_sin"] = np.sin(2 * np.pi * out.index.hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out.index.hour / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * out.index.dayofweek / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out.index.dayofweek / 7.0)

    return out


def _future_window_extrema(arr: np.ndarray, h: int, mode: str) -> np.ndarray:
    """
    Compute extrema over (t+1 ... t+h) for each t.
    Returns NaN where full future window is not available.
    """
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if n <= h:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(arr, h)
    if mode == "min":
        ext = windows.min(axis=1)
    elif mode == "max":
        ext = windows.max(axis=1)
    else:
        raise ValueError("mode must be 'min' or 'max'")

    # ext[i] corresponds to arr[i : i+h]. We need arr[t+1 : t+h+1] => ext[t+1]
    out[: n - h] = ext[1 : n - h + 1]
    return out


def add_multi_horizon_targets(frame: pd.DataFrame, horizons: Iterable[int]) -> pd.DataFrame:
    """Add return and MAE targets for each horizon H."""
    out = frame.copy()
    close = out["Close"].values.astype(float)
    low = out["Low"].values.astype(float)
    high = out["High"].values.astype(float)

    for h in horizons:
        out[f"target_r_{h}"] = np.log(out["Close"].shift(-h) / out["Close"])

        fut_min_low = _future_window_extrema(low, h=h, mode="min")
        fut_max_high = _future_window_extrema(high, h=h, mode="max")

        out[f"target_mae_long_{h}"] = np.log(fut_min_low / close)
        out[f"target_mae_short_{h}"] = np.log(fut_max_high / close)

    return out


def prepare_feature_bundle(
    ohlcv: pd.DataFrame,
    horizons: Iterable[int] = HORIZONS,
    dropna: bool = True,
) -> FeatureBundle:
    horizons = list(horizons)
    frame = build_features(ohlcv)
    frame = add_multi_horizon_targets(frame, horizons)

    feature_cols = [
        c
        for c in frame.columns
        if not c.startswith("target_") and c not in {"Open", "High", "Low", "Close", "Volume"}
    ]

    if dropna:
        needed = feature_cols + [f"target_r_{h}" for h in horizons]
        frame = frame.dropna(subset=needed)

    return FeatureBundle(frame=frame, feature_cols=feature_cols, horizons=horizons)


def infer_regime(frame: pd.DataFrame) -> pd.Series:
    """Simple regime signal: +1 uptrend, -1 downtrend, 0 neutral."""
    raw = frame["trend_fast"].fillna(0.0) + 0.7 * frame["trend_slow"].fillna(0.0)
    regime = np.where(raw > 0.0, 1, np.where(raw < 0.0, -1, 0))
    return pd.Series(regime, index=frame.index, name="regime")


def validate_target_shift_logic(frame: pd.DataFrame, horizons: Iterable[int], tol: float = 1e-12) -> None:
    """Automatic integrity check: forward-return targets must match shift(-H) logic."""
    for h in horizons:
        lhs = frame[f"target_r_{h}"].values
        rhs = np.log(frame["Close"].shift(-h) / frame["Close"]).values
        mask = np.isfinite(lhs) & np.isfinite(rhs)
        if not np.any(mask):
            continue
        err = float(np.nanmax(np.abs(lhs[mask] - rhs[mask])))
        if err > tol:
            raise AssertionError(f"Leakage check failed for target_r_{h}: max abs diff={err}")
