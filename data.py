"""Data loading utilities for BTCUSDT 1H research/backtests."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from typing import Iterable, Optional
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

REQUIRED_COLUMNS = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]


@dataclass
class DataLoadReport:
    path: str
    rows_raw: int
    rows_final: int
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    dropped_rows: int


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common BTC CSV column names to a canonical schema."""
    rename_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in {"timestamp", "date", "datetime", "open_time", "opentime"}:
            rename_map[c] = "Timestamp"
        elif cl == "open":
            rename_map[c] = "Open"
        elif cl == "high":
            rename_map[c] = "High"
        elif cl == "low":
            rename_map[c] = "Low"
        elif cl == "close":
            rename_map[c] = "Close"
        elif cl in {"volume", "vol"}:
            rename_map[c] = "Volume"
    out = df.rename(columns=rename_map)
    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}. Required: {REQUIRED_COLUMNS}")
    return out[REQUIRED_COLUMNS].copy()


def _parse_timestamp_mixed(series: pd.Series) -> pd.Series:
    """Parse mixed timestamp formats and return UTC timestamps."""
    if is_numeric_dtype(series.dtype):
        vals = series.astype("float64")
        finite = vals[np.isfinite(vals)]
        if finite.empty:
            return pd.to_datetime(series, utc=True, errors="coerce")
        med = float(np.nanmedian(np.abs(finite.values)))
        if med > 1e17:
            unit = "ns"
        elif med > 1e14:
            unit = "us"
        elif med > 1e11:
            unit = "ms"
        else:
            unit = "s"
        return pd.to_datetime(series, unit=unit, utc=True, errors="coerce")

    s = series.astype(str).str.strip()
    parsed = pd.to_datetime(s, utc=True, errors="coerce")
    bad = parsed.isna()
    if bad.any():
        parsed2 = pd.to_datetime(s[bad], utc=True, errors="coerce", format="ISO8601")
        parsed.loc[bad] = parsed2
    return parsed


def load_ohlcv_csv(path: str | Path, normalize_1h: bool = True) -> tuple[pd.DataFrame, DataLoadReport]:
    """
    Load BTCUSDT-style CSV and normalize to 1H UTC OHLCV.

    Accepted timestamp formats: standard datetime strings, ISO strings, mixed text/numeric.
    """
    path = Path(path)
    raw = pd.read_csv(path)
    rows_raw = len(raw)
    df = _standardize_columns(raw)

    df["Timestamp"] = _parse_timestamp_mixed(df["Timestamp"])
    df = df.dropna(subset=["Timestamp"])
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])

    df = df.sort_values("Timestamp").drop_duplicates(subset=["Timestamp"], keep="last")
    df = df.set_index("Timestamp")

    if normalize_1h:
        agg = {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
        df = df.resample("1h").agg(agg)
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        df["Volume"] = df["Volume"].fillna(0.0)

    if df.empty:
        raise ValueError("Dataset is empty after parsing/normalization.")

    report = DataLoadReport(
        path=str(path),
        rows_raw=rows_raw,
        rows_final=len(df),
        start_ts=df.index[0],
        end_ts=df.index[-1],
        dropped_rows=rows_raw - len(df),
    )
    return df, report


def _iter_months(start: str, end: str) -> Iterable[pd.Period]:
    start_p = pd.Period(start, freq="M")
    end_p = pd.Period(end, freq="M")
    cur = start_p
    while cur <= end_p:
        yield cur
        cur += 1


def download_binance_vision_monthly(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    start_month: str = "2017-08",
    end_month: Optional[str] = None,
    out_csv: str | Path = "BTCUSDT_1h_binance_vision.csv",
) -> Path:
    """
    Optional downloader for Binance Vision monthly klines.
    Produces a canonical CSV with Timestamp/Open/High/Low/Close/Volume.
    """
    out_csv = Path(out_csv)
    if end_month is None:
        end_month = pd.Timestamp.utcnow().strftime("%Y-%m")

    parts: list[pd.DataFrame] = []
    for ym in _iter_months(start_month, end_month):
        ym_str = ym.strftime("%Y-%m")
        url = (
            "https://data.binance.vision/data/spot/monthly/klines/"
            f"{symbol}/{interval}/{symbol}-{interval}-{ym_str}.zip"
        )
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                payload = resp.read()
        except urllib.error.URLError:
            continue

        with zipfile.ZipFile(BytesIO(payload)) as zf:
            names = zf.namelist()
            if not names:
                continue
            with zf.open(names[0]) as fh:
                raw = pd.read_csv(fh, header=None)

        # Binance kline schema
        # 0 open_time(ms), 1 open, 2 high, 3 low, 4 close, 5 volume, ...
        if raw.shape[1] < 6:
            continue
        cur = pd.DataFrame(
            {
                "Timestamp": pd.to_datetime(raw.iloc[:, 0], unit="ms", utc=True),
                "Open": pd.to_numeric(raw.iloc[:, 1], errors="coerce"),
                "High": pd.to_numeric(raw.iloc[:, 2], errors="coerce"),
                "Low": pd.to_numeric(raw.iloc[:, 3], errors="coerce"),
                "Close": pd.to_numeric(raw.iloc[:, 4], errors="coerce"),
                "Volume": pd.to_numeric(raw.iloc[:, 5], errors="coerce"),
            }
        ).dropna()
        parts.append(cur)

    if not parts:
        raise RuntimeError("No monthly Binance Vision files were downloaded.")

    out = pd.concat(parts, axis=0, ignore_index=True)
    out = out.sort_values("Timestamp").drop_duplicates(subset=["Timestamp"], keep="last")
    out.to_csv(out_csv, index=False)
    return out_csv


def generate_synthetic_btc_1h_csv(
    out_csv: str | Path = "synthetic_btcusdt_1h.csv",
    periods: int = 24 * 180,
    seed: int = 42,
) -> Path:
    """Generate a synthetic BTC-like 1H OHLCV CSV for smoke tests."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=periods, freq="1h", tz="UTC")

    # Regime-switching volatility with weak drift.
    vol = np.where((np.arange(periods) // 240) % 2 == 0, 0.008, 0.015)
    ret = 0.00005 + rng.normal(0.0, vol)
    close = 20000.0 * np.exp(np.cumsum(ret))

    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0.0, vol * 0.7, size=periods))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    volume = rng.lognormal(mean=5.5, sigma=0.6, size=periods)

    df = pd.DataFrame(
        {
            "Timestamp": idx,
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        }
    )
    out_csv = Path(out_csv)
    df.to_csv(out_csv, index=False)
    return out_csv


def fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    limit: int = 1000,
    timeout: int = 15,
) -> pd.DataFrame:
    """
    Fetch recent klines from Binance public REST API and return closed candles only.
    Output index is UTC Timestamp with OHLCV columns.
    """
    limit = int(max(10, min(1000, limit)))
    url = (
        "https://api.binance.com/api/v3/klines"
        f"?symbol={symbol.upper()}&interval={interval}&limit={limit}"
    )

    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = resp.read()
    rows = json.loads(payload.decode("utf-8"))
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("Binance API returned no kline rows.")

    now_ms = int(pd.Timestamp.utcnow().timestamp() * 1000.0)
    out_rows = []
    for r in rows:
        if not isinstance(r, list) or len(r) < 7:
            continue
        open_time_ms = int(r[0])
        close_time_ms = int(r[6])
        if close_time_ms > now_ms:
            continue  # skip current incomplete candle
        out_rows.append(
            {
                "Timestamp": pd.to_datetime(open_time_ms, unit="ms", utc=True),
                "Open": float(r[1]),
                "High": float(r[2]),
                "Low": float(r[3]),
                "Close": float(r[4]),
                "Volume": float(r[5]),
            }
        )

    if not out_rows:
        raise RuntimeError("No closed candles returned by Binance API.")

    out = pd.DataFrame(out_rows).sort_values("Timestamp").drop_duplicates(subset=["Timestamp"], keep="last")
    out = out.set_index("Timestamp")
    return out[["Open", "High", "Low", "Close", "Volume"]]
