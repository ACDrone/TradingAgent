"""Probabilistic multi-horizon forecasting models (quantiles + analog neighbors)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor  # type: ignore

    HAS_LIGHTGBM = True
except Exception:
    HAS_LIGHTGBM = False
    LGBMRegressor = None  # type: ignore

QUANTILES = [0.1, 0.5, 0.9]


@dataclass
class ModelConfig:
    quantiles: tuple[float, float, float] = (0.1, 0.5, 0.9)
    n_neighbors: int = 150
    random_state: int = 42
    max_train_rows: int = 35000
    use_lightgbm_if_available: bool = True


@dataclass
class ForecastSlice:
    timestamp: pd.Timestamp
    horizons: list[int]
    data: dict[int, dict[str, dict[str, float | np.ndarray]]]


def _fit_quantile_model(X: np.ndarray, y: np.ndarray, q: float, cfg: ModelConfig):
    if cfg.use_lightgbm_if_available and HAS_LIGHTGBM:
        model = LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=140,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=cfg.random_state,
            verbosity=-1,
        )
    else:
        model = GradientBoostingRegressor(
            loss="quantile",
            alpha=q,
            n_estimators=120,
            learning_rate=0.04,
            max_depth=3,
            min_samples_leaf=40,
            random_state=cfg.random_state,
        )
    model.fit(X, y)
    return model


def _sample_from_quantiles(q10: float, q50: float, q90: float, n: int, seed: int) -> np.ndarray:
    """Create pseudo-samples from (q10, q50, q90) using a Gaussian approximation."""
    sigma = max((q90 - q10) / 2.563103, 1e-6)
    rng = np.random.default_rng(seed)
    samples = rng.normal(loc=q50, scale=sigma, size=n)
    lo = q10 - 2.5 * abs(q50 - q10)
    hi = q90 + 2.5 * abs(q90 - q50)
    return np.clip(samples, lo, hi)


def _merge_quantiles(ml: dict[str, float], analog: dict[str, float], w_analog: float) -> dict[str, float]:
    out = {}
    for k in ["q10", "q50", "q90", "mean"]:
        out[k] = (1.0 - w_analog) * float(ml[k]) + w_analog * float(analog[k])
    return out


class MultiHorizonProbabilisticModel:
    """Trains quantile models for returns and MAE, then blends with analog neighbors."""

    def __init__(self, horizons: Iterable[int], feature_cols: Iterable[str], config: ModelConfig | None = None):
        self.horizons = list(horizons)
        self.feature_cols = list(feature_cols)
        self.cfg = config or ModelConfig()

        self.models: dict[str, dict[float, object]] = {}
        self.scaler = StandardScaler()
        self.nn: NearestNeighbors | None = None
        self.X_train_z: np.ndarray | None = None
        self.y_store: dict[str, np.ndarray] = {}
        self.distance_ref: float = 1.0
        self._seed_counter = 0

    @staticmethod
    def _target_keys(h: int) -> tuple[str, str, str]:
        return (f"target_r_{h}", f"target_mae_long_{h}", f"target_mae_short_{h}")

    def fit(self, frame: pd.DataFrame) -> "MultiHorizonProbabilisticModel":
        frame = frame.copy()
        if len(frame) > self.cfg.max_train_rows:
            frame = frame.iloc[-self.cfg.max_train_rows :]

        X = frame[self.feature_cols].values
        valid_x = np.isfinite(X).all(axis=1)
        if not valid_x.any():
            raise ValueError("No finite feature rows available for training.")

        Xv = X[valid_x]
        self.scaler.fit(Xv)
        self.X_train_z = self.scaler.transform(Xv)
        n_neighbors = min(self.cfg.n_neighbors, len(self.X_train_z))
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
        self.nn.fit(self.X_train_z)

        # Reference neighborhood distance used for density-adaptive blending.
        d, _ = self.nn.kneighbors(self.X_train_z[: min(2000, len(self.X_train_z))], return_distance=True)
        self.distance_ref = float(np.nanmedian(d[:, -1])) if d.size else 1.0
        self.distance_ref = max(self.distance_ref, 1e-6)

        # Train quantile models for each target.
        q_list = list(self.cfg.quantiles)
        for h in self.horizons:
            for target in self._target_keys(h):
                y_all = frame[target].values
                yv = y_all[valid_x]
                self.y_store[target] = yv.copy()

                self.models[target] = {}
                mask = np.isfinite(yv)
                Xt = self.X_train_z[mask]
                yt = yv[mask]
                if len(yt) < 500:
                    raise ValueError(f"Insufficient training rows for {target}: {len(yt)}")
                for q in q_list:
                    self.models[target][q] = _fit_quantile_model(Xt, yt, q=q, cfg=self.cfg)

        return self

    def _predict_ml_quantiles(self, xz: np.ndarray, target: str) -> dict[str, float]:
        q10 = float(self.models[target][0.1].predict(xz)[0])
        q50 = float(self.models[target][0.5].predict(xz)[0])
        q90 = float(self.models[target][0.9].predict(xz)[0])
        if q10 > q50:
            q10 = q50
        if q50 > q90:
            q90 = q50
        mean = q50
        return {"q10": q10, "q50": q50, "q90": q90, "mean": mean}

    def _analog_component(self, xz: np.ndarray, target: str) -> tuple[dict[str, float], np.ndarray, float]:
        assert self.nn is not None
        dist, idx = self.nn.kneighbors(xz, return_distance=True)
        dist = dist[0]
        idx = idx[0]
        vals = self.y_store[target][idx]
        vals = vals[np.isfinite(vals)]

        if vals.size == 0:
            analog = {"q10": np.nan, "q50": np.nan, "q90": np.nan, "mean": np.nan}
            return analog, vals, 0.0

        q10, q50, q90 = np.quantile(vals, [0.1, 0.5, 0.9])
        analog = {"q10": float(q10), "q50": float(q50), "q90": float(q90), "mean": float(np.mean(vals))}

        density_dist = float(np.mean(dist))
        w = float(np.exp(-density_dist / self.distance_ref))
        w = float(np.clip(w, 0.05, 0.95))
        return analog, vals, w

    def _blend_with_analog(self, xz: np.ndarray, target: str) -> dict[str, float | np.ndarray]:
        ml = self._predict_ml_quantiles(xz, target)
        analog, vals, w_analog = self._analog_component(xz, target)

        if vals.size == 0 or not np.isfinite(analog["q50"]):
            merged = ml
            merged_samples = _sample_from_quantiles(
                ml["q10"], ml["q50"], ml["q90"], n=500, seed=self.cfg.random_state + self._seed_counter
            )
            self._seed_counter += 1
            return {
                **merged,
                "w_analog": 0.0,
                "samples": merged_samples,
                "analog_count": 0.0,
            }

        merged = _merge_quantiles(ml, analog, w_analog)

        n_analog = int(min(max(len(vals), 80), 320))
        n_ml = int(max(120, 420 - n_analog))
        ml_samples = _sample_from_quantiles(
            ml["q10"], ml["q50"], ml["q90"], n=n_ml, seed=self.cfg.random_state + self._seed_counter
        )
        self._seed_counter += 1
        analog_samples = vals[-n_analog:] if len(vals) > n_analog else vals
        samples = np.concatenate([analog_samples, ml_samples])

        return {
            **merged,
            "w_analog": w_analog,
            "samples": samples,
            "analog_count": float(len(vals)),
        }

    def forecast_from_history(self, frame_hist: pd.DataFrame) -> ForecastSlice:
        """Forecast at the last timestamp of frame_hist using only data <= t."""
        if frame_hist.empty:
            raise ValueError("Empty history frame")
        last = frame_hist.iloc[-1]
        x = last[self.feature_cols].values.astype(float).reshape(1, -1)
        if not np.isfinite(x).all():
            raise ValueError("Latest feature row contains NaN/Inf; cannot forecast.")

        xz = self.scaler.transform(x)
        data: dict[int, dict[str, dict[str, float | np.ndarray]]] = {}
        for h in self.horizons:
            r_key, l_key, s_key = self._target_keys(h)
            data[h] = {
                "ret": self._blend_with_analog(xz, r_key),
                "mae_long": self._blend_with_analog(xz, l_key),
                "mae_short": self._blend_with_analog(xz, s_key),
            }
        return ForecastSlice(timestamp=frame_hist.index[-1], horizons=self.horizons, data=data)

    def forecast_from_full_at(self, frame_full: pd.DataFrame, t_idx: int) -> ForecastSlice:
        """
        Leakage-safe helper: internally truncates to frame_full[:t_idx+1] before inference.
        """
        if t_idx < 0 or t_idx >= len(frame_full):
            raise IndexError("t_idx out of bounds")
        hist = frame_full.iloc[: t_idx + 1]
        return self.forecast_from_history(hist)


def format_forecast_table(fc: ForecastSlice) -> pd.DataFrame:
    rows = []
    for h in fc.horizons:
        ret = fc.data[h]["ret"]
        ml = fc.data[h]["mae_long"]
        ms = fc.data[h]["mae_short"]
        rows.append(
            {
                "H": h,
                "ret_q10": ret["q10"],
                "ret_q50": ret["q50"],
                "ret_q90": ret["q90"],
                "ret_mean": ret["mean"],
                "mae_long_q10": ml["q10"],
                "mae_long_q50": ml["q50"],
                "mae_long_q90": ml["q90"],
                "mae_short_q10": ms["q10"],
                "mae_short_q50": ms["q50"],
                "mae_short_q90": ms["q90"],
                "w_analog": ret["w_analog"],
            }
        )
    return pd.DataFrame(rows)
