"""Utility-based policy engine with dynamic leverage and hybrid exits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from models import ForecastSlice

SideName = Literal["LONG", "SHORT"]
ActionName = Literal["ENTER", "HOLD", "EXIT", "FLIP"]


@dataclass
class PolicyConfig:
    lambda_risk: float = 0.9
    gamma_liq: float = 1.2
    alpha_liq: float = 0.10
    enter_threshold: float = 0.0004
    flip_hysteresis: float = 0.0008
    tail_risk_threshold: float = 0.22
    regime_abs_min: int = 1
    leverage_cap: float = 40.0
    leverage_step: float = 0.25
    leverage_buffer: float = 0.003
    fee_bps: float = 4.0
    slippage_bps: float = 2.0
    trailing_atr_mult: float = 2.6


@dataclass
class PositionState:
    side: int = 0  # +1 long, -1 short, 0 flat
    leverage: float = 0.0
    entry_price: float = np.nan
    trailing_level: float = np.nan
    best_h: int = 0


@dataclass
class CandidateDecision:
    side: int
    side_name: SideName
    horizon: int
    utility: float
    expected_return: float
    q10: float
    p_liq: float
    leverage: float
    cost: float


@dataclass
class PolicyDecision:
    action: ActionName
    reason: str
    best_side: SideName
    best_h: int
    best_utility: float
    p_liq: float
    leverage: float
    trailing_level: float
    side_after: int


def _compute_liq_probability(mae_samples: np.ndarray, side: int, leverage: float, buffer: float) -> float:
    if leverage <= 0 or mae_samples.size == 0:
        return 1.0
    liq_move = max(1.0 / leverage - buffer, 1e-4)
    if side > 0:
        # long liquidates if adverse down move exceeds threshold.
        hit = mae_samples <= -liq_move
    else:
        # short liquidates if adverse up move exceeds threshold.
        hit = mae_samples >= liq_move
    return float(np.mean(hit))


def suggest_max_leverage(
    mae_samples: np.ndarray,
    side: int,
    alpha: float,
    cap: float,
    step: float,
    buffer: float,
) -> tuple[float, float]:
    if mae_samples.size == 0:
        return 1.0, 1.0
    levels = np.arange(1.0, cap + 1e-9, step)
    ok = []
    for lev in levels:
        p = _compute_liq_probability(mae_samples, side=side, leverage=float(lev), buffer=buffer)
        if p <= alpha:
            ok.append((float(lev), p))
    if not ok:
        p1 = _compute_liq_probability(mae_samples, side=side, leverage=1.0, buffer=buffer)
        return 1.0, p1
    return ok[-1]


def _expected_and_q10(ret_samples: np.ndarray, side: int) -> tuple[float, float]:
    signed = ret_samples if side > 0 else -ret_samples
    return float(np.mean(signed)), float(np.quantile(signed, 0.10))


class UtilityPolicyEngine:
    def __init__(self, cfg: PolicyConfig | None = None):
        self.cfg = cfg or PolicyConfig()

    @staticmethod
    def _regime_coherent(side: int, regime: int, regime_abs_min: int) -> bool:
        if abs(regime) < regime_abs_min:
            return False
        return (side > 0 and regime > 0) or (side < 0 and regime < 0)

    def _evaluate_side_h(self, fc: ForecastSlice, side: int, h: int) -> CandidateDecision:
        ret_samples = np.asarray(fc.data[h]["ret"]["samples"], dtype=float)
        mae_key = "mae_long" if side > 0 else "mae_short"
        mae_samples = np.asarray(fc.data[h][mae_key]["samples"], dtype=float)

        exp_base, q10_base = _expected_and_q10(ret_samples, side=side)
        lev, p_liq = suggest_max_leverage(
            mae_samples,
            side=side,
            alpha=self.cfg.alpha_liq,
            cap=self.cfg.leverage_cap,
            step=self.cfg.leverage_step,
            buffer=self.cfg.leverage_buffer,
        )
        exp_ret = exp_base * lev
        q10 = q10_base * lev
        cost_rt = 2.0 * (self.cfg.fee_bps + self.cfg.slippage_bps) * 1e-4 * lev
        utility = exp_ret - self.cfg.lambda_risk * abs(min(q10, 0.0)) - self.cfg.gamma_liq * p_liq - cost_rt
        return CandidateDecision(
            side=side,
            side_name="LONG" if side > 0 else "SHORT",
            horizon=h,
            utility=float(utility),
            expected_return=exp_ret,
            q10=q10,
            p_liq=float(p_liq),
            leverage=float(lev),
            cost=float(cost_rt),
        )

    def _best_candidate(self, fc: ForecastSlice, side: int) -> CandidateDecision:
        cands = [self._evaluate_side_h(fc, side=side, h=h) for h in fc.horizons]
        return max(cands, key=lambda c: c.utility)

    @staticmethod
    def _horizon_weight(h: int) -> float:
        # Emphasize medium horizons while keeping all scales active.
        if h <= 24:
            return 1.0
        if h <= 96:
            return 1.3
        if h <= 168:
            return 1.6
        return 1.2

    def _directional_score(self, fc: ForecastSlice, side: int) -> tuple[float, float]:
        vals = []
        ws = []
        for h in fc.horizons:
            q50 = float(fc.data[h]["ret"]["q50"])
            vals.append(q50 * float(side))
            ws.append(self._horizon_weight(int(h)))
        arr = np.asarray(vals, dtype=float)
        w = np.asarray(ws, dtype=float)
        wsum = float(np.sum(w)) if np.isfinite(w).all() else 0.0
        if wsum <= 0.0:
            return 0.0, 0.0
        score = float(np.sum(arr * w) / wsum)
        support = float(np.sum(w[arr > 0.0]) / wsum)
        return score, support

    def force_enter(
        self,
        fc: ForecastSlice,
        state: PositionState,
        price: float,
        atr: float,
        regime: int,
    ) -> tuple[PolicyDecision, PositionState]:
        """
        Force an entry when the user selects an explicit entry timestamp.
        Uses only information available at t and picks side by multi-horizon directional score.
        """
        if state.side != 0:
            return self.step(fc=fc, state=state, price=price, atr=atr, regime=regime)

        long_score, long_support = self._directional_score(fc, side=1)
        short_score, short_support = self._directional_score(fc, side=-1)
        side = 1 if long_score >= short_score else -1
        best = self._best_candidate(fc, side=side)

        atr_val = float(atr) if np.isfinite(atr) and atr > 0 else max(price * 0.01, 1e-8)
        trailing_level = (price - self.cfg.trailing_atr_mult * atr_val) if best.side > 0 else (price + self.cfg.trailing_atr_mult * atr_val)
        new_state = PositionState(
            side=best.side,
            leverage=best.leverage,
            entry_price=price,
            trailing_level=trailing_level,
            best_h=best.horizon,
        )

        return (
            PolicyDecision(
                action="ENTER",
                reason=(
                    "forced_entry_selected_timestamp "
                    f"(dir_score L={long_score:.5f}/{long_support:.2f} "
                    f"S={short_score:.5f}/{short_support:.2f})"
                ),
                best_side=best.side_name,
                best_h=best.horizon,
                best_utility=best.utility,
                p_liq=best.p_liq,
                leverage=best.leverage,
                trailing_level=float(new_state.trailing_level),
                side_after=best.side,
            ),
            new_state,
        )

    def step(
        self,
        fc: ForecastSlice,
        state: PositionState,
        price: float,
        atr: float,
        regime: int,
    ) -> tuple[PolicyDecision, PositionState]:
        long_best = self._best_candidate(fc, side=1)
        short_best = self._best_candidate(fc, side=-1)
        best = long_best if long_best.utility >= short_best.utility else short_best

        side_best = long_best if state.side > 0 else short_best
        opposite = short_best if state.side > 0 else long_best

        trailing_level = state.trailing_level
        atr_val = float(atr) if np.isfinite(atr) and atr > 0 else max(price * 0.01, 1e-8)
        if state.side > 0:
            candidate = price - self.cfg.trailing_atr_mult * atr_val
            trailing_level = candidate if not np.isfinite(trailing_level) else max(trailing_level, candidate)
            trailing_hit = price <= trailing_level
        elif state.side < 0:
            candidate = price + self.cfg.trailing_atr_mult * atr_val
            trailing_level = candidate if not np.isfinite(trailing_level) else min(trailing_level, candidate)
            trailing_hit = price >= trailing_level
        else:
            trailing_hit = False

        # Flat: only enter if utility positive enough and regime coherent.
        if state.side == 0:
            if best.utility > self.cfg.enter_threshold and self._regime_coherent(best.side, regime, self.cfg.regime_abs_min):
                new_state = PositionState(
                    side=best.side,
                    leverage=best.leverage,
                    entry_price=price,
                    trailing_level=(price - self.cfg.trailing_atr_mult * atr_val)
                    if best.side > 0
                    else (price + self.cfg.trailing_atr_mult * atr_val),
                    best_h=best.horizon,
                )
                return (
                    PolicyDecision(
                        action="ENTER",
                        reason="utility>thr & regime_coherent",
                        best_side=best.side_name,
                        best_h=best.horizon,
                        best_utility=best.utility,
                        p_liq=best.p_liq,
                        leverage=best.leverage,
                        trailing_level=float(new_state.trailing_level),
                        side_after=best.side,
                    ),
                    new_state,
                )

            return (
                PolicyDecision(
                    action="HOLD",
                    reason="flat_no_entry",
                    best_side=best.side_name,
                    best_h=best.horizon,
                    best_utility=best.utility,
                    p_liq=best.p_liq,
                    leverage=0.0,
                    trailing_level=np.nan,
                    side_after=0,
                ),
                state,
            )

        regime_invalid = not self._regime_coherent(state.side, regime, self.cfg.regime_abs_min)
        tail_high = side_best.p_liq > self.cfg.tail_risk_threshold
        utility_bad = side_best.utility <= 0.0
        flip_signal = (
            opposite.utility > side_best.utility + self.cfg.flip_hysteresis
            and opposite.utility > self.cfg.enter_threshold
            and self._regime_coherent(opposite.side, regime, self.cfg.regime_abs_min)
        )

        if flip_signal:
            new_state = PositionState(
                side=opposite.side,
                leverage=opposite.leverage,
                entry_price=price,
                trailing_level=(price - self.cfg.trailing_atr_mult * atr_val)
                if opposite.side > 0
                else (price + self.cfg.trailing_atr_mult * atr_val),
                best_h=opposite.horizon,
            )
            return (
                PolicyDecision(
                    action="FLIP",
                    reason="opposite_utility_dominates",
                    best_side=opposite.side_name,
                    best_h=opposite.horizon,
                    best_utility=opposite.utility,
                    p_liq=opposite.p_liq,
                    leverage=opposite.leverage,
                    trailing_level=float(new_state.trailing_level),
                    side_after=opposite.side,
                ),
                new_state,
            )

        if utility_bad or tail_high or trailing_hit or regime_invalid:
            reason = "utility<=0" if utility_bad else "tail_risk" if tail_high else "trailing_hit" if trailing_hit else "regime_invalid"
            new_state = PositionState()
            return (
                PolicyDecision(
                    action="EXIT",
                    reason=reason,
                    best_side=side_best.side_name,
                    best_h=side_best.horizon,
                    best_utility=side_best.utility,
                    p_liq=side_best.p_liq,
                    leverage=0.0,
                    trailing_level=float(trailing_level) if np.isfinite(trailing_level) else np.nan,
                    side_after=0,
                ),
                new_state,
            )

        # Hold and update leverage dynamically from current best horizon for the active side.
        state.leverage = side_best.leverage
        state.best_h = side_best.horizon
        state.trailing_level = float(trailing_level) if np.isfinite(trailing_level) else state.trailing_level
        return (
            PolicyDecision(
                action="HOLD",
                reason="utility_positive",
                best_side=side_best.side_name,
                best_h=side_best.horizon,
                best_utility=side_best.utility,
                p_liq=side_best.p_liq,
                leverage=side_best.leverage,
                trailing_level=state.trailing_level,
                side_after=state.side,
            ),
            state,
        )


def estimate_hourly_liq_prob_from_state(fc: ForecastSlice, side: int, h: int, leverage: float, buffer: float) -> float:
    mae_key = "mae_long" if side > 0 else "mae_short"
    mae_samples = np.asarray(fc.data[h][mae_key]["samples"], dtype=float)
    return _compute_liq_probability(mae_samples, side=side, leverage=leverage, buffer=buffer)
