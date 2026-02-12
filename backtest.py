"""Walk-forward and single-run simulation engine (continuous decision process)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

import numpy as np
import pandas as pd

from data import fetch_binance_klines
from features import validate_target_shift_logic
from features import infer_regime, prepare_feature_bundle
from metrics import PerformanceSummary, calibration_from_forecasts, summarize_performance
from models import ModelConfig, MultiHorizonProbabilisticModel
from policy import PolicyConfig, PositionState, UtilityPolicyEngine
from policy import PolicyDecision


@dataclass
class BacktestConfig:
    horizons: tuple[int, ...] = (12, 24, 48, 72, 96, 168, 336)
    train_years: int = 2
    test_months: int = 3
    step_months: int = 1
    initial_equity: float = 1.0
    fee_bps: float = 4.0
    slippage_bps: float = 2.0
    atr_slippage_mult: float = 0.10
    liq_buffer: float = 0.003
    liq_residual_equity: float = 0.03


@dataclass
class SimulationResult:
    equity_curve: pd.Series
    position_series: pd.Series
    step_log: pd.DataFrame
    trade_log: pd.DataFrame
    forecast_rows: pd.DataFrame


@dataclass
class WalkForwardResult:
    sim: SimulationResult
    calibration: pd.DataFrame
    performance: PerformanceSummary


@dataclass
class LiveMonitorResult:
    symbol: str
    entry_ts: pd.Timestamp
    entry_side: int
    entry_leverage: float
    entry_price: float
    exit_ts: pd.Timestamp | None
    exit_price: float | None
    exit_reason: str
    hold_hours: float
    final_equity: float
    status: str
    step_log: pd.DataFrame


def _trade_cost_pct(lev: float, atr_rel: float, cfg: BacktestConfig) -> float:
    atr_component_bps = cfg.atr_slippage_mult * max(atr_rel, 0.0) * 1e4
    total_bps = cfg.fee_bps + cfg.slippage_bps + atr_component_bps
    return float(total_bps * 1e-4 * max(lev, 0.0))


def run_no_leakage_test(
    frame: pd.DataFrame,
    feature_cols: list[str],
    horizons: list[int],
    log_fn: Callable[[str], None] | None = None,
) -> None:
    """
    Automatic leakage checks:
    1) target_r_H equals shift(-H) formulation.
    2) inference at t is invariant to modifications on rows > t.
    """
    log = log_fn or (lambda _msg: None)
    validate_target_shift_logic(frame, horizons)
    log("[NO-LEAK] target shift(-H) check: OK")

    test_horizons = [horizons[0]] if len(horizons) == 1 else [horizons[0], horizons[-1]]
    needed = feature_cols + [f"target_r_{h}" for h in test_horizons]
    train = frame.dropna(subset=needed).copy()
    if len(train) < 2000:
        log("[NO-LEAK] skipped inference invariance check: too few rows")
        return

    sample = train.iloc[: min(len(train), 8000)].copy()
    model = MultiHorizonProbabilisticModel(
        horizons=test_horizons,
        feature_cols=feature_cols,
        config=ModelConfig(
            max_train_rows=2400,
            n_neighbors=60,
            use_lightgbm_if_available=False,
        ),
    )
    model.fit(sample)

    t_idx = min(1500, len(sample) - 3)
    fc_base = model.forecast_from_full_at(sample, t_idx)

    mutated = sample.copy()
    for col in [feature_cols[0], feature_cols[min(3, len(feature_cols) - 1)]]:
        mutated.iloc[t_idx + 1 :, mutated.columns.get_loc(col)] *= 1000.0

    fc_mut = model.forecast_from_full_at(mutated, t_idx)

    for h in test_horizons:
        a = float(fc_base.data[h]["ret"]["q50"])
        b = float(fc_mut.data[h]["ret"]["q50"])
        if abs(a - b) > 1e-12:
            raise AssertionError(f"Inference leakage detected at H={h}: q50 changed after future mutation")
    log("[NO-LEAK] inference invariance to future rows: OK")


def _collect_forecast_rows(fc, rows: list[dict]) -> None:
    ts = fc.timestamp
    for h in fc.horizons:
        ret = fc.data[h]["ret"]
        rows.append(
            {
                "timestamp": ts,
                "H": h,
                "ret_q10": float(ret["q10"]),
                "ret_q50": float(ret["q50"]),
                "ret_q90": float(ret["q90"]),
            }
        )


def _directional_support_metrics(fc, side: int) -> tuple[float, float]:
    """
    Returns:
    - support_share: weighted share of horizons aligned with side.
    - weighted_score: weighted mean signed q50 (positive is favorable).
    """
    vals = []
    ws = []
    for h in fc.horizons:
        q50 = float(fc.data[h]["ret"]["q50"])
        signed = q50 * float(side)
        if h <= 24:
            w = 1.0
        elif h <= 96:
            w = 1.3
        elif h <= 168:
            w = 1.6
        else:
            w = 1.2
        vals.append(signed)
        ws.append(w)

    if not vals:
        return 0.0, 0.0

    arr = np.asarray(vals, dtype=float)
    w = np.asarray(ws, dtype=float)
    wsum = float(np.sum(w))
    if wsum <= 0.0:
        return 0.0, 0.0

    support_share = float(np.sum(w[arr > 0.0]) / wsum)
    weighted_score = float(np.sum(arr * w) / wsum)
    return support_share, weighted_score


def _simulate_range(
    frame: pd.DataFrame,
    model: MultiHorizonProbabilisticModel,
    policy: UtilityPolicyEngine,
    cfg: BacktestConfig,
    start_i: int,
    end_i_exclusive: int,
    initial_equity: float,
    log_fn: Callable[[str], None] | None = None,
    stop_on_first_exit_after_entry: bool = False,
    force_entry_at_start: bool = False,
    lock_until_entry_horizon: bool = False,
    single_trade_only: bool = False,
    directional_exit_enabled: bool = False,
    directional_hold_threshold: float = 0.60,
    directional_exit_threshold: float = 0.45,
    directional_exit_confirm_bars: int = 3,
    freeze_leverage_during_trade: bool = False,
) -> SimulationResult:
    log = log_fn or (lambda _msg: None)

    n = len(frame)
    end_i_exclusive = min(end_i_exclusive, n)
    if start_i >= end_i_exclusive - 1:
        idx = frame.index[start_i : start_i + 1]
        eq = pd.Series([initial_equity], index=idx)
        return SimulationResult(eq, pd.Series(dtype=float), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

    state = PositionState()
    equity = float(initial_equity)
    equity_points = [(frame.index[start_i], equity)]
    pos_points = [(frame.index[start_i], state.side)]

    step_rows: list[dict] = []
    trade_rows: list[dict] = []
    forecast_rows: list[dict] = []

    open_time = None
    planned_exit_ts = None
    entered_once = False
    direction_miss_bars = 0

    for i in range(start_i, end_i_exclusive - 1):
        ts = frame.index[i]
        close_t = float(frame["Close"].iloc[i])
        atr_t = float(frame["atr_14"].iloc[i]) if "atr_14" in frame.columns else np.nan
        atr_rel_t = float(frame["atr_rel_14"].iloc[i]) if "atr_rel_14" in frame.columns else 0.0
        regime_t = int(frame["regime"].iloc[i]) if "regime" in frame.columns else 0

        # CRITICAL no-leak rule: model gets only history <= t.
        hist = frame.iloc[: i + 1]
        fc = model.forecast_from_history(hist)
        _collect_forecast_rows(fc, forecast_rows)

        prev_state = PositionState(
            side=state.side,
            leverage=state.leverage,
            entry_price=state.entry_price,
            trailing_level=state.trailing_level,
            best_h=state.best_h,
        )
        if force_entry_at_start and i == start_i and state.side == 0:
            decision, state = policy.force_enter(fc=fc, state=state, price=close_t, atr=atr_t, regime=regime_t)
        else:
            decision, state = policy.step(fc=fc, state=state, price=close_t, atr=atr_t, regime=regime_t)

        # In single-entry mode, lock the trade until the entry-selected horizon expires,
        # unless a hard-risk signal requests exit/flip.
        if (
            lock_until_entry_horizon
            and prev_state.side != 0
            and planned_exit_ts is not None
            and ts < planned_exit_ts
            and decision.action in {"EXIT", "FLIP"}
            and decision.reason in {"utility<=0", "opposite_utility_dominates"}
        ):
            keep_trailing = decision.trailing_level if np.isfinite(decision.trailing_level) else prev_state.trailing_level
            state = PositionState(
                side=prev_state.side,
                leverage=prev_state.leverage,
                entry_price=prev_state.entry_price,
                trailing_level=keep_trailing,
                best_h=prev_state.best_h,
            )
            decision = PolicyDecision(
                action="HOLD",
                reason=f"horizon_lock_until_{planned_exit_ts}",
                best_side="LONG" if prev_state.side > 0 else "SHORT",
                best_h=prev_state.best_h,
                best_utility=decision.best_utility,
                p_liq=decision.p_liq,
                leverage=prev_state.leverage,
                trailing_level=float(keep_trailing) if np.isfinite(keep_trailing) else np.nan,
                side_after=prev_state.side,
            )

        # Single-trade mode: never open a second position after the first trade is closed.
        if single_trade_only and entered_once and prev_state.side == 0 and decision.action in {"ENTER", "FLIP"}:
            state = PositionState()
            decision = PolicyDecision(
                action="HOLD",
                reason="single_trade_no_reentry",
                best_side=decision.best_side,
                best_h=decision.best_h,
                best_utility=decision.best_utility,
                p_liq=decision.p_liq,
                leverage=0.0,
                trailing_level=np.nan,
                side_after=0,
            )

        dir_support = np.nan
        dir_score = np.nan
        if directional_exit_enabled and prev_state.side != 0:
            dir_support, dir_score = _directional_support_metrics(fc, side=prev_state.side)
            if dir_support < directional_exit_threshold and dir_score < 0.0:
                direction_miss_bars += 1
            else:
                direction_miss_bars = 0

            if direction_miss_bars >= max(int(directional_exit_confirm_bars), 1):
                state = PositionState()
                decision = PolicyDecision(
                    action="EXIT",
                    reason=(
                        f"directional_exit support={dir_support:.2f} "
                        f"score={dir_score:.5f} bars={direction_miss_bars}"
                    ),
                    best_side="LONG" if prev_state.side > 0 else "SHORT",
                    best_h=prev_state.best_h,
                    best_utility=decision.best_utility,
                    p_liq=decision.p_liq,
                    leverage=0.0,
                    trailing_level=decision.trailing_level,
                    side_after=0,
                )
            elif decision.action in {"EXIT", "FLIP"}:
                if dir_support >= directional_hold_threshold or dir_score > 0.0:
                    keep_trailing = decision.trailing_level if np.isfinite(decision.trailing_level) else prev_state.trailing_level
                    state = PositionState(
                        side=prev_state.side,
                        leverage=prev_state.leverage,
                        entry_price=prev_state.entry_price,
                        trailing_level=keep_trailing,
                        best_h=prev_state.best_h,
                    )
                    decision = PolicyDecision(
                        action="HOLD",
                        reason=f"hold_directional_support support={dir_support:.2f} score={dir_score:.5f}",
                        best_side="LONG" if prev_state.side > 0 else "SHORT",
                        best_h=prev_state.best_h,
                        best_utility=decision.best_utility,
                        p_liq=decision.p_liq,
                        leverage=prev_state.leverage,
                        trailing_level=float(keep_trailing) if np.isfinite(keep_trailing) else np.nan,
                        side_after=prev_state.side,
                    )

        if prev_state.side == 0:
            direction_miss_bars = 0

        if (
            freeze_leverage_during_trade
            and prev_state.side != 0
            and decision.action == "HOLD"
            and state.side == prev_state.side
        ):
            state.leverage = prev_state.leverage
            decision.leverage = prev_state.leverage

        # Trading costs on state transitions.
        if decision.action == "ENTER":
            entered_once = True
            cost = _trade_cost_pct(state.leverage, atr_rel_t, cfg)
            equity *= max(1.0 - cost, 0.0)
            open_time = ts
            direction_miss_bars = 0
            if lock_until_entry_horizon:
                planned_exit_ts = ts + pd.Timedelta(hours=int(max(decision.best_h, 1)))
            trade_rows.append(
                {
                    "timestamp": ts,
                    "action": "ENTER",
                    "side": state.side,
                    "leverage": state.leverage,
                    "equity": equity,
                    "hold_hours": np.nan,
                    "reason": decision.reason,
                }
            )

        elif decision.action == "EXIT":
            cost = _trade_cost_pct(prev_state.leverage, atr_rel_t, cfg)
            equity *= max(1.0 - cost, 0.0)
            hold_h = ((ts - open_time).total_seconds() / 3600.0) if open_time is not None else np.nan
            trade_rows.append(
                {
                    "timestamp": ts,
                    "action": "EXIT",
                    "side": prev_state.side,
                    "leverage": prev_state.leverage,
                    "equity": equity,
                    "hold_hours": hold_h,
                    "reason": decision.reason,
                }
            )
            open_time = None
            planned_exit_ts = None
            direction_miss_bars = 0

        elif decision.action == "FLIP":
            # Exit old side
            cost_old = _trade_cost_pct(prev_state.leverage, atr_rel_t, cfg)
            equity *= max(1.0 - cost_old, 0.0)
            hold_h = ((ts - open_time).total_seconds() / 3600.0) if open_time is not None else np.nan
            trade_rows.append(
                {
                    "timestamp": ts,
                    "action": "FLIP",
                    "side": prev_state.side,
                    "leverage": prev_state.leverage,
                    "equity": equity,
                    "hold_hours": hold_h,
                    "reason": "flip_close",
                }
            )
            # Enter new side
            cost_new = _trade_cost_pct(state.leverage, atr_rel_t, cfg)
            equity *= max(1.0 - cost_new, 0.0)
            open_time = ts
            entered_once = True
            if lock_until_entry_horizon:
                planned_exit_ts = ts + pd.Timedelta(hours=int(max(decision.best_h, 1)))

        # Realized next-bar evolution (path + liquidation).
        close_next = float(frame["Close"].iloc[i + 1])
        high_next = float(frame["High"].iloc[i + 1])
        low_next = float(frame["Low"].iloc[i + 1])

        liq_event = False
        if state.side != 0 and state.leverage > 0:
            liq_move = max(1.0 / state.leverage - cfg.liq_buffer, 1e-4)
            if state.side > 0:
                liq_price = close_t * (1.0 - liq_move)
                if low_next <= liq_price:
                    liq_event = True
            else:
                liq_price = close_t * (1.0 + liq_move)
                if high_next >= liq_price:
                    liq_event = True

            if liq_event:
                equity *= cfg.liq_residual_equity
                hold_h = ((frame.index[i + 1] - open_time).total_seconds() / 3600.0) if open_time is not None else np.nan
                trade_rows.append(
                    {
                        "timestamp": frame.index[i + 1],
                        "action": "LIQUIDATED",
                        "side": state.side,
                        "leverage": state.leverage,
                        "equity": equity,
                        "hold_hours": hold_h,
                        "reason": "intrabar_path_risk",
                    }
                )
                state = PositionState()
                open_time = None
                planned_exit_ts = None
                direction_miss_bars = 0
            else:
                simple_r = (close_next / close_t) - 1.0
                strat_r = simple_r * state.side * state.leverage
                equity *= max(1.0 + strat_r, 0.0)

        step_rows.append(
            {
                "timestamp": ts,
                "action": decision.action,
                "reason": decision.reason,
                "best_side": decision.best_side,
                "best_h": decision.best_h,
                "best_utility": decision.best_utility,
                "p_liq": decision.p_liq,
                "leverage": decision.leverage,
                "trailing_level": decision.trailing_level,
                "side_after": decision.side_after,
                "regime": regime_t,
                "dir_support": dir_support,
                "dir_score": dir_score,
                "dir_miss_bars": direction_miss_bars,
                "equity_after_bar": equity,
            }
        )

        log(
            "[DECISION <=t] "
            f"t={ts} best_side={decision.best_side} H*={decision.best_h} "
            f"lev={decision.leverage:.2f} U={decision.best_utility:.6f} "
            f"P_liq={decision.p_liq:.3f} trailing={decision.trailing_level:.2f} action={decision.action}"
        )

        equity_points.append((frame.index[i + 1], equity))
        pos_points.append((frame.index[i + 1], state.side))

        if stop_on_first_exit_after_entry and entered_once and state.side == 0:
            break

    eq = pd.Series({k: v for k, v in equity_points}).sort_index()
    pos = pd.Series({k: v for k, v in pos_points}).sort_index()

    return SimulationResult(
        equity_curve=eq,
        position_series=pos,
        step_log=pd.DataFrame(step_rows),
        trade_log=pd.DataFrame(trade_rows),
        forecast_rows=pd.DataFrame(forecast_rows),
    )


def _build_walk_windows(index: pd.DatetimeIndex, cfg: BacktestConfig) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    out = []
    first = index.min()
    last = index.max()
    train_delta = pd.DateOffset(years=cfg.train_years)
    test_delta = pd.DateOffset(months=cfg.test_months)
    step_delta = pd.DateOffset(months=cfg.step_months)

    train_end = first + train_delta
    while True:
        test_start = train_end
        test_end = test_start + test_delta
        if test_end > last:
            break
        train_start = test_start - train_delta
        out.append((train_start, test_start, test_end))
        train_end = train_end + step_delta
    return out


def walk_forward_backtest(
    frame: pd.DataFrame,
    feature_cols: list[str],
    horizons: list[int],
    bt_cfg: BacktestConfig,
    model_cfg: ModelConfig,
    policy_cfg: PolicyConfig,
    log_fn: Callable[[str], None] | None = None,
) -> WalkForwardResult:
    log = log_fn or (lambda _msg: None)

    run_no_leakage_test(frame=frame, feature_cols=feature_cols, horizons=horizons, log_fn=log)

    windows = _build_walk_windows(frame.index, bt_cfg)
    if not windows:
        raise ValueError("No walk-forward windows generated. Increase data range or reduce window sizes.")

    all_eq = pd.Series(dtype=float)
    all_pos = pd.Series(dtype=float)
    all_steps = []
    all_trades = []
    all_fc = []

    equity = bt_cfg.initial_equity
    for w_idx, (train_start, test_start, test_end) in enumerate(windows, start=1):
        tr = frame[(frame.index >= train_start) & (frame.index < test_start)].copy()
        te = frame[(frame.index >= test_start) & (frame.index < test_end)].copy()
        if len(tr) < 2000 or len(te) < 100:
            log(f"[WF] skip window {w_idx}: insufficient data")
            continue

        needed = feature_cols + [f"target_r_{h}" for h in horizons]
        tr = tr.dropna(subset=needed)
        if len(tr) < 1500:
            log(f"[WF] skip window {w_idx}: train rows after dropna={len(tr)}")
            continue

        model = MultiHorizonProbabilisticModel(horizons=horizons, feature_cols=feature_cols, config=model_cfg)
        model.fit(tr)

        start_i = int(frame.index.searchsorted(test_start))
        end_i = int(frame.index.searchsorted(test_end))

        policy = UtilityPolicyEngine(policy_cfg)
        log(f"[WF] window={w_idx} train=({train_start} -> {test_start}) test=({test_start} -> {test_end})")
        sim = _simulate_range(
            frame=frame,
            model=model,
            policy=policy,
            cfg=bt_cfg,
            start_i=start_i,
            end_i_exclusive=end_i,
            initial_equity=equity,
            log_fn=log,
            stop_on_first_exit_after_entry=False,
            force_entry_at_start=False,
            lock_until_entry_horizon=False,
            single_trade_only=False,
            directional_exit_enabled=False,
            freeze_leverage_during_trade=False,
        )

        if not sim.equity_curve.empty:
            equity = float(sim.equity_curve.iloc[-1])
            all_eq = pd.concat([all_eq, sim.equity_curve[~sim.equity_curve.index.isin(all_eq.index)]])
            all_pos = pd.concat([all_pos, sim.position_series[~sim.position_series.index.isin(all_pos.index)]])

        if not sim.step_log.empty:
            all_steps.append(sim.step_log)
        if not sim.trade_log.empty:
            all_trades.append(sim.trade_log)
        if not sim.forecast_rows.empty:
            all_fc.append(sim.forecast_rows)

    if all_eq.empty:
        raise RuntimeError("Walk-forward produced no simulation points.")

    step_log = pd.concat(all_steps, axis=0, ignore_index=True) if all_steps else pd.DataFrame()
    trade_log = pd.concat(all_trades, axis=0, ignore_index=True) if all_trades else pd.DataFrame()
    forecast_rows = pd.concat(all_fc, axis=0, ignore_index=True) if all_fc else pd.DataFrame()

    sim_all = SimulationResult(
        equity_curve=all_eq.sort_index(),
        position_series=all_pos.sort_index(),
        step_log=step_log,
        trade_log=trade_log,
        forecast_rows=forecast_rows,
    )

    calibration = calibration_from_forecasts(forecast_rows, frame, horizons)
    performance = summarize_performance(sim_all.equity_curve, sim_all.position_series, sim_all.trade_log)
    return WalkForwardResult(sim=sim_all, calibration=calibration, performance=performance)


def single_entry_simulation(
    frame: pd.DataFrame,
    feature_cols: list[str],
    horizons: list[int],
    entry_ts: pd.Timestamp,
    bt_cfg: BacktestConfig,
    model_cfg: ModelConfig,
    policy_cfg: PolicyConfig,
    log_fn: Callable[[str], None] | None = None,
) -> SimulationResult:
    log = log_fn or (lambda _msg: None)

    run_no_leakage_test(frame=frame, feature_cols=feature_cols, horizons=horizons, log_fn=log)

    if entry_ts.tzinfo is None:
        entry_ts = entry_ts.tz_localize("UTC")
    else:
        entry_ts = entry_ts.tz_convert("UTC")

    if entry_ts < frame.index.min() or entry_ts > frame.index.max():
        raise ValueError("Entry timestamp outside dataset range")

    start_i = int(frame.index.searchsorted(entry_ts))
    if start_i < 1200:
        raise ValueError("Entry timestamp too early; need more training history.")

    train_start = entry_ts - pd.DateOffset(years=bt_cfg.train_years)
    tr = frame[(frame.index >= train_start) & (frame.index < entry_ts)].copy()

    needed = feature_cols + [f"target_r_{h}" for h in horizons]
    tr = tr.dropna(subset=needed)
    if len(tr) < 1500:
        raise ValueError("Not enough training rows before selected entry timestamp.")

    model = MultiHorizonProbabilisticModel(horizons=horizons, feature_cols=feature_cols, config=model_cfg)
    model.fit(tr)
    policy = UtilityPolicyEngine(policy_cfg)

    log(
        "[SINGLE] forced entry at selected timestamp; single-trade mode (no re-entry, no flip); "
        "hourly multi-horizon directional check: hold while support stays healthy, "
        "exit after confirmed support deterioration."
    )
    return _simulate_range(
        frame=frame,
        model=model,
        policy=policy,
        cfg=bt_cfg,
        start_i=start_i,
        end_i_exclusive=len(frame),
        initial_equity=bt_cfg.initial_equity,
        log_fn=log,
        stop_on_first_exit_after_entry=True,
        force_entry_at_start=True,
        lock_until_entry_horizon=False,
        single_trade_only=True,
        directional_exit_enabled=True,
        directional_hold_threshold=0.60,
        directional_exit_threshold=0.45,
        directional_exit_confirm_bars=3,
        freeze_leverage_during_trade=True,
    )


def realtime_single_entry_monitor(
    ohlcv: pd.DataFrame,
    horizons: list[int],
    bt_cfg: BacktestConfig,
    model_cfg: ModelConfig,
    policy_cfg: PolicyConfig,
    symbol: str = "BTCUSDT",
    poll_seconds: int = 20,
    max_monitor_hours: float = 72.0,
    directional_hold_threshold: float = 0.60,
    directional_exit_threshold: float = 0.45,
    directional_exit_confirm_bars: int = 3,
    log_fn: Callable[[str], None] | None = None,
) -> LiveMonitorResult:
    """
    Live monitor mode:
    - entry is decided now using latest available closed 1H candle and no future data;
    - each new closed 1H candle updates directional support;
    - exit is triggered after confirmed deterioration.
    """
    log = log_fn or (lambda _msg: None)
    symbol = symbol.upper().strip()
    if not symbol:
        symbol = "BTCUSDT"

    def _merge_with_live(base: pd.DataFrame) -> pd.DataFrame:
        live = fetch_binance_klines(symbol=symbol, interval="1h", limit=1000)
        out = pd.concat([base, live], axis=0)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out

    base = ohlcv.copy() if isinstance(ohlcv, pd.DataFrame) else pd.DataFrame()
    if not base.empty:
        base = base.copy()
        if "Timestamp" in base.columns and not isinstance(base.index, pd.DatetimeIndex):
            base["Timestamp"] = pd.to_datetime(base["Timestamp"], utc=True, errors="coerce")
            base = base.dropna(subset=["Timestamp"]).set_index("Timestamp")
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in base.columns:
                base[col] = pd.to_numeric(base[col], errors="coerce")
        keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in base.columns]
        base = base[keep].dropna().sort_index()

    try:
        raw = _merge_with_live(base)
    except Exception as exc:
        raise RuntimeError(f"Unable to fetch live data for {symbol}: {exc}") from exc

    bundle = prepare_feature_bundle(raw, horizons=horizons, dropna=False)
    frame = bundle.frame.copy()
    frame["regime"] = infer_regime(frame)
    feature_cols = bundle.feature_cols
    horizons = bundle.horizons

    now_ts = frame.index.max()
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    train_start = now_ts - pd.DateOffset(years=bt_cfg.train_years)
    tr = frame[(frame.index >= train_start) & (frame.index < now_ts)].copy()
    needed = feature_cols + [f"target_r_{h}" for h in horizons]
    tr = tr.dropna(subset=needed)
    min_rows = min(1500, max(600, int(0.55 * len(frame))))
    if len(tr) < min_rows:
        raise ValueError(f"Not enough training rows before realtime entry. need>={min_rows}, got={len(tr)}")

    model = MultiHorizonProbabilisticModel(horizons=horizons, feature_cols=feature_cols, config=model_cfg)
    model.fit(tr)
    policy = UtilityPolicyEngine(policy_cfg)

    fc0 = model.forecast_from_history(frame.loc[:now_ts])
    price0 = float(frame.loc[now_ts, "Close"])
    atr0 = float(frame.loc[now_ts, "atr_14"]) if "atr_14" in frame.columns else np.nan
    regime0 = int(frame.loc[now_ts, "regime"]) if "regime" in frame.columns else 0
    dec0, state = policy.force_enter(fc=fc0, state=PositionState(), price=price0, atr=atr0, regime=regime0)
    entry_side = int(state.side)
    entry_lev = float(state.leverage)
    entry_price = float(price0)
    entry_ts = now_ts
    atr_rel_entry = float(frame.loc[now_ts, "atr_rel_14"]) if "atr_rel_14" in frame.columns else 0.0
    equity = bt_cfg.initial_equity
    entry_cost = _trade_cost_pct(entry_lev, atr_rel_entry, bt_cfg)
    equity *= max(1.0 - entry_cost, 0.0)

    log(
        f"[LIVE] ENTRY {symbol} t={entry_ts} side={'LONG' if entry_side > 0 else 'SHORT'} "
        f"lev={entry_lev:.2f} price={entry_price:.2f} reason={dec0.reason}"
    )

    miss_bars = 0
    last_ts = entry_ts
    started = pd.Timestamp.utcnow()
    deadline = started + pd.Timedelta(hours=float(max_monitor_hours))
    rows: list[dict] = []

    while pd.Timestamp.utcnow() < deadline:
        time.sleep(max(int(poll_seconds), 5))
        try:
            raw = _merge_with_live(raw)
        except Exception as exc:
            log(f"[LIVE] data fetch error: {exc}")
            continue

        bundle = prepare_feature_bundle(raw, horizons=horizons, dropna=False)
        frame = bundle.frame.copy()
        frame["regime"] = infer_regime(frame)
        new_ts = [t for t in frame.index if t > last_ts]
        if not new_ts:
            continue

        for ts in new_ts:
            hist = frame.loc[:ts]
            fc = model.forecast_from_history(hist)
            price = float(frame.loc[ts, "Close"])
            support, score = _directional_support_metrics(fc, side=entry_side)
            if support < float(directional_exit_threshold) and score < 0.0:
                miss_bars += 1
            else:
                miss_bars = 0

            live_r = ((price / entry_price) - 1.0) * float(entry_side) * float(entry_lev)
            est_equity = max(equity * (1.0 + live_r), 0.0)

            action = "HOLD"
            reason = "directional_support"
            if miss_bars >= max(int(directional_exit_confirm_bars), 1):
                action = "EXIT"
                reason = f"directional_exit support={support:.2f} score={score:.5f} bars={miss_bars}"

            rows.append(
                {
                    "timestamp": ts,
                    "action": action,
                    "reason": reason,
                    "price": price,
                    "dir_support": support,
                    "dir_score": score,
                    "dir_miss_bars": miss_bars,
                    "equity_mark": est_equity,
                }
            )

            log(
                f"[LIVE] t={ts} action={action} support={support:.2f} score={score:.5f} "
                f"miss={miss_bars} price={price:.2f}"
            )

            if action == "EXIT":
                atr_rel_exit = float(frame.loc[ts, "atr_rel_14"]) if "atr_rel_14" in frame.columns else 0.0
                exit_cost = _trade_cost_pct(entry_lev, atr_rel_exit, bt_cfg)
                final_equity = max(est_equity * (1.0 - exit_cost), 0.0)
                hold_h = float((ts - entry_ts).total_seconds() / 3600.0)
                return LiveMonitorResult(
                    symbol=symbol,
                    entry_ts=entry_ts,
                    entry_side=entry_side,
                    entry_leverage=entry_lev,
                    entry_price=entry_price,
                    exit_ts=ts,
                    exit_price=price,
                    exit_reason=reason,
                    hold_hours=hold_h,
                    final_equity=final_equity,
                    status="closed",
                    step_log=pd.DataFrame(rows),
                )

        last_ts = new_ts[-1]

    price_last = float(frame.loc[last_ts, "Close"])
    live_r = ((price_last / entry_price) - 1.0) * float(entry_side) * float(entry_lev)
    final_equity = max(equity * (1.0 + live_r), 0.0)
    hold_h = float((last_ts - entry_ts).total_seconds() / 3600.0)
    return LiveMonitorResult(
        symbol=symbol,
        entry_ts=entry_ts,
        entry_side=entry_side,
        entry_leverage=entry_lev,
        entry_price=entry_price,
        exit_ts=None,
        exit_price=None,
        exit_reason="monitor_timeout",
        hold_hours=hold_h,
        final_equity=final_equity,
        status="open_timeout",
        step_log=pd.DataFrame(rows),
    )


def explain_forecast_at(
    frame: pd.DataFrame,
    feature_cols: list[str],
    horizons: list[int],
    at_ts: pd.Timestamp,
    bt_cfg: BacktestConfig,
    model_cfg: ModelConfig,
) -> tuple[object, pd.Timestamp]:
    if at_ts.tzinfo is None:
        at_ts = at_ts.tz_localize("UTC")
    else:
        at_ts = at_ts.tz_convert("UTC")

    i = int(frame.index.searchsorted(at_ts))
    if i < 1200 or i >= len(frame):
        raise ValueError("Timestamp outside valid explain range.")

    train_start = at_ts - pd.DateOffset(years=bt_cfg.train_years)
    tr = frame[(frame.index >= train_start) & (frame.index < at_ts)].copy()

    needed = feature_cols + [f"target_r_{h}" for h in horizons]
    tr = tr.dropna(subset=needed)
    if len(tr) < 1500:
        raise ValueError("Not enough training rows before selected timestamp.")

    model = MultiHorizonProbabilisticModel(horizons=horizons, feature_cols=feature_cols, config=model_cfg)
    model.fit(tr)

    # CRITICAL: truncate to <= t before inference.
    fc = model.forecast_from_history(frame.iloc[: i + 1])
    return fc, frame.index[i]
