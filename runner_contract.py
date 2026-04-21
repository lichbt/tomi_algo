"""
runner_contract.py — stable contract used by batch_runner.py.
Keeps dataclasses stable and implements a lightweight real 2-phase adaptive pipeline.
Updated with strategy_adapter integration and corrected metrics output.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from itertools import product
from typing import Dict, Any, Optional, Callable

import numpy as np
import pandas as pd

from strategy_adapter import get_strategy_info, run_strategy, get_strategy_family, get_family_grid


@dataclass
class AdaptiveConfig:
    enabled: bool = True
    light_grid_max: int = 30
    full_grid_max: int = 200
    gate: Dict[str, float] = None
    risk: Dict[str, float] = None
    reject_on_phase1: bool = True

    def __post_init__(self):
        if self.gate is None:
            self.gate = {"min_sharpe": 0.30, "min_trades": 40, "min_oos_is_ratio": 0.40, "min_oos_trades": 40}
        if self.risk is None:
            self.risk = {"model": "half_kelly", "cap_pct": 0.01}


@dataclass
class PhaseResult:
    passed: bool
    best_params: Dict[str, Any]
    best_metrics: Dict[str, float]
    combos_tested: int = 0
    details: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AllocatorResult:
    model: str
    kelly_fraction: float
    half_kelly_fraction: float
    risk_cap_pct: float
    final_risk_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RunOutput:
    strategy: str
    status: str
    adaptive_mode: bool
    phase1: PhaseResult
    phase2: Optional[PhaseResult]
    allocator: AllocatorResult
    rejection_reason: Optional[str]
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.phase2 is not None:
            d["phase2"] = self.phase2.to_dict()
        return d


class LoadStrategyModuleError(Exception):
    pass


def _load_frozen_params(strategy_name: str) -> Optional[Dict[str, Any]]:
    """Load frozen (pre-optimized) params from saved results, or None if not found."""
    import os
    import json as json_lib
    base = "/Users/lich/trading-system/backtest_results"
    fname = strategy_name.lower().replace("_", "_") + "_result.json"
    path = os.path.join(base, fname)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json_lib.load(f)
        # prefer phase2 if passed, else phase1
        if data.get("phase2", {}).get("passed"):
            return data["phase2"]["best_params"]
        if data.get("phase1", {}).get("passed"):
            return data["phase1"]["best_params"]
    except Exception:
        pass
    return None


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")
    if not isinstance(df.index, pd.DatetimeIndex):
        if "datetime" in df.columns:
            df = df.copy()
            df.index = pd.to_datetime(df["datetime"])
            df = df.drop(columns=["datetime"], errors="ignore")
        else:
            raise ValueError("No datetime column found to set as index")
    return df


def _sharpe_from_series(returns: pd.Series, periods_per_year=252):
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / returns.std())


def _max_drawdown(values):
    if len(values) == 0:
        return 0.0
    running_max = np.maximum.accumulate(values)
    drawdown = (values - running_max) / (running_max + 1e-12)
    return float(np.min(drawdown))


def _calmar(series):
    """Calmar ratio = annual return / max drawdown (abs), using equity curve drawdown for consistency."""
    if len(series) == 0:
        return 0.0
    equity = (1.0 + series).cumprod()
    cum = float(equity.iloc[-1]) if len(equity) else 1.0
    ann_return = (cum ** (252.0 / max(len(series), 1))) - 1.0
    dd = abs(_max_drawdown(equity.values))
    if dd == 0:
        return 0.0
    return float(ann_return / dd)


def _win_rate_and_payoff(series):
    """Return (win_rate, payoff_ratio) from a pd.Series of P&L per trade."""
    if len(series) == 0:
        return 0.0, 0.0
    profitable = series[series > 0]
    total_trades = len(series)
    win_rate = float(len(profitable) / total_trades) if total_trades > 0 else 0.0
    avg_win = float(profitable.mean()) if len(profitable) > 0 else 0.0
    avg_loss = float(series[series <= 0].mean()) if len(series[series <= 0]) > 0 else 0.0
    payoff = float(avg_win / abs(avg_loss)) if avg_loss != 0 else 0.0
    return win_rate, payoff


def _light_grid_search(df, param_grid, metric_fn, max_combos=30):
    keys = list(param_grid.keys())
    ranges = [param_grid[k] for k in keys]
    total = 1
    for r in ranges:
        total *= len(r)
    if total <= max_combos:
        candidates = list(product(*ranges))
    else:
        import random
        candidates = [tuple(random.choice(r) for r in ranges) for _ in range(max_combos)]
    best_score = -np.inf
    best_params = None
    tested = 0
    for cand in candidates:
        params = dict(zip(keys, cand))
        try:
            m = metric_fn(df, **params)
            tested += 1
            if m > best_score:
                best_score = m
                best_params = params
        except Exception:
            continue
    return best_params, best_score, tested


def _evaluate_strategy(df_subset: pd.DataFrame, strategy_name: str, params: Dict[str, Any], backtest_fn: Callable = None):
    if backtest_fn is not None:
        result = backtest_fn(df_subset.copy(), **params)
        if isinstance(result, dict):
            return (
                result.get("sharpe", 0.0),
                result.get("trades", 0),
                result.get("returns", pd.Series(dtype=float)),
                result.get("final_value", 1.0),
            )

    signals = run_strategy(strategy_name, df_subset.copy(), params)
    rets = df_subset["close"].pct_change().fillna(0.0)
    strat_rets = signals.shift(1).fillna(0.0) * rets
    trades = int((signals.diff().fillna(0).abs() > 0).sum())
    sharpe = _sharpe_from_series(strat_rets)
    final_value = float((1.0 + strat_rets).cumprod().iloc[-1]) if len(strat_rets) else 1.0
    return sharpe, trades, strat_rets, final_value


def run_backtest_pipeline(strategy_name: str,
                          data: pd.DataFrame,
                          default_params: Dict[str, Any] = None,
                          adaptive_config: AdaptiveConfig = None,
                          config: Optional[AdaptiveConfig] = None,
                          phase1_only: bool = False,
                          backtest_fn: Callable = None) -> RunOutput:
    # Backward compatibility: support both config= and adaptive_config= kwargs
    if adaptive_config is None and config is not None:
        adaptive_config = config
    config = adaptive_config if adaptive_config is not None else AdaptiveConfig()
    try:
        data = _normalize_ohlcv(data)
        data = data.ffill().bfill()
        # 5Y fixed split: 2015-2020 IS, 2020-2025 OOS
        # Make split timestamp timezone-aware to match data index
        split_ts = pd.Timestamp("2020-01-01", tz=data.index.tz) if data.index.tz is not None else pd.Timestamp("2020-01-01")
        split_date = data.index.searchsorted(split_ts)
        df_is = data.iloc[:split_date]
        df_oos = data.iloc[split_date:]
        default_params = default_params or {}

        family = get_strategy_family(strategy_name)
        phase_grid = getattr(config, "phase1_grid", None) or get_family_grid(family)

        # strategy-specific overrides
        lname = strategy_name.lower()
        if "macd" in lname:
            phase_grid = {
                "macd_fast": [8, 12, 16],
                "macd_slow": [21, 26, 34],
                "macd_signal": [7, 9],
                "adx_threshold": [20, 25],
            }
        elif "volatility_expansion" in lname:
            phase_grid = {
                "bb_period": [14, 20, 30],
                "bb_std": [1.5, 2.0],
                "squeeze_percentile": [5, 10, 15],
                "stop_atr_mult": [1.5, 2.0, 3.0],
            }
        elif "rsi_mean_reversion" in lname:
            phase_grid = {
                "rsi_period": [10, 14, 21],
                "oversold": [25, 30, 35],
                "overbought": [65, 70, 75],
                "atr_mult": [1.5, 2.0, 2.5],
            }

        # Phase 1 optimization on IS (2015-2020)
        best_params_p1, score_p1, tested_p1 = _light_grid_search(
            df_is,
            phase_grid,
            lambda df, **p: _evaluate_strategy(df, strategy_name, {**default_params, **p}, backtest_fn)[0],
            max_combos=config.light_grid_max,
        )

        if best_params_p1 is None:
            return RunOutput(
                strategy=strategy_name,
                status="NO_VALID_PARAMS",
                adaptive_mode=True,
                phase1=PhaseResult(False, {}, {}, tested_p1),
                phase2=None,
                allocator=AllocatorResult(config.risk.get("model", "half_kelly"), 0.0, 0.0, config.risk.get("cap_pct", 0.01), 0.0),
                rejection_reason="No valid parameter set",
                timestamp=datetime.utcnow().isoformat() + "Z",
            )

        # Phase 1 evaluation on IS with best IS params
        sh_p1, tr_p1, rets_p1, fv_p1 = _evaluate_strategy(df_is, strategy_name, {**default_params, **best_params_p1}, backtest_fn)
        phase1_passed = sh_p1 >= config.gate["min_sharpe"] and tr_p1 >= config.gate["min_trades"]
        phase1 = PhaseResult(
            passed=phase1_passed,
            best_params=best_params_p1,
            best_metrics={
                "sharpe": float(sh_p1),
                "trades": int(tr_p1),
                "final_value": float(fv_p1),
                "max_drawdown": float(_max_drawdown((1.0 + rets_p1).cumprod().values)),
            },
            combos_tested=tested_p1,
        )

        if not phase1_passed:
            return RunOutput(
                strategy=strategy_name,
                status="REJECTED_PHASE1",
                adaptive_mode=True,
                phase1=phase1,
                phase2=None,
                allocator=AllocatorResult(config.risk.get("model", "half_kelly"), 0.0, 0.0, config.risk.get("cap_pct", 0.01), 0.0),
                rejection_reason="Phase 1 gate not passed",
                timestamp=datetime.utcnow().isoformat() + "Z",
            )

        if phase1_only:
            risk_pct = min(config.risk.get("cap_pct", 0.01), 0.01)
            return RunOutput(
                strategy=strategy_name,
                status="OK_PHASE1",
                adaptive_mode=True,
                phase1=phase1,
                phase2=None,
                allocator=AllocatorResult(config.risk.get("model", "half_kelly"), risk_pct * 2, risk_pct, risk_pct, risk_pct),
                rejection_reason=None,
                timestamp=datetime.utcnow().isoformat() + "Z",
            )

        # Phase 2: Run OOS with the SAME params from Phase 1 IS optimization
        # Use frozen IS params (best_params_p1) for OOS evaluation - no re-optimization
        sh_oos, tr_oos, rets_oos, fv_oos = _evaluate_strategy(df_oos, strategy_name, {**default_params, **best_params_p1}, backtest_fn)
        oos_is_ratio = float(sh_oos / sh_p1) if sh_p1 not in (0, 0.0) else 0.0
        calmar_val = float(_calmar(rets_oos)) if len(rets_oos) else 0.0
        max_dd_oos = float(_max_drawdown((1.0 + rets_oos).cumprod().values)) if len(rets_oos) else 0.0
# win_rate / payoff for OOS
        wr, pr = _win_rate_and_payoff(rets_oos)
        min_oos_trades = config.gate.get("min_oos_trades", 40)
        phase2_passed = oos_is_ratio >= config.gate["min_oos_is_ratio"] and tr_oos >= min_oos_trades

        phase2 = PhaseResult(
            passed=phase2_passed,
            best_params=best_params_p1,
            best_metrics={
                "sharpe_oos": float(sh_oos),
                "trades_oos": int(tr_oos),
                "final_value_oos": float(fv_oos),
                "oos_is_ratio": float(oos_is_ratio),
                "calmar": float(calmar_val),
                "max_drawdown": max_dd_oos,
                "win_rate": float(wr),
                "payoff_ratio": float(pr),
                # Kelly derived from win_rate and payoff ratio (Empirical Kelly)
                "kelly_fraction": float(max(0, min(1, (wr * pr - (1 - wr)) / pr))) if pr > 0 else 0.0,
            },
            combos_tested=tested_p1,
        )

        if not phase2_passed:
            reject_reason = "Phase 2 OOS/IS gate not passed"
            if tr_oos < min_oos_trades:
                reject_reason = f"Phase 2 OOS trades ({tr_oos}) below min ({min_oos_trades})"

        if not phase2_passed:
            return RunOutput(
                strategy=strategy_name,
                status="REJECTED_PHASE2",
                adaptive_mode=True,
                phase1=phase1,
                phase2=phase2,
                allocator=AllocatorResult(config.risk.get("model", "half_kelly"), 0.0, 0.0, config.risk.get("cap_pct", 0.01), 0.0),
                rejection_reason=reject_reason,
                timestamp=datetime.utcnow().isoformat() + "Z",
            )

        risk_pct = min(config.risk.get("cap_pct", 0.01), 0.01)
        allocator = AllocatorResult(
            model=config.risk.get("model", "half_kelly"),
            kelly_fraction=risk_pct * 2,
            half_kelly_fraction=risk_pct,
            risk_cap_pct=risk_pct,
            final_risk_pct=risk_pct,
        )

        return RunOutput(
            strategy=strategy_name,
            status="OK",
            adaptive_mode=True,
            phase1=phase1,
            phase2=phase2,
            allocator=allocator,
            rejection_reason=None,
            timestamp=datetime.utcnow().isoformat() + "Z",
        )

    except Exception as e:
        return RunOutput(
            strategy=strategy_name,
            status="ERROR",
            adaptive_mode=False,
            phase1=PhaseResult(False, {}, {}, 0),
            phase2=None,
            allocator=AllocatorResult(config.risk.get("model", "half_kelly"), 0.0, 0.0, config.risk.get("cap_pct", 0.01), 0.0),
            rejection_reason=str(e),
            timestamp=datetime.utcnow().isoformat() + "Z",
        )
