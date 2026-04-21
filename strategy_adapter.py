"""
Strategy Adapter — Unified wrapper for backtest pipeline.

Routes any strategy function to: signal = -1/0/1 (short/flat/long)
Handles different signature styles:
- df/params style: strategy_NAME(df, params) -> pd.Series
- OHLCV style: strategy_NAME(close, high, low, volume, ...) -> pd.Series
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Callable, Optional


# Family grid templates for Phase 1 optimization
FAMILY_GRIDS = {
    "trend": {
        "lookback": [8, 12, 16, 21, 30],
        "period": [10, 14, 21, 30, 50],
        "threshold": [15, 20, 25, 30, 40],
        "stop_atr_mult": [1.5, 2.0, 2.5, 3.0],
        "adx_threshold": [15, 20, 25, 30],
        "ema_fast": [8, 12, 21],
        "ema_slow": [26, 50, 100],
    },
    "mean_reversion": {
        "lookback": [10, 14, 21, 30, 50],
        "period": [10, 14, 21, 30],
        "rsi_period": [10, 14, 21, 28],
        "stoch_period": [14, 21, 28],
        "oversold": [20, 25, 30, 35],
        "overbought": [65, 70, 75, 80],
        "stop_atr_mult": [1.5, 2.0, 2.5, 3.0],
        "entry_z": [1.5, 2.0, 2.5],
        "exit_z": [0.0, 0.5, 1.0],
        "z_period": [20, 50, 100],
    },
    "volatility": {
        "bb_period": [14, 20, 30, 50],
        "bb_std": [1.5, 2.0, 2.5, 3.0],
        "keltner_period": [14, 20, 30, 50],
        "keltner_mult": [1.5, 2.0, 2.5, 3.0],
        "stop_atr_mult": [1.5, 2.0, 2.5, 3.0],
        "atr_period": [14, 20, 30],
        "squeeze_percentile": [0.1, 0.2, 0.3, 0.5],
        "squeeze_length": [10, 20, 30, 50],
    },
    "structure": {
        "lookback": [10, 20, 30, 50, 100],
        "breakout_bars": [1, 2, 3, 5],
        "stop_atr_mult": [1.5, 2.0, 2.5, 3.0],
        "atr_period": [14, 20, 30],
        "volume_filter_mult": [1.0, 1.5, 2.0],
        "min_bars": [3, 5, 10],
    },
    "session": {
        "session_start": [0, 7, 9, 13],
        "session_end": [3, 12, 15, 20],
        "stop_atr_mult": [1.5, 2.0, 2.5, 3.0],
        "atr_period": [14, 20, 30],
        "session_tz_offset": [-5, 0, 1],
    },
    "pairs": {
        "lookback": [20, 50, 100, 200],
        "entry_z": [1.5, 2.0, 2.5, 3.0],
        "exit_z": [0.0, 0.5, 1.0, 1.5],
        "atr_mult": [1.5, 2.0, 2.5],
        "hedge_ratio_period": [20, 50, 100],
        "kalman_window": [20, 50, 100],
    },
    "regime": {
        "lookback": [20, 50, 100, 200],
        "regime_threshold": [0.5, 0.6, 0.7, 0.8],
        "hmm_states": [2, 3, 4],
        "atr_mult": [1.5, 2.0, 2.5],
    },
}


# ===== RISK/TRADE ALLOCATION (v15+) =====
# Allocate based on Sharpe efficiency with hard 1% cap per leg + family concentration cap
RISK_PER_LEG_PCT = 0.01        # hard cap 1% per strategy leg (STRICT — never exceeded)
TOTAL_RISK_BUDGET_PCT = 0.05   # target total risk across concurrent legs (5%)
FAMILY_RISK_CAP_PCT = 0.40     # max 40% of TOTAL_RISK_BUDGET_PCT per strategy family
EFFICIENCY_USE_SHARPE = True  # use Sharpe as efficiency scalar


def _family_concentration_weights(legs: list, sharpe_values: list, families: list):
    """Apply family-level concentration cap before per-leg cap.

    Steps:
    1. Compute raw risk from Sharpe ratios (same as _risk_trade_weights)
    2. For each family, sum its raw risk
    3. If any family exceeds FAMILY_RISK_CAP_PCT, scale that family down proportionally
    4. Return adjusted risk per leg (still needs per-leg cap applied afterwards)
    """
    if not legs:
        return sharpe_values  # return raw as fallback

    eff = [max(0.0, float(s)) for s in sharpe_values]
    total_eff = sum(eff) or 1.0
    raw_risk = [e / total_eff * TOTAL_RISK_BUDGET_PCT for e in eff]

    # Step 1: apply family cap
    family_raw = {}
    family_total = {}
    for i, fam in enumerate(families):
        family_raw.setdefault(fam, []).append(raw_risk[i])
        family_total[fam] = family_total.get(fam, 0.0) + raw_risk[i]

    family_scale = {}
    family_cap_abs = FAMILY_RISK_CAP_PCT * TOTAL_RISK_BUDGET_PCT
    for fam, fam_total in family_total.items():
        if fam_total > family_cap_abs:
            family_scale[fam] = family_cap_abs / fam_total
        else:
            family_scale[fam] = 1.0

    adjusted = []
    for i, fam in enumerate(families):
        adj = raw_risk[i] * family_scale[fam]
        adjusted.append(adj)

    return adjusted


def _risk_trade_weights(sharpe_values, families: list = None):
    """Return normalized risk weights from Sharpe values using Risk/Trade method.

    Formula:
      raw_risk_i = S_i / ΣS × 5%
      if family_i_total > 40%: scale family down proportionally
      risk_i = min(1%, adjusted_raw_risk_i)   ← STRICT cap, NO renormalization above 1%

    Returns list of risk fractions (e.g. 0.01 = 1% per leg).
    """
    if not sharpe_values:
        return []

    eff = [max(0.0, float(s)) for s in sharpe_values]

    # Apply family concentration cap if families provided
    if families:
        intermediate = _family_concentration_weights(
            list(range(len(eff))), eff, families
        )
    else:
        total_eff = sum(eff) or 1.0
        intermediate = [e / total_eff * TOTAL_RISK_BUDGET_PCT for e in eff]

    # STRICT per-leg cap: min(1%, raw) — never re-expanded above 1%
    capped = [min(v, RISK_PER_LEG_PCT) for v in intermediate]
    return capped


def compute_position_size(price: float, atr: float, risk_pct: float) -> float:
    """Compute position size (contracts/lots) given price, ATR, and risk %.
    
    size = risk_pct × capital / (atr_per_contract)
    """
    if atr <= 0 or price <= 0:
        return 0.0
    # assume capital = 1.0 (unit) for relative sizing
    return risk_pct / (atr / price)


# Default Sharpe proxies for allocation (replace with live-derived when available)
DEFAULT_SHARPES = {
    "donchian_breakout": 0.24,
    "macd_momentum": 0.17,
    "volatility_expansion": 0.28,
    "rsi_mean_reversion": 0.30,
    "bb_deviation_reversion": 0.20,
    "aroon_ema_trend": 0.15,
}


def get_default_sharpe(strategy_name: str) -> float:
    """Get default Sharpe for a strategy. Returns 0.20 if unknown."""
    return DEFAULT_SHARPES.get(strategy_name, 0.20)


# ===== END RISK/TRADE ALLOCATION =====


def get_family_grid(family: str) -> Dict[str, list]:
    """Return Phase 1 optimization grid for a strategy family."""
    return FAMILY_GRIDS.get(family, FAMILY_GRIDS["trend"])


# Import registry for strategy functions
STRATEGY_REGISTRY: Dict[str, Dict[str, Any]] = {}


def _register_strategies():
    """Lazy import and register all strategy functions."""
    global STRATEGY_REGISTRY
    if STRATEGY_REGISTRY:
        return
    
    try:
        from strategies.strategy_macd_momentum import strategy_macd_momentum
        STRATEGY_REGISTRY["macd_momentum"] = {"func": strategy_macd_momentum, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_volatility_expansion import strategy_volatility_expansion
        STRATEGY_REGISTRY["volatility_expansion"] = {"func": strategy_volatility_expansion, "style": "df_params", "family": "volatility"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_rsi_mean_reversion import strategy_rsi_mean_reversion
        STRATEGY_REGISTRY["rsi_mean_reversion"] = {"func": strategy_rsi_mean_reversion, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_zscore_mean_reversion import strategy_zscore_mean_reversion
        STRATEGY_REGISTRY["zscore_mean_reversion"] = {"func": strategy_zscore_mean_reversion, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_donchian_breakout import strategy_donchian_breakout
        STRATEGY_REGISTRY["donchian_breakout"] = {"func": strategy_donchian_breakout, "style": "df_params", "family": "structure"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_bollinger_keltner_squeeze import strategy_bollinger_keltner_squeeze
        STRATEGY_REGISTRY["bollinger_keltner_squeeze"] = {"func": strategy_bollinger_keltner_squeeze, "style": "df_params", "family": "volatility"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_supertrend_volume import strategy_supertrend_volume
        STRATEGY_REGISTRY["supertrend_volume"] = {"func": strategy_supertrend_volume, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_supertrend_ema import strategy_supertrend_ema
        STRATEGY_REGISTRY["supertrend_ema"] = {"func": strategy_supertrend_ema, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_double_supertrend import strategy_double_supertrend
        STRATEGY_REGISTRY["double_supertrend"] = {"func": strategy_double_supertrend, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_keltner_channels import strategy_keltner_channels
        STRATEGY_REGISTRY["keltner_channels"] = {"func": strategy_keltner_channels, "style": "df_params", "family": "volatility"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_stochastic import strategy_stochastic
        STRATEGY_REGISTRY["stochastic"] = {"func": strategy_stochastic, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_ichimoku_cloud import strategy_ichimoku_cloud
        STRATEGY_REGISTRY["ichimoku_cloud"] = {"func": strategy_ichimoku_cloud, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_adx_regime_switching import strategy_adx_regime_switching
        STRATEGY_REGISTRY["adx_regime_switching"] = {"func": strategy_adx_regime_switching, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_aroon_ema_trend import strategy_aroon_ema_trend
        STRATEGY_REGISTRY["aroon_ema_trend"] = {"func": strategy_aroon_ema_trend, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_vortex_trend import strategy_vortex_trend
        STRATEGY_REGISTRY["vortex_trend"] = {"func": strategy_vortex_trend, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_swing_structure_breakout import strategy_swing_structure_breakout
        STRATEGY_REGISTRY["swing_structure_breakout"] = {"func": strategy_swing_structure_breakout, "style": "df_params", "family": "structure"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_pivot_points import strategy_pivot_points
        STRATEGY_REGISTRY["pivot_points"] = {"func": strategy_pivot_points, "style": "df_params", "family": "structure"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_smc_order_blocks import strategy_smc_order_blocks
        STRATEGY_REGISTRY["smc_order_blocks"] = {"func": strategy_smc_order_blocks, "style": "df_params", "family": "structure"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_donchian_volume import strategy_donchian_volume
        STRATEGY_REGISTRY["donchian_volume"] = {"func": strategy_donchian_volume, "style": "df_params", "family": "structure"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_vwap_pullback import strategy_vwap_pullback
        STRATEGY_REGISTRY["vwap_pullback"] = {"func": strategy_vwap_pullback, "style": "df_params", "family": "session"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_asia_session_sweep import strategy_asia_session_sweep
        STRATEGY_REGISTRY["asia_session_sweep"] = {"func": strategy_asia_session_sweep, "style": "df_params", "family": "session"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_frama import strategy_frama
        STRATEGY_REGISTRY["frama"] = {"func": strategy_frama, "style": "df_params", "family": "volatility"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_linear_regression_hook import strategy_linear_regression_hook
        STRATEGY_REGISTRY["linear_regression_hook"] = {"func": strategy_linear_regression_hook, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_elders_impulse import strategy_elders_impulse
        STRATEGY_REGISTRY["elders_impulse"] = {"func": strategy_elders_impulse, "style": "ohlcv_args", "family": "trend"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_hmm_regime_filter import strategy_hmm_regime_filter
        STRATEGY_REGISTRY["hmm_regime_filter"] = {"func": strategy_hmm_regime_filter, "style": "df_params", "family": "regime"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_kalman_mean_reversion import strategy_kalman_mean_reversion
        STRATEGY_REGISTRY["kalman_mean_reversion"] = {"func": strategy_kalman_mean_reversion, "style": "df_params", "family": "pairs"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_cointegration_pairs import strategy_cointegration_pairs
        STRATEGY_REGISTRY["cointegration_pairs"] = {"func": strategy_cointegration_pairs, "style": "df_params", "family": "pairs"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_rsi2_connors import strategy_rsi2_connors
        STRATEGY_REGISTRY["rsi2_connors"] = {"func": strategy_rsi2_connors, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_connors_rsi_mr import strategy_connors_rsi_mr
        STRATEGY_REGISTRY["connors_rsi_mr"] = {"func": strategy_connors_rsi_mr, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_crsi_mean_reversion import strategy_crsi_mean_reversion
        STRATEGY_REGISTRY["crsi_mean_reversion"] = {"func": strategy_crsi_mean_reversion, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_ibs_oversold import strategy_ibs_oversold
        STRATEGY_REGISTRY["ibs_oversold"] = {"func": strategy_ibs_oversold, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_ibs_rsi_oversold import strategy_ibs_rsi_oversold
        STRATEGY_REGISTRY["ibs_rsi_oversold"] = {"func": strategy_ibs_rsi_oversold, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_bb_deviation_reversion import strategy_bb_deviation_reversion
        STRATEGY_REGISTRY["bb_deviation_reversion"] = {"func": strategy_bb_deviation_reversion, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_atr_scaled_mean_reversion import strategy_atr_scaled_mean_reversion
        STRATEGY_REGISTRY["atr_scaled_mean_reversion"] = {"func": strategy_atr_scaled_mean_reversion, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_choppiness_index_mean_reversion import strategy_choppiness_index_mean_reversion
        STRATEGY_REGISTRY["choppiness_index_mean_reversion"] = {"func": strategy_choppiness_index_mean_reversion, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_choppiness_index_mr import strategy_choppiness_index_mr
        STRATEGY_REGISTRY["choppiness_index_mr"] = {"func": strategy_choppiness_index_mr, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_three_down_three_up import strategy_three_down_three_up
        STRATEGY_REGISTRY["three_down_three_up"] = {"func": strategy_three_down_three_up, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_lliterh_mean_reversion import strategy_lliterh_mean_reversion
        STRATEGY_REGISTRY["lliterh_mean_reversion"] = {"func": strategy_lliterh_mean_reversion, "style": "df_params", "family": "mean_reversion"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_volatility_volume import strategy_volatility_volume
        STRATEGY_REGISTRY["volatility_volume"] = {"func": strategy_volatility_volume, "style": "df_params", "family": "volatility"}
    except ImportError:
        pass
    
    try:
        from strategies.strategy_multi_timeframe import strategy_multi_timeframe
        STRATEGY_REGISTRY["multi_timeframe"] = {"func": strategy_multi_timeframe, "style": "df_params", "family": "trend"}
    except ImportError:
        pass
    
    # Portfolio v13 strategies (different signature)
    try:
        from strategies.portfolio_v13_strategies import strategy_donchian_breakout, strategy_macd_momentum, strategy_volatility_expansion, strategy_adx_trend, strategy_ichimoku_cloud, strategy_supertrend_vol
        STRATEGY_REGISTRY["donchian_breakout_v13"] = {"func": strategy_donchian_breakout, "style": "ohlcv_args", "family": "structure"}
        STRATEGY_REGISTRY["macd_momentum_v13"] = {"func": strategy_macd_momentum, "style": "ohlcv_args", "family": "trend"}
        STRATEGY_REGISTRY["volatility_expansion_v13"] = {"func": strategy_volatility_expansion, "style": "ohlcv_args", "family": "volatility"}
        STRATEGY_REGISTRY["adx_trend_v13"] = {"func": strategy_adx_trend, "style": "ohlcv_args", "family": "trend"}
        STRATEGY_REGISTRY["ichimoku_cloud_v13"] = {"func": strategy_ichimoku_cloud, "style": "ohlcv_args", "family": "trend"}
        STRATEGY_REGISTRY["supertrend_vol_v13"] = {"func": strategy_supertrend_vol, "style": "ohlcv_args", "family": "trend"}
    except ImportError:
        pass


def get_strategy_info(strategy_name: str) -> Optional[Dict[str, Any]]:
    """Get strategy function and metadata by name."""
    _register_strategies()
    key = strategy_name.lower()
    # Direct match
    if key in STRATEGY_REGISTRY:
        return STRATEGY_REGISTRY[key]
    # Fuzzy match
    for name, info in STRATEGY_REGISTRY.items():
        if key in name or name in key:
            return info
    return None


def run_strategy(strategy_name: str, df: pd.DataFrame, params: Dict[str, Any]) -> pd.Series:
    """
    Run any strategy and return signals: -1 (short), 0 (flat), 1 (long).
    
    Args:
        strategy_name: e.g., "macd_momentum", "volatility_expansion"
        df: OHLCV DataFrame with columns [open, high, low, close, volume]
        params: strategy-specific parameters
    
    Returns:
        pd.Series of signals (-1, 0, 1)
    """
    info = get_strategy_info(strategy_name)
    if info is None:
        raise ValueError(f"Strategy not found: {strategy_name}")
    
    func = info["func"]
    style = info["style"]
    
    # Normalize input DataFrame
    if "close" not in df.columns:
        raise ValueError("DataFrame must contain 'close' column")
    df = df.copy()
    df = df.ffill().bfill()
    
    signals = pd.Series(0, index=df.index, dtype=float)
    
    if style == "df_params":
        # Strategy expects (df, params)
        signals = func(df, params)
    elif style == "ohlcv_args":
        # Strategy expects (close, high, low, volume, ...)
        close = df["close"]
        high = df.get("high", close)
        low = df.get("low", close)
        volume = df.get("volume", pd.Series(1, index=df.index))
        signals = func(close, high, low, volume, **params)
    else:
        raise ValueError(f"Unknown strategy style: {style}")
    
    # Ensure signals are -1/0/1
    if signals is not None and len(signals) > 0:
        signals = signals.fillna(0).clip(-1, 1).astype(int)
    return signals


def get_strategy_family(strategy_name: str) -> str:
    """Get strategy family for grid selection."""
    info = get_strategy_info(strategy_name)
    if info is None:
        return "trend"
    return info.get("family", "trend")


def get_default_params(strategy_name: str) -> Dict[str, Any]:
    """Get default parameters for a strategy."""
    info = get_strategy_info(strategy_name)
    if info is None:
        return {}
    family = info.get("family", "trend")
    return get_family_grid(family)


# Auto-register on import
_register_strategies()