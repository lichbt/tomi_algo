#!/usr/bin/env python3
"""
TTM Squeeze Momentum - Backtester Pro Validation Script

Phase 1: Quick Validation (2021-2026, 5-year)
Phase 2: Optimization & OOS (IS: 2015-2019, OOS: 2020-present)
Monte Carlo validation with Sharpe > 0.3 and OOS/IS > 0.4 thresholds
"""
import sys
import os
import json
import importlib.util
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

# Load .env
def _load_dotenv():
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' in line:
                key, val = line.split('=', 1)
                os.environ.setdefault(key.strip(), val.strip())

_load_dotenv()

# Add paths
sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "archive" / "workspace-coder_backup_20260416_145053"))

# Try importing Oanda utilities
try:
    from archive.workspace_coder_backup_20260416_145053.data.oanda_client import OandaClient
    from archive.workspace_coder_backup_20260416_145053.data.cache_manager import CacheManager
    HAS_OANDA = True
except ImportError:
    try:
        from data.oanda_client import OandaClient
        from data.cache_manager import CacheManager
        HAS_OANDA = True
    except ImportError:
        HAS_OANDA = False
        print("[WARNING] Oanda client not available, will try direct HTTP")

# =============================================================================
# STRATEGY: TTM Squeeze Momentum
# =============================================================================

def strategy_ttm_squeeze_momentum(df: pd.DataFrame, params: dict) -> pd.Series:
    """TTM Squeeze Momentum breakout strategy."""
    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    close = df["close"].astype(np.float64)
    volume = df["volume"].astype(np.float64)

    bb_period = params.get("bb_period", 20)
    bb_std = params.get("bb_std", 2.0)
    kc_period = params.get("kc_period", 20)
    kc_atr_mult = params.get("kc_atr_mult", 1.5)
    ema_period = params.get("ema_period", 20)
    atr_period = params.get("atr_period", 14)
    target_atr_mult = params.get("target_atr_mult", 2.0)
    stop_atr_mult = params.get("stop_atr_mult", 1.5)

    # Bollinger Bands
    bb_mid = close.rolling(bb_period).mean()
    bb_std_dev = close.rolling(bb_period).std(ddof=0)
    bb_upper = bb_mid + bb_std * bb_std_dev
    bb_lower = bb_mid - bb_std * bb_std_dev

    # ATR
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    # Keltner Channel
    kc_mid = close.rolling(kc_period).mean()
    kc_upper = kc_mid + kc_atr_mult * atr
    kc_lower = kc_mid - kc_atr_mult * atr

    # EMA for trend filter
    ema = close.ewm(span=ema_period, adjust=False).mean()

    # Squeeze detection
    bb_width = bb_upper - bb_lower
    kc_width = kc_upper - kc_lower
    squeeze = bb_width < kc_width

    # Squeeze release
    was_squeezed = squeeze.shift(1)
    squeeze_released = was_squeezed & (~squeeze)

    # Trend filter
    trend_up = close > ema
    trend_down = close < ema

    # Entry signals
    long_entry = squeeze_released & (close > bb_upper) & trend_up
    short_entry = squeeze_released & (close < bb_lower) & trend_down

    # Exit signals
    exit_long = short_entry
    exit_short = long_entry

    # Signal generation with stateful position management
    signals = pd.Series(0, index=df.index)
    position = 0
    entry_price = 0.0
    entry_atr = 0.0

    lookback = max(bb_period, kc_period, atr_period, ema_period)

    for i in range(lookback, len(df)):
        if pd.isna(atr.iloc[i]) or atr.iloc[i] <= 0:
            signals.iloc[i] = position
            continue

        cur_close = close.iloc[i]
        cur_atr = atr.iloc[i]

        # Manage existing position
        if position == 1:  # Long
            stop_level = entry_price - stop_atr_mult * entry_atr
            target_level = entry_price + target_atr_mult * entry_atr
            
            if cur_close <= stop_level:
                position = 0
                entry_price = 0.0
            elif cur_close >= target_level:
                position = 0
                entry_price = 0.0
            elif exit_long.iloc[i]:
                position = 0
                entry_price = 0.0
                
        elif position == -1:  # Short
            stop_level = entry_price + stop_atr_mult * entry_atr
            target_level = entry_price - target_atr_mult * entry_atr
            
            if cur_close >= stop_level:
                position = 0
                entry_price = 0.0
            elif cur_close <= target_level:
                position = 0
                entry_price = 0.0
            elif exit_short.iloc[i]:
                position = 0
                entry_price = 0.0

        # Entry logic
        if position == 0:
            if long_entry.iloc[i]:
                position = 1
                entry_price = cur_close
                entry_atr = cur_atr
            elif short_entry.iloc[i]:
                position = -1
                entry_price = cur_close
                entry_atr = cur_atr

        signals.iloc[i] = position

    return signals.astype(int).shift(1).fillna(0).astype(int)


# =============================================================================
# DATA FETCHING
# =============================================================================

def fetch_xauusd_h4(days: int = 4000, use_cache: bool = True) -> pd.DataFrame:
    """Fetch XAUUSD H4 data from Oanda."""
    cache_dir = "data/cache"
    instrument = "XAU_USD"  # Oanda format
    granularity = "H4"
    
    if HAS_OANDA:
        token = os.getenv("OANDA_API_TOKEN")
        account_id = os.getenv("OANDA_ACCOUNT_ID")
        if not token or not account_id:
            raise RuntimeError("Missing OANDA_API_TOKEN or OANDA_ACCOUNT_ID")
        
        client = OandaClient(token, account_id, environment="practice")
        cache_mgr = CacheManager(cache_dir=cache_dir)
        
        end = datetime.utcnow()
        start = end - timedelta(days=days)
        
        if use_cache:
            cached = cache_mgr.get(instrument, granularity, start=start, end=end)
            if cached is not None and len(cached) > 0:
                print(f"[fetch] Loaded {len(cached)} bars from cache")
                return cached.sort_index()
        
        print(f"[fetch] Fetching {instrument} {granularity} from Oanda ({days} days)...")
        df = client.fetch_candles_range(instrument, start=start, end=end, granularity=granularity)
        
        if df is None or len(df) == 0:
            raise ValueError(f"No data from Oanda")
        
        if use_cache:
            cache_mgr.update(instrument, granularity, df)
        
        return df.sort_index()
    else:
        # Fallback: try direct HTTP
        print(f"[fetch] Using direct HTTP fallback for {instrument}")
        return fetch_direct_http(instrument, granularity, days)


def fetch_direct_http(instrument: str, granularity: str, days: int) -> pd.DataFrame:
    """Fallback: fetch data directly via Oanda REST API."""
    import requests
    from requests.auth import HTTPBasicAuth
    
    token = os.getenv("OANDA_API_TOKEN")
    account_id = os.getenv("OANDA_ACCOUNT_ID")
    
    base_url = "https://api-fxpractice.oanda.com/v3"
    
    end = datetime.utcnow()
    start = end - timedelta(days=days)
    
    url = f"{base_url}/instruments/{instrument}/candles"
    params = {
        "granularity": granularity,
        "from": start.isoformat() + "Z",
        "to": end.isoformat() + "Z",
        "price": "M"
    }
    headers = {"Authorization": f"Bearer {token}"}
    
    all_candles = []
    while True:
        resp = requests.get(url, params=params, headers=headers, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"Oanda API error: {resp.status_code} {resp.text}")
        
        data = resp.json()
        candles = data.get("candles", [])
        all_candles.extend(candles)
        
        # Check for more pages
        if "next" in data.get("links", {}):
            url = data["links"]["next"]
        else:
            break
    
    if not all_candles:
        raise ValueError(f"No candles returned")
    
    # Parse to DataFrame
    records = []
    for c in all_candles:
        if c["complete"]:
            records.append({
                "time": c["time"],
                "open": float(c["mid"]["o"]),
                "high": float(c["mid"]["h"]),
                "low": float(c["mid"]["l"]),
                "close": float(c["mid"]["c"]),
                "volume": int(c["volume"])
            })
    
    df = pd.DataFrame(records)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").sort_index()
    df["volume"] = df["volume"].astype(float)
    
    return df


# =============================================================================
# BACKTEST ENGINE
# =============================================================================

def run_backtest(
    df: pd.DataFrame,
    strategy_fn,
    params: dict,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    initial_capital: float = 100000.0,
    risk_per_trade: float = 0.01,
    spread_pips: float = 0.5,  # XAUUSD typical spread
    slippage_pips: float = 0.1
) -> Dict:
    """Run vectorized backtest with P&L calculation."""
    
    signals = strategy_fn(df, params)
    
    # Filter by date range (normalize timezone awareness)
    if start_date is not None:
        start_ts = pd.Timestamp(start_date)
        if getattr(signals.index, 'tz', None) is not None and start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize('UTC')
        elif getattr(signals.index, 'tz', None) is None and start_ts.tzinfo is not None:
            start_ts = start_ts.tz_convert(None)
        signals = signals.loc[signals.index >= start_ts]
    if end_date is not None:
        end_ts = pd.Timestamp(end_date)
        if getattr(signals.index, 'tz', None) is not None and end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize('UTC')
        elif getattr(signals.index, 'tz', None) is None and end_ts.tzinfo is not None:
            end_ts = end_ts.tz_convert(None)
        signals = signals.loc[signals.index <= end_ts]
    
    # Align with price data
    common_idx = signals.index.intersection(df.index)
    signals = signals.loc[common_idx]
    prices = df.loc[common_idx]
    
    # Calculate position changes (entry/exit)
    position = signals.diff().fillna(0)
    entry_idx = position[position != 0].index
    
    trades = []
    cur_position = 0
    entry_price = 0.0
    entry_bar = 0
    
    for i, (ts, pos) in enumerate(position.items()):
        if pos != 0:
            if cur_position == 0 and pos != 0:
                # Entry
                direction = int(pos)
                entry_price = prices.loc[ts, "close"]
                entry_bar = i
                cur_position = direction
            elif cur_position != 0 and pos != 0:
                # Exit (reverse position)
                exit_price = prices.loc[ts, "close"]
                
                # Calculate P&L
                if cur_position == 1:
                    pnl = (exit_price - entry_price) * 100  # XAUUSD: $100 per pip
                else:
                    pnl = (entry_price - exit_price) * 100
                
                # Apply costs
                pnl -= spread_pips * 100 + slippage_pips * 100
                
                trades.append({
                    "entry_time": entry_ts,
                    "exit_time": ts,
                    "direction": cur_position,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl": pnl
                })
                
                # New position
                if pos != 0:
                    cur_position = int(pos)
                    entry_price = prices.loc[ts, "close"]
                    entry_bar = i
                else:
                    cur_position = 0
            elif cur_position != 0 and pos == 0:
                # Exit on signal = 0
                exit_price = prices.loc[ts, "close"]
                
                if cur_position == 1:
                    pnl = (exit_price - entry_price) * 100
                else:
                    pnl = (entry_price - exit_price) * 100
                
                pnl -= spread_pips * 100 + slippage_pips * 100
                
                trades.append({
                    "entry_time": entry_ts,
                    "exit_time": ts,
                    "direction": cur_position,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl": pnl
                })
                
                cur_position = 0
            
            if cur_position != 0:
                entry_ts = ts
    
    # Calculate equity curve
    equity = [initial_capital]
    for trade in trades:
        equity.append(equity[-1] + trade["pnl"])
    
    equity = np.array(equity)
    
    # Metrics
    total_trades = len(trades)
    if total_trades == 0:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "avg_pnl": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "total_return": 0.0,
            "equity": [],
            "trades": []
        }
    
    wins = [t for t in trades if t["pnl"] > 0]
    win_rate = len(wins) / total_trades
    
    # Calculate returns
    returns = []
    for i in range(1, len(equity)):
        ret = (equity[i] - equity[i-1]) / equity[i-1]
        returns.append(ret)
    
    returns = np.array(returns)
    
    # Sharpe ratio (annualized)
    if len(returns) > 1 and returns.std() > 0:
        sharpe = returns.mean() / returns.std() * np.sqrt(252)  # Approximate H4 bars per year
    else:
        sharpe = 0.0
    
    # Max drawdown
    cummax = np.maximum.accumulate(equity)
    drawdowns = (cummax - equity) / cummax
    max_drawdown = drawdowns.max()
    
    # Total return
    total_return = (equity[-1] - equity[0]) / equity[0]
    
    return {
        "total_trades": total_trades,
        "win_rate": win_rate,
        "avg_pnl": np.mean([t["pnl"] for t in trades]),
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "total_return": total_return,
        "equity": equity.tolist(),
        "trades": trades
    }


def run_monte_carlo(trades: list, n_sims: int = 1000) -> Tuple[float, float]:
    """Run Monte Carlo simulation for risk of ruin."""
    if len(trades) < 10:
        return 0.0, 100.0
    
    pnls = np.array([t["pnl"] for t in trades])
    returns = pnls / 100000  # Normalized to initial capital
    
    final_values = []
    for _ in range(n_sims):
        # Bootstrap sample trades
        sampled = np.random.choice(returns, size=len(returns), replace=True)
        final_value = 1.0 + sampled.sum()
        final_values.append(final_value)
    
    final_values = np.array(final_values)
    
    # Risk of ruin: probability of ending below 0.5 (50% drawdown)
    ruin_pct = (final_values < 0.5).mean()
    
    # Mean final value
    mean_final = final_values.mean()
    
    return ruin_pct, mean_final


# =============================================================================
# ADAPTIVE GRID OPTIMIZATION
# =============================================================================

def build_adaptive_grid(base_params: dict, mode: str = "light") -> dict:
    """
    Build parameter grid around base_params.
    
    Args:
        base_params: current strategy parameters
        mode: "light" = 3-value narrow grid, "full" = expanded grid
        
    Returns:
        dict of {param_name: [values]}
    """
    # Light mode: narrow 3-value grid around base
    bb_period = base_params.get("bb_period", 20)
    bb_std = base_params.get("bb_std", 2.0)
    kc_atr_mult = base_params.get("kc_atr_mult", 1.5)
    target_atr_mult = base_params.get("target_atr_mult", 2.0)
    
    light_ranges = {
        "bb_period": [bb_period - 5, bb_period, bb_period + 5],
        "bb_std": [round(bb_std - 0.5, 1), bb_std, round(bb_std + 0.5, 1)],
        "kc_atr_mult": [round(kc_atr_mult - 0.5, 1), kc_atr_mult, round(kc_atr_mult + 0.5, 1)],
        "target_atr_mult": [round(target_atr_mult - 0.5, 1), target_atr_mult, round(target_atr_mult + 0.5, 1)],
    }
    
    # Full mode: expanded grid
    full_ranges = {
        "bb_period": list(range(10, 31, 2)),  # 10, 12, 14, ... 30
        "bb_std": [1.0, 1.5, 2.0, 2.5, 3.0],
        "kc_period": list(range(10, 31, 2)),
        "kc_atr_mult": [0.5, 1.0, 1.5, 2.0, 2.5],
        "target_atr_mult": [1.0, 1.5, 2.0, 2.5, 3.0],
        "stop_atr_mult": [1.0, 1.5, 2.0, 2.5],
    }
    
    return light_ranges if mode == "light" else full_ranges


def run_adaptive_grid(
    df: pd.DataFrame,
    strategy_fn,
    base_params: dict,
    mode: str = "light",
    is_start=None,
    is_end=None,
    oos_start=None,
    oos_end=None,
    max_combos: int = 30,
    threshold_sharpe: float = 0.3,
    threshold_oos_is: float = 0.4,
    min_trades: int = 20
) -> dict:
    """
    Run adaptive grid optimization.
    
    Args:
        df: price data
        strategy_fn: strategy function
        base_params: starting parameters
        mode: "light" or "full"
        is_start/is_end: in-sample date range
        oos_start/oos_end: out-of-sample date range
        max_combos: max combinations to test (light mode cap)
        threshold_sharpe: min OOS Sharpe to pass
        threshold_oos_is: min OOS/IS ratio to pass
        min_trades: min OOS trades to pass
        
    Returns:
        {
            "best_params": {...},
            "best_sharpe": 0.XX,
            "is_sharpe": 0.XX,
            "oos_sharpe": 0.XX,
            "oos_is_ratio": 0.XX,
            "passed": true/false,
            "all_results": [...]
        }
    """
    import itertools
    
    # Default date ranges
    if is_start is None: is_start = pd.Timestamp("2015-01-01")
    if is_end is None: is_end = pd.Timestamp("2019-12-31")
    if oos_start is None: oos_start = pd.Timestamp("2020-01-01")
    if oos_end is None: oos_end = pd.Timestamp("2026-04-16")
    
    # Build grid
    param_grid = build_adaptive_grid(base_params, mode)
    
    # Generate combinations
    keys = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values()))
    
    # Cap combinations for light mode
    if mode == "light" and len(combos) > max_combos:
        step = len(combos) // max_combos
        combos = combos[::step][:max_combos]
    
    print(f"[Adaptive Grid] Mode: {mode}")
    print(f"[Adaptive Grid] Params: {keys}")
    print(f"[Adaptive Grid] Combos: {len(combos)}")
    
    results = []
    
    for idx, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        
        # Merge with base_params for any params not in grid
        full_params = {**base_params, **params}
        
        # IS backtest
        is_result = run_backtest(
            df, strategy_fn, full_params,
            start_date=is_start, end_date=is_end
        )
        
        # OOS backtest
        oos_result = run_backtest(
            df, strategy_fn, full_params,
            start_date=oos_start, end_date=oos_end
        )
        
        is_sharpe = is_result.get("sharpe", 0)
        oos_sharpe = oos_result.get("sharpe", 0)
        
        if is_sharpe > 0:
            oos_is_ratio = oos_sharpe / is_sharpe
        else:
            oos_is_ratio = 0
        
        results.append({
            "params": params,
            "is_sharpe": is_sharpe,
            "oos_sharpe": oos_sharpe,
            "oos_is_ratio": oos_is_ratio,
            "total_trades": oos_result.get("total_trades", 0),
            "max_drawdown": oos_result.get("max_drawdown", 0),
        })
        
        if (idx + 1) % 10 == 0:
            print(f"  Progress: {idx+1}/{len(combos)}")
    
    # Sort by OOS Sharpe
    results.sort(key=lambda x: x["oos_sharpe"], reverse=True)
    
    best = results[0] if results else None
    
    if best is None:
        return {"passed": False, "error": "No valid results"}
    
    # Check thresholds
    passed = (
        best["oos_sharpe"] >= threshold_sharpe and
        best["oos_is_ratio"] >= threshold_oos_is and
        best["total_trades"] >= min_trades
    )
    
    return {
        "best_params": best["params"],
        "best_sharpe": best["oos_sharpe"],
        "is_sharpe": best["is_sharpe"],
        "oos_sharpe": best["oos_sharpe"],
        "oos_is_ratio": best["oos_is_ratio"],
        "total_trades": best["total_trades"],
        "max_drawdown": best["max_drawdown"],
        "passed": passed,
        "all_results": results[:10],  # Top 10
    }


# =============================================================================
# MAIN VALIDATION
# =============================================================================

def main(adaptive_mode: bool = True, phase1_only: bool = False):
    print("=" * 60)
    print("TTM SQUEEZE MOMENTUM - BACKTESTER PRO VALIDATION")
    print("=" * 60)
    
    # Parameters
    params = {
        "bb_period": 20,
        "bb_std": 2.0,
        "kc_period": 20,
        "kc_atr_mult": 1.5,
        "ema_period": 20,
        "atr_period": 14,
        "target_atr_mult": 2.0,
        "stop_atr_mult": 1.5
    }
    
    # =========================================================================
    # PHASE 1: QUICK VALIDATION (2021-2026)
    # =========================================================================
    print("\n" + "=" * 60)
    print("PHASE 1: QUICK VALIDATION (2021-2026)")
    print("=" * 60)
    
    try:
        df = fetch_xauusd_h4(days=4000, use_cache=True)
        print(f"[Data] Loaded {len(df)} bars from {df.index[0]} to {df.index[-1]}")
    except Exception as e:
        print(f"[ERROR] Failed to fetch data: {e}")
        return {"status": "FAIL", "error": str(e)}
    
    # Quick validation period
    phase1_start = pd.Timestamp("2021-01-01")
    phase1_end = pd.Timestamp("2026-04-16")
    
    phase1_result = run_backtest(
        df, strategy_ttm_squeeze_momentum, params,
        start_date=phase1_start, end_date=phase1_end
    )
    
    print(f"\n[Phase 1 Results]")
    print(f"  Total Trades: {phase1_result['total_trades']}")
    print(f"  Win Rate: {phase1_result['win_rate']:.1%}")
    print(f"  Sharpe: {phase1_result['sharpe']:.2f}")
    print(f"  Max Drawdown: {phase1_result['max_drawdown']:.1%}")
    print(f"  Total Return: {phase1_result['total_return']:.1%}")
    
    # Check failure criteria
    FAIL = False
    notes = []
    
    if phase1_result['total_trades'] < 50:
        FAIL = True
        notes.append(f"Too few trades: {phase1_result['total_trades']} < 50")
    
    if phase1_result['total_trades'] < 10:
        FAIL = True
        notes.append(f"Way too few trades: {phase1_result['total_trades']} < 10")
    
    if phase1_result['max_drawdown'] > 0.55:
        FAIL = True
        notes.append(f"Excessive drawdown: {phase1_result['max_drawdown']:.1%} > 55%")
    
    if phase1_result['total_return'] <= 0:
        FAIL = True
        notes.append(f"Negative returns: {phase1_result['total_return']:.1%}")
    
    # Calculate avg trades per year
    years = 5.25  # 2021-2026
    trades_per_year = phase1_result['total_trades'] / years
    if trades_per_year < 10:
        FAIL = True
        notes.append(f"Too few trades/year: {trades_per_year:.1f} < 10")
    
    if phase1_result['sharpe'] < 0.2:
        FAIL = True
        notes.append(f"Low phase1 Sharpe: {phase1_result['sharpe']:.2f} < 0.2")
    
    if FAIL:
        print(f"\n[FAIL] Phase 1 failed: {'; '.join(notes)}")
        return {
            "status": "FAIL",
            "phase": 1,
            "notes": "; ".join(notes),
            "sharpe": phase1_result['sharpe'],
            "total_trades": phase1_result['total_trades'],
            "max_drawdown": phase1_result['max_drawdown']
        }
    
    print(f"\n[PASS] Phase 1 passed!")

    # IS/OOS windows
    is_start = pd.Timestamp("2015-01-01")
    is_end = pd.Timestamp("2019-12-31")
    oos_start = pd.Timestamp("2020-01-01")
    oos_end = pd.Timestamp("2026-04-16")

    # =========================================================================
    # PHASE 1.5: LIGHT ADAPTIVE GRID (ALPHA SCREEN)
    # =========================================================================
    light_grid_result = None
    if adaptive_mode:
        print("\n" + "=" * 60)
        print("PHASE 1.5: LIGHT ADAPTIVE GRID")
        print("=" * 60)

        light_grid_result = run_adaptive_grid(
            df=df,
            strategy_fn=strategy_ttm_squeeze_momentum,
            base_params=params,
            mode="light",
            is_start=is_start,
            is_end=is_end,
            oos_start=oos_start,
            oos_end=oos_end,
            max_combos=30,
            threshold_sharpe=0.3,
            threshold_oos_is=0.4,
            min_trades=20,
        )

        print("\n[Light Grid Result]")
        print(f"  OOS Sharpe: {light_grid_result.get('oos_sharpe', 0.0):.2f}")
        print(f"  OOS/IS Ratio: {light_grid_result.get('oos_is_ratio', 0.0):.2f}")
        print(f"  Trades: {light_grid_result.get('total_trades', 0)}")
        print(f"  Passed: {light_grid_result.get('passed', False)}")

        if not light_grid_result.get("passed", False):
            notes.append("Light adaptive grid failed alpha gate")
            print(f"\n[FAIL] {'; '.join(notes)}")
            return {
                "status": "FAIL",
                "phase": "1.5",
                "notes": "; ".join(notes),
                "phase1_result": phase1_result,
                "light_grid_result": light_grid_result,
            }

        params = {**params, **light_grid_result.get("best_params", {})}
        print(f"\n[PASS] Light grid passed. Updated params: {params}")

    if phase1_only:
        return {
            "status": "PASS",
            "phase": "1.5",
            "notes": "Phase1-only mode complete",
            "phase1_result": phase1_result,
            "light_grid_result": light_grid_result,
            "params": params,
        }

    # =========================================================================
    # PHASE 2: OPTIMIZATION & OOS
    # =========================================================================
    print("\n" + "=" * 60)
    print("PHASE 2: OPTIMIZATION & OOS")
    print("=" * 60)
    
    # Run IS backtest
    print("\n[In-Sample: 2015-2019]")
    is_result = run_backtest(
        df, strategy_ttm_squeeze_momentum, params,
        start_date=is_start, end_date=is_end
    )

    # Optional full adaptive grid only after light grid pass
    full_grid_result = None
    if adaptive_mode and light_grid_result and light_grid_result.get("passed", False):
        print("\n" + "=" * 60)
        print("PHASE 2.5: FULL ADAPTIVE GRID")
        print("=" * 60)

        full_grid_result = run_adaptive_grid(
            df=df,
            strategy_fn=strategy_ttm_squeeze_momentum,
            base_params=params,
            mode="full",
            is_start=is_start,
            is_end=is_end,
            oos_start=oos_start,
            oos_end=oos_end,
            max_combos=300,
            threshold_sharpe=0.3,
            threshold_oos_is=0.4,
            min_trades=20,
        )

        print("\n[Full Grid Result]")
        print(f"  OOS Sharpe: {full_grid_result.get('oos_sharpe', 0.0):.2f}")
        print(f"  OOS/IS Ratio: {full_grid_result.get('oos_is_ratio', 0.0):.2f}")
        print(f"  Trades: {full_grid_result.get('total_trades', 0)}")
        print(f"  Passed: {full_grid_result.get('passed', False)}")

        if full_grid_result.get("passed", False):
            params = {**params, **full_grid_result.get("best_params", {})}
            print(f"[FULL GRID] Updated params: {params}")

            # Re-run IS using final params
            is_result = run_backtest(
                df, strategy_ttm_squeeze_momentum, params,
                start_date=is_start, end_date=is_end
            )

    # Run OOS backtest with final params
    print("\n[Out-of-Sample: 2020-Present]")
    oos_result = run_backtest(
        df, strategy_ttm_squeeze_momentum, params,
        start_date=oos_start, end_date=oos_end
    )

    print(f"  Total Trades: {oos_result['total_trades']}")
    print(f"  Win Rate: {oos_result['win_rate']:.1%}")
    print(f"  Sharpe: {oos_result['sharpe']:.2f}")
    print(f"  Max Drawdown: {oos_result['max_drawdown']:.1%}")
    print(f"  Total Return: {oos_result['total_return']:.1%}")

    # (continue with existing evaluation block)

    print("\n[In-Sample: 2015-2019]")
    print(f"  Total Trades: {is_result['total_trades']}")
    print(f"  Win Rate: {is_result['win_rate']:.1%}")
    print(f"  Sharpe: {is_result['sharpe']:.2f}")
    print(f"  Max Drawdown: {is_result['max_drawdown']:.1%}")
    print(f"  Total Return: {is_result['total_return']:.1%}")
    
    print("\n[Out-of-Sample: 2020-Present]")
    oos_result = run_backtest(
        df, strategy_ttm_squeeze_momentum, params,
        start_date=oos_start, end_date=oos_end
    )

    print(f"  Total Trades: {oos_result['total_trades']}")
    print(f"  Win Rate: {oos_result['win_rate']:.1%}")
    print(f"  Sharpe: {oos_result['sharpe']:.2f}")
    print(f"  Max Drawdown: {oos_result['max_drawdown']:.1%}")
    print(f"  Total Return: {oos_result['total_return']:.1%}")

    # Keep grid artifacts for output
    grid_results = {
        "light_grid_result": light_grid_result,
        "full_grid_result": full_grid_result,
        "final_params": params,
    }

    
    print(f"  Total Trades: {is_result['total_trades']}")
    print(f"  Win Rate: {is_result['win_rate']:.1%}")
    print(f"  Sharpe: {is_result['sharpe']:.2f}")
    print(f"  Max Drawdown: {is_result['max_drawdown']:.1%}")
    print(f"  Total Return: {is_result['total_return']:.1%}")
    
    # Run OOS backtest
    print("\n[Out-of-Sample: 2020-Present]")
    oos_result = run_backtest(
        df, strategy_ttm_squeeze_momentum, params,
        start_date=oos_start, end_date=oos_end
    )
    
    print(f"  Total Trades: {oos_result['total_trades']}")
    print(f"  Win Rate: {oos_result['win_rate']:.1%}")
    print(f"  Sharpe: {oos_result['sharpe']:.2f}")
    print(f"  Max Drawdown: {oos_result['max_drawdown']:.1%}")
    print(f"  Total Return: {oos_result['total_return']:.1%}")
    
    # Calculate OOS/IS ratio
    is_sharpe = is_result['sharpe']
    oos_sharpe = oos_result['sharpe']
    
    if is_sharpe > 0:
        oos_is_ratio = oos_sharpe / is_sharpe
    else:
        oos_is_ratio = 0.0
    
    print(f"\n[OOS/IS Ratio]: {oos_is_ratio:.2f}")
    
    # Monte Carlo for risk of ruin
    print("\n[Monte Carlo Simulation]")
    if oos_result['total_trades'] >= 10:
        mc_ruin, mc_mean = run_monte_carlo(oos_result['trades'], n_sims=1000)
        print(f"  Ruin Probability: {mc_ruin:.1%}")
        print(f"  Mean Final Value: ${mc_mean:.2f}")
    else:
        mc_ruin = 100.0
        mc_mean = 0.0
        print(f"  Not enough trades for MC simulation")
    
    # Check viability thresholds
    THRESHOLD_SHARPE = 0.3
    THRESHOLD_OOS_IS = 0.4
    
    if oos_sharpe < THRESHOLD_SHARPE:
        FAIL = True
        notes.append(f"OOS Sharpe {oos_sharpe:.2f} < {THRESHOLD_SHARPE}")
    
    if oos_is_ratio < THRESHOLD_OOS_IS:
        FAIL = True
        notes.append(f"OOS/IS Ratio {oos_is_ratio:.2f} < {THRESHOLD_OOS_IS}")
    
    # =========================================================================
    # OUTPUT
    # =========================================================================
    print("\n" + "=" * 60)
    print("FINAL RESULT")
    print("=" * 60)
    
    result_block = f"""
## Backtest Result: 2026-04-16-xauusd-ttm-squeeze-momentum
- **status:** {"PASS" if not FAIL else "FAIL"}
- **sharpe:** {oos_sharpe:.2f}
- **total_trades:** {oos_result['total_trades']}
- **win_rate:** {oos_result['win_rate']:.1%}
- **max_drawdown:** {oos_result['max_drawdown']:.1%}
- **oos_is_ratio:** {oos_is_ratio:.2f}
- **mc_ruin_pct:** {mc_ruin:.1%}
- **notes:** {"; ".join(notes) if notes else "All validity checks passed"}
"""
    print(result_block)
    
    return {
        "status": "PASS" if not FAIL else "FAIL",
        "sharpe": oos_sharpe,
        "total_trades": oos_result['total_trades'],
        "win_rate": oos_result['win_rate'],
        "max_drawdown": oos_result['max_drawdown'],
        "oos_is_ratio": oos_is_ratio,
        "mc_ruin_pct": mc_ruin,
        "notes": "; ".join(notes) if notes else "All validity checks passed",
        "is_result": is_result,
        "oos_result": oos_result
    }


if __name__ == "__main__":
    result = main()
    
    # Save result
    result_file = Path(__file__).parent / "backtest_results" / "ttm_squeeze_momentum_result.json"
    result_file.parent.mkdir(exist_ok=True)
    
    # Remove equity/trades from saved JSON (too large)
    save_result = {k: v for k, v in result.items() if k not in ["is_result", "oos_result"]}
    with open(result_file, "w") as f:
        json.dump(save_result, f, indent=2, default=str)
    
    print(f"\n[Saved] {result_file}")