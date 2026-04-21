"""Shared Risk Model — 1% per trade + Kelly criterion.

Used by: Backtester, Executioner, Allocator.

Formula:
    Kelly fraction = (p * b - q) / b
        p = win rate, b = payoff ratio, q = 1 - p
    final_risk = min(0.01, Kelly_fraction * 0.5)  # half-Kelly capped at 1%
    units = (account_value * final_risk) / (atr * stop_mult)

Min lots (OANDA practice):
    BTC: 0.001, ETH: 0.01, XAU: 0.1
    NAS100/SPX500: 0.01, Forex: 1000, Commodities: 1
"""
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, Optional
import numpy as np
import pandas as pd

# ── Constants ──
DEFAULT_RISK_PCT = 0.01  # 1% base risk per trade
KELLY_FRACTION = 0.5     # half-Kelly
MAX_RISK_PCT = 0.01      # cap at 1%
MIN_RISK_PCT = 0.0008    # floor at 0.08%
STOP_MULT = 2.5          # ATR trailing stop multiplier
MIN_LOTS: Dict[str, float] = {
    'BTC_USD': 0.001, 'ETH_USD': 0.01, 'XAU_USD': 0.1,
    'NAS100_USD': 0.01, 'SPX500_USD': 0.01,
    'EUR_USD': 1000, 'GBP_USD': 1000, 'EUR_GBP': 1000,
    'EUR_JPY': 1000, 'GBP_JPY': 1000, 'AUD_USD': 1000,
    'NZD_USD': 1000, 'USD_CAD': 1000, 'USD_CHF': 1000,
    'USD_TRY': 1000, 'AUD_JPY': 1000,
    'BCO_USD': 1, 'XAG_USD': 1, 'NATGAS_USD': 1,
    'CORN_USD': 1, 'WHEAT_USD': 1, 'SUGAR_USD': 1, 'SOYBN_USD': 1,
}

# Spread costs (proportional, round-trip)
SPREAD_PCT: Dict[str, float] = {
    'EUR_USD': 0.0002, 'GBP_USD': 0.0003, 'EUR_GBP': 0.0003,
    'EUR_JPY': 0.0004, 'GBP_JPY': 0.0005, 'AUD_USD': 0.0003,
    'USD_CHF': 0.0003, 'NATGAS_USD': 0.0015, 'BTC_USD': 0.0010,
    'ETH_USD': 0.0012, 'XAU_USD': 0.0005, 'AUD_JPY': 0.0004,
    'NZD_USD': 0.0003, 'USD_CAD': 0.0003, 'USD_TRY': 0.0008,
    'XAG_USD': 0.0008, 'BCO_USD': 0.0012, 'NAS100_USD': 0.0004,
    'SPX500_USD': 0.0004, 'COR_USD': 0.0010,
}


@dataclass
class KellyWeights:
    """Per-instrument Kelly weights derived from trade history."""
    weights: Dict[str, float] = field(default_factory=dict)

    def get(self, inst: str, default: float = 0.005) -> float:
        """Get risk % for instrument (clamped to [MIN, MAX])."""
        w = self.weights.get(inst, default)
        return max(MIN_RISK_PCT, min(MAX_RISK_PCT, w))

    def update_from_history(self, trades_data: list, inst: str):
        """Derive Kelly weight from trade history.
        trades_data: list of dicts with 'pnl' and 'cost' keys.
        """
        if len(trades_data) < 20:
            return  # Not enough data
        pnls = [t['pnl'] - t.get('cost', 0) for t in trades_data if t['pnl'] is not None]
        w = [p for p in pnls if p > 0]
        l = [p for p in pnls if p < 0]
        if not w or not l:
            return
        p_rate = len(w) / len(pnls)
        b_ratio = abs(sum(w) / len(w)) / (abs(sum(l) / len(l)) + 1e-9)
        kelly = (p_rate * b_ratio - (1 - p_rate)) / (b_ratio + 1e-9)
        final_risk = min(MAX_RISK_PCT, KELLY_FRACTION * max(0.0008, kelly))
        self.weights[inst] = max(MIN_RISK_PCT, final_risk)

    def save(self, path: str = 'backtest_results/kelly_weights.json'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.weights, f, indent=2)

    @classmethod
    def load(cls, path: str = 'backtest_results/kelly_weights.json') -> 'KellyWeights':
        if os.path.exists(path):
            with open(path) as f:
                return cls(weights=json.load(f))
        return cls()


def calc_kelly_risk(win_rate: float, payoff_ratio: float) -> float:
    """Calculate Kelly-based risk percentage.
    Kelly = (p*b - q) / b, then half-Kelly capped at 1%.
    """
    p = win_rate; b = payoff_ratio; q = 1 - p
    if b < 0.001:
        return MIN_RISK_PCT
    kelly = (p * b - q) / b
    return max(MIN_RISK_PCT, min(MAX_RISK_PCT, KELLY_FRACTION * kelly))


def calc_units(account_value: float, risk_pct: float, atr: float,
               instrument: str, stop_mult: float = STOP_MULT) -> float:
    """Calculate position units with proper min lot rounding."""
    if atr <= 0 or stop_mult <= 0:
        return 0.0
    stop_distance = atr * stop_mult
    risk_amount = account_value * risk_pct
    units_raw = risk_amount / stop_distance
    ml = MIN_LOTS.get(instrument, 1)
    if ml >= 1:
        units = float(int(max(0, units_raw // ml))) * float(int(ml))
    elif ml == 0.001:
        units = max(0.0, int(units_raw * 1000) / 1000.0)
    elif ml == 0.01:
        units = max(0.0, int(units_raw * 100) / 100.0)
    elif ml == 0.1:
        units = max(0.0, int(units_raw * 10) / 10.0)
    else:
        units = max(0.0, int(units_raw // ml) * ml)
    return units


def entry_cost(instrument: str, units: float, price: float) -> float:
    """Estimate round-trip spread cost."""
    spread = SPREAD_PCT.get(instrument, 0.001)
    return abs(units) * price * spread * 2  # entry + exit


def is_entry_feasible(account: float, risk_pct: float, units: float,
                      price: float, instrument: str, max_cost_frac: float = 0.5) -> bool:
    """Check if entry cost < max_cost_frac × risked amount."""
    risk_amt = account * risk_pct
    cost = entry_cost(instrument, units, price)
    return cost < risk_amt * max_cost_frac
