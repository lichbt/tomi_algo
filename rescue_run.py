#!/usr/bin/env python3
"""Targeted rescue run for Phase2-rejected strategies with deeper search."""

import pandas as pd
import numpy as np
import glob
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runner_contract import run_backtest_pipeline, AdaptiveConfig

# The 4 candidates that passed Phase1 but failed Phase2
TARGETS = [
    ("macd_momentum", "BTC_USD", "H4"),
    ("rsi_mean_reversion", "EUR_USD", "H4"),
    ("volatility_expansion", "NAS100_USD", "H4"),
    ("macd_momentum", "EUR_USD", "H4"),
]

def get_parquet_path(instrument, timeframe):
    # Try standard path
    path = f"data/cache/{instrument}_{timeframe}.parquet"
    if os.path.exists(path):
        return path
    # Try alt path
    alt = f"/Users/lich/.hermes/workspace-trading-system/data/cache/{instrument}_{timeframe}.parquet"
    if os.path.exists(alt):
        return alt
    return None

def run_targeted():
    results = []
    for strat, inst, tf in TARGETS:
        print(f"Testing: {strat} {inst} {tf}")
        
        # Load data
        path = get_parquet_path(inst, tf)
        if not path:
            print(f"  ERROR: No data found for {inst}_{tf}")
            continue
            
        df = pd.read_parquet(path)
        print(f"  Loaded {len(df)} rows from {path}")
        
        # Run with deep Phase2 (full_grid_max=500)
        config = AdaptiveConfig()
        config.light_grid_max = 30
        config.full_grid_max = 500  # Deep search
        
        result = run_backtest_pipeline(strat, df, adaptive_config=config)
        
        print(f"  Status: {result.status}")
        if result.phase2:
            p2m = result.phase2.best_metrics
            print(f"  Phase2: oos_is={p2m.get('oos_is_ratio',0):.2f}, sharpe_oos={p2m.get('sharpe_oos',0):.2f}")
        print()
        
        results.append({
            "strategy": strat,
            "instrument": inst,
            "timeframe": tf,
            "status": result.status,
            "phase1": result.phase1.to_dict() if result.phase1 else None,
            "phase2": result.phase2.to_dict() if result.phase2 else None,
        })
    
    # Save results
    out_path = "backtest_results/rescue_run.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved to {out_path}")
    
    # Summary
    ok = [r for r in results if r["status"] == "OK"]
    print(f"\nRescue Summary: {len(ok)}/{len(results)} passed")
    for r in ok:
        print(f"  WIN: {r['strategy']} {r['instrument']} {r['timeframe']}")

if __name__ == "__main__":
    run_targeted()