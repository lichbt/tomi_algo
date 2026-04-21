#!/usr/bin/env python3
"""
Extract risk config from frozen backtest results for executor.
Reads frozen_fallback_full.json and generates risk_config.json with per-instrument params.
"""
import json
import os
import sys
from pathlib import Path
from datetime import datetime

BASE_DIR = Path("/Users/lich/.hermes/workspace-trading-system")
BACKTEST_FILE = BASE_DIR / "backtest_results" / "frozen_fallback_full.json"
OUTPUT_FILE = BASE_DIR / "execution" / "risk_config.json"


def generate_risk_config() -> dict:
    """Generate risk_config.json from frozen_fallback_full.json."""
    config = {
        "_metadata": {
            "source": "frozen_fallback_full",
            "generated_at": datetime.now().isoformat(),
        },
        "instruments": {},
        "defaults": {
            "atr_mult": 2.5,
            "risk_pct": 0.005,  # 0.5% per leg
            "atr_period": 14,
            "adx_period": 14,
            "adx_thresh": 20,
        }
    }
    
    if not BACKTEST_FILE.exists():
        print(f"Warning: {BACKTEST_FILE} not found, using defaults only")
        config["_metadata"]["warning"] = "backtest file not found"
        return config
    
    with open(BACKTEST_FILE) as f:
        bt = json.load(f)
    
    # Extract params from legs
    for leg in bt.get("legs", []):
        inst = leg.get("instrument")
        if not inst:
            continue
        
        # Use cumulative return to derive risk sizing
        cumret = leg.get("cumret", 0)
        sharpe = leg.get("sharpe", 0)
        max_dd = leg.get("max_dd", 0.2)
        
        # Risk: cap at 1% or derived from max_dd
        risk_pct = min(max(max_dd / 3, 0.005), 0.015)
        
        config["instruments"][inst] = {
            "atr_mult": 2.5,
            "atr_period": 14,
            "risk_pct": round(risk_pct, 4),
            "cumret": round(cumret, 4),
            "sharpe": round(sharpe, 4),
            "max_dd": round(max_dd, 4),
        }
    
    config["_metadata"]["instruments_extracted"] = len(config["instruments"])
    
    # Write output
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"Generated {OUTPUT_FILE}")
    print(f"  Instruments: {len(config['instruments'])}")
    print(f"  Defaults: {config['defaults']}")
    
    return config


if __name__ == "__main__":
    generate_risk_config()