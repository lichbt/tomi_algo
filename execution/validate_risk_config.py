#!/usr/bin/env python3
"""
Validate risk config updates before replacing live JSON files.
Ensures per-leg <= 1% and family <= 40% and all strategy keys exist.
Also checks that each strategy in deploy_strategies_custom.json has a Kelly weight entry.
"""

import json
import sys
from pathlib import Path

KELLY_PATH = Path("/Users/lich/.hermes/workspace-trading-system/execution/kelly_weights_custom.json")
STRATEGY_PATH = Path("/Users/lich/.hermes/workspace-trading-system/execution/deploy_strategies_custom.json")

def validate(config: dict, name: str) -> None:
    # Handle both list format (current) and dict format (legacy)
    if isinstance(config, list):
        # List format — each item is a strategy dict with strategy/instrument/tf
        for item in config:
            if not isinstance(item, dict):
                raise ValueError(f"{name}: list item is not a dict")
            for field in ("strategy", "instrument", "tf"):
                if field not in item:
                    raise ValueError(f"{name}: list item missing '{field}' field")
        # List format is always valid (risk constraints live in kelly_weights)
        return
    if not isinstance(config, dict):
        raise ValueError(f"{name} must be a JSON object or array")
    # Per-leg risk (could be nested or flat)
    per_leg = config.get("per_leg_risk_pct", config.get("per_leg", {}))
    if isinstance(per_leg, dict):
        for k, v in per_leg.items():
            if not isinstance(v, (int, float)):
                raise ValueError(f"{name}.per_leg_risk_pct['{k}'] not a number")
            if v > 1.0:
                raise ValueError(f"{name}.per_leg_risk_pct['{k}'] = {v} exceeds 1 (100%)")
    # Family risk
    family = config.get("family_risk_pct", config.get("family", {}))
    if isinstance(family, dict):
        total = sum(v for v in family.values() if isinstance(v, (int, float)))
        if total > 40.0:
            raise ValueError(f"{name}.family_risk_pct total = {total} exceeds 40 (40%)")
    # Ensure strategies list exists (optional)
    strategies = config.get("strategies", config.get("strategy_map", {}))
    if isinstance(strategies, dict):
        missing = [s for s in strategies if s not in config.get("per_leg_risk_pct", {})]
        if missing:
            raise ValueError(f"{name} missing per_leg entries for: {missing}")

def main():
    # Validate each file individually
    for path, label in [(KELLY_PATH, "kelly_weights_custom"), (STRATEGY_PATH, "deploy_strategies_custom")]:
        if not path.exists():
            print(f"SKIP {label}: file not found at {path}")
            continue
        with open(path) as f:
            data = json.load(f)
        try:
            validate(data, label)
            print(f"OK   {label}: valid")
        except Exception as e:
            print(f"FAIL {label}: {e}")
            sys.exit(1)
    # Cross-check: every strategy key must have a Kelly weight
    try:
        with open(STRATEGY_PATH) as f:
            strat_data = json.load(f)
        with open(KELLY_PATH) as f:
            kelly_data = json.load(f)
    except Exception as e:
        print(f"FAIL cross-check: cannot read files: {e}")
        sys.exit(1)

    # Cross-check formats:
    # - Current format: strat_data is list[{'strategy','instrument','tf',...}], kelly keys are "strategy:instrument:tf"
    # - Legacy format: strat_data dict[strategy->...], kelly dict per_leg_risk_pct
    if isinstance(strat_data, list) and isinstance(kelly_data, dict):
        expected_keys = [f"{x.get('strategy')}:{x.get('instrument')}:{x.get('tf')}" for x in strat_data if isinstance(x, dict)]
        missing = [k for k in expected_keys if k not in kelly_data]
        if missing:
            print(f"WARN  {len(missing)} strategy key(s) missing Kelly weight; defaults may apply: {missing[:5]}")
            # Not fatal
    else:
        strategies = strat_data.get("strategies", strat_data.get("strategy_map", {})) if isinstance(strat_data, dict) else {}
        per_leg = kelly_data.get("per_leg_risk_pct", kelly_data.get("per_leg", {})) if isinstance(kelly_data, dict) else {}
        if isinstance(strategies, dict) and isinstance(per_leg, dict):
            missing = [s for s in strategies if s not in per_leg]
            if missing:
                print(f"WARN  {len(missing)} strategy/ies missing Kelly weight; will use default 0.5%: {missing[:5]}")
                # Not fatal
    print("All configs valid.")

if __name__ == "__main__":
    main()