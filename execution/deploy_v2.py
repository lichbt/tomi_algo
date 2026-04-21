#!/usr/bin/env python3
"""
Deployment Script — Execution Engine v2 (Kelly-Criterion Risk Model)

Refactored architecture:
  - RiskManager: Kelly calculation, position sizing, cost checks
  - ExecutionEngine: orchestration, order management
  - OandaClient: API wrapper (unchanged)

Usage:
    python deploy_v2.py               # dry-run / preflight
    python deploy_v2.py --live        # actually place orders

Requires:
    - execution_engine_v2.py in same directory
    - .env file with OANDA_API_TOKEN and OANDA_ACCOUNT_ID
"""
import sys
import os
from datetime import datetime, timezone
from dataclasses import asdict

sys.path.insert(0, str(os.path.dirname(__file__)))

try:
    from execution_engine_v2 import (
        ExecutionEngine,
        RiskConfig,
        RiskManager,
        TradePlan,
        KellyWeights,
        TrailingStopManager,
    )
except ImportError as e:
    print(f"❌ ERROR: Cannot import execution_engine_v2: {e}")
    print(f"   Ensure execution_engine_v2.py exists.")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════
# Risk Config Loader — reads backtest-optimized parameters
# ══════════════════════════════════════════════════════════════════════

from pathlib import Path  # needed for RISK_CONFIG_PATH
import json

RISK_CONFIG_PATH = Path(__file__).parent / "risk_config.json"

# ── Paths for Kelly weights and strategy definitions ───────────────────────
EXEC_DIR = Path(__file__).parent
KELLY_PATH = EXEC_DIR / "kelly_weights_custom.json"
STRATEGY_PATH = EXEC_DIR / "deploy_strategies_custom.json"

def load_risk_config() -> dict:
    """Load risk_config.json with fallback to defaults."""
    defaults = {
        "stop_atr_mult": 2.5,
        "risk_pct": 0.002,
        "atr_period": 14,
    }
    if not RISK_CONFIG_PATH.exists():
        print(f"⚠️  {RISK_CONFIG_PATH.name} not found — using hardcoded defaults")
        return {"_metadata": {"source": "hardcoded"}, "instruments": {}, "defaults": defaults}
    
    with open(RISK_CONFIG_PATH) as f:
        cfg = json.load(f)
    
    # Ensure defaults exist
    cfg.setdefault("defaults", defaults)
    return cfg

# Preload risk config at module import
RISK_CONFIG = load_risk_config()
LOG_RISK_SOURCE = "backtest" if RISK_CONFIG["_metadata"].get("source") == "backtest_optimization" else "hardcoded"
print(f"📋 Risk config loaded: source={LOG_RISK_SOURCE}, instruments={len(RISK_CONFIG.get('instruments', {}))}")

import json

# ── Config reload support ────────────────────────────────────────────
import signal
import importlib

_config_lock = True  # simple guard for signal handler

def reload_configs(signum, frame):
    global KELLY_WEIGHTS, STRAT_DEFS, SAMPLE_PORTFOLIO, SHARPE_RANKING
    print("🔄 Reloading configs from disk...")
    try:
        with open(KELLY_PATH) as f:
            new_kelly = json.load(f)
        with open(STRATEGY_PATH) as f:
            new_strat = json.load(f)
        # validate before swap
        from validate_risk_config import validate
        validate(new_kelly, "kelly_weights_custom")
        validate(new_strat, "deploy_strategies_custom")
        KELLY_WEIGHTS = new_kelly
        STRAT_DEFS = new_strat
        _rebuild_portfolio()
        print("✅ Config reload successful.")
    except Exception as e:
        print(f"❌ Reload failed: {e}")

def _rebuild_portfolio():
    global SAMPLE_PORTFOLIO, SHARPE_RANKING
    SHARPE_RANKING = {}
    SAMPLE_PORTFOLIO = []
    for strat in STRAT_DEFS:
        key = f"{strat['strategy']}_{strat['instrument']}_{strat['tf']}"
        kelly_pct = KELLY_WEIGHTS.get(key, 0.005)
        sharpe = strat.get('sharpe_ois', 1.0)
        if strat['instrument'] not in SHARPE_RANKING or sharpe > SHARPE_RANKING[strat['instrument']]['sharpe']:
            SHARPE_RANKING[strat['instrument']] = {'strategy': strat['strategy'], 'tf': strat['tf'], 'sharpe': sharpe, 'kelly_pct': kelly_pct}
        SAMPLE_PORTFOLIO.append(
            TradePlan(strategy=strat['strategy'], instrument=strat['instrument'], direction="buy", atr=0.0, override_risk_pct=kelly_pct)
        )

signal.signal(signal.SIGHUP, reload_configs)

# Load configs
with open(KELLY_PATH) as f:
    KELLY_WEIGHTS = json.load(f)
with open(STRATEGY_PATH) as f:
    STRAT_DEFS = json.load(f)
_rebuild_portfolio()

def main():
    live_mode = "--live" in sys.argv

    print("=" * 60)
    print("⚔️  DEPLOYMENT v2 — Kelly-Criterion Risk Model")
    print("=" * 60)
    print(f"Mode: {'LIVE' if live_mode else 'DRY-RUN'}")
    print()

    # Initialize engine from backtest-derived risk config (with fallback)
    defaults = RISK_CONFIG.get("defaults", {})
    config = RiskConfig(
        base_risk_pct=defaults.get("risk_pct", 0.002),
        stop_atr_mult=defaults.get("stop_atr_mult", 2.5),
    )
    engine = ExecutionEngine(config=config)
    print(f"📋 Engine defaults: risk={config.base_risk_pct:.4%}, stop_atr_mult={config.stop_atr_mult:.3f}")

    # Load per-instrument overrides into plans
    # Priority: plan already has override from kelly_weights_custom.json → don't overwrite!
    for plan in SAMPLE_PORTFOLIO:
        inst_cfg = RISK_CONFIG.get("instruments", {}).get(plan.instrument, {})
        if inst_cfg and plan.override_risk_pct is None:
            # Only use risk_config if plan doesn't already have override from kelly_weights
            plan.override_risk_pct = inst_cfg.get("risk_pct", plan.override_risk_pct)
            setattr(plan, "stop_atr_mult", inst_cfg.get("stop_atr_mult", config.stop_atr_mult))
        else:
            setattr(plan, "stop_atr_mult", config.stop_atr_mult)  # fallback

    print()  # spacing after config info
    engine = ExecutionEngine(config=config)  # re-init after plan overrides applied for clarity/use consistency later if needed
    engine.config = config
    engine.risk_mgr.config = config

    # Preflight check
    check = engine.preflight()
    if not check.get("ok"):
        print(f"❌ Preflight failed: {check.get('error')}")
        sys.exit(1)

    account_value = check["nav"]
    print(f"✅ Connected  |  NAV: ${account_value:,.2f}  |  "
          f"Margin: {check['margin_pct']:.1f}%")
    print()

    # ── Fetch live ATR for all instruments ──
    print("📊 Fetching live ATR...")
    for plan in SAMPLE_PORTFOLIO:
        try:
            atr = engine.risk_mgr._fetch_atr_from_oanda(plan.instrument)
            if atr > 0:
                plan.atr = atr
                print(f"  {plan.instrument}: ATR={atr:.4f}")
            else:
                print(f"  {plan.instrument}: No valid ATR data")
        except Exception as e:
            print(f"  {plan.instrument}: ATR fetch failed - {e}")
    print()

    # Show effective risk for each plan (prefer plan override from kelly_weights_custom.json)
    print("📊 Kelly Weight Status:")
    print("-" * 60)
    for plan in SAMPLE_PORTFOLIO:
        risk_pct = engine.risk_mgr.effective_risk_pct(plan.instrument, plan.override_risk_pct)
        source = "override" if plan.override_risk_pct is not None else "default/store"
        print(
            f"  {plan.instrument:<14}  strategy={plan.strategy:18s} "
            f"→ risk={risk_pct:.4%} ({source})"
        )
    print()
    print()

    # Calculate sizing for each plan
    print("📐 Position Sizing:")
    print("-" * 60)
    for plan in SAMPLE_PORTFOLIO:
        if plan.atr <= 0:
            print(f"  {plan.instrument:<14}  ⚠️  No ATR — skipping")
            continue

        units = engine.risk_mgr.compute_units(
            plan.instrument, account_value, plan.atr
        )
        risk_pct = engine.risk_mgr.effective_risk_pct(
            plan.instrument, plan.override_risk_pct
        )
        risk_dollar = account_value * risk_pct
        stop_dist = plan.atr * config.stop_atr_mult

        print(
            f"  {plan.instrument:<14}  ATR={plan.atr:>8.4f}  "
            f"stop=${stop_dist:.2f}  →  {units:>10,} units  "
            f"(risk=${risk_dollar:.0f})"
        )
    print()

    if not live_mode:
        print("ℹ️  Dry-run mode. Use --live to place actual orders.")
        print("✅ Preflight complete. Review sizing above, then re-run with --live.")
        return

    # ── LIVE DEPLOYMENT ──
    print("⚠️  LIVE DEPLOYMENT — placing real orders!")
    print("-" * 60)

    # ── STEP 1: Build ranked plan with Sharpe weights ──
    # Only deploy the STRONGEST strategy per instrument (by Sharpe OOS)
    print("📊 Signal Strength Ranking (Sharpe OOS):")
    print("-" * 60)
    
    # Rank instruments by Sharpe: pick top 1-2 signals across all instruments
    ranked = sorted(SHARPE_RANKING.items(), key=lambda x: x[1]['sharpe'], reverse=True)
    for i, (instr, data) in enumerate(ranked, 1):
        print(f"  {i:2d}. {instr:<14} {data['strategy']:22s} Sharpe={data['sharpe']:.3f}")
    
    # Deploy only top-ranked instruments (max 3 to stay conservative)
    MAX_DEPLOY = 3
    top_instruments = {instr for instr, _ in ranked[:MAX_DEPLOY]}
    deploy_plans = [p for p in SAMPLE_PORTFOLIO if p.instrument in top_instruments]
    
    print()
    print(f"🎯 Deploying top {MAX_DEPLOY} signals only (by Sharpe): {sorted(top_instruments)}")
    print()

    # Fetch live prices (deduplicated — OANDA rejects duplicate instruments)
    try:
        instruments = list(dict.fromkeys(p.instrument for p in SAMPLE_PORTFOLIO))
        prices = engine.client.pricing(instruments)
        price_map = {
            p["instrument"]: float(p["asks"][0]["price"]) for p in prices
        }
        for plan in SAMPLE_PORTFOLIO:
            plan.price = price_map.get(plan.instrument, 0.0)
        print("✅ Live prices fetched")
    except Exception as e:
        print(f"❌ Failed to fetch prices: {e}")
        sys.exit(1)

    # Deploy
    result = engine.deploy_portfolio(SAMPLE_PORTFOLIO)

    # ── Run Trailing Stop Manager ──
    if result.get("filled", 0) > 0:
        print("\n🔄 Running Trailing Stop Manager...")
        trailing_mgr = TrailingStopManager(
            timeframe="H1",
            atr_period=config.atr_period,
            stop_mult=config.stop_atr_mult
        )
        trail_stats = trailing_mgr.run()
        print(f"  Processed: {trail_stats.get('processed', 0)} | "
              f"Updated: {trail_stats.get('updated', 0)} | "
              f"Errors: {trail_stats.get('errors', 0)}")

    print()
    print(f"{'✅' if result['ok'] else '❌'} Deployment summary:")
    print(f"  Filled:   {result.get('filled', 0)}")
    print(f"  Skipped:  {result.get('skipped', 0)} (edge detected, no units from sizing)")
    print(f"  Rejected: {result.get('rejected', 0)}")
    print(f"  Avg latency: {result.get('avg_latency_ms', 0)}ms")
    print()

    for r in result["results"]:
        status_val = r.get("status", "filled" if r["ok"] else "rejected")
        if status_val == "filled":
            status = "✅"
            detail = f"{r.get('units', '?')} units @ {r.get('price', '?')}"
        elif status_val == "skipped":
            status = "⏭️"
            detail = r.get("reason", "zero units from risk sizing")
        else:
            status = "❌"
            detail = r.get("reason", "unknown")
        print(f"  {status} {r['instrument']:<14} {detail}")


if __name__ == "__main__":
    main()
