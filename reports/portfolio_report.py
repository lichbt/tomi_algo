#!/usr/bin/env python3
"""
Portfolio Report Generator — Weekly & Monthly
Generates performance reports and rebalancing recommendations.
"""
import sys, os, json
from datetime import datetime, timezone
from pathlib import Path
from pathlib import Path

# Canonical paths (single source of truth: ~/.hermes/workspace-trading-system)
BASE = Path("/Users/lich/.hermes/workspace-trading-system")
WORKSPACE = BASE
EXECUTIONER = BASE / "execution"
BACKTESTER = BASE / "backtesting"
ALLOCATOR = BASE / "allocation"

# Kelly weights (current portfolio)
KELLY_FILE = EXECUTIONER / "kelly_weights_custom.json"

# Report output
REPORT_FILE = EXECUTIONER / "logs" / f"portfolio_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt"

# ── Rebalancing Criteria ──────────────────────────────────────────

REBALANCE_ADD = {
    "sharpe_min": 1.0,          # Strategy must have Sharpe > 1.0
    "pass_instruments": 3,       # Must pass 3+ instruments
    "corr_max": 0.7,            # Max correlation with existing portfolio
    "sector_max": 0.30,         # Max sector exposure 30%
    "mc_ruin_max": 5.0,         # Max MC ruin 5%
}

REBALANCE_REMOVE = {
    "rolling_sharpe_low": 0.1,   # 30-day rolling Sharpe < 0.1 → flag
    "rolling_sharpe_bad": -0.5,  # 30-day rolling Sharpe < -0.5 → remove
    "max_dd_trigger": -15.0,     # Drawdown > 15% → flag for review
    "max_dd_remove": -25.0,      # Drawdown > 25% → remove immediately
    "consecutive_loss_days": 20,  # >20 days without profit → flag
    "oos_sharpe_min": 0.15,      # OOS Sharpe < 0.15 → remove
    "mc_ruin_warn": 3.0,         # MC ruin > 3% → caution
    "mc_ruin_remove": 5.0,       # MC ruin > 5% → remove
}

# ── Portfolio Stats ───────────────────────────────────────────────

def load_kelly_weights():
    with open(KELLY_FILE) as f:
        return json.load(f)

def get_current_positions():
    """Fetch current live positions from Oanda."""
    # Placeholder — integrate with actual Oanda API
    return {}  # Will be filled from executioner logs

def get_strategy_performance():
    """Load strategy backtest + MC results."""
    # Placeholder — load from latest backtester results
    return {}

def analyze_portfolio():
    """Main analysis function."""
    kelly = load_kelly_weights()
    positions = get_current_positions()
    perf = get_strategy_performance()
    
    report = []
    report.append("=" * 80)
    report.append(f"📊 PORTFOLIO REPORT — {datetime.now().strftime('%Y-%m-%d %H:%M')} ICT")
    report.append("=" * 80)
    
    # ── Section 1: Current Holdings ──────────────────────────────
    report.append("\n📁 CURRENT HOLDINGS")
    report.append("-" * 40)
    total_kelly = sum(kelly.values())
    for name, pct in sorted(kelly.items(), key=lambda x: -x[1]):
        strategy, inst, tf = name.rsplit("_", 2)
        report.append(f"  {strategy:<20} {inst:<12} {tf:<4} {pct*100:>5.2f}%")
    report.append(f"\n  TOTAL EXPOSURE: {total_kelly*100:.1f}%")
    
    # ── Section 2: Performance Summary ───────────────────────────
    report.append("\n📈 PERFORMANCE SUMMARY")
    report.append("-" * 40)
    report.append(f"  Total strategies: {len(kelly)}")
    report.append(f"  Portfolio Sharpe (backtest): See alloc results")
    
    # ── Section 3: Rebalancing Check ────────────────────────────
    report.append("\n⚖️  REBALANCING TRIGGERS")
    report.append("-" * 40)
    
    # Remove triggers
    report.append("\n  REMOVE (🔴 Immediate | 🟡 Review):")
    remove_flags = check_remove_triggers(perf)
    if remove_flags:
        for flag in remove_flags:
            report.append(f"  {flag}")
    else:
        report.append("  ✅ No removal triggers")
    
    # Add triggers
    report.append("\n  ADD (Check for new eligible strategies):")
    add_flags = check_add_triggers(perf, kelly)
    if add_flags:
        for flag in add_flags:
            report.append(f"  {flag}")
    else:
        report.append("  ✅ No new candidates meet criteria")
    
    # ── Section 4: Risk Metrics ─────────────────────────────────
    report.append("\n🛡️  RISK METRICS")
    report.append("-" * 40)
    report.append(f"  Max single position: {max(kelly.values())*100:.1f}%")
    report.append(f"  Total exposure: {total_kelly*100:.1f}%")
    report.append(f"  Leverage: {total_kelly:.2f}x")
    
    # ── Section 5: Recommendations ──────────────────────────────
    report.append("\n💡 RECOMMENDATIONS")
    report.append("-" * 40)
    recs = get_recommendations(remove_flags, add_flags, kelly)
    for rec in recs:
        report.append(f"  {rec}")
    
    report.append("\n" + "=" * 80)
    return "\n".join(report)

def check_remove_triggers(perf):
    flags = []
    # Placeholder — implement with actual performance data
    return flags

def check_add_triggers(perf, kelly):
    flags = []
    # Placeholder — check new strategies against criteria
    return flags

def get_recommendations(remove_flags, add_flags, kelly):
    recs = []
    if remove_flags:
        recs.append("⚠️ Review flagged strategies — remove if criteria met")
    if add_flags:
        recs.append("✅ New candidates available — consider adding")
    if not remove_flags and not add_flags:
        recs.append("✅ Portfolio balanced — no changes needed")
    return recs

if __name__ == "__main__":
    report = analyze_portfolio()
    print(report)
    
    # Save to file
    os.makedirs(EXECUTIONER / "logs", exist_ok=True)
    with open(REPORT_FILE, "w") as f:
        f.write(report)
    print(f"\n✅ Report saved to: {REPORT_FILE}")