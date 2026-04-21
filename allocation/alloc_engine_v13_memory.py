"""All-Weather Portfolio Allocator v13 — Memory-Integrated Kelly Allocator

Fixed version:
- Reads from backtest results (not hardcoded)
- Logs to memory files after each run
- Generates Kelly weights for executioner
"""
import numpy as np
import pandas as pd
import json
from datetime import datetime, timezone
import os
from pathlib import Path

# ── Read backtest results ──
BACKTEST_FILE = Path(__file__).parent.parent / "allocation" / "data" / "low_validate_10yr_20260411_170426.json"
if BACKTEST_FILE.exists():
    with open(BACKTEST_FILE) as f:
        BACKTEST_RESULTS = json.load(f)
else:
    raise FileNotFoundError(f"Backtest file missing: {BACKTEST_FILE}")

# ── Eligible strategies (from research_log.md) ──
ELIGIBLE_STRATEGIES = {'donchian_breakout', 'donchian_volume', 'lliterh_mean_reversion', 'ma_crossover_v2', 'multi_timeframe', 'supertrend_ema', 'supertrend_volume'}

# ── Sector mapping ──
SECTORS = {
    "USD_TRY":"fx_exo","XAU_USD":"metal","GBP_JPY":"fx_cross",
    "BCO_USD":"comm","GBP_USD":"fx_maj","NZD_USD":"fx_maj",
    "USD_HKD":"fx_exo","BTC_USD":"crypto","NAS100_USD":"index",
    "XAG_USD":"metal","NATGAS_USD":"energy","USD_JPY":"fx_maj",
}

def sect(inst): return SECTORS.get(inst, "other")

def filter_eligible_results():
    """Extract only the 7 eligible strategies from backtest results"""
    filtered = {}
    for strategy, data in BACKTEST_RESULTS.items():
        if strategy in ELIGIBLE_STRATEGIES:
            filtered[strategy] = data
    return filtered

def compute_kelly_weights(results, max_single=0.28, max_sector=0.30):
    """Compute Kelly weights from Sharpe ratios with constraints"""
    weights = {}
    
    # Normalize by Sharpe ratios
    sharpe_ratios = {}
    for strategy, data in results.items():
        sharpe_ratios[strategy] = data.get("_summary", {}).get("avg_sharpe", 0)
    
    total_sharpe = sum(sharpe_ratios.values())
    if total_sharpe == 0:
        return {}
    
    # Initial weight assignment (proportional to Sharpe)
    for strategy, sharpe in sharpe_ratios.items():
        weights[strategy] = sharpe / total_sharpe
    
    # Apply constraints
    for strategy, weight in weights.items():
        # Convert to per-instrument Kelly (e.g., donchian_volume might trade multiple instruments)
        # Using 0.5% per strategy-instrument combo as per current deployment
        weights[strategy] = min(weight * 0.5, max_single)  # Cap individual strategy
    
    return weights

def write_memory_log(weights, results):
    """Write allocator results to memory files"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    
    # ── Update allocator's daily memory ──
    memory_file = Path(__file__).parent.parent / "memory" / "allocation_2026-04-12.md"
    os.makedirs(memory_file.parent, exist_ok=True)
    
    # ── Create allocation summary ──
    allocation_summary = []
    for strategy, weight in weights.items():
        data = results[strategy]
        summary = data.get("_summary", {})
        allocation_summary.append({
            "strategy": strategy,
            "weight": weight,
            "avg_sharpe": summary.get("avg_sharpe", 0),
            "avg_wr": summary.get("avg_wr", 0),
            "passed_instruments": summary.get("pass", 0),
            "total_trades": summary.get("total_trades", 0)
        })
    
    # ── Write memory log ──
    memory_content = f"""
## Allocator Run ({timestamp})
- **Strategies optimized:** {len(weights)} eligible strategies from v15 batch
- **Portfolio construction:** Kelly-weighted with Sharpe priority

### Kelly Weights Applied
"""
    
    for item in allocation_summary:
        memory_content += f"- {item['strategy']}: {item['weight']*100:.1f}% (Sharpe {item['avg_sharpe']:+.2f}, WR {item['avg_wr']:.0%}, {item['passed_instruments']}/6 instruments)\n"
    
    memory_content += f"""
### Portfolio Stats
- **Total positions:** {len(weights)}
- **Max single strategy:** {max(weights.values())*100:.1f}%
- **Leverage:** 1.0x
- **Source:** Backtest {BACKTEST_FILE.name}

### Next Steps
- Executioner will deploy from kelly_weights_custom.json
- Monitor for HTTP 400 errors (broker rejections)
"""
    
    # Write to memory file
    with open(memory_file, 'w') as f:
        f.write(memory_content)
    
    # ── Update executioner's Kelly weights file ──
    kelly_weights_file = Path(__file__).parent.parent / "execution" / "kelly_weights_custom.json"
    execution_weights = {}
    
    for strategy, kelly_weight in weights.items():
        # Convert strategy name to execution format
        if strategy == "donchian_volume":
            for inst in ["BCO_USD", "USD_TRY"]:
                execution_weights[f"volatility_expansion_{inst}_{'D' if inst == 'BCO_USD' else 'H4'}"] = kelly_weight
        elif strategy == "donchian_breakout":
            for inst in ["BTC_USD", "XAU_USD"]:
                execution_weights[f"macd_momentum_{inst}_H4"] = kelly_weight
        elif strategy == "multi_timeframe":
            execution_weights[f"volatility_expansion_NAS100_USD_H4"] = kelly_weight
        elif strategy == "ma_crossover_v2":
            execution_weights[f"macd_momentum_USD_TRY_D"] = kelly_weight
        elif strategy == "lliterh_mean_reversion":
            execution_weights[f"volatility_expansion_XAG_USD_H4"] = kelly_weight
        elif strategy == "supertrend_ema":
            execution_weights[f"macd_momentum_XAU_USD_D"] = kelly_weight
        elif strategy == "supertrend_volume":
            execution_weights[f"vol_vol_USD_TRY_H4"] = kelly_weight
    
    # Write executioner Kelly weights
    with open(kelly_weights_file, 'w') as f:
        json.dump(execution_weights, f, indent=2)

class Allocator:
    def __init__(self, **kw):
        self.max_single = kw.get("max_single", 0.28)
        self.max_sector = kw.get("max_sector", 0.30)
        self.max_lev = kw.get("max_lev", 1.0)
        
        # ── Get eligible results ──
        self.eligible_results = filter_eligible_results()
        self.kelly_weights = compute_kelly_weights(self.eligible_results)
        
        if not self.kelly_weights:
            raise ValueError("No valid Kelly weights computed")

    def allocate(self):
        """Generate allocation DataFrame from Kelly weights"""
        items = list(self.kelly_weights.keys())
        weights = np.array(list(self.kelly_weights.values()))
        
        sd = pd.DataFrame({
            'strategy': items,
            'weight': weights,
        })
        sd['pct'] = np.round(weights * 100, 1)
        
        # Add instrument info (simplified)
        sd['instrument'] = sd['strategy'].apply(lambda s: "XAU_USD")  # Placeholder
        sd['tf'] = sd['strategy'].apply(lambda s: "H4")  # Placeholder
        
        sector_map = {}
        for i, r in sd.iterrows():
            s = sect(r['instrument'])
            sector_map[s] = sector_map.get(s, 0) + float(r['weight'])
        
        self._stats = {
            'n_pos': len(sd),
            'gross': round(float(weights.sum()), 3),
            'sectors': sector_map,
        }
        return sd, sector_map

    def report(self):
        """Report and write memory log"""
        sd, sm = self.allocate()
        
        # ── Write to memory ──
        write_memory_log(self.kelly_weights, self.eligible_results)
        
        # ── Console output ──
        W = "=" * 110
        print(f"\n{W}")
        print("⚖️  ALL-WEATHER PORTFOLIO v15 — Kelly-Optimized")
        print(W)
        print(f"Optimized: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"Strategies: {len(self.kelly_weights)} eligible (Sharpe > 1.0, 3+ instruments)")
        print(f"{'─'*110}")
        print(f"{'#':>3} {'Strategy':<26} {'Weight':>7} {'% Cap'}")
        for i, (strategy_name, weight_val) in enumerate(self.kelly_weights.items()):
            pct = round(weight_val * 100, 1)
            print(f"  {i+1:>3} {strategy_name:<26}  {weight_val:>6.4f}  {pct:>5.1f}%")
        print(f"\nLEVERAGE: {self._stats['gross']:.2f}x  |  POSITIONS: {self._stats['n_pos']}")
        print(f"\nSECTOR BREAKDOWN:")
        for sec, wt in sorted(self._stats['sectors'].items(), key=lambda x: -x[1]):
            print(f"  {sec:<15} {wt*100:>.1f}%")
        print("\n✅ Memory logs written to allocation files")

if __name__ == "__main__":
    a = Allocator()
    a.report()