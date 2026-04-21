# Strategy Backtest Integration Plan

**Goal:** Run adaptive 2-phase backtest across all 41 coded strategies, generate leaderboard, select production candidates.

---

## 1. Strategy Inventory (41 files)

### Standalone strategies (`strategies/strategy_*.py`)

| # | File | Function | Family | Params Required | Grid Template |
|---|------|---------|--------|---------------|--------------|
| 1 | strategy_adx_regime_switching | ? | trend | ? | trend_basic |
| 2 | strategy_aroon_ema_trend | ? | trend | ? | trend_basic |
| 3 | strategy_asia_session_sweep | ? | session | ? | session_basic |
| 4 | strategy_atr_scaled_mean_reversion | ? | mean_reversion | ? | mr_basic |
| 5 | strategy_bb_deviation_reversion | ? | mean_reversion | ? | mr_bb |
| 6 | strategy_bollinger_keltner_squeeze | ? | volatility | ? | vol_squeeze |
| 7 | strategy_choppiness_index_mean_reversion | ? | mean_reversion | ? | mr_basic |
| 8 | strategy_choppiness_index_mr | strategy_choppiness_index_mr(df) | mean_reversion | df | ? |
| 9 | strategy_cointegration_pairs | ? | pairs | ? | pairs_basic |
| 10 | strategy_connors_rsi_mr | ? | mean_reversion | ? | mr_rsi |
| 11 | strategy_crsi_mean_reversion | ? | mean_reversion | ? | mr_rsi |
| 12 | strategy_donchian_breakout | ? | structure | ? | structure_donchian |
| 13 | strategy_donchian_volume | ? | structure | ? | structure_donchian |
| 14 | strategy_double_supertrend | ? | trend | ? | trend_supertrend |
| 15 | strategy_elders_impulse | ? | trend | ? | trend_basic |
| 16 | strategy_frama | ? | trend | ? | trend_basic |
| 17 | strategy_hmm_regime_filter | ? | regime | ? | regime_basic |
| 18 | strategy_ibs_oversold | ? | mean_reversion | ? | mr_basic |
| 19 | strategy_ibs_rsi_oversold | ? | mean_reversion | ? | mr_rsi |
| 20 | strategy_ichimoku_cloud | ? | trend | ? | trend_ichimoku |
| 21 | strategy_kalman_mean_reversion | ? | pairs | ? | pairs_kalman |
| 22 | strategy_keltner_channels | ? | volatility | ? | vol_keltner |
| 23 | strategy_linear_regression_hook | ? | trend | ? | trend_basic |
| 24 | strategy_lliterh_mean_reversion | ? | mean_reversion | ? | mr_basic |
| 25 | strategy_macd_momentum | strategy_macd_momentum(df, params) | trend | macd_fast/slow/signal, adx_threshold, stop_atr_mult | trend_macd |
| 26 | strategy_multi_timeframe | ? | trend | ? | trend_mtf |
| 27 | strategy_pivot_points | ? | structure | ? | structure_pivot |
| 28 | strategy_rsi2_connors | ? | mean_reversion | ? | mr_rsi |
| 29 | strategy_rsi_mean_reversion | ? | mean_reversion | ? | mr_rsi |
| 30 | strategy_smc_order_blocks | ? | structure | ? | structure_ob |
| 31 | strategy_stochastic | ? | mean_reversion | ? | mr_stoch |
| 32 | strategy_supertrend_ema | ? | trend | ? | trend_supertrend |
| 33 | strategy_supertrend_volume | ? | trend | ? | trend_supertrend |
| 34 | strategy_swing_structure_breakout | ? | structure | ? | structure_basic |
| 35 | strategy_three_down_three_up | ? | mean_reversion | ? | mr_basic |
| 36 | strategy_volatility_expansion | strategy_volatility_expansion(df, params) | volatility | bb_period/std, squeeze_percentile, stop_atr_mult | vol_expansion |
| 37 | strategy_volatility_volume | ? | volatility | ? | vol_basic |
| 38 | strategy_vortex_trend | ? | trend | ? | trend_basic |
| 39 | strategy_vwap_pullback | ? | session | ? | session_vwap |
| 40 | strategy_zscore_mean_reversion | ? | mean_reversion | ? | mr_zscore |
| 41 | strategy_zscore_mean_reversion_v2 | ? | mean_reversion | ? | mr_zscore |

### Portfolio v13 strategies (`strategies/portfolio_v13_strategies.py`)

| # | Function | Signature | Family |
|---|---------|----------|--------|
| 1 | strategy_donchian_breakout | (close, high, low, volume, entry_period, exit_period, atr_mult) | structure |
| 2 | strategy_macd_momentum | (close, high, low, volume, fast, slow, signal, atr_mult) | trend |
| 3 | strategy_volatility_expansion | (close, high, low, volume, lookback, vol_mult, atr_mult) | volatility |
| 4 | strategy_adx_trend | (close, high, low, volume, ...) | trend |
| 5 | strategy_ichimoku_cloud | (close, high, low, volume, ...) | trend |
| 6 | strategy_supertrend_vol | (close, high, low, volume, st_period, st_mult, vol_lookback, atr_mult) | trend |

---

## 2. Family Classification

### Family → Grid Template Mapping

| Family | Strategies | Phase1 Grid (max 20-30 combos) | Phase2 Grid (100-200 combos) |
|--------|-----------|--------------------------------|--------------------------|
| **trend** | macd_momentum, double_supertrend, supertrend_ema/volume, vortex, adx_regime, etc. | fast: [8,12,16,21], slow: [21,26,34], signal: [7,9], adx_thresh: [20,25] | expanded around Phase1 best |
| **mean_reversion** | rsi_mean_reversion, connors_rsi, zscore, bb_deviation, crsi, etc. | rsi_period: [10,14,21], oversold: [30,35], overbought: [70,65], atr_mult: [1.5,2.0,2.5] | expanded |
| **volatility** | bollinger_keltner_squeeze, volatility_expansion, volatility_volume, keltner | bb_period: [14,20,30], bb_std: [1.5,2.0], squeeze_pct: [5,10,15], atr_mult: [1.5,2.0,3.0] | expanded |
| **structure** | donchian_breakout/volume, pivot_points, smc_order_blocks, swing_structure | entry_period: [10,20,30], exit_period: [5,10,15], atr_mult: [1.5,2.0,2.5] | expanded |
| **session** | asia_session_sweep, vwap_pullback | session_start: [0,7,9], session_end: [3,12,15], atr_mult: [1.5,2.0,2.5] | expanded |
| **pairs** | cointegration_pairs, kalman_mean_reversion | lookback: [20,50,100], entry_z: [1.5,2.0,2.5], exit_z: [0,0.5], atr_mult: [1.5,2.0] | expanded |
| **regime** | hmm_regime_filter | lookback: [20,50,100], regime_thresh: [0.5,0.7] | expanded |

---

## 3. Adapter Approach

### Unified signature for batch runner

```python
def strategy_adapter(df: pd.DataFrame, params: dict, family: str) -> pd.Series:
    """
    Wraps any strategy into: signal = -1/0/1
    """
    if family == "trend":
        if "macd" in params:
            from strategies.strategy_macd_momentum import strategy_macd_momentum
            return strategy_macd_momentum(df, params)
        # ...
    elif family == "mean_reversion":
        if "rsi" in params:
            from strategies.strategy_rsi_mean_reversion import strategy_rsi_mean_reversion
            return strategy_rsi_mean_reversion(df, params)
        # ...
    # etc.
```

### Execution model

- **Entry:** signal crosses from 0 → 1 (long) or 0 → -1 (short)
- **Exit:** signal crosses to 0 from ±1, OR ATR stop hit
- **Lag:** use `signal.shift(1)` to avoid lookahead
- **Costs:** apply 0.0001 (1pip) per trade default

---

## 4. Strategy Manifest Generation

### Auto-generate manifest from inventory

```json
[
  {
    "name": "macd_momentum",
    "instrument": "XAU_USD",
    "timeframe": "H4",
    "data_path": "data/cache/XAU_USD_H4.parquet",
    "family": "trend",
    "default_params": {"macd_fast": 12, "macd_slow": 26, "macd_signal": 9, "adx_threshold": 25, "stop_atr_mult": 2.0},
    "adaptive_config": {"enabled": true, "gate": {"min_sharpe": 0.3, "min_trades": 40}}
  },
  ...
]
```

### Instruments available in cache

| Instrument | Path | Timeframes |
|------------|------|----------|
| XAU_USD | cache/XAU_USD_D.parquet, H4 | D, H4 |
| XAG_USD | cache/XAG_USD_H4.parquet | H4 |
| BTC_USD | cache/BTC_USD_H4.parquet | H4 |
| NAS100_USD | cache/NAS100_USD_H4.parquet | H4 |
| USD_TRY | cache/USD_TRY_D.parquet | D |
| BCO_USD | cache/BCO_USD_D.parquet | D |

### Run manifest generation script:

```bash
python3 -c "
import json
from pathlib import Path

# Define strategies with their families and default params
strategies = [
    {'name': 'macd_momentum', 'family': 'trend', 'params': {'macd_fast': 12, 'macd_slow': 26, 'macd_signal': 9, 'adx_threshold': 25, 'stop_atr_mult': 2.0}},
    {'name': 'volatility_expansion', 'family': 'volatility', 'params': {'bb_period': 20, 'bb_std': 2.0, 'squeeze_percentile': 10, 'stop_atr_mult': 2.0}},
    # ... add all 41
]

# Define instruments
instruments = [
    {'instrument': 'XAU_USD', 'timeframe': 'H4', 'data_path': '/Users/lich/.openclaw/backups/migration_20260408_150303/workspace/data/cache/XAU_USD_H4.parquet'},
    {'instrument': 'XAU_USD', 'timeframe': 'D', 'data_path': '/Users/lich/.openclaw/backups/migration_20260408_150303/workspace/data/cache/XAU_USD_D.parquet'},
    {'instrument': 'XAG_USD', 'timeframe': 'H4', 'data_path': '/Users/lich/.openclaw/backups/migration_20260408_150303/workspace/data/cache/XAG_USD_H4.parquet'},
    {'instrument': 'BTC_USD', 'timeframe': 'H4', 'data_path': '/Users/lich/.openclaw/backups/migration_20260408_150303/workspace/data/cache/BTC_USD_H4.parquet'},
    {'instrument': 'NAS100_USD', 'timeframe': 'H4', 'data_path': '/Users/lich/.openclaw/backups/migration_20260408_150303/workspace/data/cache/NAS100_USD_H4.parquet'},
    {'instrument': 'USD_TRY', 'timeframe': 'D', 'data_path': '/Users/lich/.openclaw/backups/migration_20260408_150303/workspace/data/cache/USD_TRY_D.parquet'},
    {'instrument': 'BCO_USD', 'timeframe': 'D', 'data_path': '/Users/lich/.openclaw/backups/migration_20260408_150303/workspace/data/cache/BCO_USD_D.parquet'},
]

# Cross product: each strategy × each instrument
manifest = []
for s in strategies:
    for inst in instruments:
        item = {
            'name': s['name'],
            'instrument': inst['instrument'],
            'timeframe': inst['timeframe'],
            'data_path': inst['data_path'],
            'family': s['family'],
            'default_params': s['params'],
            'adaptive_config': {'enabled': True, 'gate': {'min_sharpe': 0.3, 'min_trades': 40}}
        }
        manifest.append(item)

print(f'Generated {len(manifest)} strategy-instrument combinations')
# TODO: write to execution/strategy_manifest.json
"
```

---

## 5. Integration Plan

### Phase 1: Audit (Tasks 1-4)

1. **Inspect all 41 strategy files** — verify function signatures
2. **Identify function names** — which file exports what `strategy_NAME`
3. **Verify data requirements** — OHLCV columns needed
4. **Classify family** — assign to trend/mr/volstruct/session/pairs

### Phase 2: Adapter (Tasks 5-7)

5. **Create strategy_adapter()** — unified wrapper with family routing
6. **Update runner_contract.py** — use adapter for unknown strategies
7. **Test with 3 strategies** — macd_momentum, volatility_expansion, rsi_mean_reversion

### Phase 3: Manifest (Task 8)

8. **Generate execution/strategy_manifest.json** — all 41 × instruments

### Phase 4: Batch Run (Tasks 9-12)

9. **Phase 1 light grid on all** — 30 combos max, IS only
10. **Filter by gate** — Sharpe ≥ 0.3, trades ≥ 40
11. **Phase 2 full grid on pass** — 200 combos max, OOS validation
12. **Generate leaderboard.csv** — sorted by OOS Sharpe

---

## 6. Execution Commands

### Pilot: single strategy test

```bash
python3 -c "
import pandas as pd
from runner_contract import run_backtest_pipeline, AdaptiveConfig
df = pd.read_parquet('/Users/lich/.openclaw/backups/migration_20260408_150303/workspace/data/cache/XAU_USD_H4.parquet')
result = run_backtest_pipeline('macd_momentum', df, {}, AdaptiveConfig())
print(result.to_dict())
"
```

### Phase 1 only (quick validation)

```bash
python3 batch_runner.py --workers 4 --phase1-only
```

### Full optimization

```bash
python3 batch_runner.py --workers 8
```

### Results

- `backtest_results/batch_summary.csv`
- `backtest_results/leaderboard.csv`
- `backtest_results/<strategy>_<instrument>.json`

---

## 7. Acceptance Criteria

A strategy passes to production candidate list if:

- [ ] Phase 1 gate: IS Sharpe >= 0.3, trades >= 40
- [ ] Phase 2 gate: OOS/IS ratio >= 0.4
- [ ] OOS Sharpe > 0
- [ ] Max drawdown < 20%
- [ ] Win rate > 40%
- [ ] Params stable across nearby grid points

---

## 8. Known Issues to Fix

| Issue | Fix |
|-------|-----|
| Signature mismatch (portfolio_v13) | Update adapter to handle (close, high, low, volume, ...) |
| Missing data paths | Use cache backup path |
| Some strategies return NaN | Ensure default warmup period |
| No state cleaning between runs | Isolate per-strategy evaluation |

---

## 9. Timeline Estimate

| Phase | Time |
|-------|------|
| Audit | 15 min |
| Adapter + test | 30 min |
| Generate manifest | 10 min |
| Phase 1 run (8 workers) | 20 min |
| Phase 2 run (8 workers) | 45 min |
| Post-processing | 10 min |
| **Total** | **~2.5 hours** |

---

## Next Steps

1. Verify each strategy file's function signature (I can continue this audit)
2. Create strategy_adapter.py with family routing
3. Run pilot with 3 strategies to confirm integration
4. Generate full manifest
5. Execute batch run

Shall I proceed with the audit and build out the registry?