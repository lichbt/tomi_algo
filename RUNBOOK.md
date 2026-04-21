# Workspace Trading System - Organized Structure

## 📁 Overview
This workspace reorganizes the trading system into a clean, understandable structure:
- **Core**: Shared components (risk model, utilities)
- **Allocation**: Portfolio allocation engine (Kelly-weighted)
- **Execution**: Order execution to OANDA (Kelly-Criterion risk model)
- **Strategies**: 40+ trading strategies
- **Backtesting**: Backtest tools and results
- **Reports**: Daily reports, memory logs
- **Archive**: Safely stored legacy workspaces

## 🔧 Key Components

### Allocation Engine (`allocation/alloc_engine_v13_memory.py`)
- **Purpose**: Calculates Kelly weights from backtest results
- **Inputs**: Backtest JSON file (path configurable)
- **Outputs**: 
  - Memory logs (`memory/YYYY-MM-DD.md`)
  - Kelly weights for executioner (`execution/kelly_weights_custom.json`)
- **Features**: 
  - Reads from backtest results (not hardcoded)
  - Logs to memory files after each run
  - Generates Kelly weights for executioner
  - Sector constraints and max single position limits

### Execution Engine (`execution/execution_engine_v2.py`)
- **Purpose**: Deploys positions to OANDA using Kelly-Criterion risk model
- **Risk Model**: 
  - Base risk: 1% of account value per trade
  - Kelly adjustment: Kelly = (p*b - q) / b
  - Final risk = min(1.0%, Kelly_fraction * 0.5)  — half-Kelly capped at 1%
  - Stop distance = ATR * stop_mult (default 2.5)
  - Position units = (account_value * risk_pct) / (ATR * stop_mult)
- **Deployment Modes**:
  - Dry-run: `python deploy_v2.py` (shows sizing, no orders)
  - Live: `python deploy_v2.py --live` (places actual orders)

### Strategies (`strategies/`)
- 40+ trading strategies from `Tomi/shared/strategies/`
- Includes: Donchian breakout, MACD momentum, Supertrend, Mean reversion, etc.
- Each strategy file is self-contained with clear entry/exit logic

## 🚀 Quick Start (Dry-run)

```bash
# 1. Check Python syntax (no dependencies)
python -m py_compile allocation/alloc_engine_v13_memory.py
python -m py_compile execution/execution_engine_v2.py

# 2. Test allocation import (will fail on missing backtest file - expected)
cd /Users/lich/.openclaw/workspace-trading-system
PYTHONPATH=. python3 -c "import allocation.alloc_engine_v13_memory; print('Alloc import OK')"

# 3. Test execution import (will fail on missing .env - expected)
PYTHONPATH=. python3 -c "import execution.execution_engine_v2; print('Exec import OK')"

# 4. Dry run deployment (shows position sizing)
python execution/deploy_v2.py
# Output: Shows Kelly weights, position sizing, ATR values (no orders placed)

# 5. Live deployment (requires OANDA credentials in .env)
python execution/deploy_v2.py --live
```

## ⚙️ Configuration

### Environment Variables
Create `.env` in the workspace root:
```
OANDA_API_TOKEN=your_token_here
OANDA_ACCOUNT_ID=your_account_id
```

### File Paths (configurable in code)
- **Backtest data**: Allocation engine reads from configurable path
- **Kelly weights**: Written to `execution/kelly_weights_custom.json`
- **Memory logs**: Written to `memory/YYYY-MM-DD.md`
- **Strategy definitions**: Loaded from `execution/deploy_strategies_custom.json`

## 📂 Directory Structure

```
workspace-trading-system/
├── allocation/
│   └── alloc_engine_v13_memory.py    # Kelly allocator (reads backtest, writes memory)
├── execution/
│   ├── execution_engine_v2.py        # Main execution engine (Kelly-Criterion)
│   ├── deploy_v2.py                  # Deployment script (dry-run/live)
│   ├── kelly_weights_custom.json     # Kelly weights from allocator
│   └── deploy_strategies_custom.json # Strategy definitions for deployment
├── strategies/                       # 40+ trading strategies (.py files)
├── backtesting/                      # Backtest tools and results
├── reports/                          # Generated reports
├── memory/                           # Daily memory logs (YYYY-MM-DD.md)
├── core/                             # Shared utilities (to be populated)
└── archive/                          # Safely stored legacy workspaces
    ├── workspace-coder_backup_YYYYMMDD_HHMMSS/
    ├── workspace-allocator_backup_YYYYMMDD_HHMMSS/
    └── workspace-executioner_backup_YYYYMMDD_HHMMSS/
```

## 🔄 Data Flow

1. **Allocation Phase** (Run periodically):
   ```
   alloc_engine_v13_memory.py
   → Reads backtest results
   → Computes Kelly weights
   → Writes memory log (memory/YYYY-MM-DD.md)
   → Updates execution/kelly_weights_custom.json
   ```

2. **Execution Phase** (Run before trading):
   ```
   deploy_v2.py [--live]
   → Loads kelly_weights_custom.json
   → Loads deploy_strategies_custom.json
   → Calculates position sizes using Kelly-Criterion model
   → Shows sizing (dry-run) OR places orders (--live)
   ```

## 📝 Notes

### Canonical Versions Selected
- **Allocator**: `alloc_engine_v13_memory.py` (most recently modified Apr 13)
  - Reads from backtest results, writes memory logs
  - Generates dynamic Kelly weights (not hardcoded)
- **Execution**: `execution_engine_v2.py` (used by deploy_v2.py)
  - Kelly-Criterion risk model with half-Kelly safety
  - Shared risk model imported from workspace-coder (to be copied)

### What's Archived
All original workspaces are safely stored in `/archive/` with timestamps:
- `workspace-coder_backup_*`
- `workspace-allocator_backup_*`  
- `workspace-executioner_backup_*`

### Next Steps for Full Functionality
1. Copy `risk_model.py` from workspace-coder to core/
2. Patch hardcoded paths in allocator/execution to use relative paths
3. Test with actual backtest data and OANDA credentials (when available)
4. Consider adding validation scripts and unit tests

## 🛡️ Safety Features
- **No automatic order placement**: `--live` flag required for real orders
- **Position limits**: Max 1% risk per trade, half-Kelly adjustment
- **Spread validation**: Rejects trades if spread cost > 50% of risked amount
- **Conservative deployment**: Max 3 instruments deployed at once (by Sharpe ranking)
- **Dry-run first**: Always test with dry-run before live deployment
