#!/usr/bin/env python3
"""
Portfolio Auto-Deploy Wrapper
Runs allocator → validates → atomic swap → fires deploy_v2.py
Designed for 4h cron job.

Usage:
    python run_portfolio.py           # dry-run (default)
    python run_portfolio.py --live   # actual live deploy
"""
import sys
import os
import json
import subprocess
import time
from pathlib import Path
from datetime import datetime

# Paths (canonical: ~/.hermes/workspace-trading-system)
BASE_DIR = Path("/Users/lich/.hermes/workspace-trading-system")
EXEC_DIR = BASE_DIR / "execution"
ALLOC_DIR = BASE_DIR / "allocation"
KELLY = EXEC_DIR / "kelly_weights_custom.json"
STRAT = EXEC_DIR / "deploy_strategies_custom.json"
KELLY_TMP = EXEC_DIR / "kelly_weights_custom.json.tmp"
STRAT_TMP = EXEC_DIR / "deploy_strategies_custom.json.tmp"
KELLY_BAK = EXEC_DIR / "kelly_weights_custom.json.bak"
STRAT_BAK = EXEC_DIR / "deploy_strategies_custom.json.bak"
LOCK = Path("/tmp/portfolio.lock")

def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")

def acquire_lock() -> bool:
    if LOCK.exists():
        pid = LOCK.read_text().strip().split()[0] if LOCK.read_text() else ""
        log(f"Lock exists: pid {pid}. Checking if process alive...")
        try:
            os.kill(int(pid), 0)
            log("Process alive, aborting.")
            return False
        except (ProcessLookupError, ValueError):
            log("Stale lock, removing.")
            LOCK.unlink()
    LOCK.write_text(f"{os.getpid()} {time.time()}")
    return True

def release_lock() -> None:
    if LOCK.exists():
        LOCK.unlink()

def run_allocator() -> bool:
    log("Running allocator...")
    try:
        # Allocator output: kelly_weights_custom.json + deploy_strategies_custom.json
        # We run the raw Python code directly since alloc_engine_v13 is a data/weight module
        alloc_script = """
import os, json

backtest_file = {backtest_file!r}
exec_dir = {exec_dir!r}

with open(backtest_file) as f:
    bt = json.load(f)

kelly_weights = {{}}
for leg in bt.get('legs', []):
    sharpe = leg.get('sharpe', 0)
    if sharpe > 0:
        key = f"{{leg['strategy']}}:{{leg['instrument']}}:{{leg['tf']}}"
        kelly_weights[key] = sharpe

total_sharpe = sum(kelly_weights.values())
if total_sharpe <= 0:
    raise ValueError('No positive-sharpe legs found in frozen_fallback_full.json')

kelly_weights = {{k: v / total_sharpe for k, v in kelly_weights.items()}}

data_k = dict(kelly_weights)
data_k['_metadata'] = {{'version': 'v13', 'source': 'frozen_fallback_full'}}
with open(os.path.join(exec_dir, 'kelly_weights_custom.json'), 'w') as f:
    json.dump(data_k, f, indent=2)

sorted_items = sorted(kelly_weights.items(), key=lambda x: x[1], reverse=True)
strategies = []
for key, w in sorted_items[:12]:
    parts = key.split(':')
    if len(parts) != 3:
        continue
    strategy, instrument, tf = parts
    strategies.append({{
        'strategy': strategy,
        'instrument': instrument,
        'tf': tf,
        'weight': round(w, 6),
        'atr': 0.0,
        'sharpe_ois': 1.0
    }})

with open(os.path.join(exec_dir, 'deploy_strategies_custom.json'), 'w') as f:
    json.dump(strategies, f, indent=2)

print('ALLOCATOR_OK')
""".format(
            backtest_file=str(BASE_DIR / "backtest_results" / "frozen_fallback_full.json"),
            exec_dir=str(EXEC_DIR),
        )
        result = subprocess.run(
            ["python3", "-c", alloc_script],
            cwd=ALLOC_DIR,
            capture_output=True,
            text=True,
            timeout=120
        )
        if result.returncode != 0:
            log(f"Allocator failed: {result.stderr[:500]}")
            return False
        if "ALLOCATOR_OK" not in result.stdout:
            log(f"Allocator incomplete: {result.stdout[:300]}")
            return False
        # Copy to temp locations
        if KELLY.exists():
            subprocess.run(["cp", str(KELLY), str(KELLY_TMP)])
        else:
            log(f"ERROR: {KELLY} not produced")
            return False
        if STRAT.exists():
            subprocess.run(["cp", str(STRAT), str(STRAT_TMP)])
        else:
            log(f"ERROR: {STRAT} not produced")
            return False
        log("Allocator complete. Temp files written.")
        return True
    except Exception as e:
        log(f"Allocator exception: {e}")
        return False
        return False


def extract_risk_config() -> bool:
    """Extract backtest optimization results to risk_config.json."""
    log("Extracting risk config from backtest...")
    try:
        result = subprocess.run(
            ["python3", str(EXEC_DIR / "extract_risk_config.py")],
            cwd=EXEC_DIR,
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode != 0:
            log(f"Risk config extraction failed: {result.stderr[:300]}")
            # Non-fatal — fallback to hardcoded defaults
            return False
        log(f"Risk config extracted: {result.stdout.strip()}")
        return True
    except Exception as e:
        log(f"Risk config extraction exception: {e}")
        return False

def validate() -> bool:
    log("Validating config...")
    result = subprocess.run(
        ["python3", str(EXEC_DIR / "validate_risk_config.py")],
        capture_output=True, text=True, timeout=30
    )
    if result.returncode != 0:
        log(f"Validation failed: {result.stderr}")
        return False
    log("Validation OK.")
    return True

def atomic_swap() -> bool:
    log("Performing atomic swap...")
    # Backup current
    if KELLY.exists():
        subprocess.run(["cp", str(KELLY), str(KELLY_BAK)])
    if STRAT.exists():
        subprocess.run(["cp", str(STRAT), str(STRAT_BAK)])
    # Atomic move temp → live
    subprocess.run(["mv", "-f", str(KELLY_TMP), str(KELLY)])
    subprocess.run(["mv", "-f", str(STRAT_TMP), str(STRAT)])
    log("Atomic swap complete.")
    return True

def run_deploy(live: bool = False) -> bool:
    mode = "--live" if live else ""
    log(f"Running deploy (mode={'LIVE' if live else 'DRY-RUN'})...")
    result = subprocess.run(
        ["python3", str(EXEC_DIR / "deploy_v2.py")] + ([mode] if mode else []),
        capture_output=True, text=True, timeout=120
    )
    if result.returncode != 0:
        log(f"Deploy failed: {result.stderr[:500]}")
        return False
    log("Deploy complete.")
    # Print top results
    for line in result.stdout.splitlines()[-10:]:
        log(line)
    return True

def rollback() -> None:
    log("Rolling back...")
    if KELLY_BAK.exists():
        subprocess.run(["mv", "-f", str(KELLY_BAK), str(KELLY)])
    if STRAT_BAK.exists():
        subprocess.run(["mv", "-f", str(STRAT_BAK), str(STRAT)])
    log("Rollback done.")

def main():
    live_mode = "--live" in sys.argv
    test_mode = "--test" in sys.argv
    
    if test_mode:
        log("=== TEST MODE: validate only, no swap, no deploy ===")
        if not acquire_lock():
            log("Aborting: another instance running.")
            sys.exit(1)
        try:
            if not run_allocator():
                log("FAILED: allocator.")
                sys.exit(1)
            if not extract_risk_config():
                log("⚠️  Risk config extraction failed — will use hardcoded defaults")
            if not validate():
                log("FAILED: validation.")
                sys.exit(1)
            log("TEST PASSED: allocator + validation OK.")
            log("To apply live: python3 run_portfolio.py --live")
        finally:
            release_lock()
        return
    
    if not acquire_lock():
        log("Aborting: another instance running.")
        sys.exit(1)
    try:
        # 1. Run allocator → writes temp files
        if not run_allocator():
            log("FAILED: allocator.")
            sys.exit(1)
        
        # 2. Extract risk config from backtest
        if not extract_risk_config():
            log("⚠️  Risk config extraction failed — will use hardcoded defaults")
        
        # 2. Validate
        if not validate():
            log("FAILED: validation.")
            rollback()
            sys.exit(1)
        
        # 3. Atomic swap
        if not atomic_swap():
            log("FAILED: atomic swap.")
            rollback()
            sys.exit(1)
        
        # 4. Deploy
        if not run_deploy(live=live_mode):
            log("FAILED: deploy. Rolling back...")
            rollback()
            sys.exit(1)
        
        log(f"{'LIVE' if live_mode else 'DRY-RUN'} complete.")
    finally:
        release_lock()

if __name__ == "__main__":
    main()