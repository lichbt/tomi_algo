"""
batch_runner.py — parallel batch runner wired to runner_contract.py adaptive pipeline.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
from itertools import cycle
import json
import os
import sys
from pathlib import Path
import time

# Ensure imports find contract
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from runner_contract import (
    AdaptiveConfig,
    PhaseResult,
    AllocatorResult,
    RunOutput,
    run_backtest_pipeline,
)


def worker_task(args):
    """Single-worker process callable."""
    item, manifest_cfg, workdir = args
    strategy_name = item["name"]
    instrument = item.get("instrument", "")
    timeframe = item.get("timeframe", "")
    data_path = item.get("data_path")
    default_params = item.get("default_params", {})
    adaptive_cfg = item.get("adaptive_config", {})
    adaptive_cfg_obj = AdaptiveConfig(
        enabled=adaptive_cfg.get("enabled", True),
        light_grid_max=adaptive_cfg.get("light_grid_max", 30),
        full_grid_max=adaptive_cfg.get("full_grid_max", 200),
        gate=adaptive_cfg.get("gate"),
        risk=adaptive_cfg.get("risk"),
    )

    # Resolve data path - try exact instrument+timeframe first
    data_file = data_path
    if data_file is None or not Path(data_file).exists():
        # Try exact match: local workspace first, then canonical parquet cache
        search_roots = [
            Path(workdir),
            Path(workdir).parent,
            Path(workdir) / "workspace-coder",
            Path("/Users/lich/.hermes/workspace-trading-system"),
            Path("/Users/lich/.hermes/workspace-trading-system/data"),
        ]
        for base in search_roots:
            for sub in ["data", "cache", "workspace/data/cache", "data/cache"]:
                candidate = Path(base) / sub / f"{instrument}_{timeframe}.parquet"
                if candidate.exists():
                    data_file = str(candidate)
                    break
            if data_file:
                break
        # Fallback: any parquet in data/ or cache/
        if data_file is None:
            for base in search_roots:
                for sub in ["data", "cache", "workspace/data/cache", "data/cache"]:
                    for p in Path(base).glob(f"{sub}/*.parquet"):
                        data_file = str(p)
                        break
                    if data_file:
                        break
                if data_file:
                    break

    if data_file is None:
        return {
            "strategy": strategy_name,
            "status": "NO_DATA",
            "phase1": {"passed": False, "best_params": {}, "best_metrics": {}},
            "phase2": None,
            "allocator": {"final_risk_pct": 0.0},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    try:
        import pandas as pd
        if str(data_file).lower().endswith('.parquet'):
            full_df = pd.read_parquet(data_file)
        elif str(data_file).lower().endswith('.csv'):
            full_df = pd.read_csv(data_file)
        else:
            full_df = pd.DataFrame(json.loads(Path(data_file).read_text()))
    except Exception as e:
        return {
            "strategy": strategy_name,
            "status": "LOAD_ERROR",
            "error": str(e),
            "phase1": {"passed": False, "best_params": {}, "best_metrics": {}},
            "phase2": None,
            "allocator": {"final_risk_pct": 0.0},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    df = full_df.copy()

    result = run_backtest_pipeline(
        strategy_name=strategy_name,
        data=df,
        default_params=default_params or {},
        adaptive_config=adaptive_cfg_obj,
        phase1_only=False,
    )
    out = result.to_dict()
    out["instrument"] = instrument
    out["timeframe"] = timeframe
    return out


def discover_strategies(manifest_path):
    """Load manifest from JSON; fallback to discovery patterns."""
    p = Path(manifest_path)
    if p.exists():
        with open(p) as f:
            cfg = json.load(f)
        # Ensure each entry has expected keys
        for item in cfg:
            item.setdefault('name', item.get('strategy', ''))
            item.setdefault('instrument', item.get('instrument', ''))
            item.setdefault('timeframe', item.get('tf', ''))
            item.setdefault('default_params', item.get('params', {}))
            item.setdefault('adaptive_config', item.get('adaptive_config', {}))
        return cfg
    # fallback build from deploy config
    cfg_path = str(Path(__file__).parent / "execution" / "deploy_strategies_custom.json")
    with open(cfg_path) as f:
        deploy = json.load(f)
    result = []
    for item in deploy:
        result.append({
            "name": item.get("strategy", ""),
            "instrument": item.get("instrument", ""),
            "timeframe": item.get("tf", ""),
            "data_path": item.get("data_path"),
            "default_params": item.get("params", {}),
            "adaptive_config": item.get("adaptive_config", {}),
        })
    return result


def write_summary(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    base = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": {}}
    for r in results:
        st = r.get("strategy", "unknown")
        base["results"][st] = r
        # per-strategy JSON
        with open(os.path.join(out_dir, f"{st.replace('/', '_')}_result.json"), "w") as f:
            json.dump(r, f, indent=2, default=str)
    # CSV summary with full schema
    import csv
    rows = []
    for r in results:
        status = r.get("status", "UNKNOWN")
        phase1 = r.get("phase1") or {}
        phase2 = r.get("phase2")
        allocator = r.get("allocator", {})
        # Choose metrics - prefer phase2 if passed, else phase1
        if phase2 and phase2.get("passed"):
            best_metrics = phase2.get("best_metrics", {})
            source_phase = "phase2"
        elif phase1 and phase1.get("passed"):
            best_metrics = phase1.get("best_metrics", {})
            source_phase = "phase1"
        else:
            best_metrics = phase1.get("best_metrics", {}) if phase1 else {}
            source_phase = "phase1"

        # Normalize metric keys across phase outputs
        final_value = best_metrics.get("final_value_oos", best_metrics.get("final_value", 1.0))
        ret = best_metrics.get("return", None)
        if ret is None:
            ret = float(final_value) - 1.0 if final_value is not None else 0.0

        sharpe = best_metrics.get("sharpe", best_metrics.get("sharpe_oos", 0.0))
        trades = best_metrics.get("trades", best_metrics.get("trades_oos", 0))

        # Build fallback label if phase2 failed
        rejection = r.get("rejection_reason")
        if status == "FAIL_PHASE2" and phase1.get("passed"):
            rejection = "Phase2 failed - used Phase1 result"

        rows.append({
            "strategy": r.get("strategy", "unknown"),
            "instrument": r.get("instrument", ""),
            "timeframe": r.get("timeframe", ""),
            "status": status,
            "adaptive": r.get("adaptive_mode", False),
            "phase1_passed": phase1.get("passed", False) if isinstance(phase1, dict) else False,
            "phase2_passed": phase2.get("passed", False) if isinstance(phase2, dict) else False,
            "source_phase": source_phase,
            "return": ret,
            "sharpe": sharpe,
            "calmar": best_metrics.get("calmar", 0.0),
            "max_dd": best_metrics.get("max_drawdown", 0.0),
            "trades": trades,
            "win_rate": best_metrics.get("win_rate", 0.0),
            "payoff_ratio": best_metrics.get("payoff_ratio", 0.0),
            "kelly_fraction": best_metrics.get("kelly_fraction", 0.0),
            "final_risk_pct": allocator.get("final_risk_pct", 0.0),
            "rejection_reason": rejection,
            "timestamp": r.get("timestamp", ""),
        })
    csv_path = os.path.join(out_dir, "batch_summary.csv")
    fieldnames = [
        "strategy", "instrument", "timeframe", "status", "adaptive", 
        "phase1_passed", "phase2_passed", "source_phase",
        "return", "sharpe", "calmar", "max_dd", "trades", "win_rate",
        "payoff_ratio", "kelly_fraction", "final_risk_pct", 
        "rejection_reason", "timestamp"
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    # Write leaderboard snapshot
    sorted_rows = sorted(rows, key=lambda x: x.get("sharpe", 0), reverse=True)
    with open(os.path.join(out_dir, "leaderboard.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted_rows)


def main(workers=None, phase1_only=False):
    workdir = Path(__file__).parent.resolve()
    manifest = discover_strategies(workdir / "execution" / "strategy_manifest.json")
    if not workers:
        workers = min(8, max(2, os.cpu_count() or 1))

    task_args = [(it, manifest_cfg, str(workdir)) for it, manifest_cfg in zip(manifest, cycle(manifest))]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker_task, a): a for a in task_args}
        for f in as_completed(futures):
            try:
                r = f.result(timeout=360)
                results.append(r)
            except Exception as e:
                s = futures[f]
                results.append({"strategy": s[0]["name"], "status": "EXCEPTION", "error": str(e), "phase1": {"passed": False}, "phase2": None, "allocator": {"final_risk_pct": 0.0}})
    write_summary(results, workdir / "backtest_results")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--phase1-only", action="store_true")
    args = parser.parse_args()
    main(workers=args.workers, phase1_only=args.phase1_only)