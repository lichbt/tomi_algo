#!/usr/bin/env python3
"""
Promote Approved Ideas
Converts approved ideas into coding specs and updates the execution manifest.
"""
import json
from pathlib import Path

WORKSPACE = Path("/Users/lich/trading-system")
APPROVAL_FILE = WORKSPACE / "reports/research/approval_queue.json"
MANIFEST_FILE = WORKSPACE / "execution/research_manifest.json"
APPROVED_SPECS_DIR = WORKSPACE / "reports/research/approved_specs"

MIN_SCORE = 7.0


def build_spec(idea):
    """Create a spec dict from an approved idea."""
    family = idea.get("family", "breakout")

    # Placeholder param guesses
    default_params = {}
    if family == "breakout":
        default_params = {
            "donchian_period": 20,
            "volume_sma_period": 20,
            "atr_period": 14,
            "atr_stop_mult": 2.0
        }
    elif family == "mean_reversion":
        default_params = {
            "rsi_period": 14,
            "oversold": 30,
            "overbought": 70
        }
    elif family == "volatility":
        default_params = {
            "bb_period": 20,
            "bb_std": 2.0,
            "squeeze_length": 20
        }
    elif family == "structure":
        default_params = {
            "entry_period": 20,
            "threshold_mult": 1.0
        }
    elif family == "regime":
        default_params = {
            "lookback": 50,
            "threshold": 0.5
        }

    spec = {
        "idea_id": idea.get("idea_id"),
        "strategy_name": f"research_{idea.get('idea_id')}",
        "family": family,
        "instrument": idea.get("instrument_universe", [])[:1],
        "timeframe": idea.get("timeframe", ["H4"])[0],
        "data_path": f"data/{idea.get('instrument_universe', ['XAU'])[0]}_H4.parquet",
        "default_params": default_params,
        "adaptive_config": {
            "gate": {
                "min_sharpe": 0.3,
                "min_trades": 40,
                "min_oos_is_ratio": 0.4
            }
        },
        "source_idea_id": idea.get("idea_id")
    }
    return spec


def run():
    if not APPROVAL_FILE.exists():
        print("Approval queue not found")
        return

    with open(APPROVAL_FILE, "r") as f:
        approval = json.load(f)

    registry = json.loads(
        (WORKSPACE / "reports/research/idea_registry.json").read_text()
    ) if (WORKSPACE / "reports/research/idea_registry.json").exists() else {"ideas": []}

    specs = []
    for cand in approval.get("candidates", []):
        idea_id = cand["idea_id"]
        idea = next((i for i in registry.get("ideas", []) if i.get("idea_id") == idea_id), None)
        if not idea:
            continue
        if idea.get("total_score", 0) < MIN_SCORE:
            continue

        spec = build_spec(idea)
        specs.append(spec)

        # Update status in registry
        for entry in registry["ideas"]:
            if entry["idea_id"] == idea_id:
                entry["status"] = "APPROVED"
                break

    # Write specs
    APPROVED_SPECS_DIR.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        spec_file = APPROVED_SPECS_DIR / f"{spec['idea_id']}.json"
        spec_file.write_text(json.dumps(spec, indent=2))
        print(f"Wrote spec: {spec_file.name}")

    # Update manifest
    now = json.loads(json.dumps({"ideas": []}))  # avoid reference
    with open(MANIFEST_FILE, "r") as f:
        try:
            manifest = json.load(f)
        except json.JSONDecodeError:
            manifest = []

    manifest.extend(specs)
    with open(MANIFEST_FILE, "w") as f:
        json.dump(manifest, f, indent=2)

    # Write updated registry
    with open(WORKSPACE / "reports/research/idea_registry.json", "w") as f:
        json.dump(registry, f, indent=2)

    print(f"Generated {len(specs)} specs and updated manifest")


if __name__ == "__main__":
    run()
