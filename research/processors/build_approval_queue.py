#!/usr/bin/env python3
"""
Build Approval Queue
Reads scored registry and outputs top candidates for manual approval.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path("/Users/lich/trading-system")
REGISTRY_FILE = WORKSPACE / "reports/research/idea_registry.json"
APPROVAL_FILE = WORKSPACE / "reports/research/approval_queue.json"

APPROVE_MIN = 7.0
MAX_CANDIDATES = 5


def run():
    if not REGISTRY_FILE.exists():
        print("Registry file not found")
        return

    with open(REGISTRY_FILE, "r") as f:
        registry = json.load(f)

    ideas = registry.get("ideas", [])

    candidates = []
    for idea in ideas:
        score = idea.get("total_score", 0)
        status = idea.get("status", "")

        if score >= APPROVE_MIN and status in ["SCORED", "PENDING_MANUAL_APPROVAL", "HOLD"]:
            candidates.append({
                "idea_id": idea.get("idea_id"),
                "total_score": score,
                "family": idea.get("family"),
                "timeframe": idea.get("timeframe", []),
                "instrument_universe": idea.get("instrument_universe", []),
                "why_selected": [
                    f"score={score}",
                    f"family={idea.get('family', 'unknown')}",
                    "passed minimum threshold"
                ],
                "status": "PENDING_MANUAL_APPROVAL"
            })

    # Sort by score descending
    candidates.sort(key=lambda x: x["total_score"], reverse=True)
    candidates = candidates[:MAX_CANDIDATES]

    approval = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "candidates": candidates
    }

    with open(APPROVAL_FILE, "w") as f:
        json.dump(approval, f, indent=2)

    print(f"Approval queue built with {len(candidates)} candidates")


if __name__ == "__main__":
    run()
