#!/usr/bin/env python3
"""
Normalize and Score Ideas
Reads idea_queue.jsonl, deduplicates, scores, and writes registry + CSV.
"""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

WORKSPACE = Path("/Users/lich/trading-system")
QUEUE_FILE = WORKSPACE / "reports/research/idea_queue.jsonl"
REGISTRY_FILE = WORKSPACE / "reports/research/idea_registry.json"
SCORES_FILE = WORKSPACE / "reports/research/idea_scores.csv"


def load_queue() -> List[Dict]:
    ideas = []
    if not QUEUE_FILE.exists():
        return ideas
    with open(QUEUE_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                ideas.append(json.loads(line))
    return ideas


def load_registry() -> Dict:
    if REGISTRY_FILE.exists():
        with open(REGISTRY_FILE, "r") as f:
            return json.load(f)
    return {"version": "1.0", "updated_at": None, "ideas": []}


def canonical_signature(idea: Dict) -> str:
    # Use structural fields: family + indicators + entry + exit + instruments + regime
    # More robust than just using title
    family = idea.get("family", "unknown")
    timeframe = ",".join(sorted(idea.get("timeframe", [])))
    # Indicators: name + key params
    indicators = ",".join(sorted([
        i.get("name", "") + "(" + ",".join(str(v) for v in i.get("params", {}).values()) + ")"
        for i in idea.get("indicators", [])
    ]))
    entry = " ".join(idea.get("entry_rules", []))[:80]
    exit_ = " ".join(idea.get("exit_rules", []))[:80]
    instruments = ",".join(sorted(idea.get("instrument_universe", [])))
    return f"{family}|{timeframe}|{indicators}|{entry}|{exit_}|{instruments}".lower()


def score_idea(idea: Dict, existing_signatures: set) -> Dict:
    # Novelty (0-3)
    sig = canonical_signature(idea)
    novelty = 0 if sig in existing_signatures else 3

    # Simplicity (0-2)
    n_indicators = len(idea.get("indicators", []))
    simplicity = 2 if n_indicators <= 3 else (1 if n_indicators <= 4 else 0)

    # Testability (0-2)
    timeframes = idea.get("timeframe", [])
    has_good_tf = any(tf in ["H4", "D", "D1", "4H"] for tf in timeframes)
    has_rules = bool(idea.get("entry_rules")) and bool(idea.get("exit_rules"))
    testability = 2 if (has_good_tf and has_rules) else (1 if has_rules else 0)

    # Deployability (0-2)
    instruments = idea.get("instrument_universe", [])
    deployability = 2 if len(instruments) > 0 else 1

    # Edge clarity (0-1)
    why_edge = idea.get("why_edge", "")
    edge = 1 if len(why_edge.split()) >= 8 else 0

    total = novelty + simplicity + testability + deployability + edge

    if total >= 7.0:
        status = "PENDING_MANUAL_APPROVAL"
    elif total >= 5.5:
        status = "HOLD"
    else:
        status = "REJECTED_PRE_CODING"

    return {
        "novelty_score": novelty,
        "simplicity_score": simplicity,
        "testability_score": testability,
        "deployability_score": deployability,
        "edge_clarity_score": edge,
        "total_score": total,
        "status": status,
        "canonical_signature": sig,
    }


def write_registry(registry: Dict):
    registry["updated_at"] = datetime.now(timezone.utc).isoformat()
    with open(REGISTRY_FILE, "w") as f:
        json.dump(registry, f, indent=2)


def write_scores_csv(ideas: List[Dict]):
    with open(SCORES_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "idea_id", "discovered_at", "family", "timeframe",
            "novelty_score", "simplicity_score", "testability_score",
            "deployability_score", "edge_clarity_score", "total_score", "status"
        ])
        for idea in ideas:
            writer.writerow([
                idea.get("idea_id"),
                idea.get("discovered_at"),
                idea.get("family"),
                ",".join(idea.get("timeframe", [])),
                idea.get("novelty_score"),
                idea.get("simplicity_score"),
                idea.get("testability_score"),
                idea.get("deployability_score"),
                idea.get("edge_clarity_score"),
                idea.get("total_score"),
                idea.get("status"),
            ])


def run():
    queue_ideas = load_queue()
    registry = load_registry()

    existing_signatures = set(
        i.get("canonical_signature") for i in registry.get("ideas", []) if i.get("canonical_signature")
    )
    existing_ids = set(i.get("idea_id") for i in registry.get("ideas", []))

    new_count = 0
    for idea in queue_ideas:
        idea_id = idea.get("idea_id")
        if not idea_id or idea_id in existing_ids:
            continue

        scores = score_idea(idea, existing_signatures)
        idea.update(scores)
        idea["status"] = "SCORED"

        registry["ideas"].append(idea)
        existing_signatures.add(scores["canonical_signature"])
        existing_ids.add(idea_id)
        new_count += 1

    write_registry(registry)
    write_scores_csv(registry["ideas"])

    print(f"Processed {new_count} new ideas")
    print(f"Total registry size: {len(registry['ideas'])}")


if __name__ == "__main__":
    run()
