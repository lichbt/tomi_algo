#!/usr/bin/env python3
"""
Internet Research Collector
Performs searches and collects trading ideas from multiple sources.
"""
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Optional

WORKSPACE = Path("/Users/lich/trading-system")
QUEUE_FILE = WORKSPACE / "reports/research/idea_queue.jsonl"
REJECT_PATTERNS = [
    "martingale", "grid", "averaging", "repaint", "hedge", "gale",
    "surefire", "100% winning", "no drawdown", "double up", "x3", "x10",
]
MAX_INDICATORS = 4
MIN_TIMEFRAME = ["H4", "D", "D1", "4H"]


def should_reject(idea: Dict) -> Optional[str]:
    text = json.dumps(idea).lower()
    for p in REJECT_PATTERNS:
        if p in text:
            return f"rejected: contains '{p}'"
    if len(idea.get("indicators", [])) > MAX_INDICATORS:
        return "rejected: too many indicators"
    tf = idea.get("timeframe", [])
    if tf and not any(t in MIN_TIMEFRAME for t in tf):
        return "rejected: no H4/D1 timeframe"
    return None


def gen_idea_id(title: str, ts: str) -> str:
    date = ts[:10]
    slug = title.lower().replace(" ", "-")[:20]
    return f"{date}-{slug}"


def log_research(msg: str):
    log = WORKSPACE / "reports/research/research_log.md"
    entry = f"\n### {datetime.now(timezone.utc).isoformat()}\n- {msg}"
    with open(log, "a") as f:
        f.write(entry)


def search_curl(keywords: List[str], max_per: int = 5) -> List[Dict]:
    """Fallback: use curl to fetch raw HTML via jina.ai summarizer."""
    ideas = []
    for kw in keywords:
        encoded = kw.replace(" ", "+")
        url = f"https://r.jina.ai/http://www.google.com/search?q={encoded}"
        out = os.popen(f"curl -s --max-time 10 '{url}' 2>/dev/null | head -c 3000").read()
        if out:
            ideas.append({
                "title": f"Search result: {kw[:30]}",
                "source_url": f"https://google.com/search?q={encoded}",
                "summary": out[:400],
                "discovered_at": datetime.now(timezone.utc).isoformat(),
                "indicators": [],
                "entry_rules": [],
                "exit_rules": [],
                "timeframe": ["H4"],
                "instrument_universe": ["BTC_USD", "XAU_USD"],
                "risk_rules": [],
                "regime": ["trend"],
                "why_edge": "auto-extracted via search",
                "failure_mode": "unknown",
                "pseudocode": "",
            })
    return ideas


def collect_from_sources() -> List[Dict]:
    """Collect from defined sources."""
    tradingview_queries = [
        "site:tradingview.com RSI mean reversion strategy H4",
        "site:tradingview.com Bollinger squeeze breakout strategy",
        "site:tradingview.com donchian channel volume breakout",
    ]
    blog_queries = [
        "best trading strategy 2025 site:blog",
        "quant trading strategy site:medium.com",
    ]
    github_queries = [
        "rsi mean reversion python trading strategy",
        "macd crossover algorithmic trading",
    ]
    
    all_keywords = tradingview_queries + blog_queries + github_queries
    return search_curl(all_keywords)


def run_daily():
    ideas = collect_from_sources()
    today = datetime.now(timezone.utc).isoformat()
    new_count = 0
    for idea in ideas:
        idea["discovered_at"] = today
        idea["idea_id"] = gen_idea_id(idea["title"], today)
        idea["status"] = "NEW"
        if should_reject(idea):
            continue
        with open(QUEUE_FILE, "a") as f:
            f.write(json.dumps(idea) + "\n")
        new_count += 1
        log_research(f"Collected {idea['idea_id']}")
    print(f"Daily research: collected {new_count} ideas")


if __name__ == "__main__":
    run_daily()