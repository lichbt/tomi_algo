# Manual Idea Entry

Add solid trading strategy ideas directly into the approval queue for manual review.

## Format
Append a JSON object (one per line) to `/Users/lich/trading-system/reports/research/idea_queue.jsonl`:

```json
{
  "idea_id": "2026-04-17-manual-donchian-volume-breakout",
  "discovered_at": "2026-04-17T16:50:00+07:00",
  "source_url": "manual:user-input",
  "title": "Donchian Volume Breakout — H4",
  "summary": "Classic breakout with volume confirmation on 20-bar Donchian.",
  "indicators": [
    {"name": "Donchian", "params": {"lookback": 20}},
    {"name": "SMA_Volume", "params": {"period": 20}},
    {"name": "ATR", "params": {"period": 14}}
  ],
  "entry_rules": [
    "close > upper_donchian AND volume > sma_volume * 1.2"
  ],
  "exit_rules": [
    "close < mid_donchian OR trailing_atr(high, 2*ATR)"
  ],
  "risk_rules": [
    "max 1 trade per instrument",
    "ATR-based stop, 2x ATR trail"
  ],
  "instrument_universe": ["BTC_USD", "XAU_USD"],
  "timeframe": ["H4"],
  "regime": ["trend", "breakout"],
  "why_edge": "Volume confirmation reduces false breakouts; Donchian captures sustained moves.",
  "failure_mode": "Whipsaws in range-bound markets; mitigate with ATR filter.",
  "pseudocode": "if close > upper_donchian and volume > sma_vol * 1.2: long\nif close < mid_donchian or atr_trailing_stop: exit",
  "family": "breakout",
  "status": "NEW"
}
```

## Scoring notes
- This template yields a total_score of 7+ (novelty 3, simplicity 2, testability 2, deployability 2, edge 1)
- `family` should map to one of: trend, mean_reversion, volatility, structure, breakout, regime

## Quick add (one-liner)
echo '<json_line>' >> /Users/lich/trading-system/reports/research/idea_queue.jsonl

After appending, run:
  python3 research/processors/normalize_and_score.py
  python3 research/processors/build_approval_queue.py
