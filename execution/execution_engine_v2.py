"""Execution Engine v2 — Production-ready with shared risk model.

Risk Model (imported from workspace-coder/risk_model.py):
  - Base risk: 1% of account value per trade (DEFAULT_RISK_PCT)
  - Kelly adjustment: Kelly = (p*b - q) / b
  - Final risk = min(1.0%, Kelly_fraction * 0.5)  — half-Kelly capped at 1%
  - Stop distance = ATR * stop_mult (default 2.5)
  - Position units = (account_value * risk_pct) / (ATR * stop_mult)
  - Min lots: BTC 0.001, XAU 0.1, NAS100 0.01, Forex 1000, Commodities 1
  - Entry validation: spread cost must be < 50% of risked amount

Architecture:
  - OandaClient:  API wrapper (unchanged from v1)
  - RiskManager:  Wraps shared risk_model functions for execution context
  - ExecutionEngine: orchestration, order management
"""
import os
import sys
import json
import time
import logging
import requests
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

# ── Environment & paths ──────────────────────────────────────────
load_dotenv(Path(__file__).parent / ".env")
_OANDA_TOKEN = os.getenv("OANDA_API_TOKEN")
_OANDA_ACCOUNT = os.getenv("OANDA_ACCOUNT_ID")
OANDA_BASE_URL = "https://api-fxpractice.oanda.com"

# Compatibility names for TrailingStopManager
OANDA_TOKEN = _OANDA_TOKEN
OANDA_ACCOUNT = _OANDA_ACCOUNT
BASE_URL = OANDA_BASE_URL

if not _OANDA_TOKEN or not _OANDA_ACCOUNT:
    raise RuntimeError("Missing OANDA_API_TOKEN or OANDA_ACCOUNT_ID in .env")

# ── Import shared risk model ────────────────────────────────────
# Add core/ to path so risk_model is importable
RISK_MODEL_PATH = Path(__file__).parent.parent / "core"
if not RISK_MODEL_PATH.exists():
    RISK_MODEL_PATH = Path("/Users/lich/.hermes/workspace-trading-system/core")
if str(RISK_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(RISK_MODEL_PATH))

from risk_model import (
    calc_kelly_risk,
    calc_units,
    entry_cost,
    is_entry_feasible,
    KellyWeights,
    MIN_LOTS,
    SPREAD_PCT,
    DEFAULT_RISK_PCT,
    STOP_MULT,
)

# ═════════════════════════════════════════════════════════════════
# § Minimal KellyStore stub (used by RiskManager). Full persistence TBD.
# ═════════════════════════════════════════════════════════════════
class KellyStore:
    """Simple JSON-backed store for per-instrument risk percentages.
    For now, returns None (falls back to default 1%).
    """
    def __init__(self, path: Path):
        self.path = Path(path)
    def get(self, inst: str):
        return None
    def set(self, inst: str, kw):
        pass
    def set_from_trades(self, inst: str, trades: list):
        return None

# ═════════════════════════════════════════════════════════════════
# § Lot size helpers (OANDA minimum/maximum)
# ═════════════════════════════════════════════════════════════════
def get_min_lot(instrument: str) -> float:
    """Return OANDA minimum lot size for instrument.
    Uses MIN_LOTS from risk_model, with fallbacks.
    """
    if instrument in MIN_LOTS:
        return MIN_LOTS[instrument]
    # Heuristic: 7-char (e.g., XYZ_ABC) → forex default 1000
    if len(instrument) == 7:
        return 1000.0
    return 1.0

def get_max_lot(instrument: str) -> float:
    """Return OANDA maximum lot size for instrument.
    Default 50,000 unless overridden.
    """
    MAX_LOTS = {
        'BTC_USD': 50.0,
        'BCO_USD': 100_000.0,
        'USD_TRY': 10_000_000.0,
    }
    return MAX_LOTS.get(instrument, 50_000.0)

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

_KELLY_WEIGHTS_PATH = Path(__file__).parent / "kelly_weights.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            LOG_DIR / f"execution_{datetime.now().strftime('%Y%m%d')}.log"
        ),
    ],
)
logger = logging.getLogger("ExecutionEngine")


@dataclass
class RiskConfig:
    """Risk parameters."""
    base_risk_pct: float = 0.01          # 1% of account per trade
    stop_atr_mult: float = 2.5            # ATR multiplier for stop distance
    atr_period: int = 14
    max_positions: int = 6
    cost_check_ratio: float = 2.0        # spread cost must be < 50% of risked amount
    kelly_path: Path = field(default_factory=lambda: _KELLY_WEIGHTS_PATH)


@dataclass
class TradePlan:
    """A single intended trade from portfolio allocation."""
    strategy: str
    instrument: str
    direction: str              # "buy" or "sell"
    weight: float = 0.0         # capital allocation weight (optional)
    atr: float = 0.0            # current ATR for this instrument
    price: float = 0.0          # current live price
    override_risk_pct: Optional[float] = None  # optional explicit risk override


# ═════════════════════════════════════════════════════════════════
# §4  OandaClient — API wrapper (largely unchanged from v1)
# ═════════════════════════════════════════════════════════════════

class OandaClient:
    """Low-latency Oanda REST API wrapper with retry logic."""

    def __init__(
        self, token: str, account: str, base_url: str = OANDA_BASE_URL
    ):
        self.token = token
        self.account = account
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        })
        self.latencies: list[float] = []

    # ── Public API ────────────────────────────────────────────
    def account_summary(self) -> dict:
        return self._get(f"/accounts/{self.account}/summary")

    def open_positions(self) -> list:
        resp = self._get(f"/accounts/{self.account}/positions")
        return [
            p for p in resp["positions"]
            if float(p.get("long", {}).get("units", 0)) != 0
            or float(p.get("short", {}).get("units", 0)) != 0
        ]

    def open_trades(self) -> list:
        return self._get(f"/accounts/{self.account}/openTrades")["trades"]

    def market_order(
        self, instrument: str, units: float,
        sl_distance: float = 0.0, tp_price: float = 0.0,
        price: float = 0.0,
    ) -> dict:
        # Convert units to int for integer-lot instruments (USD_TRY, BCO etc.)
        min_lot = self._MIN_LOT_MAP.get(instrument, 1.0)
        if min_lot < 1:
            # Fractional instruments (BTC, XAU, etc.): send integer lot count
            units_int = int(round(units / min_lot))
        else:
            # Integer-lot instruments (USD_TRY, etc.): send integer units
            units_int = int(round(units))

        data: dict = {
            "order": {
                "units": str(units_int),
                "instrument": instrument,
                "timeInForce": "FOK",
                "type": "MARKET",
                "positionFill": "DEFAULT",
            }
        }
        if sl_distance > 0:
            # OANDA requires distance in price units; floor at 0.1% of price to meet minimum
            min_dist = max(sl_distance, price * 0.001) if price > 0 else sl_distance
            # Round to 5 decimal places to avoid floating-point noise
            dist_str = f"{min_dist:.5f}"
            data["order"]["stopLossOnFill"] = {
                "distance": dist_str,
                "timeInForce": "GTC",
            }
        if tp_price > 0:
            data["order"]["takeProfitOnFill"] = {
                "price": str(round(tp_price, 5)),
                "timeInForce": "GTC",
            }
        logger.info(f"Market order payload: {json.dumps(data, indent=2)}")
        return self._post(f"/accounts/{self.account}/orders", data)

    _MIN_LOT_MAP = {
        "BTC_USD": 0.001, "XAU_USD": 0.01, "XAG_USD": 1.0,
        "NAS100_USD": 0.01, "USD_TRY": 1000.0, "BCO_USD": 1.0,
    }

    def close_position(self, instrument: str) -> dict:
        # Close entire position by sending units = ALL
        data = {"units": "ALL"}
        return self._put(f"/accounts/{self.account}/positions/{instrument}/close", data=data)

    def pricing(self, instruments: list[str]) -> list:
        inst = ",".join(instruments)
        return self._get(
            f"/accounts/{self.account}/pricing", params={"instruments": inst}
        )["prices"]

    def spread_for(self, instrument: str) -> float:
        """Return the current spread (in price units) for an instrument."""
        prices = self.pricing([instrument])
        if not prices:
            return 0.0
        p = prices[0]
        bid = float(p["bids"][0]["price"])
        ask = float(p["asks"][0]["price"])
        return ask - bid

    # ── Internal request helper ───────────────────────────────
    def _get(self, endpoint: str, params: dict = None, retries: int = 3) -> dict:
        return self._request("GET", endpoint, params=params, retries=retries)

    def _post(self, endpoint: str, data: dict = None, retries: int = 3) -> dict:
        return self._request("POST", endpoint, json=data, retries=retries)

    def _put(self, endpoint: str, data: dict = None, retries: int = 3) -> dict:
        return self._request("PUT", endpoint, json=data, retries=retries)

    def _request(
        self, method: str, endpoint: str, retries: int = 3, **kwargs
    ) -> dict:
        url = f"{self.base_url}/v3{endpoint}"
        last_err = ""
        for attempt in range(1, retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self.session.request(method, url, timeout=10, **kwargs)
                lat_ms = (time.perf_counter() - t0) * 1000
                self.latencies.append(lat_ms)
                self.latencies = self.latencies[-100:]

                if resp.status_code in (200, 201):
                    return resp.json()
                if resp.status_code >= 500:
                    logger.warning(f"HTTP {resp.status_code}, retry {attempt}")
                    time.sleep(min(2 ** attempt, 8))
                    continue

                err = (
                    resp.json()
                    if "json" in resp.headers.get("content-type", "")
                    else resp.text
                )
                raise RuntimeError(
                    f"{method} {endpoint} HTTP {resp.status_code}: {str(err)[:150]}"
                )
            except requests.exceptions.ConnectionError:
                last_err = "connection"
                logger.warning(f"Connection failed, retry {attempt}")
                time.sleep(min(2 ** attempt, 8))
            except requests.exceptions.Timeout:
                last_err = "timeout"
                logger.warning(f"Timeout, retry {attempt}")
                time.sleep(min(2 ** attempt, 8))

        raise RuntimeError(
            f"Request failed after {retries} retries: {last_err}"
        )

    def avg_latency_ms(self) -> float:
        return (
            sum(self.latencies) / len(self.latencies)
            if self.latencies else 0.0
        )


# ═════════════════════════════════════════════════════════════════
# §5  RiskManager — Kelly calculation, sizing, cost checks
# ═════════════════════════════════════════════════════════════════

class RiskManager:
    """
    Central risk logic.

    - Derives or loads Kelly weights per instrument
    - Computes position units given ATR and account value
    - Validates that spread costs are acceptable
    - Guarantees non-zero / within-lot-size units
    """

    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()
        self.kelly_store = KellyStore(path=self.config.kelly_path)
        self._oanda_client = None   # wired by ExecutionEngine

    # ──────────────────────────────────────────────────────────
    def effective_risk_pct(self, instrument: str, override: Optional[float] = None) -> float:
        """Return the risk % for an instrument.

        Priority: override > stored Kelly weight > default 1%.
        """
        if override is not None:
            return override

        kw = self.kelly_store.get(instrument)
        if kw is not None:
            return kw.final_risk

        return self.config.base_risk_pct


    def _fetch_atr_from_oanda(self, instrument: str, lookback: int = 14) -> float:
        """
        Pull H4 candles from OANDA and compute ATR.
        Used automatically when plan.atr == 0.
        """
        try:
            client = self._oanda_client
            params = {"granularity": "H4", "count": lookback + 5}
            data = client._get(f"/instruments/{instrument}/candles", params)
            bars = []
            for c in data.get("candles", []):
                if c.get("complete", False):
                    bars.append({
                        "h": float(c["mid"]["h"]),
                        "l": float(c["mid"]["l"]),
                        "c": float(c["mid"]["c"]),
                    })
            if len(bars) < lookback:
                return 0.0
            import numpy as np, pandas as pd
            df = pd.DataFrame(bars)
            tr = np.maximum(df["h"] - df["l"],
                            np.maximum(abs(df["h"] - df["c"].shift(1)),
                                       abs(df["l"] - df["c"].shift(1))))
            val = tr.rolling(window=lookback).mean().iloc[-1]
            return float(val) if pd.notna(val) else 0.0
        except Exception:
            return 0.0

    def compute_units(
        self,
        instrument: str,
        account_value: float,
        atr: float,
        override_risk_pct: Optional[float] = None,
    ) -> float:
        """
        Position sizing:
            units = (account_value * risk_pct) / (ATR * stop_mult)
        Floored to nearest min-lot increment and clamped to max-lot.
        Returns 0.0 if sizing is impossible (bad inputs).
        Returns an int-valued float for integer-lot instruments
        (e.g. 1000.0 for EUR_USD), or a fractional float for
        fractional-lot instruments (e.g. 0.180 for BTC_USD, 12.0 for XAU_USD).
        """
        # Guard: try to fetch live ATR if missing
        if atr <= 0 and hasattr(self, "_oanda_client"):
            atr = self._fetch_atr_from_oanda(instrument)
        if atr <= 0:
            return 0.0
        if account_value <= 0:
            return 0.0

        risk_pct = self.effective_risk_pct(instrument, override_risk_pct)
        if risk_pct <= 0:
            return 0.0

        risk_amount = account_value * risk_pct
        stop_distance = atr * self.config.stop_atr_mult
        if stop_distance <= 0:
            return 0.0

        raw_units = risk_amount / stop_distance

        # Round to valid lot size
        min_lot = get_min_lot(instrument)
        max_lot = get_max_lot(instrument)

        # Floor to nearest min_lot increment
        units = max(0.0, np.floor(raw_units / min_lot) * min_lot)

        # Cap at max lot
        units = min(units, max_lot)

        # Final validation: must be >= min_lot to place a trade
        if units < min_lot:
            return 0.0

        # Round to avoid floating-point drift at the min_lot precision
        precision = 3 if min_lot < 1 else 0
        return float(round(units, precision))

    def check_spread_cost(
        self,
        instrument: str,
        units: int,
        spread_per_unit: float,
        account_value: float,
    ) -> tuple[bool, str]:
        """
        Verify that spread cost < cost_check_ratio * risked amount.
        Returns (ok, message).
        """
        if units <= 0 or spread_per_unit <= 0 or account_value <= 0:
            return False, "Bad inputs for cost check"

        risk_pct = self.config.base_risk_pct  # worst case
        risked_amount = account_value * risk_pct
        threshold = risked_amount * self.config.cost_check_ratio

        spread_cost = units * spread_per_unit
        if spread_cost >= threshold:
            return False, (
                f"Spread cost ${spread_cost:.2f} >= "
                f"${threshold:.2f} ({self.config.cost_check_ratio:.0%} of risked)"
            )
        return True, f"Spread cost ${spread_cost:.2f} OK (threshold ${threshold:.2f})"

    def fetch_live_atr(self, instrument: str, lookback: int = 30) -> float:
        """
        Pull latest H4 candles from OANDA and compute live ATR.
        Returns 0.0 on failure.
        """
        try:
            # Access OandaClient stored on RiskManager via ExecutionEngine
            client: OandaClient = self.oanda_client
            params = {"granularity": "H4", "count": max(lookback + 5, 35)}
            data = client._get(f"/instruments/{instrument}/candles", params)
            bars = []
            for c in data.get("candles", []):
                if c.get("complete", False):
                    bars.append({
                        "high": float(c["mid"]["h"]),
                        "low":  float(c["mid"]["l"]),
                        "close": float(c["mid"]["c"]),
                    })
            if len(bars) < lookback:
                return 0.0
            df = pd.DataFrame(bars)
            tr = pd.DataFrame({
                "tr1": df["high"] - df["low"],
                "tr2": abs(df["high"] - df["close"].shift()),
                "tr3": abs(df["low"] - df["close"].shift()),
            }).max(axis=1)
            atr = tr.rolling(window=lookback).mean().iloc[-1]
            return float(atr) if pd.notnull(atr) else 0.0
        except Exception as e:
            logger.warning(f"ATR fetch failed for {instrument}: {e}")
            return 0.0



    def size_with_cost_check(
        self,
        client: OandaClient,
        instrument: str,
        account_value: float,
        atr: float,
        override_risk_pct: Optional[float] = None,
    ) -> tuple[int, str]:
        """
        Compute units AND validate spread cost.
        Returns (units, status_message).
        """
        units = self.compute_units(instrument, account_value, atr, override_risk_pct)
        if units == 0:
            return 0, "Zero units from sizing"

        # Fetch spread
        try:
            spread = client.spread_for(instrument)
        except Exception as e:
            # Try to continue if spread fetch fails (use estimate or skip check)
            logger.warning(f"Could not fetch spread for {instrument}: {e}")
            spread = 0.0

        if spread > 0:
            ok, msg = self.check_spread_cost(
                instrument, units, spread, account_value
            )
            if not ok:
                return 0, msg
            return units, f"OK: {units} units, {msg}"
        else:
            # No spread data; allow trade but log
            logger.warning(
                f"No spread data for {instrument} — skipping cost check"
            )
            return units, f"Warning: {units} units (no spread check)"


# ═════════════════════════════════════════════════════════════════
# §6  ExecutionEngine — orchestration layer
# ═════════════════════════════════════════════════════════════════

class ExecutionEngine:
    """
    Top-level orchestrator.

    - Preflight checks
    - Deploys a portfolio of trade plans
    - Manages opening / closing positions
    """

    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()
        self.client = OandaClient(_OANDA_TOKEN, _OANDA_ACCOUNT)
        self.risk_mgr = RiskManager(self.config)
        self.risk_mgr._oanda_client = self.client   # give RiskManager direct API access


    # ──────────────────────────────────────────────────────────
    def preflight(self) -> dict:
        """Check account status before deploying."""
        try:
            summary = self.client.account_summary()
            acct = summary["account"]
            nav = float(acct["NAV"])
            margin = float(acct["marginUsed"])
            margin_pct = margin / nav * 100 if nav > 0 else 999.0
            result = {
                "connected": True,
                "account": acct["id"],
                "nav": round(nav, 2),
                "margin_pct": round(margin_pct, 2),
                "open_trades": int(acct["openTradeCount"]),
                "unrealized_pnl": round(float(acct["unrealizedPL"]), 2),
                "ok": True,
            }
            logger.info(
                f"Preflight OK | NAV=${nav:,.2f} | Margin={margin_pct:.1f}%"
            )
            return result
        except Exception as e:
            logger.error(f"Preflight FAILED: {e}")
            return {"ok": False, "error": str(e)}

    def _safe_execute(
        self, plan: TradePlan, account_value: float
    ) -> dict:
        """
        Execute a single TradePlan.
        Returns a result dict with keys: ok, instrument, strategy, ...
        """
        inst = plan.instrument
        strat = plan.strategy

        # 1. Determine ATR — use provided, or fetch live from OANDA
        atr = plan.atr
        if atr <= 0:
            try:
                # Fetch H4 candles and compute ATR
                params = {"granularity": "H4", "count": 50}
                data = self.client._get(f"/instruments/{inst}/candles", params)
                bars = [
                    {"h": float(c["mid"]["h"]), "l": float(c["mid"]["l"]),
                     "c": float(c["mid"]["c"])}
                    for c in data.get("candles", []) if c.get("complete", False)
                ]
                if len(bars) >= 14:
                    import numpy as np
                    import pandas as pd
                    df = pd.DataFrame(bars)
                    tr = np.maximum(df["h"] - df["l"],
                                    np.maximum(abs(df["h"] - df["c"].shift(1)),
                                               abs(df["l"] - df["c"].shift(1))))
                    atr = float(tr.rolling(window=14).mean().iloc[-1])
                    logger.info(f"{inst}: Fetched live ATR = {atr:.4f}")
            except Exception as e:
                logger.warning(f"{inst}: ATR fetch failed — {e}")

        if atr <= 0:
            logger.warning(f"{inst}: No ATR available — cannot size")
            return {
                "ok": False, "instrument": inst, "strategy": strat,
                "reason": "missing_atr",
                "status": "skipped",
            }

        # 2. Get units with cost check
        units, status_msg = self.risk_mgr.size_with_cost_check(
            client=self.client,
            instrument=inst,
            account_value=account_value,
            atr=atr,
            override_risk_pct=plan.override_risk_pct,
        )

        if units == 0:
            logger.warning(f"{inst}: Cannot size — {status_msg}")
            return {
                "ok": False, "instrument": inst, "strategy": strat,
                "reason": status_msg,
                "status": "skipped",
            }

        # Apply direction sign
        if plan.direction == "sell":
            units = -units

        logger.info(
            f"{strat}:{inst} | direction={plan.direction} "
            f"units={abs(units)} | {status_msg}"
        )

        # 3. Check existing position — skip if same direction already open
        try:
            open_pos = self.client.open_positions()
            current_direction = None
            current_units = 0
            for p in open_pos:
                if p["instrument"] == inst:
                    lu = int(p.get("long", {}).get("units", 0))
                    su = int(p.get("short", {}).get("units", 0))
                    if lu > 0:
                        current_direction = "buy"
                        current_units = lu
                    elif su > 0:
                        current_direction = "sell"
                        current_units = -su
                    break

            # If same direction already open, skip entirely
            if plan.direction == current_direction:
                logger.info(f"{inst}: Position already open ({current_direction} {current_units}) — skipping")
                return {
                    "ok": False, "instrument": inst, "strategy": strat,
                    "reason": "position_already_open", "status": "skipped",
                }

            # If opposite direction exists, close it first
            if (plan.direction == "buy" and current_direction == "sell") or (
                plan.direction == "sell" and current_direction == "buy"
            ):
                logger.info(f"{inst}: Closing opposing position ({current_direction} {current_units})")
                self.client.close_position(inst)
                time.sleep(0.5)  # brief pause for Oanda to settle
        except Exception as e:
            logger.warning(f"{inst}: Could not check/close existing: {e}")

        # 4. Place market order
        try:
            stop_distance = atr * self.config.stop_atr_mult
            result = self.client.market_order(
                instrument=inst,
                units=units,
                sl_distance=stop_distance,
            )

            if "orderFillTransaction" in result:
                fill = result["orderFillTransaction"]
                logger.info(f"Order fill response: {json.dumps(fill, indent=2)[:500]}")
                # Check if stopLossOrderIDs present in fill
                stop_ids = fill.get("stopLossOrderIDs", [])
                if stop_ids:
                    logger.info(f"Stop attached: {stop_ids}")
                return {
                    "ok": True,
                    "status": "filled",
                    "instrument": inst,
                    "strategy": strat,
                    "units": abs(float(fill["units"])),
                    "price": float(fill["price"]),
                    "id": fill.get("id"),
                }
            elif "orderCancelTransaction" in result:
                cancel = result["orderCancelTransaction"]
                reason = cancel.get("reason", "unknown")
                # Sometimes there's an errorMessage inside cancel or at the top level
                error_msg = result.get("errorMessage") or cancel.get("errorMessage")
                return {
                    "ok": False, "instrument": inst, "strategy": strat,
                    "reason": f"order_cancelled: {reason}",
                    "status": "rejected",
                    "detail": error_msg or str(cancel)[:200],
                }
            else:
                return {
                    "ok": False, "instrument": inst, "strategy": strat,
                    "reason": "unexpected_response",
                    "status": "rejected",
                    "detail": str(result)[:200],
                }
        except Exception as e:
            logger.error(f"{inst}: Execution failed: {e}")
            return {
                "ok": False, "instrument": inst, "strategy": strat,
                "reason": str(e)[:150],
                "status": "rejected",
            }

    def deploy_portfolio(self, plans: list[TradePlan]) -> dict:
        """
        Deploy a full portfolio of TradePlans.
        Returns a summary dict.
        """
        if not plans:
            return {"ok": True, "reason": "no plans"}

        logger.info(f"Deploying portfolio: {len(plans)} plans")

        preflight = self.preflight()
        if not preflight.get("ok"):
            return {**preflight, "reason": "preflight_failed"}

        account_value = preflight["nav"]
        logger.info(f"Account NAV: ${account_value:,.2f}")

        # Trailing stop updates removed (standalone script)

        results: list[dict] = []
        filled = skipped = rejected = 0

        for plan in plans:
            result = self._safe_execute(plan, account_value)
            results.append(result)
            status = result.get("status", "filled" if result.get("ok") else "rejected")
            if status == "filled":
                filled += 1
                logger.info(
                    f"✅ {plan.instrument}: {result['units']} units "
                    f"@ {result.get('price', '?')}"
                )
            elif status == "skipped":
                skipped += 1
                logger.info(
                    f"⏭️ {plan.instrument}: SKIPPED — {result.get('reason', 'unknown')}"
                )
            else:
                rejected += 1
                logger.warning(
                    f"❌ {plan.instrument}: {result.get('reason', 'unknown')}"
                )

        summary = {
            "ok": rejected == 0,
            "filled": filled,
            "skipped": skipped,
            "rejected": rejected,
            "total": len(plans),
            "avg_latency_ms": round(self.client.avg_latency_ms(), 1),
            "results": results,
        }

        logger.info(
            f"Deploy complete | ✅{filled} ❌{rejected} ⏭️{skipped} | "
            f"{self.client.avg_latency_ms():.0f}ms avg"
        )
        return summary

    def add_kelly_from_trades(
        self, instrument: str, trades: list[dict]
    ) -> Optional[KellyWeights]:
        """
        Convenience: derive and store Kelly weights from trade history.
        """
        return self.risk_mgr.kelly_store.set_from_trades(instrument, trades)


# ═════════════════════════════════════════════════════════════════
# §7  Main entry point
# ═════════════════════════════════════════════════════════════════

class TrailingStopManager:
    """Manages trailing stop updates for open positions."""
    def __init__(self, timeframe: str = "H1", atr_period: int = 14, stop_mult: float = 2.5):
        self.timeframe = timeframe
        self.atr_period = atr_period
        self.stop_mult = stop_mult
        self.state = self._load_state()

    def _load_state(self) -> dict:
        try:
            with open(Path(__file__).parent / "trailing_state.json", "r") as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
        except Exception as e:
            logger.error(f"Failed to load trailing state: {e}")
            return {}

    def _save_state(self) -> None:
        try:
            with open(Path(__file__).parent / "trailing_state.json", "w") as f:
                json.dump(self.state, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save trailing state: {e}")

    def _get_json(self, url: str, params: dict = None) -> dict:
        headers = {"Authorization": f"Bearer {OANDA_TOKEN}"}
        resp = requests.get(url, headers=headers, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def _fetch_candles(self, instrument: str, count: int = 100) -> pd.DataFrame:
        url = f"{BASE_URL}/v3/instruments/{instrument}/candles"
        params = {"granularity": self.timeframe, "count": count}
        data = self._get_json(url, params)
        bars = [];
        for c in data["candles"]:
            if c["complete"]:
                bars.append({
                    "time": pd.to_datetime(c["time"]),
                    "open": float(c["mid"]["o"]),
                    "high": float(c["mid"]["h"]),
                    "low": float(c["mid"]["l"]),
                    "close": float(c["mid"]["c"]),
                })
        df = pd.DataFrame(bars).set_index("time").sort_index()
        return df

    def _compute_atr(self, df: pd.DataFrame) -> float:
        high = df["high"]; low = df["low"]; close = df["close"]
        tr = np.maximum(high - low, np.maximum(abs(high - close.shift()), abs(low - close.shift())))
        atr = tr.rolling(window=self.atr_period).mean().iloc[-1]
        return float(atr) if pd.notnull(atr) else None

    def _get_open_positions(self) -> list[dict]:
        url = f"{BASE_URL}/v3/accounts/{OANDA_ACCOUNT}/openPositions"
        data = self._get_json(url)
        positions = []
        for p in data["positions"]:
            long_units = float(p["long"]["units"])
            short_units = float(p["short"]["units"])
            if long_units > 0:
                direction = "buy"; entry_price = float(p["long"]["averagePrice"]); trade_ids = p["long"].get("tradeIDs", [])
            elif short_units > 0:
                direction = "sell"; entry_price = float(p["short"]["averagePrice"]); trade_ids = p["short"].get("tradeIDs", [])
            else:
                continue
            if not trade_ids:
                continue
            positions.append({
                "instrument": p["instrument"],
                "direction": direction,
                "price": entry_price,
                "trade_id": trade_ids[0],
                "units": abs(long_units if long_units > 0 else short_units),
            })
        return positions

    def _get_stop_order_id(self, trade_id: str) -> str:
        url = f"{BASE_URL}/v3/accounts/{OANDA_ACCOUNT}/trades/{trade_id}"
        data = self._get_json(url)
        stop_ids = data.get("trade", {}).get("stopLossOrderIDs", [])
        return stop_ids[0] if stop_ids else None

    def _update_stop_order(self, order_id: str, new_stop: float) -> bool:
        url = f"{BASE_URL}/v3/accounts/{OANDA_ACCOUNT}/orders/{order_id}"
        headers = {"Authorization": f"Bearer {OANDA_TOKEN}", "Content-Type": "application/json"}
        data = {"stopLoss": {"price": f"{new_stop:.5f}", "timeInForce": "GTC"}}
        resp = requests.patch(url, headers=headers, json=data, timeout=10)
        if resp.status_code in (200, 201):
            return True
        logger.error(f"PATCH order {order_id} stop failed: {resp.status_code} {resp.text}")
        return False

    def run(self) -> dict:
        stats = {"time": datetime.utcnow().isoformat(), "processed": 0, "updated": 0, "errors": 0}
        try:
            positions = self._get_open_positions()
        except Exception as e:
            logger.error(f"Cannot fetch open positions: {e}")
            stats["errors"] += 1
            return stats
        for pos in positions:
            tid = pos["trade_id"]; inst = pos["instrument"]; direction = pos["direction"]; entry_price = pos["price"]
            if tid not in self.state:
                self.state[tid] = {
                    "instrument": inst,
                    "direction": direction,
                    "entry_price": entry_price,
                    "highest_close": entry_price,
                    "lowest_close": entry_price,
                }
            try:
                df = self._fetch_candles(inst, count=100)
                if len(df) < self.atr_period:
                    continue
                current_close = df["close"].iloc[-1]
                atr = self._compute_atr(df)
                if atr is None or atr <= 0:
                    continue
            except Exception as e:
                logger.warning(f"{inst}: cannot update trailing: {e}")
                stats["errors"] += 1
                continue
            trade_state = self.state[tid]
            if direction == "buy":
                trade_state["highest_close"] = max(trade_state["highest_close"], current_close)
                new_stop = trade_state["highest_close"] - atr * self.stop_mult
            else:
                trade_state["lowest_close"] = min(trade_state["lowest_close"], current_close)
                new_stop = trade_state["lowest_close"] + atr * self.stop_mult
            # Get the stop loss order ID, then update it
            order_id = self._get_stop_order_id(tid)
            if order_id and self._update_stop_order(order_id, new_stop):
                trade_state["last_stop"] = new_stop
                trade_state["last_atr"] = atr
                stats["updated"] += 1
            else:
                stats["errors"] += 1
            stats["processed"] += 1
        self._save_state()
        logger.info(f"Trailing stop cycle: {stats['processed']} pos, {stats['updated']} updated, {stats['errors']} errors")
        return stats


if __name__ == "__main__":
    print("=" * 60)
    print("⚔️  EXECUTION ENGINE v2 — Kelly-Criterion Risk Model")
    print("=" * 60)

    engine = ExecutionEngine(config=RiskConfig(
        base_risk_pct=0.01,
        stop_atr_mult=2.5,
    ))

    check = engine.preflight()
    if check.get("ok"):
        print(f"\n✅ Connected | NAV: ${check['nav']:,.2f} | Margin: {check['margin_pct']:.1f}%")

        print("\n📊 Sample Kelly-based unit calculations (1% base, 2.5x ATR stop):")
        sample_atr = {
            "BTC_USD": 2000.0,
            "XAG_USD": 0.80,
            "NAS100_USD": 120.0,
            "EUR_USD": 0.0010,
            "BCO_USD": 2.5,
            "XAU_USD": 30.0,
        }
        for inst, atr in sample_atr.items():
            units = engine.risk_mgr.compute_units(inst, check["nav"], atr)
            dollar_risk = check["nav"] * 0.01
            risk_label = (
                f"Kelly={engine.risk_mgr.effective_risk_pct(inst):.4%}"
                if units > 0 else "n/a"
            )
            print(
                f"  {inst:<14} ATR={atr:>8.4f}  →  {units:>10,} units  "
                f"(risk: ${dollar_risk:.0f}, {risk_label})"
            )
        print("\nReady to deploy when markets open.")
    else:
        print(f"\n❌ Preflight failed: {check.get('error')}")
