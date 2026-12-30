#!/usr/bin/env python3
"""
Pre-Market Quant Radar (Phase 1)
Automated SET50 Index Futures & Options Pre-Market Analysis Engine.

Generates:
1. Black-76 Implied Volatility (IV) & Greeks (Delta, Gamma, Vega, Theta)
2. Net GEX (Gamma Exposure) Profile by Strike (200 THB/point)
3. Structural Levels: Gamma Flip, Call Wall, Put Wall, Max Pain
4. 1-Day Expected Move (1-SD) & Nearest Active Tactical Strikes (Spot ± 25)
5. Smart Money Flow Decomposition (Foreign Net vs Total Futures OI Change)
6. 5-min Realized Volatility (with Overnight Gap) & Rolling 20-Day Volume Profile
7. Rule-Based Actionable Thai Daily Trading Plan (แผนการเทรด SET50 ประจำวัน)
8. Interactive 5-Chart Plotly HTML Dashboard (published via GitHub Pages)
9. Automated Telegram Pre-Market Briefing Dispatch
10. Data-Driven Holiday & Duplicate Execution Guard
"""

import os
import re
import sys
import html
import json
import math
import tempfile
import datetime
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==============================================================================
# SHARED HELPERS (tfex_common)
# ==============================================================================
# Calendar, THOR unit handling, the Turso client and Telegram dispatch live in the
# tfex_common package so the four TFEX repos stop drifting apart. Pinned to a tag in
# requirements.txt. The names are imported directly (not wrapped) so every existing
# call site - and the tests that patch `execute_turso_sql` on this module - keep
# working against the single shared implementation.
from tfex_common.calendar import (  # noqa: E402
    get_penultimate_business_day,  # noqa: F401 - re-exported for tests
    get_series_expiry_date,
    is_trading_day,
)
from tfex_common.constants import (  # noqa: E402
    BKK_TZ,
    CHARM_CLAMP,
    CONTRACT_MULTIPLIER,
    SET_HOLIDAYS,
)
from tfex_common.telegram import send_alert as send_telegram_alert  # noqa: E402
from tfex_common.thor import select_dynamic_thor_rate  # noqa: E402
from tfex_common.report import (  # noqa: E402
    TELEGRAM_LIMIT,
    TRUNCATION_NOTICE,
    _sanitize_truncated_html,
    rr,
)
from tfex_common.turso import (  # noqa: E402
    execute_pipeline as execute_turso_pipeline,
    execute_sql as execute_turso_sql,
    normalize_url as normalize_turso_url,
    parse_result as parse_turso_result,
    to_arg as to_turso_arg,
)

_REDACT_PATTERNS = (
    (re.compile(r"bot\d+:[A-Za-z0-9_-]+", re.IGNORECASE), "bot[REDACTED]"),
    (re.compile(r"Bearer\s+\S+", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"), "[REDACTED_JWT]"),
    (re.compile(r"(?:libsql|wss?|https?)://[^\s'\"<>]+", re.IGNORECASE), "[REDACTED_URL]"),
)


def _redact_err(exc: Any, *secrets: Optional[str]) -> str:
    """Scrub URLs, Bearer tokens, JWTs, Telegram bot tokens, and explicit secrets."""
    msg = str(exc)
    for pattern, repl in _REDACT_PATTERNS:
        msg = pattern.sub(repl, msg)
    for secret in secrets:
        if secret and len(secret) >= 8:
            msg = msg.replace(secret, "[REDACTED]")
    return msg

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Volume-profile price bucket in index points (SET50 futures tick is 0.1).
VOLUME_PROFILE_BUCKET = 0.1

# The 4-quadrant flow decomposition is driven by the SIGN of two inputs, and the
# sign is meaningless when the number behind it is noise. A day where total futures
# OI moves by 6 contracts out of 506,838 is not a "Short Covering" regime - it is a
# flat tape. Anything below this share of total OI is reported as neutral so the
# playbook cannot key its whole strategy off a rounding difference.
FLOW_NEUTRAL_OI_PCT = 0.005          # 0.5% of total open interest
# Same idea for the options footprint: a fixed +0.5 vol-point threshold flips a
# strike from "accumulation" to "aggressive buying" on a 0.03 move. The threshold
# now scales with the day's own dispersion across strikes, never below this floor.
OPTIONS_INTENT_MIN_DIV = 0.5
OPTIONS_INTENT_DIV_MULT = 1.5
# Volume profile needs real history before POC/VA mean anything.
VOLUME_PROFILE_MIN_DAYS = 5

# Realistic TFEX S50 futures round-turn friction (index points):
# ~0.30 pts round-turn exchange/clearing/broker/VAT fees + ~0.20 pts half-spread slippage.
TFEX_FUTURES_ROUND_TURN_FEE_PTS = 0.30
TFEX_FUTURES_HALF_SPREAD_SLIP_PTS = 0.20
TFEX_FUTURES_FRICTION_PTS = TFEX_FUTURES_ROUND_TURN_FEE_PTS + TFEX_FUTURES_HALF_SPREAD_SLIP_PTS

# Minimum IV - RV spread (vol points) required to clear option bid-ask spreads & fees.
IV_RV_SHORT_PREMIUM_MIN_SPREAD_PTS = 3.0

# Minimum 5-minute intraday bars required for a full trading day RV (shared across HTML & Telegram).
RV_MIN_FULL_DAY_BARS = 310


def _rv_bar_count(entry: Optional[dict]) -> Optional[int]:
    if not isinstance(entry, dict):
        return None
    raw_bc = entry.get("bar_count")
    if raw_bc is None:
        raw_bc = entry.get("rv_bars")
    if raw_bc is None:
        return None
    try:
        return int(raw_bc)
    except (TypeError, ValueError):
        return None


def _is_qualified_rv_entry(entry: Optional[dict], min_bars: int = RV_MIN_FULL_DAY_BARS) -> bool:
    if not isinstance(entry, dict):
        return False
    raw_rv = entry.get("rv_annualized")
    if raw_rv is None:
        return False
    try:
        if not math.isfinite(float(raw_rv)):
            return False
    except (TypeError, ValueError):
        return False
    bc = _rv_bar_count(entry)
    return bc is None or bc >= min_bars


def _is_partial_rv_entry(entry: Optional[dict], min_bars: int = RV_MIN_FULL_DAY_BARS) -> bool:
    if not isinstance(entry, dict):
        return False
    raw_rv = entry.get("rv_annualized")
    if raw_rv is None:
        return False
    try:
        if not math.isfinite(float(raw_rv)):
            return False
    except (TypeError, ValueError):
        return False
    bc = _rv_bar_count(entry)
    return bc is not None and bc < min_bars

# Hybrid readiness gate for promoting the next quarterly series into dual-series mode
# across 0. Executive Summary, header chips, Charts 3/4/5, and the Telegram playbook.
MIN_NEXT_SERIES_DAYS = 20        # trading days of EOD history in the next series
MIN_NEXT_SERIES_STRIKES = 6      # unique strikes with OI > 0 and valid solvable IV
MIN_NEXT_SERIES_TOTAL_OI = 500   # minimum combined Call + Put options OI


def evaluate_next_series_readiness(
    front_series: str,
    next_series: str,
    history_days: Optional[int] = None,
    iv_df_next: Optional[pd.DataFrame] = None,
    res_df_next: Optional[pd.DataFrame] = None,
    min_days: int = MIN_NEXT_SERIES_DAYS,
    min_strikes: int = MIN_NEXT_SERIES_STRIKES,
    min_total_oi: int = MIN_NEXT_SERIES_TOTAL_OI,
) -> dict:
    """Evaluate whether the next quarterly series is mature and liquid enough for dual-series mode."""
    days = max(0, int(history_days or 0))
    valid_strikes = 0
    total_oi = 0

    if iv_df_next is not None and not iv_df_next.empty:
        if "strike" in iv_df_next.columns and "iv" in iv_df_next.columns:
            _iv_num = pd.to_numeric(iv_df_next["iv"], errors="coerce")
            _iv_ok = _iv_num.notna() & np.isfinite(_iv_num) & (_iv_num > 0)
            if "oi" in iv_df_next.columns:
                _oi_num = pd.to_numeric(iv_df_next["oi"], errors="coerce").fillna(0)
                _valid_df = iv_df_next[_iv_ok & (_oi_num > 0)]
            else:
                _valid_df = iv_df_next.iloc[0:0]
            if not _valid_df.empty:
                valid_strikes = int(pd.to_numeric(_valid_df["strike"], errors="coerce").dropna().nunique())

    if (
        res_df_next is not None
        and not res_df_next.empty
        and "call_oi" in res_df_next.columns
        and "put_oi" in res_df_next.columns
    ):
        _c_oi = pd.to_numeric(res_df_next["call_oi"], errors="coerce").fillna(0).sum()
        _p_oi = pd.to_numeric(res_df_next["put_oi"], errors="coerce").fillna(0).sum()
        total_oi = max(0, int(round(float(_c_oi + _p_oi))))
    elif iv_df_next is not None and not iv_df_next.empty and "oi" in iv_df_next.columns:
        _all_oi = pd.to_numeric(iv_df_next["oi"], errors="coerce").fillna(0).sum()
        total_oi = max(0, int(round(float(_all_oi))))

    different_series = bool(next_series and str(next_series) != str(front_series))
    ready = (
        different_series
        and days >= min_days
        and valid_strikes >= min_strikes
        and total_oi >= min_total_oi
    )
    if ready:
        status_note = ""
    elif different_series:
        status_note = (
            f"{next_series} รอข้อมูลพร้อม: "
            f"{days}/{min_days}d · {valid_strikes}/{min_strikes} strikes · OI {total_oi:,}/{min_total_oi:,}"
        )
    else:
        status_note = ""

    return {
        "ready": ready,
        "history_days": days,
        "valid_strikes": valid_strikes,
        "total_oi": total_oi,
        "min_days": min_days,
        "min_strikes": min_strikes,
        "min_total_oi": min_total_oi,
        "status_note": status_note,
    }


def is_next_series_ready(
    front_series: str,
    next_series: str,
    history_days: Optional[int] = None,
    iv_df_next: Optional[pd.DataFrame] = None,
    res_df_next: Optional[pd.DataFrame] = None,
    min_days: int = MIN_NEXT_SERIES_DAYS,
    min_strikes: int = MIN_NEXT_SERIES_STRIKES,
    min_total_oi: int = MIN_NEXT_SERIES_TOTAL_OI,
) -> bool:
    """Boolean convenience wrapper around evaluate_next_series_readiness()."""
    return bool(
        evaluate_next_series_readiness(
            front_series=front_series,
            next_series=next_series,
            history_days=history_days,
            iv_df_next=iv_df_next,
            res_df_next=res_df_next,
            min_days=min_days,
            min_strikes=min_strikes,
            min_total_oi=min_total_oi,
        )["ready"]
    )




def init_analytics_tables(pipeline_url: str, auth_token: str):
    """Ensure analytics_premarket_log and daily_realized_vol tables exist."""
    ddl = """
    CREATE TABLE IF NOT EXISTS analytics_premarket_log (
        trade_date TEXT PRIMARY KEY,
        futures_ref REAL,
        atm_iv REAL,
        gamma_flip REAL,
        call_wall REAL,
        put_wall REAL,
        max_pain REAL,
        foreign_regime TEXT,
        sent_at_bkk TEXT
    );
    """
    execute_turso_sql(pipeline_url, auth_token, ddl)

    ddl_rv = """
    CREATE TABLE IF NOT EXISTS daily_realized_vol (
        trade_date TEXT PRIMARY KEY,
        rv_annualized REAL,
        bar_count INTEGER,
        updated_at_bkk TEXT
    );
    """
    execute_turso_sql(pipeline_url, auth_token, ddl_rv)

    ddl_vp = """
    CREATE TABLE IF NOT EXISTS daily_futures_volume_profile (
        trade_date TEXT NOT NULL,
        symbol TEXT NOT NULL,
        bar_count INTEGER NOT NULL,
        minute_count INTEGER,
        max_captured_at_bkk TEXT NOT NULL,
        fingerprint TEXT,
        profile_json TEXT NOT NULL,
        updated_at_bkk TEXT,
        PRIMARY KEY (trade_date, symbol)
    );
    """
    execute_turso_sql(pipeline_url, auth_token, ddl_vp)

    # Migrate existing daily_futures_volume_profile tables that predate fingerprint / minute_count columns
    _, vp_cols = execute_turso_sql(
        pipeline_url, auth_token, "PRAGMA table_info(daily_futures_volume_profile);"
    )
    existing_vp_cols = {str(r[1]) for r in vp_cols if len(r) >= 2 and r[1] is not None}
    for col_name, col_ddl in (
        ("fingerprint", "ALTER TABLE daily_futures_volume_profile ADD COLUMN fingerprint TEXT;"),
        ("minute_count", "ALTER TABLE daily_futures_volume_profile ADD COLUMN minute_count INTEGER;"),
    ):
        if existing_vp_cols and col_name not in existing_vp_cols:
            try:
                execute_turso_sql(pipeline_url, auth_token, col_ddl)
            except Exception as e:
                if "duplicate column" not in str(e).lower():
                    raise

    # Ensure composite indexes on EOD tables exist for bounded lookback queries
    for idx_sql in (
        "CREATE INDEX IF NOT EXISTS idx_eod_futures_series_ser_date ON eod_futures_series(series, trade_date);",
        "CREATE INDEX IF NOT EXISTS idx_eod_investor_types_cat_date ON eod_investor_types(category, trade_date);",
        "CREATE INDEX IF NOT EXISTS idx_daily_vp_sym_date ON daily_futures_volume_profile(symbol, trade_date);",
    ):
        try:
            execute_turso_sql(pipeline_url, auth_token, idx_sql)
        except Exception as e:
            if "no such table" not in str(e).lower():
                raise

# ==============================================================================
# QUANT & DERIVATIVES MATHEMATICS (BLACK-76 & GREEKS)
# ==============================================================================

def _safe_int(val: Any, default: int = 0) -> int:
    """Convert numeric/string values to int safely, treating None/NaN/Inf as default."""
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return int(num)


def black76_price(F: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """
    Black-76 European futures option pricing model.
    F: Futures settlement price
    K: Strike price
    T: Time to expiration in years
    r: Annualized risk-free rate
    sigma: Volatility (annualized)
    option_type: 'C' (Call) or 'P' (Put)
    """
    opt = str(option_type or "").strip().upper()
    if (
        opt not in ("C", "P")
        or not math.isfinite(F)
        or not math.isfinite(K)
        or not math.isfinite(T)
        or not math.isfinite(r)
        or not math.isfinite(sigma)
        or F <= 0.0
        or K <= 0.0
    ):
        return 0.0
    if T <= 0.0:
        return max(0.0, (F - K) if opt == 'C' else (K - F))
    if sigma <= 0.0:
        disc = math.exp(-r * T)
        return max(0.0, disc * ((F - K) if opt == 'C' else (K - F)))

    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    disc = math.exp(-r * T)

    if opt == 'C':
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))

def calculate_implied_vol(price: float, F: float, K: float, T: float, r: float, option_type: str) -> float | None:
    """Solve for Black-76 Implied Volatility via Brent's method, capped at 1.50 (150%)."""
    opt = str(option_type or "").strip().upper()
    if (
        opt not in ("C", "P")
        or price is None
        or not math.isfinite(price)
        or not math.isfinite(F)
        or not math.isfinite(K)
        or not math.isfinite(T)
        or not math.isfinite(r)
        or price <= 0.0
        or T <= 0.0
        or F <= 0.0
        or K <= 0.0
    ):
        return None

    disc = math.exp(-r * T)
    intrinsic = max(0.0, disc * ((F - K) if opt == 'C' else (K - F)))
    if price <= intrinsic + 1e-8:
        return None

    MAX_IV = 1.50
    p_high = black76_price(F, K, T, r, MAX_IV, opt)
    if price >= p_high:
        return None

    def obj(sigma):
        return black76_price(F, K, T, r, sigma, opt) - price

    try:
        iv = float(brentq(obj, 1e-6, MAX_IV, maxiter=100))
        return iv if 1e-6 <= iv <= MAX_IV else None
    except Exception:
        return None

def calculate_black76_greeks(F: float, K: float, T: float, r: float, sigma: float, option_type: str) -> dict:
    """
    Compute Delta, Gamma, Vega, Theta, Vanna, and Charm under Black-76.
    """
    opt = str(option_type or "").strip().upper()
    if (
        opt not in ("C", "P")
        or not math.isfinite(F)
        or not math.isfinite(K)
        or not math.isfinite(T)
        or not math.isfinite(r)
        or not math.isfinite(sigma)
        or F <= 0.0
        or K <= 0.0
    ):
        return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "vanna": 0.0, "charm": 0.0}
    if T <= 0.0:
        expiry_delta = (1.0 if F > K else 0.0) if opt == 'C' else (-1.0 if F < K else 0.0)
        return {"delta": float(expiry_delta), "gamma": 0.0, "vega": 0.0, "theta": 0.0, "vanna": 0.0, "charm": 0.0}
    if sigma <= 0.0:
        disc = math.exp(-r * T)
        det_delta = (disc if F > K else 0.0) if opt == 'C' else (-disc if F < K else 0.0)
        return {"delta": float(det_delta), "gamma": 0.0, "vega": 0.0, "theta": 0.0, "vanna": 0.0, "charm": 0.0}

    sqrt_T = math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc = math.exp(-r * T)
    pdf_d1 = norm.pdf(d1)

    gamma = (disc * pdf_d1) / (F * sigma * sqrt_T)
    vega_1pct = (F * disc * pdf_d1 * sqrt_T) * 0.01

    if opt == 'C':
        delta = disc * norm.cdf(d1)
        # theta = -dPrice/dT. dPrice/dT = +[F·disc·n(d1)·sigma/(2√T)] - r·Price,
        # so the discount term carries a PLUS sign here (checked against a
        # finite-difference of black76_price: the old -r·Price was 0.4-9.8% off).
        theta_call = - (F * disc * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
        theta_1d = theta_call / 365.0
        charm_1d = (r * disc * norm.cdf(d1) + disc * pdf_d1 * (d2 / (2.0 * T))) / 365.0
    else:
        delta = -disc * norm.cdf(-d1)
        theta_put = - (F * disc * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
        theta_1d = theta_put / 365.0
        charm_1d = (-r * disc * norm.cdf(-d1) + disc * pdf_d1 * (d2 / (2.0 * T))) / 365.0

    # Dampen / cap Charm when DTE <= 2 to prevent near-expiry asymptotic explosion
    if T <= (2.0 / 365.0) or math.isnan(charm_1d) or math.isinf(charm_1d):
        charm_1d = max(-5.0, min(5.0, charm_1d)) if not (math.isnan(charm_1d) or math.isinf(charm_1d)) else 0.0

    vanna = -disc * pdf_d1 * (d2 / sigma)

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega_1pct),
        "theta": float(theta_1d),
        "vanna": float(vanna),
        "charm": float(charm_1d)
    }

def analyze_options_greeks_edge(
    pipeline_url: str,
    auth_token: str,
    trade_date: str,
    front_series: str,
    futures_ref: float,
    thor_rate: float,
    T_front: float,
    front_opts_df: pd.DataFrame = None
) -> dict:
    """
    Analyzes 3 Dimensions of Options Greeks Edge from eod_options_greeks:
    1. 25-Delta Skew (IV_25DP - IV_25DC)
    2. ATM Theta-to-Gamma Ratio and Daily Breakeven Move (sqrt(2*|Theta|/Gamma))
    3. Market Maker / Dealer Flow (Net Dealer Vanna & Charm Exposure)
    """
    greeks_records = []
    underlying = front_series if front_series.startswith("S50") else f"S50{front_series}"

    # 1. Query pre-computed Greeks from eod_options_greeks in Turso
    if pipeline_url and auth_token:
        sql = """
        SELECT symbol, option_type, strike, iv, delta, gamma, theta, vega, vanna, charm, open_interest
        FROM eod_options_greeks
        WHERE trade_date = ? AND (underlying_futures = ? OR series = ?) AND iv IS NOT NULL;
        """
        try:
            _, rows = execute_turso_sql(pipeline_url, auth_token, sql, [trade_date, underlying, front_series])
            skipped_greeks_rows = 0
            for r in rows:
                try:
                    if not r or len(r) < 11:
                        skipped_greeks_rows += 1
                        continue
                    otype = str(r[1] or "").strip().upper()
                    if otype not in ("C", "P"):
                        skipped_greeks_rows += 1
                        continue
                    if not all(r[idx] is not None and math.isfinite(float(r[idx])) for idx in range(2, 10)):
                        skipped_greeks_rows += 1
                        continue
                    strike_k = float(r[2])
                    iv_val = float(r[3])
                    theta_val = float(r[6])
                    if futures_ref > 0 and T_front > 0 and iv_val > 0:
                        theta_val = calculate_black76_greeks(
                            futures_ref, strike_k, T_front, thor_rate, iv_val, otype
                        )["theta"]
                    greeks_records.append({
                        "symbol": str(r[0]),
                        "option_type": otype,
                        "strike": strike_k,
                        "iv": iv_val,
                        "delta": float(r[4]),
                        "gamma": float(r[5]),
                        "theta": theta_val,
                        "vega": float(r[7]),
                        "vanna": float(r[8]),
                        "charm": float(r[9]),
                        "oi": _safe_int(r[10]),
                    })
                except (TypeError, ValueError):
                    skipped_greeks_rows += 1
            if skipped_greeks_rows:
                print(f"[GREEKS EDGE] Warning: skipped {skipped_greeks_rows} incomplete eod_options_greeks rows with NULL/non-finite fields.")
        except Exception as e:
            print(f"[GREEKS EDGE] Warning: failed checking eod_options_greeks: {_redact_err(e, auth_token)}")

    # Fallback to computing on-the-fly from front_opts_df (for test mode or if table not yet populated)
    if not greeks_records and front_opts_df is not None and not front_opts_df.empty:
        for _, row in front_opts_df.iterrows():
            try:
                raw_k = row.get("strike")
                if raw_k is None or not math.isfinite(float(raw_k)):
                    continue
                k = float(raw_k)
                otype = str(row.get("option_type") or "").strip().upper()
                if otype not in ("C", "P"):
                    continue
                oi = _safe_int(row.get("oi"))
                raw_settle = row.get("settlement_price")
                raw_close = row.get("close")
                settle_val = float(raw_settle) if raw_settle is not None and math.isfinite(float(raw_settle)) else 0.0
                close_val = float(raw_close) if raw_close is not None and math.isfinite(float(raw_close)) else 0.0
            except (TypeError, ValueError):
                continue
            price = settle_val if settle_val > 0 else close_val
            if price > 0:
                iv = calculate_implied_vol(price, futures_ref, k, T_front, thor_rate, otype)
                if iv and iv > 0.0001:
                    g = calculate_black76_greeks(futures_ref, k, T_front, thor_rate, iv, otype)
                    greeks_records.append({
                        "symbol": row.get("symbol", f"{front_series}{otype}{k:.0f}"),
                        "option_type": otype,
                        "strike": k,
                        "iv": iv,
                        "delta": g["delta"],
                        "gamma": g["gamma"],
                        "theta": g["theta"],
                        "vega": g["vega"],
                        "vanna": g["vanna"],
                        "charm": g["charm"],
                        "oi": oi
                    })

    if not greeks_records:
        return {
            "skew_25d": None, "c_iv_pct": None, "p_iv_pct": None,
            "skew_desc": "ข้อมูล Greeks ไม่เพียงพอ", "atm_strike": futures_ref,
            "atm_gamma": 0.0, "atm_theta": 0.0, "theta_gamma_ratio": 0.0,
            "daily_breakeven_move": 0.0, "dealer_vanna": 0.0, "dealer_charm": 0.0,
            "vanna_bias_desc": "N/A", "records_count": 0
        }

    # 1. 25-Delta Skew Calculation (Interpolated)
    # Filter out illiquid (OI == 0), extreme delta (< 0.10 or > 0.90), and exploded IV (> 1.50)
    valid_calls = [
        r for r in greeks_records 
        if r["option_type"] == "C" and r.get("oi", 0) > 0 and 0.10 <= r["delta"] <= 0.90 and (r.get("iv") is not None and r["iv"] <= 1.50)
    ]
    valid_puts = [
        r for r in greeks_records 
        if r["option_type"] == "P" and r.get("oi", 0) > 0 and 0.10 <= abs(r["delta"]) <= 0.90 and (r.get("iv") is not None and r["iv"] <= 1.50)
    ]

    calls = valid_calls if len(valid_calls) >= 2 else [r for r in greeks_records if r["option_type"] == "C" and (r.get("iv") is not None and r["iv"] <= 1.50)]
    puts = valid_puts if len(valid_puts) >= 2 else [r for r in greeks_records if r["option_type"] == "P" and (r.get("iv") is not None and r["iv"] <= 1.50)]

    calls.sort(key=lambda x: x["delta"], reverse=True)
    puts.sort(key=lambda x: abs(x["delta"]))

    c_iv_25 = None
    for i in range(len(calls) - 1):
        d1, d2 = calls[i]["delta"], calls[i + 1]["delta"]
        if (d1 >= 0.25 >= d2) or (d1 <= 0.25 <= d2):
            iv1, iv2 = calls[i]["iv"], calls[i + 1]["iv"]
            c_iv_25 = iv1 + (0.25 - d1) * (iv2 - iv1) / (d2 - d1) if d2 != d1 else iv1
            break
    if c_iv_25 is None and calls:
        nearest_c = min(calls, key=lambda x: abs(x["delta"] - 0.25))
        if abs(nearest_c["delta"] - 0.25) <= 0.15:
            c_iv_25 = nearest_c["iv"]

    p_iv_25 = None
    for i in range(len(puts) - 1):
        d1, d2 = abs(puts[i]["delta"]), abs(puts[i + 1]["delta"])
        if (d1 <= 0.25 <= d2) or (d1 >= 0.25 >= d2):
            iv1, iv2 = puts[i]["iv"], puts[i + 1]["iv"]
            p_iv_25 = iv1 + (0.25 - d1) * (iv2 - iv1) / (d2 - d1) if d2 != d1 else iv1
            break
    if p_iv_25 is None and puts:
        nearest_p = min(puts, key=lambda x: abs(abs(x["delta"]) - 0.25))
        if abs(abs(nearest_p["delta"]) - 0.25) <= 0.15:
            p_iv_25 = nearest_p["iv"]

    # W3: เดิมฝั่งที่ไม่มีข้อมูลถูกแทนด้วย 0.0 ทำให้ skew_25d = ผลต่างจริงข้างเดียว
    # (เช่น 0 - 12.5 = -12.5) แล้วสรุปทิศทางจากข้อมูลที่ไม่มีอยู่จริง
    c_iv_pct = (c_iv_25 * 100.0) if c_iv_25 is not None else None
    p_iv_pct = (p_iv_25 * 100.0) if p_iv_25 is not None else None

    if c_iv_pct is None or p_iv_pct is None:
        skew_25d = None
        missing = "Call" if c_iv_pct is None else "Put"
        skew_desc = f"ไม่มีข้อมูล 25-Delta IV ฝั่ง {missing} — งดสรุปทิศทาง skew"
    else:
        skew_25d = p_iv_pct - c_iv_pct
        if skew_25d > 2.0:
            skew_desc = "Put แพงกว่า Call (ตลาดกังวลความเสี่ยงขาลง / พรีเมียมประกันพอร์ตสูง)"
        elif skew_25d < -1.0:
            skew_desc = "Call แพงกว่า Put (ตลาดไล่ซื้อ Call เก็งกำไร / Upside Call Skew)"
        else:
            skew_desc = "ความกลัว-โลภสองฝั่งสมดุล (Normal Skew)"

    # 2. ATM Theta-to-Gamma Edge & Daily Breakeven Move
    if calls and puts:
        atm_c = min(calls, key=lambda x: abs(x["strike"] - futures_ref))
        atm_p = min(puts, key=lambda x: abs(x["strike"] - futures_ref))
        atm_strike = atm_c["strike"]
        atm_gamma = (atm_c["gamma"] + atm_p["gamma"]) / 2.0
        atm_theta = (abs(atm_c["theta"]) + abs(atm_p["theta"])) / 2.0
        theta_gamma_ratio = (atm_theta / atm_gamma) if atm_gamma > 0 else 0.0
        daily_breakeven_move = math.sqrt(2.0 * atm_theta / atm_gamma) if atm_gamma > 0 else 0.0
    else:
        atm_strike = futures_ref
        atm_gamma = 0.0
        atm_theta = 0.0
        theta_gamma_ratio = 0.0
        daily_breakeven_move = 0.0

    # 3. Market Maker Dealer Flow (Net Dealer Vanna & Charm Exposure)
    # Dealer is short customer OI. Filter extreme delta / illiquid strikes to prevent distorted flow.
    flow_records = [
        r for r in greeks_records 
        if r.get("oi", 0) > 0 and 0.10 <= abs(r.get("delta", 0.0)) <= 0.90 and (r.get("iv") is None or r["iv"] <= 1.50)
    ]
    if len(flow_records) < 3:
        flow_records = [r for r in greeks_records if r.get("oi", 0) > 0]

    dealer_vanna = -sum(r["vanna"] * r["oi"] for r in flow_records) * 0.01
    dealer_charm = -sum(r["charm"] * r["oi"] for r in flow_records)
    if T_front <= (2.0 / 365.0):
        dealer_charm = max(-CHARM_CLAMP, min(CHARM_CLAMP, dealer_charm))

    if dealer_vanna > 50:
        vanna_bias_desc = "หาก IV Crush ดีลเลอร์จะซื้อ Futures พยุงตลาด"
    elif dealer_vanna < -50:
        vanna_bias_desc = "หาก IV Crush ดีลเลอร์จะขาย Futures กดดันตลาด"
    else:
        vanna_bias_desc = "พอร์ตดีลเลอร์สมดุลต่อการเปลี่ยนแปลง IV"

    return {
        "skew_25d": skew_25d,
        "c_iv_pct": c_iv_pct,
        "p_iv_pct": p_iv_pct,
        "skew_desc": skew_desc,
        "atm_strike": atm_strike,
        "atm_gamma": atm_gamma,
        "atm_theta": atm_theta,
        "theta_gamma_ratio": theta_gamma_ratio,
        "daily_breakeven_move": daily_breakeven_move,
        "dealer_vanna": dealer_vanna,
        "dealer_charm": dealer_charm,
        "vanna_bias_desc": vanna_bias_desc,
        "records_count": len(greeks_records)
    }

# ==============================================================================
# SMART MONEY FLOW DECOMPOSITION & TACTICAL STRIKE RESOLUTION
# ==============================================================================

def decompose_smart_money(foreign_net: int, delta_oi: int, total_oi: int = None) -> tuple[str, str, str]:
    """
    Decomposes Foreign Institutional Flow and Futures Open Interest Change
    into canonical 4-quadrant derivative regimes.

    total_oi makes the classification honest: a sign flip on an OI move that is
    indistinguishable from zero is not a regime. When the change is smaller than
    FLOW_NEUTRAL_OI_PCT of total OI the result is neutral, with the ratio spelled
    out in the description so the reader can see why.
    """
    if total_oi and total_oi > 0 and abs(delta_oi) < FLOW_NEUTRAL_OI_PCT * total_oi:
        pct = abs(delta_oi) / total_oi * 100.0
        return (
            "Neutral / Rebalancing",
            "⚪",
            f"OI เปลี่ยนเพียง {delta_oi:+,} สัญญา ({pct:.3f}% ของ OI {total_oi:,}) "
            "= ระดับ noise ตีความทิศทางไม่ได้",
        )

    if foreign_net > 0 and delta_oi > 0:
        regime = "New Long Build-up"
        emoji = "🟢"
        th_desc = "เปิดสถานะ Long ใหม่เพื่อเก็งกำไรขาขึ้นอย่างมีนัยสำคัญ"
    elif foreign_net > 0 and delta_oi < 0:
        regime = "Short Covering"
        emoji = "🟡"
        th_desc = "ปิดสถานะ Short เดิมเพื่อทำกำไร/ลดความเสี่ยง (แรงซื้อคืน)"
    elif foreign_net < 0 and delta_oi > 0:
        regime = "New Short Build-up"
        emoji = "🔴"
        th_desc = "เปิดสถานะ Short ใหม่เพื่อเก็งกำไรขาลงอย่างมีนัยสำคัญ"
    elif foreign_net < 0 and delta_oi < 0:
        regime = "Long Liquidation"
        emoji = "🟠"
        th_desc = "ปิดสถานะ Long เดิมเพื่อลดพอร์ต/ตัดความเสี่ยง (แรงขายออก)"
    else:
        regime = "Neutral / Rebalancing"
        emoji = "⚪"
        th_desc = "การปรับสมดุลพอร์ตโฟลิโอหรือสถานะยังไม่เด่นชัด"

    return regime, emoji, th_desc


def compute_structural_walls_and_max_pain(front_opts: pd.DataFrame) -> Tuple[float, float, float, pd.DataFrame]:
    """
    Compute Call Wall, Put Wall, and Max Pain directly from all strikes in `front_opts`
    BEFORE filtering out NaN-IV strikes, so deep-ITM or 0-settlement high-OI strikes are
    never silently dropped from structural walls or Max Pain.
    """
    strikes_front = sorted(front_opts["strike"].dropna().unique())
    front_opt_types = front_opts["option_type"].astype(str).str.strip().str.upper()

    oi_records = []
    for k in strikes_front:
        c_rows = front_opts[(front_opts["strike"] == k) & (front_opt_types == "C")]
        p_rows = front_opts[(front_opts["strike"] == k) & (front_opt_types == "P")]
        c_oi = sum(_safe_int(v) for v in c_rows["oi"].values) if len(c_rows) else 0
        p_oi = sum(_safe_int(v) for v in p_rows["oi"].values) if len(p_rows) else 0
        oi_records.append({"strike": float(k), "call_oi": c_oi, "put_oi": p_oi})

    oi_df = pd.DataFrame(oi_records)
    call_wall = float(oi_df.loc[oi_df["call_oi"].idxmax()]["strike"])
    put_wall = float(oi_df.loc[oi_df["put_oi"].idxmax()]["strike"])

    pain_payouts = []
    for s_eval in strikes_front:
        total_payout = 0.0
        for r_k in oi_records:
            total_payout += max(0.0, s_eval - r_k["strike"]) * r_k["call_oi"] * CONTRACT_MULTIPLIER
            total_payout += max(0.0, r_k["strike"] - s_eval) * r_k["put_oi"] * CONTRACT_MULTIPLIER
        pain_payouts.append((s_eval, total_payout))
    max_pain = float(min(pain_payouts, key=lambda x: x[1])[0])

    return call_wall, put_wall, max_pain, oi_df


def resolve_tactical_levels(res_df: pd.DataFrame, futures_ref: float, call_wall: float, put_wall: float) -> dict:
    """
    Identifies intraday nearest active strikes around current price (Spot ± 25 points).
    Resolves:
    - Resistance: res_1 (near), res_2 (strong) where res_2 > res_1 > futures_ref
    - Support: sup_1 (near), sup_2 (strong) where futures_ref > sup_1 > sup_2
    """
    if not res_df.empty:
        res_df = res_df.sort_values("strike").copy()

    # 1. Calls above futures_ref
    calls_above = res_df[res_df["strike"] > futures_ref].copy()
    calls_tactical = calls_above[calls_above["strike"] <= futures_ref + 25.0].copy()
    if len(calls_tactical) < 2:
        calls_tactical = calls_above[calls_above["strike"] <= futures_ref + 35.0].copy()
    if len(calls_tactical) < 2:
        calls_tactical = calls_above.head(2).copy()

    if not calls_tactical.empty:
        top_c = calls_tactical.sort_values(by=["call_oi", "strike"], ascending=[False, True]).head(2)
        top_c_sorted = top_c.sort_values(by="strike", ascending=True)
        res_1 = float(top_c_sorted.iloc[0]["strike"])
        res_1_oi = int(top_c_sorted.iloc[0]["call_oi"])
        res_1_gex = float(top_c_sorted.iloc[0]["net_gex_mb"])

        if len(top_c_sorted) > 1:
            res_2 = float(top_c_sorted.iloc[1]["strike"])
            res_2_oi = int(top_c_sorted.iloc[1]["call_oi"])
            res_2_gex = float(top_c_sorted.iloc[1]["net_gex_mb"])
        else:
            next_c = calls_above[calls_above["strike"] > res_1]
            if not next_c.empty:
                res_2 = float(next_c.iloc[0]["strike"])
                res_2_oi = int(next_c.iloc[0]["call_oi"])
                res_2_gex = float(next_c.iloc[0]["net_gex_mb"])
            else:
                res_2 = call_wall
                res_2_oi = int(res_df.loc[res_df["strike"] == call_wall, "call_oi"].values[0]) if not res_df[res_df["strike"] == call_wall].empty else 0
                res_2_gex = float(res_df.loc[res_df["strike"] == call_wall, "net_gex_mb"].values[0]) if not res_df[res_df["strike"] == call_wall].empty else 0.0
    else:
        res_1 = call_wall
        res_1_oi = 0
        res_1_gex = 0.0
        res_2 = call_wall
        res_2_oi = 0
        res_2_gex = 0.0

    # 2. Puts below futures_ref
    puts_below = res_df[res_df["strike"] < futures_ref].copy()
    puts_tactical = puts_below[puts_below["strike"] >= futures_ref - 25.0].copy()
    if len(puts_tactical) < 2:
        puts_tactical = puts_below[puts_below["strike"] >= futures_ref - 35.0].copy()
    if len(puts_tactical) < 2:
        puts_tactical = puts_below.tail(2).copy()

    if not puts_tactical.empty:
        top_p = puts_tactical.sort_values(by=["put_oi", "strike"], ascending=[False, False]).head(2)
        top_p_sorted = top_p.sort_values(by="strike", ascending=False)
        sup_1 = float(top_p_sorted.iloc[0]["strike"])
        sup_1_oi = int(top_p_sorted.iloc[0]["put_oi"])
        sup_1_gex = float(top_p_sorted.iloc[0]["net_gex_mb"])

        if len(top_p_sorted) > 1:
            sup_2 = float(top_p_sorted.iloc[1]["strike"])
            sup_2_oi = int(top_p_sorted.iloc[1]["put_oi"])
            sup_2_gex = float(top_p_sorted.iloc[1]["net_gex_mb"])
        else:
            prev_p = puts_below[puts_below["strike"] < sup_1]
            if not prev_p.empty:
                sup_2 = float(prev_p.iloc[-1]["strike"])
                sup_2_oi = int(prev_p.iloc[-1]["put_oi"])
                sup_2_gex = float(prev_p.iloc[-1]["net_gex_mb"])
            else:
                sup_2 = put_wall
                sup_2_oi = int(res_df.loc[res_df["strike"] == put_wall, "put_oi"].values[0]) if not res_df[res_df["strike"] == put_wall].empty else 0
                sup_2_gex = float(res_df.loc[res_df["strike"] == put_wall, "net_gex_mb"].values[0]) if not res_df[res_df["strike"] == put_wall].empty else 0.0
    else:
        sup_1 = put_wall
        sup_1_oi = 0
        sup_1_gex = 0.0
        sup_2 = put_wall
        sup_2_oi = 0
        sup_2_gex = 0.0

    return {
        "res_2": res_2, "res_2_oi": res_2_oi, "res_2_gex": res_2_gex,
        "res_1": res_1, "res_1_oi": res_1_oi, "res_1_gex": res_1_gex,
        "sup_1": sup_1, "sup_1_oi": sup_1_oi, "sup_1_gex": sup_1_gex,
        "sup_2": sup_2, "sup_2_oi": sup_2_oi, "sup_2_gex": sup_2_gex,
    }

# ==============================================================================
# SMART MONEY & OPTIONS STRIKE FOOTPRINT MODULES
# ==============================================================================

def analyze_foreign_footprint(
    pipeline_url: str,
    auth_token: str,
    target_date: str,
    front_series: str,
    futures_ref: float,
    lookback_days: int = 60
) -> dict:
    """
    Analyzes historical Foreign Investor Flow and cost basis on SET50 Index Futures.
    Tracks running inventory-weighted cost basis (resets when position flips side),
    calculates 20-day rolling Flow Z-Score, and checks 5-day price-flow divergence.
    """
    try:
        # 1. Fetch Foreign Net Futures history
        sql_inv = """
        SELECT trade_date, foreign_net 
        FROM eod_investor_types 
        WHERE category = 'Equity Index Futures' AND trade_date <= ? 
        ORDER BY trade_date DESC 
        LIMIT ?;
        """
        _, rows_inv = execute_turso_sql(pipeline_url, auth_token, sql_inv, [target_date, lookback_days])

        # 2. Fetch settlement prices for front series
        sql_px = """
        SELECT trade_date, settlement_price 
        FROM eod_futures_series 
        WHERE series = ? AND trade_date <= ? 
        ORDER BY trade_date DESC 
        LIMIT ?;
        """
        _, rows_px = execute_turso_sql(pipeline_url, auth_token, sql_px, [front_series, target_date, lookback_days])
        px_dict = {}
        for r in rows_px:
            if r and r[0] is not None and r[1] is not None:
                try:
                    px_val = float(r[1])
                    if math.isfinite(px_val):
                        px_dict[r[0]] = px_val
                except (TypeError, ValueError):
                    continue

        # Fallback if front series was not active on older dates in lookback
        if rows_inv and len(px_dict) < len(rows_inv):
            min_inv_date = min(str(r[0]) for r in rows_inv if r and r[0])
            sql_fb = """
            SELECT trade_date, settlement_price, oi 
            FROM eod_futures_series 
            WHERE series >= 'S50' AND series < 'S51' AND trade_date >= ? AND trade_date <= ? AND settlement_price IS NOT NULL 
            ORDER BY trade_date DESC, oi DESC 
            LIMIT ?;
            """
            _, rows_fb = execute_turso_sql(pipeline_url, auth_token, sql_fb, [min_inv_date, target_date, lookback_days * 10])
            fb_best: Dict[str, float] = {}
            for r in rows_fb:
                if r and r[0] is not None and r[1] is not None and r[0] not in fb_best:
                    try:
                        fb_val = float(r[1])
                        if math.isfinite(fb_val):
                            fb_best[r[0]] = fb_val
                    except (TypeError, ValueError):
                        continue

            # Compute roll spread on the earliest overlap date where front_series and the
            # prior highest-OI contract both have settlement prices, so splicing does not
            # inject an artificial roll gap into cost basis or 5-day divergence.
            roll_spread = 0.0
            overlap_dates = sorted(dt for dt in px_dict if dt in fb_best)
            if overlap_dates:
                d_overlap = overlap_dates[0]
                if abs(px_dict[d_overlap] - fb_best[d_overlap]) > 1e-6:
                    roll_spread = px_dict[d_overlap] - fb_best[d_overlap]

            for dt, fb_px in fb_best.items():
                if dt not in px_dict:
                    px_dict[dt] = fb_px + roll_spread

        # Align chronological order (oldest to newest), skipping dates with no settlement price
        records = []
        for r in sorted(rows_inv, key=lambda x: x[0]):
            dt = r[0]
            if dt not in px_dict:
                continue
            f_net = int(r[1] or 0)
            px = px_dict[dt]
            records.append({"date": dt, "trade_date": dt, "foreign_net": f_net, "settlement_price": px})

        if not records:
            return {
                "cum_foreign_net": 0,
                "cost_basis": futures_ref,
                "pnl_pts": 0.0,
                "pnl_status": "ไม่มีข้อมูลย้อนหลัง",
                "z_score": 0.0,
                "z_desc": "ข้อมูลไม่เพียงพอ",
                "is_outlier": False,
                "divergence_text": "ไม่มีข้อมูล",
                "history_days": 0
            }

        # Inventory-weighted cost basis calculation
        cum_net = 0
        cost_basis = futures_ref

        for rec in records:
            net_i = rec["foreign_net"]
            px_i = rec["settlement_price"]
            if net_i == 0:
                rec["cost_basis"] = float(cost_basis)
                rec["cum_net"] = int(cum_net)
                continue

            if cum_net == 0:
                cost_basis = px_i
                cum_net = net_i
            elif (cum_net > 0 and net_i > 0) or (cum_net < 0 and net_i < 0):
                # Expanding existing position
                new_net = cum_net + net_i
                cost_basis = (cum_net * cost_basis + net_i * px_i) / new_net
                cum_net = new_net
            else:
                # Reducing or reversing position
                if abs(net_i) < abs(cum_net):
                    # Partial unwinding: cost basis remains unchanged
                    cum_net += net_i
                elif abs(net_i) == abs(cum_net):
                    # Flat
                    cum_net = 0
                    cost_basis = px_i
                else:
                    # Position flipped to opposite side
                    cum_net += net_i
                    cost_basis = px_i

            rec["cost_basis"] = float(cost_basis)
            rec["cum_net"] = int(cum_net)

        if cum_net == 0:
            cost_basis = futures_ref

        if cum_net > 0:
            pnl_pts = futures_ref - cost_basis
            pnl_status = f"กำไร (+{pnl_pts:.1f} จุด)" if pnl_pts >= 0 else f"ขาดทุน ({pnl_pts:.1f} จุด)"
        elif cum_net < 0:
            pnl_pts = cost_basis - futures_ref
            pnl_status = f"กำไร (+{pnl_pts:.1f} จุด)" if pnl_pts >= 0 else f"ขาดทุน ({pnl_pts:.1f} จุด)"
        else:
            pnl_pts = 0.0
            pnl_status = "พอร์ตว่าง / เท่าทุน"

        # 20-day rolling Flow Z-Score
        recent_flows = [r["foreign_net"] for r in records[-20:]]
        latest_flow = recent_flows[-1] if recent_flows else 0
        if len(recent_flows) >= 3:
            m = float(np.mean(recent_flows))
            s = float(np.std(recent_flows))
            z_score = float((latest_flow - m) / s) if s > 1e-4 else 0.0
        else:
            z_score = 0.0

        is_outlier = abs(z_score) >= 1.5
        if is_outlier:
            tag = "ซื้อหนัก" if z_score > 0 else "ขายหนัก"
            z_desc = f"🚨 Outlier {tag} (Z = {z_score:+.2f} SD)"
        else:
            z_desc = f"ปกติ (Z = {z_score:+.2f} SD)"

        # 5-day Price-Flow Divergence
        n_div = min(5, len(records))
        if n_div >= 2:
            p_latest = records[-1]["settlement_price"]
            p_prev5 = records[-n_div]["settlement_price"]
            price_diff = p_latest - p_prev5
            flow_sum_5d = sum(r["foreign_net"] for r in records[-n_div:])

            if price_diff >= 3.0 and flow_sum_5d <= -5000:
                divergence_text = f"⚠️ Bearish (ราคาขึ้น {price_diff:+.1f} แต่ฝรั่งขาย {flow_sum_5d:+,})"
            elif price_diff <= -3.0 and flow_sum_5d >= 5000:
                divergence_text = f"💡 Bullish (ราคาย่อ {price_diff:+.1f} แต่ฝรั่งซื้อ {flow_sum_5d:+,})"
            elif (price_diff > 0 and flow_sum_5d > 0) or (price_diff < 0 and flow_sum_5d < 0):
                divergence_text = "สอดคล้องกับราคา (Confluent)"
            else:
                divergence_text = "ไม่มี Divergence เด่นชัด (Neutral)"
        else:
            divergence_text = "ข้อมูลไม่พอวิเคราะห์ Divergence"

        return {
            "cum_foreign_net": int(cum_net),
            "cost_basis": float(cost_basis),
            "pnl_pts": float(pnl_pts),
            "pnl_status": pnl_status,
            "z_score": float(z_score),
            "z_desc": z_desc,
            "is_outlier": is_outlier,
            "divergence_text": divergence_text,
            "history_days": len(records),
            "series_data": records
        }
    except Exception as e:
        safe_e = _redact_err(e, auth_token)
        print(f"[FOOTPRINT] Warning: analyze_foreign_footprint failed: {safe_e}")
        return {
            "cum_foreign_net": None,
            "cost_basis": None,
            "pnl_pts": None,
            "pnl_status": "Unavailable (Error)",
            "z_score": None,
            "z_desc": "เกิดข้อผิดพลาดในการดึงข้อมูล",
            "is_outlier": False,
            "divergence_text": "N/A",
            "history_days": 0,
            "series_data": [],
            "error": safe_e
        }

def analyze_options_footprint(
    pipeline_url: str,
    auth_token: str,
    t_0: str,
    t_minus_1: str,
    front_series: str,
    futures_ref_t0: float,
    futures_ref_tprev: float,
    T_front_t0: float,
    T_front_tprev: float,
    r_rf: float,
    front_opts_t0_df: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Pairs Foreign Call/Put flow with strike-level delta OI and delta IV
    between T_0 and T_-1 to uncover institutional options positioning intent.
    """
    try:
        # 1. Fetch Foreign Options Net from eod_investor_types
        sql_inv = """
        SELECT category, foreign_net 
        FROM eod_investor_types 
        WHERE trade_date = ? AND (category LIKE '%Option%' OR category LIKE '%Call%' OR category LIKE '%Put%');
        """
        _, rows_inv = execute_turso_sql(pipeline_url, auth_token, sql_inv, [t_0])
        f_call_net = 0
        f_put_net = 0
        for r in rows_inv:
            cat = str(r[0])
            val = _safe_int(r[1])
            if "Call" in cat:
                f_call_net += val
            elif "Put" in cat:
                f_put_net += val

        # 2. Fetch Options Series at T_0 (reuse in-memory front_opts when supplied) and T_-1 for front_series
        short_series = front_series[3:] if front_series.startswith("S50") and len(front_series) == 6 else front_series
        sql_opts = """
        SELECT option_type, strike, settlement_price, oi
        FROM eod_options_series 
        WHERE trade_date = ? AND (series IN (?, ?) OR symbol LIKE ?);
        """
        if front_opts_t0_df is not None:
            rows_o0 = [
                (r["option_type"], r["strike"], r["settlement_price"], r["oi"])
                for _, r in front_opts_t0_df.iterrows()
                if r["option_type"] is not None and r["strike"] is not None
            ]
        else:
            _, rows_o0 = execute_turso_sql(pipeline_url, auth_token, sql_opts, [t_0, front_series, short_series, f"{front_series}%"])
        _, rows_oprev = execute_turso_sql(pipeline_url, auth_token, sql_opts, [t_minus_1, front_series, short_series, f"{front_series}%"])

        prev_map = {}
        for r in rows_oprev:
            try:
                if not r or len(r) < 4 or r[0] is None or r[1] is None:
                    continue
                otype = str(r[0]).strip().upper()
                if otype not in ("C", "P"):
                    continue
                strike = float(r[1])
                if not math.isfinite(strike):
                    continue
                px = float(r[2]) if r[2] is not None and math.isfinite(float(r[2])) else None
                oi = _safe_int(r[3])
                prev_map[(otype, strike)] = {"px": px, "oi": oi}
            except (TypeError, ValueError):
                continue

        call_candidates = []
        put_candidates = []

        for r in rows_o0:
            try:
                if not r or len(r) < 4 or r[0] is None or r[1] is None:
                    continue
                otype = str(r[0]).strip().upper()
                if otype not in ("C", "P"):
                    continue
                strike = float(r[1])
                if not math.isfinite(strike):
                    continue
                px_0 = float(r[2]) if r[2] is not None and math.isfinite(float(r[2])) else 0.0
                oi_0 = _safe_int(r[3])
            except (TypeError, ValueError):
                continue

            prev_info = prev_map.get((otype, strike))
            if prev_info is not None:
                px_prev = prev_info["px"]
                oi_prev = prev_info["oi"]
            else:
                # Newly listed strike on T_0: prior OI is 0 and prior IV is unknown (do not copy T_0).
                px_prev = None
                oi_prev = 0
            doi = oi_0 - oi_prev

            # Calculate IV at T_0 and T_-1
            iv_0 = calculate_implied_vol(px_0, futures_ref_t0, strike, T_front_t0, r_rf, otype)
            iv_prev = (
                calculate_implied_vol(px_prev, futures_ref_tprev, strike, T_front_tprev, r_rf, otype)
                if px_prev is not None and px_prev > 0
                else None
            )

            is_valid_0 = (iv_0 is not None and not np.isnan(iv_0))
            is_valid_prev = (iv_prev is not None and not np.isnan(iv_prev))
            if is_valid_0 and is_valid_prev:
                div = (iv_0 - iv_prev) * 100.0
            else:
                # W4: ห้ามใช้ 0.0 แทน "ไม่รู้" เพราะ 0.0 ถูกตีความเป็น div <= 0
                # = "Call Writing / Cap Resistance" ซึ่งเป็นการสรุปจากอากาศ
                div = None

            item = {
                "strike": strike,
                "oi_0": oi_0,
                "doi": doi,
                "iv_0": iv_0,
                "div": div
            }

            if otype == "C":
                call_candidates.append(item)
            elif otype == "P":
                put_candidates.append(item)

        # Intent threshold scales with the day's own dispersion. A fixed 0.5 vol-pt
        # cut flipped a strike from "accumulation" to "aggressive buying" on a 0.03
        # move; 1.5x the median |dIV| across the chain adapts to how quiet the day is.
        _divs = sorted(abs(c["div"]) for c in (call_candidates + put_candidates) if c["div"] is not None)
        if _divs:
            div_threshold = max(OPTIONS_INTENT_MIN_DIV, OPTIONS_INTENT_DIV_MULT * _divs[len(_divs) // 2])
        else:
            div_threshold = OPTIONS_INTENT_MIN_DIV

        def _intent(div_value, kind):
            """kind: 'call' or 'put'. Never guesses from a missing dIV."""
            if div_value is None:
                return "IV เปลี่ยนไม่ได้ (ข้อมูลไม่พอ) — งดสรุปเจตนา"
            if div_value > div_threshold:
                if kind == "call":
                    return f"Aggressive Call Buying (เก็งกำไรทะลุต้าน, ΔIV {div_value:+.2f} > เกณฑ์ {div_threshold:.2f})"
                return f"Aggressive Put Buying / Downside Hedging (ประกันขาลง, ΔIV {div_value:+.2f} > เกณฑ์ {div_threshold:.2f})"
            if div_value <= 0.0:
                if kind == "call":
                    return f"Call Writing / Cap Resistance (ล็อกแนวต้าน/เก็บพรีเมียม, ΔIV {div_value:+.2f})"
                return f"Put Writing / Floor Support (ขาย Put ล็อกฐานแนวรับ, ΔIV {div_value:+.2f})"
            if kind == "call":
                return f"Call Accumulation (สะสม Call, ΔIV {div_value:+.2f} ไม่ถึงเกณฑ์ {div_threshold:.2f})"
            return f"Put Accumulation (สะสม Put, ΔIV {div_value:+.2f} ไม่ถึงเกณฑ์ {div_threshold:.2f})"

        # Top Call Strike with positive delta OI
        calls_pos = [c for c in call_candidates if c["doi"] > 0]
        if calls_pos:
            top_call = max(calls_pos, key=lambda x: x["doi"])
            top_call_strike = float(top_call["strike"])
            top_call_doi = int(top_call["doi"])
            top_call_div = top_call["div"]  # None = IV เปลี่ยนไม่ได้
            call_intent = _intent(top_call_div, "call")
        else:
            top_call_strike = None
            top_call_doi = 0
            top_call_div = None
            call_intent = "ไม่มีการเปลี่ยนแปลง OI ที่มีนัยสำคัญ"

        # Top Put Strike with positive delta OI
        puts_pos = [p for p in put_candidates if p["doi"] > 0]
        if puts_pos:
            top_put = max(puts_pos, key=lambda x: x["doi"])
            top_put_strike = float(top_put["strike"])
            top_put_doi = int(top_put["doi"])
            top_put_div = top_put["div"]  # None = IV เปลี่ยนไม่ได้
            put_intent = _intent(top_put_div, "put")
        else:
            top_put_strike = None
            top_put_doi = 0
            top_put_div = None
            put_intent = "ไม่มีการเปลี่ยนแปลง OI ที่มีนัยสำคัญ"

        return {
            "foreign_call_net": f_call_net,
            "foreign_put_net": f_put_net,
            "top_call_strike": top_call_strike,
            "top_call_doi": top_call_doi,
            "top_call_div": top_call_div,
            "div_threshold": div_threshold,
            "call_intent": call_intent,
            "top_put_strike": top_put_strike,
            "top_put_doi": top_put_doi,
            "top_put_div": top_put_div,
            "put_intent": put_intent
        }
    except Exception as e:
        safe_e = _redact_err(e, auth_token)
        print(f"[OPTIONS_FOOTPRINT] Warning: analyze_options_footprint failed: {safe_e}")
        return {
            "foreign_call_net": None,
            "foreign_put_net": None,
            "top_call_strike": None,
            "top_call_doi": 0,
            "top_call_div": None,
            "call_intent": "ไม่สามารถวิเคราะห์ได้ (เกิดข้อผิดพลาดในการดึงข้อมูล)",
            "top_put_strike": None,
            "top_put_doi": 0,
            "top_put_div": None,
            "put_intent": "ไม่สามารถวิเคราะห์ได้ (เกิดข้อผิดพลาดในการดึงข้อมูล)",
            "error": safe_e
        }

# ==============================================================================
# INTRADAY WARM-UP ANALYTICS (REALIZED VOLATILITY, VOLUME PROFILE, LATE SESSION)
# ==============================================================================

def _parse_bkk_timestamp(ts_val: Any) -> Optional[datetime.datetime]:
    """Parses ISO/space/UTC/naive timestamp strings into a BKK_TZ-aware datetime."""
    if ts_val is None:
        return None
    ts_str = str(ts_val).strip()
    if not ts_str:
        return None
    if ts_str.endswith("Z"):
        ts_str = ts_str[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(ts_str)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                dt = datetime.datetime.strptime(ts_str[:19], fmt)
                break
            except ValueError:
                dt = None
        if dt is None:
            return None
    if dt.tzinfo is not None:
        return dt.astimezone(BKK_TZ)
    if hasattr(BKK_TZ, "localize"):
        return BKK_TZ.localize(dt)
    return dt.replace(tzinfo=BKK_TZ)


def _extract_observed_1min_buckets(raw_rows: List[Any], trade_date: str) -> Dict[str, float]:
    """Maps observed last price to TFEX 1-minute buckets (clamping 12:30/16:55 close snapshots)."""
    observed_by_minute: Dict[str, float] = {}
    if not raw_rows:
        return observed_by_minute
    for r in raw_rows:
        if not r or len(r) < 2 or r[1] is None:
            continue
        try:
            raw_px = float(r[1])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(raw_px) or raw_px <= 0:
            continue
        px = raw_px
        dt_bkk = _parse_bkk_timestamp(r[0])
        if dt_bkk is not None:
            m_k = dt_bkk.strftime("%Y-%m-%d %H:%M:00")
        else:
            ts_str = str(r[0])
            m_k = ts_str[:16] + ":00" if len(ts_str) >= 16 else ts_str
        # Clamp session close snapshots (12:30 -> 12:29, 16:55 -> 16:54) to bar grid
        if m_k == f"{trade_date} 12:30:00":
            m_k = f"{trade_date} 12:29:00"
        elif m_k == f"{trade_date} 16:55:00":
            m_k = f"{trade_date} 16:54:00"
        observed_by_minute[m_k] = px
    return observed_by_minute


def resample_cdc_to_1min_prices(raw_rows: List[Any], trade_date: str) -> List[float]:
    """
    Resamples irregular CDC ticks into continuous 1-minute bars using forward fill (ffill).
    Generates standard 355-minute TFEX trading grid (09:45-12:30, 13:45-16:55)
    to prevent Realized Volatility (RV) distortion from irregular event capture.
    """
    observed_by_minute = _extract_observed_1min_buckets(raw_rows, trade_date)
    if not observed_by_minute:
        return []

    # Generate TFEX regular 1-minute grid (exactly 355 bars: 165 morning + 190 afternoon)
    grid = []
    # Morning: 09:45:00 to 12:29:00 (165 bars)
    cur = datetime.datetime.strptime(f"{trade_date} 09:45:00", "%Y-%m-%d %H:%M:%S")
    end_m = datetime.datetime.strptime(f"{trade_date} 12:30:00", "%Y-%m-%d %H:%M:%S")
    while cur < end_m:
        grid.append(cur.strftime("%Y-%m-%d %H:%M:00"))
        cur += datetime.timedelta(minutes=1)
    # Afternoon: 13:45:00 to 16:54:00 (190 bars)
    cur = datetime.datetime.strptime(f"{trade_date} 13:45:00", "%Y-%m-%d %H:%M:%S")
    end_a = datetime.datetime.strptime(f"{trade_date} 16:55:00", "%Y-%m-%d %H:%M:%S")
    while cur < end_a:
        grid.append(cur.strftime("%Y-%m-%d %H:%M:00"))
        cur += datetime.timedelta(minutes=1)

    # Forward fill prices across the continuous grid up to the last observed timestamp
    # (never pad 0.0-return bars after a half-day / early close)
    valid_observed = [ts for ts in observed_by_minute if ts in grid]
    if not valid_observed:
        return []
    max_observed_ts = max(valid_observed)
    resampled_prices: List[float] = []
    last_known = None
    for m_ts in grid:
        if m_ts > max_observed_ts:
            break
        if m_ts in observed_by_minute:
            last_known = observed_by_minute[m_ts]
        if last_known is not None:
            resampled_prices.append(last_known)

    return resampled_prices


def resample_cdc_to_5min_prices(raw_rows: List[Any], trade_date: str) -> List[float]:
    """
    Resamples CDC ticks to 5-minute frequency bars (09:45, 09:50, ..., 16:50, 16:54)
    to dampen microstructure noise / bid-ask bounce in Realized Volatility (RV) calculations.
    """
    prices_1m = resample_cdc_to_1min_prices(raw_rows, trade_date)
    if not prices_1m:
        return []
    # Sample every 5th minute: index 0, 5, 10, ...
    prices_5m = prices_1m[::5]
    if (len(prices_1m) - 1) % 5 != 0:
        prices_5m.append(prices_1m[-1])
    return prices_5m


def compute_intraday_rv(
    pipeline_url: str,
    auth_token: str,
    trade_date: str,
    front_series: str,
    atm_iv: float,
    t0_bars: Optional[List[Any]] = None,
) -> dict:
    """
    Fetches 1-minute candlestick data from Turso (futures_snapshots / spot_snapshots),
    resamples to 5-minute bars to eliminate microstructure noise,
    incorporates overnight gap ln(O_t / C_t-1)^2 for full-day close-to-close RV,
    persists/upserts into daily_realized_vol table, and compares RV vs ATM IV.
    """
    now_bkk = datetime.datetime.now(BKK_TZ)
    updated_at_bkk = now_bkk.strftime("%Y-%m-%d %H:%M:%S")

    try:
        # 1. Fetch 1-minute futures bars for the given trade_date (or reuse in-run t0_bars)
        if t0_bars is not None:
            rows_fut = t0_bars
        else:
            day_start = trade_date
            day_end = (datetime.date.fromisoformat(trade_date) + datetime.timedelta(days=1)).isoformat()
            sql_fut = """
            SELECT captured_at_bkk, last 
            FROM futures_snapshots 
            WHERE symbol = ? AND captured_at_bkk >= ? AND captured_at_bkk < ? AND last IS NOT NULL AND last > 0 
            ORDER BY captured_at_bkk ASC;
            """
            _, rows_fut = execute_turso_sql(pipeline_url, auth_token, sql_fut, [front_series, day_start, day_end])
        observed_buckets = _extract_observed_1min_buckets(rows_fut, trade_date)
        grid_set = set()
        _cur = datetime.datetime.strptime(f"{trade_date} 09:45:00", "%Y-%m-%d %H:%M:%S")
        _end_m = datetime.datetime.strptime(f"{trade_date} 12:30:00", "%Y-%m-%d %H:%M:%S")
        while _cur < _end_m:
            grid_set.add(_cur.strftime("%Y-%m-%d %H:%M:00"))
            _cur += datetime.timedelta(minutes=1)
        _cur = datetime.datetime.strptime(f"{trade_date} 13:45:00", "%Y-%m-%d %H:%M:%S")
        _end_a = datetime.datetime.strptime(f"{trade_date} 16:55:00", "%Y-%m-%d %H:%M:%S")
        while _cur < _end_a:
            grid_set.add(_cur.strftime("%Y-%m-%d %H:%M:00"))
            _cur += datetime.timedelta(minutes=1)
        bar_count = sum(1 for ts in observed_buckets if ts in grid_set)
        if bar_count < 10:
            return {
                "rv_annualized": None,
                "bar_count": bar_count,
                "is_valid_rv": False,
                "iv_rv_spread": None,
                "vol_regime_desc": f"[INSUFFICIENT FUTURES DATA] มีเพียง {bar_count}/10 บาร์ (ต้องการอย่างน้อย 10 บาร์)"
            }

        is_valid_rv = (bar_count >= 310)

        # Resample to 5-minute bars to eliminate microstructure noise & bid-ask bounce
        prices_5m = resample_cdc_to_5min_prices(rows_fut, trade_date)
        log_returns_5m = [
            math.log(prices_5m[i] / prices_5m[i - 1]) 
            for i in range(1, len(prices_5m)) 
            if prices_5m[i] > 0 and prices_5m[i - 1] > 0
        ]
        intraday_var = sum(r * r for r in log_returns_5m)

        # Close-to-Close RV incorporating Overnight Gap: ln(O_t / C_t_minus_1)^2
        overnight_var = 0.0
        min_prev_ts = f"{(datetime.date.fromisoformat(trade_date) - datetime.timedelta(days=14)).isoformat()} 00:00:00"
        sql_prev = """
        SELECT last FROM futures_snapshots 
        WHERE symbol = ? AND captured_at_bkk >= ? AND captured_at_bkk < ? AND last IS NOT NULL AND last > 0 
        ORDER BY captured_at_bkk DESC LIMIT 1;
        """
        _, rows_prev = execute_turso_sql(pipeline_url, auth_token, sql_prev, [front_series, min_prev_ts, f"{trade_date} 09:00:00"])
        if rows_prev and rows_prev[0][0] is not None and float(rows_prev[0][0]) > 0:
            prev_close = float(rows_prev[0][0])
            if prices_5m and prices_5m[0] > 0 and prev_close > 0:
                r_overnight = math.log(prices_5m[0] / prev_close)
                overnight_var = r_overnight * r_overnight

        total_daily_var = overnight_var + intraday_var
        rv_annualized = math.sqrt(252.0 * total_daily_var)
        if not math.isfinite(rv_annualized):
            raise ValueError("Computed rv_annualized is non-finite")
    except Exception as e:
        safe_e = _redact_err(e, auth_token)
        print(f"[RV] Warning: compute_intraday_rv failed: {safe_e}")
        return {
            "rv_annualized": None,
            "bar_count": 0,
            "is_valid_rv": False,
            "iv_rv_spread": None,
            "vol_regime_desc": "[RV UNAVAILABLE] ไม่สามารถดึงข้อมูลได้",
            "error": safe_e
        }

    # 2. Persist / UPSERT to daily_realized_vol only for full trading days (half-day guard: bar_count >= 310)
    if is_valid_rv:
        upsert_sql = """
        INSERT INTO daily_realized_vol (trade_date, rv_annualized, bar_count, updated_at_bkk)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(trade_date) DO UPDATE SET
            rv_annualized = excluded.rv_annualized,
            bar_count = excluded.bar_count,
            updated_at_bkk = excluded.updated_at_bkk;
        """
        execute_turso_sql(pipeline_url, auth_token, upsert_sql, [trade_date, rv_annualized, bar_count, updated_at_bkk])

    # 3. Compare RV vs ATM IV
    if atm_iv is not None and atm_iv > 0:
        spread = (atm_iv - rv_annualized) * 100.0
        if not is_valid_rv:
            vol_regime_desc = f"ข้อมูล Intraday วันล่าสุดไม่เต็มวัน (มี {bar_count}/355 บาร์) — RV {rv_annualized*100:.2f}% (เพื่อการอ้างอิง)"
        elif spread >= IV_RV_SHORT_PREMIUM_MIN_SPREAD_PTS:
            vol_regime_desc = f"IV Premium สูง (Options แพงกว่าแกว่งจริง +{spread:.1f}% ≥ +{IV_RV_SHORT_PREMIUM_MIN_SPREAD_PTS:.1f} vol pts เหมาะเทรดในกรอบ)"
        elif spread > 0.5:
            vol_regime_desc = f"IV สูงกว่า RV เล็กน้อย (+{spread:.1f}% < +{IV_RV_SHORT_PREMIUM_MIN_SPREAD_PTS:.1f} vol pts — ยังไม่คุ้ม Spread/ค่าธรรมเนียม)"
        elif spread < -0.5:
            vol_regime_desc = f"RV ทะลุ IV (ตลาดแกว่งจริงแรงกว่าคาดการณ์ {rv_annualized*100:.1f}% vs {atm_iv*100:.1f}% ระวัง Breakout)"
        else:
            vol_regime_desc = f"สมดุล (IV {atm_iv*100:.1f}% สอดคล้องกับ RV {rv_annualized*100:.1f}%)"
    else:
        spread = None
        vol_regime_desc = f"RV คำนวณได้ {rv_annualized*100:.2f}% ({bar_count} บาร์) แต่ไม่มีค่า ATM IV เปรียบเทียบ"

    return {
        "rv_annualized": float(rv_annualized),
        "bar_count": bar_count,
        "is_valid_rv": is_valid_rv,
        "iv_rv_spread": float(spread) if spread is not None else None,
        "vol_regime_desc": vol_regime_desc
    }

def _aggregate_volume_profile_day(day_rows: List[Any]) -> Dict[float, float]:
    """Aggregates one trading day's (captured_at_bkk, last, volume) rows into 0.1-pt buckets."""
    daily_vol: Dict[float, float] = {}
    prev_vol = None
    for r in day_rows:
        if r[2] is None:
            continue
        px = float(r[1]) if r[1] is not None else 0.0
        tot_v = float(r[2])
        if not math.isfinite(px) or not math.isfinite(tot_v) or px <= 0:
            continue
        if prev_vol is None:
            delta_v = max(0.0, tot_v)
            prev_vol = max(0.0, tot_v)
        elif tot_v >= prev_vol:
            delta_v = tot_v - prev_vol
            prev_vol = tot_v
        else:
            delta_v = 0.0
            prev_vol = max(prev_vol, tot_v)
        # S3: SET50 futures tick = 0.1 point. Bucketing at 1.0 point collapsed
        # distinct price levels and made POC/VAH/VAL 10x coarser than the tick.
        k = round(round(px / VOLUME_PROFILE_BUCKET) * VOLUME_PROFILE_BUCKET, 1)
        daily_vol[k] = daily_vol.get(k, 0.0) + max(0.0, delta_v)
    return daily_vol


def _format_vp_fingerprint(sum_vol: Any, sum_last: Any) -> str:
    """Format a deterministic per-day fingerprint from SUM(volume) and SUM(last)."""
    return f"{float(sum_vol or 0.0):.6f}|{float(sum_last or 0.0):.6f}"


def compute_volume_profile(
    pipeline_url: str,
    auth_token: str,
    target_date: str,
    front_series: str,
    tactical_levels: dict,
    call_wall: float,
    put_wall: float,
    max_pain: float,
    lookback_days: int = 20,
    t0_bars: Optional[List[Any]] = None,
) -> dict:
    """
    Computes rolling up to 20-day Intraday Volume Profile for front quarter futures,
    extracting Point of Control (POC), Value Area High (VAH), and Value Area Low (VAL).
    Cross-checks POC/VAH/VAL with Options Walls and Max Pain for Confluence Zones.
    """
    try:
        # 1. Query cached daily histograms FIRST (bounded to 45 calendar days, < target_date)
        lookback_start = (datetime.date.fromisoformat(target_date) - datetime.timedelta(days=45)).isoformat()
        cached_profiles: Dict[str, Tuple[int, str, Dict[float, float], Optional[str], Optional[int]]] = {}
        sql_cache = """
        SELECT trade_date, bar_count, max_captured_at_bkk, profile_json, fingerprint, minute_count
        FROM daily_futures_volume_profile
        WHERE symbol = ? AND trade_date >= ? AND trade_date < ?
        ORDER BY trade_date DESC
        LIMIT ?;
        """
        try:
            _, cache_rows = execute_turso_sql(
                pipeline_url, auth_token, sql_cache,
                [front_series, lookback_start, target_date, lookback_days],
            )
        except Exception as cache_err:
            err_msg = str(cache_err).lower()
            if "no such column" in err_msg or "no such table" in err_msg:
                cache_rows = []
            else:
                raise
        for cr in cache_rows:
            if not cr or len(cr) < 4 or cr[0] is None or cr[1] is None or cr[2] is None or cr[3] is None:
                continue
            try:
                parsed = json.loads(str(cr[3]))
                if isinstance(parsed, dict):
                    prof = {round(float(k), 1): float(v) for k, v in parsed.items()}
                    cached_fp = str(cr[4]) if len(cr) >= 5 and cr[4] is not None else None
                    cached_min_cnt = int(cr[5]) if len(cr) >= 6 and cr[5] is not None else None
                    cached_profiles[str(cr[0])] = (int(cr[1]), str(cr[2]), prof, cached_fp, cached_min_cnt)
            except (ValueError, TypeError):
                continue

        # 2. Only scan futures_snapshots for unfinalized dates (t_minus_1 / target_date / gaps)
        cached_dates = sorted(cached_profiles.keys())
        prior_cached_dates = [dt for dt in cached_dates if dt < target_date]
        if prior_cached_dates:
            counts_start = prior_cached_dates[-1]
        else:
            counts_start = lookback_start

        if t0_bars is not None:
            counts_upper_op = "<"
            counts_end = target_date
        else:
            counts_upper_op = "<="
            counts_end = f"{target_date} 23:59:59"

        sql_counts = f"""
        SELECT SUBSTR(captured_at_bkk, 1, 10) as dt,
               COUNT(DISTINCT SUBSTR(captured_at_bkk, 1, 16)) as cnt,
               COUNT(*) as raw_count,
               MAX(captured_at_bkk) as max_ts,
               SUM(COALESCE(volume, 0)) as sum_vol,
               SUM(COALESCE(last, 0)) as sum_last
        FROM futures_snapshots 
        WHERE captured_at_bkk >= ? AND captured_at_bkk {counts_upper_op} ? AND symbol = ?
        GROUP BY dt
        ORDER BY dt DESC 
        LIMIT ?;
        """
        _, rows_counts = execute_turso_sql(
            pipeline_url, auth_token, sql_counts,
            [counts_start, counts_end, front_series, lookback_days],
            max_attempts=1,
        )

        counts_by_day: Dict[str, Tuple[int, Optional[int], Optional[str], Optional[str]]] = {}
        for r in rows_counts:
            dt = str(r[0])
            cnt = int(r[1] or 0)
            raw_cnt = int(r[2]) if len(r) >= 4 and r[2] is not None else None
            max_ts = str(r[3]) if len(r) >= 4 and r[3] is not None else None
            fp = _format_vp_fingerprint(r[4], r[5]) if len(r) >= 6 else None
            counts_by_day[dt] = (cnt, raw_cnt, max_ts, fp)

        if t0_bars is not None:
            counts_by_day.pop(target_date, None)
            if t0_bars:
                t0_ts = [str(b[0]) for b in t0_bars if b and len(b) >= 1 and b[0] is not None]
                t0_cnt = len({ts[:16] for ts in t0_ts})
                t0_raw_cnt = len(t0_bars)
                t0_max_ts = max(t0_ts) if t0_ts else None
                t0_fp = _format_vp_fingerprint(
                    sum(float(b[2] or 0.0) for b in t0_bars),
                    sum(float(b[1] or 0.0) for b in t0_bars),
                )
                counts_by_day[target_date] = (t0_cnt, t0_raw_cnt, t0_max_ts, t0_fp)

        finalized_prior_dates = [dt for dt in cached_dates if dt < counts_start]
        all_dates = sorted(set(finalized_prior_dates) | set(counts_by_day.keys()))
        if len(all_dates) > lookback_days:
            all_dates = all_dates[-lookback_days:]

        warmup_days = len(all_dates)
        valid_days = 0
        for dt in all_dates:
            if dt in counts_by_day:
                if counts_by_day[dt][0] >= 310:
                    valid_days += 1
            elif dt in cached_profiles and (cached_profiles[dt][4] if cached_profiles[dt][4] is not None else cached_profiles[dt][0]) >= 310:
                valid_days += 1

        if warmup_days == 0:
            return {
                "poc": None,
                "vah": None,
                "val": None,
                "warmup_days": 0,
                "valid_days": 0,
                "confluence_text": "[NO INTRADAY VOLUME DATA]"
            }

        day_meta: List[Tuple[str, int, Optional[int], Optional[str], Optional[str]]] = []
        for dt in all_dates:
            if dt in counts_by_day:
                day_bar_cnt, raw_cnt, max_ts, fp = counts_by_day[dt]
            else:
                c_raw_cnt, c_max_ts, _, c_fp, c_min_cnt = cached_profiles[dt]
                day_bar_cnt = c_min_cnt if c_min_cnt is not None else c_raw_cnt
                raw_cnt, max_ts, fp = c_raw_cnt, c_max_ts, c_fp
            # Guard roll-gap / pre-roll distortion: once front_series has at least one full
            # trading day (valid_days > 0), exclude illiquid historical days (< 310 bars)
            # from the prior back-month period.
            if valid_days > 0 and dt < target_date and day_bar_cnt < 310:
                continue
            day_meta.append((dt, day_bar_cnt, raw_cnt, max_ts, fp))

        # 3. Partition into cache hits, in-run t0_bars, and missed/stale days to fetch
        vol_by_price: Dict[float, float] = {}
        dates_to_fetch: List[str] = []
        meta_by_day = {dt: (min_cnt, raw_cnt, max_ts, fp) for dt, min_cnt, raw_cnt, max_ts, fp in day_meta}
        to_upsert: List[Tuple[str, int, int, str, Optional[str], Dict[float, float]]] = []
        total_bar_rows = 0

        for dt, min_cnt, raw_cnt, max_ts, fp in day_meta:
            if dt == target_date:
                if t0_bars is not None:
                    total_bar_rows += len(t0_bars)
                    daily_prof = _aggregate_volume_profile_day(t0_bars)
                    for k, v in daily_prof.items():
                        vol_by_price[k] = vol_by_price.get(k, 0.0) + v
                    if raw_cnt is not None and max_ts is not None:
                        t0_fp = fp if fp is not None else _format_vp_fingerprint(
                            sum(float(b[2] or 0.0) for b in t0_bars),
                            sum(float(b[1] or 0.0) for b in t0_bars),
                        )
                        to_upsert.append((dt, raw_cnt, min_cnt, max_ts, t0_fp, daily_prof))
                else:
                    dates_to_fetch.append(dt)
            elif dt not in counts_by_day:
                cached = cached_profiles[dt]
                total_bar_rows += cached[0]
                for k, v in cached[2].items():
                    vol_by_price[k] = vol_by_price.get(k, 0.0) + v
            else:
                cached = cached_profiles.get(dt)
                fp_matches = (fp is None) or (cached is not None and cached[3] == fp)
                if (
                    cached is not None
                    and raw_cnt is not None
                    and max_ts is not None
                    and cached[0] == raw_cnt
                    and cached[1] == max_ts
                    and fp_matches
                ):
                    total_bar_rows += raw_cnt
                    for k, v in cached[2].items():
                        vol_by_price[k] = vol_by_price.get(k, 0.0) + v
                else:
                    dates_to_fetch.append(dt)

        # 4. Fetch full 1-minute rows ONLY for cache-missed / stale / uncached t_0 days
        if dates_to_fetch:
            ranges: List[Tuple[str, str]] = []
            for dt in dates_to_fetch:
                d_next = (datetime.date.fromisoformat(dt) + datetime.timedelta(days=1)).isoformat()
                if ranges and ranges[-1][1] == dt:
                    ranges[-1] = (ranges[-1][0], d_next)
                else:
                    ranges.append((dt, d_next))

            sql_bars = """
            SELECT captured_at_bkk, last, volume 
            FROM futures_snapshots 
            WHERE symbol = ? AND captured_at_bkk >= ? AND captured_at_bkk < ?
            ORDER BY captured_at_bkk ASC;
            """
            if len(ranges) == 1:
                r_start, r_end = ranges[0]
                _, rows_bars = execute_turso_sql(
                    pipeline_url, auth_token, sql_bars,
                    [front_series, r_start, r_end],
                    max_attempts=1,
                )
            else:
                requests_list = [
                    {
                        "type": "execute",
                        "stmt": {
                            "sql": sql_bars.strip(),
                            "args": [to_turso_arg(a) for a in (front_series, r_start, r_end)],
                        },
                    }
                    for r_start, r_end in ranges
                ]
                requests_list.append({"type": "close"})
                pipeline_results = execute_turso_pipeline(
                    pipeline_url, auth_token,
                    requests_list=requests_list,
                    max_attempts=1,
                )
                rows_bars = []
                for item in pipeline_results[:len(ranges)]:
                    _, part_rows = parse_turso_result(item)
                    rows_bars.extend(part_rows)

            if rows_bars:
                total_bar_rows += len(rows_bars)
                bars_by_day: Dict[str, List[Any]] = {}
                for r in rows_bars:
                    bars_by_day.setdefault(str(r[0])[:10], []).append(r)

                for dt in dates_to_fetch:
                    day_rows = bars_by_day.get(dt, [])
                    daily_prof = _aggregate_volume_profile_day(day_rows)
                    for k, v in daily_prof.items():
                        vol_by_price[k] = vol_by_price.get(k, 0.0) + v
                    min_cnt, raw_cnt, max_ts, fp = meta_by_day[dt]
                    if raw_cnt is not None and max_ts is not None and day_rows:
                        day_fp = fp if fp is not None else _format_vp_fingerprint(
                            sum(float(b[2] or 0.0) for b in day_rows),
                            sum(float(b[1] or 0.0) for b in day_rows),
                        )
                        to_upsert.append((dt, raw_cnt, min_cnt, max_ts, day_fp, daily_prof))

        if total_bar_rows < 10:
            return {
                "poc": None,
                "vah": None,
                "val": None,
                "warmup_days": warmup_days,
                "valid_days": valid_days,
                "confluence_text": "[NO INTRADAY VOLUME DATA]"
            }

        # 5. Persist newly computed / refreshed daily histograms
        if to_upsert:
            updated_at_bkk = datetime.datetime.now(BKK_TZ).strftime("%Y-%m-%d %H:%M:%S")
            placeholders = ", ".join(["(?, ?, ?, ?, ?, ?, ?, ?)"] * len(to_upsert))
            upsert_vp_sql = f"""
            INSERT INTO daily_futures_volume_profile (
                trade_date, symbol, bar_count, minute_count, max_captured_at_bkk, fingerprint, profile_json, updated_at_bkk
            ) VALUES {placeholders}
            ON CONFLICT(trade_date, symbol) DO UPDATE SET
                bar_count = excluded.bar_count,
                minute_count = excluded.minute_count,
                max_captured_at_bkk = excluded.max_captured_at_bkk,
                fingerprint = excluded.fingerprint,
                profile_json = excluded.profile_json,
                updated_at_bkk = excluded.updated_at_bkk;
            """
            upsert_params: List[Any] = []
            for dt, raw_cnt, min_cnt, max_ts_val, fp_val, daily_prof in to_upsert:
                prof_json = json.dumps(
                    {str(k): v for k, v in sorted(daily_prof.items()) if math.isfinite(k) and math.isfinite(v)},
                    separators=(",", ":"),
                    allow_nan=False,
                )
                upsert_params.extend([dt, front_series, raw_cnt, min_cnt, max_ts_val, fp_val, prof_json, updated_at_bkk])
            execute_turso_sql(pipeline_url, auth_token, upsert_vp_sql, upsert_params)

        total_v = sum(vol_by_price.values()) if vol_by_price else 0.0
        if not vol_by_price or total_v <= 0:
            return {
                "poc": None,
                "vah": None,
                "val": None,
                "warmup_days": warmup_days,
                "valid_days": valid_days,
                "confluence_text": "[NO INTRADAY VOLUME DATA]"
            }

        total_v = sum(vol_by_price.values())
        poc = max(vol_by_price.keys(), key=lambda k: vol_by_price[k])

        sorted_prices = sorted(vol_by_price.keys())
        poc_idx = sorted_prices.index(poc)
        va_prices = {poc}
        current_v = vol_by_price[poc]
        target_v = 0.70 * total_v

        up_idx = poc_idx + 1
        down_idx = poc_idx - 1

        while current_v < target_v and (up_idx < len(sorted_prices) or down_idx >= 0):
            vol_up = vol_by_price[sorted_prices[up_idx]] if up_idx < len(sorted_prices) else -1
            vol_down = vol_by_price[sorted_prices[down_idx]] if down_idx >= 0 else -1

            if vol_up >= vol_down and up_idx < len(sorted_prices):
                va_prices.add(sorted_prices[up_idx])
                current_v += vol_up
                up_idx += 1
            elif down_idx >= 0:
                va_prices.add(sorted_prices[down_idx])
                current_v += vol_down
                down_idx -= 1
            else:
                break

        vah = max(va_prices)
        val = min(va_prices)

        # 4. Cross-check Confluence Zone with Options levels
        opts_levels = [
            ("Max Pain", max_pain),
            ("Call Wall", call_wall),
            ("Put Wall", put_wall),
        ]
        if tactical_levels.get("res_1") is not None:
            opts_levels.append(("ต้าน 1", tactical_levels["res_1"]))
        if tactical_levels.get("sup_1") is not None:
            opts_levels.append(("รับ 1", tactical_levels["sup_1"]))

        confluences = []
        for name, lvl in opts_levels:
            if abs(poc - lvl) <= 3.0:
                confluences.append(f"POC ({poc:.0f}) ชน {name} ({lvl:.0f}) ➔ ปะทะหลัก")
            elif abs(vah - lvl) <= 3.0:
                confluences.append(f"VAH ({vah:.0f}) ชน {name} ({lvl:.0f}) ➔ ต้านคอนกรีต")
            elif abs(val - lvl) <= 3.0:
                confluences.append(f"VAL ({val:.0f}) ชน {name} ({lvl:.0f}) ➔ รับคอนกรีต")

        confluence_text = " | ".join(confluences[:2]) if confluences else "กรอบ Volume Profile สอดคล้องกับการเคลื่อนไหวในวัน"

        return {
            "poc": float(poc),
            "vah": float(vah),
            "val": float(val),
            "warmup_days": warmup_days,
            "valid_days": valid_days,
            "confluence_text": confluence_text
        }
    except Exception as e:
        safe_e = _redact_err(e, auth_token)
        print(f"[VOL_PROFILE] Warning: compute_volume_profile failed: {safe_e}")
        return {
            "poc": None,
            "vah": None,
            "val": None,
            "warmup_days": 0,
            "valid_days": 0,
            "confluence_text": "[VOLUME PROFILE UNAVAILABLE]",
            "error": safe_e
        }

def analyze_late_session_flow(
    pipeline_url: str,
    auth_token: str,
    trade_date: str,
    front_series: str,
    foreign_net: int,
    t0_bars: Optional[List[Any]] = None,
) -> dict:
    """
    Examines the last 25 minutes (16:30 - 16:55) of trading on trade_date.
    Analyzes price trajectory, Futures-Spot Basis expansion/contraction,
    and interprets market closing pressure combined with Foreign Net flow.
    """
    try:
        start_ts = f"{trade_date} 16:30:00"
        end_ts = f"{trade_date} 16:55:00"

        if t0_bars is not None:
            dt_start = _parse_bkk_timestamp(start_ts)
            dt_end = _parse_bkk_timestamp(end_ts)
            parsed_fut = []
            for r in t0_bars:
                if not r or len(r) < 2 or r[1] is None:
                    continue
                try:
                    px_f = float(r[1])
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(px_f) or px_f <= 0:
                    continue
                dt_r = _parse_bkk_timestamp(r[0])
                if dt_r is not None and dt_start is not None and dt_end is not None and dt_start <= dt_r <= dt_end:
                    parsed_fut.append((dt_r, (r[0], px_f)))
            parsed_fut.sort(key=lambda pair: pair[0])
            rows_fut = [pair[1] for pair in parsed_fut]
        else:
            sql_fut = """
            SELECT captured_at_bkk, last 
            FROM futures_snapshots 
            WHERE symbol = ? AND captured_at_bkk >= ? AND captured_at_bkk <= ? AND last IS NOT NULL AND last > 0 
            ORDER BY captured_at_bkk ASC;
            """
            _, rows_fut = execute_turso_sql(pipeline_url, auth_token, sql_fut, [front_series, start_ts, end_ts])

        sql_spot = """
        SELECT captured_at_bkk, last 
        FROM spot_snapshots 
        WHERE symbol = 'SET50' AND captured_at_bkk >= ? AND captured_at_bkk <= ? AND last IS NOT NULL AND last > 0 
        ORDER BY captured_at_bkk ASC;
        """
        _, rows_spot = execute_turso_sql(pipeline_url, auth_token, sql_spot, [start_ts, end_ts])

        if not rows_fut or len(rows_fut) < 2:
            return {
                "late_fut_delta": None,
                "late_basis_close": None,
                "late_basis_delta": None,
                "has_data": False,
                "late_session_desc": "⚪ ข้อมูลท้ายตลาดยังไม่เพียงพอในการตรวจจับแรงปิด"
            }

        f_start = float(rows_fut[0][1])
        f_close = float(rows_fut[-1][1])
        if not (math.isfinite(f_start) and math.isfinite(f_close)):
            return {
                "late_fut_delta": None,
                "late_basis_close": None,
                "late_basis_delta": None,
                "has_data": False,
                "late_session_desc": "⚪ ข้อมูลราคาฟิวเจอร์สช่วงท้ายตลาดไม่ถูกต้อง"
            }
        late_fut_delta = f_close - f_start

        parsed_spot = []
        for r in rows_spot:
            if not r or len(r) < 2 or r[1] is None:
                continue
            try:
                px_s = float(r[1])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(px_s) or px_s <= 0:
                continue
            dt_s = _parse_bkk_timestamp(r[0])
            if dt_s is not None:
                parsed_spot.append((dt_s, px_s))

        def _nearest_spot(target_ts: Any, max_window_sec: float = 60.0) -> Optional[float]:
            dt_f = _parse_bkk_timestamp(target_ts)
            if dt_f is None or not parsed_spot:
                return None
            best_px = None
            best_diff = None
            for dt_s, px_s in parsed_spot:
                diff = abs((dt_s - dt_f).total_seconds())
                if diff <= max_window_sec and (best_diff is None or diff < best_diff):
                    best_diff = diff
                    best_px = px_s
            return best_px

        s_start = _nearest_spot(rows_fut[0][0])
        s_close = _nearest_spot(rows_fut[-1][0])
        if s_start is None or s_close is None:
            return {
                "late_fut_delta": None,
                "late_basis_close": None,
                "late_basis_delta": None,
                "has_data": False,
                "late_session_desc": "⚪ ข้อมูล Spot ช่วงท้ายตลาดยังไม่เพียงพอสำหรับคำนวณ Basis"
            }

        basis_start = f_start - s_start
        basis_close = f_close - s_close
        late_basis_delta = basis_close - basis_start

        if foreign_net > 0 and late_fut_delta > 0.3 and late_basis_delta >= 0:
            late_session_desc = "🟢 ต่างชาติซื้อ + ท้ายตลาดไล่ราคา Basis ขยับขึ้น ปิดใกล้ High มีโอกาสเปิดบวกต่อ"
        elif foreign_net < 0 and late_fut_delta < -0.3 and late_basis_delta <= 0:
            late_session_desc = "🔴 ต่างชาติขาย + มีแรงทิ้งสัญญาท้ายตลาด Basis หดตัว ระวังแรงกดดันต่อเนื่อง"
        elif late_fut_delta > 0.5:
            late_session_desc = "🟢 มีแรงซื้อเร่งดึงราคาท้ายตลาด ดันดัชนีปิดโซนบน"
        elif late_fut_delta < -0.5:
            late_session_desc = "🔴 มีแรงขายกดราคาท้ายตลาด ดัชนีปิดโซนล่าง"
        else:
            late_session_desc = "⚪ ท้ายตลาดทรงตัวในกรอบ Basis ปกติ ไม่มีแรงเร่งผิดปกติ"

        return {
            "late_fut_delta": float(late_fut_delta),
            "late_basis_close": float(basis_close),
            "late_basis_delta": float(late_basis_delta),
            "has_data": True,
            "late_session_desc": late_session_desc
        }
    except Exception as e:
        safe_e = _redact_err(e, auth_token)
        print(f"[LATE_SESSION] Warning: analyze_late_session_flow failed: {safe_e}")
        return {
            "late_fut_delta": None,
            "late_basis_close": None,
            "late_basis_delta": None,
            "has_data": False,
            "late_session_desc": "⚪ ไม่สามารถดึงข้อมูลช่วงท้ายตลาดได้",
            "error": safe_e
        }

def fetch_volatility_time_series(
    pipeline_url: str,
    auth_token: str,
    current_date: str,
    current_atm_iv: float,
    current_rv: float,
    is_valid_rv: bool,
    lookback_days: int = 60,
    current_bar_count: Optional[int] = None,
) -> list[dict]:
    """
    Fetches historical ATM IV (from analytics_premarket_log) and valid Daily RV (bar_count >= 310 from daily_realized_vol).
    Merges with current session's data for the Volatility Regime Time-Series chart.
    Preserves bar_count metadata so Chart 2 can separate partial (<310 bars) days from connected valid-RV lines.
    """
    iv_map = {}
    rv_map = {}
    bar_count_map: Dict[str, Optional[int]] = {}
    try:
        sql_log = """
        SELECT trade_date, atm_iv 
        FROM analytics_premarket_log 
        WHERE trade_date <= ? 
        ORDER BY trade_date DESC 
        LIMIT ?;
        """
        _, rows_log = execute_turso_sql(pipeline_url, auth_token, sql_log, [current_date, lookback_days])
        for r in rows_log:
            if r and r[0] and r[1] is not None:
                try:
                    val = float(r[1])
                    if math.isfinite(val):
                        iv_map[str(r[0])] = val
                except (TypeError, ValueError):
                    continue
    except Exception as e:
        print(f"[VOL_SERIES] Warning: failed fetching analytics_premarket_log: {_redact_err(e, auth_token)}")

    try:
        sql_rv = """
        SELECT trade_date, rv_annualized, bar_count 
        FROM daily_realized_vol 
        WHERE bar_count >= 310 AND trade_date <= ? 
        ORDER BY trade_date DESC 
        LIMIT ?;
        """
        _, rows_rv = execute_turso_sql(pipeline_url, auth_token, sql_rv, [current_date, lookback_days])
        for r in rows_rv:
            if r and r[0] and r[1] is not None:
                try:
                    val = float(r[1])
                    if math.isfinite(val):
                        dt_key = str(r[0])
                        rv_map[dt_key] = val
                        if len(r) >= 3 and r[2] is not None:
                            bar_count_map[dt_key] = int(r[2])
                except (TypeError, ValueError):
                    continue
    except Exception as e:
        print(f"[VOL_SERIES] Warning: failed fetching daily_realized_vol: {_redact_err(e, auth_token)}")

    # Add or update current session
    if current_atm_iv is not None:
        iv_map[current_date] = float(current_atm_iv)
    if is_valid_rv and current_rv is not None:
        rv_map[current_date] = float(current_rv)
        if current_bar_count is not None:
            bar_count_map[current_date] = int(current_bar_count)
    elif (not is_valid_rv) and current_rv is not None and current_bar_count is not None:
        # Keep partial current-day RV strictly flagged by bar_count < 310 so Chart 2
        # plots it separately as an unqualified marker instead of mixing it into the valid line.
        try:
            rv_val = float(current_rv)
            if math.isfinite(rv_val):
                rv_map[current_date] = rv_val
                bar_count_map[current_date] = int(current_bar_count)
        except (TypeError, ValueError):
            pass

    all_dates = sorted(set(list(iv_map.keys()) + list(rv_map.keys())))
    vol_series = []
    for dt in all_dates:
        vol_series.append({
            "date": dt,
            "trade_date": dt,
            "atm_iv": iv_map.get(dt),
            "rv_annualized": rv_map.get(dt),
            "bar_count": bar_count_map.get(dt),
        })
    return vol_series

# ==============================================================================
# RULE-BASED THAI TRADING PLAYBOOK GENERATOR
# ==============================================================================

_THAI_MONTHS = (
    "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
    "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.",
)


def _short_thai_date(iso_date) -> str:
    """`2026-11-20` -> `20 พ.ย.` — falls back to raw text when unparseable."""
    text = str(iso_date or "").strip()
    try:
        dt = datetime.datetime.strptime(text[:10], "%Y-%m-%d")
    except ValueError:
        return text
    return f"{dt.day} {_THAI_MONTHS[dt.month - 1]}"


def _net_rr(
    target: float,
    entry: float,
    stop: float,
    friction_pts: float = TFEX_FUTURES_FRICTION_PTS,
    side: Optional[str] = None,
) -> str:
    """
    Net Risk:Reward after deducting round-turn TFEX fees + half-spread slippage.
    Delegates structural validation to `rr()` first, optionally checks trade
    direction (`side` = 'long' or 'short'), then adjusts reward/risk.
    Returns `1:X.Y` (risk:reward normalized to 1 unit of risk).
    """
    if rr(target=target, entry=entry, stop=stop) == "n/a":
        return "n/a"
    t = float(target)
    e = float(entry)
    s = float(stop)
    if side is not None:
        side_norm = side.strip().lower()
        if side_norm == "long" and not (s < e < t):
            return "n/a"
        if side_norm == "short" and not (t < e < s):
            return "n/a"
    cost = max(0.0, float(friction_pts))
    net_reward = max(0.0, abs(t - e) - cost)
    net_risk = abs(e - s) + cost
    if net_risk <= 0:
        return "n/a"
    return f"1:{net_reward / net_risk:.1f}"


# Minimum trader-usable entry zone width tied to 1-SD expected move (prevents 1.0-pt slivers).
ENTRY_ZONE_MIN_WIDTH_PTS = 2.0
ENTRY_ZONE_1SD_FRAC = 0.35
ENTRY_ZONE_MAX_MIN_WIDTH_PTS = 5.0


def _compute_entry_zone(
    anchor_a: float,
    anchor_b: float,
    side: str,
    expected_move_1d: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Build a trader-usable (lo, hi) entry zone from two reference anchors (e.g. sup_1 & lower_1sd)
    with a minimum width tied to 1-SD volatility:
        min_width = clamp(ENTRY_ZONE_1SD_FRAC * expected_move_1d, 2.0, 5.0)
    If the raw gap is narrower than min_width:
      - Long: keep lower support anchor (`lo`) fixed and expand upward (`hi = lo + min_width`)
        so the worst-case fill (`hi`) stays honest/conservative without crowding SL below.
      - Short: keep upper resistance anchor (`hi`) fixed and expand downward (`lo = hi - min_width`)
        so the worst-case fill (`lo`) stays honest/conservative without crowding SL above.
    """
    lo, hi = min(float(anchor_a), float(anchor_b)), max(float(anchor_a), float(anchor_b))
    raw_min = ENTRY_ZONE_MIN_WIDTH_PTS
    if expected_move_1d is not None and math.isfinite(float(expected_move_1d)) and float(expected_move_1d) > 0:
        raw_min = float(expected_move_1d) * ENTRY_ZONE_1SD_FRAC
    min_width = round(max(ENTRY_ZONE_MIN_WIDTH_PTS, min(ENTRY_ZONE_MAX_MIN_WIDTH_PTS, raw_min)), 1)
    if (hi - lo) + 1e-9 < min_width:
        if side.strip().lower() == "long":
            hi = round(lo + min_width, 1)
        else:
            lo = round(hi - min_width, 1)
    return lo, hi


SERIES_DIVIDER = "------------------------"


def _format_opt_wall_summary(
    call_wall: Optional[float],
    put_wall: Optional[float],
    max_pain: Optional[float],
) -> str:
    """Format options walls concisely without repeating identical strikes."""
    if call_wall is None or put_wall is None:
        return f"MP {max_pain:.0f}" if max_pain is not None else "n/a"
    mp_str = f"{max_pain:.0f}" if max_pain is not None else "n/a"
    if round(call_wall) == round(put_wall):
        return f"C/P wall {call_wall:.0f} · MP {mp_str}"
    return f"C {call_wall:.0f} / P {put_wall:.0f} · MP {mp_str}"


def _sort_quarterly_series_by_expiry(series_list: List[str], ref_date: datetime.date) -> List[str]:
    """
    Sort quarterly S50 futures strictly by actual expiration date ascending
    (never by OI), filtering out already-expired series when active ones exist.
    """
    paired = [(get_series_expiry_date(s, ref_date), s) for s in series_list]
    active = [p for p in paired if p[0] >= ref_date]
    pool = active if active else paired
    pool.sort(key=lambda item: (item[0], item[1]))
    return [s for _, s in pool]


def _compute_series_options_metrics(
    opts_df: pd.DataFrame,
    ref_price: float,
    T_years: float,
    r_rf: float,
) -> Optional[Dict[str, Any]]:
    """
    Compute ATM IV, 1-day expected move, structural walls, Max Pain, GEX profile,
    Gamma Flip, gamma regime, and tactical levels for a single options chain.
    Returns None when opts_df has no usable strikes.
    """
    if opts_df is None or opts_df.empty:
        return None
    strikes = sorted(opts_df["strike"].dropna().astype(float).unique())
    if not strikes:
        return None

    atm_strike = min(strikes, key=lambda k: abs(k - ref_price))
    atm_records = opts_df[(opts_df["strike"] == atm_strike) & (opts_df["iv"].notnull())]
    if not atm_records.empty:
        atm_iv = float(atm_records["iv"].mean())
    else:
        valid_ivs = opts_df[opts_df["iv"].notnull()]["iv"]
        atm_iv = float(valid_ivs.mean()) if not valid_ivs.empty else None

    if atm_iv is not None and atm_iv > 0:
        expected_move_1d = ref_price * (atm_iv / math.sqrt(252.0))
        upper_1sd = ref_price + expected_move_1d
        lower_1sd = ref_price - expected_move_1d
    else:
        expected_move_1d = None
        upper_1sd = None
        lower_1sd = None

    call_wall, put_wall, max_pain, oi_df = compute_structural_walls_and_max_pain(opts_df)

    gex_records = []
    skipped_gex_strikes = 0
    opt_types = opts_df["option_type"].astype(str).str.strip().str.upper()
    for k in strikes:
        c_item = opts_df[(opts_df["strike"] == k) & (opt_types == "C")]
        p_item = opts_df[(opts_df["strike"] == k) & (opt_types == "P")]

        c_oi = _safe_int(c_item["oi"].values[0]) if len(c_item) else 0
        p_oi = _safe_int(p_item["oi"].values[0]) if len(p_item) else 0

        c_iv = c_item["iv"].values[0] if len(c_item) else None
        p_iv = p_item["iv"].values[0] if len(p_item) else None

        valid_k_ivs = [x for x in [c_iv, p_iv] if x is not None and not np.isnan(x)]
        if not valid_k_ivs:
            skipped_gex_strikes += 1
            gex_records.append({
                "strike": k,
                "call_oi": c_oi,
                "put_oi": p_oi,
                "iv": float("nan"),
                "gamma": 0.0,
                "call_gex_mb": 0.0,
                "put_gex_mb": 0.0,
                "net_gex_mb": 0.0,
            })
            continue
        sigma_k = float(np.mean(valid_k_ivs))
        greeks = calculate_black76_greeks(ref_price, k, T_years, r_rf, sigma_k, "C")
        gamma_k = greeks["gamma"]
        call_gex = gamma_k * c_oi * CONTRACT_MULTIPLIER / 1e6
        put_gex = -gamma_k * p_oi * CONTRACT_MULTIPLIER / 1e6
        net_gex = call_gex + put_gex
        gex_records.append({
            "strike": k,
            "call_oi": c_oi,
            "put_oi": p_oi,
            "iv": sigma_k,
            "gamma": gamma_k,
            "call_gex_mb": call_gex,
            "put_gex_mb": put_gex,
            "net_gex_mb": net_gex,
        })

    res_df = pd.DataFrame(gex_records)
    res_df["cum_gex"] = res_df["net_gex_mb"].cumsum()
    res_df_gex = res_df[res_df["iv"].notnull()].copy()

    gamma_flip_val = float("nan")
    flip_available = False
    if not res_df_gex.empty and T_years > 0:
        s_grid = np.arange(ref_price - 75.0, ref_price + 75.0 + 0.5, 1.0)
        net_gex_curve = []
        disc = math.exp(-r_rf * T_years)
        sqrt_T = math.sqrt(T_years)
        for s_eval in s_grid:
            total_gex_s = 0.0
            for _, r_k in res_df_gex.iterrows():
                k_val = r_k["strike"]
                c_oi = r_k["call_oi"]
                p_oi = r_k["put_oi"]
                sig_k = r_k["iv"]
                if sig_k <= 0 or s_eval <= 0 or k_val <= 0:
                    continue
                d1_s = (math.log(s_eval / k_val) + 0.5 * sig_k * sig_k * T_years) / (sig_k * sqrt_T)
                pdf_s = norm.pdf(d1_s)
                gamma_s = (disc * pdf_s) / (s_eval * sig_k * sqrt_T)
                total_gex_s += gamma_s * (c_oi - p_oi) * CONTRACT_MULTIPLIER / 1e6
            net_gex_curve.append((s_eval, total_gex_s))

        flip_candidates = []
        for i in range(len(net_gex_curve) - 1):
            s1, g1 = net_gex_curve[i]
            s2, g2 = net_gex_curve[i + 1]
            if (g1 <= 0.0 and g2 >= 0.0) or (g1 >= 0.0 and g2 <= 0.0):
                if abs(g2 - g1) > 1e-9:
                    flip_candidates.append(float(s1 - g1 * (s2 - s1) / (g2 - g1)))
                else:
                    flip_candidates.append(float(s1))

        if flip_candidates:
            gamma_flip_val = float(min(flip_candidates, key=lambda x: abs(x - ref_price)))
            flip_available = True

    total_net_gex = float(res_df["net_gex_mb"].sum()) if not res_df.empty else 0.0
    is_positive_gamma = (total_net_gex >= 0.0) if flip_available else None
    tactical_levels = resolve_tactical_levels(res_df, ref_price, call_wall, put_wall)

    return {
        "strikes_count": len(strikes),
        "skipped_gex_strikes": skipped_gex_strikes,
        "atm_strike": atm_strike,
        "atm_iv": atm_iv,
        "expected_move_1d": expected_move_1d,
        "upper_1sd": upper_1sd,
        "lower_1sd": lower_1sd,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "max_pain": max_pain,
        "oi_df": oi_df,
        "res_df": res_df,
        "gamma_flip_val": gamma_flip_val,
        "flip_available": flip_available,
        "is_positive_gamma": is_positive_gamma,
        "total_net_gex": total_net_gex,
        "tactical_levels": tactical_levels,
    }


def _has_low_rr(side: str, entry_lo: float, entry_hi: float, stop: float, targets: list[float]) -> bool:
    """Return True if any target in a trade leg has net R:R < 1.0 (after fees & slippage)."""
    is_long = side.strip().lower() == "long"
    entry_ref = max(entry_lo, entry_hi) if is_long else min(entry_lo, entry_hi)
    for t in targets:
        ratio_str = _net_rr(target=t, entry=entry_ref, stop=stop, side=side)
        if ratio_str.startswith("1:"):
            try:
                if float(ratio_str.split(":", 1)[1]) < 1.0:
                    return True
            except ValueError:
                pass
    return False


def _render_series_block(
    *,
    role_label: str,
    series_code: str,
    date_time_str: str,
    settlement: Optional[float],
    dte: Optional[int],
    expiry_str: str,
    atm_iv: Optional[float],
    expected_move_1d: Optional[float],
    upper_1sd: Optional[float],
    lower_1sd: Optional[float],
    tactical_levels: Optional[dict],
    max_pain: Optional[float],
    call_wall: Optional[float],
    put_wall: Optional[float],
    gamma_flip_val: Optional[float],
    is_positive_gamma: Optional[bool],
    flow_regime: str = "",
    f_cost: Optional[float] = None,
    intraday_rv: Optional[dict] = None,
    volume_profile: Optional[dict] = None,
    late_session: Optional[dict] = None,
    oi_note: Optional[str] = None,
    vol_time_series: Optional[list] = None,
) -> List[str]:
    """
    Render one standardized mobile-friendly series block used identically for
    both Current and Next series. Any missing field falls back explicitly to n/a.
    """
    code_esc = html.escape(str(series_code), quote=True)
    sett_txt = f"{float(settlement):.1f}" if settlement is not None and math.isfinite(float(settlement)) else "n/a"

    flip_missing = gamma_flip_val is None or not math.isfinite(float(gamma_flip_val))
    gamma_mode = "unknown" if flip_missing else ("positive" if is_positive_gamma else "negative")

    if expected_move_1d is not None and lower_1sd is not None and upper_1sd is not None:
        range_str = f"กรอบ {lower_1sd:.1f}–{upper_1sd:.1f} (±{expected_move_1d:.1f})"
    else:
        range_str = "กรอบ n/a"

    if gamma_mode == "positive":
        mode_str = f"แกว่งในกรอบ (ยืน &gt;{gamma_flip_val:.1f})"
        mode_change = f"ปิด &lt;{gamma_flip_val:.1f}"
    elif gamma_mode == "negative":
        mode_str = f"ตามเทรนด์ (ต่ำกว่า {gamma_flip_val:.1f})"
        mode_change = f"ปิด &gt;{gamma_flip_val:.1f}"
    else:
        mode_str = "ยังไม่ทราบโซน (n/a)"
        mode_change = "ยังไม่ทราบ GFlip"

    has_levels = (
        tactical_levels is not None
        and all(tactical_levels.get(k) is not None for k in ("sup_1", "sup_2", "res_1", "res_2"))
    )

    if has_levels:
        res_1 = float(tactical_levels["res_1"])
        sup_1 = float(tactical_levels["sup_1"])
        res_2 = float(tactical_levels["res_2"])
        sup_2 = float(tactical_levels["sup_2"])

        _em_for_zone = expected_move_1d
        if _em_for_zone is None and lower_1sd is not None and upper_1sd is not None:
            _em_for_zone = (float(upper_1sd) - float(lower_1sd)) / 2.0
        _l_lo = lower_1sd if lower_1sd is not None else sup_1
        long_entry_lo, long_entry_hi = _compute_entry_zone(_l_lo, sup_1, "long", _em_for_zone)
        _s_hi = upper_1sd if upper_1sd is not None else res_1 + 3.0
        short_entry_lo, short_entry_hi = _compute_entry_zone(res_1, _s_hi, "short", _em_for_zone)

        if (
            flow_regime.startswith("New Long Build-up")
            and f_cost is not None
            and math.isfinite(float(f_cost))
            and float(f_cost) < long_entry_lo
            and (long_entry_lo - float(f_cost)) <= 25.0
        ):
            sl_long = min(sup_2, float(f_cost))
        else:
            sl_long = sup_2
        if sl_long >= long_entry_lo:
            sl_long = long_entry_lo - 3.0
        sl_short = max(short_entry_hi + 3.0, res_1 + 3.0)

        long_targets = [res_1]
        if max_pain is not None and abs(float(max_pain) - res_1) >= 1.0:
            long_targets.append(float(max_pain))
        long_targets = [t for t in long_targets if t > long_entry_hi]
        if not long_targets:
            long_targets = [long_entry_hi + 5.0]

        short_targets = [sup_1]
        if abs(sup_1 - long_entry_lo) >= 1.0:
            short_targets.append(long_entry_lo)
        short_targets = [t for t in short_targets if t < short_entry_lo]
        if not short_targets:
            short_targets = [short_entry_lo - 5.0]

        def _format_leg(side: str, lo: float, hi: float, stop: float, targets: list, is_half: bool) -> str:
            is_long = side == "long"
            label = "🟢 Long  " if is_long else "🔴 Short "
            sl_op = "&lt;" if is_long else "&gt;"
            entry_ref = hi if is_long else lo
            tp_text = " / ".join(f"{t:.0f}" for t in targets)
            rr_parts = []
            low_rr = False
            for t in targets:
                ratio_str = _net_rr(t, entry_ref, stop, side=side)
                if ratio_str.startswith("1:"):
                    try:
                        if float(ratio_str.split(":", 1)[1]) < 1.0:
                            low_rr = True
                    except ValueError:
                        pass
                rr_parts.append(ratio_str)
            rr_text = " / ".join(rr_parts)
            flags = []
            near_exp = (dte is not None and dte <= 5)
            if near_exp:
                flags.append("ใกล้หมดอายุ · ครึ่งไม้")
            elif is_half:
                flags.append("ครึ่งไม้")
            if low_rr:
                flags.append("⚠️ ไม่คุ้มเสี่ยง · RR ต่ำกว่าเกณฑ์ · หักค่าคอมไม่คุ้ม")
            flag_str = f" ({' · '.join(flags)})" if flags else ""
            return f"  {label} {lo:.1f}–{hi:.1f} | SL {sl_op}{stop:.0f} | TP {tp_text} | RR {rr_text}{flag_str}"

        is_half_fade = (gamma_mode == "negative")
        long_leg = _format_leg("long", long_entry_lo, long_entry_hi, sl_long, long_targets, is_half=is_half_fade)
        short_leg = _format_leg("short", short_entry_lo, short_entry_hi, sl_short, short_targets, is_half=is_half_fade)

        if gamma_mode == "positive":
            no_trade = f"เปิดกระโดด &gt;{res_1:.0f} หรือ &lt;{sup_1:.0f}"
        elif gamma_mode == "negative":
            no_trade = (
                f"วิ่งแคบ &lt;{0.5 * expected_move_1d:.1f} จุด ในกรอบ {sup_1:.0f}–{res_1:.0f}"
                if expected_move_1d is not None else f"แกว่งแคบในกรอบ {sup_1:.0f}–{res_1:.0f}"
            )
        else:
            no_trade = "ไม่มีสัญญาณยืนยันที่รับ/ต้าน"
        stop_fade = f"หลุด {sup_2:.0f}–{res_2:.0f}"
        if oi_note:
            stop_fade = f"{stop_fade} ({oi_note})"
        sup_res_str = f"รับ/ต้าน {sup_1:.0f},{sup_2:.0f} / {res_1:.0f},{res_2:.0f}"
    else:
        long_leg = "  🟢 Long   n/a | SL n/a | TP n/a | RR n/a"
        short_leg = "  🔴 Short  n/a | SL n/a | TP n/a | RR n/a"
        no_trade = "n/a"
        stop_fade = "n/a"
        sup_res_str = "รับ/ต้าน n/a / n/a"

    meta_str = f"DTE ~{dte}d · หมดอายุ {expiry_str}" if dte is not None else f"หมดอายุ {expiry_str}"
    gflip_txt = f"{gamma_flip_val:.1f}" if not flip_missing else "n/a"
    opt_summary = _format_opt_wall_summary(call_wall, put_wall, max_pain)
    iv_txt = f"{atm_iv * 100:.1f}%" if (atm_iv is not None and atm_iv > 0) else "n/a"

    rv_val = intraday_rv.get("rv_annualized") if intraday_rv else None
    rv_bars = _rv_bar_count(intraday_rv) or 0
    _latest_qual_rv = None
    _latest_qual_rv_date = None
    if vol_time_series:
        _qual_pts = [v for v in vol_time_series if _is_qualified_rv_entry(v)]
        if _qual_pts:
            _last_q = _qual_pts[-1]
            _latest_qual_rv = float(_last_q["rv_annualized"])
            _latest_qual_rv_date = _last_q.get("trade_date") or _last_q.get("date")

    if _is_qualified_rv_entry(intraday_rv) and rv_val is not None:
        rv_txt = f"RV {float(rv_val) * 100.0:.1f}%"
    elif _latest_qual_rv is not None:
        _d_lbl = _short_thai_date(_latest_qual_rv_date) if _latest_qual_rv_date else "ล่าสุด"
        if rv_val is not None and 0 < rv_bars < RV_MIN_FULL_DAY_BARS:
            rv_txt = f"RV {_latest_qual_rv * 100.0:.1f}% · ล่าสุด {_d_lbl} · วันนี้แท่งบาง {rv_bars}/{RV_MIN_FULL_DAY_BARS}"
        else:
            rv_txt = f"RV {_latest_qual_rv * 100.0:.1f}% · ล่าสุด {_d_lbl}"
    elif rv_val is not None and 0 < rv_bars < RV_MIN_FULL_DAY_BARS:
        rv_txt = f"RV n/a · แท่งบาง {rv_bars}/{RV_MIN_FULL_DAY_BARS}"
    else:
        rv_txt = "RV n/a"

    if volume_profile:
        valid_days = volume_profile.get("valid_days", 0)
        warmup_days = volume_profile.get("warmup_days", valid_days)
        poc, vah, val = volume_profile.get("poc"), volume_profile.get("vah"), volume_profile.get("val")
        if poc is None or vah is None or val is None or valid_days < VOLUME_PROFILE_MIN_DAYS:
            if warmup_days > valid_days:
                vp_txt = f"⚠️ VP ({valid_days}/{VOLUME_PROFILE_MIN_DAYS} วันครบแท่ง, แท่งบาง {warmup_days} วัน): n/a"
            else:
                vp_txt = f"⚠️ VP ({valid_days}/{VOLUME_PROFILE_MIN_DAYS} วันครบแท่ง): n/a"
        else:
            vp_txt = f"VP ({valid_days}d): POC {poc:.0f} ({val:.0f}–{vah:.0f})"
    else:
        vp_txt = "VP n/a"

    if late_session:
        _lf = late_session.get("late_fut_delta")
        _bc = late_session.get("late_basis_close")
        _bd = late_session.get("late_basis_delta")
        if late_session.get("has_data", True) and _lf is not None and _bc is not None and _bd is not None:
            late_txt = f"ท้ายตลาด {_lf:+.1f} จุด (basis {_bc:+.2f}, Δ{_bd:+.2f})"
        else:
            late_txt = "ท้ายตลาด n/a"
    else:
        late_txt = "ท้ายตลาด n/a"

    _stop_fade_reason = (
        "SL ไม้ ≠ เปลี่ยนโหมดตลาด"
        if (has_levels and gamma_mode == "positive" and gamma_flip_val is not None and sl_long > float(gamma_flip_val))
        else "ผิดทาง/เปลี่ยนโหมด"
    )

    return [
        f"📌 <b>{code_esc}</b> {sett_txt} · {date_time_str}",
        f"{range_str} · โหมด: {mode_str}",
        "",
        f"▸ {role_label}: <b>{code_esc}</b> ({meta_str})",
        long_leg,
        short_leg,
        f"  ⛔ งดเทรด ถ้า: {no_trade} (กรองก่อนเข้า)",
        f"  🛑 เลิกสวน ถ้า: {stop_fade} | {mode_change} ({_stop_fade_reason})",
        f"  {sup_res_str} · GFlip {gflip_txt} · Opt {opt_summary} · IV {iv_txt} ({rv_txt})",
        f"  {vp_txt} · {late_txt}",
    ]


def generate_thai_trading_playbook(
    trade_date: str,
    as_of_time_bkk: str,
    futures_ref: float,
    front_series: str,
    atm_iv: float,
    expected_move_1d: float,
    upper_1sd: float,
    lower_1sd: float,
    tactical_levels: dict,
    max_pain: float,
    call_wall: float,
    put_wall: float,
    gamma_flip_val: float,
    is_positive_gamma: bool,
    gamma_zone_title: str,
    gamma_desc: str,
    total_net_gex: float,
    foreign_net: int,
    delta_oi: int,
    inst_net: int,
    local_net: int,
    flow_regime: str,
    flow_emoji: str,
    foreign_footprint: dict = None,
    options_footprint: dict = None,
    intraday_rv: dict = None,
    volume_profile: dict = None,
    late_session: dict = None,
    greeks_edge: dict = None,
    total_oi: int = None,
    total_oi_prev: int = None,
    next_series_info: dict = None,
    front_dte: Optional[float] = None,
    front_expiry: Optional[str] = None,
    level_check_note: Optional[str] = None,
    next_series_readiness: Optional[dict] = None,
    vol_time_series: Optional[list] = None,
    oi_is_cross_series: bool = False,
    flow_rolled_over: bool = False,
) -> str:
    """
    Renders the dual-series Thai trading playbook for Telegram using one shared
    block layout separated by mobile-friendly divider lines.
    """
    f_cost = foreign_footprint.get("cost_basis", futures_ref) if foreign_footprint else futures_ref

    try:
        trade_date_dt = datetime.datetime.strptime(str(trade_date)[:10], "%Y-%m-%d").date()
    except (TypeError, ValueError):
        trade_date_dt = None

    def _resolve_series_meta(series_code: str, dte_val: Optional[float], exp_val: Optional[str]) -> Tuple[Optional[int], str]:
        if dte_val is not None and exp_val:
            return max(0, int(round(float(dte_val)))), str(exp_val)
        if series_code and trade_date_dt is not None:
            try:
                exp_dt = get_series_expiry_date(series_code, trade_date_dt)
                calc_dte = max(0, (exp_dt - trade_date_dt).days)
                return (
                    max(0, int(round(float(dte_val)))) if dte_val is not None else calc_dte,
                    str(exp_val) if exp_val else _short_thai_date(exp_dt),
                )
            except Exception:
                pass
        return (
            max(0, int(round(float(dte_val)))) if dte_val is not None else None,
            str(exp_val) if exp_val else "n/a",
        )

    # Flow / OI context
    if flow_regime.startswith("New Long") or flow_regime.startswith("New Short"):
        flow_kind = "trend"
    elif flow_regime.startswith("Short Covering") or flow_regime.startswith("Long Liquidation"):
        flow_kind = "reduce"
    else:
        flow_kind = "neutral"

    oi_base = total_oi_prev if (total_oi_prev and total_oi_prev > 0) else total_oi
    oi_share = (abs(delta_oi) / oi_base * 100.0) if oi_base else None
    oi_threshold_pct = FLOW_NEUTRAL_OI_PCT * 100.0
    oi_confirmed = oi_share is not None and oi_share >= oi_threshold_pct
    front_oi_note = (
        f"OI เปลี่ยน {oi_share:.3f}%"
        if (oi_base and oi_share is not None and not oi_confirmed and flow_kind == "neutral")
        else None
    )

    eod_str = html.escape(_short_thai_date(trade_date), quote=True)
    gen_str = html.escape(str(as_of_time_bkk), quote=True)
    date_time_str = f"EOD {eod_str} (สร้าง {gen_str})"
    f_dte, f_exp_str = _resolve_series_meta(front_series, front_dte, front_expiry)

    lines: List[str] = []
    lines.extend(_render_series_block(
        role_label="ปัจจุบัน",
        series_code=front_series,
        date_time_str=date_time_str,
        settlement=futures_ref,
        dte=f_dte,
        expiry_str=f_exp_str,
        atm_iv=atm_iv,
        expected_move_1d=expected_move_1d,
        upper_1sd=upper_1sd,
        lower_1sd=lower_1sd,
        tactical_levels=tactical_levels,
        max_pain=max_pain,
        call_wall=call_wall,
        put_wall=put_wall,
        gamma_flip_val=gamma_flip_val,
        is_positive_gamma=is_positive_gamma,
        flow_regime=flow_regime,
        f_cost=f_cost,
        intraday_rv=intraday_rv,
        volume_profile=volume_profile,
        late_session=late_session,
        oi_note=front_oi_note,
        vol_time_series=vol_time_series,
    ))

    # Next series block (strictly from next_series_info, never copying front_series values)
    oi_sign = "+" if delta_oi > 0 else ("-" if delta_oi < 0 else "")
    oi_chg_str = f"{oi_sign}{oi_share:.2f}%" if oi_share is not None else "n/a"
    oi_total_str = f"{total_oi:,}" if total_oi is not None else "n/a"
    oi_scope_tag = " [รวมทุกซีรีส์]" if oi_is_cross_series else ""
    oi_distort_warn = (
        " · ⚠️ เปลี่ยนแรง/วันเปลี่ยนซีรีส์"
        if (flow_rolled_over or (oi_share is not None and abs(oi_share) >= 10.0))
        else ""
    )
    flow_line = f"  Flow: ต่างชาติ {foreign_net:+,} · กองทุน {inst_net:+,} · รายย่อย {local_net:+,} · OI {oi_total_str} ({oi_chg_str}){oi_scope_tag}{oi_distort_warn}"

    # Optional 1-line meaning-first level check (strictly real data / sample size; never synthetic fixture stats)
    level_check_line: Optional[str] = None
    if level_check_note:
        level_check_line = f"  📊 {html.escape(str(level_check_note).strip(), quote=True)}"
    elif foreign_footprint:
        _hist_n = foreign_footprint.get("history_days")
        _cb = foreign_footprint.get("cost_basis")
        if _hist_n is not None and int(_hist_n) >= 20 and _cb is not None and math.isfinite(float(_cb)):
            _diff = float(futures_ref) - float(_cb)
            if abs(_diff) < 2.0:
                _meaning = "Near Cost/Neutral · สมดุลระยะสั้น"
            elif _diff > 0:
                _meaning = "เหนือค่าเฉลี่ย · ฝั่ง Long ได้เปรียบ"
            else:
                _meaning = "ต่ำกว่าค่าเฉลี่ย · ระวังแรงกดดัน"
            level_check_line = f"  📊 เช็กบริบทต่างชาติ (n={int(_hist_n)}d): ห่าง {_diff:+.1f} จุด ({_meaning})"
        elif _hist_n is not None and 0 < int(_hist_n) < 20:
            level_check_line = f"  📊 เช็กบริบทต่างชาติ: รอเก็บเพิ่ม (n={int(_hist_n)}/20d)"

    _tg_gate = next_series_readiness
    if _tg_gate is None and next_series_info and isinstance(next_series_info.get("readiness"), dict):
        _tg_gate = next_series_info.get("readiness")
    _tg_next_ready = True if _tg_gate is None else bool(_tg_gate.get("ready"))
    _tg_pending_note = "" if _tg_next_ready else str(_tg_gate.get("status_note") or "")

    ns = next_series_info.get("series", "") if next_series_info else ""
    n_sett = next_series_info.get("settlement") if next_series_info else None
    if ns and n_sett is not None and _tg_next_ready:
        n_spread = next_series_info.get("spread")
        n_oi_pct = next_series_info.get("oi_pct")
        n_dte, n_exp_str = _resolve_series_meta(ns, next_series_info.get("dte"), next_series_info.get("expiry"))
        lines.append(SERIES_DIVIDER)
        lines.extend(_render_series_block(
            role_label="ถัดไป",
            series_code=ns,
            date_time_str=date_time_str,
            settlement=n_sett,
            dte=n_dte,
            expiry_str=n_exp_str,
            atm_iv=next_series_info.get("atm_iv"),
            expected_move_1d=next_series_info.get("expected_move_1d"),
            upper_1sd=next_series_info.get("upper_1sd"),
            lower_1sd=next_series_info.get("lower_1sd"),
            tactical_levels=next_series_info.get("tactical_levels"),
            max_pain=next_series_info.get("max_pain"),
            call_wall=next_series_info.get("call_wall"),
            put_wall=next_series_info.get("put_wall"),
            gamma_flip_val=next_series_info.get("gamma_flip_val"),
            is_positive_gamma=next_series_info.get("is_positive_gamma"),
            flow_regime="",
            f_cost=None,
            intraday_rv=next_series_info.get("intraday_rv"),
            volume_profile=next_series_info.get("volume_profile"),
            late_session=next_series_info.get("late_session"),
            oi_note=None,
        ))
        spread_pts_str = f"{n_spread:+.1f}" if n_spread is not None else "n/a"
        oi_share_str = f"{n_oi_pct:.0f}% OI" if n_oi_pct is not None else "n/a OI"
        f_short = front_series[3:] if str(front_series).startswith("S50") and len(str(front_series)) == 6 else str(front_series)
        n_short = ns[3:] if str(ns).startswith("S50") and len(str(ns)) == 6 else str(ns)
        pair_tag = html.escape(f"{n_short}-{f_short}", quote=True)
        lines.extend([
            SERIES_DIVIDER,
            f"  [{pair_tag}] สเปรด {spread_pts_str} ({oi_share_str}) · เช็ก rollover/basis ก่อนเทียบราคา",
            flow_line,
        ])
    else:
        lines.extend([SERIES_DIVIDER, flow_line])
        if _tg_pending_note:
            lines.append(f"  ⏳ {html.escape(_tg_pending_note, quote=True)}")

    if level_check_line:
        lines.append(level_check_line)

    _raw_dash_url = os.environ.get("DASHBOARD_URL", "").strip()
    _dash_url = _raw_dash_url if _raw_dash_url.startswith("https://") else "https://met37818-stack.github.io/tfex-quant-analytics/"
    _sep = "&" if "?" in _dash_url else "?"
    _cache_tag = str(trade_date or "").strip()[:10]
    if _cache_tag:
        _dash_url = f"{_dash_url}{_sep}v={_cache_tag}"
    lines.extend([
        SERIES_DIVIDER,
        f'<a href="{html.escape(_dash_url, quote=True)}">ดูกราฟ Dashboard</a>',
    ])

    msg = "\n".join(lines)
    if len(msg) > TELEGRAM_LIMIT:
        keep = max(0, TELEGRAM_LIMIT - len(TRUNCATION_NOTICE) - 1)
        clipped = msg[:keep].rsplit("\n", 1)[0]
        if not clipped:
            clipped = msg[:keep]
        msg = _sanitize_truncated_html(clipped, keep) + "\n" + TRUNCATION_NOTICE
    return msg


def flow_kind_text(kind: str, oi_confirmed: bool = False) -> str:
    if kind == "trend" and oi_confirmed:
        return "เปิดสถานะใหม่ตามทิศ (ยืนยันด้วยสัญญาคงค้างแล้ว)"
    return {
        "trend": "เปิดสถานะใหม่ตามทิศ (รอสัญญาคงค้างยืนยัน)",
        "reduce": "ปิดสถานะเดิม (สัญญาณอ่อน ใช้ประกอบเท่านั้น)",
        "range": "ไม่ชี้นำทิศทาง (ใช้แนวรับ-ต้านเป็นหลัก)",
        "neutral": "ไม่ชี้นำทิศทาง (ใช้แนวรับ-ต้านเป็นหลัก)",
    }.get(kind, "ไม่ชี้นำทิศทาง")


# ==============================================================================
# VISUALIZATION & CHART GENERATION (PLOTLY INTERACTIVE DASHBOARD)
# ==============================================================================

def _esc_html(val: Any) -> str:
    """HTML escaping (including quotes) for dynamic text inside dashboard HTML."""
    return html.escape(str(val) if val is not None else "", quote=True)


def _render_takeaways_box(chart_num: int, bullets: List[str], accent_color: str = "#00E5FF") -> str:
    """Render a Trader Observation / Key Takeaways HTML box for a chart."""
    items_html = "\n".join(f"<li>{b}</li>" for b in bullets if b)
    return f"""
        <div class="takeaways-box" data-chart="{chart_num}" style="border-left-color: {accent_color};">
            <div class="takeaways-title">💡 Trader Observation / Key Takeaways (Chart {chart_num})</div>
            <ul class="takeaways-list">
                {items_html}
            </ul>
        </div>"""


def _merge_colliding_vlines(vlines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Merge vertical lines that share the same rounded strike (0.1 pt) so overlapping
    walls / Max Pain render as a single line and concise combined label.
    """
    grouped: Dict[float, List[Dict[str, Any]]] = {}
    for v in vlines:
        raw_x = v.get("x")
        if raw_x is None or not math.isfinite(float(raw_x)):
            continue
        key = round(float(raw_x), 1)
        grouped.setdefault(key, []).append(v)

    merged: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        items = grouped[key]
        if len(items) == 1:
            merged.append(items[0])
            continue

        texts = [str(it.get("text", "")).strip() for it in items if str(it.get("text", "")).strip()]
        has_call = any(t.startswith("Call Wall:") for t in texts)
        has_put = any(t.startswith("Put Wall:") for t in texts)
        has_mp = any(t.startswith("Max Pain:") for t in texts)
        strike_str = f"{key:.0f}" if abs(key - round(key)) < 0.05 else f"{key:.1f}"

        remaining = [
            t for t in texts
            if not (t.startswith("Call Wall:") or t.startswith("Put Wall:") or t.startswith("Max Pain:"))
        ]
        if has_call and has_put and has_mp:
            label_parts = [f"C/P/MP: {strike_str}"] + remaining
        elif has_call and has_put:
            label_parts = [f"C/P Wall: {strike_str}"] + remaining
        elif has_call and has_mp:
            label_parts = [f"Call/MP: {strike_str}"] + remaining
        elif has_put and has_mp:
            label_parts = [f"Put/MP: {strike_str}"] + remaining
        else:
            seen = []
            for t in texts:
                if t not in seen:
                    seen.append(t)
            label_parts = seen

        base = dict(items[0])
        base["x"] = float(items[0]["x"])
        base["text"] = " · ".join(label_parts)
        base["width"] = max(float(it.get("width", 1.5)) for it in items)
        base["font_size"] = max(float(it.get("font_size", 10.0)) for it in items)
        if has_mp:
            base["color"] = "#FFD600"
        elif has_call and has_put:
            base["color"] = "#B388FF"
        merged.append(base)
    return merged


def _add_non_overlapping_vlines(
    fig: go.Figure,
    vlines: List[Dict[str, Any]],
    x_values: List[float],
    plot_width_px: float = 820.0,
) -> Tuple[int, int]:
    """
    Draw vertical reference lines and place their text annotations in staggered
    top/bottom paper-coordinate lanes with semi-transparent pill backgrounds so
    adjacent labels never overlap each other, the dashed lines, or chart bars.
    Lines sharing the same rounded strike are merged into one line + combined label.

    Returns (max_top_tiers_used, max_bottom_tiers_used) so the caller can size
    margins and legend_y cleanly.
    """
    if not vlines:
        return (0, 0)

    merged_vlines = _merge_colliding_vlines(vlines)
    if not merged_vlines:
        return (0, 0)

    all_x = [float(x) for x in x_values if x is not None and math.isfinite(float(x))]
    all_x.extend(float(v["x"]) for v in merged_vlines if v.get("x") is not None and math.isfinite(float(v["x"])))
    x_min = min(all_x) if all_x else 0.0
    x_max = max(all_x) if all_x else 1.0
    span = (x_max - x_min) if (x_max > x_min) else 1.0

    # Candidate tiers ordered so labels spread across top & bottom before stacking higher
    tier_specs = [
        ("top", 0, 1.02, "bottom"),
        ("bottom", 0, -0.11, "top"),
        ("top", 1, 1.13, "bottom"),
        ("bottom", 1, -0.22, "top"),
        ("top", 2, 1.24, "bottom"),
        ("bottom", 2, -0.33, "top"),
        ("top", 3, 1.35, "bottom"),
        ("bottom", 3, -0.44, "top"),
    ]
    occupied: Dict[Tuple[str, int], List[Tuple[float, float]]] = {
        (side, idx): [] for side, idx, _, _ in tier_specs
    }

    sorted_vlines = sorted(merged_vlines, key=lambda v: float(v["x"]))
    max_top_tier = 0
    max_bottom_tier = 0

    for v in sorted_vlines:
        x_val = float(v["x"])
        color = v.get("color", "#FFFFFF")
        fig.add_vline(
            x=x_val,
            line_width=v.get("width", 1.5),
            line_dash=v.get("dash", "dash"),
            line_color=color,
        )

        text = v.get("text", "")
        if not text:
            continue

        x_norm = (x_val - x_min) / span
        est_w = max(0.10, (len(text) * 7.2 + 24.0) / max(plot_width_px, 320.0))
        pad = 0.025

        if x_norm < 0.10:
            xanchor = "left"
            seg_left, seg_right = x_norm, x_norm + est_w
        elif x_norm > 0.90:
            xanchor = "right"
            seg_left, seg_right = x_norm - est_w, x_norm
        else:
            xanchor = "center"
            seg_left, seg_right = x_norm - est_w / 2.0, x_norm + est_w / 2.0

        # Respect preferred side (top/bottom) first, then fall back to any non-overlapping tier
        preferred = v.get("prefer", "top")
        ordered_tiers = sorted(
            tier_specs,
            key=lambda t: (t[1], 0 if t[0] == preferred else 1),
        )

        chosen = ordered_tiers[-1]
        for tier in ordered_tiers:
            side, idx, _, _ = tier
            if all(seg_right + pad <= o_l or seg_left - pad >= o_r for o_l, o_r in occupied[(side, idx)]):
                chosen = tier
                break

        side, idx, y_pos, yanchor = chosen
        occupied[(side, idx)].append((seg_left, seg_right))
        if side == "top":
            max_top_tier = max(max_top_tier, idx + 1)
        else:
            max_bottom_tier = max(max_bottom_tier, idx + 1)

        fig.add_annotation(
            x=x_val,
            y=y_pos,
            xref="x",
            yref="paper",
            text=text,
            showarrow=False,
            xanchor=xanchor,
            yanchor=yanchor,
            font=dict(color=color, size=v.get("font_size", 10.5)),
            bgcolor="rgba(16, 24, 39, 0.90)",
            bordercolor=color,
            borderwidth=1,
            borderpad=3,
        )

    return (max_top_tier, max_bottom_tier)


def _load_validation_report_json(path: Optional[str]) -> Optional[dict]:
    """Load an offline end-of-series validation JSON artifact (zero DB queries)."""
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
            print(f"[WARN] Ignoring invalid validation report JSON at {path} (missing 'results' dict).")
            return None
        return data
    except Exception as exc:
        print(f"[WARN] Could not load validation report JSON at {path}: {exc}")
        return None


def _is_fixture_report(rep: dict) -> bool:
    """Return True if a validation report came from synthetic/fixture data."""
    if not isinstance(rep, dict):
        return False
    if str(rep.get("source", "")).strip().lower() == "fixture":
        return True
    warnings = rep.get("warnings") or []
    return any(("fixture" in str(w).lower()) or ("synthetic" in str(w).lower()) for w in warnings)


def _validation_report_sort_key(rep: dict) -> Tuple[str, str, str]:
    res = rep.get("results") or {}
    dr = res.get("date_range") or []
    end_dt = str(dr[1])[:10] if len(dr) >= 2 else (str(dr[0])[:10] if dr else "")
    gen_ts = str(rep.get("generated_at_bkk") or "")
    ser = str(rep.get("series") or "")
    return (end_dt, gen_ts, ser)


def _load_validation_reports_dir(reports_dir: Optional[str]) -> List[dict]:
    """
    Load all *_validation.json artifacts from a local directory (zero DB queries).
    Sorts newest/latest series first and never overwrites one series with another.
    """
    if not reports_dir or not os.path.isdir(reports_dir):
        return []
    loaded: List[dict] = []
    for name in sorted(os.listdir(reports_dir)):
        if not name.endswith("_validation.json"):
            continue
        full_path = os.path.join(reports_dir, name)
        if not os.path.isfile(full_path):
            continue
        rep = _load_validation_report_json(full_path)
        if rep is not None:
            rep = dict(rep)
            rep.setdefault("_source_file", name)
            loaded.append(rep)
    loaded.sort(key=_validation_report_sort_key, reverse=True)
    return loaded


def build_interactive_dashboard(
    trade_date: str,
    futures_ref: float,
    front_series: str,
    next_series: str,
    res_df: pd.DataFrame,
    gamma_flip_cum: float,
    call_wall: float,
    put_wall: float,
    max_pain: float,
    iv_df_front: pd.DataFrame,
    iv_df_next: pd.DataFrame,
    foreign_regime: str,
    upper_1sd: float = None,
    lower_1sd: float = None,
    foreign_footprint: dict = None,
    vol_time_series: list = None,
    write_public_index: bool = True,
    volume_profile: dict = None,
    late_session: dict = None,
    next_series_info: dict = None,
    next_series_metrics: dict = None,
    next_ref: float = None,
    front_dte: int = None,
    front_expiry: str = None,
    generated_at_bkk: str = None,
    tactical_levels: dict = None,
    validation_report: dict = None,
    validation_reports: Optional[List[dict]] = None,
    next_series_readiness: Optional[dict] = None,
) -> str:
    """
    Generates a standalone, responsive, mobile-friendly HTML report with 5 independent
    interactive Plotly charts, each with its own separated legend, generous spacing,
    and a Trader Observation / Key Takeaways box grounded in actual report data.
    """
    common_legend = dict(
        orientation="h",
        yanchor="bottom",
        y=1.06,
        xanchor="left",
        x=0.0,
        bgcolor="rgba(24, 34, 50, 0.90)",
        bordercolor="#2A3950",
        borderwidth=1,
        font=dict(size=11.5, color="#E2E8F0"),
        itemwidth=30,
    )

    def _base_layout(height: int = 430, margin: Optional[dict] = None, legend_y: float = 1.06) -> dict:
        leg = dict(common_legend)
        leg["y"] = legend_y
        return dict(
            template="plotly_dark",
            height=height,
            dragmode=False,
            showlegend=True,
            margin=margin or dict(l=64, r=32, t=68, b=48),
            legend=leg,
            paper_bgcolor="#162030",
            plot_bgcolor="#182232",
        )

    # Resolve front expiry date (ISO) and concise DTE/Expiry labels shared across Charts 1–5
    _front_expiry_iso: Optional[str] = None
    if front_dte is not None:
        try:
            _td_dt = datetime.date.fromisoformat(str(trade_date)[:10])
            _front_expiry_iso = (_td_dt + datetime.timedelta(days=int(round(front_dte)))).isoformat()
        except (TypeError, ValueError):
            _front_expiry_iso = None

    _n_dte_top = next_series_info.get("dte") if next_series_info else None
    _n_exp_top = next_series_info.get("expiry") if next_series_info else None

    def _dte_chip_html(series_lbl: str, dte_val: Any, exp_lbl: Any, is_next: bool = False) -> str:
        parts = [f"{_esc_html(series_lbl)}"]
        warn = False
        if dte_val is not None:
            d_int = int(round(float(dte_val)))
            parts.append(f"DTE ~{d_int}d")
            if (not is_next) and d_int <= 5:
                warn = True
        if exp_lbl:
            parts.append(f"Exp {_esc_html(exp_lbl)}")
        cls = "dte-chip dte-chip-warn" if warn else ("dte-chip dte-chip-next" if is_next else "dte-chip")
        return f'<span class="{cls}">{" · ".join(parts)}</span>'

    def _add_expiry_marker(fig: go.Figure, dates_list: List[Any], expiry_iso: Optional[str], label_txt: str) -> None:
        if not expiry_iso or not dates_list:
            return
        norm_dates = [str(d)[:10] for d in dates_list if d is not None]
        if not norm_dates:
            return
        try:
            exp_dt = datetime.date.fromisoformat(expiry_iso)
            min_dt = datetime.date.fromisoformat(min(norm_dates))
            max_dt = datetime.date.fromisoformat(max(norm_dates))
        except ValueError:
            return
        # Show marker if expiry falls inside the plotted window or within 7 days ahead
        if not (min_dt <= exp_dt <= max_dt + datetime.timedelta(days=7)):
            return
        marker_x = expiry_iso if expiry_iso in norm_dates else norm_dates[-1]
        is_upcoming = expiry_iso not in norm_dates
        ann_txt = f"{label_txt} (upcoming)" if is_upcoming else label_txt
        fig.add_vline(
            x=marker_x,
            line_width=1.4,
            line_dash="dot",
            line_color="#FCD34D",
            opacity=0.85,
        )
        fig.add_annotation(
            x=marker_x,
            y=1.01,
            xref="x",
            yref="paper",
            text=ann_txt,
            showarrow=False,
            xanchor="right" if marker_x == norm_dates[-1] else "left",
            yanchor="bottom",
            font=dict(size=9.5, color="#FCD34D"),
            bgcolor="rgba(58, 37, 10, 0.85)",
            bordercolor="#B45309",
            borderwidth=1,
            borderpad=2,
        )

    # ====================================================
    # Chart 1: Foreign Flow & Cost Basis vs S50 Price
    # ====================================================
    f_series = foreign_footprint.get("series_data", []) if foreign_footprint else []
    if f_series:
        f_dates = [r.get("trade_date") or r.get("date") for r in f_series]
        f_px = [float(r.get("settlement_price", futures_ref)) for r in f_series]
        f_cost = [float(r.get("cost_basis", r.get("settlement_price", futures_ref))) for r in f_series]
        f_net = [int(r.get("foreign_net", 0)) for r in f_series]
    else:
        f_dates = [trade_date]
        f_px = [futures_ref]
        _cb = foreign_footprint.get("cost_basis") if foreign_footprint else None
        _fn = foreign_footprint.get("cum_foreign_net") if foreign_footprint else None
        f_cost = [_cb if _cb is not None else futures_ref]
        f_net = [_fn if _fn is not None else 0]

    f_bar_colors = ["#00E676" if x >= 0 else "#FF1744" for x in f_net]

    fig1 = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.66, 0.34],
    )
    fig1.add_trace(
        go.Scatter(
            x=f_dates, y=f_px,
            mode="lines+markers", name=f"{front_series} S50 Price",
            line=dict(color="#00E5FF", width=2.2),
            marker=dict(size=5),
            hovertemplate="<b>%{x}</b><br>S50 Close: %{y:.1f} pts<extra></extra>"
        ),
        row=1, col=1,
    )
    fig1.add_trace(
        go.Scatter(
            x=f_dates, y=f_cost,
            mode="lines", name="Foreign Running Cost Basis",
            line=dict(color="#FFD600", width=2, dash="dash"),
            hovertemplate="<b>%{x}</b><br>Foreign Cost: %{y:.1f} pts<extra></extra>"
        ),
        row=1, col=1,
    )
    fig1.add_trace(
        go.Bar(
            x=f_dates, y=f_net,
            name="Daily Foreign Net",
            marker_color=f_bar_colors, opacity=0.78,
            hovertemplate="<b>%{x}</b><br>Foreign Net: %{y:+,} contracts<extra></extra>"
        ),
        row=2, col=1,
    )
    if _front_expiry_iso:
        _exp_lbl = f"{front_series} Exp {front_expiry or _front_expiry_iso}"
        _add_expiry_marker(fig1, f_dates, _front_expiry_iso, _exp_lbl)
    fig1.update_layout(**_base_layout(
        height=520,
        margin=dict(l=64, r=36, t=80, b=46),
        legend_y=1.08,
    ))
    fig1.update_xaxes(gridcolor="#26354A", fixedrange=True)
    fig1.update_yaxes(title_text="Price (pts)", gridcolor="#26354A", fixedrange=True, row=1, col=1)
    fig1.update_yaxes(title_text="Foreign Net", gridcolor="#26354A", zeroline=True, zerolinecolor="#475569", fixedrange=True, row=2, col=1)

    # Takeaways for Chart 1
    latest_px = f_px[-1]
    latest_cost = f_cost[-1]
    cost_diff = latest_px - latest_cost
    latest_net = f_net[-1]
    latest_date = f_dates[-1]
    cum_f_net = foreign_footprint.get("cum_foreign_net") if foreign_footprint else None
    cost_basis_deadband = 2.0
    if cost_diff >= cost_basis_deadband:
        if cum_f_net is not None and int(cum_f_net) < 0:
            cost_pos_txt = f"อยู่เหนือต้นทุนเฉลี่ยต่างชาติ (+{cost_diff:.1f} จุด) — สถานะสะสมสุทธิฝั่ง Short เผชิญแรงกดดัน"
        else:
            cost_pos_txt = f"อยู่เหนือต้นทุนเฉลี่ยต่างชาติ (+{cost_diff:.1f} จุด) สะท้อนฝั่ง Long ยังได้เปรียบ"
    elif cost_diff <= -cost_basis_deadband:
        if cum_f_net is not None and int(cum_f_net) < 0:
            cost_pos_txt = f"อยู่ต่ำกว่าต้นทุนเฉลี่ยต่างชาติ ({cost_diff:.1f} จุด) — สถานะสะสมสุทธิฝั่ง Short ได้เปรียบ"
        else:
            cost_pos_txt = f"อยู่ต่ำกว่าต้นทุนเฉลี่ยต่างชาติ ({cost_diff:.1f} จุด) สะท้อนแรงกดดันฝั่ง Short/ขาดทุนฝั่ง Long"
    else:
        cost_pos_txt = (
            f"Near Cost / Neutral — ใกล้เคียงต้นทุนเฉลี่ยต่างชาติ ({cost_diff:+.1f} จุด, "
            f"อยู่ในกรอบ ±{cost_basis_deadband:.1f} จุด) เป็นจุดสมดุลระยะสั้น"
        )

    c1_bullets = [
        f"<strong>ราคาปิดเทียบต้นทุนต่างชาติ:</strong> S50 ล่าสุด <code>{latest_px:.1f}</code> vs ต้นทุนเฉลี่ย <code>{latest_cost:.1f}</code> ({cost_pos_txt})",
        f"<strong>กระแสเงินล่าสุด ({_esc_html(latest_date)}):</strong> Foreign Net <code>{latest_net:+,}</code> สัญญา | สถานะรวม: <code>{_esc_html(foreign_regime)}</code>",
    ]
    if len(f_net) >= 2:
        win_n = min(5, len(f_net))
        recent_sum = sum(f_net[-win_n:])
        c1_bullets.append(
            f"<strong>โมเมนตัม {win_n} วันล่าสุด:</strong> ยอดสุทธิรวม <code>{recent_sum:+,}</code> สัญญา"
        )
    if foreign_footprint:
        fp_parts = []
        if cum_f_net is not None:
            fp_parts.append(f"สะสม <code>{int(cum_f_net):+,}</code> สัญญา")
        if foreign_footprint.get("z_desc"):
            fp_parts.append(_esc_html(foreign_footprint["z_desc"]))
        if foreign_footprint.get("divergence_text"):
            fp_parts.append(_esc_html(foreign_footprint["divergence_text"]))
        if fp_parts:
            c1_bullets.append("<strong>Footprint:</strong> " + " | ".join(fp_parts))

    _c1_n_oi_pct = next_series_info.get("oi_pct") if next_series_info else None
    _c1_is_rollover = (
        (front_dte is not None and front_dte <= 5)
        or (_c1_n_oi_pct is not None and _c1_n_oi_pct >= 50)
    )
    if _c1_is_rollover:
        _ro_details = []
        if front_dte is not None:
            _ro_details.append(f"{_esc_html(front_series)} DTE ~{int(round(front_dte))}d")
        if _c1_n_oi_pct is not None and next_series != front_series:
            _ro_details.append(f"{_esc_html(next_series)} ถือ {_c1_n_oi_pct:.0f}% OI")
        _ro_ctx = " · ".join(_ro_details) if _ro_details else "ช่วงใกล้หมดอายุ"
        c1_bullets.append(
            f"<strong>หมายเหตุ Rollover / Expiry:</strong> {_ro_ctx} — "
            f"ยอด Foreign Net และ Running Cost Basis อาจได้รับผลจากการ Roll สัญญาข้ามซีรีส์ "
            f"ไม่ควรตีความว่าเป็นการเปิดสถานะใหม่ล้วน ๆ"
        )
    c1_bullets.append(
        "<strong>Research Note:</strong> ยอด EOD Foreign Net เป็นข้อมูลรวมทุกซีรีส์ (ไม่มี <code>foreign_oi</code> แยกซีรีส์) "
        "— ตรวจสอบสถิติจริง (live backtest) ด้วย <code>research/foreign_flow_hypothesis.py</code> ก่อนใช้อ้างอิงเชิงพยากรณ์"
    )

    # ====================================================
    # Chart 2: Volatility Regime (ATM IV vs Daily RV)
    # ====================================================
    _rv_min_bars = RV_MIN_FULL_DAY_BARS
    _is_qualified_rv = _is_qualified_rv_entry
    _is_partial_rv = _is_partial_rv_entry

    fig2 = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.66, 0.34],
    )
    if vol_time_series:
        v_dates = [v.get("trade_date") or v.get("date") for v in vol_time_series]
        v_iv = [
            float(v["atm_iv"]) * 100.0
            if v.get("atm_iv") is not None and math.isfinite(float(v["atm_iv"]))
            else None
            for v in vol_time_series
        ]
        v_rv = [
            float(v["rv_annualized"]) * 100.0 if _is_qualified_rv(v) else None
            for v in vol_time_series
        ]
        v_rv_partial = [
            float(v["rv_annualized"]) * 100.0 if _is_partial_rv(v) else None
            for v in vol_time_series
        ]
        v_rv_partial_bars = [
            _rv_bar_count(v) if _is_partial_rv(v) else None
            for v in vol_time_series
        ]
        v_spread = [
            (iv_v - rv_v) if (iv_v is not None and rv_v is not None) else None
            for iv_v, rv_v in zip(v_iv, v_rv)
        ]
        v_spread_colors = [
            "#00E676" if (s is not None and s >= 0) else "#FF5252"
            for s in v_spread
        ]

        fig2.add_trace(
            go.Scatter(
                x=v_dates, y=v_iv,
                mode="lines+markers", name="ATM IV (%)",
                line=dict(color="#BA68C8", width=2.2),
                marker=dict(size=5),
                connectgaps=True,
                hovertemplate="<b>%{x}</b><br>ATM IV: %{y:.2f}%<extra></extra>"
            ),
            row=1, col=1,
        )
        fig2.add_trace(
            go.Scatter(
                x=v_dates, y=v_rv,
                mode="lines+markers", name=f"Daily RV (%) [≥{_rv_min_bars} bars]",
                line=dict(color="#00E676", width=2.2),
                marker=dict(size=6, symbol="diamond"),
                connectgaps=False,
                hovertemplate="<b>%{x}</b><br>Daily RV: %{y:.2f}%<extra></extra>"
            ),
            row=1, col=1,
        )
        if any(p is not None for p in v_rv_partial):
            fig2.add_trace(
                go.Scatter(
                    x=v_dates, y=v_rv_partial,
                    customdata=v_rv_partial_bars,
                    mode="markers", name=f"Partial RV (<{_rv_min_bars} bars, excluded)",
                    marker=dict(size=8, symbol="triangle-up-open", color="#FFB74D", line=dict(width=1.8, color="#FFB74D")),
                    hovertemplate="<b>%{x}</b><br>Partial RV: %{y:.2f}% (%{customdata} bars &lt; 310, unqualified)<extra></extra>"
                ),
                row=1, col=1,
            )
        fig2.add_trace(
            go.Bar(
                x=v_dates, y=v_spread,
                name="IV - RV Spread (vol pts)",
                marker_color=v_spread_colors,
                opacity=0.82,
                hovertemplate="<b>%{x}</b><br>IV–RV Spread: %{y:+.2f} vol pts<extra></extra>"
            ),
            row=2, col=1,
        )
        if _front_expiry_iso:
            _exp_lbl = f"{front_series} Exp {front_expiry or _front_expiry_iso}"
            _add_expiry_marker(fig2, v_dates, _front_expiry_iso, _exp_lbl)
    else:
        fig2.add_annotation(
            text="ไม่มีข้อมูล ATM IV / RV ย้อนหลัง",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=14, color="#94A3B8"),
        )
    fig2.update_layout(**_base_layout(
        height=500,
        margin=dict(l=64, r=32, t=76, b=46),
        legend_y=1.08,
    ))
    fig2.update_xaxes(gridcolor="#26354A", fixedrange=True)
    fig2.update_yaxes(title_text="Volatility (%)", gridcolor="#26354A", fixedrange=True, row=1, col=1)
    fig2.update_yaxes(title_text="IV - RV (pts)", gridcolor="#26354A", zeroline=True, zerolinecolor="#475569", fixedrange=True, row=2, col=1)

    # Takeaways for Chart 2
    if vol_time_series:
        valid_iv_pts = [
            (v.get("trade_date") or v.get("date"), float(v["atm_iv"]) * 100.0)
            for v in vol_time_series
            if v.get("atm_iv") is not None and math.isfinite(float(v["atm_iv"]))
        ]
        valid_rv_pts = [
            (v.get("trade_date") or v.get("date"), float(v["rv_annualized"]) * 100.0)
            for v in vol_time_series
            if _is_qualified_rv(v)
        ]
        partial_rv_pts = [
            (v.get("trade_date") or v.get("date"), float(v["rv_annualized"]) * 100.0, _rv_bar_count(v))
            for v in vol_time_series
            if _is_partial_rv(v)
        ]
        c2_bullets = []
        _dte_ctx = f" | DTE ~<code>{int(round(front_dte))}d</code> ({_esc_html(front_series)})" if front_dte is not None else ""
        c2_bullets.append(
            f"<strong>RV Coverage &amp; DTE:</strong> <code>{len(valid_rv_pts)}/{len(vol_time_series)}</code> วัน "
            f"(เกณฑ์ ≥{_rv_min_bars} bars){_dte_ctx}"
        )
        if valid_iv_pts:
            iv_d, iv_val = valid_iv_pts[-1]
            c2_bullets.append(f"<strong>ATM IV ล่าสุด ({_esc_html(iv_d)}):</strong> <code>{iv_val:.2f}%</code>")
        if valid_rv_pts:
            rv_d, rv_val = valid_rv_pts[-1]
            c2_bullets.append(f"<strong>Daily RV ล่าสุด ({_esc_html(rv_d)}):</strong> <code>{rv_val:.2f}%</code> (มีข้อมูล RV ครบเกณฑ์ ≥{_rv_min_bars} bars จำนวน <code>{len(valid_rv_pts)}/{len(vol_time_series)}</code> วัน)")
        else:
            c2_bullets.append(f"<strong>Daily RV:</strong> ยังไม่มีวันที่ผ่านเกณฑ์ ≥{_rv_min_bars} bars จากทั้งหมด <code>{len(vol_time_series)}</code> วัน")
        if partial_rv_pts:
            c2_bullets.append(
                f"<strong>วันที่ข้อมูลไม่ครบ (Partial &lt;{_rv_min_bars} bars):</strong> "
                f"แยก <code>{len(partial_rv_pts)}</code> วันออกจากเส้น RV หลัก (แสดงเป็นสัญลักษณ์สามเหลี่ยมโปร่งเพื่อไม่ให้ลากเส้นต่อเนื่องข้ามช่วงที่ข้อมูลไม่สมบูรณ์)"
            )
        iv_by_date = {str(d): v for d, v in valid_iv_pts if d is not None}
        rv_by_date = {str(d): v for d, v in valid_rv_pts if d is not None}
        common_dates = sorted(set(iv_by_date) & set(rv_by_date))
        if common_dates:
            spread_dt = common_dates[-1]
            spread = iv_by_date[spread_dt] - rv_by_date[spread_dt]
            if spread >= IV_RV_SHORT_PREMIUM_MIN_SPREAD_PTS:
                spread_msg = (
                    f"IV สูงกว่า RV (<code>{spread:+.2f}%</code> ≥ +{IV_RV_SHORT_PREMIUM_MIN_SPREAD_PTS:.1f} vol pts) "
                    f"— Options มี Risk Premium สูงพอชดเชย Bid-Ask Spread/ค่าธรรมเนียม เอื้อต่อกลยุทธ์ขาย Premium / เทรดในกรอบ"
                )
            elif spread > 0.5:
                spread_msg = (
                    f"IV สูงกว่า RV เล็กน้อย (<code>{spread:+.2f}%</code> &lt; +{IV_RV_SHORT_PREMIUM_MIN_SPREAD_PTS:.1f} vol pts) "
                    f"— ส่วนต่างยังไม่คุ้ม Bid-Ask Spread และค่าธรรมเนียมสำหรับการขาย Premium"
                )
            elif spread < -0.5:
                spread_msg = f"IV ต่ำกว่า RV (<code>{spread:+.2f}%</code>) — ตลาดจริงแกว่งแรงกว่าที่ Options ประเมินไว้ ระวังความเสี่ยง Breakout"
            else:
                spread_msg = f"IV ใกล้เคียง RV (<code>{spread:+.2f}%</code>) — ราคา Options สอดคล้องกับการแกว่งตัวจริง"
            c2_bullets.append(f"<strong>IV–RV Spread ({_esc_html(spread_dt)}):</strong> {spread_msg}")
    else:
        c2_bullets = [
            "<strong>ข้อมูล Time-Series:</strong> ไม่มีข้อมูลย้อนหลังของ ATM IV และ Daily RV สำหรับรายงานชุดนี้"
        ]

    # ====================================================
    # Chart 3: Net GEX Profile by Strike (front + optional next)
    # ====================================================
    def _fmt_gex(val: float, unit_scale: float = 1.0, unit_label: str = "MB/pt") -> str:
        scaled = float(val) * unit_scale
        if abs(scaled) < 1e-12:
            return f"0 {unit_label}"
        if abs(scaled) >= 1.0:
            return f"{scaled:+.2f} {unit_label}"
        if abs(scaled) >= 0.01:
            return f"{scaled:+.3f} {unit_label}"
        return f"{scaled:+.4f} {unit_label}"

    _has_next_res = (
        next_series != front_series
        and next_series_metrics is not None
        and next_series_metrics.get("res_df") is not None
        and not next_series_metrics["res_df"].empty
    )
    _next_res_df_for_gate = next_series_metrics["res_df"] if (next_series_metrics is not None) else None
    _explicit_gate = next_series_readiness
    if _explicit_gate is None and next_series_info and isinstance(next_series_info.get("readiness"), dict):
        _explicit_gate = next_series_info.get("readiness")
    if _explicit_gate is None and next_series_info and "history_days" in next_series_info:
        _explicit_gate = evaluate_next_series_readiness(
            front_series=front_series,
            next_series=next_series,
            history_days=next_series_info.get("history_days"),
            iv_df_next=iv_df_next,
            res_df_next=_next_res_df_for_gate,
        )

    if _explicit_gate is not None:
        _allow_next_series = bool(_explicit_gate.get("ready"))
        has_next_panel = _allow_next_series and _has_next_res
        _next_pending_note = "" if has_next_panel else str(_explicit_gate.get("status_note") or "")
    else:
        _allow_next_series = True
        has_next_panel = _has_next_res
        _next_pending_note = ""

    # Normalize Y-axis unit across front & next panels so side-by-side comparisons never mix THB/pt and kTHB/pt.
    def _max_abs_gex_mb(df: pd.DataFrame) -> float:
        if df is None or df.empty or "net_gex_mb" not in df.columns:
            return 0.0
        vals = df["net_gex_mb"].dropna().abs()
        return float(vals.max()) if not vals.empty else 0.0

    shared_max_abs_gex = max(
        _max_abs_gex_mb(res_df),
        _max_abs_gex_mb(next_series_metrics["res_df"]) if has_next_panel else 0.0,
    )
    if 0.0 < shared_max_abs_gex < 0.05:
        shared_gex_scale = 1e3
        shared_gex_unit = "kTHB/pt"
        shared_gex_hover_fmt = "+,.3f" if shared_max_abs_gex < 0.005 else "+,.2f"
    else:
        shared_gex_scale = 1.0
        shared_gex_unit = "MB/pt"
        shared_gex_hover_fmt = "+,.3f"

    c3_plot_width_px = 420.0 if has_next_panel else 820.0

    def _build_chart3_gex(
        series_name: str,
        ref_px: float,
        gex_df: pd.DataFrame,
        flip_val: Optional[float],
        c_wall: Optional[float],
        p_wall: Optional[float],
        mp_val: Optional[float],
        u1sd: Optional[float],
        l1sd: Optional[float],
        gex_scale: float = shared_gex_scale,
        gex_unit: str = shared_gex_unit,
        gex_hover_fmt: str = shared_gex_hover_fmt,
        plot_width_px: float = c3_plot_width_px,
    ) -> Tuple[go.Figure, List[str], List[float]]:
        fig = go.Figure()
        y_vals = (gex_df["net_gex_mb"] * gex_scale) if not gex_df.empty else []
        colors = ["#00E676" if x >= 0 else "#FF1744" for x in gex_df["net_gex_mb"]] if not gex_df.empty else []

        # 1-SD shaded band behind bars (replaces extra 1-SD vlines to keep chart clean)
        if u1sd is not None and l1sd is not None and math.isfinite(float(u1sd)) and math.isfinite(float(l1sd)):
            x0_sd, x1_sd = min(float(l1sd), float(u1sd)), max(float(l1sd), float(u1sd))
            fig.add_vrect(
                x0=x0_sd,
                x1=x1_sd,
                fillcolor="rgba(179, 136, 255, 0.14)",
                line_width=1,
                line_color="rgba(179, 136, 255, 0.35)",
                layer="below",
            )
            fig.add_trace(
                go.Scatter(
                    x=[None], y=[None], mode="markers",
                    marker=dict(size=10, color="rgba(179, 136, 255, 0.45)", symbol="square"),
                    name=f"1-SD Band ({x0_sd:.1f}–{x1_sd:.1f})",
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Bar(
                x=gex_df["strike"] if not gex_df.empty else [],
                y=y_vals,
                marker_color=colors,
                name=f"Net GEX ({gex_unit})",
                hovertemplate=f"<b>Strike %{{x}}</b><br>Net GEX: %{{y:{gex_hover_fmt}}} {gex_unit}<extra></extra>"
            )
        )
        # Keep only F, Gamma Flip, and merged Walls vlines
        vlines = [
            {"x": ref_px, "width": 2.0, "dash": "dash", "color": "#00E5FF", "text": f"F: {ref_px:.1f}", "font_size": 10.5, "prefer": "top"},
        ]
        if c_wall is not None:
            vlines.append({"x": c_wall, "width": 1.5, "dash": "dashdot", "color": "#69F0AE", "text": f"Call Wall: {c_wall:.0f}", "font_size": 10.0, "prefer": "top"})
        if p_wall is not None:
            vlines.append({"x": p_wall, "width": 1.5, "dash": "dashdot", "color": "#FF5252", "text": f"Put Wall: {p_wall:.0f}", "font_size": 10.0, "prefer": "bottom"})
        if flip_val is not None and math.isfinite(float(flip_val)):
            vlines.append({"x": flip_val, "width": 2.5, "dash": "dot", "color": "#FFD600", "text": f"Flip: {flip_val:.1f}", "font_size": 10.5, "prefer": "bottom"})

        strikes_list = [float(s) for s in gex_df["strike"].tolist()] if not gex_df.empty else []
        top_t, bot_t = _add_non_overlapping_vlines(fig, vlines, strikes_list, plot_width_px=plot_width_px)
        m_t = 76 + top_t * 28
        m_b = 54 + bot_t * 28
        fig.update_layout(**_base_layout(
            height=320 + m_t + m_b,
            margin=dict(l=72, r=42, t=m_t, b=m_b),
            legend_y=1.06 + top_t * 0.11,
        ))
        fig.update_xaxes(gridcolor="#26354A", fixedrange=True)
        fig.update_yaxes(title_text=f"Net GEX ({gex_unit})", gridcolor="#26354A", fixedrange=True)

        total_gex_mb = float(gex_df["net_gex_mb"].sum()) if not gex_df.empty else 0.0
        bullets: List[str] = []
        if flip_val is not None and math.isfinite(float(flip_val)):
            flip_gap = ref_px - flip_val
            if flip_gap >= 0:
                regime_msg = f"<strong>Positive Gamma</strong> (S50 สูงกว่า Flip <code>+{flip_gap:.1f}</code> จุด) — ดีลเลอร์มัก Hedge สวนทาง ช่วยชะลอความผันผวน"
            else:
                regime_msg = f"<strong>Negative Gamma</strong> (S50 ต่ำกว่า Flip <code>{flip_gap:.1f}</code> จุด) — ดีลเลอร์มัก Hedge ตามทิศ เพิ่มความผันผวน"
            bullets.append(f"<strong>โซน Gamma (Flip {flip_val:.1f}):</strong> {regime_msg}")
        else:
            bullets.append("<strong>โซน Gamma:</strong> ไม่พบจุดตัด Gamma Flip ที่ชัดเจนจากข้อมูล Strike ปัจจุบัน")

        opt_txt = _format_opt_wall_summary(c_wall, p_wall, mp_val)
        walls_txt = f"Opt <code>{_esc_html(opt_txt)}</code>"
        if u1sd is not None and l1sd is not None:
            walls_txt += f" | แถบ 1-SD <code>{l1sd:.1f} – {u1sd:.1f}</code>"
        bullets.append(f"<strong>แนวสำคัญ ({_esc_html(series_name)}):</strong> {walls_txt}")

        if not gex_df.empty:
            pos_row = gex_df.loc[gex_df["net_gex_mb"].idxmax()]
            neg_row = gex_df.loc[gex_df["net_gex_mb"].idxmin()]
            pos_val = float(pos_row["net_gex_mb"])
            neg_val = float(neg_row["net_gex_mb"])
            pos_k = float(pos_row["strike"])
            neg_k = float(neg_row["strike"])
            peak_parts: List[str] = []
            if pos_val > 0:
                peak_parts.append(f"บวกสูงสุดที่ Strike <code>{pos_k:.0f}</code>: <code>{_fmt_gex(pos_val, gex_scale, gex_unit)}</code>")
            else:
                peak_parts.append(f"สูงสุดที่ Strike <code>{pos_k:.0f}</code>: <code>{_fmt_gex(pos_val, gex_scale, gex_unit)}</code>")
            if neg_val < 0:
                peak_parts.append(f"ลบสูงสุดที่ Strike <code>{neg_k:.0f}</code>: <code>{_fmt_gex(neg_val, gex_scale, gex_unit)}</code>")
            else:
                peak_parts.append(f"ต่ำสุดที่ Strike <code>{neg_k:.0f}</code>: <code>{_fmt_gex(neg_val, gex_scale, gex_unit)}</code>")
            wall_diff_note = ""
            if (c_wall is not None and pos_val > 0 and abs(pos_k - float(c_wall)) >= 0.5) or (
                p_wall is not None and neg_val < 0 and abs(neg_k - float(p_wall)) >= 0.5
            ):
                wall_diff_note = " — หมายเหตุ: Call/Put Wall อิง OI สูงสุด จึงอาจอยู่คนละ Strike กับจุดที่ Net GEX สูงสุดเมื่อมี Call/Put OI หักล้างกัน"
            bullets.append(
                f"<strong>Net GEX รวม:</strong> <code>{_fmt_gex(total_gex_mb, gex_scale, gex_unit)}</code> "
                f"({' | '.join(peak_parts)}){wall_diff_note}"
            )
        return fig, bullets, strikes_list

    fig3, c3_bullets, c3_strikes = _build_chart3_gex(
        front_series, futures_ref, res_df, gamma_flip_cum, call_wall, put_wall, max_pain, upper_1sd, lower_1sd
    )

    if has_next_panel:
        n_res_df = next_series_metrics["res_df"]
        n_px = float(next_ref) if next_ref is not None else float(
            next_series_info.get("settlement") if (next_series_info and next_series_info.get("settlement") is not None) else futures_ref
        )
        fig3_next, c3_bullets_next, c3_strikes_next = _build_chart3_gex(
            next_series,
            n_px,
            n_res_df,
            next_series_metrics.get("gamma_flip_val"),
            next_series_metrics.get("call_wall"),
            next_series_metrics.get("put_wall"),
            next_series_metrics.get("max_pain"),
            next_series_metrics.get("upper_1sd"),
            next_series_metrics.get("lower_1sd"),
        )
    else:
        fig3_next, c3_bullets_next, c3_strikes_next = None, [], []

    # ====================================================
    # Chart 4: IV Smile & Skew Curve
    # ====================================================
    fig4 = go.Figure()
    c_front = pd.DataFrame()
    p_front = pd.DataFrame()
    c_next = pd.DataFrame()
    iv_clipped_count = 0
    iv_illiquid_count = 0
    iv_cap_pct = 45.0
    _iv_extreme_wing_cap = 0.60
    _iv_hard_cap = 1.00
    _iv_min_wing_oi = 10

    def _clip_iv_outliers(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int, float]:
        if df.empty:
            return df, 0, 0, 45.0
        vals = df["iv"].astype(float)
        med = float(vals.median()) if len(vals) else 0.15
        cap = max(0.45, med * 2.5)
        cap_mask = (vals > 0.0) & (vals <= cap) & (vals <= _iv_hard_cap)
        illiquid_mask = pd.Series(False, index=df.index)
        if "oi" in df.columns:
            oi_vals = pd.to_numeric(df["oi"], errors="coerce").fillna(0.0)
            # Exclude zero-OI strikes (phantom deep-ITM settlement IV spikes) AND
            # extreme wing strikes (>60% IV) with low OI (<10).
            illiquid_mask = (oi_vals <= 0.0) | ((vals > _iv_extreme_wing_cap) & (oi_vals < _iv_min_wing_oi))
        keep_mask = cap_mask & (~illiquid_mask)
        illiquid_dropped = int((illiquid_mask & cap_mask).sum())
        spike_dropped = int((~cap_mask).sum())
        return df[keep_mask].copy(), spike_dropped, illiquid_dropped, cap * 100.0

    def _iv_hover_kwargs(df: pd.DataFrame, label: str) -> dict:
        if "oi" in df.columns:
            oi_vals = pd.to_numeric(df["oi"], errors="coerce").fillna(0).astype(int).tolist()
            return {
                "customdata": oi_vals,
                "hovertemplate": f"<b>%{{x}} {label}</b><br>IV: %{{y:.2f}}%<br>OI: %{{customdata:,}}<extra></extra>",
            }
        return {
            "hovertemplate": f"<b>%{{x}} {label}</b><br>IV: %{{y:.2f}}%<extra></extra>",
        }

    n_term_ref = float(next_ref) if next_ref is not None else float(
        next_series_info.get("settlement") if (next_series_info and next_series_info.get("settlement") is not None) else futures_ref
    )

    if not iv_df_front.empty:
        _front_otypes = iv_df_front["option_type"].astype(str).str.strip().str.upper()
        c_front_raw = iv_df_front[(_front_otypes == "C") & (iv_df_front["iv"].notnull())].sort_values("strike")
        p_front_raw = iv_df_front[(_front_otypes == "P") & (iv_df_front["iv"].notnull())].sort_values("strike")
        c_front, _c_clip, _c_ill, _c_cap = _clip_iv_outliers(c_front_raw)
        p_front, _p_clip, _p_ill, _p_cap = _clip_iv_outliers(p_front_raw)
        iv_clipped_count += _c_clip + _p_clip
        iv_illiquid_count += _c_ill + _p_ill
        iv_cap_pct = max(iv_cap_pct, _c_cap, _p_cap)
        if not c_front.empty:
            fig4.add_trace(
                go.Scatter(
                    x=c_front["strike"], y=c_front["iv"] * 100.0,
                    mode="lines+markers", name=f"{front_series} Call IV (%)",
                    line=dict(color="#00E5FF", width=2.2),
                    marker=dict(size=5),
                    **_iv_hover_kwargs(c_front, "Call"),
                )
            )
        if not p_front.empty:
            fig4.add_trace(
                go.Scatter(
                    x=p_front["strike"], y=p_front["iv"] * 100.0,
                    mode="lines+markers", name=f"{front_series} Put IV (%)",
                    line=dict(color="#FF4081", width=2.2),
                    marker=dict(size=5),
                    **_iv_hover_kwargs(p_front, "Put"),
                )
            )

    if _allow_next_series and not iv_df_next.empty and next_series != front_series:
        _next_otypes = iv_df_next["option_type"].astype(str).str.strip().str.upper()
        c_next_raw = iv_df_next[(_next_otypes == "C") & (iv_df_next["iv"].notnull())].sort_values("strike")
        c_next, _n_clip, _n_ill, _n_cap = _clip_iv_outliers(c_next_raw)
        iv_clipped_count += _n_clip
        iv_illiquid_count += _n_ill
        iv_cap_pct = max(iv_cap_pct, _n_cap)
        if not c_next.empty:
            fig4.add_trace(
                go.Scatter(
                    x=c_next["strike"], y=c_next["iv"] * 100.0,
                    mode="lines", name=f"{next_series} Term Skew (%)",
                    line=dict(color="#B388FF", width=1.8, dash="dot"),
                    **_iv_hover_kwargs(c_next, "Next Q"),
                )
            )

    c4_strikes = []
    if not c_front.empty:
        c4_strikes.extend(float(s) for s in c_front["strike"].tolist())
    if not p_front.empty:
        c4_strikes.extend(float(s) for s in p_front["strike"].tolist())
    if not c_next.empty:
        c4_strikes.extend(float(s) for s in c_next["strike"].tolist())
    top_tiers_4, _ = _add_non_overlapping_vlines(
        fig4,
        [{"x": futures_ref, "width": 1.5, "dash": "dash", "color": "#B0BEC5", "text": f"F: {futures_ref:.1f}", "font_size": 10.0, "prefer": "top"}],
        c4_strikes,
    )
    c4_margin_t = 72 + top_tiers_4 * 26
    fig4.update_layout(**_base_layout(
        height=320 + c4_margin_t + 48,
        margin=dict(l=64, r=36, t=c4_margin_t, b=48),
        legend_y=1.06 + top_tiers_4 * 0.10,
    ))
    fig4.update_xaxes(gridcolor="#26354A", fixedrange=True)
    fig4.update_yaxes(title_text="Implied Volatility (%)", gridcolor="#26354A", fixedrange=True)

    # Takeaways for Chart 4
    c4_bullets = []
    if not c_front.empty or not p_front.empty:
        if not c_front.empty and not p_front.empty:
            otm_puts = p_front[p_front["strike"] < futures_ref]
            otm_calls = c_front[c_front["strike"] > futures_ref]
            avg_p = float(otm_puts["iv"].mean() * 100.0) if not otm_puts.empty else float(p_front["iv"].mean() * 100.0)
            avg_c = float(otm_calls["iv"].mean() * 100.0) if not otm_calls.empty else float(c_front["iv"].mean() * 100.0)
            skew_diff = avg_p - avg_c
            if skew_diff > 1.0:
                skew_note = f"Put IV สูงกว่า Call IV (<code>+{abs(skew_diff):.2f}%</code>) — ตลาดให้น้ำหนักประกันความเสี่ยงขาลง (Downside Hedging)"
            elif skew_diff < -1.0:
                skew_note = f"Call IV สูงกว่า Put IV (<code>+{abs(skew_diff):.2f}%</code>) — มีแรงเก็งกำไร/ป้องกันความเสี่ยงขาขึ้นเด่น"
            else:
                skew_note = f"Put IV และ Call IV ใกล้เคียงกัน (<code>{skew_diff:+.2f}%</code>) — ความคาดหวังความเสี่ยงสองฝั่งสมดุล"
            c4_bullets.append(f"<strong>โครงสร้าง Skew ({_esc_html(front_series)}):</strong> {skew_note}")
        if not c_front.empty:
            atm_c_row = c_front.iloc[(c_front["strike"] - futures_ref).abs().argsort()[:1]].iloc[0]
            c4_bullets.append(
                f"<strong>Call IV ใกล้ ATM (Strike {float(atm_c_row['strike']):.0f}):</strong> <code>{float(atm_c_row['iv']) * 100.0:.2f}%</code>"
            )
        if not p_front.empty:
            atm_p_row = p_front.iloc[(p_front["strike"] - futures_ref).abs().argsort()[:1]].iloc[0]
            c4_bullets.append(
                f"<strong>Put IV ใกล้ ATM (Strike {float(atm_p_row['strike']):.0f}):</strong> <code>{float(atm_p_row['iv']) * 100.0:.2f}%</code>"
            )
        if not c_next.empty and not c_front.empty:
            f_atm_row = c_front.iloc[(c_front["strike"] - futures_ref).abs().argsort()[:1]].iloc[0]
            n_atm_row = c_next.iloc[(c_next["strike"] - n_term_ref).abs().argsort()[:1]].iloc[0]
            f_atm_k = float(f_atm_row["strike"])
            n_atm_k = float(n_atm_row["strike"])
            front_atm_iv = float(f_atm_row["iv"] * 100.0)
            next_atm_iv = float(n_atm_row["iv"] * 100.0)
            term_diff = next_atm_iv - front_atm_iv
            term_state = "Contango (ซีรีส์ถัดไปแพงกว่า)" if term_diff >= 0 else "Backwardation (ซีรีส์ใกล้แพงกว่า)"
            if abs(f_atm_k - n_atm_k) >= 0.5:
                same_k_rows = c_next[c_next["strike"].astype(float).sub(f_atm_k).abs() < 0.05]
                same_k_note = ""
                if not same_k_rows.empty:
                    same_k_iv = float(same_k_rows.iloc[0]["iv"] * 100.0)
                    same_k_diff = same_k_iv - front_atm_iv
                    same_k_note = (
                        f" | เทียบ Strike เดียวกัน @{f_atm_k:.0f}: "
                        f"<code>{front_atm_iv:.2f}%</code> vs <code>{same_k_iv:.2f}%</code> (Δ<code>{same_k_diff:+.2f}%</code>)"
                    )
                c4_bullets.append(
                    f"<strong>Term Structure ({_esc_html(front_series)} vs {_esc_html(next_series)} — "
                    f"ATM คนละ Strike, F={futures_ref:.1f} vs {n_term_ref:.1f}):</strong> "
                    f"@{f_atm_k:.0f} <code>{front_atm_iv:.2f}%</code> vs "
                    f"@{n_atm_k:.0f} <code>{next_atm_iv:.2f}%</code> ({term_state}){same_k_note}"
                )
            else:
                c4_bullets.append(
                    f"<strong>Term Structure ({_esc_html(front_series)} vs {_esc_html(next_series)} — Strike เดียวกัน):</strong> "
                    f"@{f_atm_k:.0f} <code>{front_atm_iv:.2f}%</code> vs "
                    f"@{n_atm_k:.0f} <code>{next_atm_iv:.2f}%</code> ({term_state})"
                )
        if iv_clipped_count > 0 or iv_illiquid_count > 0:
            _total_iv_dropped = iv_clipped_count + iv_illiquid_count
            _drop_reasons = []
            if iv_clipped_count > 0:
                _drop_reasons.append(f"spike &gt;<code>{iv_cap_pct:.0f}%</code> จำนวน <code>{iv_clipped_count}</code> จุด")
            if iv_illiquid_count > 0:
                _drop_reasons.append(
                    f"OI=0 หรือ wing &gt;<code>{_iv_extreme_wing_cap*100:.0f}%</code> ที่ OI&lt;{int(_iv_min_wing_oi)} จำนวน <code>{iv_illiquid_count}</code> จุด"
                )
            c4_bullets.append(
                f"<strong>หมายเหตุคุณภาพ IV:</strong> ตัดค่าผิดปกติ (Outlier) <code>{_total_iv_dropped}</code> จุด "
                f"({' / '.join(_drop_reasons)}) ออกจากกราฟ (มักเกิดจาก OTM สภาพคล่องต่ำ)"
            )
    else:
        c4_bullets.append(
            f"<strong>ข้อมูล IV Smile:</strong> ไม่มีข้อมูล Strike-level IV ของ {_esc_html(front_series)} / {_esc_html(next_series)} ในชุดข้อมูลนี้"
        )

    # ====================================================
    # Chart 5: Open Interest Distribution & Max Pain (front + optional next)
    # ====================================================
    def _build_chart5_oi(
        series_name: str,
        ref_px: float,
        gex_df: pd.DataFrame,
        c_wall: Optional[float],
        p_wall: Optional[float],
        mp_val: Optional[float],
        strikes_list: List[float],
        oi_share_pct: Optional[float] = None,
    ) -> Tuple[go.Figure, List[str]]:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=gex_df["strike"] if not gex_df.empty else [],
                y=gex_df["call_oi"] if not gex_df.empty else [],
                name="Call OI", marker_color="#29B6F6", opacity=0.85,
                hovertemplate="<b>Strike %{x} Call OI</b>: %{y:,}<extra></extra>"
            )
        )
        fig.add_trace(
            go.Bar(
                x=gex_df["strike"] if not gex_df.empty else [],
                y=gex_df["put_oi"] if not gex_df.empty else [],
                name="Put OI", marker_color="#FF7043", opacity=0.85,
                hovertemplate="<b>Strike %{x} Put OI</b>: %{y:,}<extra></extra>"
            )
        )
        vlines = []
        if c_wall is not None:
            vlines.append({"x": c_wall, "width": 1.5, "dash": "dashdot", "color": "#69F0AE", "text": f"Call Wall: {c_wall:.0f}", "font_size": 10.0, "prefer": "top"})
        if p_wall is not None:
            vlines.append({"x": p_wall, "width": 1.5, "dash": "dashdot", "color": "#FF5252", "text": f"Put Wall: {p_wall:.0f}", "font_size": 10.0, "prefer": "top"})
        if mp_val is not None:
            vlines.append({"x": mp_val, "width": 2.0, "dash": "dash", "color": "#FFD600", "text": f"Max Pain: {mp_val:.0f}", "font_size": 10.5, "prefer": "top"})

        top_t, _ = _add_non_overlapping_vlines(fig, vlines, strikes_list)
        m_t = 76 + top_t * 28
        m_b = 58
        fig.update_layout(**_base_layout(
            height=320 + m_t + m_b,
            margin=dict(l=64, r=36, t=m_t, b=m_b),
            legend_y=1.06 + top_t * 0.11,
        ))
        fig.update_layout(barmode="group")
        fig.update_xaxes(title_text="Strike Price", gridcolor="#26354A", fixedrange=True)
        fig.update_yaxes(title_text="Contracts (OI)", gridcolor="#26354A", fixedrange=True)

        bullets: List[str] = []
        if not gex_df.empty:
            tot_call_oi = int(gex_df["call_oi"].sum())
            tot_put_oi = int(gex_df["put_oi"].sum())
            pcr_txt = f"<code>{tot_put_oi / tot_call_oi:.2f}</code>" if tot_call_oi > 0 else "N/A"
            share_txt = f" | สัดส่วน OI: <code>{oi_share_pct:.1f}%</code>" if oi_share_pct is not None else ""
            top_call_row = gex_df.loc[gex_df["call_oi"].idxmax()]
            top_put_row = gex_df.loc[gex_df["put_oi"].idxmax()]
            bullets.append(
                f"<strong>ภาพรวม OI ({_esc_html(series_name)}):</strong> Call OI รวม <code>{tot_call_oi:,}</code> | "
                f"Put OI รวม <code>{tot_put_oi:,}</code> | Put/Call Ratio = {pcr_txt}{share_txt}"
            )
            bullets.append(
                f"<strong>จุดกระจุกตัวสูงสุด:</strong> Call OI หนาสุดที่ Strike <code>{float(top_call_row['strike']):.0f}</code> "
                f"(<code>{int(top_call_row['call_oi']):,}</code> สัญญา) | "
                f"Put OI หนาสุดที่ Strike <code>{float(top_put_row['strike']):.0f}</code> "
                f"(<code>{int(top_put_row['put_oi']):,}</code> สัญญา)"
            )
            opt_wall_txt = _format_opt_wall_summary(c_wall, p_wall, mp_val)
            mp_tail = ""
            if mp_val is not None:
                mp_gap = ref_px - mp_val
                mp_tail = f" | S50 <code>{ref_px:.1f}</code> (ห่าง Max Pain <code>{mp_gap:+.1f}</code> จุด)"
            bullets.append(f"<strong>แนวโครงสร้าง (C/P/MP):</strong> <code>{_esc_html(opt_wall_txt)}</code>{mp_tail}")
        else:
            mp_str = f"{mp_val:.0f}" if mp_val is not None else "n/a"
            bullets.append(f"<strong>Max Pain:</strong> <code>{mp_str}</code> (ไม่มีข้อมูลกระจายตัว OI ราย Strike)")
        return fig, bullets

    _front_opt_oi_tot = int(res_df["call_oi"].sum() + res_df["put_oi"].sum()) if (not res_df.empty and "call_oi" in res_df.columns and "put_oi" in res_df.columns) else 0
    _next_opt_oi_tot = (
        int(next_series_metrics["res_df"]["call_oi"].sum() + next_series_metrics["res_df"]["put_oi"].sum())
        if (has_next_panel and "call_oi" in next_series_metrics["res_df"].columns and "put_oi" in next_series_metrics["res_df"].columns)
        else 0
    )
    _combined_opt_oi = _front_opt_oi_tot + _next_opt_oi_tot
    _front_opt_share_pct = (_front_opt_oi_tot / _combined_opt_oi * 100.0) if (has_next_panel and _combined_opt_oi > 0) else None
    _next_opt_share_pct = (_next_opt_oi_tot / _combined_opt_oi * 100.0) if (has_next_panel and _combined_opt_oi > 0) else None

    fig5, c5_bullets = _build_chart5_oi(
        front_series, futures_ref, res_df, call_wall, put_wall, max_pain, c3_strikes,
        oi_share_pct=_front_opt_share_pct,
    )
    if has_next_panel:
        n_res_df = next_series_metrics["res_df"]
        n_px = float(next_ref) if next_ref is not None else float(
            next_series_info.get("settlement") if (next_series_info and next_series_info.get("settlement") is not None) else futures_ref
        )
        fig5_next, c5_bullets_next = _build_chart5_oi(
            next_series,
            n_px,
            n_res_df,
            next_series_metrics.get("call_wall"),
            next_series_metrics.get("put_wall"),
            next_series_metrics.get("max_pain"),
            c3_strikes_next,
            oi_share_pct=_next_opt_share_pct,
        )
    else:
        fig5_next, c5_bullets_next = None, []

    # ====================================================
    # Assemble Standalone Responsive HTML Document
    # ====================================================
    plotly_config = {
        "displayModeBar": False,
        "scrollZoom": False,
        "responsive": True
    }

    chart1_html = fig1.to_html(include_plotlyjs=True, full_html=False, config=plotly_config)
    chart2_html = fig2.to_html(include_plotlyjs=False, full_html=False, config=plotly_config)
    chart3_html = fig3.to_html(include_plotlyjs=False, full_html=False, config=plotly_config)
    chart4_html = fig4.to_html(include_plotlyjs=False, full_html=False, config=plotly_config)
    chart5_html = fig5.to_html(include_plotlyjs=False, full_html=False, config=plotly_config)

    _front_dte_chip = _dte_chip_html(front_series, front_dte, front_expiry, is_next=False)
    _next_dte_chip = _dte_chip_html(next_series, _n_dte_top, _n_exp_top, is_next=True) if (_allow_next_series and next_series != front_series) else ""
    _dte_row_front = f'<div class="chart-dte-row">{_front_dte_chip}</div>'
    _dte_row_both = f'<div class="chart-dte-row">{_front_dte_chip}{_next_dte_chip}</div>'

    c3_title_front = f"3. Net Gamma Exposure (GEX) Profile by Strike — {_esc_html(front_series)} (200 THB/pt)"
    c5_title_front = f"5. Open Interest Distribution (Call vs Put) &amp; Max Pain ({max_pain:.0f}) — {_esc_html(front_series)}"
    if has_next_panel:
        chart3_next_html = fig3_next.to_html(include_plotlyjs=False, full_html=False, config=plotly_config)
        chart5_next_html = fig5_next.to_html(include_plotlyjs=False, full_html=False, config=plotly_config)
        n_mp_val = next_series_metrics.get("max_pain")
        n_mp_str = f"{n_mp_val:.0f}" if n_mp_val is not None else "n/a"
        c3_title_both = f"3. Net Gamma Exposure (GEX) Profile by Strike — {_esc_html(front_series)} vs {_esc_html(next_series)} (200 THB/pt)"
        c3_title_next = f"3. Net Gamma Exposure (GEX) Profile by Strike — {_esc_html(next_series)} (200 THB/pt)"
        c5_title_both = f"5. Open Interest Distribution (Call vs Put) &amp; Max Pain — {_esc_html(front_series)} ({max_pain:.0f}) vs {_esc_html(next_series)} ({n_mp_str})"
        c5_title_next = f"5. Open Interest Distribution (Call vs Put) &amp; Max Pain ({n_mp_str}) — {_esc_html(next_series)}"
        f_sub = f"ปัจจุบัน: {_esc_html(front_series)}"
        n_sub = f"ถัดไป: {_esc_html(next_series)}"
        f_oi_sfx = f" · OI Share {_front_opt_share_pct:.1f}%" if _front_opt_share_pct is not None else ""
        n_oi_sfx = f" · OI Share {_next_opt_share_pct:.1f}%" if _next_opt_share_pct is not None else ""
        c3_body = (
            f'<div class="dual-series-grid" data-series-grid="3">'
            f'<div class="dual-series-col" data-series-panel="front">'
            f'<div class="series-subhead">{f_sub}</div>'
            f'<div class="chart-plot-wrap">{chart3_html}</div>'
            f'{_render_takeaways_box(3, c3_bullets, accent_color="#00E676")}</div>'
            f'<div class="dual-series-col" data-series-panel="next">'
            f'<div class="series-subhead series-subhead-next">{n_sub}</div>'
            f'<div class="chart-plot-wrap">{chart3_next_html}</div>'
            f'{_render_takeaways_box(3, c3_bullets_next, accent_color="#00E676")}</div>'
            f'</div>'
        )
        c5_body = (
            f'<div class="dual-series-grid" data-series-grid="5">'
            f'<div class="dual-series-col" data-series-panel="front">'
            f'<div class="series-subhead">{f_sub}{f_oi_sfx}</div>'
            f'<div class="chart-plot-wrap">{chart5_html}</div>'
            f'{_render_takeaways_box(5, c5_bullets, accent_color="#FFD600")}</div>'
            f'<div class="dual-series-col" data-series-panel="next">'
            f'<div class="series-subhead series-subhead-next">{n_sub}{n_oi_sfx}</div>'
            f'<div class="chart-plot-wrap">{chart5_next_html}</div>'
            f'{_render_takeaways_box(5, c5_bullets_next, accent_color="#FFD600")}</div>'
            f'</div>'
        )
        card3_html = f"""
        <section class="chart-card" id="chart-card-3">
            <h2 class="chart-title" id="chart-title-3" data-both="{_esc_html(c3_title_both)}" data-front="{_esc_html(c3_title_front)}" data-next="{_esc_html(c3_title_next)}">{c3_title_both}</h2>
            {_dte_row_both}
            {c3_body}
        </section>"""
        card5_html = f"""
        <section class="chart-card" id="chart-card-5">
            <h2 class="chart-title" id="chart-title-5" data-both="{_esc_html(c5_title_both)}" data-front="{_esc_html(c5_title_front)}" data-next="{_esc_html(c5_title_next)}">{c5_title_both}</h2>
            {_dte_row_both}
            {c5_body}
        </section>"""
    else:
        card3_html = f"""
        <section class="chart-card" id="chart-card-3">
            <h2 class="chart-title">{c3_title_front}</h2>
            {_dte_row_front}
            <div class="chart-plot-wrap">{chart3_html}</div>
            {_render_takeaways_box(3, c3_bullets, accent_color="#00E676")}
        </section>"""
        card5_html = f"""
        <section class="chart-card" id="chart-card-5">
            <h2 class="chart-title">{c5_title_front}</h2>
            {_dte_row_front}
            <div class="chart-plot-wrap">{chart5_html}</div>
            {_render_takeaways_box(5, c5_bullets, accent_color="#FFD600")}
        </section>"""

    def _std_card(num: int, title: str, plot_html: str, bullets: List[str], accent: str, dte_row: str = "") -> str:
        return f"""
        <section class="chart-card" id="chart-card-{num}">
            <h2 class="chart-title">{title}</h2>
            {dte_row}
            <div class="chart-plot-wrap">
                {plot_html}
            </div>
            {_render_takeaways_box(num, bullets, accent_color=accent)}
        </section>"""

    has_next_iv_curve = (_allow_next_series and next_series != front_series and not c_next.empty)
    c4_title = (
        f"4. Implied Volatility Smile &amp; Skew Curve — Front ({_esc_html(front_series)}) vs Next ({_esc_html(next_series)})"
        if has_next_iv_curve
        else f"4. Implied Volatility Smile &amp; Skew Curve — {_esc_html(front_series)}"
    )
    c4_dte_row = _dte_row_both if has_next_iv_curve else _dte_row_front

    cards_html = "\n".join([
        _std_card(1, f"1. Foreign Futures Flow &amp; Running Cost Basis vs S50 Price ({_esc_html(front_series)})", chart1_html, c1_bullets, "#00E5FF", _dte_row_front),
        _std_card(2, "2. Volatility Regime (ATM IV vs Valid Daily Realized Volatility)", chart2_html, c2_bullets, "#BA68C8", _dte_row_front),
        card3_html,
        _std_card(4, c4_title, chart4_html, c4_bullets, "#FF4081", c4_dte_row),
        card5_html,
    ])

    # Status badges (generated timestamp, stale warning, rollover/DTE, data quality)
    now_bkk_dt = datetime.datetime.now(BKK_TZ)
    gen_ts_txt = generated_at_bkk if generated_at_bkk else now_bkk_dt.strftime("%H:%M")
    badges_html_parts: List[str] = [
        f'<span class="badge badge-info">Generated {_esc_html(gen_ts_txt)} ICT</span>'
    ]
    is_stale_eod = False
    try:
        td_date = datetime.datetime.strptime(str(trade_date)[:10], "%Y-%m-%d").date()
        age_days = (now_bkk_dt.date() - td_date).days
        if age_days > 1:
            is_stale_eod = True
            badges_html_parts.append(
                f'<span class="badge badge-warn">⚠️ Stale EOD: {_esc_html(trade_date)} ({age_days}d old)</span>'
            )
    except (TypeError, ValueError):
        pass

    n_oi_pct = next_series_info.get("oi_pct") if next_series_info else None
    n_spread = next_series_info.get("spread") if next_series_info else None
    n_dte = next_series_info.get("dte") if next_series_info else None
    n_exp = next_series_info.get("expiry") if next_series_info else None
    ro_warn = False
    if front_dte is not None or (_allow_next_series and next_series_info is not None):
        ro_parts: List[str] = []
        if front_dte is not None:
            f_exp_sfx = f" ({front_expiry})" if front_expiry else ""
            ro_parts.append(f"{front_series} DTE ~{int(round(front_dte))}d{f_exp_sfx}")
            if front_dte <= 5:
                ro_warn = True
        if _allow_next_series and n_oi_pct is not None:
            ro_parts.append(f"{next_series} {n_oi_pct:.0f}% OI")
            if n_oi_pct >= 50:
                ro_warn = True
        if _allow_next_series and n_spread is not None:
            ro_parts.append(f"Spread {n_spread:+.1f}")
        if ro_parts:
            prefix = "⚠️ Rollover: " if ro_warn else "Rollover: "
            cls = "badge-warn" if ro_warn else "badge-info"
            badges_html_parts.append(f'<span class="badge {cls}">{_esc_html(prefix + " · ".join(ro_parts))}</span>')

    if (not has_next_panel) and _next_pending_note:
        badges_html_parts.append(f'<span class="badge badge-info">⏳ {_esc_html(_next_pending_note)}</span>')

    missing_dq: List[str] = []
    partial_dq: List[str] = []
    if vol_time_series:
        rv_valid_cnt = sum(1 for v in vol_time_series if _is_qualified_rv(v))
        if rv_valid_cnt == 0:
            missing_dq.append(f"RV 0/{len(vol_time_series)}")
        elif rv_valid_cnt < len(vol_time_series):
            partial_dq.append(f"RV {rv_valid_cnt}/{len(vol_time_series)}")
    if volume_profile is not None:
        vp_valid = volume_profile.get("valid_days", 0)
        vp_warm = volume_profile.get("warmup_days", vp_valid)
        if (
            volume_profile.get("poc") is None
            or volume_profile.get("vah") is None
            or volume_profile.get("val") is None
            or vp_valid < VOLUME_PROFILE_MIN_DAYS
        ):
            if vp_warm > vp_valid:
                missing_dq.append(f"VP {vp_valid}/{VOLUME_PROFILE_MIN_DAYS} วันครบแท่ง (แท่งบาง {vp_warm}d)")
            else:
                missing_dq.append(f"VP {vp_valid}/{VOLUME_PROFILE_MIN_DAYS} วันครบแท่ง")
    if late_session is not None:
        if (
            not late_session.get("has_data", True)
            or late_session.get("late_fut_delta") is None
            or late_session.get("late_basis_close") is None
            or late_session.get("late_basis_delta") is None
        ):
            missing_dq.append("ท้ายตลาด n/a")
    if has_next_panel:
        # Next series currently has no RV/VP/late-session series-specific feed
        partial_dq.append("Next RV/VP/ท้ายตลาด n/a")

    total_iv_dropped = iv_clipped_count + iv_illiquid_count
    if missing_dq:
        badges_html_parts.append(
            f'<span class="badge badge-warn">⚠️ ขาดข้อมูล: {_esc_html(" · ".join(missing_dq))}</span>'
        )
    elif is_stale_eod or ro_warn or partial_dq or total_iv_dropped > 0:
        notes: List[str] = []
        if is_stale_eod:
            notes.append("EOD เก่า")
        if ro_warn:
            notes.append("ช่วง Rollover")
        if total_iv_dropped > 0:
            notes.append(f"ตัด IV spike {total_iv_dropped} จุด")
        notes.extend(partial_dq)
        badges_html_parts.append(
            f'<span class="badge badge-warn">⚠️ EOD/Chain ครบ · {_esc_html(" / ".join(notes))}</span>'
        )
    elif volume_profile is not None or late_session is not None:
        badges_html_parts.append('<span class="badge badge-ok">✅ ข้อมูลครบ</span>')

    badges_html = f'<div class="status-badges">{"".join(badges_html_parts)}</div>'

    # 0. Executive Summary (Dark-terminal 4-col KPI strip + Action Playbook + slim DQ bar)
    _es_has_dual = has_next_panel
    _es_mode_cls = "exec-mode-dual" if _es_has_dual else "exec-mode-single"
    _es_mode_txt = (
        f"Dual-Series: {_esc_html(front_series)} + {_esc_html(next_series)}"
        if _es_has_dual
        else f"Single-Series: {_esc_html(front_series)}"
    )

    # KPI 1: Contract & 1-SD Range
    _es_range_txt = (
        f"1-SD <code>{lower_1sd:.1f}–{upper_1sd:.1f}</code> (±<code>{(upper_1sd - lower_1sd) / 2.0:.1f}</code>)"
        if (lower_1sd is not None and upper_1sd is not None and math.isfinite(float(lower_1sd)) and math.isfinite(float(upper_1sd)))
        else "1-SD <code>n/a</code>"
    )
    _es_dte_txt = f"DTE ~{int(round(front_dte))}d" if front_dte is not None else "DTE n/a"
    _es_k1_sub = _es_range_txt + f" · {_es_dte_txt}"
    if _es_has_dual:
        _n_px_es = float(next_ref) if next_ref is not None else float(
            next_series_info.get("settlement") if (next_series_info and next_series_info.get("settlement") is not None) else futures_ref
        )
        _n_spr_es = next_series_info.get("spread") if next_series_info else None
        _n_spr_txt = f" · Spread {_n_spr_es:+.1f}" if _n_spr_es is not None else ""
        _n_dte_es = f" · ~{int(round(_n_dte_top))}d" if _n_dte_top is not None else ""
        _es_k1_sub += f'<div class="exec-sub-next">{_esc_html(next_series)} <code>{_n_px_es:.1f}</code>{_n_dte_es}{_n_spr_txt}</div>'

    # KPI 2: Foreign Flow & Cost Basis
    _es_net_cls = "exec-pos" if latest_net >= 0 else "exec-neg"
    _es_cost_short = (
        f"ใกล้ต้นทุน ({cost_diff:+.1f} · Neutral)"
        if abs(cost_diff) < cost_basis_deadband
        else (f"เหนือต้นทุน ({cost_diff:+.1f} จุด)" if cost_diff > 0 else f"ต่ำกว่าต้นทุน ({cost_diff:+.1f} จุด)")
    )
    _es_k2_main = f'<span class="{_es_net_cls}">{latest_net:+,}</span> <span class="exec-muted">สัญญา</span>'
    _es_k2_sub = f"<strong>{_esc_html(foreign_regime)}</strong> · {_es_cost_short}"

    # KPI 3: Gamma Regime / Flip / OI Walls / Max Pain
    _es_has_flip = gamma_flip_cum is not None and math.isfinite(float(gamma_flip_cum))
    if _es_has_flip:
        _es_g_gap = futures_ref - float(gamma_flip_cum)
        _es_g_pos = _es_g_gap >= 0
        _es_g_cls = "exec-pos" if _es_g_pos else "exec-neg"
        _es_g_lbl = "Positive Gamma" if _es_g_pos else "Negative Gamma"
        _es_g_hint = "แกว่งในกรอบ" if _es_g_pos else "วิ่งตามเทรนด์"
        _es_k3_main = f'<span class="{_es_g_cls}">{_es_g_lbl}</span> <span class="exec-muted">({_es_g_hint})</span>'
        _es_k3_flip = f"จุดเปลี่ยนเกม <code>{float(gamma_flip_cum):.1f}</code>"
    else:
        _es_k3_main = '<span class="exec-muted">Gamma Flip n/a</span>'
        _es_k3_flip = "จุดเปลี่ยนเกม <code>n/a</code>"
    _es_opt_txt = _format_opt_wall_summary(call_wall, put_wall, max_pain)
    _es_k3_sub = f"{_es_k3_flip} · กำแพง OI <code>{_esc_html(_es_opt_txt)}</code>"
    if _es_has_dual:
        _n_gf_es = next_series_metrics.get("gamma_flip_val")
        _n_gf_txt = f"จุดเปลี่ยนเกม {float(_n_gf_es):.1f}" if (_n_gf_es is not None and math.isfinite(float(_n_gf_es))) else "จุดเปลี่ยนเกม n/a"
        _n_opt_es = _format_opt_wall_summary(
            next_series_metrics.get("call_wall"),
            next_series_metrics.get("put_wall"),
            next_series_metrics.get("max_pain"),
        )
        _es_k3_sub += f'<div class="exec-sub-next">{_esc_html(next_series)}: {_n_gf_txt} · {_esc_html(_n_opt_es)}</div>'

    # KPI 4: IV vs RV & Skew
    _es_iv_val = None
    _es_rv_val = None
    _es_rv_cov = ""
    if vol_time_series:
        _es_iv_pts = [float(v["atm_iv"]) * 100.0 for v in vol_time_series if v.get("atm_iv") is not None and math.isfinite(float(v["atm_iv"]))]
        _es_rv_pts = [float(v["rv_annualized"]) * 100.0 for v in vol_time_series if _is_qualified_rv(v)]
        _es_iv_val = _es_iv_pts[-1] if _es_iv_pts else None
        _es_rv_val = _es_rv_pts[-1] if _es_rv_pts else None
        _es_rv_cov = f"{len(_es_rv_pts)}/{len(vol_time_series)}d"
    _es_k4_main = (
        f"IV <code>{_es_iv_val:.1f}%</code> <span class=\"exec-muted\">vs แกว่งจริง "
        + (f"{_es_rv_val:.1f}% ({_es_rv_cov})</span>" if _es_rv_val is not None else f"n/a ({_es_rv_cov or '0d'})</span>")
        if _es_iv_val is not None
        else '<span class="exec-muted">IV / RV n/a</span>'
    )
    _es_sk_txt = "ยังไม่มีข้อมูลความเอียงราคา (Skew)"
    if not c_front.empty and not p_front.empty:
        _es_otm_p = p_front[p_front["strike"] < futures_ref]
        _es_otm_c = c_front[c_front["strike"] > futures_ref]
        _es_avg_p = float(_es_otm_p["iv"].mean() * 100.0) if not _es_otm_p.empty else float(p_front["iv"].mean() * 100.0)
        _es_avg_c = float(_es_otm_c["iv"].mean() * 100.0) if not _es_otm_c.empty else float(c_front["iv"].mean() * 100.0)
        _es_sk = _es_avg_p - _es_avg_c
        if _es_sk > 1.0:
            _es_sk_txt = f"ประกันขาลงแพงกว่า (Put แพง <code>+{abs(_es_sk):.2f}%</code>)"
        elif _es_sk < -1.0:
            _es_sk_txt = f"เก็งขาขึ้นแพงกว่า (Call แพง <code>+{abs(_es_sk):.2f}%</code>)"
        else:
            _es_sk_txt = f"ความเสี่ยงสองฝั่งสมดุล (Skew <code>{_es_sk:+.2f}%</code>)"
    _es_k4_sub = _es_sk_txt
    if _es_has_dual and not c_next.empty:
        _n_atm_row = c_next.iloc[(c_next["strike"] - n_term_ref).abs().argsort()[:1]].iloc[0]
        _es_k4_sub += f'<div class="exec-sub-next">{_esc_html(next_series)} ATM IV <code>{float(_n_atm_row["iv"]) * 100.0:.2f}%</code></div>'

    # Action Playbook Row (Long / Short + compact No-Trade / Stop-Reverse bar)
    def _build_es_playbook(
        ser_lbl: str,
        tac: Optional[dict],
        l1sd: Optional[float],
        u1sd: Optional[float],
        mp_v: Optional[float],
        gf_v: Optional[float],
        dte_v: Optional[int],
    ) -> Tuple[str, str, str]:
        if tac is None or not all(tac.get(k) is not None for k in ("sup_1", "sup_2", "res_1", "res_2")):
            return (
                '<div class="exec-leg exec-leg-long"><div class="exec-leg-title">🟢 LONG — ' + _esc_html(ser_lbl) + '</div><div class="exec-leg-body">n/a (ยังไม่มีระดับรับ/ต้าน)</div></div>',
                '<div class="exec-leg exec-leg-short"><div class="exec-leg-title">🔴 SHORT — ' + _esc_html(ser_lbl) + '</div><div class="exec-leg-body">n/a (ยังไม่มีระดับรับ/ต้าน)</div></div>',
                "<span>⛔ <strong>งดเทรด:</strong> n/a</span><span>🛑 <strong>เลิกสวน:</strong> n/a</span>",
            )
        s1, s2 = float(tac["sup_1"]), float(tac["sup_2"])
        r1, r2 = float(tac["res_1"]), float(tac["res_2"])
        _em_es = (float(u1sd) - float(l1sd)) / 2.0 if (l1sd is not None and u1sd is not None) else None
        lo_l, hi_l = _compute_entry_zone(l1sd if l1sd is not None else s1, s1, "long", _em_es)
        lo_s, hi_s = _compute_entry_zone(r1, u1sd if u1sd is not None else r1 + 3.0, "short", _em_es)
        sl_l = s2 if s2 < lo_l else lo_l - 3.0
        sl_s = max(hi_s + 3.0, r1 + 3.0)
        tp_l = [t for t in ([r1] + ([float(mp_v)] if (mp_v is not None and abs(float(mp_v) - r1) >= 1.0) else [])) if t > hi_l] or [hi_l + 5.0]
        tp_s = [t for t in ([s1] + ([lo_l] if abs(s1 - lo_l) >= 1.0 else [])) if t < lo_s] or [lo_s - 5.0]
        rr_l = " / ".join(_net_rr(t, hi_l, sl_l, side="long") for t in tp_l)
        rr_s = " / ".join(_net_rr(t, lo_s, sl_s, side="short") for t in tp_s)
        near_tag = ' <span class="exec-flag-warn">ใกล้หมดอายุ · ครึ่งไม้</span>' if (dte_v is not None and int(round(dte_v)) <= 5) else ""
        low_rr_l = ' <span class="exec-flag-warn">⚠️ RR ต่ำ</span>' if _has_low_rr("long", lo_l, hi_l, sl_l, tp_l) else ""
        low_rr_s = ' <span class="exec-flag-warn">⚠️ RR ต่ำ</span>' if _has_low_rr("short", lo_s, hi_s, sl_s, tp_s) else ""
        long_html = (
            f'<div class="exec-leg exec-leg-long">'
            f'<div class="exec-leg-title">🟢 LONG · {_esc_html(ser_lbl)}{near_tag}{low_rr_l}</div>'
            f'<div class="exec-leg-body">โซน <code>{lo_l:.1f}–{hi_l:.1f}</code> · SL <code>&lt;{sl_l:.0f}</code> · TP <code>{" / ".join(f"{t:.0f}" for t in tp_l)}</code> · RR <code>{rr_l}</code></div>'
            f'</div>'
        )
        short_html = (
            f'<div class="exec-leg exec-leg-short">'
            f'<div class="exec-leg-title">🔴 SHORT · {_esc_html(ser_lbl)}{near_tag}{low_rr_s}</div>'
            f'<div class="exec-leg-body">โซน <code>{lo_s:.1f}–{hi_s:.1f}</code> · SL <code>&gt;{sl_s:.0f}</code> · TP <code>{" / ".join(f"{t:.0f}" for t in tp_s)}</code> · RR <code>{rr_s}</code></div>'
            f'</div>'
        )
        gf_flip_txt = f"ปิด &lt;{float(gf_v):.1f}" if (gf_v is not None and math.isfinite(float(gf_v))) else "ยังไม่ทราบ GFlip"
        guard_html = (
            f'<span>⛔ <strong>งดเทรดถ้า:</strong> เปิดกระโดด &gt;{r1:.0f} หรือ &lt;{s1:.0f} (กรองก่อนเข้า)</span>'
            f'<span>🛑 <strong>เลิกสวนถ้า:</strong> หลุด {s2:.0f}–{r2:.0f} | {gf_flip_txt} (ผิดทาง/เปลี่ยนโหมด)</span>'
        )
        return long_html, short_html, guard_html

    _es_tac = tactical_levels
    if _es_tac is None and not res_df.empty and call_wall is not None and put_wall is not None:
        try:
            _es_tac = resolve_tactical_levels(res_df, futures_ref, call_wall, put_wall)
        except Exception:
            _es_tac = None

    _es_long_html, _es_short_html, _es_guard_html = _build_es_playbook(
        front_series, _es_tac, lower_1sd, upper_1sd, max_pain, gamma_flip_cum, front_dte
    )

    _es_next_play_html = ""
    if _es_has_dual and next_series_metrics.get("tactical_levels"):
        _nl, _ns, _ = _build_es_playbook(
            next_series,
            next_series_metrics.get("tactical_levels"),
            next_series_metrics.get("lower_1sd"),
            next_series_metrics.get("upper_1sd"),
            next_series_metrics.get("max_pain"),
            next_series_metrics.get("gamma_flip_val"),
            _n_dte_top,
        )
        _es_next_play_html = f'<div class="exec-playbook-row exec-playbook-next">{_nl}{_ns}</div>'

    # Slim bottom data-quality bar — deduplicate warnings already shown in the top badge bar
    _es_warns: List[str] = []
    _top_has_iv_drop = (not missing_dq) and total_iv_dropped > 0
    if missing_dq:
        _es_warns.append("ข้อมูลบางส่วนยังไม่ครบ (ดูป้ายแจ้งเตือนด้านบน) · ควรใช้ความระมัดระวัง")
    if total_iv_dropped > 0 and not _top_has_iv_drop:
        _es_warns.append(f"ตัด IV สภาพคล่องต่ำ {total_iv_dropped} จุด")
    _es_dq_html = (
        f'<div class="exec-dq-bar">⚠️ <strong>หมายเหตุข้อมูล:</strong> {" | ".join(_es_warns)}</div>'
        if _es_warns
        else ""
    )

    # Collect offline validation archive reports (zero Turso queries)
    _archive_reports: List[dict] = []
    if validation_reports:
        for _r in validation_reports:
            if isinstance(_r, dict) and isinstance(_r.get("results"), dict):
                _archive_reports.append(_r)
    if isinstance(validation_report, dict) and isinstance(validation_report.get("results"), dict):
        if validation_report not in _archive_reports:
            _archive_reports.append(validation_report)
    _archive_reports.sort(key=_validation_report_sort_key, reverse=True)

    # Optional offline End-of-Series Validation note (plain-Thai takeaway; raw details live in Section 6)
    _es_val_html = ""
    _es_primary_vr = validation_report
    if _es_primary_vr is None and _archive_reports:
        # Prefer latest live (non-fixture) report for Executive Summary note
        _live_reps = [_r for _r in _archive_reports if not _is_fixture_report(_r)]
        _es_primary_vr = _live_reps[0] if _live_reps else None
    if isinstance(_es_primary_vr, dict) and isinstance(_es_primary_vr.get("results"), dict):
        _vr = _es_primary_vr["results"]
        _vr_ser = _esc_html(_es_primary_vr.get("series") or "ALL")
        _vr_n = int(_vr.get("n_sessions") or 0)
        if _is_fixture_report(_es_primary_vr):
            _vr_takeaway = (
                f"ชุดข้อมูลทดสอบ ({_vr_n} วัน) — ใช้ตรวจระบบเท่านั้น ไม่ใช่ผลสถิติตลาดจริง"
            )
        elif _vr_n < 40:
            _vr_takeaway = (
                f"ใช้อ้างอิงคร่าวๆ เท่านั้น · ข้อมูลยังน้อย ({_vr_n} วัน &lt; 40 วัน) "
                f"อย่าเพิ่งเชื่อแนวระดับอัตโนมัติเป็นกำแพงแข็ง (ดูสรุปในข้อ 6 ด้านล่าง)"
            )
        else:
            _vr_takeaway = (
                f"เก็บไว้เป็นบริบทอ้างอิงเท่านั้น ({_vr_n} วัน) — "
                f"พฤติกรรมอดีตไม่การันตีผลลัพธ์ในซีรีส์ปัจจุบัน (ดูสรุปในข้อ 6 ด้านล่าง)"
            )
        _es_val_html = (
            f'<div class="exec-val-note">📊 <strong>ข้อมูลย้อนหลังซีรีส์ {_vr_ser}:</strong> '
            f'{_vr_takeaway}</div>'
        )

    # 6. Collapsible Series Validation Archive (strictly after Chart 5, collapsed by default)
    validation_archive_html = ""
    if _archive_reports:
        _arch_rows: List[str] = []
        _has_any_fixture = False
        for _rep in _archive_reports:
            _res = _rep.get("results") or {}
            _ser = _esc_html(_rep.get("series") or "ALL")
            _n_raw = _res.get("front_month_sessions")
            if _n_raw is None:
                _n_raw = _rep.get("front_month_sessions")
            if _n_raw is None:
                _n_raw = _res.get("n_sessions")
            _n = int(_n_raw or 0)
            _n_total_raw = _res.get("total_db_sessions")
            if _n_total_raw is None:
                _n_total_raw = _rep.get("total_db_sessions")
            _n_total = int(_n_total_raw) if _n_total_raw is not None else None
            _window_mode = str(_rep.get("window_mode") or _res.get("window_mode") or "front_month").strip().lower()
            _dr = _res.get("date_range") or []
            _dr_txt = f"{_esc_html(_dr[0])} → {_esc_html(_dr[1])}" if len(_dr) >= 2 else "n/a"
            _roll_d = _res.get("rollover_sessions")
            if _roll_d is None:
                _roll_d = _rep.get("rollover_sessions")
            if _roll_d is None:
                _roll_d = (_res.get("rollover_split") or {}).get("rollover")
            _roll_txt = f"{int(_roll_d)} วัน" if _roll_d is not None else "n/a"
            _days_sub_parts: List[str] = []
            if _window_mode == "front_month":
                _days_sub_parts.append("เฉพาะช่วงซีรีส์หลัก")
            if _roll_d is not None and int(_roll_d) > 0:
                _days_sub_parts.append(f"รวมวันเปลี่ยนซีรีส์ {int(_roll_d)} วัน")
            if _n_total is not None and _n_total > _n:
                _days_sub_parts.append(f"จาก DB {_n_total} วัน")
            _days_sub_html = (
                f'<div class="archive-row-hint">{" · ".join(_esc_html(p) for p in _days_sub_parts)}</div>'
                if _days_sub_parts
                else ""
            )
            _gf_mp = (_res.get("correlations") or {}).get("gamma_flip vs max_pain") or {}
            _gf_mp_r_val = _gf_mp.get("pearson_r")
            _gf_mp_r = f"{float(_gf_mp_r_val):+.3f}" if _gf_mp_r_val is not None else "n/a"
            _gf_eff = (_res.get("effectiveness") or {}).get("gamma_flip") or {}
            _gf_rev_val = _gf_eff.get("reversal_rate_pct")
            _gf_brk_val = _gf_eff.get("breakout_rate_pct")
            _gf_rev = f"{_gf_rev_val}%" if _gf_rev_val is not None else "n/a"
            _gf_brk = f"{_gf_brk_val}%" if _gf_brk_val is not None else "n/a"
            _gf_t = int(_gf_eff.get("touched") or 0)
            _is_fix = _is_fixture_report(_rep)
            if _is_fix:
                _has_any_fixture = True
                _badge = '<span class="arch-badge arch-badge-fix">ข้อมูลจำลอง (ทดสอบ)</span>'
                _row_hint = "ข้อมูลจำลองสำหรับทดสอบระบบ ไม่ใช้ตัดสินใจเทรด"
            else:
                if _n < 40:
                    _badge = '<span class="arch-badge arch-badge-warn">ข้อมูลน้อย / ระวัง</span>'
                else:
                    _badge = '<span class="arch-badge arch-badge-ok">ข้อมูลจริง · ≥40 วัน</span>'
                if _gf_t == 0 or _gf_rev_val is None or _gf_brk_val is None:
                    _row_hint = "ยังไม่เคยแตะจุดเปลี่ยนเกมในซีรีส์นี้"
                else:
                    _diff_rb = float(_gf_rev_val) - float(_gf_brk_val)
                    if abs(_diff_rb) <= 15.0:
                        _tend = "เด้ง/ทะลุพอๆ กัน (เหมือนโยนเหรียญ)"
                    elif _diff_rb > 0:
                        _tend = "แตะแล้วเอนเอียงไปทางเด้ง"
                    else:
                        _tend = "แตะแล้วเอนเอียงไปทางทะลุ"
                    if _gf_t < 15:
                        _row_hint = f"{_tend} · แตะน้อยเกินจะเชื่อเป็นกำแพงแข็ง"
                    else:
                        _row_hint = _tend
            _eff_map = _res.get("effectiveness") or {}

            def _fmt_eff_item(eff_key: str, lbl: str) -> str:
                _e = _eff_map.get(eff_key) or {}
                _t_raw = _e.get("touched")
                _t_s = f"{int(_t_raw)}" if _t_raw is not None else "n/a"
                _rv_raw = _e.get("reversal_rate_pct")
                _bk_raw = _e.get("breakout_rate_pct")
                _rv_s = f"{_rv_raw}%" if _rv_raw is not None else "n/a"
                _bk_s = f"{_bk_raw}%" if _bk_raw is not None else "n/a"
                return f"<li><strong>{_esc_html(lbl)}:</strong> เด้ง {_esc_html(_rv_s)} / ทะลุ {_esc_html(_bk_s)} (แตะ {_esc_html(_t_s)})</li>"

            _db_sess_txt = f"{_n_total} วัน" if _n_total is not None else "n/a"
            _stat_html = (
                f"<li><strong>ช่วงซีรีส์หลัก / DB รวม:</strong> {_n} วัน / {_esc_html(_db_sess_txt)}</li>"
                f"<li><strong>วันเปลี่ยนซีรีส์:</strong> {_esc_html(_roll_txt)}</li>"
                f"<li><strong>r (จุดเปลี่ยนเกม ↔ จุดดึงราคา):</strong> <code>{_esc_html(_gf_mp_r)}</code></li>"
                f"{_fmt_eff_item('gamma_flip', 'GF (จุดเปลี่ยนเกม)')}"
                f"{_fmt_eff_item('call_wall', 'CW (กำแพง Call)')}"
                f"{_fmt_eff_item('put_wall', 'PW (กำแพง Put)')}"
                f"{_fmt_eff_item('max_pain', 'MP (จุดดึงราคา)')}"
            )

            if _is_fix:
                _n_check = "เป็นชุดข้อมูลจำลองสำหรับทดสอบระบบ ไม่ใช้ประเมินตลาดจริง"
                _t_check = "ตัวเลขจำนวนครั้งที่แตะเป็นข้อมูลสังเคราะห์"
                _trader_html = (
                    "<li>ห้ามใช้ตัวเลขชุดนี้วางแผนเทรดจริง</li>"
                    "<li>ใช้ตรวจโครงสร้างการแสดงผลของหน้า Dashboard เท่านั้น</li>"
                )
            else:
                if _n < 40:
                    _n_check = f"จำนวนวันน้อย ({_n} &lt; 40 วัน) — ค่าสถิติยังแกว่งได้ง่าย"
                else:
                    _n_check = f"จำนวนวันผ่านเกณฑ์เบื้องต้น ({_n} ≥ 40 วัน) — พอใช้ดูภาพรวมได้"
                if _gf_t < 15:
                    _t_check = f"จำนวนครั้งที่แตะจุดเปลี่ยนเกมน้อย (t={_gf_t} &lt; 15) — ไวต่อความผันผวนเพียง 1–2 วัน"
                else:
                    _t_check = f"จำนวนครั้งที่แตะจุดเปลี่ยนเกม (t={_gf_t} ≥ 15) — มีตัวอย่างพอใช้ดูแนวโน้ม"

                if _n < 40 or _gf_t < 15:
                    _trader_html = (
                        "<li>ใช้เป็นโซนเฝ้าดูประกอบเท่านั้น — อย่ายึดเป็นกำแพงแข็งอัตโนมัติ</li>"
                        "<li>รอเก็บตัวอย่างเพิ่มให้ครบอย่างน้อย 40 วันและมีจำนวนครั้งแตะมากขึ้นก่อนปรับกฎเทรด</li>"
                    )
                elif _gf_rev_val is not None and _gf_brk_val is not None and abs(float(_gf_rev_val) - float(_gf_brk_val)) <= 15.0:
                    _trader_html = (
                        "<li>เด้ง/ทะลุพอๆ กัน — เน้นดูสัญญาณยืนยันราคามากกว่าดักสวนทันที</li>"
                        "<li>คุมจุดตัดขาดทุน (SL) และขนาดไม้ตามความเสี่ยงจริงของวันนั้น</li>"
                    )
                elif _gf_rev_val is not None and _gf_brk_val is not None and float(_gf_rev_val) > float(_gf_brk_val):
                    _trader_html = (
                        "<li>สถิติอดีตเอนเอียงไปทางเด้งที่จุดเปลี่ยนเกม ใช้เป็นโซนเฝ้าดูได้</li>"
                        "<li>ยังต้องคุม SL เสมอเพราะพฤติกรรมอดีตไม่การันตีซีรีส์ถัดไป</li>"
                    )
                else:
                    _trader_html = (
                        "<li>สถิติอดีตเอนเอียงไปทางทะลุที่จุดเปลี่ยนเกม ระวังการดักสวน</li>"
                        "<li>ติดตามแรงส่งตามเทรนด์เมื่อราคาหลุดกรอบพร้อมวอลุ่ม</li>"
                    )

            if _roll_d is not None and int(_roll_d) > 0:
                _roll_check = f"รวมวันเปลี่ยนซีรีส์ {int(_roll_d)} วัน ช่วงใกล้วันหมดอายุราคาอาจแกว่งแรงกว่าปกติ"
            elif _roll_d is not None:
                _roll_check = "ไม่มีวันเปลี่ยนซีรีส์ในช่วงข้อมูลนี้"
            else:
                _roll_check = "ไม่มีข้อมูลแยกวันเปลี่ยนซีรีส์ (n/a)"

            _analysis_html = (
                f"<li>{_n_check}</li>"
                f"<li>{_t_check}</li>"
                f"<li>{_esc_html(_roll_check)}</li>"
            )

            _arch_rows.append(
                f"<tr>"
                f"<td><strong>{_ser}</strong></td>"
                f"<td>{_n}{_days_sub_html}</td>"
                f"<td>{_dr_txt}</td>"
                f"<td>{_roll_txt}</td>"
                f"<td><code>{_gf_mp_r}</code></td>"
                f"<td>{_gf_rev} / {_gf_brk} <span class=\"exec-muted\">(แตะ {_gf_t} ครั้ง)</span>"
                f"<div class=\"archive-row-hint\">{_esc_html(_row_hint)}</div></td>"
                f"<td>{_badge}</td>"
                f"</tr>"
                f'<tr class="archive-detail-row">'
                f'<td colspan="7">'
                f'<details class="archive-series-detail">'
                f'<summary class="archive-series-detail-summary">ดูสรุปสถิติและการตีความ · {_ser}</summary>'
                f'<div class="archive-series-detail-grid">'
                f'<div class="archive-detail-box"><div class="archive-detail-title">สถิติ</div><ul>{_stat_html}</ul></div>'
                f'<div class="archive-detail-box"><div class="archive-detail-title">วิเคราะห์เชิงสถิติ</div><ul>{_analysis_html}</ul></div>'
                f'<div class="archive-detail-box"><div class="archive-detail-title">มุมเทรดเดอร์</div><ul>{_trader_html}</ul></div>'
                f'</div>'
                f'</details>'
                f'</td>'
                f'</tr>'
            )
        _latest_rep = _archive_reports[0]
        _latest_ser = _esc_html(_latest_rep.get("series") or "ALL")
        _latest_tag = " [ทดสอบ]" if _is_fixture_report(_latest_rep) else ""
        _fix_warn_txt = (
            " · <strong>พบข้อมูลทดสอบ (Fixture)</strong> ใช้ตรวจระบบเท่านั้น ไม่ใช่ผลสถิติตลาดจริง"
            if _has_any_fixture
            else ""
        )
        validation_archive_html = f"""
        <section class="archive-card" id="validation-archive-card">
            <details class="archive-details" id="validation-archive">
                <summary class="archive-summary">
                    <span>6. Series Validation Archive (สรุปย้อนหลังรายซีรีส์)</span>
                    <span class="archive-summary-meta">{len(_archive_reports)} ซีรีส์ · ล่าสุด: {_latest_ser}{_latest_tag}</span>
                </summary>
                <div class="archive-body">
                    <div class="archive-table-wrap">
                        <table class="archive-table">
                            <thead>
                                <tr>
                                    <th>ซีรีส์</th>
                                    <th>จำนวนวัน</th>
                                    <th>ช่วงวันที่</th>
                                    <th>วันเปลี่ยนซีรีส์</th>
                                    <th>จุดเปลี่ยนเกม vs จุดดึงราคา</th>
                                    <th>แตะแล้วเด้ง / ทะลุ</th>
                                    <th>ความน่าเชื่อถือ</th>
                                </tr>
                            </thead>
                            <tbody>
                                {"".join(_arch_rows)}
                            </tbody>
                        </table>
                    </div>
                    <p class="archive-note">
                        <strong>วิธีอ่านง่ายๆ:</strong> ข้อมูลด้านบนเป็นสรุปย้อนหลังของซีรีส์ที่ปิดไปแล้วเพื่อเช็กว่าจุดเปลี่ยนเกมและจุดดึงราคาทำงานสอดคล้องกันแค่ไหน
                        ไม่ใช่การรับประกันว่าซีรีส์ปัจจุบันจะเกิดผลเหมือนเดิม หาก <em>จำนวนวัน &lt; 40</em> หรือแตะระดับน้อยครั้ง ควรใช้เป็นข้อมูลประกอบเท่านั้น{_fix_warn_txt}
                    </p>
                    <details class="archive-glossary" id="archive-glossary">
                        <summary class="archive-glossary-summary">ดูคำอธิบายคอลัมน์ในตาราง</summary>
                        <ul class="archive-glossary-list">
                            <li><strong>จำนวนวัน (<code>n</code>):</strong> จำนวนวันทำการช่วงที่ซีรีส์นั้นเป็นสัญญาหลักที่มีสภาพคล่องสูงสุด (Front-month only — ตัดช่วงก่อนหน้านั้นตอนยังเป็นซีรีส์ถัดไปออกเพื่อไม่ให้ตัวเลขเพี้ยน) โดยระบุไว้ด้วยว่ารวมวันเปลี่ยนซีรีส์กี่วัน ถ้าน้อยกว่า 40 วันถือว่าข้อมูลยังน้อย ควรระวัง</li>
                            <li><strong>วันเปลี่ยนซีรีส์:</strong> จำนวนวันใกล้วันหมดอายุที่นักลงทุนย้ายสัญญาจากซีรีส์เก่าไปซีรีส์ใหม่ ทำให้ราคาและปริมาณซื้อขายอาจผันผวนกว่าปกติ</li>
                            <li><strong>จุดเปลี่ยนเกม vs จุดดึงราคา (<code>r</code>):</strong> ดูความสอดคล้องของระดับ <em>จุดเปลี่ยนเกม (Gamma Flip)</em> กับ <em>จุดดึงราคา (Max Pain)</em> ว่าขยับไปทางเดียวกันแค่ไหน (ใกล้ +1 ขยับตามกันมาก, ใกล้ 0 แทบไม่เกี่ยวกัน, ใกล้ -1 สวนทางกัน)</li>
                            <li><strong>แตะแล้วเด้ง / ทะลุ (<code>t</code>):</strong> สัดส่วนวันที่ราคาแตะระดับจุดเปลี่ยนเกมจริงแล้วเด้งกลับเทียบกับทะลุผ่าน พร้อมจำนวนครั้งที่แตะจริง (<code>t</code>) ถ้าแตะน้อยกว่า 15 ครั้งถือว่าตัวอย่างน้อยเกินจะเชื่อเป็นกำแพงแข็ง</li>
                            <li><strong>ความน่าเชื่อถือ:</strong> ป้ายสรุปเร็วจากจำนวนวันและแหล่งข้อมูล — <em>ข้อมูลจริง · ≥40 วัน</em> ใช้ประกอบภาพใหญ่ได้ดีขึ้น, <em>ข้อมูลน้อย / ระวัง</em> (&lt;40 วัน) ดูคร่าวๆ เท่านั้น, <em>ข้อมูลจำลอง (ทดสอบ)</em> ไม่ใช้ตัดสินใจเทรด</li>
                        </ul>
                    </details>
                </div>
            </details>
        </section>"""

    exec_summary_html = f"""
        <section class="exec-summary-card" id="exec-summary-card">
            <div class="exec-head">
                <h2 class="exec-title">0. Executive Summary</h2>
                <span class="exec-mode-pill {_es_mode_cls}">{_es_mode_txt}</span>
            </div>
            <div class="exec-kpi-strip">
                <div class="exec-kpi">
                    <div class="exec-label">สัญญาหลัก &amp; กรอบ 1-SD</div>
                    <div class="exec-kpi-main">{_esc_html(front_series)} <code>{futures_ref:.1f}</code></div>
                    <div class="exec-kpi-sub">{_es_k1_sub}</div>
                </div>
                <div class="exec-kpi">
                    <div class="exec-label">กระแสเงินต่างชาติ</div>
                    <div class="exec-kpi-main">{_es_k2_main}</div>
                    <div class="exec-kpi-sub">{_es_k2_sub}</div>
                </div>
                <div class="exec-kpi">
                    <div class="exec-label">โครงสร้าง Gamma &amp; OI</div>
                    <div class="exec-kpi-main">{_es_k3_main}</div>
                    <div class="exec-kpi-sub">{_es_k3_sub}</div>
                </div>
                <div class="exec-kpi">
                    <div class="exec-label">ความผันผวน &amp; Skew</div>
                    <div class="exec-kpi-main">{_es_k4_main}</div>
                    <div class="exec-kpi-sub">{_es_k4_sub}</div>
                </div>
            </div>
            <div class="exec-playbook-row">
                {_es_long_html}
                {_es_short_html}
            </div>
            {_es_next_play_html}
            <div class="exec-guard-bar">{_es_guard_html}</div>
            {_es_dq_html}
            {_es_val_html}
        </section>"""

    if has_next_panel:
        n_px = float(next_ref) if next_ref is not None else float(
            next_series_info.get("settlement") if (next_series_info and next_series_info.get("settlement") is not None) else futures_ref
        )
        n_dte_txt = f" · DTE ~{int(round(n_dte))}d" if n_dte is not None else ""
        n_exp_txt = f" ({_esc_html(n_exp)})" if n_exp else ""
        f_dte_txt = f" · DTE ~{int(round(front_dte))}d" if front_dte is not None else ""
        f_exp_txt = f" ({_esc_html(front_expiry)})" if front_expiry else ""
        meta_html = (
            f'As of EOD <strong>{_esc_html(trade_date)}</strong> | '
            f'<span data-series-meta="front">Ref (<strong>{_esc_html(front_series)}</strong>): <strong>{futures_ref:.1f}</strong>{f_dte_txt}{f_exp_txt}</span>'
            f'<span data-series-meta="sep"> | </span>'
            f'<span data-series-meta="next">Ref (<strong>{_esc_html(next_series)}</strong>): <strong>{n_px:.1f}</strong>{n_dte_txt}{n_exp_txt}</span> | '
            f'Flow Regime: <strong>{_esc_html(foreign_regime)}</strong>'
        )
        toggle_html = (
            f'<div class="series-toggle" role="tablist" aria-label="Series selector">'
            f'<button type="button" class="series-btn active" data-series="both" onclick="switchSeries(\'both\')">เทียบคู่ (Side-by-Side)</button>'
            f'<button type="button" class="series-btn" data-series="front" onclick="switchSeries(\'front\')">ปัจจุบัน: {_esc_html(front_series)}</button>'
            f'<button type="button" class="series-btn" data-series="next" onclick="switchSeries(\'next\')">ถัดไป: {_esc_html(next_series)}</button>'
            f'</div>'
        )
        toggle_script = """
    <script>
        function resizeVisiblePlots() {
            if (!(window.Plotly && window.Plotly.Plots)) return;
            document.querySelectorAll('.js-plotly-plot').forEach(function (plot) {
                if (plot.offsetParent !== null) {
                    try { window.Plotly.Plots.resize(plot); } catch (e) {}
                }
            });
        }
        function switchSeries(mode) {
            document.querySelectorAll('.series-btn').forEach(function (btn) {
                btn.classList.toggle('active', btn.getAttribute('data-series') === mode);
            });
            document.querySelectorAll('[data-series-grid]').forEach(function (grid) {
                grid.classList.toggle('single-col', mode !== 'both');
            });
            document.querySelectorAll('[data-series-panel]').forEach(function (el) {
                var show = (mode === 'both') || (el.getAttribute('data-series-panel') === mode);
                el.classList.toggle('series-hidden', !show);
            });
            document.querySelectorAll('[data-series-meta]').forEach(function (el) {
                var kind = el.getAttribute('data-series-meta');
                var show = (mode === 'both') || (kind === mode);
                el.classList.toggle('series-hidden', !show);
            });
            ['chart-title-3', 'chart-title-5'].forEach(function (id) {
                var h = document.getElementById(id);
                if (h) {
                    h.textContent = h.getAttribute('data-' + mode) || h.textContent;
                }
            });
            setTimeout(resizeVisiblePlots, 20);
        }
        window.addEventListener('resize', resizeVisiblePlots);
    </script>"""
    else:
        meta_html = (
            f'As of EOD <strong>{_esc_html(trade_date)}</strong> | '
            f'Ref Futures (<strong>{_esc_html(front_series)}</strong>): <strong>{futures_ref:.1f}</strong> | '
            f'Flow Regime: <strong>{_esc_html(foreign_regime)}</strong>'
        )
        toggle_html = ""
        toggle_script = ""

    final_html = f"""<!DOCTYPE html>
<html lang="th">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate" />
    <meta http-equiv="Pragma" content="no-cache" />
    <meta http-equiv="Expires" content="0" />
    <title>SET50 Pre-Market Quant Radar | {_esc_html(trade_date)}</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{
            margin: 0;
            padding: 20px 16px 40px;
            background-color: #0D131F;
            color: #E2E8F0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans Thai", sans-serif;
            line-height: 1.55;
        }}
        .dashboard-container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        .dashboard-header {{
            background: linear-gradient(135deg, #162030 0%, #1B283C 100%);
            border: 1px solid #26354A;
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 24px;
        }}
        .dashboard-header h1 {{
            margin: 0 0 6px;
            font-size: 1.25rem;
            color: #FFFFFF;
            letter-spacing: 0.2px;
        }}
        .dashboard-meta {{
            font-size: 0.9rem;
            color: #94A3B8;
        }}
        .dashboard-meta strong {{
            color: #00E5FF;
        }}
        .status-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 10px;
        }}
        .badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid #334155;
        }}
        .badge-info {{
            background-color: #0F2744;
            color: #93C5FD;
            border-color: #1D4ED8;
        }}
        .badge-warn {{
            background-color: #3A250A;
            color: #FCD34D;
            border-color: #B45309;
        }}
        .badge-ok {{
            background-color: #0B2E22;
            color: #6EE7B7;
            border-color: #059669;
        }}
        .chart-dte-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin: -4px 0 10px;
        }}
        .dte-chip {{
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background-color: #0F2744;
            color: #93C5FD;
            border: 1px solid #1E3A8A;
        }}
        .dte-chip-next {{
            background-color: #21183A;
            color: #D8B4FE;
            border-color: #6D28D9;
        }}
        .dte-chip-warn {{
            background-color: #3A250A;
            color: #FCD34D;
            border-color: #B45309;
        }}
        .series-toggle {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 12px;
        }}
        .series-btn {{
            background-color: #0F172A;
            color: #CBD5E1;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 6px 14px;
            font-size: 0.85rem;
            font-weight: 600;
            cursor: pointer;
        }}
        .series-btn.active {{
            background-color: #00E5FF;
            color: #0D131F;
            border-color: #00E5FF;
        }}
        .series-hidden {{
            display: none !important;
        }}
        .dual-series-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 16px;
            align-items: start;
        }}
        .dual-series-grid.single-col {{
            grid-template-columns: minmax(0, 1fr);
        }}
        .dual-series-col {{
            min-width: 0;
        }}
        .series-subhead {{
            font-size: 0.9rem;
            font-weight: 700;
            color: #00E5FF;
            margin: 0 0 8px;
            padding: 4px 10px;
            background-color: #0F172A;
            border-left: 3px solid #00E5FF;
            border-radius: 4px;
        }}
        .series-subhead-next {{
            color: #FCD34D;
            border-left-color: #FCD34D;
        }}
        @media (max-width: 960px) {{
            .dual-series-grid {{
                grid-template-columns: minmax(0, 1fr);
            }}
        }}
        .exec-summary-card {{
            background: linear-gradient(135deg, #131D2D 0%, #172438 100%);
            border: 1px solid #2A3F5B;
            border-top: 3px solid #00E5FF;
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 24px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
        }}
        .exec-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 12px;
        }}
        .exec-title {{
            margin: 0;
            font-size: 1.05rem;
            font-weight: 700;
            color: #00E5FF;
        }}
        .exec-mode-pill {{
            font-size: 0.74rem;
            font-weight: 700;
            padding: 2px 10px;
            border-radius: 999px;
            border: 1px solid #334155;
        }}
        .exec-mode-single {{
            background-color: #0F2744;
            color: #93C5FD;
            border-color: #1D4ED8;
        }}
        .exec-mode-dual {{
            background-color: #21183A;
            color: #D8B4FE;
            border-color: #7C3AED;
        }}
        .exec-kpi-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 10px;
        }}
        @media (max-width: 1024px) {{
            .exec-kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        }}
        @media (max-width: 600px) {{
            .exec-kpi-strip {{ grid-template-columns: minmax(0, 1fr); }}
        }}
        .exec-kpi {{
            background-color: #0E1724;
            border: 1px solid #223247;
            border-radius: 8px;
            padding: 10px 12px;
        }}
        .exec-label {{
            font-size: 0.72rem;
            font-weight: 700;
            color: #94A3B8;
            margin-bottom: 4px;
            text-transform: uppercase;
            letter-spacing: 0.3px;
        }}
        .exec-kpi-main {{
            font-size: 0.98rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 3px;
        }}
        .exec-kpi-sub {{
            font-size: 0.79rem;
            color: #CBD5E1;
            line-height: 1.4;
        }}
        .exec-sub-next {{
            margin-top: 4px;
            padding-top: 4px;
            border-top: 1px dashed #24364E;
            color: #D8B4FE;
            font-size: 0.75rem;
        }}
        .exec-pos {{ color: #34D399; }}
        .exec-neg {{ color: #FB7185; }}
        .exec-muted {{ color: #94A3B8; font-weight: 500; font-size: 0.84rem; }}
        .exec-playbook-row {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 8px;
        }}
        .exec-playbook-next {{
            opacity: 0.92;
        }}
        @media (max-width: 720px) {{
            .exec-playbook-row {{ grid-template-columns: minmax(0, 1fr); }}
        }}
        .exec-leg {{
            background-color: #0F1A29;
            border: 1px solid #23354C;
            border-radius: 8px;
            padding: 9px 12px;
        }}
        .exec-leg-long {{ border-left: 3px solid #10B981; }}
        .exec-leg-short {{ border-left: 3px solid #EF4444; }}
        .exec-leg-title {{
            font-size: 0.8rem;
            font-weight: 700;
            color: #F1F5F9;
            margin-bottom: 3px;
        }}
        .exec-leg-body {{
            font-size: 0.82rem;
            color: #CBD5E1;
        }}
        .exec-flag-warn {{
            font-size: 0.71rem;
            color: #FCD34D;
            background-color: #3A250A;
            border: 1px solid #B45309;
            border-radius: 999px;
            padding: 1px 6px;
            margin-left: 4px;
            font-weight: 600;
        }}
        .exec-guard-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px 20px;
            background-color: #0D1623;
            border: 1px solid #223247;
            border-radius: 7px;
            padding: 7px 12px;
            font-size: 0.79rem;
            color: #CBD5E1;
        }}
        .exec-dq-bar {{
            margin-top: 8px;
            background-color: rgba(58, 37, 10, 0.55);
            border: 1px solid #B45309;
            border-radius: 7px;
            padding: 6px 12px;
            font-size: 0.77rem;
            color: #FDE68A;
        }}
        .exec-val-note {{
            margin-top: 8px;
            background-color: #102033;
            border: 1px solid #1E3A5F;
            border-radius: 7px;
            padding: 6px 12px;
            font-size: 0.77rem;
            color: #BAE6FD;
        }}
        .exec-summary-card code {{
            background-color: #1B283C;
            color: #7DD3FC;
            padding: 1px 5px;
            border-radius: 4px;
            font-size: 0.8rem;
        }}
        .archive-card {{
            background-color: #131D2D;
            border: 1px solid #26354A;
            border-radius: 12px;
            margin-top: 8px;
            margin-bottom: 24px;
            overflow: hidden;
        }}
        .archive-details {{
            width: 100%;
        }}
        .archive-summary {{
            list-style: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            padding: 13px 18px;
            font-size: 0.96rem;
            font-weight: 700;
            color: #CBD5E1;
            background-color: #162235;
        }}
        .archive-summary::-webkit-details-marker {{ display: none; }}
        .archive-summary::before {{
            content: "▸ ";
            color: #00E5FF;
            margin-right: 4px;
        }}
        .archive-details[open] .archive-summary::before {{
            content: "▾ ";
        }}
        .archive-summary-meta {{
            font-size: 0.78rem;
            font-weight: 600;
            color: #93C5FD;
        }}
        .archive-body {{
            padding: 14px 18px 16px;
            border-top: 1px solid #243349;
        }}
        .archive-table-wrap {{
            overflow-x: auto;
        }}
        .archive-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.82rem;
            color: #E2E8F0;
        }}
        .archive-table th, .archive-table td {{
            padding: 8px 10px;
            text-align: left;
            border-bottom: 1px solid #223247;
            white-space: nowrap;
        }}
        .archive-table th {{
            color: #94A3B8;
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.3px;
            background-color: #0F1724;
        }}
        .archive-table code {{
            background-color: #1B283C;
            color: #7DD3FC;
            padding: 1px 5px;
            border-radius: 4px;
        }}
        .arch-badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            border: 1px solid #334155;
        }}
        .arch-badge-ok {{
            background-color: #0B2E22;
            color: #6EE7B7;
            border-color: #059669;
        }}
        .arch-badge-warn {{
            background-color: #3A250A;
            color: #FCD34D;
            border-color: #B45309;
        }}
        .arch-badge-fix {{
            background-color: #3B1222;
            color: #FDA4AF;
            border-color: #BE123C;
        }}
        .archive-note {{
            margin: 12px 0 0;
            font-size: 0.79rem;
            color: #94A3B8;
            line-height: 1.5;
        }}
        .archive-row-hint {{
            margin-top: 3px;
            font-size: 0.74rem;
            color: #94A3B8;
            line-height: 1.35;
        }}
        .archive-glossary {{
            margin-top: 10px;
            border: 1px solid #26354A;
            border-radius: 8px;
            background-color: #0F172A;
            padding: 6px 10px;
        }}
        .archive-glossary-summary {{
            cursor: pointer;
            font-size: 0.79rem;
            color: #7DD3FC;
            font-weight: 600;
            user-select: none;
        }}
        .archive-glossary-list {{
            margin: 8px 0 2px;
            padding-left: 18px;
            font-size: 0.78rem;
            color: #CBD5E1;
            line-height: 1.55;
        }}
        .archive-glossary-list li {{
            margin-bottom: 4px;
        }}
        .archive-detail-row td {{
            padding: 0 10px 10px;
            background-color: #101A29;
            white-space: normal;
            border-bottom: 1px solid #243349;
        }}
        .archive-series-detail {{
            border: 1px solid #243349;
            border-radius: 8px;
            background-color: #0D1522;
            padding: 6px 10px;
        }}
        .archive-series-detail-summary {{
            cursor: pointer;
            font-size: 0.78rem;
            color: #93C5FD;
            font-weight: 600;
            user-select: none;
        }}
        .archive-series-detail-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 10px;
            margin-top: 8px;
        }}
        .archive-detail-box {{
            background-color: #142033;
            border: 1px solid #243349;
            border-radius: 6px;
            padding: 8px 10px;
            font-size: 0.77rem;
            color: #CBD5E1;
            line-height: 1.48;
        }}
        .archive-detail-title {{
            font-weight: 700;
            color: #E2E8F0;
            margin-bottom: 4px;
            font-size: 0.79rem;
        }}
        .archive-detail-box ul {{
            margin: 0;
            padding-left: 16px;
        }}
        .archive-detail-box li {{
            margin-bottom: 3px;
        }}
        .chart-card {{
            background-color: #162030;
            border: 1px solid #26354A;
            border-radius: 12px;
            padding: 18px 18px 20px;
            margin-bottom: 26px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
        }}
        .chart-title {{
            margin: 0 0 14px;
            padding-bottom: 10px;
            border-bottom: 1px solid #243349;
            font-size: 1.05rem;
            font-weight: 600;
            color: #F8FAFC;
        }}
        .chart-plot-wrap {{
            width: 100%;
            margin-bottom: 14px;
        }}
        .takeaways-box {{
            background-color: #101827;
            border: 1px solid #243349;
            border-left: 4px solid #00E5FF;
            border-radius: 8px;
            padding: 12px 16px;
        }}
        .takeaways-title {{
            font-size: 0.9rem;
            font-weight: 600;
            color: #F1F5F9;
            margin-bottom: 6px;
        }}
        .takeaways-list {{
            margin: 0;
            padding-left: 18px;
            font-size: 0.88rem;
            color: #CBD5E1;
        }}
        .takeaways-list li {{
            margin-bottom: 4px;
        }}
        .takeaways-list li:last-child {{
            margin-bottom: 0;
        }}
        .takeaways-list code {{
            background-color: #1E293B;
            color: #F8FAFC;
            padding: 1px 5px;
            border-radius: 4px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.85em;
        }}
        .js-plotly-plot, .plotly, .plot-container {{
            touch-action: pan-x pan-y pinch-zoom !important;
        }}
        @media (max-width: 640px) {{
            body {{ padding: 12px 8px 28px; }}
            .chart-card {{ padding: 14px 10px 16px; margin-bottom: 20px; }}
            .chart-title {{ font-size: 0.96rem; }}
        }}
    </style>
</head>
<body>
    <main class="dashboard-container">
        <header class="dashboard-header">
            <h1>SET50 PRE-MARKET QUANT RADAR</h1>
            <div class="dashboard-meta">
                {meta_html}
            </div>
            {badges_html}
            {toggle_html}
        </header>
        {exec_summary_html}
        {cards_html}
        {validation_archive_html}
    </main>
    {toggle_script}
</body>
</html>
"""

    if not re.match(r"^\d{4}-\d{2}-\d{2}$", str(trade_date)):
        raise ValueError(f"Invalid trade_date for dashboard filename: {trade_date!r}")
    html_path = f"premarket_report_{trade_date}.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(final_html)

    if write_public_index:
        # Save copy to public/index.html atomically for GitHub Pages deployment
        script_dir = os.path.dirname(os.path.abspath(__file__))
        public_dir = os.path.join(script_dir, "public")
        os.makedirs(public_dir, exist_ok=True)
        public_index_path = os.path.join(public_dir, "index.html")
        fd, tmp_path = tempfile.mkstemp(prefix="index_", suffix=".tmp", dir=public_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
                tmp_f.write(final_html)
            os.replace(tmp_path, public_index_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        print(f"[PAGES] Dashboard copy successfully saved to {public_index_path}")

    return html_path

# ==============================================================================
# CORE WORKFLOW ORCHESTRATOR
# ==============================================================================

def run_premarket_radar(
    force: bool = False,
    no_telegram: bool = False,
    test_mode: bool = False,
    report_json: Optional[str] = None,
    reports_dir: Optional[str] = None,
):
    validation_report = _load_validation_report_json(report_json)
    validation_reports = _load_validation_reports_dir(reports_dir)
    """Main execution pipeline."""
    start_time = datetime.datetime.now(BKK_TZ)
    print("=" * 75)
    print("TFEX PRE-MARKET QUANT RADAR (PHASE 1) - THAI DAILY PLAYBOOK")
    print(f"Timestamp: {start_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("=" * 75)

    # 1. Load Environment Variables (local .env only; do not read sibling repos)
    load_dotenv()

    turso_url = (os.environ.get("TURSO_DATABASE_URL") or "").strip()
    turso_token = (os.environ.get("TURSO_AUTH_TOKEN") or "").strip()
    tg_token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    tg_chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()

    # If test mode is requested, execute with realistic mock data
    if test_mode:
        print("[TEST] Running with mock SET50 quant dataset to verify Thai trading plan formatting...")
        t_0 = (datetime.datetime.now(BKK_TZ) - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        futures_ref = 918.5
        front_series = "S50Z26"
        next_series = "S50H27"
        atm_iv = 0.1180
        expected_move_1d = futures_ref * (atm_iv / math.sqrt(252.0))
        upper_1sd = futures_ref + expected_move_1d
        lower_1sd = futures_ref - expected_move_1d

        # Mock strike data
        strikes = list(range(850, 1000, 10))
        mock_data = []
        for k in strikes:
            c_oi = 8200 if k == 930 else (4500 if k == 920 else 1200)
            p_oi = 9500 if k == 900 else (6000 if k == 910 else 1100)
            net_gex = 2.5 if k > 915 else -1.8
            mock_data.append({
                "strike": k, "call_oi": c_oi, "put_oi": p_oi, "iv": 0.118, "gamma": 0.005,
                "call_gex_mb": 3.0, "put_gex_mb": -1.5, "net_gex_mb": net_gex
            })
        res_df = pd.DataFrame(mock_data)
        call_wall = 960.0
        put_wall = 880.0
        max_pain = 920.0
        gamma_flip_val = 915.2
        is_positive_gamma = (futures_ref >= gamma_flip_val)
        gamma_zone_title = "Positive Gamma (โซนลดความผันผวน / Mean Reversion)" if is_positive_gamma else "Negative Gamma (โซนเร่งความผันผวน / Trend Expansion)"
        gamma_desc = (
            f"ราคาปัจจุบัน ({futures_ref:.1f}) อยู่เหนือ Gamma Flip ({gamma_flip_val:.1f}) ดีลเลอร์อยู่ในสถานะ Long Gamma (ซื้อแนวรับ-ขายแนวต้าน) ช่วยซับแรงเหวี่ยง ทำให้ตลาดมักแกว่งตัวในกรอบ"
            if is_positive_gamma else
            f"ราคาปัจจุบัน ({futures_ref:.1f}) อยู่ใต้ Gamma Flip ({gamma_flip_val:.1f}) ดีลเลอร์อยู่ในสถานะ Short Gamma หากหลุดแนวรับจะเร่งแรงขายซ้ำเติม"
        )
        total_net_gex = float(res_df["net_gex_mb"].sum())
        tactical_levels = resolve_tactical_levels(res_df, futures_ref, call_wall, put_wall)
        foreign_net = 3500
        delta_oi = -4200
        tot_oi_0 = 480000
        inst_net = -1200
        local_net = -2300
        flow_regime, flow_emoji, flow_desc = decompose_smart_money(foreign_net, delta_oi, tot_oi_0)

        # Mock Footprint Analytics for Phase 1
        mock_series_data = []
        base_date = start_time.date() - datetime.timedelta(days=15)
        for i in range(15):
            d_str = (base_date + datetime.timedelta(days=i)).strftime("%Y-%m-%d")
            mock_series_data.append({
                "trade_date": d_str,
                "foreign_net": 1200 if i % 2 == 0 else -800,
                "settlement_price": 910.0 + i * 0.6,
                "cost_basis": 912.0 + i * 0.2,
                "cum_net": 1000 + i * 400
            })

        mock_foreign_footprint = {
            "cum_foreign_net": 18450,
            "cost_basis": 914.8,
            "pnl_pts": 3.7,
            "pnl_status": "กำไร (+3.7 จุด)",
            "z_score": 1.68,
            "z_desc": "🚨 Outlier ซื้อหนัก (Z = +1.68 SD)",
            "is_outlier": True,
            "divergence_text": "สอดคล้องกับราคา (Confluent)",
            "history_days": 60,
            "series_data": mock_series_data
        }
        mock_options_footprint = {
            "foreign_call_net": 3250,
            "foreign_put_net": -1420,
            "top_call_strike": 930.0,
            "top_call_doi": 1850,
            "top_call_div": 0.85,
            "call_intent": "Aggressive Call Buying (เก็งกำไรทะลุต้าน)",
            "top_put_strike": 900.0,
            "top_put_doi": 2400,
            "top_put_div": -0.35,
            "put_intent": "Put Writing / Floor Support (ขาย Put ล็อกฐานรับ)"
        }

        # Mock Intraday Warm-up Analytics for Phase 2
        mock_vol_time_series = []
        for i in range(15):
            d_str = (base_date + datetime.timedelta(days=i)).strftime("%Y-%m-%d")
            mock_vol_time_series.append({
                "date": d_str,
                "atm_iv": 0.115 + (i % 3) * 0.003,
                "rv_annualized": 0.100 + (i % 4) * 0.004 if i % 2 == 0 else None
            })

        mock_intraday_rv = {
            "rv_annualized": 0.1045,
            "bar_count": 320,
            "is_valid_rv": True,
            "iv_rv_spread": (atm_iv - 0.1045) * 100.0,
            "vol_regime_desc": f"IV Premium สูง (Options แพงกว่าแกว่งจริง +{(atm_iv - 0.1045) * 100.0:.1f}% เหมาะเทรดในกรอบ)"
        }
        mock_volume_profile = {
            "poc": 917.0,
            "vah": 922.0,
            "val": 912.0,
            "warmup_days": 20,
            "valid_days": 20,
            "confluence_text": f"POC (917) รับราคาปิด | VAH (922) ชน Max Pain ({max_pain:.0f}) ➔ ต้านคอนกรีต"
        }
        mock_late_session = {
            "late_fut_delta": 1.2,
            "late_basis_close": -1.85,
            "late_basis_delta": 0.45,
            "late_session_desc": "🟢 ต่างชาติซื้อ + ท้ายตลาดไล่ราคา Basis ขยับขึ้น ปิดใกล้ High มีโอกาสเปิดบวกต่อ"
        }
        mock_greeks_edge = {
            "skew_25d": 1.60,
            "c_iv_pct": 12.4,
            "p_iv_pct": 14.0,
            "skew_desc": "ความกลัว-โลภสองฝั่งสมดุล (Normal)",
            "atm_strike": 920.0,
            "atm_gamma": 0.0035,
            "atm_theta": 0.076,
            "theta_gamma_ratio": 21.7,
            "daily_breakeven_move": 6.6,
            "dealer_vanna": -195.0,
            "dealer_charm": 27.0,
            "vanna_bias_desc": "หาก IV Crush ดีลเลอร์จะขาย Futures กดดันตลาด",
            "records_count": 78
        }

        html_file = build_interactive_dashboard(
            trade_date=t_0, futures_ref=futures_ref, front_series=front_series, next_series=next_series,
            res_df=res_df, gamma_flip_cum=gamma_flip_val, call_wall=call_wall, put_wall=put_wall,
            max_pain=max_pain, iv_df_front=pd.DataFrame(), iv_df_next=pd.DataFrame(),
            foreign_regime=flow_regime, upper_1sd=upper_1sd, lower_1sd=lower_1sd,
            foreign_footprint=mock_foreign_footprint, vol_time_series=mock_vol_time_series,
            write_public_index=False,
        )
        try:
            now_bkk = datetime.datetime.now(BKK_TZ)
            telegram_text = generate_thai_trading_playbook(
                trade_date=t_0, as_of_time_bkk=now_bkk.strftime("%H:%M"),
                futures_ref=futures_ref, front_series=front_series, atm_iv=atm_iv,
                expected_move_1d=expected_move_1d, upper_1sd=upper_1sd, lower_1sd=lower_1sd,
                tactical_levels=tactical_levels, max_pain=max_pain, call_wall=call_wall, put_wall=put_wall,
                gamma_flip_val=gamma_flip_val, is_positive_gamma=is_positive_gamma,
                gamma_zone_title=gamma_zone_title, gamma_desc=gamma_desc, total_net_gex=total_net_gex,
                foreign_net=foreign_net, delta_oi=delta_oi, inst_net=inst_net, local_net=local_net,
                flow_regime=flow_regime, flow_emoji=flow_emoji,
                foreign_footprint=mock_foreign_footprint,
                options_footprint=mock_options_footprint,
                intraday_rv=mock_intraday_rv,
                volume_profile=mock_volume_profile,
                late_session=mock_late_session,
                greeks_edge=mock_greeks_edge,
                total_oi=tot_oi_0,
            )

            print("\n" + "=" * 75)
            print("GENERATED THAI TRADING PLAYBOOK (TELEGRAM PREVIEW)")
            print("=" * 75)
            print(telegram_text)
            print("=" * 75)
            print(f"Message Length: {len(telegram_text)} characters (Limit: 4096)")

            if tg_token and tg_chat_id and not no_telegram:
                print("[TELEGRAM] Dispatching test notification to configured chat ID...")
                if not send_telegram_alert(tg_token, tg_chat_id, telegram_text):
                    print("[TEST] FAILED: Telegram test notification delivery failed.")
                    sys.exit(1)
            else:
                print("[TELEGRAM] Telegram credentials not configured or --no-telegram enabled. Test output displayed locally.")

            # S5: --test ต้องเป็น smoke test จริง ไม่ใช่แค่พิมพ์ demo
            # ตรวจว่าผลลัพธ์ที่ประกอบขึ้นมีส่วนสำคัญครบ ถ้าไม่ครบให้ fail (exit 1)
            # เพื่อให้ job ใน CI จับ regression ของ formatter ได้
            required_sections = [
                "🟢 Long",
                "🔴 Short",
                "⛔ งดเทรด ถ้า:",
                "🛑 เลิกสวน ถ้า:",
                "GFlip",
                "Opt",
                "ดูกราฟ Dashboard",
            ]
            missing = [sec for sec in required_sections if sec.lower() not in telegram_text.lower()]
            if missing:
                print(f"[TEST] FAILED: telegram output missing sections: {missing}")
                sys.exit(1)
            if not os.path.exists(html_file):
                print(f"[TEST] FAILED: dashboard file was not written ({html_file})")
                sys.exit(1)
            print(f"[TEST] OK: playbook sections present and dashboard written ({os.path.getsize(html_file):,} bytes)")
        finally:
            if os.path.exists(html_file):
                try:
                    os.remove(html_file)
                except Exception:
                    pass
        return

    if bool(turso_url) != bool(turso_token):
        print("[ERROR] Partial Turso config: both TURSO_DATABASE_URL and TURSO_AUTH_TOKEN must be set together.")
        sys.exit(1)
    if not turso_url or not turso_token:
        print("[ERROR] TURSO_DATABASE_URL or TURSO_AUTH_TOKEN not configured.")
        print("Tip: Use --test to run with mock data and verify the Thai trading plan format.")
        sys.exit(1)

    # 1.5 Calendar Holiday & Weekend Guard (BKK local date)
    today_bkk = start_time.date()
    if not is_trading_day(today_bkk, holidays=SET_HOLIDAYS) and not force:
        print(
            f"[GUARD] Today in BKK ({today_bkk.isoformat()}) is a SET/TFEX market holiday or weekend. "
            "Halting execution to prevent Telegram notifications. (Use --force to override)."
        )
        return

    pipeline_url = normalize_turso_url(turso_url)

    # 2. Data-Driven Holiday & Duplicate Guard & Session Discovery
    print("[GUARD] Checking latest trading date in Turso database...")
    _, date_rows = execute_turso_sql(
        pipeline_url, turso_token,
        "SELECT DISTINCT trade_date FROM eod_futures_series ORDER BY trade_date DESC LIMIT 2;"
    )
    if not date_rows or not date_rows[0][0]:
        print("[ERROR] No data found in eod_futures_series table.")
        sys.exit(1)

    latest_trade_date = date_rows[0][0]
    t_0 = latest_trade_date
    if len(date_rows) < 2 or not date_rows[1][0]:
        print(f"[WARN] Only 1 trading date found ({t_0}); using T_0 as T_-1 fallback.")
        t_minus_1 = t_0
    else:
        t_minus_1 = date_rows[1][0]
    print(f"[GUARD] Latest recorded EOD session: {latest_trade_date}")

    log_rows = []
    try:
        _, log_rows = execute_turso_sql(
            pipeline_url, turso_token,
            "SELECT sent_at_bkk FROM analytics_premarket_log WHERE trade_date = ?;",
            [latest_trade_date]
        )
    except Exception as e:
        if "no such table" in str(e).lower():
            print("[GUARD] analytics_premarket_log table does not exist yet (fresh DB); treating as not yet sent.")
            log_rows = []
        else:
            raise

    if log_rows and not force:
        sent_time = log_rows[0][0]
        print(f"[GUARD] Trade date {latest_trade_date} was already processed and sent at {sent_time}.")
        print("[GUARD] Halting execution to prevent duplicate notifications during holidays/weekends. (Use --force to override).")
        return

    # 3. Initialize Analytics Tables (runs after duplicate guard, before any writes/cache reads)
    init_analytics_tables(pipeline_url, turso_token)

    # 4. EOD Data for 2 Latest Trading Sessions
    print(f"[DATA] Target Session: T_0 = {t_0} | Benchmark Previous: T_-1 = {t_minus_1}")

    # 4.1 Futures Data
    cols_f, rows_f = execute_turso_sql(
        pipeline_url, turso_token,
        "SELECT series, settlement_price, volume, oi FROM eod_futures_series WHERE trade_date = ?;",
        [t_0]
    )
    futures_dict = {}
    for r in rows_f:
        if r[1] is None:
            print(f"[WARN] Skipping futures series {r[0]} on {t_0} with NULL settlement_price.")
            continue
        futures_dict[r[0]] = {"settlement": float(r[1]), "vol": int(r[2] or 0), "oi": int(r[3] or 0)}

    # 4.2 Determine Front & Next Active Quarter Series (S50 only, strictly by expiry date)
    t_0_dt = datetime.datetime.strptime(t_0, "%Y-%m-%d").date()
    quarterly_series = [
        s for s in futures_dict.keys()
        if str(s).startswith("S50") and len(str(s)) == 6 and str(s)[3] in ("H", "M", "U", "Z")
    ]
    quarterly_series = _sort_quarterly_series_by_expiry(quarterly_series, t_0_dt)
    if not quarterly_series:
        print("[ERROR] No quarterly SET50 futures series found.")
        sys.exit(1)

    front_series = quarterly_series[0]
    next_series = quarterly_series[1] if len(quarterly_series) > 1 else quarterly_series[0]
    futures_ref = futures_dict[front_series]["settlement"]
    next_series_info = None
    if next_series != front_series and next_series in futures_dict:
        _next_sett = futures_dict[next_series]["settlement"]
        _next_oi = futures_dict[next_series]["oi"]
        _total_q_oi = sum(futures_dict[s]["oi"] for s in quarterly_series)
        next_series_info = {
            "series": next_series,
            "settlement": _next_sett,
            "spread": _next_sett - futures_ref,
            "oi": _next_oi,
            "oi_pct": (_next_oi / _total_q_oi * 100.0) if _total_q_oi > 0 else None,
        }
    print(f"[STRUCTURE] Front Quarter Series: {front_series} (Settlement: {futures_ref:.1f}, OI: {futures_dict[front_series]['oi']:,})")
    print(f"[STRUCTURE] Next Quarter Series : {next_series} (Settlement: {futures_dict[next_series]['settlement']:.1f}, OI: {futures_dict[next_series]['oi']:,})")

    # 4.3 THOR Interest Rate (All Tenors for Dynamic Matching)
    _, thor_rows = execute_turso_sql(
        pipeline_url, turso_token,
        "SELECT trade_date, thor_rate, thor_1m_avg, thor_3m_avg, thor_6m_avg FROM eod_thor_rates WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT 1;",
        [t_0]
    )
    thor_dict = {"overnight": None, "1m": None, "3m": None, "6m": None}
    if thor_rows and thor_rows[0]:
        r_th = thor_rows[0]
        thor_trade_date = r_th[0]
        if thor_trade_date != t_0:
            print(f"[WARN] Stale THOR rate: latest eod_thor_rates row is {thor_trade_date}, expected {t_0}.")
        thor_dict["overnight"] = r_th[1] if len(r_th) > 1 else None
        thor_dict["1m"] = r_th[2] if len(r_th) > 2 else None
        thor_dict["3m"] = r_th[3] if len(r_th) > 3 else None
        thor_dict["6m"] = r_th[4] if len(r_th) > 4 else None

    # 4.4 Expiry Calculations (Penultimate Business Day)
    expiry_front = get_series_expiry_date(front_series, t_0_dt)
    expiry_next = get_series_expiry_date(next_series, t_0_dt)

    days_to_exp_front = max(0.5, (expiry_front - t_0_dt).days)
    days_to_exp_next = max(0.5, (expiry_next - t_0_dt).days)
    if next_series_info is not None:
        next_series_info["dte"] = (expiry_next - t_0_dt).days
        next_series_info["expiry"] = _short_thai_date(expiry_next)
    T_front = days_to_exp_front / 365.0
    T_next = days_to_exp_next / 365.0
    print(f"[EXPIRY] {front_series} Expiry: {expiry_front} ({days_to_exp_front:.0f} calendar days, T = {T_front:.4f} yrs)")
    print(f"[EXPIRY] {next_series} Expiry: {expiry_next} ({days_to_exp_next:.0f} calendar days, T = {T_next:.4f} yrs)")

    # Dynamic Tenor Selection for Front & Next series
    try:
        r_rf_front, tenor_front = select_dynamic_thor_rate(thor_dict, int(days_to_exp_front))
    except ValueError as exc:
        print(f"[THOR] Warning: {exc}; falling back to default r=0.015 (1.50%).")
        r_rf_front, tenor_front = 0.015, "FALLBACK"
    try:
        r_rf_next, tenor_next = select_dynamic_thor_rate(thor_dict, int(days_to_exp_next))
    except ValueError as exc:
        print(f"[THOR] Warning: {exc}; falling back to default r=0.015 (1.50%).")
        r_rf_next, tenor_next = 0.015, "FALLBACK"
    r_rf = r_rf_front
    thor_rate = r_rf_front
    print(f"[STRUCTURE] Front Risk-free Rate (THOR {tenor_front}): {r_rf_front*100.0:.4f}% (r = {r_rf_front:.6f})")
    print(f"[STRUCTURE] Next Risk-free Rate (THOR {tenor_next}): {r_rf_next*100.0:.4f}% (r = {r_rf_next:.6f})")

    # 4.5 Options Series Data
    cols_o, rows_o = execute_turso_sql(
        pipeline_url, turso_token,
        "SELECT symbol, series, option_type, strike, settlement_price, oi, volume FROM eod_options_series WHERE trade_date = ?;",
        [t_0]
    )
    opts_df = pd.DataFrame(rows_o, columns=cols_o)
    print(f"[DATA] Total Options Series Loaded: {len(opts_df)}")

    def _filter_options_series(df: pd.DataFrame, target_series: str) -> pd.DataFrame:
        if df.empty:
            return df.copy()
        short_series = target_series[3:] if len(target_series) == 6 and target_series.startswith("S50") else target_series
        series_col = df["series"].astype(str)
        symbol_col = df["symbol"].astype(str)
        mask = (series_col == target_series) | (series_col == short_series) | symbol_col.str.startswith(target_series)
        return df[mask].copy()

    # 5. Black-76 IV and Greeks Calculations
    # Front Quarter
    front_opts = _filter_options_series(opts_df, front_series)
    front_iv_list = []
    for _, opt in front_opts.iterrows():
        if opt["strike"] is None or opt["option_type"] is None:
            front_iv_list.append(None)
            continue
        raw_p = opt["settlement_price"]
        p = float(raw_p) if raw_p is not None and math.isfinite(float(raw_p)) else 0.0
        k = float(opt["strike"])
        otype = str(opt["option_type"]).strip().upper()
        iv = calculate_implied_vol(p, futures_ref, k, T_front, r_rf_front, otype)
        front_iv_list.append(iv)
    front_opts["iv"] = front_iv_list

    # Next Quarter
    next_opts = _filter_options_series(opts_df, next_series)
    next_ref = futures_dict[next_series]["settlement"]
    next_iv_list = []
    for _, opt in next_opts.iterrows():
        if opt["strike"] is None or opt["option_type"] is None:
            next_iv_list.append(None)
            continue
        raw_p = opt["settlement_price"]
        p = float(raw_p) if raw_p is not None and math.isfinite(float(raw_p)) else 0.0
        k = float(opt["strike"])
        otype = str(opt["option_type"]).strip().upper()
        iv = calculate_implied_vol(p, next_ref, k, T_next, r_rf_next, otype)
        next_iv_list.append(iv)
    next_opts["iv"] = next_iv_list

    # Calculate ATM IV (Closest strike to futures_ref)
    if front_opts.empty:
        print(f"[ERROR] No options rows found for front series {front_series} on {t_0}.")
        sys.exit(1)
    strikes_front = sorted(front_opts["strike"].dropna().astype(float).unique())
    if not strikes_front:
        print(f"[ERROR] No options strikes found for front series {front_series} on {t_0}.")
        sys.exit(1)
    atm_strike = min(strikes_front, key=lambda k: abs(k - futures_ref))
    atm_records = front_opts[(front_opts["strike"] == atm_strike) & (front_opts["iv"].notnull())]
    if not atm_records.empty:
        atm_iv = float(atm_records["iv"].mean())
    else:
        valid_ivs = front_opts[front_opts["iv"].notnull()]["iv"]
        atm_iv = float(valid_ivs.mean()) if not valid_ivs.empty else None

    # 5.1 Calculate 1-Day Expected Move (1-SD)
    if atm_iv is not None and atm_iv > 0:
        expected_move_1d = futures_ref * (atm_iv / math.sqrt(252.0))
        upper_1sd = futures_ref + expected_move_1d
        lower_1sd = futures_ref - expected_move_1d
    else:
        expected_move_1d = None
        upper_1sd = None
        lower_1sd = None

    # 6. Strike-Level GEX Profile, Walls, and Max Pain
    # Compute structural walls & Max Pain from all front_opts strikes BEFORE filtering NaN-IV strikes.
    call_wall, put_wall, max_pain, oi_df = compute_structural_walls_and_max_pain(front_opts)

    def _build_front_gex_records(
        opts_s: pd.DataFrame,
        strikes_s: List[float],
        ref_s: float,
        t_s: float,
        r_s: float,
    ) -> Tuple[List[dict], int]:
        records: List[dict] = []
        skipped = 0
        opt_types_s = opts_s["option_type"].astype(str).str.strip().str.upper()
        for k in strikes_s:
            c_item = opts_s[(opts_s["strike"] == k) & (opt_types_s == "C")]
            p_item = opts_s[(opts_s["strike"] == k) & (opt_types_s == "P")]

            c_oi = _safe_int(c_item["oi"].values[0]) if len(c_item) else 0
            p_oi = _safe_int(p_item["oi"].values[0]) if len(p_item) else 0

            c_iv = c_item["iv"].values[0] if len(c_item) else None
            p_iv = p_item["iv"].values[0] if len(p_item) else None

            valid_k_ivs = [x for x in [c_iv, p_iv] if x is not None and not np.isnan(x)]
            if not valid_k_ivs:
                skipped += 1
                # Preserve strike OI for tactical levels and Chart 5 with neutral GEX.
                records.append({
                    "strike": k,
                    "call_oi": c_oi,
                    "put_oi": p_oi,
                    "iv": float("nan"),
                    "gamma": 0.0,
                    "call_gex_mb": 0.0,
                    "put_gex_mb": 0.0,
                    "net_gex_mb": 0.0,
                })
                continue
            sigma_k = float(np.mean(valid_k_ivs))

            greeks = calculate_black76_greeks(ref_s, k, t_s, r_s, sigma_k, "C")
            gamma_k = greeks["gamma"]

            # GEX (Million THB per 1-point move: MB/pt)
            call_gex = gamma_k * c_oi * CONTRACT_MULTIPLIER / 1e6
            put_gex = -gamma_k * p_oi * CONTRACT_MULTIPLIER / 1e6
            net_gex = call_gex + put_gex

            records.append({
                "strike": k,
                "call_oi": c_oi,
                "put_oi": p_oi,
                "iv": sigma_k,
                "gamma": gamma_k,
                "call_gex_mb": call_gex,
                "put_gex_mb": put_gex,
                "net_gex_mb": net_gex,
            })
        return records, skipped

    gex_records, skipped_gex_strikes = _build_front_gex_records(
        front_opts, strikes_front, futures_ref, T_front, r_rf
    )

    if not gex_records or skipped_gex_strikes == len(strikes_front):
        raw_front_dte = (expiry_front - t_0_dt).days
        if raw_front_dte <= 0:
            next_has_iv = (
                next_series != front_series
                and not next_opts.empty
                and next_opts["iv"].notnull().any()
            )
            if next_has_iv:
                expired_series = front_series
                print(
                    f"[WARN] Front series {expired_series} is at expiry (DTE={raw_front_dte}) on {t_0} "
                    f"with 0 solvable IV strikes ({skipped_gex_strikes} skipped). "
                    f"Rolling active analysis forward to {next_series}."
                )
                front_series = next_series
                futures_ref = next_ref
                expiry_front = expiry_next
                days_to_exp_front = days_to_exp_next
                T_front = T_next
                r_rf_front = r_rf_next
                tenor_front = tenor_next
                r_rf = r_rf_next
                thor_rate = r_rf_next
                front_opts = next_opts.copy()

                # Shift next_series to the following quarterly contract if present
                if len(quarterly_series) > 2 and quarterly_series[2] in futures_dict:
                    next_series = quarterly_series[2]
                    next_ref = futures_dict[next_series]["settlement"]
                    expiry_next = get_series_expiry_date(next_series, t_0_dt)
                    days_to_exp_next = max(0.5, (expiry_next - t_0_dt).days)
                    T_next = days_to_exp_next / 365.0
                    try:
                        r_rf_next, tenor_next = select_dynamic_thor_rate(thor_dict, int(days_to_exp_next))
                    except ValueError as exc:
                        print(f"[THOR] Warning: {exc}; falling back to default r=0.015 (1.50%).")
                        r_rf_next, tenor_next = 0.015, "FALLBACK"
                    _n_oi = futures_dict[next_series]["oi"]
                    _total_q_oi_active = sum(futures_dict[s]["oi"] for s in quarterly_series[1:])
                    next_series_info = {
                        "series": next_series,
                        "settlement": next_ref,
                        "spread": next_ref - futures_ref,
                        "oi": _n_oi,
                        "oi_pct": (_n_oi / _total_q_oi_active * 100.0) if _total_q_oi_active > 0 else None,
                        "dte": (expiry_next - t_0_dt).days,
                        "expiry": _short_thai_date(expiry_next),
                    }
                    next_opts = _filter_options_series(opts_df, next_series)
                    _n_iv_list = []
                    for _, opt in next_opts.iterrows():
                        if opt["strike"] is None or opt["option_type"] is None:
                            _n_iv_list.append(None)
                            continue
                        raw_p = opt["settlement_price"]
                        p = float(raw_p) if raw_p is not None and math.isfinite(float(raw_p)) else 0.0
                        k = float(opt["strike"])
                        otype = str(opt["option_type"]).strip().upper()
                        _n_iv_list.append(calculate_implied_vol(p, next_ref, k, T_next, r_rf_next, otype))
                    next_opts["iv"] = _n_iv_list
                else:
                    next_series = front_series
                    next_series_info = None
                    next_opts = pd.DataFrame(columns=front_opts.columns)

                strikes_front = sorted(front_opts["strike"].dropna().astype(float).unique())
                atm_strike = min(strikes_front, key=lambda k: abs(k - futures_ref))
                atm_records = front_opts[(front_opts["strike"] == atm_strike) & (front_opts["iv"].notnull())]
                if not atm_records.empty:
                    atm_iv = float(atm_records["iv"].mean())
                else:
                    valid_ivs = front_opts[front_opts["iv"].notnull()]["iv"]
                    atm_iv = float(valid_ivs.mean()) if not valid_ivs.empty else None

                if atm_iv is not None and atm_iv > 0:
                    expected_move_1d = futures_ref * (atm_iv / math.sqrt(252.0))
                    upper_1sd = futures_ref + expected_move_1d
                    lower_1sd = futures_ref - expected_move_1d
                else:
                    expected_move_1d = None
                    upper_1sd = None
                    lower_1sd = None

                call_wall, put_wall, max_pain, oi_df = compute_structural_walls_and_max_pain(front_opts)
                gex_records, skipped_gex_strikes = _build_front_gex_records(
                    front_opts, strikes_front, futures_ref, T_front, r_rf
                )
            else:
                print(
                    f"[WARN] Front series {front_series} is at expiry (DTE={raw_front_dte}) on {t_0} "
                    f"with 0 solvable IV strikes ({skipped_gex_strikes} skipped) and no active next series with solvable IV. "
                    f"Continuing with neutral GEX and OI-only walls."
                )
        else:
            print(f"[ERROR] Failed to solve implied volatility for any strike in {front_series} on {t_0} (skipped {skipped_gex_strikes} strikes).")
            sys.exit(1)

    res_df = pd.DataFrame(gex_records)
    res_df["cum_gex"] = res_df["net_gex_mb"].cumsum()
    res_df_gex = res_df[res_df["iv"].notnull()].copy()

    # True Gamma Flip Calculation: Search for S where Total_Net_GEX(S) = sum_k(GEX_k(S)) = 0
    # over active grid S in [futures_ref - 75.0, futures_ref + 75.0] in 1.0 pt increments
    s_grid = np.arange(futures_ref - 75.0, futures_ref + 75.0 + 0.5, 1.0)
    net_gex_curve = []
    disc_front = math.exp(-r_rf * T_front)
    sqrt_T_front = math.sqrt(T_front)

    for s_eval in s_grid:
        total_gex_s = 0.0
        for _, r_k in res_df_gex.iterrows():
            k_val = r_k["strike"]
            c_oi = r_k["call_oi"]
            p_oi = r_k["put_oi"]
            sig_k = r_k["iv"]
            if sig_k <= 0 or s_eval <= 0 or k_val <= 0:
                continue
            d1_s = (math.log(s_eval / k_val) + 0.5 * sig_k * sig_k * T_front) / (sig_k * sqrt_T_front)
            pdf_s = norm.pdf(d1_s)
            gamma_s = (disc_front * pdf_s) / (s_eval * sig_k * sqrt_T_front)
            # Net GEX(S) in Million THB per 1-point move (MB/pt)
            gex_k_s = gamma_s * (c_oi - p_oi) * CONTRACT_MULTIPLIER / 1e6
            total_gex_s += gex_k_s
        net_gex_curve.append((s_eval, total_gex_s))

    flip_candidates = []
    for i in range(len(net_gex_curve) - 1):
        s1, g1 = net_gex_curve[i]
        s2, g2 = net_gex_curve[i + 1]
        if (g1 <= 0.0 and g2 >= 0.0) or (g1 >= 0.0 and g2 <= 0.0):
            if abs(g2 - g1) > 1e-9:
                s_zero = s1 - g1 * (s2 - s1) / (g2 - g1)
                flip_candidates.append(float(s_zero))
            else:
                flip_candidates.append(float(s1))

    if flip_candidates:
        # Pick zero-crossing closest to futures_ref
        gamma_flip_val = float(min(flip_candidates, key=lambda x: abs(x - futures_ref)))
        flip_available = True
    else:
        # No zero-crossing in the evaluated range means we do not know where dealer
        # gamma flips. The old code substituted max_pain here and printed it as
        # "Gamma Flip", which silently turned a support magnet into a hedging level.
        gamma_flip_val = float("nan")
        flip_available = False

    total_net_gex = float(res_df["net_gex_mb"].sum())

    # Gamma regime: unknown is its own state, never a silent positive/negative guess.
    if not flip_available:
        is_positive_gamma = None
        gamma_zone_title = "Gamma Regime ไม่ชัด (ไม่มีจุด Flip ในกรอบราคาที่ประเมิน)"
        gamma_desc = (
            f"ไม่พบจุดตัด Net GEX ในกรอบราคาที่ประเมิน จึงไม่สามารถบอกได้ว่าดีลเลอร์ "
            f"Long หรือ Short Gamma (Net GEX รวม {total_net_gex:+.3f} MB/pt) — "
            "งดใช้ gamma เป็นเหตุผลในการเข้าเทรด"
        )
    else:
        is_positive_gamma = (total_net_gex >= 0.0)
        if abs(futures_ref - gamma_flip_val) <= 3.0:
            gamma_zone_title = "Neutral / Transitional Gamma (ใกล้จุดเปลี่ยนโซน)"
            gamma_desc = f"ราคาประชิด Gamma Flip ({gamma_flip_val:.1f}, Net GEX รวม {total_net_gex:+.3f} MB/pt) เป็นจุดหมุนความผันผวน ตลาดอยู่ในช่วงเปลี่ยนผ่าน เหมาะเทรดในกรอบ (Mean Reversion)"
        elif is_positive_gamma:
            gamma_zone_title = "Positive Gamma (โซนลดความผันผวน / Mean Reversion)"
            gamma_desc = f"Net GEX รวมเป็นบวก ({total_net_gex:+.3f} MB/pt, Gamma Flip {gamma_flip_val:.1f}) ดีลเลอร์อยู่ในสถานะ Long Gamma (ซื้อแนวรับ-ขายแนวต้าน) ช่วยซับแรงเหวี่ยง ทำให้ตลาดมักแกว่งตัวในกรอบ"
        else:
            gamma_zone_title = "Negative Gamma (โซนเร่งความผันผวน / Trend Expansion)"
            gamma_desc = f"Net GEX รวมเป็นลบ ({total_net_gex:+.3f} MB/pt, Gamma Flip {gamma_flip_val:.1f}) ดีลเลอร์อยู่ในสถานะ Short Gamma (ต้องเปิด Hedging ตามแนวโน้ม) หากหลุดแนวรับจะเร่งแรงขายซ้ำเติม ทำให้เกิดความผันผวนสูง"

    # 6.1 Resolve Nearest Tactical Levels (Spot ± 25)
    tactical_levels = resolve_tactical_levels(res_df, futures_ref, call_wall, put_wall)

    if atm_iv is not None:
        print(f"[QUANT] ATM IV            : {atm_iv * 100.0:.2f}% (ATM Strike: {atm_strike:.0f})")
    else:
        print(f"[QUANT] ATM IV            : [UNAVAILABLE] (ATM Strike: {atm_strike:.0f})")
    if expected_move_1d is not None:
        print(f"[QUANT] 1-Day Expected Move: ±{expected_move_1d:.1f} pts (Range: {lower_1sd:.1f} - {upper_1sd:.1f})")
    else:
        print("[QUANT] 1-Day Expected Move: [UNAVAILABLE]")
    print(f"[QUANT] Tactical Levels   : Sup2={tactical_levels['sup_2']:.0f}, Sup1={tactical_levels['sup_1']:.0f} | Res1={tactical_levels['res_1']:.0f}, Res2={tactical_levels['res_2']:.0f}")
    print(f"[QUANT] Call Wall         : {call_wall:.0f} (OI: {int(oi_df.loc[oi_df['strike'] == call_wall, 'call_oi'].values[0]):,})")
    print(f"[QUANT] Put Wall          : {put_wall:.0f} (OI: {int(oi_df.loc[oi_df['strike'] == put_wall, 'put_oi'].values[0]):,})")
    print(f"[QUANT] Max Pain          : {max_pain:.0f}")
    print(f"[QUANT] Gamma Flip        : {gamma_flip_val:.1f} | Regime: {gamma_zone_title}")
    print(f"[QUANT] Total Net GEX     : {total_net_gex:+.3f} MB/pt")

    # 6.2 Compute Next-Series Options Metrics (from real next_opts only; never copy front_series)
    _next_metrics = None
    if next_series_info is not None and not next_opts.empty:
        _next_metrics = _compute_series_options_metrics(next_opts, next_ref, T_next, r_rf_next)
        if _next_metrics is not None:
            next_series_info.update({
                "atm_iv": _next_metrics["atm_iv"],
                "expected_move_1d": _next_metrics["expected_move_1d"],
                "upper_1sd": _next_metrics["upper_1sd"],
                "lower_1sd": _next_metrics["lower_1sd"],
                "call_wall": _next_metrics["call_wall"],
                "put_wall": _next_metrics["put_wall"],
                "max_pain": _next_metrics["max_pain"],
                "gamma_flip_val": _next_metrics["gamma_flip_val"],
                "is_positive_gamma": _next_metrics["is_positive_gamma"],
                "total_net_gex": _next_metrics["total_net_gex"],
                "tactical_levels": _next_metrics["tactical_levels"],
            })
            _n_iv_disp = f"{_next_metrics['atm_iv']*100:.2f}%" if _next_metrics["atm_iv"] is not None else "n/a"
            _n_gf_disp = f"{_next_metrics['gamma_flip_val']:.1f}" if _next_metrics["flip_available"] else "n/a"
            print(
                f"[QUANT-NEXT] {next_series}: ATM IV={_n_iv_disp}, GFlip={_n_gf_disp}, "
                f"CallWall={_next_metrics['call_wall']:.0f}, PutWall={_next_metrics['put_wall']:.0f}, "
                f"MaxPain={_next_metrics['max_pain']:.0f}"
            )
        else:
            print(f"[QUANT-NEXT] {next_series}: [UNAVAILABLE] no usable options strikes")
    elif next_series_info is not None:
        print(f"[QUANT-NEXT] {next_series}: [UNAVAILABLE] empty options chain")

    # 6.3 Hybrid Readiness Gate for Next Series (single-series -> dual-series transition)
    _next_readiness = None
    if next_series_info is not None:
        _next_history_days = 0
        _, _nh_rows = execute_turso_sql(
            pipeline_url, turso_token,
            "SELECT COUNT(DISTINCT trade_date) FROM eod_futures_series WHERE series = ? AND trade_date <= ?;",
            [next_series, t_0],
        )
        if _nh_rows and _nh_rows[0] and _nh_rows[0][0] is not None:
            _next_history_days = int(_nh_rows[0][0])
        next_series_info["history_days"] = _next_history_days
        _next_readiness = evaluate_next_series_readiness(
            front_series=front_series,
            next_series=next_series,
            history_days=_next_history_days,
            iv_df_next=next_opts,
            res_df_next=_next_metrics["res_df"] if _next_metrics is not None else None,
        )
        next_series_info["readiness"] = _next_readiness
        if _next_readiness["ready"]:
            print(
                f"[DUAL-SERIES] {next_series} READY: "
                f"{_next_readiness['history_days']}/{_next_readiness['min_days']}d, "
                f"{_next_readiness['valid_strikes']}/{_next_readiness['min_strikes']} strikes, "
                f"OI {_next_readiness['total_oi']:,}/{_next_readiness['min_total_oi']:,}"
            )
        else:
            print(f"[DUAL-SERIES] {_next_readiness['status_note']} — staying in single-series mode ({front_series}).")

    # 7. Smart Money Flow Decomposition
    _, inv_rows = execute_turso_sql(
        pipeline_url, turso_token,
        "SELECT category, foreign_net, inst_net, local_net FROM eod_investor_types WHERE trade_date = ? AND category = 'Equity Index Futures';",
        [t_0]
    )
    if inv_rows:
        foreign_net = int(inv_rows[0][1] or 0)
        inst_net = int(inv_rows[0][2] or 0)
        local_net = int(inv_rows[0][3] or 0)
    else:
        print(f"[ERROR] Missing eod_investor_types ('Equity Index Futures') for {t_0}; aborting to avoid stale/zero flow.")
        sys.exit(1)

    _, mkt_oi_0 = execute_turso_sql(
        pipeline_url, turso_token,
        "SELECT oi, volume FROM eod_market_stats WHERE trade_date = ? AND instrument_id = 'SET50_FC';",
        [t_0]
    )
    _, mkt_oi_prev = execute_turso_sql(
        pipeline_url, turso_token,
        "SELECT oi, volume FROM eod_market_stats WHERE trade_date = ? AND instrument_id = 'SET50_FC';",
        [t_minus_1]
    )

    if mkt_oi_0 and mkt_oi_0[0][0] is not None and mkt_oi_prev and mkt_oi_prev[0][0] is not None:
        tot_oi_0 = int(mkt_oi_0[0][0])
        tot_oi_prev = int(mkt_oi_prev[0][0])
        delta_oi = tot_oi_0 - tot_oi_prev
    else:
        _, sum_oi_0 = execute_turso_sql(pipeline_url, turso_token, "SELECT SUM(oi) FROM eod_futures_series WHERE trade_date = ? AND series LIKE 'S50%';", [t_0])
        _, sum_oi_prev = execute_turso_sql(pipeline_url, turso_token, "SELECT SUM(oi) FROM eod_futures_series WHERE trade_date = ? AND series LIKE 'S50%';", [t_minus_1])
        tot_oi_0 = int(sum_oi_0[0][0] or 0) if sum_oi_0 and sum_oi_0[0] else 0
        tot_oi_prev = int(sum_oi_prev[0][0] or 0) if sum_oi_prev and sum_oi_prev[0] else 0
        delta_oi = tot_oi_0 - tot_oi_prev

    oi_base = tot_oi_prev if (tot_oi_prev and tot_oi_prev > 0) else tot_oi_0
    flow_regime, flow_emoji, flow_desc = decompose_smart_money(foreign_net, delta_oi, oi_base)
    print(f"[FLOW] Foreign Net Flow : {foreign_net:+,} contracts")
    print(f"[FLOW] Total Futures OI : {tot_oi_0:,} (Change: {delta_oi:+,} contracts)")
    print(f"[FLOW] Smart Money State: {flow_emoji} {flow_regime} ({flow_desc})")

    # 7.1 Deep Footprint Analytics (Foreign Cost Basis & Options Strike Footprint)
    # Fetch T_-1 settlement for front_series
    _, rows_f_prev = execute_turso_sql(
        pipeline_url, turso_token,
        "SELECT settlement_price FROM eod_futures_series WHERE trade_date = ? AND series = ?;",
        [t_minus_1, front_series]
    )
    futures_ref_tprev = float(rows_f_prev[0][0]) if rows_f_prev and rows_f_prev[0][0] is not None else futures_ref
    t_minus_1_dt = datetime.datetime.strptime(t_minus_1, "%Y-%m-%d").date()
    days_to_exp_tprev = max(0.5, (expiry_front - t_minus_1_dt).days)
    T_front_tprev = days_to_exp_tprev / 365.0

    print("[FOOTPRINT] Analyzing Foreign 60-day cumulative flow and inventory cost basis...")
    foreign_footprint = analyze_foreign_footprint(
        pipeline_url=pipeline_url,
        auth_token=turso_token,
        target_date=t_0,
        front_series=front_series,
        futures_ref=futures_ref,
        lookback_days=60
    )
    _cum_net = foreign_footprint.get("cum_foreign_net")
    _cost_basis = foreign_footprint.get("cost_basis")
    _z_score = foreign_footprint.get("z_score")
    _cum_net_str = f"{_cum_net:+,}" if _cum_net is not None else "N/A"
    _cost_basis_str = f"{_cost_basis:.1f}" if _cost_basis is not None else "N/A"
    _z_score_str = f"{_z_score:+.2f}" if _z_score is not None else "N/A"
    print(f"[FOOTPRINT] Foreign 60D Cum Net: {_cum_net_str} contracts | Cost Basis: {_cost_basis_str} ({foreign_footprint['pnl_status']})")
    print(f"[FOOTPRINT] Foreign Flow Z-Score: {_z_score_str} ({foreign_footprint['z_desc']})")
    print(f"[FOOTPRINT] Price-Flow Divergence: {foreign_footprint['divergence_text']}")

    print("[FOOTPRINT] Analyzing Options Strike Footprint (ΔOI & ΔIV)...")
    options_footprint = analyze_options_footprint(
        pipeline_url=pipeline_url,
        auth_token=turso_token,
        t_0=t_0,
        t_minus_1=t_minus_1,
        front_series=front_series,
        futures_ref_t0=futures_ref,
        futures_ref_tprev=futures_ref_tprev,
        T_front_t0=T_front,
        T_front_tprev=T_front_tprev,
        r_rf=r_rf,
        front_opts_t0_df=front_opts,
    )
    _f_call = options_footprint.get("foreign_call_net")
    _f_put = options_footprint.get("foreign_put_net")
    _f_call_str = f"{_f_call:+,}" if _f_call is not None else "N/A"
    _f_put_str = f"{_f_put:+,}" if _f_put is not None else "N/A"
    print(f"[FOOTPRINT] Options Foreign Net: Call {_f_call_str} | Put {_f_put_str}")
    if options_footprint.get("top_call_strike") is not None:
        _call_div = options_footprint.get("top_call_div")
        _call_div_str = f"{_call_div:+.2f}%" if _call_div is not None else "N/A"
        print(f"[FOOTPRINT] Top Call Expansion: Strike {options_footprint['top_call_strike']:.0f} (ΔOI: {options_footprint['top_call_doi']:+,}, ΔIV: {_call_div_str}) -> {options_footprint['call_intent']}")
    else:
        print(f"[FOOTPRINT] Top Call Expansion: {options_footprint['call_intent']}")

    if options_footprint.get("top_put_strike") is not None:
        _put_div = options_footprint.get("top_put_div")
        _put_div_str = f"{_put_div:+.2f}%" if _put_div is not None else "N/A"
        print(f"[FOOTPRINT] Top Put Expansion : Strike {options_footprint['top_put_strike']:.0f} (ΔOI: {options_footprint['top_put_doi']:+,}, ΔIV: {_put_div_str}) -> {options_footprint['put_intent']}")
    else:
        print(f"[FOOTPRINT] Top Put Expansion : {options_footprint['put_intent']}")

    # 7.2 Intraday Warm-up Analytics (Realized Volatility, Volume Profile, Late-Session Flow)
    # Fetch T_0 futures_snapshots once and share across RV, Volume Profile, and Late-Session Flow.
    t0_day_start = t_0
    t0_day_end = (datetime.date.fromisoformat(t_0) + datetime.timedelta(days=1)).isoformat()
    try:
        _, t0_futures_bars = execute_turso_sql(
            pipeline_url, turso_token,
            "SELECT captured_at_bkk, last, volume FROM futures_snapshots WHERE symbol = ? AND captured_at_bkk >= ? AND captured_at_bkk < ? ORDER BY captured_at_bkk ASC;",
            [front_series, t0_day_start, t0_day_end],
            max_attempts=1,
        )
    except Exception as e:
        print(f"[INTRADAY] Warning: failed pre-fetching T_0 futures_snapshots: {_redact_err(e, turso_token)}")
        t0_futures_bars = None

    print("[INTRADAY] Computing Annualized Realized Volatility (RV) from 1-min bars...")
    intraday_rv = compute_intraday_rv(
        pipeline_url=pipeline_url,
        auth_token=turso_token,
        trade_date=t_0,
        front_series=front_series,
        atm_iv=atm_iv,
        t0_bars=t0_futures_bars,
    )
    rv_disp = f"{intraday_rv['rv_annualized']*100:.2f}%" if intraday_rv.get('rv_annualized') is not None else "[INSUFFICIENT DATA]"
    iv_disp = f"{atm_iv*100:.2f}%" if atm_iv is not None else "[UNAVAILABLE]"
    spread_disp = f"{intraday_rv['iv_rv_spread']:+.2f}%" if intraday_rv.get('iv_rv_spread') is not None else "N/A"
    print(f"[INTRADAY] Realized Vol: {rv_disp} (Bars: {intraday_rv['bar_count']}) vs ATM IV: {iv_disp} | Spread: {spread_disp}")

    vol_time_series = fetch_volatility_time_series(
        pipeline_url=pipeline_url,
        auth_token=turso_token,
        current_date=t_0,
        current_atm_iv=atm_iv,
        current_rv=intraday_rv["rv_annualized"],
        is_valid_rv=intraday_rv["is_valid_rv"],
        lookback_days=60,
        current_bar_count=intraday_rv.get("bar_count"),
    )

    print("[INTRADAY] Computing 20-Day Rolling Volume Profile (POC, VAH, VAL)...")
    volume_profile = compute_volume_profile(
        pipeline_url=pipeline_url,
        auth_token=turso_token,
        target_date=t_0,
        front_series=front_series,
        tactical_levels=tactical_levels,
        call_wall=call_wall,
        put_wall=put_wall,
        max_pain=max_pain,
        lookback_days=20,
        t0_bars=t0_futures_bars,
    )
    if volume_profile.get("poc") is not None and volume_profile.get("vah") is not None and volume_profile.get("val") is not None:
        print(f"[INTRADAY] Volume Profile ({volume_profile['warmup_days']}/20 days): POC={volume_profile['poc']:.0f}, VAH={volume_profile['vah']:.0f}, VAL={volume_profile['val']:.0f}")
    else:
        print(f"[INTRADAY] Volume Profile ({volume_profile.get('warmup_days', 0)}/20 days): [INSUFFICIENT DATA]")
    print(f"[INTRADAY] Confluence: {volume_profile['confluence_text']}")

    print("[INTRADAY] Analyzing Late-Session (16:30 - 16:55) Futures & Basis Flow...")
    late_session = analyze_late_session_flow(
        pipeline_url=pipeline_url,
        auth_token=turso_token,
        trade_date=t_0,
        front_series=front_series,
        foreign_net=foreign_net,
        t0_bars=t0_futures_bars,
    )
    if (
        late_session.get("has_data")
        and late_session.get("late_fut_delta") is not None
        and late_session.get("late_basis_close") is not None
        and late_session.get("late_basis_delta") is not None
    ):
        print(
            f"[INTRADAY] Late Session: ΔFutures={late_session['late_fut_delta']:+.1f}, "
            f"Basis Close={late_session['late_basis_close']:+.2f} "
            f"(ΔBasis={late_session['late_basis_delta']:+.2f})"
        )
    else:
        print("[INTRADAY] Late Session: [INSUFFICIENT DATA]")
    print(f"[INTRADAY] Late Session Signal: {late_session.get('late_session_desc', '—')}")

    # 8. Interactive HTML Dashboard Generation
    html_file = build_interactive_dashboard(
        trade_date=t_0,
        futures_ref=futures_ref,
        front_series=front_series,
        next_series=next_series,
        res_df=res_df,
        gamma_flip_cum=gamma_flip_val,
        call_wall=call_wall,
        put_wall=put_wall,
        max_pain=max_pain,
        iv_df_front=front_opts,
        iv_df_next=next_opts,
        foreign_regime=flow_regime,
        upper_1sd=upper_1sd,
        lower_1sd=lower_1sd,
        foreign_footprint=foreign_footprint,
        vol_time_series=vol_time_series,
        volume_profile=volume_profile,
        late_session=late_session,
        next_series_info=next_series_info,
        next_series_metrics=_next_metrics,
        next_ref=next_ref if next_series_info is not None else None,
        front_dte=(expiry_front - t_0_dt).days,
        front_expiry=_short_thai_date(expiry_front),
        generated_at_bkk=datetime.datetime.now(BKK_TZ).strftime("%H:%M"),
        tactical_levels=tactical_levels,
        validation_report=validation_report,
        validation_reports=validation_reports,
        next_series_readiness=_next_readiness,
    )
    print(f"[CHART] Interactive Plotly report generated: {html_file}")

    telegram_ok = True
    try:
        # 8.1 Options Greeks & Skew Edge Analysis (Dealer Vanna/Charm, 25-Delta Skew, Breakeven Move)
        print("[GREEKS EDGE] Analyzing Options Greeks, 25-Delta Skew, and Dealer Exposure...")
        greeks_edge = analyze_options_greeks_edge(
            pipeline_url=pipeline_url,
            auth_token=turso_token,
            trade_date=t_0,
            front_series=front_series,
            futures_ref=futures_ref,
            thor_rate=thor_rate,
            T_front=T_front,
            front_opts_df=front_opts
        )
        _skew_dbg = greeks_edge.get("skew_25d")
        _skew_txt = f"{_skew_dbg:+.2f}%" if _skew_dbg is not None else "N/A"
        print(f"[GREEKS EDGE] Skew 25Δ: {_skew_txt} | ATM Breakeven: {greeks_edge['daily_breakeven_move']:.1f} pts | Dealer Vanna: {greeks_edge['dealer_vanna']:+,.0f}")

        # 9. Format Telegram Notification: Actionable Thai Trading Playbook
        now_bkk = datetime.datetime.now(BKK_TZ)
        as_of_time_bkk = now_bkk.strftime("%H:%M")

        telegram_text = generate_thai_trading_playbook(
            trade_date=t_0,
            as_of_time_bkk=as_of_time_bkk,
            futures_ref=futures_ref,
            front_series=front_series,
            atm_iv=atm_iv,
            expected_move_1d=expected_move_1d,
            upper_1sd=upper_1sd,
            lower_1sd=lower_1sd,
            tactical_levels=tactical_levels,
            max_pain=max_pain,
            call_wall=call_wall,
            put_wall=put_wall,
            gamma_flip_val=gamma_flip_val,
            is_positive_gamma=is_positive_gamma,
            gamma_zone_title=gamma_zone_title,
            gamma_desc=gamma_desc,
            total_net_gex=total_net_gex,
            foreign_net=foreign_net,
            delta_oi=delta_oi,
            inst_net=inst_net,
            local_net=local_net,
            flow_regime=flow_regime,
            flow_emoji=flow_emoji,
            foreign_footprint=foreign_footprint,
            options_footprint=options_footprint,
            intraday_rv=intraday_rv,
            volume_profile=volume_profile,
            late_session=late_session,
            greeks_edge=greeks_edge,
            total_oi=tot_oi_0,
            total_oi_prev=tot_oi_prev,
            next_series_info=next_series_info,
            front_dte=(expiry_front - t_0_dt).days,
            front_expiry=_short_thai_date(expiry_front),
            next_series_readiness=_next_readiness,
            vol_time_series=vol_time_series,
            oi_is_cross_series=True,
            flow_rolled_over=(bool(quarterly_series) and front_series != quarterly_series[0]),
        )

        # 10. Dispatch to Telegram (before DB log commit so failed alerts are retried)
        should_commit_log = True
        if no_telegram:
            print("[TELEGRAM] --no-telegram flag supplied. Skipping Telegram delivery.")
        elif tg_token and tg_chat_id:
            print("[TELEGRAM] Dispatching alert to configured chat ID...")
            telegram_ok = bool(send_telegram_alert(
                bot_token=tg_token,
                chat_id=tg_chat_id,
                message_html=telegram_text
            ))
            should_commit_log = telegram_ok
            if not telegram_ok:
                print("[ERROR] Telegram alert delivery failed; skipping analytics_premarket_log commit.")
        else:
            print("[TELEGRAM] Warning: Telegram credentials not set. Delivery skipped; skipping analytics_premarket_log commit.")
            should_commit_log = False

        # 11. Persist Log to Turso Database (when Telegram succeeded or --no-telegram was passed)
        if should_commit_log:
            print("[DATABASE] Logging pre-market execution record to analytics_premarket_log...")
            upsert_sql = """
            INSERT INTO analytics_premarket_log (
                trade_date, futures_ref, atm_iv, gamma_flip, call_wall, put_wall, max_pain, foreign_regime, sent_at_bkk
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date) DO UPDATE SET
                futures_ref = excluded.futures_ref,
                atm_iv = excluded.atm_iv,
                gamma_flip = excluded.gamma_flip,
                call_wall = excluded.call_wall,
                put_wall = excluded.put_wall,
                max_pain = excluded.max_pain,
                foreign_regime = excluded.foreign_regime,
                sent_at_bkk = excluded.sent_at_bkk;
            """
            execute_turso_sql(
                pipeline_url, turso_token, upsert_sql,
                [
                    t_0,
                    futures_ref,
                    atm_iv,
                    gamma_flip_val if not math.isnan(gamma_flip_val) else None,
                    call_wall,
                    put_wall,
                    max_pain,
                    flow_regime,
                    now_bkk.strftime("%Y-%m-%d %H:%M:%S")
                ]
            )
            print(f"[DATABASE] Execution record successfully committed for trade_date = {t_0}.")
    finally:
        # 12. Cleanup Local HTML File
        if os.path.exists(html_file):
            try:
                os.remove(html_file)
                print(f"[CLEANUP] Temporary interactive report {html_file} deleted.")
            except Exception as e:
                print(f"[CLEANUP] Warning: Failed to remove {html_file}: {e}")

    if not telegram_ok:
        sys.exit(1)

    duration = (datetime.datetime.now(BKK_TZ) - start_time).total_seconds()
    print("=" * 75)
    print(f"PRE-MARKET QUANT RADAR COMPLETED SUCCESSFULLY ({duration:.2f}s)")
    print("=" * 75)

# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-Market Quant Radar Engine (Phase 1)")
    parser.add_argument("--force", action="store_true", help="Force run ignoring duplicate trade_date guard")
    parser.add_argument("--no-telegram", action="store_true", help="Skip sending Telegram notification")
    parser.add_argument("--test", action="store_true", help="Run in test mode with sample SET50 quant data")
    parser.add_argument("--report-json", help="Optional offline end-of-series validation JSON artifact to display in Executive Summary (zero DB queries)")
    parser.add_argument("--reports-dir", help="Optional directory containing *_validation.json archive reports (zero DB queries)")
    args = parser.parse_args()

    run_premarket_radar(
        force=args.force,
        no_telegram=args.no_telegram,
        test_mode=args.test,
        report_json=args.report_json,
        reports_dir=args.reports_dir,
    )
