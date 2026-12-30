#!/usr/bin/env python3
"""
Standalone read-only research script: Foreign Flow Hypothesis Testing (tfex-quant-analytics).

Tests whether daily Foreign Net futures flow (and ΔTotal OI proxy) carries statistically
meaningful next-day signal on SET50 Index Futures and SET50 Index Options, split by regime.

STRICTLY READ-ONLY:
- Never executes INSERT / UPDATE / DELETE / CREATE / ALTER / DROP.
- Never modifies Telegram formatters, HTML dashboards, or production tables.
- Supports three input modes:
  1. Live Turso HTTP pipeline (default when TURSO_DATABASE_URL + TURSO_AUTH_TOKEN are set)
  2. Local SQLite file opened strictly read-only (--sqlite path/to/db.sqlite)
  3. Deterministic synthetic fixture (--fixture) for dry-run / sandbox verification

Usage:
  python3 research/foreign_flow_hypothesis.py --fixture
  python3 research/foreign_flow_hypothesis.py --sqlite /path/to/tfex.db
  python3 research/foreign_flow_hypothesis.py --lookback 250 --z-threshold 1.5
  python3 research/foreign_flow_hypothesis.py --fixture --json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sqlite3
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None

try:
    from tfex_common.calendar import get_tfex_expiry_date
except ImportError:
    get_tfex_expiry_date = None

try:
    from tfex_common.turso import execute_sql as turso_execute_sql, normalize_url as turso_normalize_url
except ImportError:
    turso_execute_sql = None
    turso_normalize_url = None


# =============================================================================
# Read-only query helpers
# =============================================================================

_FORBIDDEN_SQL_PREFIXES = ("INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP", "REPLACE", "PRAGMA", "VACUUM")


def _assert_read_only_sql(sql: str) -> None:
    first = sql.strip().split(None, 1)[0].upper() if sql.strip() else ""
    if first in _FORBIDDEN_SQL_PREFIXES or first not in ("SELECT", "WITH"):
        raise ValueError(f"Refusing non-read-only SQL statement starting with '{first}'")


def _make_sqlite_runner(db_path: str) -> Callable[[str, Optional[List[Any]]], Tuple[List[str], List[Tuple[Any, ...]]]]:
    abs_path = os.path.abspath(db_path)
    uri = f"file:{abs_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)

    def _run(sql: str, params: Optional[List[Any]] = None) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        _assert_read_only_sql(sql)
        cur = conn.execute(sql, params or [])
        cols = [d[0] for d in (cur.description or [])]
        return cols, cur.fetchall()

    return _run


def _make_turso_runner(url: str, token: str) -> Callable[[str, Optional[List[Any]]], Tuple[List[str], List[Tuple[Any, ...]]]]:
    if turso_execute_sql is None or turso_normalize_url is None:
        raise RuntimeError("tfex_common.turso is not installed; use --sqlite or --fixture instead.")
    pipeline_url = turso_normalize_url(url)

    def _run(sql: str, params: Optional[List[Any]] = None) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        _assert_read_only_sql(sql)
        cols, rows = turso_execute_sql(pipeline_url, token, sql, params or [])
        return list(cols or []), [tuple(r) for r in (rows or [])]

    return _run


# =============================================================================
# Quarterly series & DTE helpers
# =============================================================================

_QUARTER_MONTH = {"H": 3, "M": 6, "U": 9, "Z": 12}


def _approx_expiry_date(series: str) -> Optional[datetime.date]:
    s = str(series or "").strip().upper()
    if len(s) != 6 or not s.startswith("S50") or s[3] not in _QUARTER_MONTH:
        return None
    if not s[4:].isdigit():
        return None
    year = 2000 + int(s[4:])
    month = _QUARTER_MONTH[s[3]]
    if get_tfex_expiry_date is not None:
        try:
            exp = get_tfex_expiry_date(year, month)
            if isinstance(exp, datetime.date):
                return exp
        except Exception:
            pass
    # Fallback approximation: second-to-last weekday of expiry month
    if month == 12:
        d = datetime.date(year + 1, 1, 1) - datetime.timedelta(days=1)
    else:
        d = datetime.date(year, month + 1, 1) - datetime.timedelta(days=1)
    weekdays = []
    while len(weekdays) < 2:
        if d.weekday() < 5:
            weekdays.append(d)
        d -= datetime.timedelta(days=1)
    return weekdays[1]


def _pick_front_next_by_date(fut_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each trade_date, select active S50 quarterly contracts sorted by expiry date.
    Returns one row per trade_date with front_series, next_series, front_dte,
    front/next settlement/open/close, and next_oi_pct for rollover flagging.
    """
    if fut_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for dt_str, grp in fut_df.groupby("trade_date", sort=True):
        try:
            dt = datetime.date.fromisoformat(str(dt_str)[:10])
        except ValueError:
            continue
        q_rows = []
        for _, r in grp.iterrows():
            ser = str(r["series"]).strip().upper()
            exp = _approx_expiry_date(ser)
            if exp is None or exp < dt:
                continue
            q_rows.append((exp, r))
        if not q_rows:
            continue
        q_rows.sort(key=lambda x: x[0])
        front_exp, f = q_rows[0]
        total_q_oi = sum(float(x[1]["oi"] or 0.0) for x in q_rows)
        next_ser = None
        next_oi_pct = np.nan
        if len(q_rows) >= 2:
            _, n = q_rows[1]
            next_ser = str(n["series"]).strip().upper()
            if total_q_oi > 0:
                next_oi_pct = float(n["oi"] or 0.0) / total_q_oi * 100.0

        f_sett = pd.to_numeric(f.get("settlement_price"), errors="coerce")
        f_close = pd.to_numeric(f.get("close"), errors="coerce")
        f_open = pd.to_numeric(f.get("open"), errors="coerce")
        ref_close = f_close if pd.notna(f_close) and f_close > 0 else f_sett
        rows.append({
            "trade_date": str(dt_str)[:10],
            "front_series": str(f["series"]).strip().upper(),
            "next_series": next_ser,
            "front_dte": (front_exp - dt).days,
            "open_px": float(f_open) if pd.notna(f_open) and f_open > 0 else np.nan,
            "close_px": float(ref_close) if pd.notna(ref_close) and ref_close > 0 else np.nan,
            "settlement_px": float(f_sett) if pd.notna(f_sett) and f_sett > 0 else np.nan,
            "front_oi": float(f["oi"]) if pd.notna(f.get("oi")) else np.nan,
            "total_s50_oi": total_q_oi if total_q_oi > 0 else np.nan,
            "next_oi_pct": next_oi_pct,
        })
    return pd.DataFrame(rows)


# =============================================================================
# Data loading (DB or deterministic fixture)
# =============================================================================

def _safe_query(
    run_sql: Callable[[str, Optional[List[Any]]], Tuple[List[str], List[Tuple[Any, ...]]]],
    sql: str,
    params: Optional[List[Any]] = None,
    warnings: Optional[List[str]] = None,
    label: str = "",
) -> pd.DataFrame:
    try:
        cols, rows = run_sql(sql, params)
        return pd.DataFrame(rows, columns=cols) if cols else pd.DataFrame()
    except Exception as exc:
        if warnings is not None:
            warnings.append(f"{label or 'query'} unavailable: {exc}")
        return pd.DataFrame()


def load_from_db(
    run_sql: Callable[[str, Optional[List[Any]]], Tuple[List[str], List[Tuple[Any, ...]]]],
    lookback_days: int,
) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    warnings: List[str] = []

    inv_df = _safe_query(
        run_sql,
        """
        SELECT trade_date, foreign_net, foreign_long, foreign_short, inst_net, local_net, total_volume
        FROM eod_investor_types
        WHERE category = 'Equity Index Futures'
        ORDER BY trade_date DESC
        LIMIT ?;
        """,
        [lookback_days],
        warnings,
        "eod_investor_types",
    )
    if not inv_df.empty:
        inv_df = inv_df.sort_values("trade_date").reset_index(drop=True)
        min_dt = str(inv_df["trade_date"].iloc[0])
    else:
        min_dt = "2000-01-01"

    fut_df = _safe_query(
        run_sql,
        """
        SELECT trade_date, series, open, high, low, close, settlement_price, volume, oi
        FROM eod_futures_series
        WHERE series >= 'S50' AND series < 'S51' AND trade_date >= ?
        ORDER BY trade_date ASC;
        """,
        [min_dt],
        warnings,
        "eod_futures_series",
    )

    greeks_df = _safe_query(
        run_sql,
        """
        SELECT trade_date, series, option_type, strike, dte, iv, delta, open_interest
        FROM eod_options_greeks
        WHERE trade_date >= ?
        ORDER BY trade_date ASC;
        """,
        [min_dt],
        warnings,
        "eod_options_greeks",
    )

    log_df = _safe_query(
        run_sql,
        """
        SELECT trade_date, futures_ref, atm_iv, gamma_flip, call_wall, put_wall, max_pain, foreign_regime
        FROM analytics_premarket_log
        WHERE trade_date >= ?
        ORDER BY trade_date ASC;
        """,
        [min_dt],
        warnings,
        "analytics_premarket_log",
    )

    rv_df = _safe_query(
        run_sql,
        """
        SELECT trade_date, rv_annualized, bar_count
        FROM daily_realized_vol
        WHERE trade_date >= ?
        ORDER BY trade_date ASC;
        """,
        [min_dt],
        warnings,
        "daily_realized_vol",
    )

    opts_oi_df = _safe_query(
        run_sql,
        """
        SELECT trade_date, series, option_type, strike, oi, volume
        FROM eod_options_series
        WHERE trade_date >= ?
        ORDER BY trade_date ASC;
        """,
        [min_dt],
        warnings,
        "eod_options_series",
    )

    return {
        "inv": inv_df,
        "fut": fut_df,
        "greeks": greeks_df,
        "log": log_df,
        "rv": rv_df,
        "opts_oi": opts_oi_df,
    }, warnings


def build_synthetic_fixture(n_days: int = 120, seed: int = 42) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    """
    Deterministic synthetic fixture mirroring the exact Turso schema for dry-run verification.
    Includes:
      - Quarterly rollover window (DTE <= 3 and next_oi_pct >= 50%)
      - Outlier flow days (|Z-score| >= 1.5)
      - Mild realistic noise with slight same-sign autocorrelation to test stats machinery
      - One partial RV day (bar_count < 310)
    """
    rng = np.random.default_rng(seed)
    start = datetime.date(2026, 7, 1)
    dates: List[datetime.date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += datetime.timedelta(days=1)

    inv_rows = []
    fut_rows = []
    greeks_rows = []
    opts_rows = []
    log_rows = []
    rv_rows = []

    px_u = 940.0
    px_z = 936.0
    px_h = 932.0
    oi_u = 180000
    oi_z = 45000
    oi_h = 10000
    atm_iv = 0.145
    skew = 0.022
    prev_fnet = 0.0

    for i, dt in enumerate(dates):
        dt_str = dt.isoformat()
        exp_u = datetime.date(2026, 9, 29)
        exp_z = datetime.date(2026, 12, 29)

        # Inject mild synthetic flow + outlier spikes
        f_net = float(rng.normal(0.0, 5200.0))
        if i % 13 == 0:
            f_net += float(rng.choice([-1.0, 1.0]) * rng.uniform(11000.0, 18000.0))
        f_net_i = int(round(f_net))

        # Slight next-day drift conditional on prior-day flow (so script verifies positive/negative reporting)
        ret_open_gap = float(rng.normal(0.0, 0.0025))
        ret_intraday = float(rng.normal(0.0, 0.0065)) + 0.00000018 * prev_fnet
        step_mult = math.exp(ret_open_gap + ret_intraday)

        # Rollover mechanics near Sep 29
        if dt <= exp_u:
            days_to_u = (exp_u - dt).days
            if days_to_u <= 10:
                shift = int(max(0, 12000))
                oi_u = max(15000, oi_u - shift)
                oi_z += shift
            else:
                oi_u = max(80000, int(oi_u + rng.normal(0, 3500) + f_net_i * 0.25))
                oi_z = max(25000, int(oi_z + rng.normal(0, 1500)))
        else:
            oi_z = max(100000, int(oi_z + rng.normal(0, 3800) + f_net_i * 0.25))
            oi_h = max(20000, int(oi_h + rng.normal(0, 2000)))

        open_u = px_u * math.exp(ret_open_gap)
        px_u = open_u * math.exp(ret_intraday)
        open_z = px_z * math.exp(ret_open_gap)
        px_z = open_z * math.exp(ret_intraday)
        open_h = px_h * math.exp(ret_open_gap)
        px_h = open_h * math.exp(ret_intraday)

        if dt <= exp_u:
            fut_rows.append((dt_str, "S50U26", round(open_u, 1), round(max(open_u, px_u) + 2.5, 1),
                             round(min(open_u, px_u) - 2.5, 1), round(px_u, 1), round(px_u, 1),
                             int(abs(rng.normal(140000, 25000))), oi_u))
            fut_rows.append((dt_str, "S50Z26", round(open_z, 1), round(max(open_z, px_z) + 2.5, 1),
                             round(min(open_z, px_z) - 2.5, 1), round(px_z, 1), round(px_z, 1),
                             int(abs(rng.normal(45000, 15000))), oi_z))
            front_ser, front_px, front_dte = "S50U26", px_u, (exp_u - dt).days
        else:
            fut_rows.append((dt_str, "S50Z26", round(open_z, 1), round(max(open_z, px_z) + 2.5, 1),
                             round(min(open_z, px_z) - 2.5, 1), round(px_z, 1), round(px_z, 1),
                             int(abs(rng.normal(145000, 25000))), oi_z))
            fut_rows.append((dt_str, "S50H27", round(open_h, 1), round(max(open_h, px_h) + 2.5, 1),
                             round(min(open_h, px_h) - 2.5, 1), round(px_h, 1), round(px_h, 1),
                             int(abs(rng.normal(40000, 12000))), oi_h))
            front_ser, front_px, front_dte = "S50Z26", px_z, (exp_z - dt).days

        inv_rows.append((dt_str, f_net_i, max(0, 60000 + f_net_i), 60000,
                         int(rng.normal(0, 2200)), -f_net_i, 190000))

        # Options IV & skew evolve slightly with prior-day flow (negative flow slightly lifts IV/skew)
        atm_iv = float(np.clip(atm_iv + rng.normal(0, 0.0045) - 0.0000003 * prev_fnet, 0.09, 0.30))
        skew = float(np.clip(skew + rng.normal(0, 0.0025) - 0.00000018 * prev_fnet, -0.02, 0.08))
        atm_k = round(front_px / 25.0) * 25.0

        for k_off, otype, delta_val, iv_off in [
            (-50.0, "P", -0.25, skew),
            (0.0, "C", 0.50, 0.0),
            (0.0, "P", -0.50, 0.002),
            (50.0, "C", 0.25, -skew * 0.4),
        ]:
            k = atm_k + k_off
            oi_val = int(max(200, rng.normal(5000 if k_off == 0 else 6500, 1200)))
            greeks_rows.append((dt_str, front_ser, otype, k, front_dte, round(atm_iv + iv_off, 5), delta_val, oi_val))
            opts_rows.append((dt_str, front_ser, otype, k, oi_val, int(max(50, oi_val * 0.25))))

        log_rows.append((dt_str, round(front_px, 1), round(atm_iv, 5), round(front_px - 4.0, 1),
                         atm_k + 50.0, atm_k - 50.0, atm_k, "Synthetic"))
        bar_cnt = 185 if i == n_days - 5 else 355
        rv_val = float(np.clip(atm_iv * rng.uniform(0.75, 1.10), 0.06, 0.35))
        rv_rows.append((dt_str, round(rv_val, 5), bar_cnt))

        prev_fnet = float(f_net_i)

    return {
        "inv": pd.DataFrame(inv_rows, columns=["trade_date", "foreign_net", "foreign_long", "foreign_short", "inst_net", "local_net", "total_volume"]),
        "fut": pd.DataFrame(fut_rows, columns=["trade_date", "series", "open", "high", "low", "close", "settlement_price", "volume", "oi"]),
        "greeks": pd.DataFrame(greeks_rows, columns=["trade_date", "series", "option_type", "strike", "dte", "iv", "delta", "open_interest"]),
        "opts_oi": pd.DataFrame(opts_rows, columns=["trade_date", "series", "option_type", "strike", "oi", "volume"]),
        "log": pd.DataFrame(log_rows, columns=["trade_date", "futures_ref", "atm_iv", "gamma_flip", "call_wall", "put_wall", "max_pain", "foreign_regime"]),
        "rv": pd.DataFrame(rv_rows, columns=["trade_date", "rv_annualized", "bar_count"]),
    }, ["Running on synthetic deterministic fixture (--fixture); results validate script mechanics only, NOT live market edge."]


# =============================================================================
# Feature assembly & statistical tests
# =============================================================================

def _build_options_daily_features(
    front_df: pd.DataFrame,
    greeks_df: pd.DataFrame,
    opts_oi_df: pd.DataFrame,
    log_df: pd.DataFrame,
) -> pd.DataFrame:
    """Builds daily ATM IV, 25D/OTM skew (Put IV - Call IV), and Call/Put OI concentration."""
    if front_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    g_by_dt = {str(dt)[:10]: g for dt, g in greeks_df.groupby("trade_date")} if not greeks_df.empty else {}
    o_by_dt = {str(dt)[:10]: o for dt, o in opts_oi_df.groupby("trade_date")} if not opts_oi_df.empty else {}
    l_by_dt = {str(r["trade_date"])[:10]: r for _, r in log_df.iterrows()} if not log_df.empty else {}

    for _, f in front_df.iterrows():
        dt = str(f["trade_date"])[:10]
        f_ser = str(f["front_series"]).strip().upper()
        f_px = f["close_px"]

        atm_iv = np.nan
        skew_pc = np.nan
        put_call_oi_ratio = np.nan
        top_call_oi_share = np.nan
        top_put_oi_share = np.nan

        # Prefer eod_options_greeks for ATM IV & delta-based Skew
        if dt in g_by_dt:
            g = g_by_dt[dt].copy()
            g_ser = g["series"].astype(str).str.strip().str.upper()
            g_front = g[g_ser.str.endswith(f_ser[3:]) | (g_ser == f_ser)]
            if g_front.empty:
                g_front = g
            g_front = g_front[pd.to_numeric(g_front["iv"], errors="coerce").notna()].copy()
            if not g_front.empty and pd.notna(f_px):
                g_front["strike_f"] = pd.to_numeric(g_front["strike"], errors="coerce")
                g_front["iv_f"] = pd.to_numeric(g_front["iv"], errors="coerce")
                g_front["delta_f"] = pd.to_numeric(g_front["delta"], errors="coerce")
                g_front["otype"] = g_front["option_type"].astype(str).str.strip().str.upper()
                # Filter extreme outliers (>100% IV)
                g_front = g_front[(g_front["iv_f"] > 0.0) & (g_front["iv_f"] <= 1.0)]
                if not g_front.empty:
                    atm_row = g_front.iloc[(g_front["strike_f"] - float(f_px)).abs().argsort()[:1]].iloc[0]
                    atm_iv = float(atm_row["iv_f"])
                    puts = g_front[g_front["otype"] == "P"]
                    calls = g_front[g_front["otype"] == "C"]
                    p25 = puts[(puts["delta_f"] <= -0.15) & (puts["delta_f"] >= -0.35)]
                    c25 = calls[(calls["delta_f"] >= 0.15) & (calls["delta_f"] <= 0.35)]
                    if not p25.empty and not c25.empty:
                        skew_pc = float(p25["iv_f"].mean() - c25["iv_f"].mean())
                    else:
                        otm_p = puts[puts["strike_f"] < float(f_px)]
                        otm_c = calls[calls["strike_f"] > float(f_px)]
                        if not otm_p.empty and not otm_c.empty:
                            skew_pc = float(otm_p["iv_f"].mean() - otm_c["iv_f"].mean())

        if pd.isna(atm_iv) and dt in l_by_dt:
            val = pd.to_numeric(l_by_dt[dt].get("atm_iv"), errors="coerce")
            if pd.notna(val) and 0.0 < float(val) <= 1.0:
                atm_iv = float(val)

        # Put/Call OI ratio & concentration from eod_options_series (fallback to greeks.open_interest)
        src_oi = None
        if dt in o_by_dt:
            o = o_by_dt[dt].copy()
            o_ser = o["series"].astype(str).str.strip().str.upper()
            o_front = o[o_ser.str.endswith(f_ser[3:]) | (o_ser == f_ser)]
            if not o_front.empty:
                src_oi = o_front.assign(oi_f=pd.to_numeric(o_front["oi"], errors="coerce").fillna(0.0))
        elif dt in g_by_dt and "open_interest" in g_by_dt[dt].columns:
            g = g_by_dt[dt].copy()
            g_ser = g["series"].astype(str).str.strip().str.upper()
            g_front = g[g_ser.str.endswith(f_ser[3:]) | (g_ser == f_ser)]
            if not g_front.empty:
                src_oi = g_front.assign(oi_f=pd.to_numeric(g_front["open_interest"], errors="coerce").fillna(0.0))

        if src_oi is not None and not src_oi.empty:
            otypes = src_oi["option_type"].astype(str).str.strip().str.upper()
            c_oi = src_oi[otypes == "C"]["oi_f"]
            p_oi = src_oi[otypes == "P"]["oi_f"]
            sum_c = float(c_oi.sum())
            sum_p = float(p_oi.sum())
            if sum_c > 0:
                put_call_oi_ratio = sum_p / sum_c
                top_call_oi_share = float(c_oi.max() / sum_c)
            if sum_p > 0:
                top_put_oi_share = float(p_oi.max() / sum_p)

        rows.append({
            "trade_date": dt,
            "atm_iv": atm_iv,
            "skew_pc": skew_pc,
            "put_call_oi_ratio": put_call_oi_ratio,
            "top_call_oi_share": top_call_oi_share,
            "top_put_oi_share": top_put_oi_share,
        })
    return pd.DataFrame(rows)


def assemble_panel(
    data: Dict[str, pd.DataFrame],
    z_window: int = 20,
    z_threshold: float = 1.5,
    rollover_dte: int = 3,
) -> Tuple[pd.DataFrame, List[str]]:
    caveats: List[str] = [
        "eod_investor_types is aggregate across all Equity Index Futures (not series-specific), and has no foreign_oi column; "
        "ΔTotal OI from eod_futures_series is used as a proxy for ΔForeign OI.",
        "Forward returns use t -> t+1 alignment (strictly lagged flow_t predicting return_{t+1}). "
        "Same-day correlations suffer from simultaneity/endogeneity and are NOT included as predictive signals.",
        "Rollover/near-expiry windows (front_dte <= "
        f"{rollover_dte} or next_oi_pct >= 50%) mix roll trades with directional positioning.",
    ]

    inv_df = data["inv"].copy()
    fut_df = data["fut"].copy()
    if inv_df.empty or fut_df.empty:
        return pd.DataFrame(), caveats + ["Missing eod_investor_types or eod_futures_series data."]

    front_df = _pick_front_next_by_date(fut_df)
    if front_df.empty:
        return pd.DataFrame(), caveats + ["No valid quarterly S50 futures series matched expiry rules."]

    inv_df["trade_date"] = inv_df["trade_date"].astype(str).str[:10]
    inv_df["foreign_net"] = pd.to_numeric(inv_df["foreign_net"], errors="coerce")

    panel = pd.merge(front_df, inv_df[["trade_date", "foreign_net"]], on="trade_date", how="inner")
    panel = panel.sort_values("trade_date").reset_index(drop=True)

    # Options & RV joins
    opts_feat = _build_options_daily_features(front_df, data["greeks"], data["opts_oi"], data["log"])
    if not opts_feat.empty:
        panel = pd.merge(panel, opts_feat, on="trade_date", how="left")
    else:
        for col in ("atm_iv", "skew_pc", "put_call_oi_ratio", "top_call_oi_share", "top_put_oi_share"):
            panel[col] = np.nan

    rv_df = data["rv"].copy()
    if not rv_df.empty:
        rv_df["trade_date"] = rv_df["trade_date"].astype(str).str[:10]
        rv_df["rv_annualized"] = pd.to_numeric(rv_df["rv_annualized"], errors="coerce")
        rv_df["bar_count"] = pd.to_numeric(rv_df["bar_count"], errors="coerce")
        rv_df["rv_qualified"] = rv_df["bar_count"] >= 310
        panel = pd.merge(panel, rv_df[["trade_date", "rv_annualized", "bar_count", "rv_qualified"]], on="trade_date", how="left")
    else:
        panel["rv_annualized"] = np.nan
        panel["bar_count"] = np.nan
        panel["rv_qualified"] = False

    # Check series roll across t -> t+1 so close-to-close return isn't polluted by roll spread
    panel["series_changed_next"] = panel["front_series"] != panel["front_series"].shift(-1)
    panel["delta_total_oi"] = np.where(
        panel["front_series"] == panel["front_series"].shift(1),
        panel["front_oi"] - panel["front_oi"].shift(1),
        panel["total_s50_oi"] - panel["total_s50_oi"].shift(1),
    )

    # STRICT causal rolling Z-score (uses only data up to day t, min 5 obs)
    roll_mean = panel["foreign_net"].rolling(z_window, min_periods=5).mean()
    roll_std = panel["foreign_net"].rolling(z_window, min_periods=5).std(ddof=0)
    panel["flow_z"] = np.where(roll_std > 1e-9, (panel["foreign_net"] - roll_mean) / roll_std, np.nan)
    panel["abs_flow_z"] = panel["flow_z"].abs()

    # Forward returns (t+1), blanked across front_series contract roll boundaries
    next_close = panel["close_px"].shift(-1)
    next_open = panel["open_px"].shift(-1)
    panel["ret_cc_t1"] = np.where(
        (~panel["series_changed_next"]) & (panel["close_px"] > 0) & (next_close > 0),
        (next_close / panel["close_px"] - 1.0) * 100.0,
        np.nan,
    )
    panel["ret_oc_t1"] = np.where(
        (~panel["series_changed_next"]) & (next_open > 0) & (next_close > 0),
        (next_close / next_open - 1.0) * 100.0,
        np.nan,
    )

    # Forward options changes (t+1), in vol points (percentage points) for IV/Skew
    panel["d_atm_iv_t1_pts"] = np.where(
        ~panel["series_changed_next"],
        (panel["atm_iv"].shift(-1) - panel["atm_iv"]) * 100.0,
        np.nan,
    )
    panel["d_skew_t1_pts"] = np.where(
        ~panel["series_changed_next"],
        (panel["skew_pc"].shift(-1) - panel["skew_pc"]) * 100.0,
        np.nan,
    )
    panel["d_pc_oi_ratio_t1"] = np.where(
        ~panel["series_changed_next"],
        panel["put_call_oi_ratio"].shift(-1) - panel["put_call_oi_ratio"],
        np.nan,
    )
    panel["d_top_call_share_t1"] = np.where(
        ~panel["series_changed_next"],
        panel["top_call_oi_share"].shift(-1) - panel["top_call_oi_share"],
        np.nan,
    )
    panel["d_top_put_share_t1"] = np.where(
        ~panel["series_changed_next"],
        panel["top_put_oi_share"].shift(-1) - panel["top_put_oi_share"],
        np.nan,
    )

    # Regime flags
    panel["is_rollover"] = (panel["front_dte"] <= rollover_dte) | (panel["next_oi_pct"].fillna(0.0) >= 50.0)
    panel["is_outlier"] = panel["abs_flow_z"].fillna(0.0) >= z_threshold
    panel["regime"] = np.where(
        panel["is_rollover"],
        "rollover",
        np.where(panel["is_outlier"], "outlier_z", "normal"),
    )

    if panel["open_px"].isna().any():
        miss_open = int(panel["open_px"].isna().sum())
        caveats.append(f"open_px missing on {miss_open}/{len(panel)} days; open_to_close_t+1 excludes those rows.")
    if panel["d_atm_iv_t1_pts"].isna().all():
        caveats.append("No ATM IV history available; options spillover tests will have n=0.")
    if panel["d_skew_t1_pts"].isna().all():
        caveats.append("No delta/OTM Skew history available (requires eod_options_greeks).")

    return panel, caveats


def _pair_stats(x: pd.Series, y: pd.Series) -> Dict[str, Any]:
    sub = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    n = int(len(sub))
    if n < 5:
        return {"n": n, "pearson_r": None, "p_val": None, "hit_rate_pct": None, "mean_y_pos_x": None, "mean_y_neg_x": None, "verdict": "INSUFFICIENT_N"}

    xv = sub["x"].to_numpy(dtype=float)
    yv = sub["y"].to_numpy(dtype=float)
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        r_val, p_val = 0.0, 1.0
    elif scipy_stats is not None:
        r_raw, p_raw = scipy_stats.pearsonr(xv, yv)
        r_val, p_val = float(r_raw), float(p_raw)
    else:
        r_val = float(np.corrcoef(xv, yv)[0, 1])
        p_val = None

    nz = sub[sub["x"] != 0.0]
    hit_rate = float((np.sign(nz["x"]) == np.sign(nz["y"])).mean() * 100.0) if len(nz) else None
    mean_pos = float(sub[sub["x"] > 0]["y"].mean()) if (sub["x"] > 0).any() else None
    mean_neg = float(sub[sub["x"] < 0]["y"].mean()) if (sub["x"] < 0).any() else None

    if p_val is not None and p_val < 0.05 and abs(r_val) >= 0.15:
        verdict = "SIGNAL (p<0.05)"
    elif p_val is not None and p_val < 0.10 and abs(r_val) >= 0.12:
        verdict = "WEAK (p<0.10)"
    else:
        verdict = "NOISE / NULL"

    return {
        "n": n,
        "pearson_r": round(r_val, 4),
        "p_val": round(p_val, 4) if p_val is not None else None,
        "hit_rate_pct": round(hit_rate, 1) if hit_rate is not None else None,
        "mean_y_pos_x": round(mean_pos, 4) if mean_pos is not None else None,
        "mean_y_neg_x": round(mean_neg, 4) if mean_neg is not None else None,
        "verdict": verdict,
    }


def run_hypothesis_suite(panel: pd.DataFrame) -> Dict[str, Any]:
    if panel.empty:
        return {"futures": [], "regimes": [], "options": []}

    futures_tests = [
        ("Foreign Net -> ret_cc_t+1 (%)", "foreign_net", "ret_cc_t1"),
        ("Foreign Net -> open_to_close_t+1 (%)", "foreign_net", "ret_oc_t1"),
        ("ΔTotal OI (proxy) -> ret_cc_t+1 (%)", "delta_total_oi", "ret_cc_t1"),
        ("ΔTotal OI (proxy) -> open_to_close_t+1 (%)", "delta_total_oi", "ret_oc_t1"),
        ("Flow Z-score -> ret_cc_t+1 (%)", "flow_z", "ret_cc_t1"),
    ]
    futures_res = [{"test": name, **_pair_stats(panel[x], panel[y])} for name, x, y in futures_tests]

    regime_res = []
    for reg in ("normal", "outlier_z", "rollover"):
        sub = panel[panel["regime"] == reg]
        regime_res.append({
            "regime": reg,
            "target": "ret_cc_t+1 (%)",
            **_pair_stats(sub["foreign_net"], sub["ret_cc_t1"]),
        })
        regime_res.append({
            "regime": reg,
            "target": "open_to_close_t+1 (%)",
            **_pair_stats(sub["foreign_net"], sub["ret_oc_t1"]),
        })

    options_tests = [
        ("Foreign Net -> ΔATM_IV_t+1 (vol pts)", "foreign_net", "d_atm_iv_t1_pts"),
        ("|Flow Z| -> ΔATM_IV_t+1 (vol pts)", "abs_flow_z", "d_atm_iv_t1_pts"),
        ("Foreign Net -> ΔSkew(P-C)_t+1 (vol pts)", "foreign_net", "d_skew_t1_pts"),
        ("|Flow Z| -> ΔSkew(P-C)_t+1 (vol pts)", "abs_flow_z", "d_skew_t1_pts"),
        ("Foreign Net -> ΔPut/Call OI Ratio_t+1", "foreign_net", "d_pc_oi_ratio_t1"),
        ("Foreign Net -> ΔTop Call OI Share_t+1", "foreign_net", "d_top_call_share_t1"),
        ("Foreign Net -> ΔTop Put OI Share_t+1", "foreign_net", "d_top_put_share_t1"),
    ]
    options_res = [{"test": name, **_pair_stats(panel[x], panel[y])} for name, x, y in options_tests]

    return {
        "n_total_days": int(len(panel)),
        "date_range": [str(panel["trade_date"].iloc[0]), str(panel["trade_date"].iloc[-1])],
        "regime_counts": {k: int(v) for k, v in panel["regime"].value_counts().to_dict().items()},
        "futures": futures_res,
        "regimes": regime_res,
        "options": options_res,
    }


def _fmt_num(val: Optional[float], digits: int = 3) -> str:
    return "n/a" if val is None else f"{val:+.{digits}f}"


def print_report(results: Dict[str, Any], warnings: List[str], caveats: List[str]) -> None:
    print("=== Foreign Flow Hypothesis Testing (Read-Only Research) ===")
    if results.get("n_total_days"):
        dr = results["date_range"]
        print(f"Sample: n={results['n_total_days']} trading days ({dr[0]} .. {dr[1]}) | Regimes: {results['regime_counts']}")
    print()

    print("1) Futures Lead-Lag & Impact (t -> t+1)")
    print(f"{'Test':<44} {'n':>4} {'r':>8} {'p':>7} {'Hit%':>6} {'Mean(+)':>9} {'Mean(-)':>9}  Verdict")
    print("-" * 108)
    for row in results.get("futures", []):
        hr = "n/a" if row["hit_rate_pct"] is None else f"{row['hit_rate_pct']:5.1f}%"
        pv = "n/a" if row["p_val"] is None else f"{row['p_val']:.4f}"
        print(
            f"{row['test']:<44} {row['n']:>4} {_fmt_num(row['pearson_r'], 3):>8} {pv:>7} {hr:>6} "
            f"{_fmt_num(row['mean_y_pos_x'], 3):>9} {_fmt_num(row['mean_y_neg_x'], 3):>9}  {row['verdict']}"
        )

    print("\n2) Regime Splits (Foreign Net -> forward return)")
    print(f"{'Regime':<14} {'Target':<24} {'n':>4} {'r':>8} {'p':>7} {'Hit%':>6} {'Mean(+)':>9} {'Mean(-)':>9}  Verdict")
    print("-" * 108)
    for row in results.get("regimes", []):
        hr = "n/a" if row["hit_rate_pct"] is None else f"{row['hit_rate_pct']:5.1f}%"
        pv = "n/a" if row["p_val"] is None else f"{row['p_val']:.4f}"
        print(
            f"{row['regime']:<14} {row['target']:<24} {row['n']:>4} {_fmt_num(row['pearson_r'], 3):>8} {pv:>7} {hr:>6} "
            f"{_fmt_num(row['mean_y_pos_x'], 3):>9} {_fmt_num(row['mean_y_neg_x'], 3):>9}  {row['verdict']}"
        )

    print("\n3) Options Spillover (t -> t+1)")
    print(f"{'Test':<44} {'n':>4} {'r':>8} {'p':>7} {'Hit%':>6} {'Mean(+)':>9} {'Mean(-)':>9}  Verdict")
    print("-" * 108)
    for row in results.get("options", []):
        hr = "n/a" if row["hit_rate_pct"] is None else f"{row['hit_rate_pct']:5.1f}%"
        pv = "n/a" if row["p_val"] is None else f"{row['p_val']:.4f}"
        print(
            f"{row['test']:<44} {row['n']:>4} {_fmt_num(row['pearson_r'], 3):>8} {pv:>7} {hr:>6} "
            f"{_fmt_num(row['mean_y_pos_x'], 3):>9} {_fmt_num(row['mean_y_neg_x'], 3):>9}  {row['verdict']}"
        )

    if warnings:
        print("\nWarnings / Data Source Notes:")
        for w in warnings:
            print(f"  - {w}")

    print("\nMethodological Caveats:")
    for c in caveats:
        print(f"  - {c}")


def _configure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 (with replace fallback) for Windows cp874/cp1252 terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: Optional[List[str]] = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Read-only Foreign Flow Hypothesis Testing (tfex-quant-analytics)")
    parser.add_argument("--sqlite", help="Path to local SQLite DB (opened strictly read-only)")
    parser.add_argument("--fixture", action="store_true", help="Run on deterministic synthetic fixture (dry-run)")
    parser.add_argument("--lookback", type=int, default=250, help="Lookback trading days when querying DB")
    parser.add_argument("--z-window", type=int, default=20, help="Rolling window for causal Foreign Net Z-score")
    parser.add_argument("--z-threshold", type=float, default=1.5, help="Threshold for outlier_z regime")
    parser.add_argument("--rollover-dte", type=int, default=3, help="DTE <= N flagged as rollover regime")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of formatted table")
    args = parser.parse_args(argv)

    if args.fixture:
        data, warnings = build_synthetic_fixture(n_days=120, seed=42)
    elif args.sqlite:
        runner = _make_sqlite_runner(args.sqlite)
        data, warnings = load_from_db(runner, args.lookback)
    else:
        url = os.environ.get("TURSO_DATABASE_URL") or os.environ.get("TURSO_PIPELINE_URL")
        token = os.environ.get("TURSO_AUTH_TOKEN") or os.environ.get("TURSO_TOKEN")
        if url and token:
            runner = _make_turso_runner(url, token)
            data, warnings = load_from_db(runner, args.lookback)
        else:
            print("No Turso credentials found in environment; falling back to --fixture dry-run.", file=sys.stderr)
            data, warnings = build_synthetic_fixture(n_days=120, seed=42)

    panel, caveats = assemble_panel(
        data,
        z_window=args.z_window,
        z_threshold=args.z_threshold,
        rollover_dte=args.rollover_dte,
    )
    results = run_hypothesis_suite(panel)

    if args.json:
        payload = {"results": results, "warnings": warnings, "caveats": caveats}
        try:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        except UnicodeEncodeError:
            print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print_report(results, warnings, caveats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
