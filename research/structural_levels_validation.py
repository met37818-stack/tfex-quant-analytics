#!/usr/bin/env python3
"""
Standalone offline read-only diagnostic script: Structural Levels Validation (tfex-quant-analytics).

NOT wired into live Telegram or HTML alerts.
Measures:
1. Pairwise Pearson & Spearman rank correlations among Call Wall, Put Wall, Gamma Flip, and Max Pain
   (overall, by DTE bucket, and rollover vs non-rollover).
2. Empirical touch/reversal vs breakout rate of S50 relative to each structural level
   (call_wall, put_wall, gamma_flip, max_pain) and Gamma regime (Positive vs Negative Gamma).

Supports:
  1. Live Turso HTTP pipeline (default when TURSO_DATABASE_URL + TURSO_AUTH_TOKEN are set)
  2. Local SQLite file opened strictly read-only (--sqlite path/to/db.sqlite)
  3. Deterministic synthetic fixture (--fixture) for dry-run / sandbox verification

Usage:
  python3 research/structural_levels_validation.py --fixture
  python3 research/structural_levels_validation.py --sqlite /path/to/tfex.db
  python3 research/structural_levels_validation.py --lookback 250 --json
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

_FORBIDDEN_SQL_PREFIXES = ("INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP", "REPLACE", "PRAGMA", "VACUUM")
_QUARTER_MONTH = {"H": 3, "M": 6, "U": 9, "Z": 12}


def _configure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 (with replace fallback) for Windows cp874/cp1252 terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _assert_read_only_sql(sql: str) -> None:
    first = sql.strip().split(None, 1)[0].upper() if sql.strip() else ""
    if first in _FORBIDDEN_SQL_PREFIXES or first not in ("SELECT", "WITH"):
        raise ValueError(f"Refusing non-read-only SQL statement starting with '{first}'")


def _make_sqlite_runner(db_path: str) -> Callable[[str, Optional[List[Any]]], Tuple[List[str], List[Tuple[Any, ...]]]]:
    uri = f"file:{os.path.abspath(db_path)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)

    def _run(sql: str, params: Optional[List[Any]] = None) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        _assert_read_only_sql(sql)
        cur = conn.execute(sql, params or [])
        cols = [d[0] for d in (cur.description or [])]
        return cols, cur.fetchall()

    return _run


def _make_turso_runner(url: str, token: str) -> Callable[[str, Optional[List[Any]]], Tuple[List[str], List[Tuple[Any, ...]]]]:
    if turso_execute_sql is None or turso_normalize_url is None:
        raise RuntimeError("tfex_common.turso is not installed; use --sqlite or --fixture.")
    pipeline_url = turso_normalize_url(url)

    def _run(sql: str, params: Optional[List[Any]] = None) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        _assert_read_only_sql(sql)
        cols, rows = turso_execute_sql(pipeline_url, token, sql, params or [])
        return list(cols or []), [tuple(r) for r in (rows or [])]

    return _run


def _dte_bucket(dte: Any) -> str:
    if dte is None or not math.isfinite(float(dte)):
        return "unknown"
    d = float(dte)
    if d <= 10:
        return "0-10d"
    if d <= 30:
        return "11-30d"
    if d <= 90:
        return "31-90d"
    return ">90d"


def _approx_expiry_date(series: str) -> Optional[datetime.date]:
    s = str(series or "").strip().upper()
    if len(s) != 6 or not s.startswith("S50") or s[3] not in _QUARTER_MONTH or not s[4:].isdigit():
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
    d = (datetime.date(year + 1, 1, 1) if month == 12 else datetime.date(year, month + 1, 1)) - datetime.timedelta(days=1)
    weekdays = []
    while len(weekdays) < 2:
        if d.weekday() < 5:
            weekdays.append(d)
        d -= datetime.timedelta(days=1)
    return weekdays[1]


def load_from_db(
    run_sql: Callable[[str, Optional[List[Any]]], Tuple[List[str], List[Tuple[Any, ...]]]],
    lookback_days: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    warnings: List[str] = []
    cols_log, rows_log = run_sql(
        """
        SELECT trade_date, futures_ref, atm_iv, gamma_flip, call_wall, put_wall, max_pain
        FROM analytics_premarket_log
        ORDER BY trade_date DESC
        LIMIT ?;
        """,
        [lookback_days],
    )
    log_df = pd.DataFrame(rows_log, columns=cols_log) if cols_log else pd.DataFrame()
    if log_df.empty:
        return pd.DataFrame(), pd.DataFrame(), ["analytics_premarket_log returned 0 rows."]

    log_df = log_df.sort_values("trade_date").reset_index(drop=True)
    min_dt = str(log_df["trade_date"].iloc[0])

    try:
        cols_fut, rows_fut = run_sql(
            """
            SELECT trade_date, series, open, high, low, close, settlement_price, oi
            FROM eod_futures_series
            WHERE series >= 'S50' AND series < 'S51' AND trade_date >= ?
            ORDER BY trade_date ASC;
            """,
            [min_dt],
        )
        fut_df = pd.DataFrame(rows_fut, columns=cols_fut) if cols_fut else pd.DataFrame()
    except Exception as exc:
        fut_df = pd.DataFrame()
        warnings.append(f"eod_futures_series unavailable: {exc}")

    return log_df, fut_df, warnings


def build_synthetic_fixture(n_days: int = 90, seed: int = 7) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    rng = np.random.default_rng(seed)
    start = datetime.date(2026, 8, 3)
    dates: List[datetime.date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += datetime.timedelta(days=1)

    log_rows = []
    fut_rows = []
    px = 980.0
    for dt in dates:
        dt_str = dt.isoformat()
        exp_u = datetime.date(2026, 9, 29)
        exp_z = datetime.date(2026, 12, 29)
        ser = "S50U26" if dt <= exp_u else "S50Z26"
        exp = exp_u if dt <= exp_u else exp_z
        dte = (exp - dt).days

        atm_k = round(px / 25.0) * 25.0
        cw = atm_k + float(rng.choice([25.0, 50.0]))
        pw = atm_k - float(rng.choice([25.0, 50.0]))
        mp = atm_k + float(rng.choice([-25.0, 0.0, 25.0]))
        gf = px + float(rng.normal(-4.0, 12.0))

        # Next day OHLC range
        move = float(rng.normal(0.0, 6.5))
        op = px + float(rng.normal(0.0, 2.0))
        cl = op + move
        hi = max(op, cl) + abs(float(rng.normal(3.5, 2.0)))
        lo = min(op, cl) - abs(float(rng.normal(3.5, 2.0)))

        oi_front = 30000 if dte <= 3 else 180000
        fut_rows.append((dt_str, ser, round(op, 1), round(hi, 1), round(lo, 1), round(cl, 1), round(cl, 1), oi_front))
        log_rows.append((dt_str, round(px, 1), round(float(rng.uniform(0.11, 0.16)), 4),
                         round(gf, 1), cw, pw, mp))
        px = cl

    log_df = pd.DataFrame(log_rows, columns=["trade_date", "futures_ref", "atm_iv", "gamma_flip", "call_wall", "put_wall", "max_pain"])
    fut_df = pd.DataFrame(fut_rows, columns=["trade_date", "series", "open", "high", "low", "close", "settlement_price", "oi"])
    return log_df, fut_df, ["Running on synthetic deterministic fixture (--fixture); results validate script mechanics only, NOT live market edge."]


def assemble_panel(log_df: pd.DataFrame, fut_df: pd.DataFrame) -> pd.DataFrame:
    if log_df.empty:
        return pd.DataFrame()
    df = log_df.copy()
    df["trade_date"] = df["trade_date"].astype(str).str[:10]
    for col in ("futures_ref", "atm_iv", "gamma_flip", "call_wall", "put_wall", "max_pain"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Join front-series OHLC + DTE from eod_futures_series if available
    if not fut_df.empty:
        f_rows = []
        for dt_str, grp in fut_df.groupby("trade_date", sort=True):
            try:
                dt = datetime.date.fromisoformat(str(dt_str)[:10])
            except ValueError:
                continue
            cand = []
            for _, r in grp.iterrows():
                exp = _approx_expiry_date(str(r["series"]))
                if exp is not None and exp >= dt:
                    cand.append((exp, r))
            if not cand:
                continue
            cand.sort(key=lambda x: x[0])
            exp_f, rf = cand[0]
            total_oi = sum(float(x[1]["oi"] or 0.0) for x in cand)
            next_oi_pct = (float(cand[1][1]["oi"] or 0.0) / total_oi * 100.0) if (len(cand) >= 2 and total_oi > 0) else 0.0
            f_rows.append({
                "trade_date": str(dt_str)[:10],
                "front_series": str(rf["series"]).strip().upper(),
                "dte": (exp_f - dt).days,
                "is_rollover": ((exp_f - dt).days <= 3) or (next_oi_pct >= 50.0),
                "high_px": pd.to_numeric(rf.get("high"), errors="coerce"),
                "low_px": pd.to_numeric(rf.get("low"), errors="coerce"),
                "close_px": pd.to_numeric(rf.get("close"), errors="coerce"),
                "sett_px": pd.to_numeric(rf.get("settlement_price"), errors="coerce"),
            })
        f_df = pd.DataFrame(f_rows)
        df = pd.merge(df, f_df, on="trade_date", how="left")
    else:
        df["front_series"] = "UNKNOWN"
        df["dte"] = np.nan
        df["is_rollover"] = False
        df["high_px"] = np.nan
        df["low_px"] = np.nan
        df["close_px"] = df["futures_ref"]
        df["sett_px"] = df["futures_ref"]

    df = df.sort_values("trade_date").reset_index(drop=True)
    df["dte_bucket"] = df["dte"].apply(_dte_bucket)
    df["gamma_regime"] = np.where(
        df["gamma_flip"].isna(),
        "unknown",
        np.where(df["futures_ref"] >= df["gamma_flip"], "positive", "negative"),
    )
    df["next_high"] = df["high_px"].shift(-1)
    df["next_low"] = df["low_px"].shift(-1)
    df["next_close"] = df["close_px"].shift(-1).fillna(df["sett_px"].shift(-1))
    return df


def _previous_quarterly_series(series: str) -> Optional[str]:
    """Return the immediately preceding quarterly S50[HMUZ]YY contract code, or None."""
    s = str(series or "").strip().upper()
    if len(s) != 6 or not s.startswith("S50") or s[3] not in _QUARTER_MONTH or not s[4:].isdigit():
        return None
    order = ("H", "M", "U", "Z")
    idx = order.index(s[3])
    yr = int(s[4:])
    if idx == 0:
        return f"S50{order[-1]}{(yr - 1) % 100:02d}"
    return f"S50{order[idx - 1]}{yr:02d}"


def filter_front_month_window(
    panel: pd.DataFrame,
    target_series: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Restrict validation strictly to sessions when each series acted as the active
    front-month (excluding deferred/next-series trading before the prior contract expired).
    Recomputes next-day OHLC targets inside the filtered window so the final expiry
    session never leaks next-series prices via shift(-1).
    """
    total_db_sessions = int(len(panel)) if panel is not None else 0
    if panel is None or panel.empty:
        return pd.DataFrame(), {
            "window_mode": "front_month" if target_series else "all_front_months",
            "total_db_sessions": total_db_sessions,
            "front_month_sessions": 0,
            "rollover_sessions": 0,
            "excluded_other_series_sessions": total_db_sessions,
            "prev_series_expiry": None,
            "series_expiry": None,
        }

    norm_target = str(target_series).strip().upper() if target_series else None
    if norm_target:
        prev_ser = _previous_quarterly_series(norm_target)
        prev_exp = _approx_expiry_date(prev_ser) if prev_ser else None
        ser_exp = _approx_expiry_date(norm_target)

        sub = panel.copy()
        ser_col = sub["front_series"].astype(str).str.strip().str.upper()
        mask = ser_col == norm_target
        if prev_exp is not None:
            mask = mask & (sub["trade_date"].astype(str).str[:10] > prev_exp.isoformat())
        if ser_exp is not None:
            mask = mask & (sub["trade_date"].astype(str).str[:10] <= ser_exp.isoformat())

        sub = sub[mask].sort_values("trade_date").reset_index(drop=True)
        # Recompute next-session columns inside the single-series front-month window
        if not sub.empty:
            sub["next_high"] = sub["high_px"].shift(-1)
            sub["next_low"] = sub["low_px"].shift(-1)
            sub["next_close"] = sub["close_px"].shift(-1).fillna(sub["sett_px"].shift(-1))

        roll_n = int(sub["is_rollover"].fillna(False).sum()) if (not sub.empty and "is_rollover" in sub.columns) else 0
        meta = {
            "window_mode": "front_month",
            "total_db_sessions": total_db_sessions,
            "front_month_sessions": int(len(sub)),
            "rollover_sessions": roll_n,
            "excluded_other_series_sessions": max(0, total_db_sessions - int(len(sub))),
            "prev_series_expiry": prev_exp.isoformat() if prev_exp else None,
            "series_expiry": ser_exp.isoformat() if ser_exp else None,
        }
        return sub, meta

    sub = panel.sort_values("trade_date").reset_index(drop=True)
    roll_n = int(sub["is_rollover"].fillna(False).sum()) if "is_rollover" in sub.columns else 0
    return sub, {
        "window_mode": "all_front_months",
        "total_db_sessions": total_db_sessions,
        "front_month_sessions": int(len(sub)),
        "rollover_sessions": roll_n,
        "excluded_other_series_sessions": 0,
        "prev_series_expiry": None,
        "series_expiry": None,
    }


def _corr_pair(x: pd.Series, y: pd.Series) -> Dict[str, Any]:
    sub = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    n = int(len(sub))
    if n < 5 or sub["x"].std() < 1e-12 or sub["y"].std() < 1e-12:
        return {"n": n, "pearson_r": None, "spearman_rho": None}
    p_r = float(sub["x"].corr(sub["y"], method="pearson"))
    s_rho = float(sub["x"].corr(sub["y"], method="spearman"))
    return {"n": n, "pearson_r": round(p_r, 4), "spearman_rho": round(s_rho, 4)}


def _level_effectiveness(df: pd.DataFrame, level_col: str, kind: str, tol_pts: float = 2.0) -> Dict[str, Any]:
    """
    Evaluate next-day touch/reversal vs breakout for a level.
    - resistance (call_wall): touched if next_high >= lvl - tol; reversal if next_close < lvl; breakout if next_close > lvl + tol.
    - support (put_wall): touched if next_low <= lvl + tol; reversal if next_close > lvl; breakout if next_close < lvl - tol.
    - magnet (gamma_flip, max_pain): touched if next_low - tol <= lvl <= next_high + tol; mean abs dist change.
    """
    sub = df.dropna(subset=[level_col, "futures_ref", "next_close"]).copy()
    if sub.empty:
        return {"n": 0, "touched": 0, "reversal_rate_pct": None, "breakout_rate_pct": None}

    lvl = sub[level_col].to_numpy(dtype=float)
    nh = sub["next_high"].fillna(sub["next_close"]).to_numpy(dtype=float)
    nl = sub["next_low"].fillna(sub["next_close"]).to_numpy(dtype=float)
    nc = sub["next_close"].to_numpy(dtype=float)

    if kind == "resistance":
        touched = nh >= (lvl - tol_pts)
        reversals = touched & (nc < lvl)
        breakouts = touched & (nc > lvl + tol_pts)
    elif kind == "support":
        touched = nl <= (lvl + tol_pts)
        reversals = touched & (nc > lvl)
        breakouts = touched & (nc < lvl - tol_pts)
    else:
        touched = (nl - tol_pts <= lvl) & (lvl <= nh + tol_pts)
        f0 = sub["futures_ref"].to_numpy(dtype=float)
        reversals = touched & (np.abs(nc - lvl) < np.abs(f0 - lvl))
        breakouts = touched & (np.abs(nc - lvl) > np.abs(f0 - lvl) + tol_pts)

    n_touch = int(touched.sum())
    return {
        "n": int(len(sub)),
        "touched": n_touch,
        "reversal_rate_pct": round(float(reversals.sum() / n_touch * 100.0), 1) if n_touch else None,
        "breakout_rate_pct": round(float(breakouts.sum() / n_touch * 100.0), 1) if n_touch else None,
    }


def analyze(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"n_sessions": 0, "correlations": {}, "by_dte": {}, "effectiveness": {}, "by_gamma_regime": {}}

    levels = ["call_wall", "put_wall", "gamma_flip", "max_pain"]
    pairs = [(levels[i], levels[j]) for i in range(len(levels)) for j in range(i + 1, len(levels))]

    corrs = {f"{a} vs {b}": _corr_pair(df[a], df[b]) for a, b in pairs}
    by_dte = {}
    for bucket, grp in df.groupby("dte_bucket"):
        by_dte[str(bucket)] = {
            "n": int(len(grp)),
            "cw_vs_gf": _corr_pair(grp["call_wall"], grp["gamma_flip"]),
            "cw_vs_mp": _corr_pair(grp["call_wall"], grp["max_pain"]),
            "pw_vs_mp": _corr_pair(grp["put_wall"], grp["max_pain"]),
        }

    roll_split = {
        "rollover": int(df["is_rollover"].fillna(False).sum()),
        "non_rollover": int((~df["is_rollover"].fillna(False)).sum()),
    }

    eff = {
        "call_wall": _level_effectiveness(df, "call_wall", "resistance"),
        "put_wall": _level_effectiveness(df, "put_wall", "support"),
        "gamma_flip": _level_effectiveness(df, "gamma_flip", "magnet"),
        "max_pain": _level_effectiveness(df, "max_pain", "magnet"),
    }

    by_gamma = {}
    for reg in ("positive", "negative"):
        sub = df[df["gamma_regime"] == reg]
        if sub.empty:
            continue
        by_gamma[reg] = {
            "n": int(len(sub)),
            "call_wall": _level_effectiveness(sub, "call_wall", "resistance"),
            "put_wall": _level_effectiveness(sub, "put_wall", "support"),
        }

    return {
        "n_sessions": int(len(df)),
        "date_range": [str(df["trade_date"].iloc[0]), str(df["trade_date"].iloc[-1])],
        "rollover_split": roll_split,
        "correlations": corrs,
        "by_dte": by_dte,
        "effectiveness": eff,
        "by_gamma_regime": by_gamma,
    }


def print_report(res: Dict[str, Any], warnings: List[str]) -> None:
    print("=== Structural Levels Validation (Offline Read-Only Diagnostic) ===")
    if not res.get("n_sessions"):
        print("No historical sessions available.")
        for w in warnings:
            print(f"  - {w}")
        return

    dr = res["date_range"]
    w_mode = res.get("window_mode")
    if w_mode:
        print(
            f"Window: {w_mode} | front_month={res.get('front_month_sessions', res['n_sessions'])} "
            f"/ total_db={res.get('total_db_sessions', res['n_sessions'])} "
            f"(rollover={res.get('rollover_sessions', res['rollover_split'].get('rollover', 0))})"
        )
    print(f"Sessions: n={res['n_sessions']} ({dr[0]} .. {dr[1]}) | Rollover split: {res['rollover_split']}\n")

    print("1) Pairwise Level Correlations (Pearson r / Spearman rho)")
    for k, v in res["correlations"].items():
        print(f"  {k:<26} n={v['n']:>3}  r={v['pearson_r']}  rho={v['spearman_rho']}")

    print("\n2) DTE Bucket Summary")
    for bucket, info in res["by_dte"].items():
        print(f"  {bucket:<8} n={info['n']:>3} | CW-GF r={info['cw_vs_gf']['pearson_r']} | CW-MP r={info['cw_vs_mp']['pearson_r']} | PW-MP r={info['pw_vs_mp']['pearson_r']}")

    print("\n3) Touch / Reversal vs Breakout Rate (next session, ±2.0 pt tolerance)")
    for lvl, v in res["effectiveness"].items():
        print(f"  {lvl:<12} n={v['n']:>3}  touched={v['touched']:>3}  reversal={v['reversal_rate_pct']}%  breakout={v['breakout_rate_pct']}%")

    if res["by_gamma_regime"]:
        print("\n4) Split by Gamma Regime")
        for reg, info in res["by_gamma_regime"].items():
            cw = info["call_wall"]
            pw = info["put_wall"]
            print(f"  {reg:<9} n={info['n']:>3} | CW rev={cw['reversal_rate_pct']}% brk={cw['breakout_rate_pct']}% (t={cw['touched']}) | PW rev={pw['reversal_rate_pct']}% brk={pw['breakout_rate_pct']}% (t={pw['touched']})")

    if warnings:
        print("\nNotes / Warnings:")
        for w in warnings:
            print(f"  - {w}")


def detect_expired_unvalidated_series(
    ref_date: datetime.date,
    reports_dir: str = "research/reports",
    max_age_days: int = 45,
) -> Optional[str]:
    """
    Check recent quarterly S50[HMUZ]YY contracts with ZERO DB queries.
    Returns the most recently expired series code if (ref_date > expiry_date),
    (ref_date - expiry_date).days <= max_age_days, and
    <reports_dir>/<SERIES>_validation.json does not yet exist; else None.
    """
    month_codes = ((3, "H"), (6, "M"), (9, "U"), (12, "Z"))
    candidates: List[Tuple[datetime.date, str]] = []
    for yr in (ref_date.year - 1, ref_date.year):
        for month, code in month_codes:
            series = f"S50{code}{str(yr)[-2:]}"
            exp = _approx_expiry_date(series)
            if exp is None:
                continue
            age = (ref_date - exp).days
            if 0 < age <= max_age_days:
                candidates.append((exp, series))

    if not candidates:
        return None

    # Prefer the most recently expired contract
    candidates.sort(key=lambda x: x[0], reverse=True)
    for _, series in candidates:
        report_path = os.path.join(reports_dir, f"{series}_validation.json")
        if not os.path.exists(report_path):
            return series
    return None


def is_committable_report(path: str) -> bool:
    """
    Validate that a generated validation JSON artifact is non-empty, live (not fixture/synthetic),
    and safe to commit to research/reports/.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    if str(data.get("source", "")).strip().lower() == "fixture":
        return False
    warnings = data.get("warnings") or []
    if any(("fixture" in str(w).lower()) or ("synthetic" in str(w).lower()) for w in warnings):
        return False
    results = data.get("results")
    if not isinstance(results, dict):
        return False
    n_sessions = results.get("n_sessions")
    return isinstance(n_sessions, int) and n_sessions > 0


def main(argv: Optional[List[str]] = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Offline structural levels validation (read-only)")
    parser.add_argument("--sqlite", help="Path to local SQLite DB (read-only)")
    parser.add_argument("--fixture", action="store_true", help="Run on deterministic synthetic fixture")
    parser.add_argument("--lookback", type=int, default=250, help="Lookback sessions")
    parser.add_argument("--series", help="Optional quarterly series filter (e.g. S50Z26)")
    parser.add_argument("--output", help="Optional path to write JSON validation report artifact")
    parser.add_argument("--json", action="store_true", help="Output JSON to stdout")
    parser.add_argument("--detect-expired", action="store_true", help="Zero-DB-query mode: print latest expired unvalidated S50 series or nothing")
    parser.add_argument("--ref-date", help="Optional YYYY-MM-DD reference date for --detect-expired (defaults to today ICT)")
    parser.add_argument("--reports-dir", default="research/reports", help="Directory containing <SERIES>_validation.json files")
    parser.add_argument("--max-age-days", type=int, default=45, help="Max days after expiry to auto-detect unvalidated series")
    parser.add_argument("--verify-committable", help="Exit 0 iff the given JSON report is non-empty and non-fixture")
    args = parser.parse_args(argv)

    if args.verify_committable:
        return 0 if is_committable_report(args.verify_committable) else 1

    if args.detect_expired:
        if args.ref_date:
            ref_dt = datetime.date.fromisoformat(args.ref_date)
        else:
            ref_dt = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).date()
        due_series = detect_expired_unvalidated_series(
            ref_date=ref_dt,
            reports_dir=args.reports_dir,
            max_age_days=args.max_age_days,
        )
        if due_series:
            print(due_series)
        return 0

    if args.fixture:
        log_df, fut_df, warnings = build_synthetic_fixture()
        used_source = "fixture"
    elif args.sqlite:
        runner = _make_sqlite_runner(args.sqlite)
        log_df, fut_df, warnings = load_from_db(runner, args.lookback)
        used_source = "sqlite"
    else:
        url = os.environ.get("TURSO_DATABASE_URL") or os.environ.get("TURSO_PIPELINE_URL")
        token = os.environ.get("TURSO_AUTH_TOKEN") or os.environ.get("TURSO_TOKEN")
        if url and token:
            runner = _make_turso_runner(url, token)
            log_df, fut_df, warnings = load_from_db(runner, args.lookback)
            used_source = "turso"
        else:
            print("No Turso credentials found in environment; falling back to --fixture dry-run.", file=sys.stderr)
            log_df, fut_df, warnings = build_synthetic_fixture()
            used_source = "fixture"

    panel = assemble_panel(log_df, fut_df)
    target_series = str(args.series).strip().upper() if args.series else None
    panel, window_meta = filter_front_month_window(panel, target_series=target_series)
    if target_series and panel.empty:
        warnings.append(f"No front-month sessions matched --series {target_series}.")

    res = analyze(panel)
    res.update({
        "window_mode": window_meta["window_mode"],
        "total_db_sessions": window_meta["total_db_sessions"],
        "front_month_sessions": window_meta["front_month_sessions"],
        "rollover_sessions": window_meta["rollover_sessions"],
    })
    payload = {
        "series": target_series or "ALL",
        "window_mode": window_meta["window_mode"],
        "total_db_sessions": window_meta["total_db_sessions"],
        "front_month_sessions": window_meta["front_month_sessions"],
        "rollover_sessions": window_meta["rollover_sessions"],
        "excluded_other_series_sessions": window_meta["excluded_other_series_sessions"],
        "generated_at_bkk": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S"),
        "source": used_source,
        "results": res,
        "warnings": warnings,
    }

    if args.output:
        out_path = os.path.abspath(args.output)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, out_path)
        print(f"[VALIDATION] Report written to {out_path}", file=sys.stderr)

    if args.json:
        try:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        except UnicodeEncodeError:
            print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print_report(res, warnings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
