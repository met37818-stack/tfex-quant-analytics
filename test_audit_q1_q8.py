"""Regression tests for audit findings Q1-Q8 in pre_market_radar.py."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import pre_market_radar as radar


def test_q1_safe_int_and_mixed_none_oi_dataframe():
    assert radar._safe_int(None) == 0
    assert radar._safe_int(float("nan")) == 0
    assert radar._safe_int(float("inf")) == 0
    assert radar._safe_int(np.nan) == 0
    assert radar._safe_int(True) == 0
    assert radar._safe_int("42") == 42
    assert radar._safe_int(15.0) == 15

    # Mixed int + None -> pandas coerces oi to float64 with np.nan
    df = pd.DataFrame(
        [
            {"symbol": "S50Z26C980", "option_type": "C", "strike": 980.0, "settlement_price": 12.0, "oi": 100},
            {"symbol": "S50Z26P980", "option_type": "P", "strike": 980.0, "settlement_price": 11.0, "oi": None},
        ]
    )
    assert np.isnan(df["oi"].iloc[1])
    res = radar.analyze_options_greeks_edge(
        pipeline_url="",
        auth_token="",
        trade_date="2026-12-15",
        front_series="S50Z26",
        futures_ref=980.0,
        thor_rate=0.015,
        T_front=10.0 / 365.0,
        front_opts_df=df,
    )
    assert res["records_count"] == 2


def test_q2_analyze_options_greeks_edge_recomputes_pde_theta():
    # Supply a stale/wrong theta (-99.0) from eod_options_greeks and verify PDE theta is recomputed
    fake_rows = [
        ("S50Z26C980", "C", 980.0, 0.20, 0.5, 0.01, -99.0, 0.8, -0.01, 0.001, 100),
        ("S50Z26P980", "P", 980.0, 0.20, -0.5, 0.01, -99.0, 0.8, -0.01, 0.001, 100),
    ]
    c_theta = radar.calculate_black76_greeks(980.0, 980.0, 10.0 / 365.0, 0.015, 0.20, "C")["theta"]
    p_theta = radar.calculate_black76_greeks(980.0, 980.0, 10.0 / 365.0, 0.015, 0.20, "P")["theta"]
    expected_atm_theta = abs((c_theta + p_theta) / 2.0)
    with patch.object(radar, "execute_turso_sql", return_value=([], fake_rows)):
        res = radar.analyze_options_greeks_edge(
            pipeline_url="https://example.turso.io",
            auth_token="tok",
            trade_date="2026-12-15",
            front_series="S50Z26",
            futures_ref=980.0,
            thor_rate=0.015,
            T_front=10.0 / 365.0,
        )
    assert res["atm_theta"] == pytest.approx(expected_atm_theta, rel=1e-6)


def test_q3_calculate_implied_vol_solves_deep_itm_and_deep_otm():
    T = 30.0 / 365.0
    r = 0.015
    disc = math.exp(-r * T)
    intrinsic_itm = disc * (1000.0 - 900.0)
    iv_itm = radar.calculate_implied_vol(intrinsic_itm + 5e-5, 1000.0, 900.0, T, r, "C")
    iv_otm = radar.calculate_implied_vol(1e-5, 900.0, 1200.0, T, r, "C")
    assert iv_itm is not None and iv_itm > 0
    assert iv_otm is not None and iv_otm > 0


def test_q4_q6_non_finite_T0_and_option_type_case():
    assert radar.black76_price(980.0, 950.0, 0.1, 0.015, float("nan"), "C") == 0.0
    # T < 0 should not anti-discount
    assert radar.black76_price(900.0, 880.0, -0.1, 0.015, 0.2, "C") == 20.0
    # Lowercase option_type normalized
    assert radar.black76_price(900.0, 880.0, 0.1, 0.015, 0.2, "c") == radar.black76_price(900.0, 880.0, 0.1, 0.015, 0.2, "C")

    g_nan = radar.calculate_black76_greeks(980.0, 950.0, 0.1, 0.015, float("nan"), "C")
    assert all(math.isfinite(v) and v == 0.0 for v in g_nan.values())

    g_t0_call = radar.calculate_black76_greeks(950.0, 900.0, 0.0, 0.015, 0.2, "C")
    g_t0_put = radar.calculate_black76_greeks(850.0, 900.0, 0.0, 0.015, 0.2, "p")
    assert g_t0_call["delta"] == 1.0
    assert g_t0_put["delta"] == -1.0


def test_q5_volume_profile_and_dashboard_nan_inf_hygiene(tmp_path, monkeypatch):
    prof = radar._aggregate_volume_profile_day(
        [
            ("2026-12-15 10:00:00", float("inf"), 100),
            ("2026-12-15 10:05:00", 980.0, float("inf")),
            ("2026-12-15 10:10:00", 980.0, 50),
        ]
    )
    assert prof == {980.0: 50.0}

    monkeypatch.chdir(tmp_path)
    res_df = pd.DataFrame(
        [{"strike": 980.0, "call_gex": 1.0, "put_gex": -0.5, "net_gex": 0.5, "net_gex_mb": 0.5, "call_oi": 10, "put_oi": 10, "total_oi": 20}]
    )
    html_path = radar.build_interactive_dashboard(
        trade_date="2026-12-15",
        futures_ref=980.0,
        front_series="S50Z26",
        next_series="S50H27",
        res_df=res_df,
        gamma_flip_cum=float("inf"),
        call_wall=1000.0,
        put_wall=960.0,
        max_pain=980.0,
        iv_df_front=pd.DataFrame(),
        iv_df_next=pd.DataFrame(),
        foreign_regime="Neutral",
        vol_time_series=[{"trade_date": "2026-12-15", "atm_iv": float("nan"), "rv_annualized": float("inf")}],
        write_public_index=False,
    )
    html = Path(html_path).read_text(encoding="utf-8")
    assert "<code>nan%" not in html.lower()
    assert "<code>inf%" not in html.lower()


def test_q7_q8_thor_fallback_and_test_mode_public_index_safety():
    src = Path(radar.__file__).read_text(encoding="utf-8")
    assert "r_rf_front, tenor_front = 0.015, \"FALLBACK\"" in src
    assert "write_public_index=False" in src
