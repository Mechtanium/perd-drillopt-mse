"""Tests of the method module against the published table of the original."""

import math

import numpy as np
import pandas as pd
import pytest

import drillopt_mse as d

# The table of the original README for seed 42.
PUBLISHED = {
    "Shale": (24.0, 24.25, 1.0, 23.1, 7.0),
    "Sandstone": (32.0, 32.21, 0.7, 33.8, 6.4),
    "Limestone": (38.0, 38.13, 0.3, 47.5, 18.8),
    "Dolomite": (42.0, 42.18, 0.4, 61.6, 14.9),
    "Sandstone_Lower": (30.0, 30.30, 1.0, 33.2, 18.0),
}


@pytest.fixture(scope="module")
def table42():
    return d.recovery_table(42)


def test_the_published_founder_table_is_reproduced(table42):
    assert list(table42["formation"]) == list(PUBLISHED)
    for row in table42.itertuples(index=False):
        true, estimate, error, quad_error, gain = PUBLISHED[row.formation]
        assert row.true_founder_klbf == true
        assert row.estimated_founder_klbf == pytest.approx(estimate, abs=1e-9)
        assert row.error_pct == pytest.approx(error)
        assert row.quadratic_peak_error_pct == pytest.approx(quad_error)
        assert row.projected_rop_change_pct == pytest.approx(gain)


def test_the_hinge_beats_the_benchmarks_on_held_out_blocks(table42):
    best = table42[["holdout_rmse_linear", "holdout_rmse_quadratic", "holdout_rmse_mean"]].min(axis=1)
    assert (table42["holdout_rmse_hinge"] < best).all()
    # The generator adds ROP noise of 0.4 m/hr, the floor of any model.
    assert table42["holdout_rmse_hinge"].between(0.3, 0.55).all()


def test_fresh_seeds_keep_the_founder_error_small():
    for seed in (1000, 1001, 1002):
        t = d.recovery_table(seed)
        assert (t["regime"] == "founder_detected").all()
        assert t["error_pct"].abs().max() < 4.0
        assert (t["quadratic_peak_error_pct"].abs() > 15.0).all()


def test_read_log_accepts_mnemonics_and_adds_one_formation():
    df, _ = d.benchmark_log(42)
    text = df.drop(columns="formation").rename(columns={"depth": "DEPT", "wob": "SWOB"}).to_csv(index=False)
    log = d.read_log(text)
    assert {"depth", "wob", "rop", "rpm", "torque"} <= set(log.columns)
    assert set(log["formation"]) == {"All"}
    assert len(log) == len(df)


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("a,b\n1,2\n", "no column"),
        ("depth,rop,wob,rpm,torque\n1,2,3,4,5\n", "at least 30"),
    ],
)
def test_read_log_refuses_bad_tables(text, message):
    with pytest.raises(ValueError, match=message):
        d.read_log(text)


def test_a_log_without_wob_variation_gets_no_recommendation():
    gen = d.DrillingDataGenerator(random_seed=3)
    df = gen.generate_profile(add_founder_sweeps=False)
    reports = list(d.analyze_log(df, d.Settings(n_bootstrap=0)))
    assert {r.founder.regime for r in reports} == {"insufficient_wob_range"}
    assert all(r.plan.rop_gain_pct == 0 for r in reports)


def test_settings_are_checked():
    with pytest.raises(ValueError, match="safety_factor"):
        d.Settings(safety_factor=2.0).check()
    with pytest.raises(ValueError, match="block_m"):
        d.Settings(block_m=float("nan")).check()


def test_teale_matches_a_hand_calculation():
    area = math.pi / 4 * 8.5**2
    rop_ft = 20 / 0.3048
    expected = 30000 / area + 120 * math.pi * 120 * 12000 / (area * rop_ft)
    assert d.teale(30, 12000, 120, 20, 8.5) == pytest.approx(expected)


def test_quadratic_peak_of_a_parabola():
    w = np.linspace(0, 10, 50)
    assert d.quadratic_peak(w, -(w - 6) ** 2) == pytest.approx(6.0)
    assert math.isnan(d.quadratic_peak(w, w**2))
