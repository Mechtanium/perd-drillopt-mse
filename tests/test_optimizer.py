"""
Tests for the synthetic generator, founder point detection and the road map.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.generator import (
    DEFAULT_FORMATIONS,
    DrillingDataGenerator,
    generate_benchmark_files,
)
from src.data.loader import DrillingDataLoader
from src.optimizer.founder_point import FounderPointAnalyzer, FounderPointResult
from src.optimizer.road_map import RoadMapOptimizer
from src.optimizer.validation import founder_recovery_table


def _interval(wob, rop, rpm=120.0, torque=None, flow=550.0, depth0=2000.0):
    n = len(wob)
    return pd.DataFrame({
        "depth": np.linspace(depth0, depth0 + 0.2 * (n - 1), n),
        "wob": wob,
        "rop": rop,
        "rpm": np.full(n, rpm) if np.isscalar(rpm) else rpm,
        "torque": 2000.0 + 150.0 * np.asarray(wob) if torque is None else torque,
        "flow": np.full(n, flow),
    })


class TestDrillingDataGenerator:

    def test_profile_contains_only_raw_channels(self):
        df = DrillingDataGenerator(random_seed=123).generate_profile(
            start_depth_m=2000.0, end_depth_m=2100.0, depth_step_m=0.5)
        assert list(df.columns) == [
            "depth", "rop", "wob", "rpm", "torque", "flow", "spp", "gamma", "formation"]
        # No ground truth or derived quantities handed to the analysis code
        for leaked in ("ssi", "mse_psi", "ucs_psi", "founder_wob"):
            assert leaked not in df.columns
        assert len(df) == 201
        assert (np.diff(df["depth"]) > 0).all()
        for col in ("rop", "wob", "rpm", "torque", "flow", "spp", "gamma"):
            assert (df[col] > 0).all()

    def test_profile_is_reproducible(self):
        a = DrillingDataGenerator(random_seed=7).generate_profile(end_depth_m=2050.0)
        b = DrillingDataGenerator(random_seed=7).generate_profile(end_depth_m=2050.0)
        pd.testing.assert_frame_equal(a, b)

    def test_rop_response_is_linear_below_founder_and_flattens_above(self):
        gen = DrillingDataGenerator()
        wf = 30.0
        w = np.array([10.0, 20.0, 30.0, 33.0])
        r = gen.rop_wob_response(w, wf)
        slope_below = (r[2] - r[1]) / 10.0
        slope_above = (r[3] - r[2]) / 3.0
        assert np.isclose(r[1] - r[0], r[2] - r[1])          # linear below founder
        assert slope_above < 0.5 * slope_below                # much flatter above

    def test_surface_rpm_is_steady_on_depth_log(self):
        # A top drive holds surface RPM; stick-slip is not encoded in the depth log
        df = DrillingDataGenerator(random_seed=1).generate_profile()
        assert df["rpm"].std() < 3.0

    def test_torsional_window_stick_slip_physics(self):
        gen = DrillingDataGenerator(random_seed=3)
        dolomite = next(f for f in DEFAULT_FORMATIONS if f.name == "Dolomite")
        shale = next(f for f in DEFAULT_FORMATIONS if f.name == "Shale")

        hard_slow = gen.generate_torsional_time_window(80.0, 38.0, dolomite.friction_coeff)
        hard_fast = gen.generate_torsional_time_window(200.0, 38.0, dolomite.friction_coeff)
        soft = gen.generate_torsional_time_window(80.0, 22.0, shale.friction_coeff)

        def ssi(df):
            b = df["bit_rpm"]
            return (b.max() - b.min()) / (2 * b.mean())

        assert ssi(hard_slow) > 1.0          # bit stalls
        assert ssi(hard_fast) < 0.5          # higher RPM suppresses it
        assert ssi(soft) < 0.5               # low friction / WOB: no stick-slip
        # Surface RPM is constant in the model: SSI from surface RPM would be 0
        assert hard_slow["surface_rpm"].nunique() == 1
        # Uniform sampling at the requested rate
        assert np.allclose(np.diff(hard_slow["time_s"]), 1.0 / 50.0)

    def test_export_and_loader_roundtrip(self, tmp_path):
        gen = DrillingDataGenerator(random_seed=42)
        df = gen.generate_profile(start_depth_m=2000.0, end_depth_m=2050.0, depth_step_m=0.5)
        p_out, l_out = gen.export_dataset(df, tmp_path / "t.parquet", tmp_path / "t.las")

        df_pq = DrillingDataLoader.load_file(p_out)
        df_las = DrillingDataLoader.load_file(l_out)
        for col in ("depth", "rop", "wob", "rpm", "torque", "flow", "spp", "gamma"):
            assert np.allclose(df_pq[col], df[col])
            assert np.allclose(df_las[col], df[col])

    def test_generate_benchmark_files_reproducible(self, tmp_path):
        pq1, las1 = generate_benchmark_files(output_dir=tmp_path / "a", end_depth=2100.0)
        pq2, _ = generate_benchmark_files(output_dir=tmp_path / "b", end_depth=2100.0)
        assert las1.exists()
        pd.testing.assert_frame_equal(pd.read_parquet(pq1), pd.read_parquet(pq2))


class TestFounderPointAnalyzer:

    def test_hinge_recovers_known_breakpoint(self):
        # Known curve: linear up to 30 klbf, then slope drops to 10 % and rolls over
        rng = np.random.default_rng(42)
        w = rng.uniform(10.0, 45.0, 300)
        rop = np.where(w <= 30.0, 0.9 * (w - 3.0),
                       0.9 * 27.0 + 0.09 * (w - 30.0) - 0.02 * (w - 30.0) ** 2)
        df = _interval(w, rop + rng.normal(0, 0.4, w.size))

        res = FounderPointAnalyzer().analyze(df)
        assert res.regime == "founder_detected"
        assert abs(res.wob_founder - 30.0) < 1.0
        lo, hi = res.details["founder_ci_90_klbf"]
        assert lo <= res.wob_founder <= hi
        assert np.isclose(res.wob_recommended, round(res.wob_founder * 0.90, 2))
        assert res.fit_slope_above < 0.5 * res.fit_slope_below

    def test_linear_response_is_pre_founder(self):
        w = np.linspace(10.0, 25.0, 60)
        res = FounderPointAnalyzer().analyze(_interval(w, 0.8 * w + 2.0))
        assert res.regime == "pre_founder"
        assert np.isnan(res.wob_founder)
        assert res.wob_recommended == pytest.approx(res.wob_tested_range[1])
        assert res.d_rop_d_wob == pytest.approx(0.8, rel=1e-3)

    def test_no_response_is_post_founder(self):
        rng = np.random.default_rng(0)
        w = np.linspace(20.0, 40.0, 80)
        res = FounderPointAnalyzer().analyze(_interval(w, 15.0 + rng.normal(0, 0.5, w.size)))
        assert res.regime == "post_founder"
        assert np.isnan(res.wob_recommended)

    def test_constant_wob_has_no_founder(self):
        rng = np.random.default_rng(1)
        w = 25.0 + rng.normal(0, 0.5, 100)
        res = FounderPointAnalyzer().analyze(_interval(w, 20.0 + rng.normal(0, 0.5, 100)))
        assert res.regime == "insufficient_wob_range"
        assert np.isnan(res.wob_founder)

    def test_insufficient_samples(self):
        df = _interval([15.0, 16.0], [12.0, 13.0])
        res = FounderPointAnalyzer(min_samples=10).analyze(df)
        assert res.regime == "insufficient_data"
        assert np.isnan(res.wob_founder)

    def test_precomputed_columns_are_ignored(self):
        rng = np.random.default_rng(5)
        w = rng.uniform(10.0, 40.0, 200)
        df = _interval(w, np.minimum(w, 28.0) + rng.normal(0, 0.3, w.size))
        base = FounderPointAnalyzer().analyze(df)
        poisoned = df.assign(mse_psi=1.0, ssi=9.9)
        res = FounderPointAnalyzer().analyze(poisoned)
        assert res.wob_founder == base.wob_founder
        assert res.mse_at_founder == base.mse_at_founder

    def test_mixed_window_is_flagged(self):
        df = DrillingDataGenerator(random_seed=42).generate_profile(end_depth_m=2200.0)
        windows = FounderPointAnalyzer().analyze_depth_windows(df, window_size_m=50.0, step_m=50.0)
        assert any(r.formation == "mixed" for r in windows)
        assert any(r.formation == "Shale" for r in windows)

    def test_founder_recovery_per_lithology(self):
        """Founder recovered within 5 % in every formation of the benchmark (seed 42).

        The generator encodes the founder as the end of the linear ROP-WOB segment, so
        this validates the estimator on data that follow its assumptions, not the physics.
        """
        table = founder_recovery_table(random_seed=42)
        assert set(table["formation"]) == {f.name for f in DEFAULT_FORMATIONS}
        assert (table["regime"] == "founder_detected").all()
        assert (table["error_pct"].abs() < 5.0).all(), table.to_string()
        # Each estimate falls in the ordering of the true founders
        order_true = table.sort_values("true_founder_klbf")["formation"].tolist()
        order_est = table.sort_values("estimated_founder_klbf")["formation"].tolist()
        assert order_true == order_est
        # The data-derived ROP change agrees with the generator's noise-free response
        diff = (table["projected_rop_change_pct"] - table["noise_free_rop_change_pct"]).abs()
        assert (diff < 3.0).all(), table.to_string()


class TestRoadMapOptimizer:

    def test_no_gain_without_wob_exploration(self):
        rng = np.random.default_rng(2)
        n = 120
        df = _interval(25.0 + rng.normal(0, 0.4, n), 18.0 + rng.normal(0, 0.4, n))
        res = RoadMapOptimizer().optimize_interval(df)
        assert res.founder_regime == "insufficient_wob_range"
        assert not res.projection_available
        assert res.rop_gain_pct == 0.0
        assert res.hours_saved == 0.0
        assert res.cost_savings_usd == 0.0

    def test_projection_can_be_negative(self):
        # Operating at 22 klbf in a formation with founder at 18 klbf and a falling
        # response above it: the founder analysis says back off; supplying a result
        # that recommends more WOB must project a ROP loss, not a floor at baseline.
        rng = np.random.default_rng(4)
        w = rng.uniform(10.0, 30.0, 300)
        rop = np.where(w <= 18.0, w, 18.0 - 0.6 * (w - 18.0))
        df = _interval(w, rop + rng.normal(0, 0.2, w.size))
        fp = FounderPointAnalyzer().analyze(df)
        assert fp.regime == "founder_detected"
        forced = FounderPointResult(**{**fp.__dict__, "wob_recommended": 28.0})
        res = RoadMapOptimizer().optimize_interval(df, founder_result=forced)
        assert res.projection_available
        assert res.projected_rop_m_hr < res.baseline_rop_m_hr
        assert res.rop_gain_pct < 0
        assert res.hours_saved < 0
        assert res.cost_savings_usd < 0

    def test_time_and_cost_arithmetic(self):
        rng = np.random.default_rng(6)
        w = rng.uniform(10.0, 40.0, 400)
        rop = np.where(w <= 30.0, 0.5 * w, 15.0 + 0.02 * (w - 30.0))
        df = _interval(w, rop + rng.normal(0, 0.2, w.size))
        res = RoadMapOptimizer(default_day_rate_usd=60000.0).optimize_interval(df, section_length_m=100.0)
        assert res.drilling_depth_m == 100.0
        assert res.baseline_hours == pytest.approx(100.0 / res.baseline_rop_m_hr, abs=0.01)
        assert res.projected_hours == pytest.approx(100.0 / res.projected_rop_m_hr, abs=0.01)
        assert res.cost_savings_usd == pytest.approx(res.hours_saved * 2500.0, abs=15.0)
        assert res.recommended_wob_klbf <= res.wob_founder_limit_klbf

    def test_stick_slip_advisory_without_projected_ssi(self):
        rng = np.random.default_rng(8)
        w = rng.uniform(10.0, 40.0, 200)
        df = _interval(w, np.minimum(0.5 * w, 14.0) + rng.normal(0, 0.2, w.size))
        res = RoadMapOptimizer().optimize_interval(df, measured_ssi=0.85)
        assert res.measured_ssi == 0.85
        assert any("SSI" in a for a in res.advisories)
        assert not hasattr(res, "projected_ssi")
        assert RoadMapOptimizer().optimize_interval(df).measured_ssi is None

    def test_topdrive_torque_limiting(self):
        rng = np.random.default_rng(9)
        w = rng.uniform(10.0, 40.0, 300)
        df = _interval(w, 0.6 * w + rng.normal(0, 0.2, w.size), torque=20000.0 + 200.0 * w)
        opt = RoadMapOptimizer(topdrive_max_torque_ft_lbf=27000.0)
        res = opt.optimize_interval(df)
        assert res.estimated_torque_ft_lbf <= 0.95 * 27000.0 + 1.0
        assert any("torque" in a for a in res.advisories)

    def test_mixed_formations_rejected(self):
        df = DrillingDataGenerator(random_seed=42).generate_profile(end_depth_m=2200.0)
        with pytest.raises(ValueError, match="optimize_by_formation"):
            RoadMapOptimizer().optimize_interval(df)
        per_fm = RoadMapOptimizer().optimize_by_formation(df)
        assert set(per_fm) == {"Shale", "Sandstone"}
        assert per_fm["Sandstone"].wob_founder_limit_klbf > per_fm["Shale"].wob_founder_limit_klbf

    def test_wob_sensitivity_does_not_extrapolate(self):
        rng = np.random.default_rng(10)
        w = rng.uniform(15.0, 35.0, 300)
        df = _interval(w, 0.5 * w + rng.normal(0, 0.2, w.size))
        table = RoadMapOptimizer().build_wob_sensitivity(df, [20.0, 30.0, 50.0])
        assert np.isfinite(table.loc[0, "projected_rop_m_hr"])
        assert table.loc[1, "projected_rop_m_hr"] > table.loc[0, "projected_rop_m_hr"]
        assert np.isnan(table.loc[2, "projected_rop_m_hr"])
