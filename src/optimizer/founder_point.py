"""
Founder Point Detection
=======================
Dupriest and Koederitz (2005) describe the founder point as the WOB at which the
ROP response stops being linear: below it, ROP rises in proportion to WOB at a
roughly constant MSE (efficient cutting); above it, additional WOB buys much less
ROP and MSE climbs (bit balling, bottom-hole balling, vibrations, etc.).

This module follows that definition. Within one interval (one formation, or one
depth window) it fits ROP versus WOB with:

1. a straight line, and
2. a continuous two-segment ("hinge") line with a breakpoint searched on a grid:
   ROP = c + s1 * WOB + (s2 - s1) * max(0, WOB - W_b).

The founder is reported at the breakpoint W_b only when the hinge is a significantly
better fit than the line (F-test on the SSE reduction) and the slope above the break
is below ``slope_drop_ratio`` times the slope below it. Otherwise the interval is
classified as ``pre_founder`` (linear response over the tested range: the founder is
above the highest WOB tested; requires a linear slope with t > 3) or ``post_founder``
(ROP does not increase significantly with WOB over the tested range). The tested range
is the 5th-95th percentile of WOB; ranges narrower than ``min_wob_span_klbf`` are
reported as ``insufficient_wob_range``. A residual bootstrap gives a 90 % interval for
W_b (its resolution is limited by the breakpoint grid).

Notes:
- ROP can be normalized to the interval's median RPM (assuming ROP proportional to
  RPM) so that small RPM changes do not distort the WOB response.
- MSE is always recomputed from WOB, torque, RPM and ROP (Teale, 1965); columns with
  precomputed MSE or SSI are ignored. Off-bottom torque is approximated by the zero-WOB
  intercept of torque vs WOB and subtracted. MSE below/above the breakpoint is
  reported as a diagnostic, not used in the decision.
- The F threshold and the slope-drop ratio are this project's choices, not values
  taken from the literature.

References:
- Dupriest, F.E., & Koederitz, W.L. (2005). Maximizing Drill Rates with Real-Time
  Surveillance of Mechanical Specific Energy. SPE/IADC 92194.
- Teale, R. (1965). The Concept of Specific Energy in Rock Drilling.

Author: Tiago Meilan
Project: DrillOpt-Engine
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

REGIMES = (
    "founder_detected",
    "pre_founder",
    "post_founder",
    "insufficient_wob_range",
    "insufficient_data",
)


@dataclass
class FounderPointResult:
    """Outcome of founder point analysis on one interval.

    ``fit_*`` fields describe the fitted ROP(WOB) model (hinge if a founder was
    detected, straight line otherwise) and are used by ``predict_rop``. They are NaN
    when no model was fitted.
    """
    wob_founder: float
    wob_recommended: float
    rop_at_founder: float
    rop_at_recommended: float
    mse_at_founder: float
    confidence_score: float       # R^2 of the selected ROP(WOB) model, not a probability
    regime: str                   # one of REGIMES
    d_rop_d_wob: float            # Model slope at the recommended WOB (m/hr per klbf)
    wob_tested_range: Tuple[float, float]
    depth_interval: Tuple[float, float]
    formation: Optional[str] = None
    fit_intercept: float = float("nan")
    fit_slope_below: float = float("nan")
    fit_slope_above: float = float("nan")
    fit_breakpoint: float = float("nan")
    details: Dict[str, Any] = field(default_factory=dict)

    def predict_rop(self, wob: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Evaluates the fitted ROP(WOB) model (NaN outside the tested WOB range)."""
        w = np.asarray(wob, dtype=float)
        if np.isnan(self.fit_intercept):
            out = np.full_like(w, np.nan)
        else:
            bp = self.fit_breakpoint if not np.isnan(self.fit_breakpoint) else np.inf
            out = (
                self.fit_intercept
                + self.fit_slope_below * w
                + (self.fit_slope_above - self.fit_slope_below) * np.maximum(0.0, w - bp)
            )
            lo, hi = self.wob_tested_range
            out = np.where((w >= lo - 1e-9) & (w <= hi + 1e-9), out, np.nan)
        return float(out) if out.ndim == 0 else out


def _nan_result(regime: str, d_min: float, d_max: float, fm: Optional[str],
                w_range: Tuple[float, float], reason: str) -> FounderPointResult:
    return FounderPointResult(
        wob_founder=float("nan"),
        wob_recommended=float("nan"),
        rop_at_founder=float("nan"),
        rop_at_recommended=float("nan"),
        mse_at_founder=float("nan"),
        confidence_score=0.0,
        regime=regime,
        d_rop_d_wob=float("nan"),
        wob_tested_range=w_range,
        depth_interval=(d_min, d_max),
        formation=fm,
        details={"reason": reason},
    )


class FounderPointAnalyzer:
    """Founder point detector based on hinge (two-segment) regression of ROP on WOB."""

    def __init__(
        self,
        bit_diameter_in: float = 8.5,
        safety_factor: float = 0.90,
        min_wob_span_klbf: float = 4.0,
        min_samples: int = 15,
        f_threshold: float = 10.0,
        slope_drop_ratio: float = 0.5,
        n_grid: int = 120,
        n_bootstrap: int = 200,
        rpm_normalize: bool = True,
        random_seed: int = 0,
    ):
        """
        Parameters
        ----------
        bit_diameter_in : float
            Bit diameter in inches (for MSE).
        safety_factor : float
            Recommended WOB = safety_factor * founder WOB.
        min_wob_span_klbf : float
            Minimum WOB range in the interval to attempt any fit.
        min_samples : int
            Minimum number of active drilling samples.
        f_threshold : float
            Minimum F statistic for the hinge to be preferred over a straight line.
        slope_drop_ratio : float
            The slope above the break must be below this fraction of the slope below.
        n_grid : int
            Number of candidate breakpoints between the 10th and 90th WOB percentiles.
        n_bootstrap : int
            Residual-bootstrap replicates for the breakpoint interval (0 disables it).
        rpm_normalize : bool
            Scale ROP to the interval's median RPM assuming ROP proportional to RPM.
        random_seed : int
            Seed for the bootstrap.
        """
        self.bit_diameter_in = bit_diameter_in
        self.bit_area_in2 = (np.pi / 4.0) * (bit_diameter_in ** 2)
        self.safety_factor = safety_factor
        self.min_wob_span_klbf = min_wob_span_klbf
        self.min_samples = min_samples
        self.f_threshold = f_threshold
        self.slope_drop_ratio = slope_drop_ratio
        self.n_grid = n_grid
        self.n_bootstrap = n_bootstrap
        self.rpm_normalize = rpm_normalize
        self.random_seed = random_seed

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def calculate_mse(
        self,
        df: pd.DataFrame,
        wob_col: str = "wob",
        rop_col: str = "rop",
        torque_col: str = "torque",
        rpm_col: str = "rpm",
        off_bottom_torque_ft_lbf: float = 0.0,
    ) -> pd.Series:
        """
        Teale MSE (psi) from raw channels:
        MSE = WOB / A_bit + (120 * pi * RPM * T) / (A_bit * ROP)
        with WOB in klbf, ROP in m/hr (converted to ft/hr), torque in ft-lbf, RPM in rev/min.
        ``off_bottom_torque_ft_lbf`` is subtracted from surface torque to approximate
        the torque at the bit. If torque or RPM is missing only the axial term is returned.
        """
        wob_lbf = df[wob_col].fillna(0) * 1000.0
        rop_ft_hr = np.maximum(df[rop_col].fillna(0) / 0.3048, 0.1)
        if torque_col in df.columns:
            torque = np.maximum(0.0, df[torque_col].fillna(0) - off_bottom_torque_ft_lbf)
        else:
            torque = pd.Series(0.0, index=df.index)
        rpm = df[rpm_col].fillna(0) if rpm_col in df.columns else pd.Series(0.0, index=df.index)
        axial = wob_lbf / self.bit_area_in2
        torsional = (120.0 * np.pi * rpm * torque) / (self.bit_area_in2 * rop_ft_hr)
        return axial + torsional

    def filter_active_drilling(
        self,
        df: pd.DataFrame,
        wob_col: str = "wob",
        rop_col: str = "rop",
        rpm_col: str = "rpm",
        min_wob: float = 2.0,
        min_rop: float = 0.5,
        min_rpm: float = 20.0,
    ) -> pd.DataFrame:
        """Keeps on-bottom rotary drilling samples (simple thresholds on WOB, ROP, RPM)."""
        if df.empty:
            return df
        mask = (
            (df[wob_col] >= min_wob)
            & (df[rop_col] >= min_rop)
            & df[wob_col].notna()
            & df[rop_col].notna()
        )
        if rpm_col in df.columns:
            mask &= df[rpm_col] >= min_rpm
        return df[mask].copy()

    @staticmethod
    def _hinge_design(w: np.ndarray, bp: float) -> np.ndarray:
        return np.column_stack([np.ones_like(w), w, np.maximum(0.0, w - bp)])

    def _grid_sse(self, w: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """SSE of the hinge fit for every candidate breakpoint; y may be (n,) or (n, B)."""
        y2 = y if y.ndim == 2 else y[:, None]
        yy = np.sum(y2 ** 2, axis=0)
        sse = np.empty((len(grid), y2.shape[1]))
        for g, bp in enumerate(grid):
            q, _ = np.linalg.qr(self._hinge_design(w, bp))
            proj = q.T @ y2
            sse[g] = yy - np.sum(proj ** 2, axis=0)
        return sse if y.ndim == 2 else sse[:, 0]

    # ------------------------------------------------------------------
    # Main analysis
    # ------------------------------------------------------------------
    def analyze(
        self,
        df: pd.DataFrame,
        depth_col: str = "depth",
        wob_col: str = "wob",
        rop_col: str = "rop",
        torque_col: str = "torque",
        rpm_col: str = "rpm",
        formation_col: Optional[str] = "formation",
    ) -> FounderPointResult:
        """
        Detects the founder point on one interval.

        The interval should contain a single lithology: mixing formations with
        different founders produces a meaningless average.
        """
        active = self.filter_active_drilling(df, wob_col=wob_col, rop_col=rop_col, rpm_col=rpm_col)

        has_depth = depth_col in df.columns and not df.empty
        d_min = float(df[depth_col].min()) if has_depth else 0.0
        d_max = float(df[depth_col].max()) if has_depth else 0.0
        fm_name: Optional[str] = None
        if formation_col and formation_col in df.columns and not df.empty:
            names = df[formation_col].dropna().astype(str).unique()
            fm_name = names[0] if len(names) == 1 else "mixed"

        if len(active) < self.min_samples:
            return _nan_result(
                "insufficient_data", d_min, d_max, fm_name, (0.0, 0.0),
                f"Sample count ({len(active)}) < minimum required ({self.min_samples})",
            )

        w = active[wob_col].to_numpy(dtype=float)
        rop = active[rop_col].to_numpy(dtype=float)
        rpm_med = float("nan")
        if self.rpm_normalize and rpm_col in active.columns:
            rpm = active[rpm_col].to_numpy(dtype=float)
            rpm_med = float(np.median(rpm))
            y = rop * rpm_med / rpm
        else:
            y = rop
        # Off-bottom (drag) torque approximated by the zero-WOB intercept of torque vs WOB.
        # In practice it is measured off bottom at connections.
        t_ob = 0.0
        if torque_col in active.columns and np.ptp(w) > 0:
            t_ob = max(0.0, float(np.polyfit(w, active[torque_col].to_numpy(dtype=float), 1)[1]))
        mse = self.calculate_mse(active, wob_col, rop_col, torque_col, rpm_col, t_ob).to_numpy()

        # Tested range = 5th-95th WOB percentiles, so isolated noisy samples do not
        # count as "exploration"
        w_min, w_max = (float(v) for v in np.percentile(w, [5, 95]))
        w_range = (round(w_min, 2), round(w_max, 2))
        if w_max - w_min < self.min_wob_span_klbf:
            return _nan_result(
                "insufficient_wob_range", d_min, d_max, fm_name, w_range,
                f"WOB span ({w_max - w_min:.1f} klbf) < {self.min_wob_span_klbf:.1f} klbf: "
                "no WOB exploration, the ROP-WOB response cannot be identified",
            )

        n = len(w)
        ss_tot = float(np.sum((y - y.mean()) ** 2))

        # Straight line
        lin = np.polyfit(w, y, 1)
        sse_lin = float(np.sum((y - np.polyval(lin, w)) ** 2))
        slope_se = np.sqrt(sse_lin / max(1, n - 2) / max(1e-12, float(np.sum((w - w.mean()) ** 2))))
        slope_t = float(lin[0] / max(1e-12, slope_se))

        # Hinge: grid search over breakpoints with enough points on each side
        lo, hi = np.percentile(w, [10, 90])
        grid = np.linspace(lo, hi, self.n_grid)
        sse_grid = self._grid_sse(w, y, grid)
        g_best = int(np.argmin(sse_grid))
        bp = float(grid[g_best])
        sse_h = float(sse_grid[g_best])
        coef, *_ = np.linalg.lstsq(self._hinge_design(w, bp), y, rcond=None)
        c0, s1, ds = (float(v) for v in coef)
        s2 = s1 + ds

        dof = max(1, n - 4)
        f_stat = ((sse_lin - sse_h) / 2.0) / max(1e-12, sse_h / dof)
        hinge_ok = f_stat > self.f_threshold and s1 > 0 and s2 < self.slope_drop_ratio * s1

        details: Dict[str, Any] = {
            "n_samples": n,
            "off_bottom_torque_estimate_ft_lbf": round(t_ob, 0),
            "rpm_normalized_to": None if np.isnan(rpm_med) else round(rpm_med, 1),
            "f_statistic": round(float(f_stat), 2),
            "linear_slope": round(float(lin[0]), 4),
            "linear_slope_t": round(slope_t, 2),
            "hinge_breakpoint": round(bp, 2),
            "hinge_slope_below": round(s1, 4),
            "hinge_slope_above": round(s2, 4),
        }

        if hinge_ok:
            regime = "founder_detected"
            founder = bp
            recommended = self.safety_factor * founder
            r2 = 1.0 - sse_h / max(1e-12, ss_tot)
            fit = dict(fit_intercept=c0, fit_slope_below=s1, fit_slope_above=s2, fit_breakpoint=bp)

            below, above = w <= founder, w > founder
            mse_below = float(np.median(mse[below])) if below.any() else float("nan")
            mse_above = float(np.median(mse[above])) if above.any() else float("nan")
            details["mse_median_below_founder_psi"] = round(mse_below, 0)
            details["mse_median_above_founder_psi"] = round(mse_above, 0)

            if self.n_bootstrap > 0:
                fitted = self._hinge_design(w, bp) @ coef
                resid = y - fitted
                rng = np.random.default_rng(self.random_seed)
                idx = rng.integers(0, n, size=(n, self.n_bootstrap))
                y_boot = fitted[:, None] + resid[idx]
                bps = grid[np.argmin(self._grid_sse(w, y_boot, grid), axis=0)]
                ci = np.percentile(bps, [5, 95])
                details["founder_ci_90_klbf"] = (round(float(ci[0]), 2), round(float(ci[1]), 2))
        else:
            r2 = 1.0 - sse_lin / max(1e-12, ss_tot)
            fit = dict(fit_intercept=float(lin[1]), fit_slope_below=float(lin[0]),
                       fit_slope_above=float(lin[0]), fit_breakpoint=float("nan"))
            if slope_t > 3.0:
                regime = "pre_founder"
                founder = float("nan")
                recommended = w_max  # highest WOB with evidence of a linear response
                details["founder_lower_bound_klbf"] = round(w_max, 2)
            else:
                regime = "post_founder"
                founder = float("nan")
                recommended = float("nan")

        result = FounderPointResult(
            wob_founder=round(founder, 2) if not np.isnan(founder) else float("nan"),
            wob_recommended=round(recommended, 2) if not np.isnan(recommended) else float("nan"),
            rop_at_founder=float("nan"),
            rop_at_recommended=float("nan"),
            mse_at_founder=float("nan"),
            confidence_score=round(max(0.0, float(r2)), 3),
            regime=regime,
            d_rop_d_wob=float("nan"),
            wob_tested_range=w_range,
            depth_interval=(round(d_min, 2), round(d_max, 2)),
            formation=fm_name,
            details=details,
            **fit,
        )
        if not np.isnan(founder):
            result.rop_at_founder = round(float(result.predict_rop(founder)), 2)
            order = np.argsort(w)
            result.mse_at_founder = round(float(np.interp(founder, w[order], mse[order])), 1)
        if not np.isnan(recommended):
            result.rop_at_recommended = round(float(result.predict_rop(recommended)), 2)
            result.d_rop_d_wob = round(
                result.fit_slope_below if (np.isnan(result.fit_breakpoint) or recommended <= result.fit_breakpoint)
                else result.fit_slope_above, 4)
        return result

    def analyze_by_formation(
        self,
        df: pd.DataFrame,
        formation_col: str = "formation",
        **kwargs,
    ) -> Dict[str, FounderPointResult]:
        """Runs ``analyze`` separately on each formation (one founder per lithology)."""
        if formation_col not in df.columns:
            return {"all": self.analyze(df, formation_col=None, **kwargs)}
        results = {}
        for fm, group in df.groupby(formation_col, sort=False):
            if len(group) >= self.min_samples:
                results[str(fm)] = self.analyze(group, formation_col=formation_col, **kwargs)
        return results

    def analyze_depth_windows(
        self,
        df: pd.DataFrame,
        window_size_m: float = 50.0,
        step_m: float = 25.0,
        depth_col: str = "depth",
        **kwargs,
    ) -> List[FounderPointResult]:
        """
        Sliding-window analysis along depth. Windows crossing a formation boundary are
        reported with ``formation == "mixed"`` and should be read with care.
        """
        if df.empty or depth_col not in df.columns:
            return []
        d_start = float(df[depth_col].min())
        d_end = float(df[depth_col].max())
        results = []
        cur = d_start
        while cur + window_size_m <= d_end + 1e-3:
            sub = df[(df[depth_col] >= cur) & (df[depth_col] < cur + window_size_m)]
            if len(sub) >= self.min_samples:
                results.append(self.analyze(sub, depth_col=depth_col, **kwargs))
            cur += step_m
        return results
