"""
Drilling Parameter Road Map
===========================
Turns the founder analysis of an interval into a WOB setpoint and an ROP projection
that comes only from the data:

- The recommended WOB is ``safety_factor x founder`` when a founder is detected, the
  highest tested WOB when the response is still linear (``pre_founder``), and the
  current WOB otherwise. It is always kept inside the tested WOB range, inside the rig
  limits, and below the top-drive torque limit (torque is projected with a linear
  torque-vs-WOB fit on the same interval).
- The projected ROP is ``baseline ROP + [model(recommended WOB) - model(baseline WOB)]``,
  where ``model`` is the fitted ROP(WOB) response of the interval. It can be lower than
  the baseline. With no WOB exploration (or no usable fit) there is no projection and
  the gain is zero.
- Drilling time and rig cost follow arithmetically from the projected ROP
  (time = interval length / ROP). They are in-sample projections from the same data
  used for the fit, not forecasts validated on a separate interval.
- RPM and flow rate are not optimized: there is no model of ROP versus RPM or of the
  hydraulics in this repository. If a stick-slip measurement from a time window is
  supplied and exceeds the limit, the result carries an advisory to mitigate it (for
  example by raising RPM or lowering WOB), but no projected SSI is computed.

Run one optimization per formation (``optimize_by_formation``): applying one founder to
several lithologies is not meaningful.

Author: Tiago Meilan
Project: DrillOpt-Engine
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from .founder_point import FounderPointAnalyzer, FounderPointResult


@dataclass
class DrillingEnvelope:
    """Rig limits and recommended setpoints (min / setpoint / max)."""
    wob_min_klbf: float
    wob_opt_klbf: float
    wob_max_klbf: float
    rpm_min: float
    rpm_opt: float
    rpm_max: float
    flow_min_gpm: float
    flow_opt_gpm: float
    flow_max_gpm: float


@dataclass
class OptimizationResult:
    """WOB recommendation and data-derived ROP projection for one interval."""
    baseline_rop_m_hr: float
    projected_rop_m_hr: float
    rop_gain_pct: float               # may be negative; 0 when there is no projection
    projection_available: bool
    drilling_depth_m: float
    baseline_hours: float
    projected_hours: float
    hours_saved: float                # may be negative
    day_rate_usd: float
    cost_savings_usd: float           # may be negative
    envelope: DrillingEnvelope
    baseline_wob_klbf: float
    recommended_wob_klbf: float
    recommended_rpm: float
    recommended_flow_gpm: float
    wob_founder_limit_klbf: float     # NaN when no founder was detected
    founder_regime: str
    measured_ssi: Optional[float]
    estimated_torque_ft_lbf: float
    topdrive_torque_limit_ft_lbf: float
    advisories: List[str]
    summary: str
    formation: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def baseline_rop(self) -> float:
        return self.baseline_rop_m_hr

    @property
    def projected_rop(self) -> float:
        return self.projected_rop_m_hr

    @property
    def recommended_wob(self) -> float:
        return self.recommended_wob_klbf


class RoadMapOptimizer:
    """Builds per-interval WOB recommendations and ROP projections from the data."""

    def __init__(
        self,
        founder_analyzer: Optional[FounderPointAnalyzer] = None,
        topdrive_max_torque_ft_lbf: float = 28000.0,
        max_rig_wob_klbf: float = 55.0,
        min_rig_wob_klbf: float = 8.0,
        max_rig_rpm: float = 180.0,
        min_rig_rpm: float = 60.0,
        max_rig_flow_gpm: float = 750.0,
        min_rig_flow_gpm: float = 380.0,
        default_day_rate_usd: float = 50000.0,
        torque_margin: float = 0.95,
    ):
        """
        Parameters
        ----------
        founder_analyzer : FounderPointAnalyzer, optional
            Analyzer used when no founder result is supplied.
        topdrive_max_torque_ft_lbf : float
            Top drive continuous torque rating (ft-lbf).
        max_rig_wob_klbf, min_rig_wob_klbf : float
            WOB limits (klbf).
        max_rig_rpm, min_rig_rpm : float
            Rotary speed limits, used only for the envelope and advisories.
        max_rig_flow_gpm, min_rig_flow_gpm : float
            Pump limits, used only for the envelope.
        default_day_rate_usd : float
            Rig spread rate used to convert hours into cost.
        torque_margin : float
            Fraction of the top drive rating that the projected torque may use.
        """
        self.founder_analyzer = founder_analyzer or FounderPointAnalyzer()
        self.topdrive_max_torque_ft_lbf = topdrive_max_torque_ft_lbf
        self.max_rig_wob_klbf = max_rig_wob_klbf
        self.min_rig_wob_klbf = min_rig_wob_klbf
        self.max_rig_rpm = max_rig_rpm
        self.min_rig_rpm = min_rig_rpm
        self.max_rig_flow_gpm = max_rig_flow_gpm
        self.min_rig_flow_gpm = min_rig_flow_gpm
        self.default_day_rate_usd = default_day_rate_usd
        self.torque_margin = torque_margin

    def optimize_interval(
        self,
        df: pd.DataFrame,
        founder_result: Optional[FounderPointResult] = None,
        day_rate_usd: Optional[float] = None,
        measured_ssi: Optional[float] = None,
        target_ssi_limit: float = 0.5,
        section_length_m: Optional[float] = None,
        wob_col: str = "wob",
        rop_col: str = "rop",
        rpm_col: str = "rpm",
        torque_col: str = "torque",
        flow_col: str = "flow",
        depth_col: str = "depth",
        formation_col: str = "formation",
    ) -> OptimizationResult:
        """
        Recommends a WOB setpoint for one single-lithology interval and projects ROP.

        Parameters
        ----------
        df : pd.DataFrame
            Depth log of the interval (raw channels).
        founder_result : FounderPointResult, optional
            Precomputed founder result for this interval; computed if None.
        day_rate_usd : float, optional
            Rig rate in USD/day (defaults to ``default_day_rate_usd``).
        measured_ssi : float, optional
            SSI measured from a downhole RPM time window
            (``src.dynamics.stick_slip.analyze_stick_slip_window``). SSI cannot be
            obtained from a depth log, so it is not estimated here.
        target_ssi_limit : float
            SSI above which a stick-slip advisory is issued.
        section_length_m : float, optional
            Length used for the time/cost arithmetic; defaults to the interval length.

        Raises
        ------
        ValueError
            If the interval contains more than one formation.
        """
        if formation_col in df.columns and df[formation_col].nunique() > 1:
            raise ValueError(
                "Interval contains several formations; use optimize_by_formation() so each "
                "lithology gets its own founder."
            )
        rig_day_rate = day_rate_usd if day_rate_usd is not None else self.default_day_rate_usd
        advisories: List[str] = []

        active = self.founder_analyzer.filter_active_drilling(
            df, wob_col=wob_col, rop_col=rop_col, rpm_col=rpm_col
        )
        if active.empty:
            raise ValueError("No active drilling samples in the interval.")

        base_rop = float(active[rop_col].median())
        base_wob = float(active[wob_col].median())
        base_rpm = float(active[rpm_col].median()) if rpm_col in active.columns else float("nan")
        base_flow = float(active[flow_col].median()) if flow_col in active.columns else float("nan")
        base_torque = float(active[torque_col].median()) if torque_col in active.columns else float("nan")

        if depth_col in df.columns:
            interval_m = float(df[depth_col].max() - df[depth_col].min())
        else:
            interval_m = float("nan")
        length_m = section_length_m if section_length_m is not None else interval_m

        if founder_result is None:
            founder_result = self.founder_analyzer.analyze(
                df, depth_col=depth_col, wob_col=wob_col, rop_col=rop_col,
                torque_col=torque_col, rpm_col=rpm_col,
            )
        regime = founder_result.regime
        w_lo, w_hi = founder_result.wob_tested_range

        # ------------------------------------------------------------------
        # 1. WOB target from the founder analysis (never outside the tested range)
        # ------------------------------------------------------------------
        if regime in ("founder_detected", "pre_founder") and not np.isnan(founder_result.wob_recommended):
            target_wob = float(np.clip(founder_result.wob_recommended, w_lo, w_hi))
        else:
            target_wob = base_wob
            advisories.append(
                f"Founder regime '{regime}': the data do not support a WOB change; "
                "a WOB step test would be needed."
            )
        founder_limit = founder_result.wob_founder

        # ------------------------------------------------------------------
        # 2. Top-drive torque constraint from a linear torque-vs-WOB fit
        # ------------------------------------------------------------------
        t_coef = None
        if torque_col in active.columns and active[wob_col].nunique() > 1:
            t_coef = np.polyfit(active[wob_col].to_numpy(float), active[torque_col].to_numpy(float), 1)
            t_cap = self.torque_margin * self.topdrive_max_torque_ft_lbf
            if np.polyval(t_coef, target_wob) > t_cap and t_coef[0] > 0:
                target_wob = (t_cap - t_coef[1]) / t_coef[0]
                advisories.append("WOB limited by top-drive torque rating.")

        rec_wob = float(np.clip(target_wob, self.min_rig_wob_klbf, self.max_rig_wob_klbf))
        est_torque = float(np.polyval(t_coef, rec_wob)) if t_coef is not None else base_torque

        # ------------------------------------------------------------------
        # 3. ROP projection from the fitted response (can be negative)
        # ------------------------------------------------------------------
        model_base = founder_result.predict_rop(base_wob)
        model_rec = founder_result.predict_rop(rec_wob)
        projection_available = bool(np.isfinite(model_base) and np.isfinite(model_rec))
        if projection_available:
            projected_rop = max(0.1, base_rop + (model_rec - model_base))
        else:
            projected_rop = base_rop
            if regime in ("founder_detected", "pre_founder"):
                advisories.append("Recommended WOB outside the fitted range: no ROP projection.")
        rop_gain_pct = (projected_rop - base_rop) / base_rop * 100.0

        # ------------------------------------------------------------------
        # 4. Stick-slip advisory (only from a measured SSI)
        # ------------------------------------------------------------------
        rec_rpm = base_rpm
        if measured_ssi is not None and measured_ssi >= target_ssi_limit:
            advisories.append(
                f"Measured SSI {measured_ssi:.2f} >= {target_ssi_limit:.2f}: stick-slip mitigation "
                "needed (e.g. higher RPM and/or lower WOB). Its effect on ROP is not projected."
            )

        # ------------------------------------------------------------------
        # 5. Time and cost arithmetic
        # ------------------------------------------------------------------
        baseline_hours = length_m / base_rop
        projected_hours = length_m / projected_rop
        hours_saved = baseline_hours - projected_hours
        cost_savings = hours_saved * rig_day_rate / 24.0

        envelope = DrillingEnvelope(
            wob_min_klbf=self.min_rig_wob_klbf,
            wob_opt_klbf=round(rec_wob, 1),
            wob_max_klbf=round(min(self.max_rig_wob_klbf, founder_limit), 1)
            if not np.isnan(founder_limit) else self.max_rig_wob_klbf,
            rpm_min=self.min_rig_rpm,
            rpm_opt=round(rec_rpm, 0),
            rpm_max=self.max_rig_rpm,
            flow_min_gpm=self.min_rig_flow_gpm,
            flow_opt_gpm=round(base_flow, 0),
            flow_max_gpm=self.max_rig_flow_gpm,
        )

        result = OptimizationResult(
            baseline_rop_m_hr=round(base_rop, 2),
            projected_rop_m_hr=round(projected_rop, 2),
            rop_gain_pct=round(rop_gain_pct, 1),
            projection_available=projection_available,
            drilling_depth_m=round(length_m, 2),
            baseline_hours=round(baseline_hours, 2),
            projected_hours=round(projected_hours, 2),
            hours_saved=round(hours_saved, 2),
            day_rate_usd=round(rig_day_rate, 2),
            cost_savings_usd=round(cost_savings, 2),
            envelope=envelope,
            baseline_wob_klbf=round(base_wob, 1),
            recommended_wob_klbf=round(rec_wob, 1),
            recommended_rpm=round(rec_rpm, 0),
            recommended_flow_gpm=round(base_flow, 0),
            wob_founder_limit_klbf=founder_limit,
            founder_regime=regime,
            measured_ssi=measured_ssi,
            estimated_torque_ft_lbf=round(est_torque, 0),
            topdrive_torque_limit_ft_lbf=round(self.topdrive_max_torque_ft_lbf, 0),
            advisories=advisories,
            summary="",
            formation=founder_result.formation,
            details={
                "founder_confidence_r2": founder_result.confidence_score,
                "wob_tested_range": founder_result.wob_tested_range,
                "founder_details": founder_result.details,
            },
        )
        result.summary = self.generate_summary(result)
        return result

    def optimize_by_formation(
        self,
        df: pd.DataFrame,
        formation_col: str = "formation",
        **kwargs,
    ) -> Dict[str, OptimizationResult]:
        """Runs ``optimize_interval`` on each formation with its own founder."""
        if formation_col not in df.columns:
            raise ValueError(f"Column '{formation_col}' is required.")
        out = {}
        for fm, group in df.groupby(formation_col, sort=False):
            if len(group) >= self.founder_analyzer.min_samples:
                out[str(fm)] = self.optimize_interval(group, formation_col=formation_col, **kwargs)
        return out

    @staticmethod
    def generate_summary(result: OptimizationResult) -> str:
        """Plain-text summary of one optimization result."""
        fm = f" ({result.formation})" if result.formation else ""
        founder = (
            f"{result.wob_founder_limit_klbf:.1f} klbf"
            if not np.isnan(result.wob_founder_limit_klbf) else "not identified"
        )
        lines = [
            f"Interval{fm}: {result.drilling_depth_m:.1f} m, founder regime '{result.founder_regime}', founder {founder}",
            f"- WOB {result.baseline_wob_klbf:.1f} -> {result.recommended_wob_klbf:.1f} klbf "
            f"(projected surface torque {result.estimated_torque_ft_lbf:,.0f} ft-lbf)",
        ]
        if result.projection_available:
            lines.append(
                f"- ROP {result.baseline_rop_m_hr:.1f} -> {result.projected_rop_m_hr:.1f} m/hr "
                f"({result.rop_gain_pct:+.1f}%), time {result.hours_saved:+.2f} h saved, "
                f"cost {result.cost_savings_usd:+,.0f} USD at {result.day_rate_usd:,.0f} USD/day"
            )
        else:
            lines.append(f"- ROP {result.baseline_rop_m_hr:.1f} m/hr: no projection available")
        lines += [f"- Note: {a}" for a in result.advisories]
        return "\n".join(lines)

    def build_wob_sensitivity(
        self,
        df: pd.DataFrame,
        wob_candidates_klbf: Sequence[float],
        founder_result: Optional[FounderPointResult] = None,
        wob_col: str = "wob",
        rop_col: str = "rop",
        rpm_col: str = "rpm",
        torque_col: str = "torque",
        depth_col: str = "depth",
    ) -> pd.DataFrame:
        """
        Projected ROP and torque for candidate WOB values on one interval, using the
        same fitted ROP(WOB) response as ``optimize_interval``. Candidates outside the
        tested WOB range get NaN (no extrapolation).
        """
        active = self.founder_analyzer.filter_active_drilling(df, wob_col=wob_col, rop_col=rop_col, rpm_col=rpm_col)
        if founder_result is None:
            founder_result = self.founder_analyzer.analyze(
                df, depth_col=depth_col, wob_col=wob_col, rop_col=rop_col,
                torque_col=torque_col, rpm_col=rpm_col,
            )
        base_rop = float(active[rop_col].median())
        base_wob = float(active[wob_col].median())
        model_base = founder_result.predict_rop(base_wob)
        t_coef = None
        if torque_col in active.columns and active[wob_col].nunique() > 1:
            t_coef = np.polyfit(active[wob_col].to_numpy(float), active[torque_col].to_numpy(float), 1)

        rows = []
        for w in wob_candidates_klbf:
            m = founder_result.predict_rop(float(w))
            proj = base_rop + (m - model_base) if np.isfinite(m) and np.isfinite(model_base) else float("nan")
            torque = float(np.polyval(t_coef, w)) if t_coef is not None else float("nan")
            rows.append({
                "wob_klbf": float(w),
                "projected_rop_m_hr": round(proj, 2) if np.isfinite(proj) else float("nan"),
                "rop_change_pct": round((proj - base_rop) / base_rop * 100.0, 1) if np.isfinite(proj) else float("nan"),
                "projected_torque_ft_lbf": round(torque, 0) if np.isfinite(torque) else float("nan"),
                "within_torque_limit": bool(np.isfinite(torque) and torque <= self.torque_margin * self.topdrive_max_torque_ft_lbf),
                "above_founder": bool(not np.isnan(founder_result.wob_founder) and w > founder_result.wob_founder),
            })
        return pd.DataFrame(rows)
