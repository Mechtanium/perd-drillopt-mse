"""
Synthetic Benchmark Drilling Data Generator
===========================================
Produces the synthetic benchmark well used throughout this repository. Two kinds
of data are generated, because they live on different axes:

1. ``generate_profile``: a **depth-indexed** surface log (0.2 m default step) with
   depth, ROP, WOB, surface RPM, surface torque, flow, SPP, gamma and a formation
   label. WOB follows periodic ramps (similar to drill-off / step tests) so that the
   ROP-WOB response, including the founder, can be identified per formation.

2. ``generate_torsional_time_window``: a short **time-indexed** window (seconds, at a
   given sampling rate) of downhole bit RPM and surface torque, produced by a
   one-degree-of-freedom torsional pendulum (drillstring spring + lumped BHA inertia)
   with velocity-weakening bit friction. Stick-slip is a time-domain phenomenon with
   periods of a few seconds, so it cannot be seen in a depth log sampled every
   ~0.2 m (roughly one sample every 30-60 s at typical ROP). This window is what the
   stick-slip / spectral functions are meant to consume.

Ground truth (founder WOB, UCS, friction) lives in the ``FormationLayer`` table, not
in the generated DataFrame, so the analysis code cannot read the answers from it.

Model assumptions specific to this generator (not field-calibrated):
- ROP is linear in (WOB - threshold) up to the founder WOB. Above the founder the
  incremental slope drops to ``post_founder_slope_fraction`` of the linear slope and
  a quadratic penalty makes ROP roll over (bit balling / inefficient cutting).
- ROP scales with RPM**0.85, with (flow/500)**0.35 and with 10000/UCS.
- Surface torque = bit torque (mu * WOB * D / 3) + depth-dependent drag.
- SPP = parasitic losses (empirical Q**1.78 scaling) + bit nozzle drop computed with
  the standard orifice equation from ``src.physics.hydraulics``.

Author: Tiago Meilan
Project: DrillOpt-Engine
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union
import lasio
import numpy as np
import pandas as pd

from ..physics.hydraulics import bit_pressure_drop, nozzle_tfa


@dataclass
class FormationLayer:
    """Geological layer properties used by the generator (the ground truth)."""
    name: str
    top_depth_m: float
    bottom_depth_m: float
    ucs_psi: float
    gamma_mean_api: float
    gamma_std_api: float
    friction_coeff: float
    founder_wob_klbf: float
    drillability_k: float = 1.0       # Dimensionless drillability multiplier


DEFAULT_FORMATIONS: List[FormationLayer] = [
    FormationLayer("Shale", 2000.0, 2120.0, 8000.0, 110.0, 8.0, 0.28, 24.0, 1.10),
    FormationLayer("Sandstone", 2120.0, 2240.0, 12000.0, 48.0, 6.0, 0.35, 32.0, 0.95),
    FormationLayer("Limestone", 2240.0, 2360.0, 22000.0, 28.0, 5.0, 0.46, 38.0, 0.70),
    FormationLayer("Dolomite", 2360.0, 2450.0, 28000.0, 18.0, 4.0, 0.52, 42.0, 0.55),
    FormationLayer("Sandstone_Lower", 2450.0, 2500.0, 11500.0, 52.0, 7.0, 0.34, 30.0, 1.00),
]

# Channels written to disk. Parquet additionally carries the formation label.
LOG_CHANNELS: Tuple[Tuple[str, str, str, str], ...] = (
    # (column, LAS mnemonic, LAS unit, description)
    ("depth", "DEPTH", "M", "Measured Depth"),
    ("rop", "ROP", "M/HR", "Rate of Penetration"),
    ("wob", "WOB", "KLBF", "Weight on Bit (surface)"),
    ("rpm", "RPM", "RPM", "Surface Rotary Speed"),
    ("torque", "TORQUE", "FT-LBF", "Surface Torque"),
    ("flow", "FLOW", "GPM", "Pump Flow Rate"),
    ("spp", "SPP", "PSI", "Standpipe Pressure"),
    ("gamma", "GR", "GAPI", "Gamma Ray"),
)


class DrillingDataGenerator:
    """Generates the synthetic benchmark depth log and torsional time windows."""

    def __init__(
        self,
        bit_diameter_in: float = 8.5,
        mud_weight_ppg: float = 10.2,
        nozzles_32nds: Sequence[float] = (16, 16, 16),
        formations: Optional[List[FormationLayer]] = None,
        random_seed: Optional[int] = 42,
        wob_threshold_klbf: float = 3.0,
        post_founder_slope_fraction: float = 0.2,
        rop_noise_m_hr: float = 0.4,
    ):
        self.bit_diameter_in = bit_diameter_in
        self.mud_weight_ppg = mud_weight_ppg
        self.tfa_in2 = nozzle_tfa(list(nozzles_32nds))
        self.bit_area_in2 = (np.pi / 4.0) * (bit_diameter_in ** 2)
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        self.formations = formations if formations is not None else DEFAULT_FORMATIONS
        self.wob_threshold_klbf = wob_threshold_klbf
        self.post_founder_slope_fraction = post_founder_slope_fraction
        self.rop_noise_m_hr = rop_noise_m_hr

    def _get_formation_at_depth(self, depth_m: float) -> FormationLayer:
        """Returns the layer containing ``depth_m`` (top inclusive, bottom exclusive)."""
        for layer in self.formations:
            if layer.top_depth_m <= depth_m < layer.bottom_depth_m:
                return layer
        return self.formations[-1]

    def rop_wob_response(
        self,
        wob_klbf: Union[float, np.ndarray],
        founder_wob_klbf: Union[float, np.ndarray],
    ) -> np.ndarray:
        """Noise-free normalized ROP response to WOB used by the generator.

        Linear in (WOB - threshold) up to the founder WOB; beyond it the incremental
        slope falls to ``post_founder_slope_fraction`` and a quadratic term makes the
        response roll over. Returned in units of "linear slope x klbf".
        """
        w = np.asarray(wob_klbf, dtype=float)
        wf = np.asarray(founder_wob_klbf, dtype=float)
        w0 = self.wob_threshold_klbf
        linear = np.maximum(0.0, w - w0)
        excess = np.maximum(0.0, w - wf)
        above = (wf - w0) + self.post_founder_slope_fraction * excess - excess ** 2 / wf
        return np.where(w <= wf, linear, np.maximum(0.0, above))

    def expected_rop(
        self,
        wob_klbf: Union[float, np.ndarray],
        founder_wob_klbf: Union[float, np.ndarray],
        drillability_k: Union[float, np.ndarray],
        ucs_psi: Union[float, np.ndarray],
        rpm: Union[float, np.ndarray],
        flow_gpm: Union[float, np.ndarray],
    ) -> np.ndarray:
        """Noise-free ROP (m/hr) of the generator for the given conditions.

        The linear slope is scaled so that ROP at the founder is
        32 m/hr x drillability x (10000 / UCS) x (RPM / 100)^0.85 x (flow / 500)^0.35.
        """
        founder = np.asarray(founder_wob_klbf, dtype=float)
        ref_scale = 32.0 / np.maximum(1.0, founder - self.wob_threshold_klbf)
        return (
            ref_scale * self.rop_wob_response(wob_klbf, founder)
            * np.asarray(drillability_k, dtype=float)
            * (10000.0 / np.asarray(ucs_psi, dtype=float))
            * (np.asarray(rpm, dtype=float) / 100.0) ** 0.85
            * (np.asarray(flow_gpm, dtype=float) / 500.0) ** 0.35
        )

    def generate_profile(
        self,
        start_depth_m: float = 2000.0,
        end_depth_m: float = 2500.0,
        depth_step_m: float = 0.2,
        base_rpm: float = 120.0,
        base_flow_gpm: float = 550.0,
        add_founder_sweeps: bool = True,
        sweep_length_m: float = 35.0,
    ) -> pd.DataFrame:
        """
        Generates a depth-indexed surface drilling log.

        Parameters
        ----------
        start_depth_m, end_depth_m, depth_step_m : float
            Measured depth range and step (meters).
        base_rpm : float
            Surface rotary speed setpoint (RPM). A top drive holds this nearly constant.
        base_flow_gpm : float
            Pump flow rate setpoint (gpm).
        add_founder_sweeps : bool
            If True, WOB ramps from 14 klbf to 1.22 x founder WOB every
            ``sweep_length_m`` meters, so both sides of the founder are sampled.
            If False, WOB is held near 0.88 x founder (no exploration).
        sweep_length_m : float
            Length of one WOB ramp in meters.

        Returns
        -------
        pd.DataFrame
            Columns: depth, rop, wob, rpm, torque, flow, spp, gamma, formation.
            No derived or ground-truth quantities are included.
        """
        depths = np.round(np.arange(start_depth_m, end_depth_m + depth_step_m / 2, depth_step_m), 4)
        n = len(depths)
        rng = self.rng

        layers = [self._get_formation_at_depth(d) for d in depths]
        founder = np.array([lay.founder_wob_klbf for lay in layers])
        ucs = np.array([lay.ucs_psi for lay in layers])
        mu = np.array([lay.friction_coeff for lay in layers])
        drill_k = np.array([lay.drillability_k for lay in layers])

        flow = base_flow_gpm + rng.normal(0.0, 4.0, n)
        rpm = base_rpm + rng.normal(0.0, 1.5, n)

        if add_founder_sweeps:
            phase = ((depths - start_depth_m) % sweep_length_m) / sweep_length_m
            wob_target = 14.0 + phase * (founder * 1.22 - 14.0)
        else:
            wob_target = founder * 0.88 + 1.0 * np.sin(depths / 12.0)
        wob = np.maximum(2.0, wob_target + rng.normal(0.0, 0.45, n))

        rop_clean = self.expected_rop(wob, founder, drill_k, ucs, rpm, flow)
        rop = np.maximum(0.2, rop_clean + rng.normal(0.0, self.rop_noise_m_hr, n))

        # Surface torque: bit torque (1/3 mu WOB D) with extra friction above founder + drag
        w_norm = wob / founder
        mu_eff = mu * (1.0 + np.maximum(0.0, w_norm - 1.0) * 0.85)
        bit_torque = (1.0 / 3.0) * mu_eff * (wob * 1000.0) * (self.bit_diameter_in / 12.0)
        drag = 0.95 * depths
        torque = np.maximum(100.0, bit_torque + drag + rng.normal(0.0, 120.0, n))

        # SPP: empirical parasitic losses + bit nozzle drop (orifice equation)
        mw_factor = (self.mud_weight_ppg / 10.0) ** 0.8
        parasitic = 0.008 * flow ** 1.78 * (depths / 1000.0) * mw_factor
        bit_drop = bit_pressure_drop(self.mud_weight_ppg, flow, self.tfa_in2)
        spp = np.maximum(500.0, parasitic + bit_drop + rng.normal(0.0, 18.0, n))

        gamma = np.array([rng.normal(lay.gamma_mean_api, lay.gamma_std_api) for lay in layers])
        gamma = np.clip(gamma, 5.0, 200.0)

        return pd.DataFrame({
            "depth": np.round(depths, 2),
            "rop": np.round(rop, 2),
            "wob": np.round(wob, 2),
            "rpm": np.round(rpm, 1),
            "torque": np.round(torque, 1),
            "flow": np.round(flow, 1),
            "spp": np.round(spp, 1),
            "gamma": np.round(gamma, 1),
            "formation": [lay.name for lay in layers],
        })

    def generate_torsional_time_window(
        self,
        surface_rpm: float,
        wob_klbf: float,
        friction_coeff: float,
        duration_s: float = 60.0,
        sampling_rate_hz: float = 50.0,
        string_length_m: float = 2000.0,
        static_to_dynamic_friction: float = 1.5,
        bha_inertia_kg_m2: float = 170.0,
        damping_nms_rad: float = 30.0,
        velocity_weakening_rad_s: float = 5.0,
        pipe_od_m: float = 0.127,
        pipe_id_m: float = 0.1086,
        shear_modulus_pa: float = 79.3e9,
        integration_dt_s: float = 1e-3,
        discard_initial_s: float = 10.0,
    ) -> pd.DataFrame:
        """Simulates a time window of torsional dynamics with a 1-DOF pendulum model.

        Model: the top drive turns at constant speed Omega; the drillpipe is a
        torsional spring k = G * Jp / L; the BHA is a lumped inertia J; the bit sees
        a friction torque T_c = mu * WOB * D / 3 that is higher at rest (static) and
        decays exponentially with bit speed (velocity weakening). The bit sticks when
        its speed reaches zero and stays stuck until the spring torque exceeds the
        static friction torque. Integration is explicit Euler at ``integration_dt_s``.

        This is the classical lumped-parameter picture of stick-slip, not a calibrated
        model: inertia, damping and friction law parameters are illustrative.

        Returns
        -------
        pd.DataFrame
            Columns: time_s, surface_rpm, bit_rpm, surface_torque_ft_lbf, sampled at
            ``sampling_rate_hz``, after discarding the first ``discard_initial_s``.
        """
        if sampling_rate_hz <= 0 or integration_dt_s <= 0:
            raise ValueError("sampling_rate_hz and integration_dt_s must be positive.")
        rng = self.rng
        jp = np.pi / 32.0 * (pipe_od_m ** 4 - pipe_id_m ** 4)
        k = shear_modulus_pa * jp / string_length_m                     # N*m/rad
        t_c = friction_coeff * wob_klbf * 4448.2216 * (self.bit_diameter_in * 0.0254) / 3.0
        omega_s = surface_rpm * 2.0 * np.pi / 60.0
        weak_ref = velocity_weakening_rad_s

        def friction(w: float) -> float:
            return t_c * (1.0 + (static_to_dynamic_friction - 1.0) * np.exp(-w / weak_ref))

        # Start from the steady-rotation equilibrium; small torque noise perturbs it
        w = omega_s
        twist = (friction(w) + damping_nms_rad * w) / k
        stuck = False
        total_steps = int(round((duration_s + discard_initial_s) / integration_dt_s))
        every = max(1, int(round(1.0 / (sampling_rate_hz * integration_dt_s))))
        noise = rng.normal(0.0, 0.02 * t_c, total_steps)

        out_t, out_w, out_tq = [], [], []
        for i in range(total_steps):
            spring = k * twist
            if stuck:
                if spring > static_to_dynamic_friction * t_c:
                    stuck = False
                else:
                    w = 0.0
            if not stuck:
                acc = (spring - damping_nms_rad * w - friction(w) + noise[i]) / bha_inertia_kg_m2
                w_new = w + acc * integration_dt_s
                if w_new <= 0.0:
                    w_new = 0.0
                    stuck = True
                w = w_new
            twist += (omega_s - w) * integration_dt_s
            if i % every == 0:
                out_t.append(i * integration_dt_s)
                out_w.append(w)
                out_tq.append(spring)

        t = np.asarray(out_t)
        keep = t >= discard_initial_s
        n_out = int(keep.sum())
        return pd.DataFrame({
            "time_s": np.round(t[keep] - discard_initial_s, 6),
            "surface_rpm": np.full(n_out, float(surface_rpm)),
            "bit_rpm": np.asarray(out_w)[keep] * 60.0 / (2.0 * np.pi),
            "surface_torque_ft_lbf": np.asarray(out_tq)[keep] / 1.3558179483314,
        })

    def export_dataset(
        self,
        df: pd.DataFrame,
        parquet_path: Union[str, Path],
        las_path: Optional[Union[str, Path]] = None,
        well_name: str = "BENCHMARK_WELL_01",
    ) -> Tuple[Path, Optional[Path]]:
        """
        Exports the depth log to Parquet and (optionally) LAS 2.0.

        Both files carry the same numeric channels with the same units. The formation
        label is a string, so it is only stored in the Parquet file.
        """
        p_parquet = Path(parquet_path)
        p_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p_parquet, index=False)

        p_las = None
        if las_path is not None:
            p_las = Path(las_path)
            p_las.parent.mkdir(parents=True, exist_ok=True)

            las = lasio.LASFile()
            las.well.WELL.value = well_name
            las.well.FLD.value = "SYNTHETIC_BENCHMARK"
            las.well.NULL.value = -999.25
            for col, mnem, unit, descr in LOG_CHANNELS:
                if col in df.columns:
                    las.append_curve(mnem, df[col].values, unit=unit, descr=descr)
            las.write(str(p_las), version=2.0)

        return p_parquet, p_las


def generate_benchmark_files(
    output_dir: Union[str, Path] = "data/processed",
    start_depth: float = 2000.0,
    end_depth: float = 2500.0,
    random_seed: int = 42,
) -> Tuple[Path, Path]:
    """
    Generates ``benchmark_drilling.parquet`` and ``benchmark_drilling.las`` with the
    default formation table and a fixed seed, so the files are reproducible.
    """
    generator = DrillingDataGenerator(random_seed=random_seed)
    df = generator.generate_profile(start_depth_m=start_depth, end_depth_m=end_depth)

    out_dir = Path(output_dir)
    parquet_path = out_dir / "benchmark_drilling.parquet"
    las_path = out_dir / "benchmark_drilling.las"

    generator.export_dataset(df, parquet_path=parquet_path, las_path=las_path)
    return parquet_path, las_path


if __name__ == "__main__":
    pq, las = generate_benchmark_files()
    print(f"Generated benchmark files:\n  - Parquet: {pq}\n  - LAS: {las}")
