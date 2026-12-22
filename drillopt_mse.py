r"""Founder point and WOB road map of DrillOpt-Engine, as plain functions.

This module wraps the library of Tiago Meilan in ``src/`` and adds a held-out check of the fitted ROP response. It runs without PERD. The workflow in ``workflow.py`` and the page in ``page.py`` call it.

The main steps are these.

1. Read a depth log from CSV text, or generate the synthetic benchmark well of the original.
2. Split the log by formation and fit ROP against WOB with a straight line and a hinge line in each formation.
3. Report the founder point, its bootstrap interval and a recommended WOB from all samples of the formation, as in the original.
4. Score the ROP response on depth blocks that the fit did not see, beside three simple benchmarks.

The hinge model is

.. math::

    \mathrm{ROP} = c + s_1 W + (s_2 - s_1) \max(0, W - W_b)

where:

- :math:`W` is the weight on bit in klbf
- :math:`W_b` is the breakpoint, reported as the founder point
- :math:`c` is the intercept in m/hr
- :math:`s_1` and :math:`s_2` are the slopes below and above the breakpoint in m/hr per klbf
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

from src.data.generator import DrillingDataGenerator
from src.data.loader import DrillingDataLoader
from src.optimizer.founder_point import FounderPointAnalyzer, FounderPointResult
from src.optimizer.road_map import RoadMapOptimizer
from src.physics.mse import teale_mse

REQUIRED = ("depth", "rop", "wob", "rpm", "torque")
MAX_ROWS = 200_000
BENCHMARK_SEED = 42
SWEEP_LENGTH_M = 35.0


@dataclass(frozen=True)
class Settings:
    """Settings of the founder analysis and the road map, with the defaults of the original."""

    bit_diameter_in: float = 8.5
    safety_factor: float = 0.90
    f_threshold: float = 10.0
    slope_drop_ratio: float = 0.5
    min_wob_span_klbf: float = 4.0
    n_bootstrap: int = 200
    rpm_normalize: bool = True
    topdrive_max_torque_ft_lbf: float = 28000.0
    day_rate_usd: float = 50000.0
    block_m: float = SWEEP_LENGTH_M

    def check(self) -> None:
        """Raise ``ValueError`` for a setting outside its sensible range."""
        limits = {
            "bit_diameter_in": (3.0, 30.0),
            "safety_factor": (0.5, 1.0),
            "f_threshold": (1.0, 1000.0),
            "slope_drop_ratio": (0.05, 1.0),
            "min_wob_span_klbf": (0.5, 50.0),
            "n_bootstrap": (0, 2000),
            "topdrive_max_torque_ft_lbf": (1000.0, 200000.0),
            "day_rate_usd": (0.0, 10_000_000.0),
            "block_m": (1.0, 1000.0),
        }
        for name, (low, high) in limits.items():
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
                raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")

    def analyzer(self) -> FounderPointAnalyzer:
        return FounderPointAnalyzer(
            bit_diameter_in=self.bit_diameter_in,
            safety_factor=self.safety_factor,
            min_wob_span_klbf=self.min_wob_span_klbf,
            f_threshold=self.f_threshold,
            slope_drop_ratio=self.slope_drop_ratio,
            n_bootstrap=int(self.n_bootstrap),
            rpm_normalize=self.rpm_normalize,
        )

    def optimizer(self) -> RoadMapOptimizer:
        return RoadMapOptimizer(
            founder_analyzer=self.analyzer(),
            topdrive_max_torque_ft_lbf=self.topdrive_max_torque_ft_lbf,
            default_day_rate_usd=self.day_rate_usd,
        )


@dataclass
class HoldoutScore:
    """Root mean square errors of ROP on held-out depth blocks, in m/hr."""

    hinge: float
    linear: float
    quadratic: float
    mean: float
    n_fit: int
    n_test: int


@dataclass
class FormationReport:
    """Results of one formation."""

    formation: str
    founder: FounderPointResult
    plan: object
    quadratic_peak_klbf: float
    holdout: HoldoutScore | None
    true_founder_klbf: float = float("nan")
    noise_free_rop_change_pct: float = float("nan")
    samples: pd.DataFrame = field(default_factory=pd.DataFrame)


# ------------------------------------------------------------------------- data
def benchmark_log(seed: int = BENCHMARK_SEED) -> tuple[pd.DataFrame, DrillingDataGenerator]:
    """The synthetic benchmark well of the original, 2,000 to 2,500 m at 0.2 m, for one noise seed."""
    generator = DrillingDataGenerator(random_seed=int(seed))
    return generator.generate_profile(), generator


def read_log(table: str) -> pd.DataFrame:
    """A depth log from CSV text in canonical units.

    The columns need a depth in m, ROP in m/hr, WOB in klbf, RPM in rev/min and surface torque in ft-lbf. The loader of the original also accepts common mnemonics such as DEPT, ROPA, SWOB or TORQ. A ``formation`` column is optional, and a log without it counts as one interval.
    """
    if not table.strip():
        raise ValueError("The table is empty. Paste CSV text, or leave it empty for the synthetic benchmark.")
    try:
        raw = pd.read_csv(io.StringIO(table))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ValueError(f"The table is not readable CSV text ({error}).") from None
    if len(raw) > MAX_ROWS:
        raise ValueError(f"The table has {len(raw)} rows. Split it into logs of at most {MAX_ROWS} rows.")
    df = DrillingDataLoader.harmonize_schema(raw)
    missing = [name for name in REQUIRED if name not in df.columns]
    if missing:
        raise ValueError(f"The table has no column {', '.join(missing)}. Add it, or rename a column to one of {', '.join(REQUIRED)}.")
    for name in REQUIRED:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    df = df.dropna(subset=list(REQUIRED))
    if len(df) < 30:
        raise ValueError(f"The table has {len(df)} complete rows, and the analysis needs at least 30.")
    if "formation" not in df.columns:
        df["formation"] = "All"
    df["formation"] = df["formation"].fillna("Unknown").astype(str)
    return df.reset_index(drop=True)


def teale(wob_klbf: float, torque_ft_lbf: float, rpm: float, rop_m_hr: float, bit_diameter_in: float = 8.5) -> float:
    """Teale mechanical specific energy in psi from field readings."""
    return float(teale_mse(wob_klbf * 1000.0, torque_ft_lbf, rpm, rop_m_hr / 0.3048, bit_diameter=bit_diameter_in))


# ---------------------------------------------------------------------- scoring
def quadratic_peak(wob: np.ndarray, rop: np.ndarray) -> float:
    """WOB at the top of a parabola fitted to ROP, the simple benchmark of the original."""
    a, b, _ = np.polyfit(wob, rop, 2)
    return float(-b / (2.0 * a)) if a < 0 else float("nan")


def _rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(error**2)))


def _hinge_value(result: FounderPointResult, wob: np.ndarray) -> np.ndarray:
    """The fitted response without the range limit of ``predict_rop``."""
    bp = result.fit_breakpoint if not np.isnan(result.fit_breakpoint) else np.inf
    return result.fit_intercept + result.fit_slope_below * wob + (result.fit_slope_above - result.fit_slope_below) * np.maximum(0.0, wob - bp)


def holdout_score(group: pd.DataFrame, settings: Settings) -> HoldoutScore | None:
    """Fit on even depth blocks and score ROP on odd ones.

    Blocks are ``settings.block_m`` long and counted from the top of the log, so on the benchmark well they match the WOB sweeps. ROP is scaled to the median RPM of the fitting blocks when ``rpm_normalize`` is on, for the hinge and for the benchmarks alike. Returns ``None`` when either half is too small or the fit finds no response.
    """
    analyzer = settings.analyzer()
    analyzer.n_bootstrap = 0
    active = analyzer.filter_active_drilling(group)
    if active.empty:
        return None
    block = np.floor((active["depth"] - active["depth"].min()) / settings.block_m).astype(int)
    fit, test = active[block % 2 == 0], active[block % 2 == 1]
    if len(fit) < analyzer.min_samples or len(test) < 5:
        return None
    result = analyzer.analyze(fit, formation_col=None)
    if np.isnan(result.fit_intercept):
        return None
    rpm_ref = float(fit["rpm"].median())

    def target(part: pd.DataFrame) -> np.ndarray:
        rop = part["rop"].to_numpy(float)
        return rop * rpm_ref / part["rpm"].to_numpy(float) if settings.rpm_normalize else rop

    w_fit, y_fit = fit["wob"].to_numpy(float), target(fit)
    w_test, y_test = test["wob"].to_numpy(float), target(test)
    return HoldoutScore(
        hinge=_rmse(_hinge_value(result, w_test) - y_test),
        linear=_rmse(np.polyval(np.polyfit(w_fit, y_fit, 1), w_test) - y_test),
        quadratic=_rmse(np.polyval(np.polyfit(w_fit, y_fit, 2), w_test) - y_test),
        mean=_rmse(np.mean(y_fit) - y_test),
        n_fit=len(fit),
        n_test=len(test),
    )


# --------------------------------------------------------------------- analysis
def analyze_log(
    df: pd.DataFrame,
    settings: Settings = Settings(),
    generator: DrillingDataGenerator | None = None,
) -> Iterator[FormationReport]:
    """Analyze each formation of a depth log in turn.

    With ``generator``, the log is the synthetic benchmark, and the reports also carry the true founder and the noise-free ROP change of the generator.
    """
    settings.check()
    analyzer = settings.analyzer()
    optimizer = settings.optimizer()
    layers = {layer.name: layer for layer in generator.formations} if generator else {}
    for name, group in df.groupby("formation", sort=False):
        if len(group) < analyzer.min_samples:
            continue
        result = analyzer.analyze(group)
        active = analyzer.filter_active_drilling(group)
        if active.empty:
            continue
        plan = optimizer.optimize_interval(group, founder_result=result)
        report = FormationReport(
            formation=str(name),
            founder=result,
            plan=plan,
            quadratic_peak_klbf=quadratic_peak(active["wob"].to_numpy(float), active["rop"].to_numpy(float)),
            holdout=holdout_score(group, settings),
        )
        if name in layers:
            layer = layers[name]
            rpm, flow = active["rpm"].median(), active["flow"].median()

            def truth(wob: float) -> float:
                return float(generator.expected_rop(wob, layer.founder_wob_klbf, layer.drillability_k, layer.ucs_psi, rpm, flow))

            report.true_founder_klbf = layer.founder_wob_klbf
            report.noise_free_rop_change_pct = (truth(plan.recommended_wob_klbf) - truth(plan.baseline_wob_klbf)) / plan.baseline_rop_m_hr * 100.0
        samples = active[["depth", "wob", "rop", "rpm", "torque"]].copy()
        samples["mse_psi"] = analyzer.calculate_mse(samples, off_bottom_torque_ft_lbf=result.details.get("off_bottom_torque_estimate_ft_lbf", 0.0)).to_numpy()
        samples["fitted_rop"] = _hinge_value(result, samples["wob"].to_numpy(float)) if not np.isnan(result.fit_intercept) else np.nan
        report.samples = samples
        yield report


def pct_error(estimate: float, truth: float) -> float:
    return (estimate - truth) / truth * 100.0 if truth and not math.isnan(estimate) else float("nan")


def recovery_table(seed: int = BENCHMARK_SEED, settings: Settings = Settings()) -> pd.DataFrame:
    """The founder recovery table of the original for one noise seed, with held-out ROP scores added."""
    df, generator = benchmark_log(seed)
    rows = []
    for r in analyze_log(df, settings, generator):
        ci = r.founder.details.get("founder_ci_90_klbf", (float("nan"), float("nan")))
        h = r.holdout
        rows.append({
            "formation": r.formation,
            "true_founder_klbf": r.true_founder_klbf,
            "estimated_founder_klbf": r.founder.wob_founder,
            "ci90_low": ci[0],
            "ci90_high": ci[1],
            "error_pct": round(pct_error(r.founder.wob_founder, r.true_founder_klbf), 1),
            "regime": r.founder.regime,
            "quadratic_peak_klbf": round(r.quadratic_peak_klbf, 2),
            "quadratic_peak_error_pct": round(pct_error(r.quadratic_peak_klbf, r.true_founder_klbf), 1),
            "projected_rop_change_pct": r.plan.rop_gain_pct,
            "noise_free_rop_change_pct": round(r.noise_free_rop_change_pct, 1),
            "holdout_rmse_hinge": h.hinge if h else float("nan"),
            "holdout_rmse_linear": h.linear if h else float("nan"),
            "holdout_rmse_quadratic": h.quadratic if h else float("nan"),
            "holdout_rmse_mean": h.mean if h else float("nan"),
        })
    return pd.DataFrame(rows)


def to_csv(df: pd.DataFrame) -> str:
    """A depth log as CSV text, the format of ``read_log``."""
    return df.to_csv(index=False)
