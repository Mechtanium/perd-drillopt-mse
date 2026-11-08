"""
Founder Recovery Check on the Synthetic Benchmark
=================================================
Measures how well ``FounderPointAnalyzer`` recovers the founder WOB that the
generator encodes for each formation, and how the road-map ROP projection compares
with the generator's noise-free ROP at the same WOB.

What this does and does not show: the generator defines the founder as the end of
the linear ROP-WOB segment, and the analyzer looks for exactly that shape. A small
error therefore shows that the estimator works on data that follow its assumptions
(with noise, finite sampling and a WOB sweep); it says nothing about whether real
rock behaves this way. For comparison, the table also reports the WOB of the maximum
of a quadratic fit, a common simpler definition, which is biased high when ROP keeps
rising slowly past the founder.

Usage:
    python -m src.optimizer.validation            # seed 42 table + 20-seed summary

Author: Tiago Meilan
Project: DrillOpt-Engine
"""

from typing import Iterable, Optional
import numpy as np
import pandas as pd

from ..data.generator import DrillingDataGenerator
from .founder_point import FounderPointAnalyzer
from .road_map import RoadMapOptimizer


def _quadratic_peak(w: np.ndarray, rop: np.ndarray) -> float:
    a, b, _ = np.polyfit(w, rop, 2)
    return float(-b / (2.0 * a)) if a < 0 else float("nan")


def founder_recovery_table(
    random_seed: int = 42,
    analyzer: Optional[FounderPointAnalyzer] = None,
) -> pd.DataFrame:
    """One row per formation: true vs estimated founder, errors and ROP projection check."""
    gen = DrillingDataGenerator(random_seed=random_seed)
    df = gen.generate_profile()
    analyzer = analyzer or FounderPointAnalyzer()
    optimizer = RoadMapOptimizer(founder_analyzer=analyzer)
    layers = {lay.name: lay for lay in gen.formations}

    rows = []
    for name, group in df.groupby("formation", sort=False):
        lay = layers[name]
        res = analyzer.analyze(group)
        opt = optimizer.optimize_interval(group, founder_result=res)
        active = analyzer.filter_active_drilling(group)
        quad = _quadratic_peak(active["wob"].to_numpy(), active["rop"].to_numpy())

        rpm, flow = active["rpm"].median(), active["flow"].median()
        true_rop = lambda w: float(gen.expected_rop(  # noqa: E731
            w, lay.founder_wob_klbf, lay.drillability_k, lay.ucs_psi, rpm, flow))
        true_change = (
            (true_rop(opt.recommended_wob_klbf) - true_rop(opt.baseline_wob_klbf))
            / opt.baseline_rop_m_hr * 100.0
        )
        ci = res.details.get("founder_ci_90_klbf", (np.nan, np.nan))
        rows.append({
            "formation": name,
            "true_founder_klbf": lay.founder_wob_klbf,
            "estimated_founder_klbf": res.wob_founder,
            "ci90_low": ci[0],
            "ci90_high": ci[1],
            "error_pct": round((res.wob_founder - lay.founder_wob_klbf) / lay.founder_wob_klbf * 100.0, 1),
            "regime": res.regime,
            "quadratic_peak_klbf": round(quad, 2),
            "quadratic_peak_error_pct": round((quad - lay.founder_wob_klbf) / lay.founder_wob_klbf * 100.0, 1),
            "projected_rop_change_pct": opt.rop_gain_pct,
            "noise_free_rop_change_pct": round(true_change, 1),
        })
    return pd.DataFrame(rows)


def founder_recovery_study(seeds: Iterable[int] = range(20)) -> pd.DataFrame:
    """Repeats ``founder_recovery_table`` over several noise seeds and summarizes per formation."""
    tables = [founder_recovery_table(random_seed=s).assign(seed=s) for s in seeds]
    all_rows = pd.concat(tables, ignore_index=True)
    all_rows["abs_error_pct"] = all_rows["error_pct"].abs()
    all_rows["abs_quad_error_pct"] = all_rows["quadratic_peak_error_pct"].abs()
    return all_rows.groupby("formation", sort=False).agg(
        runs=("seed", "count"),
        detected=("regime", lambda r: int((r == "founder_detected").sum())),
        mean_abs_error_pct=("abs_error_pct", "mean"),
        max_abs_error_pct=("abs_error_pct", "max"),
        quad_peak_mean_abs_error_pct=("abs_quad_error_pct", "mean"),
    ).round(2)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print("Seed 42 (the committed benchmark):")
    print(founder_recovery_table(42).to_string(index=False))
    print("\nNoise seeds 0-19:")
    print(founder_recovery_study(range(20)).to_string())
