"""DrillOpt MSE as a PERD workflow.

The operations serve the founder point analysis of Tiago Meilan's DrillOpt-Engine. ``analyze`` finds the founder point per formation, recommends a weight on bit and scores the fitted ROP response on held-out depth blocks. ``recovery_study`` repeats the founder recovery check of the original over several noise seeds of the synthetic well. ``mse`` computes the Teale mechanical specific energy of one reading. ``mse_stream`` turns a live stream of readings into MSE values, and ``founder_from_samples`` analyzes a stream of readings as one interval. The method itself lives in ``drillopt_mse.py`` and ``src/``.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from collections import deque
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamInput, WorkflowStreamOutput, workflow

from user_files import table_of

# One row type for analyze, so the page can filter the stream by its first field.
Row = WorkflowStreamOutput[str, str, float, float, float, float, float, float, float, str]


def _check(name: str, value: float, low: float, high: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


def _num(value: float) -> float:
    """A finite float, with NaN for a missing value."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _settings(**values: Any):
    import drillopt_mse as d

    settings = d.Settings(**values)
    settings.check()
    return settings


def _analyze_rows(table: str, seed: int, settings: Any, curve_bins: int) -> Iterator[tuple]:
    import numpy as np

    import drillopt_mse as d

    if table.strip():
        df, generator = d.read_log(table), None
        source = "uploaded log"
    else:
        df, generator = d.benchmark_log(seed)
        source = f"synthetic benchmark, seed {seed}"
    names = list(dict.fromkeys(df["formation"]))
    yield "status", "", 0.0, float(len(names)), float(len(df)), 0.0, 0.0, 0.0, 0.0, f"Read the {source}, {len(df)} rows."
    for index, r in enumerate(d.analyze_log(df, settings, generator), 1):
        f, p, h = r.founder, r.plan, r.holdout
        ci = f.details.get("founder_ci_90_klbf", (math.nan, math.nan))
        yield (
            "founder", r.formation, _num(f.wob_founder), _num(ci[0]), _num(ci[1]), _num(p.recommended_wob_klbf),
            _num(r.quadratic_peak_klbf), _num(r.true_founder_klbf), _num(f.confidence_score), f.regime,
        )
        yield (
            "plan", r.formation, _num(p.baseline_wob_klbf), _num(p.recommended_wob_klbf), _num(p.baseline_rop_m_hr),
            _num(p.projected_rop_m_hr), _num(p.rop_gain_pct), _num(p.hours_saved), _num(p.cost_savings_usd),
            " ".join(p.advisories),
        )
        if h is not None:
            yield (
                "holdout", r.formation, _num(h.hinge), _num(h.linear), _num(h.quadratic), _num(h.mean),
                float(h.n_fit), float(h.n_test), _num(r.noise_free_rop_change_pct), "",
            )
        s = r.samples
        edges = np.linspace(s["wob"].min(), s["wob"].max(), curve_bins + 1)
        which = np.clip(np.digitize(s["wob"], edges) - 1, 0, curve_bins - 1)
        for b in range(curve_bins):
            part = s[which == b]
            if len(part):
                yield (
                    "curve", r.formation, _num(part["wob"].mean()), _num(part["rop"].median()),
                    _num(part["fitted_rop"].mean()), _num(part["mse_psi"].median()), float(len(part)), 0.0, 0.0, "",
                )
        for row in s.itertuples(index=False):
            yield (
                "sample", r.formation, _num(row.depth), _num(row.wob), _num(row.rop), _num(row.mse_psi),
                _num(row.fitted_rop), _num(row.torque), _num(row.rpm), "",
            )
        yield "status", r.formation, float(index), float(len(names)), 0.0, 0.0, 0.0, 0.0, 0.0, f"Analyzed {r.formation}."


@workflow.output_stream
async def analyze(
    table: str = "",
    seed: int = 42,
    bit_diameter_in: float = 8.5,
    safety_factor: float = 0.9,
    f_threshold: float = 10.0,
    slope_drop_ratio: float = 0.5,
    n_bootstrap: int = 200,
    rpm_normalize: bool = True,
    topdrive_max_torque_ft_lbf: float = 28000.0,
    day_rate_usd: float = 50000.0,
    block_m: float = 35.0,
    curve_bins: int = 25,
    data: WorkflowData = None,
) -> Row:
    """Find the founder point per formation, recommend a WOB and score the fit on held-out depth blocks.

    ``table`` is CSV text of a depth log with the columns depth (m), rop (m/hr), wob (klbf), rpm (rev/min) and torque (ft-lbf), and an optional formation column. Empty, it stands for the synthetic benchmark well of the original for the noise ``seed``. The hold-out check fits on even blocks of ``block_m`` metres and scores on odd ones.

    The answers are rows of ten fields, and field 0 names their kind.

    - ``("status", formation, done, formations, rows, 0, 0, 0, 0, message)``
    - ``("founder", formation, founder klbf, CI low, CI high, recommended WOB, quadratic peak, true founder, R2, regime)``
    - ``("plan", formation, base WOB, recommended WOB, base ROP, projected ROP, gain %, hours saved, cost saved USD, advisories)``
    - ``("holdout", formation, RMSE hinge, RMSE line, RMSE parabola, RMSE mean, fit rows, test rows, noise-free gain %, "")``
    - ``("curve", formation, WOB, median ROP, fitted ROP, median MSE psi, rows, 0, 0, "")``
    - ``("sample", formation, depth, WOB, ROP, MSE psi, fitted ROP, torque, RPM, "")``

    The true founder and the noise-free gain are NaN for an uploaded log.

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check("seed", seed, 0, 2**31 - 1)
    _check("curve_bins", curve_bins, 5, 200)
    settings = _settings(
        bit_diameter_in=bit_diameter_in, safety_factor=safety_factor, f_threshold=f_threshold,
        slope_drop_ratio=slope_drop_ratio, n_bootstrap=n_bootstrap, rpm_normalize=rpm_normalize,
        topdrive_max_torque_ft_lbf=topdrive_max_torque_ft_lbf, day_rate_usd=day_rate_usd, block_m=block_m,
    )
    async for row in _from_thread(_analyze_rows(table, int(seed), settings, int(curve_bins))):
        yield row


def _study_rows(first_seed: int, seeds: int) -> Iterator[tuple]:
    import pandas as pd

    import drillopt_mse as d

    tables = []
    for number, seed in enumerate(range(first_seed, first_seed + seeds), 1):
        t = d.recovery_table(seed)
        tables.append(t)
        for r in t.itertuples(index=False):
            yield (
                "seed", r.formation, float(seed), _num(r.error_pct), _num(r.quadratic_peak_error_pct),
                _num(r.holdout_rmse_hinge), _num(r.holdout_rmse_linear), _num(r.holdout_rmse_quadratic),
                _num(r.holdout_rmse_mean), r.regime,
            )
        yield "progress", "", float(number), float(seeds), 0.0, 0.0, 0.0, 0.0, 0.0, f"Seed {seed} done."
    rows = pd.concat(tables)
    for name, g in rows.groupby("formation", sort=False):
        yield (
            "summary", str(name), float((g["regime"] == "founder_detected").sum()), float(len(g)),
            _num(g["error_pct"].abs().mean()), _num(g["error_pct"].abs().max()),
            _num(g["quadratic_peak_error_pct"].abs().mean()), _num(g["holdout_rmse_hinge"].mean()),
            _num(g[["holdout_rmse_linear", "holdout_rmse_quadratic", "holdout_rmse_mean"]].mean().min()), "",
        )


@workflow.output_stream
async def recovery_study(first_seed: int = 1000, seeds: int = 10) -> Row:
    """Repeat the founder recovery check on several noise seeds of the synthetic well.

    The default seeds 1000 and up differ from seed 42 of the published table and from the seeds 0 to 19 of the original study, so they act as fresh data.

    - ``("seed", formation, seed, founder error %, parabola error %, RMSE hinge, RMSE line, RMSE parabola, RMSE mean, regime)``
    - ``("progress", "", seeds done, seeds, 0, 0, 0, 0, 0, message)``
    - ``("summary", formation, detected, runs, mean abs error %, max abs error %, parabola mean abs error %, mean RMSE hinge, best benchmark RMSE, "")``
    """
    _check("first_seed", first_seed, 0, 2**31 - 1 - 200)
    _check("seeds", seeds, 1, 200)
    async for row in _from_thread(_study_rows(int(first_seed), int(seeds))):
        yield row


@workflow.unary
def mse(
    wob_klbf: float = 30.0,
    torque_ft_lbf: float = 12000.0,
    rpm: float = 120.0,
    rop_m_hr: float = 20.0,
    bit_diameter_in: float = 8.5,
) -> float:
    """Teale mechanical specific energy in psi of one reading, from WOB, surface torque, RPM, ROP and the bit size."""
    _check("wob_klbf", wob_klbf, 0, 500)
    _check("torque_ft_lbf", torque_ft_lbf, 0, 200000)
    _check("rpm", rpm, 0, 1000)
    _check("rop_m_hr", rop_m_hr, 0.01, 500)
    _check("bit_diameter_in", bit_diameter_in, 3, 30)
    import drillopt_mse as d

    return d.teale(wob_klbf, torque_ft_lbf, rpm, rop_m_hr, bit_diameter_in)


def _reading(item: Any, size: int) -> tuple:
    values = tuple(item) if isinstance(item, (tuple, list)) else (item,)
    if len(values) != size:
        raise ValueError(f"A reading needs {size} values, and this one has {len(values)}.")
    return values


@workflow.bi_di
async def mse_stream(
    readings: WorkflowStreamInput[float, float, float, float, float],
    bit_diameter_in: float = 8.5,
    window: int = 25,
) -> WorkflowStreamOutput[float, float, float]:
    """Mechanical specific energy of live readings, for surveillance while drilling.

    The readings are ``(depth m, WOB klbf, ROP m/hr, RPM, torque ft-lbf)``. The answers are ``(depth, MSE psi, rolling median MSE psi)``, with the median over the last ``window`` readings. Readings with no ROP give NaN.
    """
    _check("bit_diameter_in", bit_diameter_in, 3, 30)
    _check("window", window, 1, 10000)
    import numpy as np

    import drillopt_mse as d

    recent: deque[float] = deque(maxlen=int(window))
    async for item in readings:
        depth, wob, rop, rpm, torque = (float(v) for v in _reading(item, 5))
        value = d.teale(wob, torque, rpm, rop, bit_diameter_in) if rop > 0 else math.nan
        if math.isfinite(value):
            recent.append(value)
        yield depth, value, float(np.median(recent)) if recent else math.nan


@workflow.input_stream
async def founder_from_samples(
    readings: WorkflowStreamInput[float, float, float, float, float],
    bit_diameter_in: float = 8.5,
    safety_factor: float = 0.9,
    f_threshold: float = 10.0,
    slope_drop_ratio: float = 0.5,
) -> str:
    """Founder point of one interval from a stream of readings ``(depth m, WOB klbf, ROP m/hr, RPM, torque ft-lbf)``.

    The readings should come from one formation. The result is JSON text with the regime, the founder WOB, its 90 % interval, the recommended WOB, the slopes of the fit and the number of samples.
    """
    settings = _settings(
        bit_diameter_in=bit_diameter_in, safety_factor=safety_factor, f_threshold=f_threshold,
        slope_drop_ratio=slope_drop_ratio,
    )
    rows = [tuple(float(v) for v in _reading(item, 5)) async for item in readings]
    if len(rows) < 15:
        raise ValueError(f"The stream has {len(rows)} readings, and the analysis needs at least 15.")

    def work() -> str:
        import pandas as pd

        df = pd.DataFrame(rows, columns=["depth", "wob", "rop", "rpm", "torque"])
        f = settings.analyzer().analyze(df, formation_col=None)
        ci = f.details.get("founder_ci_90_klbf", (None, None))

        def clean(v: Any) -> Any:
            return None if isinstance(v, float) and not math.isfinite(v) else v

        return json.dumps({
            "regime": f.regime,
            "founder_klbf": clean(f.wob_founder),
            "ci90_klbf": [clean(ci[0]), clean(ci[1])],
            "recommended_wob_klbf": clean(f.wob_recommended),
            "slope_below": clean(f.fit_slope_below),
            "slope_above": clean(f.fit_slope_above),
            "r2": clean(f.confidence_score),
            "wob_tested_range_klbf": list(f.wob_tested_range),
            "n_samples": f.details.get("n_samples", 0),
            "reason": f.details.get("reason", ""),
        })

    return await asyncio.to_thread(work)
