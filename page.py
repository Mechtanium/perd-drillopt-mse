"""The page of the DrillOpt MSE workflow, with the log and the settings on the left.

The Road map tab runs ``analyze`` and shows the founder point, the recommended WOB and the held-out check per formation. The Recovery study tab runs ``recovery_study`` over several noise seeds. The MSE tab computes the Teale MSE of one reading.
"""

import perdlit as pl

from workflow import analyze, mse, recovery_study

SYNTHETIC_FORMATIONS = ["Shale", "Sandstone", "Limestone", "Dolomite", "Sandstone_Lower"]


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.1f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


def formations_of(run: pl.Run) -> list:
    names = [row[1] for row in run.outputs if isinstance(row, (list, tuple)) and row[0] == "founder"]
    return list(dict.fromkeys(names))


# --------------------------------------------------------------------- sidebar
table, problem = "", None
with pl.sidebar:
    pl.header("Depth log")
    source = pl.radio("Source", ["Synthetic benchmark well", "Upload CSV"], key="source")
    seed = 42
    if source == "Upload CSV":
        uploaded = pl.file_uploader(
            "Depth log",
            type=["csv"],
            key="upload",
            help="Columns depth (m), rop (m/hr), wob (klbf), rpm (rev/min), torque (ft-lbf) and an optional formation column.",
        )
        if uploaded is not None:
            table = uploaded.read().decode("utf-8", errors="replace")
            if not table.strip():
                problem = "The file is empty."
    else:
        seed = pl.number_input("Noise seed", 0, 2**31 - 1, 42, 1, key="seed", help="Seed 42 gives the published table of the original.")

    pl.header("Founder analysis")
    bit_diameter_in = pl.number_input("Bit diameter (in)", 3.0, 30.0, 8.5, 0.125, key="bit")
    safety_factor = pl.number_input("Safety factor on the founder", 0.5, 1.0, 0.9, 0.01, key="safety")
    f_threshold = pl.number_input("Minimum F statistic", 1.0, 1000.0, 10.0, 1.0, key="f_threshold")
    slope_drop_ratio = pl.number_input("Maximum slope ratio above the break", 0.05, 1.0, 0.5, 0.05, key="slope_ratio")
    n_bootstrap = pl.number_input("Bootstrap replicates", 0, 2000, 200, 50, key="bootstrap")
    rpm_normalize = pl.checkbox("Scale ROP to the median RPM", True, key="rpm_normalize")
    pl.header("Rig and costs")
    torque_limit = pl.number_input("Top drive torque rating (ft-lbf)", 1000.0, 200000.0, 28000.0, 1000.0, key="torque_limit")
    day_rate = pl.number_input("Rig day rate (USD)", 0.0, 10_000_000.0, 50000.0, 1000.0, key="day_rate")
    block_m = pl.number_input(
        "Hold-out block length (m)", 1.0, 1000.0, 35.0, 1.0, key="block_m", help="The fit uses even blocks and the check uses odd ones."
    )

# ------------------------------------------------------------------------ page
pl.title("DrillOpt MSE founder point and WOB road map")
pl.markdown(
    "The **founder point** is the weight on bit above which the rate of penetration stops rising in proportion to WOB and the mechanical specific energy climbs. "
    "The workflow fits a hinge line of ROP against WOB in each formation, reports the breakpoint as the founder and recommends 90 % of it."
)
if problem:
    pl.markdown(f"**The file cannot be used.** {problem}")
elif source == "Upload CSV" and not table:
    pl.caption("Upload a CSV file in the sidebar to begin.")
ready = problem is None and (source != "Upload CSV" or bool(table))

road_tab, study_tab, mse_tab = pl.tabs(["Road map", "Recovery study", "MSE of one reading"], key="tabs")

with road_tab:
    run = pl.button(
        "Analyze the log",
        callable=analyze,
        kwargs={
            "table": table,
            "seed": int(seed),
            "bit_diameter_in": float(bit_diameter_in),
            "safety_factor": float(safety_factor),
            "f_threshold": float(f_threshold),
            "slope_drop_ratio": float(slope_drop_ratio),
            "n_bootstrap": int(n_bootstrap),
            "rpm_normalize": bool(rpm_normalize),
            "topdrive_max_torque_ft_lbf": float(torque_limit),
            "day_rate_usd": float(day_rate),
            "block_m": float(block_m),
        },
        key="analyze",
        disabled=not ready,
    )
    run_line(run, "The synthetic well takes about one second, and a log of 100,000 rows takes about four seconds.")
    pl.progress(run, field=2, total=5, where=(0, "status"), label=9, key="analyze_progress")

    names = formations_of(run) or (SYNTHETIC_FORMATIONS if source != "Upload CSV" else ["All"])
    formation = pl.selectbox("Formation", names, key="formation")
    founder_row = [(0, "founder"), (1, formation)]
    plan_row = [(0, "plan"), (1, formation)]
    holdout_row = [(0, "holdout"), (1, formation)]

    a, b, c, d = pl.columns(4)
    a.metric("Founder WOB (klbf)", run, field=2, fmt=".2f", where=founder_row)
    b.metric("Quadratic peak, benchmark (klbf)", run, field=6, fmt=".2f", where=founder_row)
    c.metric("Recommended WOB (klbf)", run, field=3, fmt=".1f", where=plan_row)
    d.metric("Projected ROP change (%)", run, field=6, fmt="+.1f", where=plan_row)
    if source != "Upload CSV":
        a, b = pl.columns(2)
        a.metric("True founder of the generator (klbf)", run, field=7, fmt=".1f", where=founder_row)
        b.metric("Noise-free ROP change (%)", run, field=8, fmt="+.1f", where=holdout_row)
    pl.caption(
        "The quadratic peak is the WOB at the top of a parabola fitted to the same data, the simple benchmark of the original. "
        "On the synthetic well it lands 23 % to 62 % above the true founder, while the hinge lands within about 3 %."
    )

    pl.subheader("Held-out check of the ROP response")
    a, b, c, d = pl.columns(4)
    a.metric("Hinge RMSE (m/hr)", run, field=2, fmt=".2f", where=holdout_row)
    b.metric("Straight line RMSE", run, field=3, fmt=".2f", where=holdout_row)
    c.metric("Parabola RMSE", run, field=4, fmt=".2f", where=holdout_row)
    d.metric("Mean ROP RMSE", run, field=5, fmt=".2f", where=holdout_row)
    pl.caption(
        "The models are fitted on even depth blocks and scored on odd ones. On the synthetic well the hinge error matches the ROP noise of 0.4 m/hr, "
        "which is expected because the generator builds the same shape. This is a check of the estimator, not a validation on real rock."
    )

    pl.subheader("ROP and MSE against WOB")
    pl.line_chart(
        run, x=2, y=[3, 4], where=[(0, "curve"), (1, formation)], labels=["WOB (klbf)", "ROP (m/hr)"],
        legend=["Measured, median per bin", "Fitted hinge"], height=300, key="rop_curve",
    )
    pl.line_chart(
        run, x=2, y=5, where=[(0, "curve"), (1, formation)], labels=["WOB (klbf)", "MSE (psi)"],
        legend=["Median MSE per bin"], height=240, key="mse_curve",
    )
    pl.subheader("MSE along depth")
    pl.line_chart(
        run, x=2, y=5, where=[(0, "sample"), (1, formation)], labels=["Depth (m)", "MSE (psi)"], height=240, key="mse_depth",
    )
    pl.subheader("All formations")
    pl.feed(
        run, fields=[1, 2, 3, 4, 6, 7, 9], where=(0, "founder"),
        labels=["Formation", "Founder (klbf)", "CI 90 % low", "CI 90 % high", "Quadratic peak", "True founder", "Regime"],
        height=200, key="founders", empty="The founders appear after the analysis.",
    )
    pl.feed(
        run, fields=[1, 2, 3, 4, 5, 6, 7, 8, 9], where=(0, "plan"),
        labels=["Formation", "Base WOB", "Recommended WOB", "Base ROP", "Projected ROP", "Gain %", "Hours saved", "Cost saved (USD)", "Advisories"],
        height=200, key="plans", empty="The road map appears after the analysis.",
    )
    pl.caption("The projected ROP changes are in-sample and measured against the median of a WOB sweep, so they are not expected savings.")

with study_tab:
    pl.markdown(
        "The study regenerates the synthetic well with new noise for each seed and repeats the founder recovery check. "
        "The default seeds 1000 and up were not used to build the method."
    )
    a, b = pl.columns(2)
    first_seed = a.number_input("First seed", 0, 2**31 - 202, 1000, 1, key="first_seed")
    seeds = b.number_input("Seeds", 1, 200, 10, 1, key="seeds")
    study = pl.button(
        "Run the study", callable=recovery_study, kwargs={"first_seed": int(first_seed), "seeds": int(seeds)}, key="study",
    )
    run_line(study, "A seed takes about a quarter of a second, so the default ten seeds take a few seconds.")
    pl.progress(study, field=2, total=int(seeds), where=(0, "progress"), key="study_progress")
    pl.feed(
        study, fields=[1, 2, 4, 5, 6, 7, 8], where=(0, "summary"),
        labels=["Formation", "Detected", "Mean abs error %", "Max abs error %", "Parabola mean abs error %", "Hinge RMSE", "Best benchmark RMSE"],
        height=220, key="summary", empty="The summary appears after the last seed.",
    )
    pl.line_chart(
        study, x=2, y=[3, 4], where=[(0, "seed"), (1, "Dolomite")], labels=["Seed", "Founder error (%)"],
        legend=["Hinge", "Quadratic peak"], height=260, key="study_chart",
    )
    pl.caption("The chart shows the dolomite, the formation with the largest errors.")

with mse_tab:
    a, b, c, d = pl.columns(4)
    wob = a.number_input("WOB (klbf)", 0.0, 500.0, 30.0, 1.0, key="mse_wob")
    torque = b.number_input("Torque (ft-lbf)", 0.0, 200000.0, 12000.0, 100.0, key="mse_torque")
    rpm = c.number_input("RPM", 0.0, 1000.0, 120.0, 1.0, key="mse_rpm")
    rop = d.number_input("ROP (m/hr)", 0.01, 500.0, 20.0, 0.5, key="mse_rop")
    one = pl.button(
        "Compute MSE",
        callable=mse,
        kwargs={"wob_klbf": float(wob), "torque_ft_lbf": float(torque), "rpm": float(rpm), "rop_m_hr": float(rop), "bit_diameter_in": float(bit_diameter_in)},
        key="mse",
    )
    run_line(one, "Instant.")
    if one.state == "done" and isinstance(one.result, (int, float)):
        pl.metric("Teale MSE (psi)", round(float(one.result)), fmt=",.0f")
    else:
        pl.metric("Teale MSE (psi)", "Not computed yet")
    pl.markdown("$$\\mathrm{MSE} = \\frac{W}{A_b} + \\frac{120 \\pi N T}{A_b R}$$")
    pl.caption("W is the WOB in lbf, A_b the bit area in square inches, N the RPM, T the torque in ft-lbf and R the ROP in ft/hr.")

pl.caption(
    "Method and synthetic well by Tiago Meilan, DrillOpt-Engine, MIT licence. All results here come from a synthetic well. No field data has been run through the method."
)
