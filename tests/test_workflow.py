"""The operations of the workflow, called as PERD calls them."""

import asyncio
import json

import pytest
from perd_worker.compiler import compile_contract

import drillopt_mse as d
import workflow


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


async def feed(rows):
    for row in rows:
        yield row


def test_the_operations_compile_with_all_four_modes():
    assert compile_contract("drillopt_mse", workflow.workflow) is not None
    modes = {name: op.mode for name, op in workflow.workflow.ops.items()}
    assert sorted(modes) == ["analyze", "founder_from_samples", "mse", "mse_stream", "recovery_study"]
    assert len(set(modes.values())) == 4


@pytest.fixture(scope="module")
def rows():
    return collect(workflow.analyze(n_bootstrap=50))


def test_analyze_streams_typed_rows_for_each_formation(rows):
    types = workflow.workflow.ops["analyze"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    kinds = [row[0] for row in rows]
    assert kinds.count("founder") == kinds.count("plan") == kinds.count("holdout") == 5
    assert kinds.count("sample") == 2501
    founders = {row[1]: row for row in rows if row[0] == "founder"}
    assert founders["Limestone"][2] == pytest.approx(38.13)
    assert founders["Limestone"][7] == 38.0
    assert all(row[9] == "founder_detected" for row in founders.values())
    plans = {row[1]: row for row in rows if row[0] == "plan"}
    assert plans["Dolomite"][6] == pytest.approx(14.9)


def test_analyze_reads_an_uploaded_log():
    df, _ = d.benchmark_log(7)
    shale = df[df["formation"] == "Shale"]
    out = collect(workflow.analyze(table=shale.to_csv(index=False), n_bootstrap=0))
    founder = next(row for row in out if row[0] == "founder")
    assert founder[1] == "Shale" and founder[9] == "founder_detected"
    assert founder[7] != founder[7]  # NaN, no truth for an upload
    assert abs(founder[2] - 24.0) < 1.0


def test_recovery_study_ends_with_a_summary():
    out = collect(workflow.recovery_study(first_seed=1000, seeds=2))
    assert [row[2] for row in out if row[0] == "progress"] == [1.0, 2.0]
    summary = [row for row in out if row[0] == "summary"]
    assert len(summary) == 5 and all(row[2] == 2.0 for row in summary)
    assert all(row[7] < row[8] for row in summary)


def test_mse_is_the_teale_value():
    assert workflow.mse(30, 12000, 120, 20, 8.5) == pytest.approx(d.teale(30, 12000, 120, 20, 8.5))


def test_mse_stream_answers_each_reading():
    readings = [(2000.0 + i, 20.0, 10.0, 120.0, 9000.0) for i in range(4)] + [(2004.0, 20.0, 0.0, 120.0, 9000.0)]
    out = collect(workflow.mse_stream(feed(readings), window=3))
    assert len(out) == 5
    assert out[0][1] == pytest.approx(d.teale(20, 9000, 120, 10))
    assert out[4][1] != out[4][1] and out[4][2] == pytest.approx(out[3][2])


def test_founder_from_samples_finds_a_break():
    df, _ = d.benchmark_log(42)
    part = df[df["formation"] == "Sandstone"][["depth", "wob", "rop", "rpm", "torque"]]
    result = json.loads(asyncio.run(workflow.founder_from_samples(feed(list(part.itertuples(index=False, name=None))))))
    assert result["regime"] == "founder_detected"
    assert result["founder_klbf"] == pytest.approx(32.21)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: collect(workflow.analyze(seed=-1)), "seed"),
        (lambda: collect(workflow.analyze(safety_factor=3.0)), "safety_factor"),
        (lambda: collect(workflow.analyze(table="x,y\n1,2\n")), "no column"),
        (lambda: collect(workflow.recovery_study(seeds=0)), "seeds"),
        (lambda: workflow.mse(rop_m_hr=0.0), "rop_m_hr"),
        (lambda: collect(workflow.mse_stream(feed([(1.0, 2.0)]))), "5 values"),
        (lambda: asyncio.run(workflow.founder_from_samples(feed([(1.0, 2.0, 3.0, 4.0, 5.0)]))), "at least 15"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_importing_the_workflow_loads_no_heavy_package():
    import subprocess
    import sys

    code = "import sys, workflow; print(any(m in sys.modules for m in ('pandas', 'scipy', 'drillopt_mse')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(__import__('pathlib').Path(workflow.__file__).parent))
    assert out.stdout.strip() == "False", out.stderr
