"""
Unit tests for DrillingDataLoader module.
"""

import tempfile
from pathlib import Path
import pandas as pd
import pytest
from src.data.loader import DrillingDataLoader, MNEMONIC_MAP


def test_mnemonic_map_coverage():
    assert "depth" in MNEMONIC_MAP
    assert "rop" in MNEMONIC_MAP
    assert "wob" in MNEMONIC_MAP
    assert "rpm" in MNEMONIC_MAP
    assert "torque" in MNEMONIC_MAP


def test_harmonize_schema():
    raw_df = pd.DataFrame({
        "DEPT": [1500.0, 1500.2, 1500.4],
        "ROPA": [25.0, 26.5, 24.8],
        "SWOB": [22.0, 22.5, 23.0],
        "SRPM": [110.0, 110.0, 110.0],
        "STOR": [12000.0, 12500.0, 12200.0],
        "FLOWIN": [600.0, 600.0, 600.0],
        "STANDPIPE_PRESSURE": [3200.0, 3250.0, 3220.0],
        "GR": [65.0, 70.0, 68.0],
    })

    harmonized = DrillingDataLoader.harmonize_schema(raw_df)

    expected_cols = ["depth", "rop", "wob", "rpm", "torque", "flow", "spp", "gamma"]
    for col in expected_cols:
        assert col in harmonized.columns, f"Expected {col} to be harmonized"

    coverage = DrillingDataLoader.inspect_coverage(harmonized)
    for col in ["depth", "rop", "wob", "rpm", "torque"]:
        assert coverage[col]["present"] is True
        assert coverage[col]["valid_percentage"] == 100.0


def test_csv_roundtrip(tmp_path: Path):
    file_path = tmp_path / "test_telemetry.csv"
    sample_df = pd.DataFrame({
        "DEPTH": [2000.0, 2001.0],
        "ROP": [15.0, 16.0],
        "WOB": [20.0, 22.0],
        "RPM": [120.0, 120.0],
        "TORQUE": [10000.0, 10500.0],
    })
    sample_df.to_csv(file_path, index=False)

    loaded = DrillingDataLoader.load_file(file_path)
    assert "depth" in loaded.columns
    assert len(loaded) == 2
    assert loaded["wob"].iloc[1] == 22.0


def _write_las(path, curves):
    import lasio
    las = lasio.LASFile()
    for mnem, unit, values in curves:
        las.append_curve(mnem, values, unit=unit)
    las.write(str(path), version=2.0)


def test_las_units_are_converted_to_canonical(tmp_path: Path):
    import numpy as np
    from src.data.unit_converter import UnitConverter as UC
    path = tmp_path / "metric.las"
    _write_las(path, [
        ("DEPT", "FT", np.array([6561.68, 6562.34])),
        ("ROP", "FT/HR", np.array([65.6168, 32.8084])),
        ("WOB", "KN", np.array([100.0, 120.0])),
        ("TORQUE", "KN.M", np.array([10.0, 12.0])),
        ("FLOW", "L/MIN", np.array([2000.0, 2100.0])),
        ("SPP", "BAR", np.array([200.0, 210.0])),
    ])
    df = DrillingDataLoader.load_file(path)
    assert np.allclose(df["depth"], [2000.0, 2000.2], atol=1e-3)
    assert np.allclose(df["rop"], [20.0, 10.0], atol=1e-4)
    assert np.allclose(df["wob"], UC.kn_to_klbf(np.array([100.0, 120.0])))
    assert np.allclose(df["torque"], UC.nm_to_ft_lbf(np.array([10000.0, 12000.0])))
    assert np.allclose(df["flow"], UC.lpm_to_gpm(np.array([2000.0, 2100.0])))
    assert np.allclose(df["spp"], UC.bar_to_psi(np.array([200.0, 210.0])))


def test_las_unknown_or_blank_unit_raises(tmp_path: Path):
    import numpy as np
    from src.data.loader import UnitError
    path = tmp_path / "bad.las"
    _write_las(path, [("DEPT", "M", np.array([1.0, 2.0])), ("WOB", "", np.array([20.0, 21.0]))])
    with pytest.raises(UnitError, match="wob"):
        DrillingDataLoader.load_file(path)
    # The unit can be declared explicitly
    df = DrillingDataLoader.load_las(path, unit_overrides={"wob": "klbf"})
    assert df["wob"].tolist() == [20.0, 21.0]

    path2 = tmp_path / "bad2.las"
    _write_las(path2, [("DEPT", "M", np.array([1.0, 2.0])), ("TORQUE", "FURLONG", np.array([1.0, 2.0]))])
    with pytest.raises(UnitError, match="not recognized"):
        DrillingDataLoader.load_file(path2)


def test_tvd_is_not_used_as_depth():
    raw = pd.DataFrame({"TVD": [1000.0, 1001.0], "ROP": [10.0, 11.0]})
    out = DrillingDataLoader.harmonize_schema(raw)
    assert "depth" not in out.columns
    assert "TVD" in out.columns


def test_csv_units_argument_converts(tmp_path: Path):
    file_path = tmp_path / "ft.csv"
    pd.DataFrame({"MD": [3280.84], "ROP": [32.8084], "WOB": [20.0]}).to_csv(file_path, index=False)
    out = DrillingDataLoader.load_file(file_path, units={"depth": "ft", "rop": "ft/hr"})
    assert out["depth"].iloc[0] == pytest.approx(1000.0, abs=1e-3)
    assert out["rop"].iloc[0] == pytest.approx(10.0, abs=1e-4)
    assert out["wob"].iloc[0] == 20.0
