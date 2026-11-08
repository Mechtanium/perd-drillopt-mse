"""
Drilling Log Loader
===================
Loads depth-indexed drilling logs and maps them to canonical channels:
- LAS 1.2 / 2.0 via ``lasio``: curve units are read from the header and every mapped
  channel is converted to the canonical unit with ``UnitConverter``. A blank or
  unrecognized unit raises ``UnitError`` (it can be declared with ``unit_overrides``).
- CSV and Parquet carry no unit metadata: channels are assumed to be in canonical
  units unless ``units`` is given, in which case the same conversion is applied.

Canonical channels and units:
    depth [m], rop [m/hr], wob [klbf], rpm [rev/min], torque [ft-lbf],
    flow [gpm], spp [psi], gamma [gAPI]

Author: Tiago Meilan
Project: DrillOpt-Engine
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Union
import lasio
import pandas as pd

from .unit_converter import UnitConverter as UC


# Canonical alias dictionary mapping curve mnemonics to canonical names.
# Only measured depth is accepted for "depth" (TVD is a different quantity).
MNEMONIC_MAP: Dict[str, List[str]] = {
    "depth": ["DEPTH", "DEPT", "MD", "MEASURED_DEPTH", "BIT_DEPTH", "HOLE_DEPTH"],
    "rop": ["ROP", "ROPA", "ROP_AVG", "RATE_OF_PENETRATION", "ROP5", "ROPM"],
    "wob": ["WOB", "SWOB", "DWOB", "WEIGHT_ON_BIT", "WOB_AVG", "WOB_SURF"],
    "rpm": ["RPM", "SRPM", "DRPM", "SURF_RPM", "BIT_RPM", "ROTARY_SPEED"],
    "torque": ["TORQUE", "TORQ", "STOR", "SURF_TORQUE", "BIT_TORQUE", "TORQUE_AVG"],
    "flow": ["FLOW", "FLOW_IN", "FLOWIN", "PUMP_FLOW", "FLOW_RATE", "Q_PUMP"],
    "spp": ["SPP", "STANDPIPE_PRESSURE", "PUMP_PRESS", "PUMP_PRESSURE", "PRESS_SPP"],
    "gamma": ["GR", "GAM", "GAMMA", "GR_CAL", "GAMMA_RAY", "GRD"],
}

CANONICAL_UNITS: Dict[str, str] = {
    "depth": "m", "rop": "m/hr", "wob": "klbf", "rpm": "rev/min",
    "torque": "ft-lbf", "flow": "gpm", "spp": "psi", "gamma": "gAPI",
}

_identity: Callable = lambda v: v  # noqa: E731

# Accepted unit spellings (normalized: upper case, no spaces) -> converter to canonical
UNIT_CONVERSIONS: Dict[str, Dict[str, Callable]] = {
    "depth": {"M": _identity, "METER": _identity, "METERS": _identity,
              "FT": UC.ft_to_m, "F": UC.ft_to_m, "FEET": UC.ft_to_m},
    "rop": {"M/HR": _identity, "M/H": _identity, "MPH": _identity,
            "FT/HR": UC.ft_hr_to_m_hr, "FT/H": UC.ft_hr_to_m_hr, "F/HR": UC.ft_hr_to_m_hr,
            "FPH": UC.ft_hr_to_m_hr},
    "wob": {"KLBF": _identity, "KLB": _identity, "KLBS": _identity, "KIPS": _identity,
            "LBF": lambda v: v / 1000.0, "LB": lambda v: v / 1000.0,
            "KN": UC.kn_to_klbf, "N": lambda v: UC.kn_to_klbf(v / 1000.0),
            "TONNE": UC.tonnes_to_klbf, "TONNES": UC.tonnes_to_klbf},
    "rpm": {"RPM": _identity, "REV/MIN": _identity, "1/MIN": _identity, "C/MIN": _identity},
    "torque": {"FT-LBF": _identity, "FT.LBF": _identity, "FTLBF": _identity, "LBF.FT": _identity,
               "LBF-FT": _identity, "FT-LB": _identity, "FT.LB": _identity, "FTLB": _identity,
               "KFT-LBF": lambda v: v * 1000.0, "KFT.LBF": lambda v: v * 1000.0,
               "KFTLB": lambda v: v * 1000.0, "KFT.LB": lambda v: v * 1000.0,
               "N.M": UC.nm_to_ft_lbf, "NM": UC.nm_to_ft_lbf, "N-M": UC.nm_to_ft_lbf,
               "KN.M": lambda v: UC.nm_to_ft_lbf(v * 1000.0),
               "KNM": lambda v: UC.nm_to_ft_lbf(v * 1000.0),
               "KN-M": lambda v: UC.nm_to_ft_lbf(v * 1000.0)},
    "flow": {"GPM": _identity, "GAL/MIN": _identity, "USGPM": _identity,
             "L/MIN": UC.lpm_to_gpm, "LPM": UC.lpm_to_gpm,
             "M3/MIN": lambda v: UC.lpm_to_gpm(v * 1000.0),
             "M3/S": lambda v: UC.lpm_to_gpm(v * 60000.0)},
    "spp": {"PSI": _identity, "PSIG": _identity, "BAR": UC.bar_to_psi,
            "KPA": lambda v: UC.mpa_to_psi(v / 1000.0), "MPA": UC.mpa_to_psi},
    "gamma": {"GAPI": _identity, "API": _identity},
}


class UnitError(ValueError):
    """Raised when a curve unit is missing or not recognized."""


def _normalize_unit(unit: Optional[str]) -> str:
    return (unit or "").upper().replace(" ", "")


def convert_to_canonical(values, channel: str, unit: Optional[str], source: str = ""):
    """Converts one channel to its canonical unit or raises ``UnitError``."""
    table = UNIT_CONVERSIONS[channel]
    key = _normalize_unit(unit)
    if key not in table:
        where = f" (curve '{source}')" if source else ""
        raise UnitError(
            f"Channel '{channel}'{where}: unit '{unit}' is "
            f"{'missing' if not key else 'not recognized'}. Accepted: {sorted(table)}. "
            "Declare it with unit_overrides / units if the file header is wrong or blank."
        )
    return table[key](values)


class DrillingDataLoader:
    """Loads drilling logs from LAS, CSV and Parquet into canonical channels and units."""

    @classmethod
    def load_file(
        cls,
        file_path: Union[str, Path],
        units: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """Loads a .las, .csv or .parquet file. ``units`` maps canonical channel -> unit."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        ext = path.suffix.lower()
        if ext == ".las":
            return cls.load_las(path, unit_overrides=units)
        if ext == ".csv":
            return cls.load_csv(path, units=units)
        if ext in (".parquet", ".pq"):
            return cls.load_parquet(path, units=units)
        raise ValueError(f"Unsupported drilling file format: {ext}. Expected .las, .csv, or .parquet")

    @classmethod
    def load_las(
        cls,
        file_path: Union[str, Path],
        unit_overrides: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """
        Parses a LAS file, maps mnemonics and converts every mapped channel to canonical
        units using the curve units in the header. ``unit_overrides`` (canonical channel
        -> unit) replaces the header unit for that channel.
        """
        las = lasio.read(str(file_path))
        df = las.df().reset_index()
        header_units = {c.mnemonic.upper().strip(): c.unit for c in las.curves}
        rename = cls._mapping(df.columns)
        unit_overrides = unit_overrides or {}

        out = df.rename(columns=rename).copy()
        for raw, canonical in rename.items():
            unit = unit_overrides.get(canonical, header_units.get(raw.upper().strip(), ""))
            out[canonical] = convert_to_canonical(out[canonical].to_numpy(dtype=float), canonical, unit, raw)
        return cls._finalize(out)

    @classmethod
    def load_csv(cls, file_path: Union[str, Path], units: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """Loads a CSV log. Without ``units`` the channels are assumed canonical."""
        return cls.harmonize_schema(pd.read_csv(file_path), units=units)

    @classmethod
    def load_parquet(cls, file_path: Union[str, Path], units: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """Loads a Parquet log. Without ``units`` the channels are assumed canonical."""
        return cls.harmonize_schema(pd.read_parquet(file_path), units=units)

    @staticmethod
    def _mapping(columns) -> Dict[str, str]:
        raw_cols = {str(col).upper().strip(): col for col in columns}
        rename: Dict[str, str] = {}
        for canonical, aliases in MNEMONIC_MAP.items():
            for alias in aliases:
                if alias in raw_cols:
                    rename[raw_cols[alias]] = canonical
                    break
        return rename

    @staticmethod
    def _finalize(df: pd.DataFrame) -> pd.DataFrame:
        if "depth" in df.columns:
            df = df.sort_values(by="depth").reset_index(drop=True)
        return df

    @classmethod
    def harmonize_schema(cls, df: pd.DataFrame, units: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """
        Maps raw column mnemonics to canonical names. If ``units`` is given
        (canonical channel -> unit), those channels are converted to canonical units.
        """
        out = df.rename(columns=cls._mapping(df.columns)).copy()
        for canonical, unit in (units or {}).items():
            if canonical not in UNIT_CONVERSIONS:
                raise UnitError(f"Unknown channel '{canonical}' in units.")
            if canonical in out.columns:
                out[canonical] = convert_to_canonical(out[canonical].to_numpy(dtype=float), canonical, unit)
        return cls._finalize(out)

    @staticmethod
    def inspect_coverage(df: pd.DataFrame) -> Dict[str, Dict[str, Union[bool, float]]]:
        """Reports which primary channels are present and the share of non-null samples."""
        report = {}
        for col in ["depth", "rop", "wob", "rpm", "torque"]:
            exists = col in df.columns
            valid_pct = float(df[col].notna().mean() * 100.0) if exists else 0.0
            report[col] = {"present": exists, "valid_percentage": round(valid_pct, 2)}
        return report
