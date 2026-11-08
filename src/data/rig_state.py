"""
Rig State Classification Module
================================
Identifies the operational state of the rig from surface channels (WOB, RPM, flow, ROP).
Distinguishes between:
- DRILLING_ROTARY: On bottom, pumping, penetrating and rotating
- DRILLING_SLIDING: On bottom, pumping and penetrating without surface rotation (motor)
- REAMING: Pumping and rotating without drilling (hole conditioning)
- CIRCULATING: Pumping without rotation and without drilling
- CONNECTION: No pumping, no rotation, no WOB
- TRIPPING_OR_STATIC: Any other combination

Author: Tiago Meilan
Project: DrillOpt-Engine
"""

from enum import Enum
import numpy as np
import pandas as pd


class RigState(str, Enum):
    DRILLING_ROTARY = "DRILLING_ROTARY"
    DRILLING_SLIDING = "DRILLING_SLIDING"
    REAMING = "REAMING"
    CIRCULATING = "CIRCULATING"
    CONNECTION = "CONNECTION"
    TRIPPING_OR_STATIC = "TRIPPING_OR_STATIC"


class RigStateClassifier:
    """Classifies continuous telemetry intervals into discrete operational rig states."""

    def __init__(
        self,
        min_wob_klbf: float = 2.0,
        min_rpm: float = 15.0,
        min_flow_gpm: float = 100.0,
        min_rop_m_hr: float = 0.5,
    ):
        self.min_wob_klbf = min_wob_klbf
        self.min_rpm = min_rpm
        self.min_flow_gpm = min_flow_gpm
        self.min_rop_m_hr = min_rop_m_hr

    def _classify(self, wob, rpm, flow, rop) -> np.ndarray:
        """Single rule set shared by ``classify_row`` and ``classify_dataframe``.

        Rules, evaluated in order:
        1. on bottom (WOB), pumping and penetrating (ROP): rotating -> DRILLING_ROTARY,
           not rotating -> DRILLING_SLIDING
        2. otherwise pumping and rotating -> REAMING
        3. otherwise pumping -> CIRCULATING
        4. no pumping, no rotation, no WOB -> CONNECTION
        5. anything else -> TRIPPING_OR_STATIC
        Bit depth vs hole depth is not used, so on/off bottom is inferred from WOB only.
        """
        wob, rpm, flow, rop = (np.nan_to_num(np.asarray(x, dtype=float)) for x in (wob, rpm, flow, rop))
        pumping = flow >= self.min_flow_gpm
        rotating = rpm >= self.min_rpm
        on_bottom = wob >= self.min_wob_klbf
        penetrating = rop >= self.min_rop_m_hr
        drilling = on_bottom & pumping & penetrating
        conditions = [
            drilling & rotating,
            drilling & ~rotating,
            ~drilling & pumping & rotating,
            ~drilling & pumping & ~rotating,
            ~pumping & ~rotating & ~on_bottom,
        ]
        choices = [
            RigState.DRILLING_ROTARY.value,
            RigState.DRILLING_SLIDING.value,
            RigState.REAMING.value,
            RigState.CIRCULATING.value,
            RigState.CONNECTION.value,
        ]
        return np.select(conditions, choices, default=RigState.TRIPPING_OR_STATIC.value)

    def classify_row(self, wob: float, rpm: float, flow: float, rop: float) -> RigState:
        """Rig state for a single sample (same rules as ``classify_dataframe``)."""
        return RigState(str(self._classify([wob], [rpm], [flow], [rop])[0]))

    def classify_dataframe(
        self,
        df: pd.DataFrame,
        wob_col: str = "wob",
        rpm_col: str = "rpm",
        flow_col: str = "flow",
        rop_col: str = "rop",
        output_col: str = "rig_state",
    ) -> pd.DataFrame:
        """
        Adds ``output_col`` with the rig state and a boolean ``is_on_bottom`` column
        (True for rotary or sliding drilling). Missing channels are treated as zero.
        """
        df_out = df.copy()
        zeros = np.zeros(len(df_out))
        get = lambda c: df_out[c].to_numpy(dtype=float) if c in df_out.columns else zeros  # noqa: E731
        df_out[output_col] = self._classify(get(wob_col), get(rpm_col), get(flow_col), get(rop_col))
        df_out["is_on_bottom"] = df_out[output_col].isin([
            RigState.DRILLING_ROTARY.value,
            RigState.DRILLING_SLIDING.value,
        ])
        return df_out

    @staticmethod
    def filter_active_drilling(df: pd.DataFrame, state_col: str = "rig_state") -> pd.DataFrame:
        """Convenience filter that returns only intervals of active on-bottom drilling."""
        if state_col not in df.columns:
            return df
        return df[df[state_col] == RigState.DRILLING_ROTARY.value].copy()
