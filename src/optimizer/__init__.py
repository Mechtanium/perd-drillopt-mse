"""
Drilling Parameter Optimization Package
=======================================
Post-well analysis of a depth log, one formation at a time:
- Founder point detection (hinge regression of ROP on WOB, after Dupriest & Koederitz 2005)
- WOB recommendation within the tested range and top-drive torque limit
- ROP projection from the fitted ROP-WOB response (can be negative), with the
  resulting drilling time and rig cost arithmetic
- Recovery check against the synthetic benchmark (``validation``)

Author: Tiago Meilan
Project: DrillOpt-Engine
"""

from .founder_point import FounderPointAnalyzer, FounderPointResult
from .road_map import RoadMapOptimizer, DrillingEnvelope, OptimizationResult

__all__ = [
    "FounderPointAnalyzer",
    "FounderPointResult",
    "RoadMapOptimizer",
    "DrillingEnvelope",
    "OptimizationResult",
]
