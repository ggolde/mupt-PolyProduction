"""Isomerism axes: the ways a unit's template can vary without it becoming a different repeat unit"""

from .base import IsomerismAxis as IsomerismAxis
from .regio import (
    UNSWAPPED as UNSWAPPED,
    MarkerSwap as MarkerSwap,
    swap_markers as swap_markers,
)
from .stereo import (
    BackboneTacticity as BackboneTacticity,
    StereoSense as StereoSense,
)
