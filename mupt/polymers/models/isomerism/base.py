"""
The interface every isomerism model implements, the gaps between the units it draws for, and what a gap does

Isomerism models are independent: none is aware of any other. A model sees only the positions of the units it draws
for; every other unit in between is a gap, whatever that unit is (e.g. in an ethylene-styrene copolymer with only
styrene in a model, the ethylene units)
"""

from abc import ABC, abstractmethod
from collections.abc import Collection, Hashable, Sequence
from typing import ClassVar, Final, Literal, Optional

import numpy as np

from ..._common import UnitLabel
from ...isomers.axes.base import IsomerismAxis
from ...lexicon.entry import UnitEntry

type AcrossGaps = Literal["reset", "carry"]  # what a gap does to a model's memory of the previous unit

_ACROSS_GAPS_OPTIONS: Final = ("reset", "carry")


#region IsomerismModel
class IsomerismModel[V: Hashable](ABC):
    """
    Draws one isomer value per applicable unit in a chain, along one isomerism axis

    A model draws only for the units it applies to (see applies_to), and is told how many units it doesn't apply to
    sit between consecutive ones (see gaps_between), since what a gap does depends on the mechanism being modelled

    Random numbers: every model draws a fixed number of uniforms per call plus a fixed number per unit it draws
    for, never depending on the gaps or labels, so gaps never shift the random stream later chains see

    Parameters
    ----------
    units : Collection[UnitLabel], optional
        The units this model draws for; None (default) means every unit its axis applies to
    """
    axis_type: ClassVar[type[IsomerismAxis]]  # the class of axis this model draws values of

    def __init__(self, units: Optional[Collection[UnitLabel]] = None) -> None:
        _check_units(units)
        self._units = None if (units is None) else frozenset(units)

    @property
    def units(self) -> Optional[frozenset[UnitLabel]]:
        """The units this model draws for; None means every unit its axis applies to"""
        return self._units

    @property
    @abstractmethod
    def axis(self) -> IsomerismAxis[V]:
        """The axis this model draws values of, pinned by the model's own arguments"""
        ...

    @property
    @abstractmethod
    def values(self) -> frozenset[V]:
        """Every value this model can emit"""
        ...

    def applies_to(self, entry: UnitEntry) -> bool:
        """Whether this model draws for a unit: it's one of `units` (if given), and the axis's domain isn't empty"""
        if (self._units is not None) and (entry.label not in self._units):
            return False
        return bool(self.axis.domain(entry))

    def sample(self, labels: Sequence[UnitLabel], gaps: Sequence[int], rng: np.random.Generator) -> list[V]:
        """
        Draw one value per unit this model draws for, in chain order

        Parameters
        ----------
        labels : Sequence[UnitLabel]
            The unit at each position drawn for; lets models condition on units (e.g. cotacticity), though the
            tacticity models ignore it
        gaps : Sequence[int]
            The number of units not drawn for before each position, since the previous one drawn for (see
            gaps_between); gaps[0] counts those since the chain's start. Most models ignore gaps[0]; a catalyst site
            that switches at every insertion doesn't
        rng : np.random.Generator
            The random stream; a fixed number of uniforms is drawn per call and per position, whatever the gaps

        Returns
        -------
        values : list[V]
            One value per position, each in `values`
        """
        labels, gaps = list(labels), list(gaps)
        _check_labels_and_gaps(labels, gaps)
        return self._sample(labels, gaps, rng)

    @abstractmethod
    def _sample(self, labels: list[UnitLabel], gaps: list[int], rng: np.random.Generator) -> list[V]:
        """Draw the values, given checked labels and gaps (see sample)"""
        ...

    def _units_repr(self) -> str:
        """The units argument for a repr, or "" if it's the default"""
        return "" if (self._units is None) else f"units={sorted(self._units)}"


#region Gaps
def gaps_between(drawn_for: Sequence[bool]) -> list[int]:
    """
    The gap before each position a model draws for, given which positions of a chain it draws for

    E.g. E-S-E-E-S-S, drawn for the S units, gives [1, 2, 0]: one entry per position drawn for, counting the other
    units since the previous one (or since the chain's start, for the first)
    """
    gaps: list[int] = []
    run = 0  # units not drawn for, since the last one drawn for
    for is_drawn in drawn_for:
        if is_drawn:
            gaps.append(run)
            run = 0
        else:
            run += 1

    return gaps


def restarts_after_gaps(gaps: Sequence[int], across_gaps: AcrossGaps) -> list[bool]:
    """
    Where a model's memory of the previous unit is lost, for MarkovChain.walk's restarts

    Under "reset", after every gap (the first position's entry is ignored by walk); under "carry", nowhere, as if the
    units drawn for were adjacent
    """
    _check_across_gaps(across_gaps)
    return [(gap > 0) and (across_gaps == "reset") for gap in gaps]


#region IsomerismModel validation
def _check_units(units: object) -> None:
    """Check units are None or a collection of str labels (not one str)"""
    if units is None:
        return
    if isinstance(units, str) or not isinstance(units, Collection):
        raise TypeError(f"units must be a collection of unit labels (e.g. a list), not {units!r}")
    for label in units:
        if not isinstance(label, str):
            raise TypeError(f"Unit labels must be str, not {type(label).__name__} ({label!r})")


def _check_labels_and_gaps(labels: list[object], gaps: list[object]) -> None:
    """Check there's one gap per label, and gaps are non-negative ints"""
    if len(labels) != len(gaps):
        raise ValueError(f"Need one gap per label, got {len(gaps)} gaps for {len(labels)} labels")
    for gap in gaps:
        if isinstance(gap, bool) or not isinstance(gap, (int, np.integer)) or gap < 0:
            raise ValueError(f"Gaps must be non-negative ints, got {gaps}")


#region Shared model validation
def _check_probability(name: str, value: float) -> None:
    """Check a probability is in [0, 1]"""
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def _check_across_gaps(across_gaps: object) -> None:
    """Check across_gaps is one of the options"""
    if across_gaps not in _ACROSS_GAPS_OPTIONS:
        raise ValueError(f"across_gaps must be one of {_ACROSS_GAPS_OPTIONS}, got {across_gaps!r}")
