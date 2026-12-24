"""The interface every isomerism axis implements"""

from abc import ABC, abstractmethod
from collections.abc import Hashable
from typing import TYPE_CHECKING, ClassVar

from ....mupr.primitives.primitive import Primitive

from ..._common import AxisName

if TYPE_CHECKING:
    from ...lexicon.entry import UnitEntry


class IsomerismAxis[V: Hashable](ABC):
    """
    One polymer-level choice for a unit: a named, finite set of values, and how each is applied

    Concrete axes should be frozen dataclasses, so axes with the same parameters are equal and hash the same

    Attributes
    ----------
    name : AxisName
        The axis's name, also its keyword in queries; class-level for axes without parameters
    order : int
        Priority; axes are applied in increasing order (marker axes 0, stereo axes 10), ties broken by name.
        Axes with equal order must commute
    """
    name: ClassVar[AxisName]
    order: ClassVar[int]

    @abstractmethod
    def domain(self, entry: "UnitEntry") -> tuple[V, ...]:
        """
        The values this axis offers for a unit, computed on its base Primitive; () if the axis doesn't apply

        Parameters
        ----------
        entry : UnitEntry
            The unit

        Returns
        -------
        values : tuple[V, ...]
            The axis's semantic values for this unit (e.g. PLUS, MINUS)
        """
        ...

    @abstractmethod
    def apply(self, unit: Primitive, value: V, entry: "UnitEntry") -> Primitive:
        """
        Set this axis to a value on a unit

        `unit` is the Primitive left by the axes applied before this one. Connectors, walks and paths must come from
        it, through entry.view_of(unit) and entry.conventions.walks(entry.label, unit); never from entry.view,
        entry.connectors or entry.walks, which describe the base Primitive that an earlier axis may have changed.
        An axis that needs new geometry edits the view and builds the result with entry.unit_from_mol, which embeds
        with the entry's seed

        Parameters
        ----------
        unit : Primitive
            The unit as left by earlier axes; never mutated
        value : V
            A value in this axis's domain
        entry : UnitEntry
            The unit's entry: its label, conventions, and RDKit conversions (view_of, unit_from_mol)

        Returns
        -------
        unit : Primitive
            `unit` itself if the value changes nothing, otherwise a new Primitive with this axis set to it
        """
        ...

    def coerce(self, value: object) -> V:
        """Turn friendly input into a domain value; by default, returns it unchanged"""
        return value
