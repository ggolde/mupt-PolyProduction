"""
Series: components joined end to end, in order, each one's end bonded to the next one's start
"""

from collections.abc import Mapping, Sequence
from warnings import warn

import numpy as np
from networkx import Graph

from ...mupr.primitives.primitive import Primitive

from .._common import ComponentLabel
from ..lexicon import UnitEntry
from ..topology import GRAPH_ENDS
from .base import CompositeGenerator, TopologyGenerator, _check_label_types


#region Series
class SeriesGenerator(CompositeGenerator):
    """
    Two or more components joined end to end, in order: e.g. block copolymers, or a dendron on a chain

    Each component is drawn by its own generator, so it brings its own units, size, sequence, isomerism and end
    groups; a block copolymer's length is the sum of its blocks'. Each component's end bonds to the next one's start,
    paired by compatibility as at a junction, so the ends between components must be left free (uncapped). The
    series' ends are the first component's start and the last component's end, so series nest. Isomers aren't
    correlated across joins.

    Units sit under one composite per component instance, labelled by its component, e.g. chain -> PS -> sty units,
    then PMMA -> mma units

    Parameters
    ----------
    components : Mapping[ComponentLabel, TopologyGenerator | str | Primitive | UnitEntry]
        The generators by label, e.g. {"PS": ps, "PMMA": pmma}; a bare unit is wrapped as a UnitGenerator
    order : Sequence[ComponentLabel]
        Component labels in the order they're joined, e.g. ("PS", "PMMA", "PS") for an ABA triblock; a label may
        repeat, and each occurrence is drawn on its own

    Warns
    -----
    UserWarning
        If some component is never used by order
    """

    def __init__(
        self,
        components: Mapping[ComponentLabel, "TopologyGenerator | str | Primitive | UnitEntry"],
        order: Sequence[ComponentLabel],
    ) -> None:
        super().__init__(components)
        _check_order(order, self._components)
        self._order = tuple(order)
        if unused := [label for label in self._components if label not in self._order]:
            warn(f"Component(s) {unused} are never used by the order {list(self._order)}", stacklevel=2)

    @property
    def order(self) -> tuple[ComponentLabel, ...]:
        """The component labels in the order they're joined"""
        return self._order

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        """
        Draw one series: each component in order, each one's end joined to the next one's start

        Random numbers are drawn component by component, in order
        """
        G = Graph()
        ends = [self._add_component(G, label, rng) for label in self._order]
        for upstream, downstream in zip(ends, ends[1:]):
            self._join(G, upstream["end"], downstream["start"])

        G.graph[GRAPH_ENDS] = {"start": ends[0]["start"], "end": ends[-1]["end"]}
        return G

    def __repr__(self) -> str:
        return f"SeriesGenerator(order={list(self._order)})"


#region Series validation
def _check_order(order: object, components: Mapping[ComponentLabel, TopologyGenerator]) -> None:
    """Require a sequence of at least two component labels"""
    if isinstance(order, str) or not isinstance(order, Sequence):
        raise TypeError(f"The order must be a sequence of component labels, got {order!r}")
    if len(order) < 2:
        raise ValueError(f"A series needs at least two components in its order, got {list(order)}")
    _check_label_types(order, "The order")
    if unknown := sorted({label for label in order if label not in components}):
        raise ValueError(f"Component(s) {unknown} of the order aren't among the components {list(components)}")
