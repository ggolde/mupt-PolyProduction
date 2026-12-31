"""
Single units as generators, e.g. the core of a star polymer
"""

import numpy as np
from networkx import Graph

from ...mupr.primitives.primitive import Primitive

from .._common import Site, UnitLabel
from ..conventions import DEFAULT_CONNECTOR_CONVENTIONS, ConnectorConventions
from ..isomers.keys import UnitKey
from ..lexicon import Lexicon, UnitEntry
from ..topology import GRAPH_ENDS, NODE_UNIT
from .base import SimpleGenerator


#region Generators
class UnitGenerator(SimpleGenerator):
    """
    A single unit as a generator, e.g. a star's core

    Every graph is one node, keyed UnitKey(label), and generating draws no random numbers. The graph's ends are the
    unit's walks: their distinct entries start it and their distinct exits end it, in walk order, so a unit with no
    walks (a hub) has empty ends.

    Composites wrap a SMILES or Primitive component as UnitGenerator(component, label=component_label), so the
    unit's residue name is its component label

    Parameters
    ----------
    unit : str | Primitive | UnitEntry
        The unit, as a SMILES with linker map numbers, a Primitive, or a UnitEntry (whose label must be label)
    label : UnitLabel
        The unit's label, and its residue name once realized
    conventions : ConnectorConventions, default DEFAULT_CONNECTOR_CONVENTIONS
        The unit's connector conventions
    embed_random_seed : int, default 0
        Seed for embedding the unit's coordinates
    """

    def __init__(
        self,
        unit: str | Primitive | UnitEntry,
        *,
        label: UnitLabel,
        conventions: ConnectorConventions = DEFAULT_CONNECTOR_CONVENTIONS,
        embed_random_seed: int = 0,
    ) -> None:
        super().__init__(Lexicon.from_units(
            {label: unit},
            conventions=conventions,
            embed_random_seed=embed_random_seed,
        ))

        ## 1) the one key, and the ends every graph shares
        self._key = UnitKey(label)
        walks = self._lexicon.walks(self._key)
        # N.B.: walks may share a connector (e.g. AB2 [*:1]C([*:2])[*:2]), which is listed once
        self._ends: dict[str, tuple[Site, ...]] = {
            "start": tuple(dict.fromkeys((0, entry) for entry, _ in walks)),
            "end": tuple(dict.fromkeys((0, exit_) for _, exit_ in walks)),
        }

    @property
    def label(self) -> UnitLabel:
        """The unit's label"""
        return self._key.label

    @property
    def key(self) -> UnitKey:
        """The key of the one node of every graph"""
        return self._key

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        G = Graph(**{GRAPH_ENDS: dict(self._ends)})
        G.add_node(0, **{NODE_UNIT: self._key})
        return G

    def __repr__(self) -> str:
        return f"UnitGenerator(label={self.label!r})"
