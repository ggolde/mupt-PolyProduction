"""
The generator hierarchy: the interface every topology generator shares, and the two kinds of generator

A topology generator is a complete recipe for one kind of polymer: its units, the statistics it draws chains from,
and how its units join. Each call to generate_topology() draws one topology graph (see topology.py), and realize()
turns a batch of them into a universe (see realize.py). Realized units keep their template coordinates; placing
chains is left to the placement module.

    TopologyGenerator       the interface: template(key) and _generate_topology(rng); seeding, batches and realization
    SimpleGenerator         built from one Lexicon, e.g. UnitGenerator, ChainGenerator and TreeGenerator
    CompositeGenerator      built from other generators (its components), e.g. SeriesGenerator, GraftGenerator and
                            BranchedGenerator
"""

from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Optional

import numpy as np
from networkx import Graph

from ...mupr.primitives import RootPrimitive
from ...mupr.primitives.primitive import Primitive

from .._common import ComponentLabel, ConnectorSelector, Node, SeedLike, Site, as_rng
from ..conventions import ConnectorConventions, connector_marker, free_connectors
from ..exceptions import ConventionError, UnknownComponentError
from ..isomers.keys import UnitKey
from ..lexicon import Lexicon, UnitEntry
from ..realize import combine_universes, realize_universe
from ..topology import EDGE_BONDS, GRAPH_ENDS, NODE_COMPONENT_IDS, NODE_UNIT, group_sites, pair_connectors


#region Generators
class TopologyGenerator(ABC):
    """
    Abstract base class for topology generators

    Subclasses implement _generate_topology(rng), which draws ONE topology graph from a numpy Generator, and
    template(), which looks up the template of every key those graphs use. Seeding, batches and realization are
    handled here. Most generators subclass
    SimpleGenerator or CompositeGenerator instead, which implement template()
    """

    @abstractmethod
    def template(self, key: UnitKey) -> Primitive:
        """The (shared) template of a key this generator's graphs use; copy it before changing it"""
        ...

    def generate_topology(self, seed: SeedLike = None) -> Graph:
        """
        Draw one topology graph

        Parameters
        ----------
        seed : SeedLike, optional
            A seed, or a Generator whose stream is continued (as composites pass to their components, so a whole
            molecule draws from one stream); None draws from a fresh, unseeded stream
        """
        return self._generate_topology(as_rng(seed))

    @abstractmethod
    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        """Draw one topology graph, taking any random numbers from rng"""
        ...

    def generate_topologies(self, n: int, seed: SeedLike = None) -> list[Graph]:
        """
        Draw n topology graphs from one random stream, so the same seed always gives the same graphs

        Parameters
        ----------
        n : int
            How many graphs to draw (may be 0)
        seed : SeedLike, optional
            A seed, or a Generator whose stream is continued; None draws from a fresh, unseeded stream
        """
        _check_count(n)

        rng = as_rng(seed)
        return [self._generate_topology(rng) for _ in range(n)]

    def realize(
        self,
        n: int,
        seed: SeedLike = None,
        universe: Optional[RootPrimitive] = None,
        label: Hashable = "universe",
    ) -> RootPrimitive:
        """
        Draw n topology graphs and realize them as a new universe, one chain each

        Parameters
        ----------
        n : int
            How many chains to draw (may be 0)
        seed : SeedLike, optional
            Passed to generate_topologies
        universe : RootPrimitive, optional
            If given, the result is a NEW universe holding copies of its chains, then the new ones (e.g. for blends);
            the given universe is unchanged
        label : Hashable, default "universe"
            The label of the universe returned
        """
        generated = realize_universe(self.generate_topologies(n, seed), self.template, label=label)
        if universe is None:
            return generated

        # GG: FLAG:OPTO combine_universes copies the chains just realized a second time; could attach them directly
        return combine_universes(universe, generated, label=label)


class SimpleGenerator(TopologyGenerator):
    """
    Abstract base class for generators built from one lexicon, e.g. UnitGenerator, ChainGenerator and TreeGenerator

    Subclasses build their lexicon (adding any axes first), pass it to __init__, and implement _generate_topology().
    Every template is built here, so embedding failures surface at construction

    Parameters
    ----------
    lexicon : Lexicon
        Every unit (and isomer) this generator's graphs use; the generator takes ownership of it
    """

    def __init__(self, lexicon: Lexicon) -> None:
        _check_lexicon(lexicon)
        self._lexicon = lexicon
        self._lexicon.build_all()

    @property
    def lexicon(self) -> Lexicon:
        """The lexicon every key of this generator's graphs is looked up in"""
        return self._lexicon

    @property
    def conventions(self) -> ConnectorConventions:
        """The connector conventions of every unit"""
        return self._lexicon.conventions

    @property
    def keys(self) -> tuple[UnitKey, ...]:
        """The key of every isomer of every unit, read from the lexicon"""
        return tuple(self._lexicon.get_keys())

    def template(self, key: UnitKey) -> Primitive:
        return self._lexicon[key]


class CompositeGenerator(TopologyGenerator):
    """
    Abstract base class for generators built from other generators (their components), e.g. SeriesGenerator,
    GraftGenerator and BranchedGenerator

    Subclasses implement _generate_topology(), adding components' graphs and joining their ends. Each component's keys
    are namespaced by prefixing its label to UnitKey.component, and template() strips that label and forwards the
    lookup to the component, so component lexicons are never merged and nested composites route one level at a time.

    Components need not share connector conventions: a join bonds only connectors whose markers are compatible, and
    raises otherwise. Each component draws its own isomers, so e.g. tacticity isn't carried across a join

    Parameters
    ----------
    components : Mapping[ComponentLabel, TopologyGenerator | str | Primitive | UnitEntry]
        Each component by label. A bare SMILES, Primitive or UnitEntry is wrapped as
        UnitGenerator(component, label=component_label), with its default conventions and seed; build the
        UnitGenerator yourself for others
    """

    def __init__(self, components: Mapping[ComponentLabel, "TopologyGenerator | str | Primitive | UnitEntry"]) -> None:
        from .unit import UnitGenerator  # N.B.: imported here, since unit.py imports this module

        _check_components(components)
        self._components: dict[ComponentLabel, TopologyGenerator] = {}
        for label, component in components.items():
            _check_component_label(label)
            if isinstance(component, (str, Primitive, UnitEntry)):
                component = UnitGenerator(component, label=label)
            _check_component(label, component)
            self._components[label] = component

    @property
    def components(self) -> Mapping[ComponentLabel, TopologyGenerator]:
        """Every component, by label (read-only)"""
        return MappingProxyType(self._components)

    def template(self, key: UnitKey) -> Primitive:
        """
        The template of a namespaced key, from the component its first component label names

        Raises
        ------
        UnknownComponentError
            If the key's component path is empty, or doesn't start with a component of this generator
        """
        _check_component_path(key, self._components)
        label, *inner = key.component
        return self._components[label].template(replace(key, component=tuple(inner)))

    # Helpers for subclasses
    def _add_component(self, G: Graph, label: ComponentLabel, rng: np.random.Generator) -> dict[str, tuple[Site, ...]]:
        """
        Generate one instance of a component into G, and return its ends

        The component's nodes are renumbered to follow G's, each key's component path is prefixed with label, and each
        node's component ids with a fresh instance id (how many components G already holds), so two instances of one
        component get distinct parents when realized

        Returns
        -------
        ends : dict[str, tuple[Site, ...]]
            The instance's "start" and "end" sites, renumbered into G (empty if the component's graph has none)
        """
        _check_component_label_known(label, self._components)
        part = self._components[label].generate_topology(rng)

        ## 1) where the instance goes: its first node, and its instance id
        offset = G.number_of_nodes()
        instance = _next_instance(G)

        ## 2) its nodes and edges, renumbered and namespaced
        number = {node: offset + i for i, node in enumerate(part.nodes)}
        for node, data in part.nodes(data=True):
            key = data[NODE_UNIT]
            G.add_node(number[node], **{
                NODE_UNIT: replace(key, component=(label, *key.component)),
                NODE_COMPONENT_IDS: (instance, *data.get(NODE_COMPONENT_IDS, ())),
            })
        for u, v, bonds in part.edges(data=EDGE_BONDS):
            G.add_edge(number[u], number[v], **{EDGE_BONDS: tuple(
                ((number[node_a], idx_a), (number[node_b], idx_b)) for (node_a, idx_a), (node_b, idx_b) in bonds
            )})

        ends = part.graph.get(GRAPH_ENDS, {})
        return {side: tuple((number[node], idx) for node, idx in ends.get(side, ())) for side in ("start", "end")}

    def _join(self, G: Graph, upstream: Sequence[Site], downstream: Sequence[Site], *, partial: bool = False) -> None:
        """
        Bond two lists of free sites in G, e.g. one component's end to the next one's start in a series

        Each upstream site bonds the one downstream site it's compatible with (see topology.pair_connectors); the bonds
        between one pair of nodes share one edge, written upstream first. With partial=True, downstream may have more
        sites than upstream, the extra ones staying free (e.g. a cap's other connectors)

        Raises
        ------
        ConventionError
            If the sites can't be paired one way (e.g. an end was capped, so there's nothing to join)
        """
        try:
            pairs = pair_connectors(
                self._connectors_at(G, upstream), self._connectors_at(G, downstream), partial=partial,
            )
        except ConventionError as error:
            raise ConventionError(
                f"Can't join the sites {list(upstream)} to {list(downstream)}: {error}"
            ) from error

        for i, j in pairs:
            (u, idx_u), (v, idx_v) = upstream[i], downstream[j]
            bonds = G.edges[u, v][EDGE_BONDS] if G.has_edge(u, v) else ()
            G.add_edge(u, v, **{EDGE_BONDS: (*bonds, ((u, idx_u), (v, idx_v)))})

    def _add_end_groups(
        self,
        G: Graph,
        sites: Sequence[Site],
        end_groups: Mapping[ConnectorSelector, ComponentLabel],
        rng: np.random.Generator,
        where: str,
    ) -> None:
        """
        Cap free sites of G with end-group components, e.g. the free ends of a branched molecule's leaf strands

        The sites are grouped by the end groups' selectors (see topology.group_sites); each group gets its own instance
        of its selector's component, bonded through that instance's free connectors with partial=True, so numbered
        connectors are preferred over wildcards and a cap's other connectors stay free. Caps are added in the order of
        the groups' first sites, each drawing its own random numbers (a bare unit draws none); sites no selector picks
        stay free

        Raises
        ------
        ConventionError
            If a selector picks an incomplete or ambiguous group, or a cap can't bond its group in exactly one way,
            naming `where` and the selector
        """
        markers = [connector_marker(connector) for connector in self._connectors_at(G, sites)]
        try:
            groups = group_sites(sites, markers, end_groups)
        except ConventionError as error:
            raise ConventionError(f"Can't pick the end groups at {where}: {error}") from error

        for selector, group in groups:
            first = G.number_of_nodes()
            self._add_component(G, end_groups[selector], rng)
            try:
                self._join(G, list(group), self._free_sites_of(G, range(first, G.number_of_nodes())), partial=True)
            except ConventionError as error:
                raise ConventionError(
                    f"The end group {selector!r}: {end_groups[selector]!r} can't cap {list(group)} at {where}: {error}"
                ) from error

    def _free_sites_of(self, G: Graph, nodes: Iterable[Node]) -> list[Site]:
        """The free sites of some nodes of G, in node order, then connector order"""
        free = []
        for node in nodes:
            used = {
                site for nbr in G[node] for bond in G.edges[node, nbr][EDGE_BONDS] for site in bond if site[0] == node
            }
            n_connectors = len(free_connectors(self.template(G.nodes[node][NODE_UNIT])))
            free.extend((node, idx) for idx in range(n_connectors) if (node, idx) not in used)
        return free

    def _connectors_at(self, G: Graph, sites: Sequence[Site]) -> list:
        """The template connector at each site of G"""
        return [free_connectors(self.template(G.nodes[node][NODE_UNIT]))[idx] for node, idx in sites]


def _next_instance(G: Graph) -> int:
    """
    The instance id the next component added to G gets: one more than the largest so far, or 0 for an empty G

    N.B.: _add_component numbers nodes 0, 1, ... and instances in the order it adds them, so the last node, n - 1,
    belongs to the newest instance and reading it is O(1). A graph built some other way, whose last node isn't n - 1
    or carries no component ids, is scanned instead
    """
    n = G.number_of_nodes()
    if n == 0:
        return 0
    if (n - 1) in G and (ids := G.nodes[n - 1].get(NODE_COMPONENT_IDS)):
        return ids[0] + 1
    return 1 + max((ids[0] for _, ids in G.nodes(data=NODE_COMPONENT_IDS) if ids), default=-1)


#region Generator validation
def _check_count(n: object) -> None:
    """Require a non-negative int count of topologies"""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"The number of topologies must be an int, got {n!r} ({type(n).__name__})")
    if n < 0:
        raise ValueError(f"The number of topologies must be non-negative, got {n}")


def _check_lexicon(lexicon: object) -> None:
    """Require a simple generator's lexicon to be a Lexicon"""
    if not isinstance(lexicon, Lexicon):
        raise TypeError(f"A simple generator is built from a Lexicon, got {lexicon!r} ({type(lexicon).__name__})")


def _check_components(components: object) -> None:
    """Require a non-empty mapping of components"""
    if not isinstance(components, Mapping):
        raise TypeError(f"Components must be a mapping of label to component, got {type(components).__name__}")
    if not components:
        raise ValueError("A composite generator needs at least one component")


def _check_component_label(label: object) -> None:
    """Require a component label to be a str (key.component paths are tuples of str)"""
    if not isinstance(label, str):
        raise TypeError(f"Component labels must be str, got {label!r} ({type(label).__name__})")


def _check_label_types(labels: Iterable[object], what: str) -> None:
    """Require every label a composite (or chain) is given to be a str, so lookups don't fail inside Python"""
    if bad := [label for label in labels if not isinstance(label, str)]:
        raise TypeError(f"{what} must be labels (str), got {bad} ({', '.join(type(label).__name__ for label in bad)})")


def _check_component(label: ComponentLabel, component: object) -> None:
    """Require a (wrapped) component to be a generator"""
    if not isinstance(component, TopologyGenerator):
        raise TypeError(
            f"Component {label!r} must be a TopologyGenerator, SMILES, Primitive or UnitEntry, "
            f"got {component!r} ({type(component).__name__})"
        )


def _check_component_label_known(label: object, components: Mapping[ComponentLabel, TopologyGenerator]) -> None:
    """Require a label to name one of a composite's components"""
    if label not in components:
        raise UnknownComponentError(f"{label!r} isn't one of the components {list(components)}")


def _check_component_path(key: object, components: Mapping[ComponentLabel, TopologyGenerator]) -> None:
    """Require a key whose component path starts with one of a composite's components"""
    if not isinstance(key, UnitKey):
        raise TypeError(f"Templates are looked up by UnitKey, got {key!r} ({type(key).__name__})")
    if not key.component:
        raise UnknownComponentError(
            f"{key!r} has no component path, so it names no component; expected one of {list(components)}"
        )
    if key.component[0] not in components:
        raise UnknownComponentError(
            f"{key!r} names component {key.component[0]!r}, which isn't one of {list(components)}"
        )
