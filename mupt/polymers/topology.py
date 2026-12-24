"""
Topology graphs: what generators draw for each chain, and realization builds

A topology is a plain networkx Graph, with no Primitives in it:
    node  "unit"          : the UnitKey of the template that node copies
    node  "component_ids" : composites only; one instance id per label in key.component, outermost first, so two
                            components with one label get distinct parents
    edge  "bonds"         : one ((u, i), (v, j)) per bond between u and v, upstream site first; i indexes
                            free_connectors(template of u)
    graph "ends"          : {"start": sites, "end": sites}, the free connectors at the chain's start and end in walk
                            order; composites join components through them

Bonds name connectors by index, not marker, since two connectors of one unit may share a marker. Indices are stable,
since copying a template keeps its atom order, and so the order of its free connectors
"""

from collections.abc import Callable, Sequence
from itertools import permutations
from typing import Any

from networkx import Graph

from ..mupr.connection.connectors import Connector
from ..mupr.primitives.primitive import Primitive

from ._common import Node, Site
from .conventions import free_connectors
from .exceptions import ConventionError, LexiconError, TopologyError
from .isomers.keys import UnitKey

# Schema
NODE_UNIT = "unit"  # UnitKey of the template to copy
NODE_COMPONENT_IDS = "component_ids"  # tuple[int, ...], parallel to key.component (composites only)
EDGE_BONDS = "bonds"  # tuple[Bond, ...], upstream site first
GRAPH_ENDS = "ends"  # {"start": tuple[Site, ...], "end": tuple[Site, ...]}

type Templates = Callable[[UnitKey], Primitive]  # e.g. a generator's template(), or lexicon.__getitem__


#region Pairing
def pair_connectors(upstream: Sequence[Connector], downstream: Sequence[Connector]) -> tuple[tuple[int, int], ...]:
    """
    The one way to bond each upstream connector to a different downstream connector, all pairs bondable

    Used for every junction (walk exits to the next unit's walk entries) and every join between components

    Parameters
    ----------
    upstream : Sequence[Connector]
        The connectors on one side, e.g. a unit's walk exits
    downstream : Sequence[Connector]
        The connectors on the other side, e.g. the next unit's walk entries

    Returns
    -------
    pairs : tuple[tuple[int, int], ...]
        (upstream index, downstream index) pairs into the two sequences, in upstream order

    Raises
    ------
    ConventionError
        If either side is empty, the sides differ in length, or there isn't exactly one perfect matching under
        Connector.bondable_with
    """
    _check_widths(upstream, downstream)

    # N.B.: tries every permutation, which is fine for the widths chains have (1 to 4 connectors)
    matchings = [
        perm for perm in permutations(range(len(downstream)))
        if all(upstream[i].bondable_with(downstream[j]) for i, j in enumerate(perm))
    ]
    _check_one_matching(matchings, upstream, downstream)

    return tuple(enumerate(matchings[0]))


#region Reading
def free_sites(G: Graph, templates: Templates) -> tuple[Site, ...]:
    """
    Every site of a topology that no bond uses, in node order, then connector order

    Parameters
    ----------
    G : Graph
        A valid topology (see validate_topology)
    templates : Templates
        Looks up the template of each node's key
    """
    used = {site for _, _, bonds in G.edges(data=EDGE_BONDS) for bond in bonds for site in bond}

    return tuple(
        (node, idx)
        for node, key in G.nodes(data=NODE_UNIT)
        for idx in range(len(free_connectors(templates(key))))
        if (node, idx) not in used
    )


#region Validation
def validate_topology(G: Graph, templates: Templates) -> None:
    """
    Check a topology can be realized, without building anything

    Realization runs this first, so an invalid topology builds nothing

    Parameters
    ----------
    G : Graph
        The topology
    templates : Templates
        Looks up the template of each node's key

    Raises
    ------
    TopologyError
        If a node has no UnitKey, its template can't be looked up, or its component_ids don't fit its key; or if an
        edge is a self-loop or has no bonds, or a bond is malformed, joins other nodes than its edge's, names a
        connector out of range or already used, or joins connectors that aren't bondable
    """
    ## 1) each node's template, read through its free connectors
    by_key: dict[UnitKey, tuple[Connector, ...]] = {}
    connectors: dict[Node, tuple[Connector, ...]] = {}
    for node, data in G.nodes(data=True):
        key = data.get(NODE_UNIT)
        _check_unit_key(node, key)
        _check_component_ids(node, key, data.get(NODE_COMPONENT_IDS))
        if key not in by_key:
            by_key[key] = free_connectors(_template(node, key, templates))
        connectors[node] = by_key[key]

    ## 2) each bond, against the connectors it names
    used: dict[Site, tuple[Node, Node]] = {}
    for u, v, data in G.edges(data=True):
        _check_edge(u, v, data.get(EDGE_BONDS))
        for bond in data[EDGE_BONDS]:
            site_a, site_b = _unpack_bond(bond, (u, v))
            for site in (site_a, site_b):
                _check_site(site, connectors, bond)
                _check_unused(site, used, (u, v))
                used[site] = (u, v)
            _check_bondable(site_a, site_b, connectors)


def _template(node: Node, key: UnitKey, templates: Templates) -> Primitive:
    """The template of a node's key, with lookup failures raised as TopologyError"""
    try:
        return templates(key)
    except (LexiconError, LookupError) as error:
        raise TopologyError(f"Node {node!r} names {key!r}, whose template can't be looked up: {error}") from error


def _unpack_bond(bond: Any, edge: tuple[Node, Node]) -> tuple[Site, Site]:
    """A bond's two sites, checked to be ((node, index), (node, index)) joining the edge's two nodes"""
    try:
        (node_a, idx_a), (node_b, idx_b) = bond
    except (TypeError, ValueError):
        raise TopologyError(f"Bond {bond!r} on edge {edge!r} isn't of the form ((node, index), (node, index))") from None
    if {node_a, node_b} != set(edge):
        raise TopologyError(f"Bond {bond!r} is stored on edge {edge!r} but joins nodes {node_a!r} and {node_b!r}")

    return (node_a, idx_a), (node_b, idx_b)


def _check_unit_key(node: Node, key: object) -> None:
    """Check a node names a UnitKey"""
    if not isinstance(key, UnitKey):
        raise TopologyError(f"Node {node!r} needs a UnitKey as its {NODE_UNIT!r} attribute, got {key!r}")


def _check_component_ids(node: Node, key: UnitKey, ids: object) -> None:
    """Check a node's component_ids give one int per label in its key's component path (none outside composites)"""
    if (ids is None) and not key.component:
        return
    if not (
        isinstance(ids, tuple)
        and (len(ids) == len(key.component))
        and all(isinstance(idx, int) and not isinstance(idx, bool) for idx in ids)
    ):
        raise TopologyError(
            f"Node {node!r} has {NODE_COMPONENT_IDS!r} {ids!r}, but its key's component path {key.component!r} "
            f"needs a tuple of {len(key.component)} int instance id(s)"
        )


def _check_edge(u: Node, v: Node, bonds: object) -> None:
    """Check an edge joins two distinct nodes and has at least one bond"""
    if u == v:
        raise TopologyError(f"Edge {(u, v)!r} is a self-loop; a unit can't bond to itself")
    if not (isinstance(bonds, (tuple, list)) and bonds):
        raise TopologyError(f"Edge {(u, v)!r} needs a non-empty tuple of bonds as its {EDGE_BONDS!r}, got {bonds!r}")


def _check_site(site: Site, connectors: dict[Node, tuple[Connector, ...]], bond: Any) -> None:
    """Check a site's index is an int naming one of its node's free connectors"""
    node, idx = site
    num_connectors = len(connectors[node])
    if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < num_connectors):
        raise TopologyError(
            f"Bond {bond!r} names connector {idx!r} of node {node!r}, whose template has {num_connectors} free "
            f"connector(s); indices must be ints in range(0, {num_connectors})"
        )


def _check_unused(site: Site, used: dict[Site, tuple[Node, Node]], edge: tuple[Node, Node]) -> None:
    """Check no earlier bond used this site"""
    if site in used:
        node, idx = site
        raise TopologyError(f"Connector {idx} of node {node!r} is bonded on edge {used[site]!r} and again on edge {edge!r}")


def _check_bondable(site_a: Site, site_b: Site, connectors: dict[Node, tuple[Connector, ...]]) -> None:
    """Check the two connectors of a bond may bond (compatible markers and bond type)"""
    conn_a = connectors[site_a[0]][site_a[1]]
    conn_b = connectors[site_b[0]][site_b[1]]
    if not conn_a.bondable_with(conn_b):
        raise TopologyError(
            f"Bond {(site_a, site_b)!r} joins connectors that can't bond: "
            f"{_describe(conn_a)} and {_describe(conn_b)}"
        )


def _check_widths(upstream: Sequence[Connector], downstream: Sequence[Connector]) -> None:
    """Check two sides to pair are non-empty and equally wide"""
    if not (upstream and downstream):
        raise ConventionError(
            f"Nothing to pair: {len(upstream)} upstream and {len(downstream)} downstream connector(s); "
            "an end may already be capped or bonded"
        )
    if len(upstream) != len(downstream):
        raise ConventionError(
            f"Can't pair {len(upstream)} upstream connector(s) (markers {_markers(upstream)}) with "
            f"{len(downstream)} downstream connector(s) (markers {_markers(downstream)})"
        )


def _check_one_matching(
    matchings: list[tuple[int, ...]],
    upstream: Sequence[Connector],
    downstream: Sequence[Connector],
) -> None:
    """Check exactly one way to pair the connectors was found"""
    described = f"upstream markers {_markers(upstream)} with downstream markers {_markers(downstream)}"
    if not matchings:
        raise ConventionError(f"No way to bond {described}: no pairing makes every pair bondable")
    if len(matchings) > 1:
        raise ConventionError(
            f"{len(matchings)} ways to bond {described}; give each strand distinct markers (e.g. 1, 2 and 3, 4) "
            "so there's only one"
        )


#region Messages
def _markers(connectors: Sequence[Connector]) -> list:
    """The linker marker of each connector, for messages: the int if there is one, else the set"""
    return [
        next(iter(connector.linker.markers)) if (len(connector.linker.markers) == 1) else set(connector.linker.markers)
        for connector in connectors
    ]


def _describe(connector: Connector) -> str:
    """A connector's markers and bond type, for messages"""
    return (
        f"(linker {sorted(connector.linker.markers)}, anchor {sorted(connector.anchor.markers)}, "
        f"{connector.bondtype})"
    )
