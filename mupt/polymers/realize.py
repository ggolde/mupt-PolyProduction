"""
Realization: turning topology graphs into MuPT Primitives

Realization copies one template per node and bonds exactly the connectors each edge names (see topology.py); it deduces
nothing, so hand-built topologies realize like generated ones. The hierarchy it builds is
    universe (UNIVERSE) -> chain_i (SEGMENT) -> component composites (UNASSIGNED) -> units (RESIDUE) -> atoms (PARTICLE)

No unit moves and no connector is re-aimed: every unit keeps its template coordinates, and bonds are made with
Connector.bond_to(check_alignment=False), so every connector keeps its template geometry (the expected bond length,
angle and dihedral) for the placement module to use. Bonded connectors are therefore not, in general, anti-aligned: a
pair that isn't means "bonded, not yet placed". Chain-level coordinates are left to placement
"""

from collections.abc import Hashable, Iterable

from networkx import Graph

from ..mupr.connection.connectors import Connector
from ..mupr.primitives import CompositePrimitive, RootPrimitive
from ..mupr.primitives.primitive import Primitive
from ..mupr.primitives.roles import PrimitiveRole

from ._common import Bond, ComponentLabel, Node
from .conventions import free_connectors
from .topology import EDGE_BONDS, NODE_COMPONENT_IDS, NODE_UNIT, Templates, validate_topology


#region Realization
def realize_topology(
    G: Graph,
    templates: Templates,
    *,
    label: Hashable = "chain",
) -> CompositePrimitive:
    """
    Build one chain from a topology: a copy of its template per node, bonded as the edges say

    Units keep their template coordinates (so they overlap) and connectors their template geometry; placing the
    chain is left to the placement module

    Parameters
    ----------
    G : Graph
        The topology; validated first, so an invalid one builds nothing
    templates : Templates
        Looks up the template of each node's key, e.g. a generator's template()
    label : Hashable, default "chain"
        The chain's label

    Returns
    -------
    chain : CompositePrimitive
        The chain (role SEGMENT), with units (RESIDUE) under it, or under component composites (UNASSIGNED)
    """
    validate_topology(G, templates)

    ## 1) one copy per node, under its component composites (made the first time each is seen)
    chain = CompositePrimitive(label=label)
    chain.role = PrimitiveRole.SEGMENT
    components: dict[tuple[tuple[ComponentLabel, int], ...], CompositePrimitive] = {}
    units: dict[Node, Primitive] = {}
    for node, data in G.nodes(data=True):
        key = data[NODE_UNIT]
        units[node] = _as_residue(templates(key).copy())
        path = tuple(zip(key.component, data.get(NODE_COMPONENT_IDS, ())))
        _component_parent(chain, components, path).attach_child(units[node])

    ## 2) every node's connectors, BEFORE any bond: a bonded connector is no longer free
    connectors = {node: free_connectors(unit) for node, unit in units.items()}

    ## 3) bond every connector pair the edges name, as is
    for _, _, bonds in G.edges(data=EDGE_BONDS):
        for bond in bonds:
            _bond(connectors, bond)

    return chain


def realize_universe(
    topologies: Iterable[Graph],
    templates: Templates,
    *,
    label: Hashable = "universe",
) -> RootPrimitive:
    """
    Build a universe with one chain per topology, labelled chain_0, chain_1, ...

    Parameters
    ----------
    topologies : Iterable[Graph]
        The topologies, one per chain
    templates : Templates
        Looks up the template of each node's key
    label : Hashable, default "universe"
        The universe's label
    """
    universe = RootPrimitive(label=label)
    universe.role = PrimitiveRole.UNIVERSE
    for i, G in enumerate(topologies):
        universe.attach_child(realize_topology(G, templates, label=f"chain_{i}"))

    return universe


def combine_universes(*universes: RootPrimitive, label: Hashable = "universe") -> RootPrimitive:
    """
    A new universe holding copies of every chain of the given universes, in order, relabelled chain_0, chain_1, ...

    The given universes are unchanged, so memory use briefly doubles for large systems. Copies keep their roles and
    the bonds within each chain
    """
    combined = RootPrimitive(label=label)
    combined.role = PrimitiveRole.UNIVERSE
    chains = (chain for universe in universes for chain in universe.children)
    for i, chain in enumerate(chains):
        combined.attach_child(chain.copy(), label=f"chain_{i}")

    return combined


#region Hierarchy
def _as_residue(unit: Primitive) -> Primitive:
    """Give a unit copy the RESIDUE role, and its atoms the PARTICLE role"""
    unit.role = PrimitiveRole.RESIDUE
    if not unit.is_leaf:  # N.B.: a one-atom unit is its own residue
        for leaf in unit.leaves:
            leaf.role = PrimitiveRole.PARTICLE

    return unit


def _component_parent(
    chain: CompositePrimitive,
    components: dict[tuple[tuple[ComponentLabel, int], ...], CompositePrimitive],
    path: tuple[tuple[ComponentLabel, int], ...],
) -> CompositePrimitive:
    """The composite for a component path, made (with any missing outer ones) and attached the first time it's needed"""
    parent = chain
    for depth in range(1, len(path) + 1):
        prefix = path[:depth]
        if prefix not in components:
            # N.B.: attached before anything goes under it, so connectors injected below reach the chain
            components[prefix] = CompositePrimitive(label=prefix[-1][0])
            parent.attach_child(components[prefix])
        parent = components[prefix]

    return parent


#region Bonding
def _bond(connectors: dict[Node, tuple[Connector, ...]], bond: Bond) -> None:
    """
    Bond the two connectors a bond names, as they are, without requiring (or making) them anti-aligned

    N.B.: neither connector is re-aimed, so each keeps its template's bond length and direction for placement
    """
    (u, i), (v, j) = bond
    connectors[u][i].bond_to(connectors[v][j], check_alignment=False)
