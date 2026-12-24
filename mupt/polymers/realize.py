"""
Realization: turning topology graphs into MuPT Primitives

Realization copies one template per node and bonds exactly the connectors each edge names (see topology.py); it deduces
nothing, so hand-built topologies realize like generated ones. The hierarchy it builds is
    universe (UNIVERSE) -> chain_i (SEGMENT) -> component composites (UNASSIGNED) -> units (RESIDUE) -> atoms (PARTICLE)

Bonded connectors must be anti-aligned. With align_coords=True (the default), each unit is moved once, onto the unit
that first bonds to it, giving a rough end-to-end conformation in which every bond has its length: one bond is
anti-aligned exactly, and a multi-bond junction (a ladder) is placed so each of its bonds has its length. Any bond
still open after that is closed by re-aiming its two connectors. With align_coords=False, no unit moves and every bond is closed that way. Either way, placing
chains is left to the placement builders
"""

from collections.abc import Hashable, Iterable, Sequence
from warnings import warn

import numpy as np
from networkx import Graph, edge_bfs
from scipy.spatial.transform import RigidTransform, Rotation

from ..mupr.connection.alignment import ConnectorAntialignmentBallistic, ConnectorAntialignmentRigid
from ..mupr.connection.connectors import Connector
from ..mupr.primitives import CompositePrimitive, RootPrimitive
from ..mupr.primitives.primitive import Primitive
from ..mupr.primitives.roles import PrimitiveRole

from ._common import ComponentLabel, Node
from .conventions import free_connectors
from .exceptions import AssemblyWarning
from .topology import EDGE_BONDS, NODE_COMPONENT_IDS, NODE_UNIT, Templates, validate_topology

MAX_LENGTH_ERROR = 0.5  # Å; with align_coords=True, a bond whose length is off by more than this is warned about

type _Pair = tuple[Connector, Connector]  # (connector on the placed unit, connector on the new unit)
type _Error = tuple[float, tuple[Node, Node]]  # (bond-length error, edge)

_RIGID = ConnectorAntialignmentRigid()
_BALLISTIC = ConnectorAntialignmentBallistic()


#region Realization
def realize_topology(
    G: Graph,
    templates: Templates,
    *,
    label: Hashable = "chain",
    align_coords: bool = True,
) -> CompositePrimitive:
    """
    Build one chain from a topology: a copy of its template per node, bonded as the edges say

    Parameters
    ----------
    G : Graph
        The topology; validated first, so an invalid one builds nothing
    templates : Templates
        Looks up the template of each node's key, e.g. a generator's template()
    label : Hashable, default "chain"
        The chain's label
    align_coords : bool, default True
        Whether to move units so bonded connectors meet (an end-to-end conformation built from template geometry);
        if False, units keep their template coordinates and only connectors are re-aimed

    Returns
    -------
    chain : CompositePrimitive
        The chain (role SEGMENT), with units (RESIDUE) under it, or under component composites (UNASSIGNED)

    Warns
    -----
    AssemblyWarning
        With align_coords=True, if some bond's length is off by more than MAX_LENGTH_ERROR, e.g. a ring closure, or a
        junction the rigid templates can't span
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

    ## 3) bond edge by edge, outward from each connected part's first node
    placed: set[Node] = set()
    errors: list[_Error] = []
    for u, v in edge_bfs(G):
        placed.add(u)  # N.B.: only adds anything for the first node of each connected part
        pairs = [
            (connectors[u][_index_on(bond, u)], connectors[v][_index_on(bond, v)])
            for bond in G.edges[u, v][EDGE_BONDS]
        ]
        errors.extend(
            (error, (u, v)) for error in _bond_edge(units[u], units[v], pairs, align_coords, attach=(v not in placed))
        )
        placed.add(v)

    _warn_about_length_errors(errors, G, label)
    return chain


def realize_universe(
    topologies: Iterable[Graph],
    templates: Templates,
    *,
    label: Hashable = "universe",
    align_coords: bool = True,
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
    align_coords : bool, default True
        Passed to realize_topology for every chain
    """
    universe = RootPrimitive(label=label)
    universe.role = PrimitiveRole.UNIVERSE
    for i, G in enumerate(topologies):
        universe.attach_child(realize_topology(G, templates, label=f"chain_{i}", align_coords=align_coords))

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
def _index_on(bond: tuple, node: Node) -> int:
    """The connector index a bond names on one of its two nodes"""
    (node_a, idx_a), (_, idx_b) = bond
    return idx_a if (node_a == node) else idx_b


def _bond_edge(
    placed: Primitive,
    new: Primitive,
    pairs: Sequence[_Pair],
    align_coords: bool,
    attach: bool,
) -> list[float]:
    """
    Make every bond of one edge, moving the new unit first if this edge attaches it

    Parameters
    ----------
    placed, new : Primitive
        The edge's two units; the new one is moved only if attach is True
    pairs : Sequence[_Pair]
        (placed connector, new connector) for each bond of the edge
    align_coords : bool
        Whether units are moved at all
    attach : bool
        Whether this edge is the first to bond the new unit, which may then still be moved

    Returns
    -------
    errors : list[float]
        With align_coords, how far each bond's length was off before it was closed (empty otherwise)
    """
    ## 1) a coordinate-free unit has nothing to align
    if not all(c.has_bond_vector for pair in pairs for c in pair):
        for c_placed, c_new in pairs:
            c_placed.neighbor = c_new
        return []

    if not align_coords:
        for c_placed, c_new in pairs:
            _close(c_placed, c_new)
        return []

    ## 2) move the new unit: anti-aligned exactly for one bond; for several, so each bond has its length
    if attach and (len(pairs) == 1):
        ((c_placed, c_new),) = pairs
        placed.connect_neighbor(new, our_connector=c_placed, their_connector=c_new, alignment_strategy=_RIGID)
        return [0.0]
    if attach:
        new.rigidly_transform(_junction_fit(placed, new, pairs))

    ## 3) close each bond by re-aiming its connectors, recording how far its length was off
    errors = []
    for c_placed, c_new in pairs:
        errors.append(_length_error(c_placed, c_new))
        _close(c_placed, c_new)

    return errors


def _close(c_placed: Connector, c_new: Connector) -> None:
    """
    Bond two connectors by re-aiming each at the other's anchor, moving no unit

    N.B.: connect_neighbor with the ballistic strategy would instead rotate both whole units about their anchors,
    disturbing their other bonds; here only the two connectors are transformed, then joined
    """
    _BALLISTIC.antialign_mutually(c_new, to_connector=c_placed)
    c_placed.neighbor = c_new


def _junction_fit(placed: Primitive, new: Primitive, pairs: Sequence[_Pair]) -> RigidTransform:
    """
    The rigid transform of the new unit that gives every bond of a multi-bond junction its length

    Built from frames, not fitted to the linker points: templates place those as open substituents (e.g. TTSBI's two
    catechol linker points are 5.6 Å apart, where PIM-1's dioxin ring needs 1.4 Å), so the bonds can't all be
    anti-aligned at once. Instead:
    1. each unit's outward axis runs from its atoms' centroid to the midpoint of its junction anchors, square to the
       anchor line;
    2. the new unit is turned so its outward axis points back along the placed unit's, and its anchor line lies along
       the placed one's (first anchor to last, in bond order);
    3. it's moved out along the placed outward axis until the bonds have their length: the mean, over the bonds, of
       the two connectors' bond lengths

    N.B.: exact for two bonds; with more, the anchors are taken as lying on one line, and the lengths are approximate
    (the length errors returned by _bond_edge show how far off they are)
    """
    # GG: this is a general point-set fit, and could later be moved into mupt/geometry/transforms/rigid/alignment.py
    placed_connectors, new_connectors = [c for c, _ in pairs], [c for _, c in pairs]
    anchors_placed = np.array([c.anchor.position for c in placed_connectors])
    anchors_new = np.array([c.anchor.position for c in new_connectors])

    ## 1) each side's frame: outward axis, and anchor line
    outward_placed = _outward_axis(placed, anchors_placed)
    outward_new = _outward_axis(new, anchors_new)

    ## 2) turn the new frame (outward, line) onto (-placed outward, placed line)
    target = _frame(-outward_placed, anchors_placed[-1] - anchors_placed[0])
    source = _frame(outward_new, anchors_new[-1] - anchors_new[0])
    rotation = Rotation.from_matrix(target @ source.T)

    ## 3) how far out: each bond spans the height, and half the difference of the anchor spacings sideways
    length = float(np.mean([(_bond_length(p) + _bond_length(n)) / 2 for p, n in pairs]))
    offset = (np.linalg.norm(anchors_placed[-1] - anchors_placed[0]) - np.linalg.norm(anchors_new[-1] - anchors_new[0])) / 2
    height = np.sqrt(max(length**2 - offset**2, 0.0))  # N.B.: 0 if the spacings differ by more than two bond lengths
    translation = anchors_placed.mean(axis=0) + height * outward_placed - rotation.apply(anchors_new.mean(axis=0))

    return RigidTransform.from_translation(translation) * RigidTransform.from_rotation(rotation)


def _outward_axis(unit: Primitive, anchors: np.ndarray) -> np.ndarray:
    """The unit vector from a unit's atoms' centroid to the midpoint of some of its anchors, square to their line"""
    line = _unit_vector(anchors[-1] - anchors[0])
    centroid = np.mean([leaf.shape.centroid for leaf in unit.leaves], axis=0)
    outward = anchors.mean(axis=0) - centroid

    return _unit_vector(outward - np.dot(outward, line) * line)


def _frame(axis: np.ndarray, line: np.ndarray) -> np.ndarray:
    """An orthonormal frame, as columns: the line made square to the axis, the third direction, then the axis"""
    z = _unit_vector(axis)
    x = _unit_vector(line - np.dot(line, z) * z)

    return np.column_stack([x, np.cross(z, x), z])


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _bond_length(connector: Connector) -> float:
    return float(np.linalg.norm(connector.bond_vector))


def _length_error(c_placed: Connector, c_new: Connector) -> float:
    """How far a bond's length is off: its anchors' distance, against the mean of its two connectors' bond lengths"""
    distance = np.linalg.norm(c_new.anchor.position - c_placed.anchor.position)
    return float(abs(distance - (_bond_length(c_placed) + _bond_length(c_new)) / 2))


def _warn_about_length_errors(errors: list[_Error], G: Graph, label: Hashable) -> None:
    """Warn once about the bonds of one topology whose length is off, naming the worst"""
    off = [(error, edge) for error, edge in errors if error > MAX_LENGTH_ERROR]
    if not off:
        return

    error, (u, v) = max(off, key=lambda item: item[0])
    warn(
        f"{len(off)} bond(s) of {label!r} are more than {MAX_LENGTH_ERROR} Å off their length; the worst is off by "
        f"{error:.2f} Å, on edge {(u, v)!r} between {G.nodes[u][NODE_UNIT]!r} and {G.nodes[v][NODE_UNIT]!r}. "
        "Rigid templates can't always span a bond (e.g. a ring closure); placement or relaxation should fix it",
        AssemblyWarning,
        stacklevel=3,
    )
