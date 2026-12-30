"""Tests for realization: topology graphs to Primitive hierarchies, bonds, component composites, roles and geometry"""

from dataclasses import replace

import numpy as np
import pytest
from networkx import Graph
from rdkit import Chem

from mupt.interfaces.rdkit.exporters import primitive_to_rdkit
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.polymers.exceptions import TopologyError
from mupt.polymers.isomers import UnitKey
from mupt.polymers.conventions import free_connectors
from mupt.polymers.lexicon import Lexicon
from mupt.polymers.realize import combine_universes, realize_topology, realize_universe
from mupt.polymers.topology import EDGE_BONDS, NODE_COMPONENT_IDS, NODE_UNIT, pair_connectors

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
TFTPN = "N#Cc1c([*:1])c([*:3])c(C#N)c([*:2])c1[*:4]"  # the PIM-1 partner of TTSBI: its F positions as connectors
METHYLENE = "[*:1]C[*:2]"  # both connectors on one atom: two copies' anchors coincide
TRIMER_SMILES = "c1ccc(C(CC(C[*:1])c2ccccc2)CC(c2ccccc2)[*:2])cc1"

STY = UnitKey("sty")


@pytest.fixture(scope="module")
def lexicon() -> Lexicon:
    """styrene, methylene, and the two PIM-1 ladder units"""
    return Lexicon.from_units({"sty": STYRENE, "ch2": METHYLENE, "ttsbi": TTSBI, "tftpn": TFTPN})


def _styrene_path(n: int, key: UnitKey = STY) -> Graph:
    """A chain of one unit (styrene by default): each unit's exit (connector 1) bonded to the next unit's entry (connector 0)"""
    G = Graph()
    G.add_nodes_from((node, {NODE_UNIT: key}) for node in range(n))
    for node in range(n - 1):
        G.add_edge(node, node + 1, **{EDGE_BONDS: (((node, 1), (node + 1, 0)),)})
    return G


def _pim_ladder(lexicon: Lexicon, n: int) -> Graph:
    """A PIM-1 ladder of n units, alternating TTSBI and TFTPN, each junction's two bonds paired by marker"""
    keys = [UnitKey(("ttsbi", "tftpn")[node % 2]) for node in range(n)]

    G = Graph()
    G.add_nodes_from((node, {NODE_UNIT: key}) for node, key in enumerate(keys))
    for node, (key_u, key_v) in enumerate(zip(keys, keys[1:])):
        exits = [exit_ for _, exit_ in lexicon.walks(key_u)]
        entries = [entry for entry, _ in lexicon.walks(key_v)]
        pairs = pair_connectors(
            [free_connectors(lexicon[key_u])[idx] for idx in exits],
            [free_connectors(lexicon[key_v])[idx] for idx in entries],
        )
        G.add_edge(node, node + 1, **{EDGE_BONDS: tuple(((node, exits[i]), (node + 1, entries[j])) for i, j in pairs)})
    return G


def _export(chain_or_universe) -> Chem.Mol:
    """The RDKit export of a chain, wrapped in a universe if it isn't one"""
    if chain_or_universe.role != PrimitiveRole.UNIVERSE.value:
        from mupt.mupr.primitives import RootPrimitive
        universe = RootPrimitive(label="universe")
        universe.role = PrimitiveRole.UNIVERSE
        universe.attach_child(chain_or_universe)
        chain_or_universe = universe
    return primitive_to_rdkit(chain_or_universe)


def _smiles(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def _positions(unit) -> np.ndarray:
    return np.array([leaf.shape.centroid for leaf in unit.leaves])


def _connector_geometry(unit) -> np.ndarray:
    """Every connector's anchor and linker positions, in connector order"""
    return np.array([(c.anchor.position, c.linker.position) for c in unit.connections.connectors])


def _inter_unit_bonds(chain) -> int:
    """How many bonds join two different units of a chain"""
    owners = {}
    for unit in _units(chain):
        for atom in unit.leaves:
            owners[id(atom)] = unit
    count = 0
    for unit in _units(chain):
        for connector in unit.connections.connectors_bound:
            neighbor_unit = owners.get(id(connector.neighbor.holder))
            if (neighbor_unit is not None) and (neighbor_unit is not unit):
                count += 1
    return count // 2


def _units(chain) -> list:
    """Every unit (RESIDUE) under a chain, at any depth"""
    found = []
    for child in chain.children:
        if child.role == PrimitiveRole.RESIDUE.value:
            found.append(child)
        else:
            found.extend(_units(child))
    return found


#region Building
def test_a_styrene_trimer_exports_as_one_molecule(lexicon) -> None:
    chain = realize_topology(_styrene_path(3), lexicon.__getitem__)

    assert len(chain.children) == 3
    assert _smiles(_export(chain)) == TRIMER_SMILES


def test_residue_names_are_the_unit_labels(lexicon) -> None:
    mol = _export(realize_topology(_styrene_path(2), lexicon.__getitem__))
    assert {atom.GetPDBResidueInfo().GetResidueName() for atom in mol.GetAtoms() if atom.GetPDBResidueInfo()} == {"sty"}


def test_templates_are_left_unchanged(lexicon) -> None:
    template = lexicon[STY]
    before = _positions(template)
    realize_topology(_styrene_path(3), lexicon.__getitem__)

    assert np.allclose(_positions(template), before)
    assert len(template.connections.connectors_free) == 2


def test_unbonded_ends_stay_free(lexicon) -> None:
    chain = realize_topology(_styrene_path(3), lexicon.__getitem__)
    assert len(chain.connections.connectors_free) == 2


def test_an_invalid_topology_raises_and_builds_nothing(lexicon) -> None:
    G = _styrene_path(2)
    G.edges[0, 1][EDGE_BONDS] = (((0, 0), (1, 0)),)  # entry to entry
    template = lexicon[STY]

    with pytest.raises(TopologyError):
        realize_topology(G, lexicon.__getitem__)
    assert len(template.connections.connectors_free) == 2


#region Hierarchy and roles
def test_roles(lexicon) -> None:
    universe = realize_universe([_styrene_path(2)], lexicon.__getitem__)
    (chain,) = universe.children

    assert universe.role == PrimitiveRole.UNIVERSE.value
    assert chain.label == "chain_0" and chain.role == PrimitiveRole.SEGMENT.value
    assert all(unit.role == PrimitiveRole.RESIDUE.value for unit in chain.children)
    assert all(leaf.role == PrimitiveRole.PARTICLE.value for leaf in chain.leaves)


def test_component_ids_nest_composites(lexicon) -> None:
    G = _styrene_path(4)
    paths = [(("A", 0),), (("A", 0),), (("A", 1),), (("B", 0), ("A", 0))]  # two instances of A, then A inside B
    for node, path in enumerate(paths):
        G.nodes[node][NODE_UNIT] = replace(STY, component=tuple(name for name, _ in path))
        G.nodes[node][NODE_COMPONENT_IDS] = tuple(idx for _, idx in path)

    chain = realize_topology(G, lambda key: lexicon[replace(key, component=())])

    assert [child.label for child in chain.children] == ["A", "A", "B"]
    first, second, outer = chain.children
    assert len(first.children) == 2 and len(second.children) == 1
    (inner,) = outer.children
    assert inner.label == "A" and len(inner.children) == 1
    assert all(c.role == PrimitiveRole.UNASSIGNED.value for c in (first, second, outer, inner))

    # the components don't change the molecule, and the exporter accepts the grouping levels
    assert _smiles(_export(chain)) == _smiles(_export(realize_topology(_styrene_path(4), lexicon.__getitem__)))


def test_realize_universe_and_combine_universes(lexicon) -> None:
    first = realize_universe([_styrene_path(2), _styrene_path(3)], lexicon.__getitem__)
    second = realize_universe([_styrene_path(4)], lexicon.__getitem__)
    combined = combine_universes(first, second)

    assert [chain.label for chain in combined.children] == ["chain_0", "chain_1", "chain_2"]
    assert [len(chain.children) for chain in combined.children] == [2, 3, 4]
    assert [chain.label for chain in first.children] == ["chain_0", "chain_1"]  # inputs unchanged
    assert len(second.children) == 1
    assert combined.role == PrimitiveRole.UNIVERSE.value
    assert all(chain.role == PrimitiveRole.SEGMENT.value for chain in combined.children)

    mol = primitive_to_rdkit(combined)
    assert len(Chem.GetMolFrags(mol)) == 3


#region Geometry: nothing moves
def test_no_unit_moves(lexicon) -> None:
    chain = realize_topology(_styrene_path(3), lexicon.__getitem__)

    assert all(np.allclose(_positions(unit), _positions(lexicon[STY])) for unit in chain.children)
    assert _smiles(_export(chain)) == TRIMER_SMILES


def test_connectors_keep_their_template_geometry(lexicon) -> None:
    chain = realize_topology(_styrene_path(3), lexicon.__getitem__)

    assert all(np.allclose(_connector_geometry(unit), _connector_geometry(lexicon[STY])) for unit in chain.children)
    inter_unit = [  # connectors bonded to another unit
        c for unit in chain.children for c in unit.connections.connectors_bound if unit not in c.neighbor.holder.path
    ]
    assert len(inter_unit) == 4
    assert not any(c.is_antialigned(c.neighbor) for c in inter_unit)  # bonded, not yet placed


def test_a_pim_ladder_bonds_both_strands_without_moving(lexicon) -> None:
    chain = realize_topology(_pim_ladder(lexicon, 4), lexicon.__getitem__)

    assert _inter_unit_bonds(chain) == 6
    assert len(chain.connections.connectors_free) == 4  # both strands free at each end
    assert len(Chem.GetMolFrags(_export(chain))) == 1
    for unit, label in zip(chain.children, ("ttsbi", "tftpn", "ttsbi", "tftpn")):
        assert np.allclose(_positions(unit), _positions(lexicon[UnitKey(label)]))
        assert np.allclose(_connector_geometry(unit), _connector_geometry(lexicon[UnitKey(label)]))


def test_a_ring_closes(lexicon) -> None:
    G = _styrene_path(4)
    G.add_edge(3, 0, **{EDGE_BONDS: (((3, 1), (0, 0)),)})
    chain = realize_topology(G, lexicon.__getitem__)

    assert len(chain.connections.connectors_free) == 0
    assert Chem.RemoveHs(_export(chain)).GetRingInfo().NumRings() == 5  # four phenyls and the backbone ring


def test_units_whose_connectors_share_an_atom_bond(lexicon) -> None:
    # N.B.: re-aiming connectors at each other failed here, since the two copies' anchors coincide
    chain = realize_topology(_styrene_path(4, UnitKey("ch2")), lexicon.__getitem__)

    assert _inter_unit_bonds(chain) == 3
    assert _smiles(_export(chain)) == _smiles(Chem.MolFromSmiles("[*:1]CCCC[*:2]"))


def test_a_realized_chain_copies(lexicon) -> None:
    # N.B.: its bonds aren't anti-aligned, so this relies on copy() relinking without checking alignment
    copy = realize_topology(_pim_ladder(lexicon, 3), lexicon.__getitem__).copy()
    assert _inter_unit_bonds(copy) == 4
