"""Tests for realization: topology graphs to Primitive hierarchies, bonds, component composites, roles and geometry"""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from networkx import Graph
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from mupt.interfaces.rdkit.exporters import primitive_to_rdkit
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.polymers.exceptions import AssemblyWarning, TopologyError
from mupt.polymers.isomers import UnitKey
from mupt.polymers.conventions import free_connectors
from mupt.polymers.lexicon import Lexicon
from mupt.polymers.realize import MAX_LENGTH_ERROR, combine_universes, realize_topology, realize_universe
from mupt.polymers.topology import EDGE_BONDS, NODE_COMPONENT_IDS, NODE_UNIT, pair_connectors

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
TFTPN = "N#Cc1c([*:1])c([*:3])c(C#N)c([*:2])c1[*:4]"  # the PIM-1 partner of TTSBI: its F positions as connectors
TRIMER_SMILES = "c1ccc(C(CC(C[*:1])c2ccccc2)CC(c2ccccc2)[*:2])cc1"

STY = UnitKey("sty")


@pytest.fixture(scope="module")
def lexicon() -> Lexicon:
    """styrene, and the two PIM-1 ladder units"""
    return Lexicon.from_units({"sty": STYRENE, "ttsbi": TTSBI, "tftpn": TFTPN})


def _styrene_path(n: int) -> Graph:
    """A styrene chain: each unit's exit (connector 1) bonded to the next unit's entry (connector 0)"""
    G = Graph()
    G.add_nodes_from((node, {NODE_UNIT: STY}) for node in range(n))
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


def _closest_heavy_atoms(mol: Chem.Mol) -> float:
    positions = mol.GetConformer().GetPositions()
    heavy = positions[[atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]]
    distances = np.linalg.norm(heavy[:, None] - heavy[None], axis=-1)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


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


#region Geometry
def test_the_first_unit_keeps_its_template_coordinates(lexicon) -> None:
    chain = realize_topology(_styrene_path(3), lexicon.__getitem__)
    assert np.allclose(_positions(chain.children[0]), _positions(lexicon[STY]))
    assert not np.allclose(_positions(chain.children[1]), _positions(lexicon[STY]))


def test_a_styrene_20mer_has_no_clashes(lexicon) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", AssemblyWarning)
        mol = _export(realize_topology(_styrene_path(20), lexicon.__getitem__))

    assert len(Chem.GetMolFrags(mol)) == 1
    assert _closest_heavy_atoms(mol) > 1.3


def _junction_geometry(mol: Chem.Mol) -> tuple[list[float], list[float]]:
    """Every bond between two residues: its length, and the C-O-C angle at its oxygen"""
    residue = {atom.GetIdx(): atom.GetPDBResidueInfo().GetResidueNumber() for atom in mol.GetAtoms()}
    conformer = mol.GetConformer()
    lengths, angles = [], []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
        if residue[begin.GetIdx()] == residue[end.GetIdx()]:
            continue
        oxygen, carbon = (begin, end) if (begin.GetSymbol() == "O") else (end, begin)
        (ring_carbon,) = [atom for atom in oxygen.GetNeighbors() if atom.GetIdx() != carbon.GetIdx()]
        lengths.append(rdMolTransforms.GetBondLength(conformer, oxygen.GetIdx(), carbon.GetIdx()))
        angles.append(rdMolTransforms.GetAngleDeg(conformer, ring_carbon.GetIdx(), oxygen.GetIdx(), carbon.GetIdx()))
    return lengths, angles


def test_a_pim_ladder_bonds_both_strands(lexicon) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", AssemblyWarning)
        chain = realize_topology(_pim_ladder(lexicon, 4), lexicon.__getitem__)

    assert _inter_unit_bonds(chain) == 6
    assert len(chain.connections.connectors_free) == 4  # both strands free at each end
    assert len(Chem.GetMolFrags(_export(chain))) == 1


def test_a_pim_ladder_keeps_its_bond_lengths(lexicon) -> None:
    # N.B.: the embedded TTSBI's two exit linker points are 5.6 Å apart, where the dioxin ring needs 1.4 Å, so the
    # junction is placed to keep bond lengths rather than to anti-align its connectors
    mol = _export(realize_topology(_pim_ladder(lexicon, 6), lexicon.__getitem__))
    lengths, angles = _junction_geometry(mol)

    assert len(lengths) == 10
    assert np.allclose(lengths, 1.45, atol=0.05)  # the mean of the O and C connectors' bond lengths
    assert all(110 < angle < 130 for angle in angles)  # C-O-C in a dioxin ring is about 117 degrees
    assert _closest_heavy_atoms(mol) > 1.1  # the nearest pair is a C≡N triple bond


def test_a_ring_closes(lexicon) -> None:
    G = _styrene_path(4)
    G.add_edge(3, 0, **{EDGE_BONDS: (((3, 1), (0, 0)),)})

    with pytest.warns(AssemblyWarning, match=r"1 bond\(s\)"):  # the closing bond is stretched
        chain = realize_topology(G, lexicon.__getitem__)

    assert len(chain.connections.connectors_free) == 0
    assert Chem.RemoveHs(_export(chain)).GetRingInfo().NumRings() == 5  # four phenyls and the backbone ring


#region align_coords=False
def test_without_aligning_no_unit_moves(lexicon) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", AssemblyWarning)
        chain = realize_topology(_styrene_path(3), lexicon.__getitem__, align_coords=False)

    assert all(np.allclose(_positions(unit), _positions(lexicon[STY])) for unit in chain.children)
    assert _smiles(_export(chain)) == TRIMER_SMILES


def test_without_aligning_a_ladder_bonds_without_moving_or_warning(lexicon) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", AssemblyWarning)
        chain = realize_topology(_pim_ladder(lexicon, 3), lexicon.__getitem__, align_coords=False)

    assert _inter_unit_bonds(chain) == 4
    for unit, label in zip(chain.children, ("ttsbi", "tftpn", "ttsbi")):
        assert np.allclose(_positions(unit), _positions(lexicon[UnitKey(label)]))


def test_max_length_error_is_in_angstroms() -> None:
    assert 0 < MAX_LENGTH_ERROR < 1
