"""Tests for conversions between a unit's Primitive and RDKit"""

import numpy as np
import pytest

from rdkit import Chem

from mupt.builders.heading import TraversalDirection
from mupt.chemistry.rdkit.linkers import is_linker
from mupt.chemistry.rdkit.sanitization import sanitized_mol
from mupt.chemistry.smiles import DEFAULT_SMILES_READ_PARAMS
from mupt.interfaces.rdkit import primitive_from_rdkit, primitive_to_rdkit

from mupt.polymers.conventions import DEFAULT_CONNECTOR_CONVENTIONS, free_connectors
from mupt.polymers.exceptions import ConnectorError
from mupt.polymers.isomers.rdkit_io import (
    connector_atoms,
    primitive_from_mol,
    primitive_from_smiles,
    rdkit_view,
)

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"


@pytest.fixture(scope="module")
def styrene():
    return primitive_from_smiles(STYRENE, "sty", DEFAULT_CONNECTOR_CONVENTIONS)


@pytest.fixture(scope="module")
def styrene_view(styrene):
    return rdkit_view(styrene)


def chiral_centers(mol: Chem.Mol) -> list[tuple[int, str]]:
    """CIP labels of a Mol's real stereocenters"""
    return Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)


#region primitive_from_smiles
def test_from_smiles_connectors(styrene, styrene_view) -> None:
    first, second = free_connectors(styrene)
    assert (first.anchor.markers, first.linker.markers) == ({2}, {1})
    assert (second.anchor.markers, second.linker.markers) == ({1}, {2})

    # anchored on CH2 and CH, in that order
    anchors = [styrene_view.GetAtomWithIdx(anchor_idx) for anchor_idx, _ in connector_atoms(styrene_view)]
    assert [(atom.GetSymbol(), atom.GetTotalNumHs(includeNeighbors=True)) for atom in anchors] == [("C", 2), ("C", 1)]


def test_from_smiles_has_no_traversal_direction(styrene) -> None:
    for conn in free_connectors(styrene):
        markers = conn.anchor.markers | conn.linker.markers
        assert not any(isinstance(marker, TraversalDirection) for marker in markers)


def test_from_smiles_connectors_bondable(styrene) -> None:
    first, second = free_connectors(styrene)
    assert first.bondable_with(second)
    assert not first.bondable_with(free_connectors(styrene.copy())[0])


def test_from_smiles_linker_bond_lengths(styrene) -> None:
    for conn in free_connectors(styrene):
        assert np.linalg.norm(conn.linker.position - conn.anchor.position) > 1.3


def test_from_smiles_rejects_real_atom_map_numbers() -> None:
    with pytest.raises(ConnectorError, match=r"\[\*:1\]CC\(c1ccccc1\)\[\*:2\]"):
        primitive_from_smiles("*[CH2:1][CH:2](c1ccccc1)*", "sty", DEFAULT_CONNECTOR_CONVENTIONS)


def test_from_smiles_rejects_unmapped_linker() -> None:
    with pytest.raises(ConnectorError, match="without map numbers"):
        primitive_from_smiles("[*:1]CC(c1ccccc1)*", "sty", DEFAULT_CONNECTOR_CONVENTIONS)


def test_from_smiles_rejects_unparsable_smiles() -> None:
    with pytest.raises(ValueError, match="parse"):
        primitive_from_smiles("[*:1]CC(c1cccc", "sty", DEFAULT_CONNECTOR_CONVENTIONS)


def test_round_trip(styrene) -> None:
    exported = primitive_to_rdkit(styrene, saamr="off")
    reimported = primitive_from_rdkit(exported, label="sty")

    # linker markers survive; compatibility isn't written to RDKit
    assert [conn.linker.markers for conn in free_connectors(reimported)] == [{1}, {2}]
    assert [conn.anchor.markers for conn in free_connectors(reimported)] == [set(), set()]

    restored = DEFAULT_CONNECTOR_CONVENTIONS.apply_compatibility(reimported)
    assert [conn.anchor.markers for conn in free_connectors(restored)] == [{2}, {1}]


#region rdkit_view
def test_view_map_numbers(styrene_view) -> None:
    linker_map_numbers = [atom.GetAtomMapNum() for atom in styrene_view.GetAtoms() if is_linker(atom)]
    real_map_numbers = [atom.GetAtomMapNum() for atom in styrene_view.GetAtoms() if not is_linker(atom)]
    assert linker_map_numbers == [1, 2]
    assert not any(real_map_numbers)


def test_view_linkers_last(styrene_view) -> None:
    is_linker_by_idx = [is_linker(atom) for atom in styrene_view.GetAtoms()]
    num_linkers = sum(is_linker_by_idx)
    assert num_linkers == 2
    assert is_linker_by_idx == [False] * (len(is_linker_by_idx) - num_linkers) + [True] * num_linkers


def test_connector_atoms_match_connectors(styrene, styrene_view) -> None:
    positions = styrene_view.GetConformer().GetPositions()
    pairs = connector_atoms(styrene_view)
    connectors = free_connectors(styrene)
    assert len(pairs) == len(connectors)

    for (anchor_idx, linker_idx), conn in zip(pairs, connectors):
        assert np.allclose(positions[anchor_idx], conn.anchor.position)
        assert np.allclose(positions[linker_idx], conn.linker.position)


@pytest.mark.parametrize("smiles", ["[*:1]C[C@H](c1ccccc1)[*:2]", "[*:1]C[C@@H](c1ccccc1)[*:2]"])
def test_view_stereo_matches_geometry(smiles) -> None:
    unit = primitive_from_smiles(smiles, "sty", DEFAULT_CONNECTOR_CONVENTIONS)
    expected = sanitized_mol(Chem.MolFromSmiles(smiles, DEFAULT_SMILES_READ_PARAMS), add_Hs=True)
    Chem.AssignStereochemistry(expected, cleanIt=True, force=True)

    # N.B.: compare CIP labels only; the SMILES Mol and the view number their atoms differently
    assert [label for _, label in chiral_centers(rdkit_view(unit))] == [label for _, label in chiral_centers(expected)]


#region primitive_from_mol
def test_from_mol_keeps_view_order(styrene, styrene_view) -> None:
    rebuilt = primitive_from_mol(styrene_view, "sty", DEFAULT_CONNECTOR_CONVENTIONS)

    assert [atom.element.symbol for atom in rebuilt.leaves] == [atom.element.symbol for atom in styrene.leaves]
    assert [conn.linker.markers for conn in free_connectors(rebuilt)] == [{1}, {2}]
    assert [conn.anchor.markers for conn in free_connectors(rebuilt)] == [{2}, {1}]


def test_from_mol_respects_chiral_tags(styrene_view) -> None:
    edited = Chem.Mol(styrene_view)
    (center_idx, _), = chiral_centers(edited)
    edited.GetAtomWithIdx(center_idx).InvertChirality()

    rebuilt = primitive_from_mol(edited, "sty", DEFAULT_CONNECTOR_CONVENTIONS)
    assert chiral_centers(rdkit_view(rebuilt)) != chiral_centers(styrene_view)


def test_from_mol_does_not_modify_mol(styrene_view) -> None:
    mol = Chem.Mol(styrene_view)
    num_conformers = mol.GetNumConformers()
    primitive_from_mol(mol, "sty", DEFAULT_CONNECTOR_CONVENTIONS)
    assert mol.GetNumConformers() == num_conformers
