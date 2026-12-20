"""Tests for isomer identity: canonical isomeric SMILES of a unit's view"""

import random

import pytest

from rdkit import Chem

from mupt.chemistry.rdkit.linkers import is_linker

from mupt.polymers.conventions import DEFAULT_CONNECTOR_CONVENTIONS
from mupt.polymers.isomers.identity import canonical_identity
from mupt.polymers.isomers.rdkit_io import primitive_from_smiles, rdkit_view

CHIRAL_STYRENE = "[*:1]C[C@H](c1ccccc1)[*:2]"


@pytest.fixture(scope="module")
def view():
    return rdkit_view(primitive_from_smiles(CHIRAL_STYRENE, "sty", DEFAULT_CONNECTOR_CONVENTIONS))


def test_identity_independent_of_atom_order(view) -> None:
    order = list(range(view.GetNumAtoms()))
    random.Random(0).shuffle(order)
    assert canonical_identity(Chem.RenumberAtoms(view, order)) == canonical_identity(view)


def test_identity_independent_of_smiles_order(view) -> None:
    rewritten = Chem.MolToSmiles(Chem.MolFromSmiles(CHIRAL_STYRENE), doRandom=True, canonical=False)
    other = rdkit_view(primitive_from_smiles(rewritten, "sty", DEFAULT_CONNECTOR_CONVENTIONS))
    assert canonical_identity(other) == canonical_identity(view)


def test_identity_differs_with_swapped_markers(view) -> None:
    swapped = Chem.Mol(view)
    linkers = [atom for atom in swapped.GetAtoms() if is_linker(atom)]
    first, second = (atom.GetAtomMapNum() for atom in linkers)
    linkers[0].SetAtomMapNum(second)
    linkers[1].SetAtomMapNum(first)

    assert canonical_identity(swapped) != canonical_identity(view)


def test_identity_differs_with_inverted_stereo(view) -> None:
    inverted = Chem.Mol(view)
    for atom in inverted.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            atom.InvertChirality()

    assert canonical_identity(inverted) != canonical_identity(view)


def test_identity_ignores_real_atom_map_numbers(view) -> None:
    mapped = Chem.Mol(view)
    mapped.GetAtomWithIdx(0).SetAtomMapNum(7)
    assert canonical_identity(mapped) == canonical_identity(view)


def test_identity_does_not_modify_mol(view) -> None:
    mapped = Chem.Mol(view)
    mapped.GetAtomWithIdx(0).SetAtomMapNum(7)
    canonical_identity(mapped)
    assert mapped.GetAtomWithIdx(0).GetAtomMapNum() == 7
