"""Tests for UnitEntry: construction and the unit's properties"""

import pytest

from rdkit import Chem

from mupt.chemistry.rdkit.sanitization import sanitized_mol
from mupt.chemistry.smiles import DEFAULT_SMILES_READ_PARAMS
from mupt.interfaces.rdkit import primitive_from_rdkit

from mupt.polymers.conventions import DEFAULT_CONNECTOR_CONVENTIONS, free_connectors
from mupt.polymers.lexicon import UnitEntry

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"


@pytest.fixture(scope="module")
def styrene() -> UnitEntry:
    return UnitEntry.from_smiles("sty", STYRENE)


def raw_unit(smiles: str):
    """A unit imported straight from SMILES, with empty anchor markers"""
    mol = sanitized_mol(Chem.MolFromSmiles(smiles, DEFAULT_SMILES_READ_PARAMS), add_Hs=True)
    return primitive_from_rdkit(mol, label="unit")


#region Construction
def test_from_smiles(styrene) -> None:
    assert styrene.label == "sty"
    assert styrene.conventions == DEFAULT_CONNECTOR_CONVENTIONS
    assert styrene.walks == ((0, 1),)
    assert [(conn.anchor.markers, conn.linker.markers) for conn in styrene.connectors] == [({2}, {1}), ({1}, {2})]
    assert styrene.connectors == free_connectors(styrene.primitive)


def test_primitive_kept_when_anchors_match(styrene) -> None:
    entry = UnitEntry("x", styrene.primitive)
    assert entry.primitive is styrene.primitive
    assert "view" not in vars(entry)  # the view is built only when needed


def test_primitive_copied_when_anchors_need_setting() -> None:
    unit = raw_unit(STYRENE)
    entry = UnitEntry("x", unit)

    assert entry.primitive is not unit
    assert [conn.anchor.markers for conn in free_connectors(unit)] == [set(), set()]
    assert [conn.anchor.markers for conn in entry.connectors] == [{2}, {1}]


def test_from_unit_dispatches(styrene) -> None:
    assert UnitEntry.from_unit("x", styrene.primitive).primitive is styrene.primitive
    assert UnitEntry.from_unit("x", STYRENE).walks == ((0, 1),)


@pytest.mark.parametrize(
    "label, primitive, kwargs",
    [
        (1, "styrene", {}),
        ("x", STYRENE, {}),  # SMILES belongs in from_smiles
        ("x", "styrene", {"conventions": "default"}),
    ],
)
def test_rejects_bad_arguments(styrene, label, primitive, kwargs) -> None:
    primitive = styrene.primitive if (primitive == "styrene") else primitive
    with pytest.raises(TypeError):
        UnitEntry(label, primitive, **kwargs)


#region Views
def test_view_is_cached(styrene) -> None:
    assert styrene.view is styrene.view
    assert styrene.view_of(styrene.primitive) is styrene.view


def test_view_of_other_unit_is_new(styrene) -> None:
    other = styrene.primitive.copy()
    view = styrene.view_of(other)
    assert view is not styrene.view
    assert Chem.MolToSmiles(view) == Chem.MolToSmiles(styrene.view)
