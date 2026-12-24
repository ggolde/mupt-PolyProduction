"""Tests for the backbone frame, StereoSense, and the BackboneTacticity axis"""

import numpy as np
import pytest

from rdkit import Chem

from mupt.polymers.conventions import ConnectorConventions, free_connectors
from mupt.polymers.exceptions import ConnectorError, IsomerValueError
from mupt.polymers.isomers.axes.stereo import (
    BackboneTacticity,
    StereoSense,
    backbone_frame,
    canonical_neighbors,
    connector_atoms,
    walk_paths,
)
from mupt.polymers.isomers.identity import canonical_identity
from mupt.polymers.lexicon import UnitEntry

PLUS, MINUS = StereoSense.PLUS, StereoSense.MINUS
TACTICITY = BackboneTacticity()

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
MMA = "[*:1]CC(C)(C(=O)OC)[*:2]"
# two strands, 1 -> 2 and 3 -> 4, which meet only at the spiro carbon (atom 0)
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"

# the same monomers, written several ways (atom order changes; structure doesn't)
STYRENE_SPELLINGS = [
    "[*:1]CC(c1ccccc1)[*:2]",
    "[*:1]CC([*:2])c1ccccc1",
    "c1ccccc1C([*:2])C[*:1]",
    "[*:2]C(c1ccccc1)C[*:1]",
]
MMA_SPELLINGS = [
    "[*:1]CC(C)(C(=O)OC)[*:2]",
    "[*:1]CC(C(=O)OC)(C)[*:2]",
    "COC(=O)C(C)([*:2])C[*:1]",
    "[*:2]C(C)(C(=O)OC)C[*:1]",
]

# reference structures from the stereo_variant of mupt.polymers_old (head = marker 1, tail = marker 2), with map
# numbers and hydrogens removed
REFERENCE_STRUCTURES = {
    ("sty", PLUS): "*C[C@H](*)c1ccccc1",
    ("sty", MINUS): "*C[C@@H](*)c1ccccc1",
    ("mma", PLUS): "*C[C@@](*)(C)C(=O)OC",
    ("mma", MINUS): "*C[C@](*)(C)C(=O)OC",
}


@pytest.fixture(scope="module")
def styrene() -> UnitEntry:
    return UnitEntry.from_smiles("sty", STYRENE)


@pytest.fixture(scope="module")
def mma() -> UnitEntry:
    return UnitEntry.from_smiles("mma", MMA)


@pytest.fixture(scope="module")
def ttsbi() -> UnitEntry:
    return UnitEntry.from_smiles("ttsbi", TTSBI)


def structure(mol: Chem.Mol) -> str:
    """Canonical isomeric SMILES without map numbers or hydrogens"""
    mol = Chem.RemoveHs(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def cip_labels(mol: Chem.Mol) -> list[str]:
    """CIP labels of a Mol's stereocenters"""
    return [label for _, label in Chem.FindMolChiralCenters(mol, useLegacyImplementation=False)]


def built_view(entry: UnitEntry, sense: StereoSense, unit=None) -> Chem.Mol:
    """The view of a unit with its tacticity set"""
    unit = entry.primitive if (unit is None) else unit
    return entry.view_of(TACTICITY.apply(unit, sense, entry))


def frame_of(entry: UnitEntry, mol: Chem.Mol) -> dict:
    return backbone_frame(mol, walk_paths(mol, entry.conventions.walks(entry.label, entry.primitive)))


def handedness(mol: Chem.Mol, center: int, order: tuple[int, ...]) -> float:
    """Sign of the triple product of (entry side, exit side, X) about a center, from the geometry"""
    positions = mol.GetConformer().GetPositions()
    entry_side, exit_side, side_group = (positions[idx] - positions[center] for idx in order[:3])
    return float(np.sign(np.linalg.det([entry_side, exit_side, side_group])))


#region StereoSense
def test_stereo_sense() -> None:
    assert -PLUS is MINUS
    assert -MINUS is PLUS
    assert (str(PLUS), str(MINUS)) == ("+", "-")
    assert PLUS == 1 and MINUS == -1


@pytest.mark.parametrize(
    "value, sense",
    [(PLUS, PLUS), (1, PLUS), (-1, MINUS), ("+", PLUS), ("-", MINUS), ("plus", PLUS), ("MINUS", MINUS)],
)
def test_coerce(value, sense) -> None:
    assert TACTICITY.coerce(value) is sense


@pytest.mark.parametrize("value", ["x", 2, 0, True, None, 1.0])
def test_coerce_rejects(value) -> None:
    with pytest.raises(IsomerValueError, match="allowed"):
        TACTICITY.coerce(value)


def test_axis_equality() -> None:
    assert BackboneTacticity() == BackboneTacticity()
    assert hash(BackboneTacticity()) == hash(BackboneTacticity())
    assert (TACTICITY.name, TACTICITY.order) == ("tacticity", 10)


#region The backbone
def test_connector_atoms_match_connectors(styrene) -> None:
    positions = styrene.view.GetConformer().GetPositions()
    pairs = connector_atoms(styrene.view)
    assert len(pairs) == len(styrene.connectors)

    for (anchor_idx, linker_idx), conn in zip(pairs, styrene.connectors):
        assert np.allclose(positions[anchor_idx], conn.anchor.position)
        assert np.allclose(positions[linker_idx], conn.linker.position)


@pytest.mark.parametrize("smiles", ["C[*:1]C", "[*:1][*:2]"])
def test_connector_atoms_rejects_linkers_not_on_one_real_atom(smiles) -> None:
    with pytest.raises(ConnectorError, match="exactly one real atom"):
        connector_atoms(Chem.MolFromSmiles(smiles))


def test_walk_path_runs_linker_to_linker(styrene) -> None:
    (first_anchor, first_linker), (second_anchor, second_linker) = connector_atoms(styrene.view)
    (path,) = walk_paths(styrene.view, styrene.walks)
    assert path == [first_linker, first_anchor, second_anchor, second_linker]


def test_single_atom_backbone() -> None:
    entry = UnitEntry.from_smiles("x", "[*:1]C(C)[*:2]")
    (path,) = walk_paths(entry.view, entry.walks)
    assert len(path) == 3  # linker, the one carbon, linker
    assert TACTICITY.domain(entry) == (PLUS, MINUS)


def test_ladder_paths_meet_at_spiro_carbon(ttsbi) -> None:
    paths = walk_paths(ttsbi.view, ttsbi.walks)
    assert len(paths) == 2
    assert all(0 in path for path in paths)
    assert list(frame_of(ttsbi, ttsbi.view)) == [0]


def test_side_chain_stereocenters_are_not_backbone() -> None:
    entry = UnitEntry.from_smiles("x", "[*:1]CC(C(=O)O[C@@H](C)CC)[*:2]")
    (center,) = frame_of(entry, entry.view)
    assert center in connector_atoms(entry.view)[1]  # the CH carrying the second connector


#region Side groups
def test_styrene_side_group_is_phenyl(styrene) -> None:
    ((center, order),) = frame_of(styrene, styrene.view).items()
    (entry_anchor, _), (_, exit_linker) = connector_atoms(styrene.view)
    entry_side, exit_side, side_group, rest = order

    assert (entry_side, exit_side) == (entry_anchor, exit_linker)
    assert styrene.view.GetAtomWithIdx(side_group).GetIsAromatic()
    assert styrene.view.GetAtomWithIdx(rest).GetSymbol() == "H"


def test_mma_side_group_is_ester(mma) -> None:
    ((center, order),) = frame_of(mma, mma.view).items()
    side_group, rest = (mma.view.GetAtomWithIdx(idx) for idx in order[2:])

    assert any(nbr.GetSymbol() == "O" for nbr in side_group.GetNeighbors())  # the carbonyl carbon
    assert rest.GetDegree() == 4  # the methyl


def test_ttsbi_side_group_by_ring_tie_break(ttsbi) -> None:
    order = frame_of(ttsbi, ttsbi.view)[0]

    # the CH2 arms tie on CIP rank; the one in the entry-side neighbor's five-membered ring comes first
    rings = ttsbi.view.GetRingInfo().AtomRings()
    assert any({0, order[0], order[2]} <= set(ring) for ring in rings)
    assert not any({0, order[0], order[3]} <= set(ring) for ring in rings)


def test_tied_side_groups_are_left_out() -> None:
    entry = UnitEntry.from_smiles("pib", "[*:1]CC(C)(C)[*:2]")
    paths = walk_paths(entry.view, entry.walks)
    center = connector_atoms(entry.view)[1][0]

    assert canonical_neighbors(entry.view, center, paths) is None
    assert TACTICITY.domain(entry) == ()


#region Domain
def test_domain(styrene) -> None:
    assert TACTICITY.domain(styrene) == (PLUS, MINUS)


def test_ethylene_has_no_domain() -> None:
    assert TACTICITY.domain(UnitEntry.from_smiles("eth", "[*:1]CC[*:2]")) == ()


#region Applying values
@pytest.mark.parametrize("label, spellings", [("sty", STYRENE_SPELLINGS), ("mma", MMA_SPELLINGS)])
@pytest.mark.parametrize("sense", [PLUS, MINUS])
def test_matches_reference_for_every_spelling(label, spellings, sense) -> None:
    for smiles in spellings:
        entry = UnitEntry.from_smiles(label, smiles)
        assert structure(built_view(entry, sense)) == REFERENCE_STRUCTURES[label, sense], smiles


@pytest.mark.parametrize("smiles", ["[*:1]C[C@H](C)[*:2]", "[*:1]C[C@@H](C)[*:2]"])
def test_input_stereo_is_replaced(smiles) -> None:
    entry = UnitEntry.from_smiles("pp", smiles)
    assert structure(built_view(entry, PLUS)) == "*C[C@H](*)C"


def test_side_chain_stereo_is_kept() -> None:
    entry = UnitEntry.from_smiles("x", "[*:1]CC(C(=O)O[C@@H](C)CC)[*:2]")
    assert structure(built_view(entry, PLUS)) == "*C[C@H](*)C(=O)O[C@@H](C)CC"
    assert structure(built_view(entry, MINUS)) == "*C[C@@H](*)C(=O)O[C@@H](C)CC"


def test_ttsbi_senses_differ(ttsbi) -> None:
    assert canonical_identity(built_view(ttsbi, PLUS)) != canonical_identity(built_view(ttsbi, MINUS))


@pytest.mark.parametrize("sense", [PLUS, MINUS])
def test_equal_senses_put_side_groups_on_the_same_side(styrene, mma, sense) -> None:
    # isotactic across units: the geometry has X on the same side of the backbone for both units
    sides = set()
    for entry in (styrene, mma):
        view = built_view(entry, sense)
        ((center, order),) = frame_of(entry, view).items()
        sides.add(handedness(view, center, order))

    assert len(sides) == 1


def test_opposite_senses_are_mirror_images(styrene) -> None:
    plus, minus = (built_view(styrene, sense) for sense in (PLUS, MINUS))
    ((center, order),) = frame_of(styrene, plus).items()
    assert handedness(plus, center, order) == -handedness(minus, center, order)


def test_apply_reuses_matching_unit(styrene) -> None:
    built = {sense: TACTICITY.apply(styrene.primitive, sense, styrene) for sense in (PLUS, MINUS)}

    # the base geometry is one of the two; the other is embedded anew
    assert sum(unit is styrene.primitive for unit in built.values()) == 1
    for unit in built.values():
        assert [conn.linker.markers for conn in free_connectors(unit)] == [{1}, {2}]
        assert [conn.anchor.markers for conn in free_connectors(unit)] == [{2}, {1}]


def test_apply_does_not_mutate(styrene) -> None:
    before = canonical_identity(styrene.view_of(styrene.primitive.copy()))
    for sense in (PLUS, MINUS):
        TACTICITY.apply(styrene.primitive, sense, styrene)
    assert canonical_identity(styrene.view_of(styrene.primitive.copy())) == before


def test_apply_rejects_uncoerced_values(styrene) -> None:
    with pytest.raises(IsomerValueError):
        TACTICITY.apply(styrene.primitive, "+", styrene)


#region The walk sets the frame
def test_apply_uses_the_current_walks(styrene) -> None:
    # swapping the linker markers reverses the walk, so the same sense gives the mirror image
    swapped = styrene.primitive.copy()
    first, second = free_connectors(swapped)
    first.linker.markers, second.linker.markers = {2}, {1}
    swapped = styrene.conventions.apply_compatibility(swapped)
    assert styrene.conventions.walks("sty", swapped) == ((1, 0),)

    assert cip_labels(built_view(styrene, PLUS, unit=swapped)) == cip_labels(built_view(styrene, MINUS))
    assert cip_labels(built_view(styrene, PLUS, unit=swapped)) != cip_labels(built_view(styrene, PLUS))


def test_reversed_traversal_rule_mirrors(styrene) -> None:
    reversed_walk = ConnectorConventions(traversal_overrides={"sty": lambda markers: [(1, 0)]})
    reversed_styrene = UnitEntry.from_smiles("sty", STYRENE, conventions=reversed_walk)
    assert reversed_styrene.walks == ((1, 0),)

    assert cip_labels(built_view(reversed_styrene, PLUS)) == cip_labels(built_view(styrene, MINUS))
