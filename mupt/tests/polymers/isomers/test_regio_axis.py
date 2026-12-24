"""Tests for the MarkerSwap (regiochemistry) axis"""

import numpy as np
import pytest

from rdkit import Chem

from mupt.polymers.conventions import ConnectorConventions, free_connectors
from mupt.polymers.exceptions import ConventionError, IsomerValueError
from mupt.polymers.isomers import UNSWAPPED, BackboneTacticity, MarkerSwap, StereoSense
from mupt.polymers.isomers.axes import swap_markers
from mupt.polymers.isomers.axes.stereo import backbone_frame, connector_atoms, stereo_variant, walk_paths
from mupt.polymers.isomers.identity import canonical_identity
from mupt.polymers.lexicon import UnitEntry, isomer_field

PLUS, MINUS = StereoSense.PLUS, StereoSense.MINUS

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
MMA = "[*:1]CC(C)(C(=O)OC)[*:2]"
ETHYLENE = "[*:1]CC[*:2]"
# two strands, 1 -> 2 and 3 -> 4, which meet only at the spiro carbon (atom 0)
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"

FLIP = MarkerSwap({"swapped": (1, 2)})
LADDER_FLIP = MarkerSwap({"swapped": {(1, 2), (3, 4)}})


@pytest.fixture(scope="module")
def styrene() -> UnitEntry:
    return UnitEntry.from_smiles("sty", STYRENE)


@pytest.fixture(scope="module")
def ttsbi() -> UnitEntry:
    return UnitEntry.from_smiles("ttsbi", TTSBI)


def positions(unit) -> np.ndarray:
    return np.vstack([atom.shape.centroid for atom in unit.leaves])


def structure(mol: Chem.Mol) -> str:
    """Canonical isomeric SMILES without map numbers or hydrogens"""
    mol = Chem.RemoveHs(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def regio_and_tactic(label: str, smiles: str) -> UnitEntry:
    entry = UnitEntry.from_smiles(label, smiles)
    entry.add_axes([BackboneTacticity(), FLIP])
    return entry


#region Construction
def test_swaps_normalize_equal() -> None:
    assert MarkerSwap({"swapped": (1, 2)}) == MarkerSwap({"swapped": {(2, 1)}})
    assert MarkerSwap({"swapped": (1, 2)}).swaps == (("swapped", frozenset({(1, 2)})),)


def test_swap_order_does_not_matter() -> None:
    first = MarkerSwap({"a": (1, 2), "b": {(3, 4), (1, 2)}})
    second = MarkerSwap({"b": [(4, 3), (2, 1)], "a": (2, 1)})
    assert first == second
    assert hash(first) == hash(second)
    assert first.variants == second.variants == (UNSWAPPED, "a", "b")


def test_unswapped_constant() -> None:
    assert UNSWAPPED == MarkerSwap.UNSWAPPED == "unswapped"
    assert FLIP.variants[0] == UNSWAPPED
    assert (FLIP.name, FLIP.order) == ("regiochemistry", 0)


def test_different_swaps_are_unequal_axes_with_one_name() -> None:
    assert FLIP != LADDER_FLIP
    assert FLIP.name == LADDER_FLIP.name


def test_permutation() -> None:
    assert FLIP.permutation(UNSWAPPED) == {}
    assert FLIP.permutation("swapped") == {1: 2, 2: 1}
    assert LADDER_FLIP.permutation("swapped") == {1: 2, 2: 1, 3: 4, 4: 3}
    with pytest.raises(IsomerValueError):
        FLIP.permutation("other")


def test_repr() -> None:
    assert repr(LADDER_FLIP) == "MarkerSwap(swaps={'swapped': [(1, 2), (3, 4)]})"


@pytest.mark.parametrize(
    ("swaps", "error", "match"),
    [
        ({"swapped": {(1, 2), (2, 3)}}, ValueError, "only once"),
        ({"swapped": [(1, 2), (2, 1)]}, ValueError, "only once"),
        ({"swapped": (1, 1)}, ValueError, "itself"),
        ({"swapped": (True, 2)}, TypeError, "ints"),
        ({"swapped": (0, 1)}, ValueError, ">= 1"),
        ({"swapped": (1.0, 2)}, TypeError, "ints"),
        ({"swapped": (1, 2, 3)}, TypeError, "2-tuples"),
        ({"swapped": []}, ValueError, "no marker pairs"),
        ({"swapped": "12"}, TypeError, "marker pair"),
        ({UNSWAPPED: (1, 2)}, ValueError, "can't name a swap"),
        ({"": (1, 2)}, ValueError, "empty"),
        ({1: (1, 2)}, TypeError, "str"),
        ({"a": (1, 2), "b": (2, 1)}, ValueError, "same pairs"),
        ({}, ValueError, "at least one"),
        ([(1, 2)], TypeError, "mapping"),
    ],
)
def test_bad_swaps_rejected(swaps, error, match) -> None:
    with pytest.raises(error, match=match):
        MarkerSwap(swaps)


#region Domain
@pytest.mark.parametrize("smiles", [STYRENE, ETHYLENE])
def test_domain_when_the_swap_fits(smiles) -> None:
    # N.B.: no inference: ethylene's swap is allowed, though it gives the same molecule
    assert FLIP.domain(UnitEntry.from_smiles("unit", smiles)) == (UNSWAPPED, "swapped")


def test_domain_is_empty_unless_every_marker_is_present(styrene) -> None:
    assert LADDER_FLIP.domain(styrene) == ()
    assert MarkerSwap({"a": (1, 2), "b": (3, 4)}).domain(styrene) == ()


def test_ttsbi_domain(ttsbi) -> None:
    assert LADDER_FLIP.domain(ttsbi) == (UNSWAPPED, "swapped")


def test_swap_leaving_invalid_walks_raises() -> None:
    def walks(markers):
        return [(0, 1)] if markers == (1, 2) else [(0, 0)]

    conventions = ConnectorConventions(traversal_overrides={"sty": walks})
    entry = UnitEntry.from_smiles("sty", STYRENE, conventions=conventions)
    with pytest.raises(ConventionError, match="'flip'"):
        entry.add_axes([MarkerSwap({"flip": (1, 2)})])


#region apply
def test_unswapped_returns_the_unit(styrene) -> None:
    assert FLIP.apply(styrene.primitive, UNSWAPPED, styrene) is styrene.primitive


def test_styrene_swapped(styrene) -> None:
    swapped = FLIP.apply(styrene.primitive, "swapped", styrene)
    assert styrene.conventions.markers(swapped) == (2, 1)
    assert styrene.conventions.walks("sty", swapped) == ((1, 0),)
    assert [connector.anchor.markers for connector in free_connectors(swapped)] == [{1}, {2}]


def test_ttsbi_swapped_reverses_both_walks(ttsbi) -> None:
    swapped = LADDER_FLIP.apply(ttsbi.primitive, "swapped", ttsbi)
    walks = ttsbi.conventions.walks("ttsbi", swapped)
    assert len(walks) == 2
    assert set(walks) == {(exit_, entry) for entry, exit_ in ttsbi.walks}


def test_apply_keeps_geometry_and_does_not_mutate(styrene) -> None:
    before = styrene.conventions.markers(styrene.primitive)
    swapped = FLIP.apply(styrene.primitive, "swapped", styrene)

    assert swapped is not styrene.primitive
    assert np.allclose(positions(swapped), positions(styrene.primitive))
    assert styrene.conventions.markers(styrene.primitive) == before
    assert styrene.conventions.apply_compatibility(swapped) is swapped


def test_apply_rejects_unknown_variants(styrene) -> None:
    with pytest.raises(IsomerValueError):
        FLIP.apply(styrene.primitive, "flipped", styrene)


def test_swap_markers_by_value() -> None:
    # an AA-BB-like unit with repeated markers: every 1 becomes 2 and every 2 becomes 1
    entry = UnitEntry.from_smiles("aabb", "[*:1]CC([*:1])C([*:2])C[*:2]")
    swapped = swap_markers(entry.primitive, {1: 2, 2: 1}, entry.conventions)
    assert entry.conventions.markers(swapped) == tuple(3 - m for m in entry.conventions.markers(entry.primitive))


def test_swap_markers_without_change_returns_the_unit(styrene) -> None:
    assert swap_markers(styrene.primitive, {3: 4, 4: 3}, styrene.conventions) is styrene.primitive


def test_building_swapped_template_never_embeds(monkeypatch) -> None:
    entry = UnitEntry.from_smiles("sty", STYRENE)
    entry.add_axes([FLIP])
    monkeypatch.setattr(entry, "unit_from_mol", lambda mol: pytest.fail("embedded"))

    template = entry.template(regiochemistry="swapped")
    assert np.allclose(positions(template), positions(entry.primitive))


#region Bonding
def test_head_to_head_junction_is_bondable(styrene) -> None:
    unswapped = styrene.primitive
    swapped = FLIP.apply(unswapped, "swapped", styrene)
    markers = styrene.conventions.markers
    exit_ = free_connectors(unswapped)[markers(unswapped).index(2)]
    entry = free_connectors(swapped)[markers(swapped).index(1)]
    assert exit_.bondable_with(entry)
    assert entry.bondable_with(exit_)

    # both anchors are the CH(Ph) carbon
    for unit, connector_idx in ((unswapped, markers(unswapped).index(2)), (swapped, markers(swapped).index(1))):
        view = styrene.view_of(unit)
        anchor, _ = connector_atoms(view)[connector_idx]
        assert any(neighbor.GetIsAromatic() for neighbor in view.GetAtomWithIdx(anchor).GetNeighbors())


#region coerce
@pytest.mark.parametrize("value", [UNSWAPPED, "swapped", "flipped"])
def test_coerce_accepts_any_name(value) -> None:
    # N.B.: membership is the unit's domain's to check, so other units' variant names coerce too
    assert FLIP.coerce(value) == value


@pytest.mark.parametrize("value", [1, None, ("swapped",)])
def test_coerce_rejects_non_names(value) -> None:
    with pytest.raises(IsomerValueError, match="variant names \\(str\\), e.g. \\['unswapped', 'swapped'\\]"):
        FLIP.coerce(value)


def test_unknown_names_resolve_to_nothing(styrene) -> None:
    entry = styrene.copy()
    entry.add_axes([FLIP])
    with pytest.raises(IsomerValueError, match="allowed: \\['unswapped', 'swapped'\\]"):
        entry.resolve(regiochemistry="flipped")
    assert entry.match(regiochemistry="flipped") == []


#region Together with tacticity
def test_regio_runs_before_tacticity() -> None:
    entry = regio_and_tactic("sty", STYRENE)
    assert list(entry.axes) == ["regiochemistry", "tacticity"]

    entry.build_all()
    templates = [entry.template(isomer) for isomer in entry.isomers()]
    assert len(templates) == 4
    assert len({id(template) for template in templates}) == 4


def test_template_metadata() -> None:
    entry = regio_and_tactic("sty", STYRENE)
    template = entry.template(regiochemistry="swapped", tacticity=PLUS)
    assert template.metadata == {"regiochemistry": "swapped", "tacticity": 1}
    assert isomer_field("regiochemistry").read(template) == "swapped"


def test_swapped_template_sense_is_read_along_its_own_walk() -> None:
    entry = regio_and_tactic("sty", STYRENE)
    template = entry.template(regiochemistry="swapped", tacticity=PLUS)
    view = entry.view_of(template)
    frame = backbone_frame(view, walk_paths(view, entry.conventions.walks("sty", template)))
    assert canonical_identity(stereo_variant(view, frame, PLUS)) == canonical_identity(view)
    assert canonical_identity(stereo_variant(view, frame, MINUS)) != canonical_identity(view)


@pytest.mark.parametrize(("label", "smiles"), [("sty", STYRENE), ("mma", MMA)])
def test_swapped_plus_is_unswapped_minus(label, smiles) -> None:
    entry = regio_and_tactic(label, smiles)

    def molecule(regiochemistry: str, sense: StereoSense) -> str:
        return structure(entry.view_of(entry.template(regiochemistry=regiochemistry, tacticity=sense)))

    assert molecule("swapped", PLUS) == molecule(UNSWAPPED, MINUS)
    assert molecule("swapped", MINUS) == molecule(UNSWAPPED, PLUS)
    assert molecule("swapped", PLUS) != molecule(UNSWAPPED, PLUS)
