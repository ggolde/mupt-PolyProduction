"""Tests for UnitEntry: construction, the unit's properties, and its RDKit conversions"""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pytest

from rdkit import Chem

from mupt.builders.heading import TraversalDirection
from mupt.chemistry.rdkit.linkers import is_linker
from mupt.chemistry.rdkit.sanitization import sanitized_mol
from mupt.chemistry.smiles import DEFAULT_SMILES_READ_PARAMS
from mupt.interfaces.rdkit import primitive_from_rdkit, primitive_to_rdkit

from mupt.polymers.conventions import DEFAULT_CONNECTOR_CONVENTIONS, WILDCARD, free_connectors, is_wildcard
from mupt.polymers.exceptions import (
    AmbiguousIsomerError,
    ConnectorError,
    IsomerValueError,
    LexiconError,
    UnknownAxisError,
)
from mupt.polymers.isomers import BackboneTacticity, IsomerismAxis, IsomerSpec, StereoSense
from mupt.polymers.isomers.axes.stereo import connector_atoms
from mupt.polymers.lexicon import UnitEntry, isomer_field

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"


@pytest.fixture(scope="module")
def styrene() -> UnitEntry:
    return UnitEntry.from_smiles("sty", STYRENE)


def raw_unit(smiles: str):
    """A unit imported straight from SMILES, with empty anchor markers"""
    mol = sanitized_mol(Chem.MolFromSmiles(smiles, DEFAULT_SMILES_READ_PARAMS), add_Hs=True)
    return primitive_from_rdkit(mol, label="unit")


def cip_labels(mol: Chem.Mol) -> list[str]:
    """CIP labels of a Mol's stereocenters"""
    return [label for _, label in Chem.FindMolChiralCenters(mol, useLegacyImplementation=False)]


def linker_bond_lengths(unit) -> list[float]:
    return [float(np.linalg.norm(conn.linker.position - conn.anchor.position)) for conn in free_connectors(unit)]


#region Construction
def test_from_smiles(styrene) -> None:
    assert styrene.label == "sty"
    assert styrene.conventions == DEFAULT_CONNECTOR_CONVENTIONS
    assert styrene.walks == ((0, 1),)
    assert [(conn.anchor.markers, conn.linker.markers) for conn in styrene.connectors] == [({2}, {1}), ({1}, {2})]
    assert styrene.connectors == free_connectors(styrene.primitive)


def test_from_smiles_anchors(styrene) -> None:
    # anchored on CH2 and CH, in that order
    anchors = [styrene.view.GetAtomWithIdx(anchor_idx) for anchor_idx, _ in connector_atoms(styrene.view)]
    assert [(atom.GetSymbol(), atom.GetTotalNumHs(includeNeighbors=True)) for atom in anchors] == [("C", 2), ("C", 1)]


def test_from_smiles_has_no_traversal_direction(styrene) -> None:
    for conn in styrene.connectors:
        markers = conn.anchor.markers | conn.linker.markers
        assert not any(isinstance(marker, TraversalDirection) for marker in markers)


def test_from_smiles_connectors_bondable(styrene) -> None:
    first, second = styrene.connectors
    assert first.bondable_with(second)
    assert not first.bondable_with(free_connectors(styrene.primitive.copy())[0])


def test_from_smiles_linker_bond_lengths(styrene) -> None:
    assert all(length > 1.3 for length in linker_bond_lengths(styrene.primitive))


def test_from_smiles_rejects_real_atom_map_numbers() -> None:
    with pytest.raises(ConnectorError, match=r"\[\*:1\]CC\(c1ccccc1\)\[\*:2\]"):
        UnitEntry.from_smiles("sty", "*[CH2:1][CH:2](c1ccccc1)*")


def test_an_unmapped_linker_is_a_wildcard() -> None:
    entry = UnitEntry.from_smiles("sty", "[*:1]CC(c1ccccc1)*")
    connectors = free_connectors(entry.primitive)

    assert entry.conventions.markers(entry.primitive) == (1, WILDCARD)
    assert is_wildcard(connectors[1]) and not connectors[1].anchor.markers
    assert entry.walks == ()  # a wildcard is on no walk


def test_from_smiles_rejects_unparsable_smiles() -> None:
    with pytest.raises(ValueError, match="parse"):
        UnitEntry.from_smiles("sty", "[*:1]CC(c1cccc")


def test_primitive_kept_when_anchors_and_label_match(styrene) -> None:
    entry = UnitEntry("sty", styrene.primitive)
    assert entry.primitive is styrene.primitive
    assert "view" not in vars(entry)  # the view is built only when needed


def test_primitive_relabelled_as_copy(styrene) -> None:
    entry = UnitEntry("x", styrene.primitive)

    assert entry.primitive.label == "x"
    assert entry.primitive is not styrene.primitive
    assert styrene.primitive.label == "sty"  # the given Primitive is never mutated
    assert np.allclose(positions(entry.primitive), positions(styrene.primitive))


def test_from_smiles_labels_primitive(styrene) -> None:
    assert styrene.primitive.label == "sty"
    assert dict(styrene.primitive.metadata) == {}  # no indices or isomer on the base


def test_primitive_copied_when_anchors_need_setting() -> None:
    unit = raw_unit(STYRENE)
    entry = UnitEntry("x", unit)

    assert entry.primitive is not unit
    assert [conn.anchor.markers for conn in free_connectors(unit)] == [set(), set()]
    assert [conn.anchor.markers for conn in entry.connectors] == [{2}, {1}]


def test_from_unit_dispatches(styrene) -> None:
    assert UnitEntry.from_unit("sty", styrene.primitive).primitive is styrene.primitive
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


def test_round_trip(styrene) -> None:
    exported = primitive_to_rdkit(styrene.primitive, saamr="off")
    reimported = primitive_from_rdkit(exported, label="sty")

    # linker markers survive; compatibility isn't written to RDKit
    assert [conn.linker.markers for conn in free_connectors(reimported)] == [{1}, {2}]
    assert [conn.anchor.markers for conn in free_connectors(reimported)] == [set(), set()]

    restored = DEFAULT_CONNECTOR_CONVENTIONS.apply_compatibility(reimported)
    assert [conn.anchor.markers for conn in free_connectors(restored)] == [{2}, {1}]


#region Views
def test_view_is_cached(styrene) -> None:
    assert styrene.view is styrene.view
    assert styrene.view_of(styrene.primitive) is styrene.view


def test_view_of_other_unit_is_new(styrene) -> None:
    other = styrene.primitive.copy()
    view = styrene.view_of(other)
    assert view is not styrene.view
    assert Chem.MolToSmiles(view) == Chem.MolToSmiles(styrene.view)


def test_view_map_numbers(styrene) -> None:
    linker_map_numbers = [atom.GetAtomMapNum() for atom in styrene.view.GetAtoms() if is_linker(atom)]
    real_map_numbers = [atom.GetAtomMapNum() for atom in styrene.view.GetAtoms() if not is_linker(atom)]
    assert linker_map_numbers == [1, 2]
    assert not any(real_map_numbers)


def test_view_linkers_last(styrene) -> None:
    is_linker_by_idx = [is_linker(atom) for atom in styrene.view.GetAtoms()]
    num_linkers = sum(is_linker_by_idx)
    assert num_linkers == 2
    assert is_linker_by_idx == [False] * (len(is_linker_by_idx) - num_linkers) + [True] * num_linkers


@pytest.mark.parametrize("smiles", ["[*:1]C[C@H](c1ccccc1)[*:2]", "[*:1]C[C@@H](c1ccccc1)[*:2]"])
def test_view_stereo_matches_geometry(smiles) -> None:
    entry = UnitEntry.from_smiles("sty", smiles)
    expected = sanitized_mol(Chem.MolFromSmiles(smiles, DEFAULT_SMILES_READ_PARAMS), add_Hs=True)
    Chem.AssignStereochemistry(expected, cleanIt=True, force=True)

    # N.B.: compare CIP labels only, both on explicit-H Mols; the two number their atoms differently
    assert cip_labels(entry.view) == cip_labels(expected)


#region unit_from_mol
def test_unit_from_mol_keeps_view_order(styrene) -> None:
    rebuilt = styrene.unit_from_mol(styrene.view)

    assert [atom.element.symbol for atom in rebuilt.leaves] == [atom.element.symbol for atom in styrene.primitive.leaves]
    assert [conn.linker.markers for conn in free_connectors(rebuilt)] == [{1}, {2}]
    assert [conn.anchor.markers for conn in free_connectors(rebuilt)] == [{2}, {1}]


def test_unit_from_mol_respects_chiral_tags(styrene) -> None:
    edited = Chem.Mol(styrene.view)
    for atom in edited.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            atom.InvertChirality()

    rebuilt = styrene.unit_from_mol(edited)
    assert cip_labels(styrene.view_of(rebuilt)) != cip_labels(styrene.view)


def test_unit_from_mol_embeds_anew(styrene) -> None:
    # the view's own conformer is ignored; a new one is embedded, with linkers at a bond length
    assert all(length > 1.3 for length in linker_bond_lengths(styrene.unit_from_mol(styrene.view)))


def test_unit_from_mol_does_not_modify_mol(styrene) -> None:
    mol = Chem.Mol(styrene.view)
    styrene.unit_from_mol(mol)
    assert mol.GetNumConformers() == styrene.view.GetNumConformers()


def test_unit_from_mol_uses_entry_seed(styrene) -> None:
    def positions(entry: UnitEntry):
        return np.vstack([atom.shape.centroid for atom in entry.unit_from_mol(styrene.view).leaves])

    same_seed = UnitEntry("sty", styrene.primitive, embed_random_seed=5)
    other_seed = UnitEntry("sty", styrene.primitive, embed_random_seed=6)

    assert np.allclose(positions(same_seed), positions(UnitEntry("sty", styrene.primitive, embed_random_seed=5)))
    assert not np.allclose(positions(same_seed), positions(other_seed))


def test_unit_from_mol_rejects_real_atom_map_numbers(styrene) -> None:
    mapped = Chem.Mol(styrene.view)
    mapped.GetAtomWithIdx(0).SetAtomMapNum(7)
    with pytest.raises(ConnectorError, match="real atoms"):
        styrene.unit_from_mol(mapped)


#region Isomer space helpers
PLUS, MINUS = StereoSense.PLUS, StereoSense.MINUS
ETHYLENE = "[*:1]CC[*:2]"


@dataclass(frozen=True)
class RecordingAxis(IsomerismAxis[str]):
    """A test-only axis: offers fixed values, changes nothing, and logs every call to apply"""
    name: str
    order: int
    values: tuple[str, ...] = ("a", "b")
    log: list = field(default_factory=list, compare=False)

    def domain(self, entry):
        return self.values

    def apply(self, unit, value, entry):
        self.log.append((self.name, value))
        return unit


@pytest.fixture(scope="module")
def ethylene() -> UnitEntry:
    return UnitEntry.from_smiles("eth", ETHYLENE)


@pytest.fixture
def tactic(styrene) -> UnitEntry:
    """A fresh styrene entry (sharing the base Primitive) with a tacticity axis"""
    entry = UnitEntry("sty", styrene.primitive)
    entry.add_axes([BackboneTacticity()])
    return entry


def positions(unit) -> np.ndarray:
    return np.vstack([atom.shape.centroid for atom in unit.leaves])


#region copy
def test_copy_shares_primitive_and_view(styrene) -> None:
    styrene.view  # build it, so there's something to share
    copied = styrene.copy()

    assert copied.primitive is styrene.primitive
    assert copied.view is styrene.view
    assert (copied.label, copied.conventions, copied.embed_random_seed) == (
        styrene.label, styrene.conventions, styrene.embed_random_seed,
    )


def test_copy_has_own_axes_and_cache(tactic) -> None:
    tactic.template(tacticity="+")
    copied = tactic.copy()

    assert list(copied.axes) == ["tacticity"]  # existing axes carry over
    assert not copied.built  # the cache doesn't
    copied.add_axes([RecordingAxis("other", order=0)])
    assert list(tactic.axes) == ["tacticity"]


#region Axes
def test_tactic_unit_has_two_isomers(tactic) -> None:
    assert list(tactic.axes) == ["tacticity"]
    assert tactic.domains() == {"tacticity": (PLUS, MINUS)}
    assert list(tactic.isomers()) == [IsomerSpec.of(tacticity=PLUS), IsomerSpec.of(tacticity=MINUS)]


def test_axis_that_doesnt_apply_is_dropped(ethylene) -> None:
    entry = ethylene.copy()
    entry.add_axes([BackboneTacticity()])

    assert dict(entry.axes) == {}
    assert list(entry.isomers()) == [IsomerSpec()]


def test_add_axes_after_build_raises(tactic) -> None:
    tactic.template(tacticity="+")
    with pytest.raises(LexiconError, match="built"):
        tactic.add_axes([RecordingAxis("other", order=0)])


def test_add_axes_rejects_repeated_names(tactic) -> None:
    with pytest.raises(ValueError, match="already has"):
        tactic.add_axes([BackboneTacticity()])
    with pytest.raises(ValueError, match="share names"):
        tactic.add_axes([RecordingAxis("other", order=0), RecordingAxis("other", order=1)])


def test_add_axes_rejects_bad_axes_and_domains(tactic) -> None:
    with pytest.raises(TypeError):
        tactic.add_axes(["tacticity"])
    with pytest.raises(ValueError, match="repeated"):
        tactic.add_axes([RecordingAxis("other", order=0, values=("a", "a"))])


def test_axes_in_priority_order(tactic) -> None:
    tactic.add_axes([RecordingAxis("zeta", order=0), RecordingAxis("alpha", order=10)])
    assert list(tactic.axes) == ["zeta", "alpha", "tacticity"]  # by order, then name
    assert list(tactic.domains()) == ["zeta", "alpha", "tacticity"]


def test_axes_are_read_only(tactic) -> None:
    with pytest.raises(TypeError):
        tactic.axes["other"] = RecordingAxis("other", order=0)


#region The isomer space
def test_build_all_covers_product_in_priority_order(styrene) -> None:
    entry = UnitEntry("sty", styrene.primitive)
    late, early = RecordingAxis("late", order=10), RecordingAxis("early", order=0)
    entry.add_axes([late, early])
    entry.build_all()

    isomers = list(entry.isomers())
    assert len(isomers) == 4
    assert {(isomer["early"], isomer["late"]) for isomer in isomers} == {("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")}

    # each isomer was built once, with both axes applied
    assert len(early.log) == len(late.log) == 4
    assert [value for _, value in early.log] == [isomer["early"] for isomer in isomers]
    assert [value for _, value in late.log] == [isomer["late"] for isomer in isomers]

    entry.build_all()  # cached: no axis is applied again
    assert len(early.log) == len(late.log) == 4


def test_build_applies_axes_in_priority_order(styrene) -> None:
    log: list = []
    entry = UnitEntry("sty", styrene.primitive)
    entry.add_axes([RecordingAxis("late", order=10, log=log), RecordingAxis("early", order=0, log=log)])

    entry.build(early="b", late="a")
    assert log == [("early", "b"), ("late", "a")]


def test_match(tactic) -> None:
    assert tactic.match() == list(tactic.isomers())
    assert tactic.match(tacticity="-") == [IsomerSpec.of(tacticity=MINUS)]


def test_match_rejects_unknown_axis(tactic) -> None:
    with pytest.raises(UnknownAxisError, match="tacticity"):
        tactic.match(regiochemistry="swapped")


def test_match_outside_domain_matches_nothing(styrene) -> None:
    entry = UnitEntry("sty", styrene.primitive)
    entry.add_axes([RecordingAxis("other", order=0)])
    assert entry.match(other="z") == []


def test_resolve(tactic) -> None:
    assert tactic.resolve(tacticity="+") == IsomerSpec.of(tacticity=PLUS)
    assert tactic.resolve({"tacticity": "+"}, tacticity="-") == IsomerSpec.of(tacticity=MINUS)  # keywords win
    assert tactic.resolve(IsomerSpec.of(tacticity=1)) == IsomerSpec.of(tacticity=PLUS)


def test_resolve_errors_show_the_menu(tactic) -> None:
    with pytest.raises(UnknownAxisError, match="'tacticity'"):
        tactic.resolve(regiochemistry="swapped")
    with pytest.raises(IsomerValueError, match="allowed"):
        tactic.resolve(tacticity=2)
    with pytest.raises(AmbiguousIsomerError, match="missing"):
        tactic.resolve()


def test_resolve_checks_domain(styrene) -> None:
    entry = UnitEntry("sty", styrene.primitive)
    entry.add_axes([RecordingAxis("other", order=0)])
    with pytest.raises(IsomerValueError, match=r"\['a', 'b'\]"):
        entry.resolve(other="z")


#region Shared Primitive
def test_unit_without_axes_is_its_own_template(styrene) -> None:
    entry = UnitEntry("sty", styrene.primitive)

    assert entry.template() is entry.primitive
    assert entry.template(IsomerSpec()) is entry.primitive
    assert "view" not in vars(entry)  # never exported to RDKit


def test_one_tacticity_reuses_base_geometry_and_other_embeds_once(monkeypatch) -> None:
    entry = UnitEntry.from_smiles("sty", STYRENE)
    entry.add_axes([BackboneTacticity()])
    calls = []
    original = entry.unit_from_mol
    monkeypatch.setattr(entry, "unit_from_mol", lambda mol: calls.append(mol) or original(mol))

    entry.build_all()
    templates = [entry.template(isomer) for isomer in entry.isomers()]

    # every template is its own object (each holds its isomer), but only one needed embedding
    assert not any(template is entry.primitive for template in templates)
    assert sum(np.allclose(positions(template), positions(entry.primitive)) for template in templates) == 1
    assert len(calls) == 1


def test_primitive_unit_keeps_its_geometry(tactic) -> None:
    # a unit given as a Primitive (here, the MINUS template) gives the isomer it matches its geometry
    given = tactic.template(tacticity="-")
    entry = UnitEntry("sty", given)
    entry.add_axes([BackboneTacticity()])

    assert entry.primitive is given
    assert np.allclose(positions(entry.template(tacticity="-")), positions(given))
    assert not np.allclose(positions(entry.template(tacticity="+")), positions(given))
    assert entry.template(tacticity="+").metadata["tacticity"] == 1  # given's own isomer is overwritten


def test_template_is_cached(tactic) -> None:
    first = tactic.template(IsomerSpec.of(tacticity=PLUS))
    assert tactic.template(tacticity="+") is first
    assert tactic.template(tacticity=1) is first
    assert tactic.built


def test_build_bypasses_cache(tactic) -> None:
    # every build gives a new Primitive, but each isomer has one cached template
    for isomer in tactic.isomers():
        assert tactic.build(isomer) is not tactic.template(isomer)
        assert tactic.template(isomer) is tactic.template(isomer)


#region Built templates
@pytest.mark.parametrize("sense", ["+", "-"])
def test_templates_keep_connectors(tactic, sense) -> None:
    template = tactic.template(tacticity=sense)
    connectors = free_connectors(template)
    assert [(conn.anchor.markers, conn.linker.markers) for conn in connectors] == [({2}, {1}), ({1}, {2})]

    # each walk's entry connector bonds to the exit connector of another copy
    other = free_connectors(template.copy())
    for entry_idx, exit_idx in tactic.walks:
        assert connectors[entry_idx].bondable_with(other[exit_idx])


def test_templates_keep_atom_metadata(styrene) -> None:
    unit = styrene.primitive.copy()
    for idx, atom in enumerate(unit.leaves):
        atom.metadata["tag"] = f"atom{idx}"
    entry = UnitEntry("sty", unit)
    entry.add_axes([BackboneTacticity()])

    base_keys = [sorted(atom.metadata) for atom in entry.primitive.leaves]
    for isomer in entry.isomers():
        template = entry.template(isomer)
        assert [atom.metadata["tag"] for atom in template.leaves] == [f"atom{idx}" for idx in range(len(base_keys))]
        # no RDKit stereo perception props (e.g. "_CIPCode") leak in from the edited view
        assert [sorted(atom.metadata) for atom in template.leaves] == base_keys


#region Template data
@pytest.mark.parametrize("sense, plain", [("+", 1), ("-", -1)])
def test_templates_hold_label_and_isomer(tactic, sense, plain) -> None:
    template = tactic.template(tacticity=sense)

    assert template.label == "sty"
    assert dict(template.metadata) == {"tacticity": plain}  # nothing else: no indices, no components
    assert type(template.metadata["tacticity"]) is int  # plain, so exporters keep the type
    assert tactic.axes["tacticity"].coerce(isomer_field("tacticity").read(template)) is StereoSense(plain)


def test_copies_carry_template_data(tactic) -> None:
    template = tactic.template(tacticity="+")
    copied = template.copy()

    assert copied.label == "sty"
    assert dict(copied.metadata) == {"tacticity": 1}
    copied.metadata["tacticity"] = -1
    assert template.metadata["tacticity"] == 1  # copies don't share the metadata dict


def test_template_data_survives_rdkit_export(tactic) -> None:
    mol = primitive_to_rdkit(tactic.template(tacticity="-"), saamr="off")
    assert mol.GetIntProp("tacticity") == -1


def test_unit_without_axes_holds_no_isomer(styrene) -> None:
    entry = UnitEntry("sty", styrene.primitive)
    assert dict(entry.template().metadata) == {}


def test_unchanged_base_gets_isomer_on_copy(styrene) -> None:
    entry = UnitEntry("sty", styrene.primitive)
    entry.add_axes([RecordingAxis("other", order=0)])  # changes nothing

    template = entry.template(other="a")

    assert template is not entry.primitive
    assert template.metadata["other"] == "a"
    assert np.allclose(positions(template), positions(entry.primitive))
    assert dict(entry.primitive.metadata) == {}  # the shared base never holds an isomer


class Color(Enum):
    RED = "red"
    BLUE = "blue"


def test_enum_values_stored_as_their_values(styrene) -> None:
    entry = UnitEntry("sty", styrene.primitive)
    entry.add_axes([RecordingAxis("color", order=0, values=(Color.RED, Color.BLUE))])
    template = entry.template(color=Color.BLUE)
    assert template.metadata["color"] == "blue" and type(template.metadata["color"]) is str


def test_domain_without_plain_form_raises(styrene) -> None:
    entry = UnitEntry("sty", styrene.primitive)
    with pytest.raises(TypeError, match="metadata"):
        entry.add_axes([RecordingAxis("shape", order=0, values=((1, 2), (3, 4)))])
    assert dict(entry.axes) == {}


def test_building_never_mutates_base(tactic) -> None:
    before_positions = positions(tactic.primitive)
    before_markers = [(conn.anchor.markers, conn.linker.markers) for conn in tactic.connectors]
    before_identity = Chem.MolToSmiles(tactic.view)

    tactic.build_all()

    assert np.allclose(positions(tactic.primitive), before_positions)
    assert [(conn.anchor.markers, conn.linker.markers) for conn in tactic.connectors] == before_markers
    assert Chem.MolToSmiles(tactic.view_of(tactic.primitive.copy())) == before_identity
