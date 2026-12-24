"""Tests for the Lexicon: construction, checks, and keyword queries over units and their isomers"""

from dataclasses import dataclass

import pytest

from mupt.polymers.conventions import ConnectorConventions, MarkerPairs
from mupt.polymers.exceptions import (
    AmbiguousIsomerError,
    ConventionError,
    IsomerValueError,
    LexiconError,
    NoMatchingIsomerError,
    UnknownAxisError,
    UnknownUnitError,
)
from mupt.polymers.isomers import BackboneTacticity, IsomerismAxis, IsomerSpec, StereoSense, UnitKey
from mupt.polymers.lexicon import Lexicon, UnitEntry

PLUS, MINUS = StereoSense.PLUS, StereoSense.MINUS
STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
ETHYLENE = "[*:1]CC[*:2]"


@dataclass(frozen=True)
class NamedAxis(IsomerismAxis[str]):
    """A test-only axis with a given name, offering fixed values and changing nothing"""
    name: str
    order: int = 0
    values: tuple[str, ...] = ("a", "b")

    def domain(self, entry):
        return self.values

    def apply(self, unit, value, entry):
        return unit


@pytest.fixture(scope="module")
def entries() -> dict[str, UnitEntry]:
    """Bare entries, embedded once for the module; lexicons copy them"""
    return {"sty": UnitEntry.from_smiles("sty", STYRENE), "ethylene": UnitEntry.from_smiles("ethylene", ETHYLENE)}


@pytest.fixture
def lexicon(entries) -> Lexicon:
    """styrene with a tacticity axis; ethylene given one too, which doesn't apply to it"""
    return Lexicon.from_units(entries, axes={"sty": [BackboneTacticity()], "ethylene": [BackboneTacticity()]})


#region Construction
def test_from_units_accepts_smiles_primitives_and_entries(entries) -> None:
    lexicon = Lexicon.from_units({
        "sty": entries["sty"],
        "ethylene": entries["ethylene"].primitive,
        "propylene": "[*:1]CC(C)[*:2]",
    })
    assert list(lexicon) == ["sty", "ethylene", "propylene"]
    assert "sty" in lexicon and "nylon" not in lexicon
    assert lexicon.entry("ethylene").primitive is entries["ethylene"].primitive


def test_from_units_copies_entries(entries) -> None:
    lexicon = Lexicon.from_units(entries, axes={"sty": [BackboneTacticity()]})

    assert lexicon.entry("sty") is not entries["sty"]
    assert lexicon.entry("sty").primitive is entries["sty"].primitive  # the base template is shared
    assert dict(entries["sty"].axes) == {}  # the caller's entry got no axes


def test_from_units_rejects_mislabelled_entry(entries) -> None:
    with pytest.raises(LexiconError, match="'sty'"):
        Lexicon.from_units({"polystyrene": entries["sty"]})


def test_repr(lexicon) -> None:
    assert repr(lexicon) == "Lexicon(sty: 2 isomers [tacticity], ethylene: 1 isomer)"


def test_rejects_repeated_labels(entries) -> None:
    with pytest.raises(LexiconError, match="more than once"):
        Lexicon([entries["sty"].copy(), entries["sty"].copy()])


def test_rejects_non_entries(entries) -> None:
    with pytest.raises(TypeError, match="from_units"):
        Lexicon([STYRENE])


#region Axes
def test_add_axes(lexicon) -> None:
    assert list(lexicon.entry("sty").axes) == ["tacticity"]
    assert dict(lexicon.entry("ethylene").axes) == {}


def test_add_axes_after_build_all_raises(lexicon) -> None:
    lexicon.build_all()
    with pytest.raises(LexiconError, match="built"):
        lexicon.add_axes({"sty": [NamedAxis("other")]})


def test_add_axes_to_unknown_unit_raises(lexicon) -> None:
    with pytest.raises(UnknownUnitError, match="'sty', 'ethylene'"):
        lexicon.add_axes({"nylon": [BackboneTacticity()]})


@pytest.mark.parametrize("name", ["unit", "component"])
def test_reserved_axis_names_raise(lexicon, name) -> None:
    with pytest.raises(LexiconError, match="reserved"):
        lexicon.add_axes({"ethylene": [NamedAxis(name)]})


@pytest.mark.parametrize("name", ["two words", "1st", "class"])
def test_axis_names_must_be_identifiers(lexicon, name) -> None:
    with pytest.raises(LexiconError, match="identifier"):
        lexicon.add_axes({"ethylene": [NamedAxis(name)]})


def test_one_name_means_one_axis_type(lexicon) -> None:
    with pytest.raises(LexiconError, match="several axis types"):
        lexicon.add_axes({"ethylene": [NamedAxis("tacticity")]})


def test_failed_add_axes_changes_nothing(lexicon) -> None:
    with pytest.raises(LexiconError):
        lexicon.add_axes({"sty": [NamedAxis("fine")], "ethylene": [NamedAxis("unit")]})
    assert list(lexicon.entry("sty").axes) == ["tacticity"]


def test_add_axes_rejects_non_axes(lexicon) -> None:
    with pytest.raises(TypeError):
        lexicon.add_axes({"sty": ["tacticity"]})


#region Queries
def test_get_keys(lexicon) -> None:
    assert lexicon.get_keys() == [
        UnitKey("sty", IsomerSpec.of(tacticity=PLUS)),
        UnitKey("sty", IsomerSpec.of(tacticity=MINUS)),
        UnitKey("ethylene"),
    ]
    assert lexicon.get_keys(unit="ethylene") == [UnitKey("ethylene")]
    assert lexicon.get_keys(tacticity="+") == [UnitKey("sty", IsomerSpec.of(tacticity=PLUS))]


def test_get_key(lexicon) -> None:
    assert lexicon.get_key("sty", tacticity="-") == UnitKey("sty", IsomerSpec.of(tacticity=MINUS))
    assert lexicon.get_key("ethylene") == UnitKey("ethylene")


def test_get_templates(lexicon) -> None:
    templates = lexicon.get_templates(unit="sty")
    assert list(templates) == lexicon.get_keys(unit="sty")
    assert all(template is lexicon[key] for key, template in templates.items())


def test_get_templates_across_units_by_axis(lexicon) -> None:
    # only sty has a tacticity axis, so only sty matches
    assert list(lexicon.get_templates(tacticity="+")) == [UnitKey("sty", IsomerSpec.of(tacticity=PLUS))]


def test_get_template(lexicon) -> None:
    template = lexicon.get_template(unit="sty", tacticity="+")
    assert lexicon[UnitKey("sty", IsomerSpec.of(tacticity=PLUS))] is template
    assert lexicon.get_template(tacticity="+") is template  # unit=None, but only one match


def test_get_template_of_unit_without_axes(lexicon) -> None:
    assert lexicon.get_template(unit="ethylene") is lexicon.entry("ethylene").primitive


def test_get_template_ambiguous(lexicon) -> None:
    with pytest.raises(AmbiguousIsomerError, match=r"\{tacticity=\+\}.*\{tacticity=-\}"):
        lexicon.get_template(unit="sty")
    with pytest.raises(AmbiguousIsomerError, match="the unit"):
        lexicon.get_template()


def test_get_template_no_match(lexicon, entries) -> None:
    other = Lexicon.from_units({"sty": entries["sty"]}, axes={"sty": [NamedAxis("other", values=("a",))]})
    with pytest.raises(NoMatchingIsomerError):
        other.get_template(unit="sty", other="z")  # "z" is outside sty's domain


def test_query_typo_raises(lexicon) -> None:
    with pytest.raises(UnknownAxisError, match="tacticity"):
        lexicon.get_templates(tacticty="+")


def test_query_axis_unit_lacks_raises(lexicon) -> None:
    with pytest.raises(UnknownAxisError, match="'ethylene'"):
        lexicon.get_template(unit="ethylene", tacticity="+")


def test_query_unknown_unit_raises(lexicon) -> None:
    with pytest.raises(UnknownUnitError):
        lexicon.get_templates(unit="nylon")


#region Exact keys
def test_getitem_is_strict(lexicon) -> None:
    with pytest.raises(AmbiguousIsomerError):
        lexicon[UnitKey("sty")]  # the tacticity is missing
    with pytest.raises(IsomerValueError):
        lexicon[UnitKey("sty", IsomerSpec.of(tacticity=2))]
    with pytest.raises(UnknownAxisError):
        lexicon[UnitKey("ethylene", IsomerSpec.of(tacticity=PLUS))]


def test_getitem_rejects_non_keys_and_components(lexicon) -> None:
    with pytest.raises(TypeError, match="get_template"):
        lexicon["sty"]
    with pytest.raises(LexiconError, match="Composite"):
        lexicon[UnitKey("ethylene", component=("block1",))]


#region Conventions
def test_custom_conventions(entries) -> None:
    # an AA-BB step-growth pair: every marker bonds to every other, and the AA unit's walk is given explicitly
    conventions = ConnectorConventions(
        compatibility=MarkerPairs({1: [1]}),
        traversal_overrides={"adipoyl": lambda markers: [(0, 1)], "diamine": lambda markers: [(0, 1)]},
    )
    lexicon = Lexicon.from_units(
        {"adipoyl": "[*:1]C(=O)CCCCC(=O)[*:1]", "diamine": "[*:1]NCCCCCCN[*:1]"},
        conventions=conventions,
    )
    lexicon.build_all()

    assert lexicon.conventions == conventions
    assert lexicon.entry("adipoyl").walks == ((0, 1),)
    first, second = lexicon.entry("adipoyl").connectors
    assert first.bondable_with(lexicon.entry("diamine").connectors[0])


def test_entry_with_other_conventions_raises(entries) -> None:
    conventions = ConnectorConventions(compatibility=MarkerPairs({1: [2], 2: [1], 5: [5]}))
    with pytest.raises(ConventionError, match="'sty'"):
        Lexicon.from_units({"sty": entries["sty"]}, conventions=conventions)


def test_asymmetric_rule_over_lexicon_markers_raises() -> None:
    # 1 -> 2 but 2 -> 3: not symmetric over the markers present
    conventions = ConnectorConventions(compatibility=lambda marker: [marker + 1])
    with pytest.raises(ConventionError, match="symmetric"):
        Lexicon.from_units({"sty": STYRENE}, conventions=conventions)
