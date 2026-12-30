"""Tests for connector conventions: compatibility rules, traversal rules, and their application to units"""

import pytest

from rdkit import Chem

from mupt.chemistry.rdkit.sanitization import sanitized_mol
from mupt.chemistry.smiles import DEFAULT_SMILES_READ_PARAMS
from mupt.interfaces.rdkit import primitive_from_rdkit

from mupt.polymers.conventions import (
    DEFAULT_CONNECTOR_CONVENTIONS,
    WILDCARD,
    ConnectorConventions,
    EntryExit,
    MarkerPairs,
    OddToEven,
    PairedMarkers,
    connector_marker,
    free_connectors,
    is_wildcard,
)
from mupt.polymers.exceptions import ConnectorError, ConventionError


def imported_unit(smiles: str, label: str = "unit"):
    """A unit imported straight from SMILES, with no compatibility applied (empty anchor markers)"""
    mol = sanitized_mol(Chem.MolFromSmiles(smiles, DEFAULT_SMILES_READ_PARAMS), add_Hs=True)
    return primitive_from_rdkit(mol, label=label)


@pytest.fixture(scope="module")
def raw_styrene():
    return imported_unit("[*:1]CC(c1ccccc1)[*:2]", label="sty")


#region Compatibility rules
@pytest.mark.parametrize(
    "marker, partners",
    [(1, {2}), (2, {1}), (3, {4}), (6, {5})],
)
def test_paired_markers_partners(marker, partners) -> None:
    assert PairedMarkers().partners(marker) == partners


@pytest.mark.parametrize(
    "marker, error",
    [(0, ConnectorError), (-1, ConnectorError), (True, TypeError), ("1", TypeError), (1.0, TypeError)],
)
def test_paired_markers_rejects_invalid_markers(marker, error) -> None:
    with pytest.raises(error):
        PairedMarkers().partners(marker)


def test_marker_pairs_partners() -> None:
    rule = MarkerPairs({1: [2], 2: [1], 5: [5]})
    assert rule.partners(1) == {2}
    assert rule.partners(5) == {5}  # a self-compatible marker is allowed


def test_marker_pairs_rejects_asymmetric_table() -> None:
    with pytest.raises(ConventionError):
        MarkerPairs({1: [2], 2: [3]})


def test_marker_pairs_rejects_unknown_marker() -> None:
    with pytest.raises(ConventionError, match="1, 2"):
        MarkerPairs({1: [2], 2: [1]}).partners(3)


def test_marker_pairs_equality() -> None:
    assert MarkerPairs({1: [2], 2: [1]}) == MarkerPairs({2: (1,), 1: {2}})
    assert hash(MarkerPairs({1: [2], 2: [1]})) == hash(MarkerPairs({2: (1,), 1: {2}}))
    assert MarkerPairs({1: [2], 2: [1]}) != MarkerPairs({1: [1]})


#region Traversal rules
@pytest.mark.parametrize(
    "markers, walks",
    [
        ((1, 2), ((0, 1),)),
        ((1, 2, 3, 4), ((0, 1), (2, 3))),  # a ladder unit: two strands
        ((2, 1), ((1, 0),)),  # written backwards
        ((1, 2, 2), ((0, 1), (0, 2))),  # AB2: one walk per branch
        ((1, 1), ()),  # AA: needs an override
    ],
)
def test_odd_to_even(markers, walks) -> None:
    assert OddToEven().walks(markers) == walks


@pytest.mark.parametrize(
    "markers, walks",
    [
        ((1, 3, 5), ((0, 1), (0, 2))),  # one entry, two exits with different markers
        ((4, 2, 6), ((0, 1), (2, 1))),  # two entries, one exit
        ((1, 3, 7), ((0, 1),)),  # 7 is in neither set: a side connector
        ((2, 3), ()),  # no entry
    ],
)
def test_entry_exit(markers, walks) -> None:
    assert EntryExit(entries={1, 4, 6}, exits={2, 3, 5}).walks(markers) == walks


def test_entry_exit_is_a_value() -> None:
    rule = EntryExit(entries=[1, 4], exits=(2, 3))
    assert rule == EntryExit(entries={4, 1}, exits={3, 2})
    assert hash(rule) == hash(EntryExit(entries={4, 1}, exits={3, 2}))
    assert rule.entries == frozenset({1, 4})
    assert repr(rule) == "EntryExit(entries=[1, 4], exits=[2, 3])"
    assert ConnectorConventions(traversal=rule).traversal is rule


@pytest.mark.parametrize(("entries", "exits", "error", "match"), [
    ({1, 2}, {2, 3}, ConventionError, r"\[2\] are both entries and exits"),
    ({0}, {2}, ConnectorError, ">= 1"),
    ({1.0}, {2}, TypeError, "must be ints"),
    (1, {2}, TypeError, "collection of markers"),
    ("13", {2}, TypeError, "collection of markers"),
])
def test_entry_exit_rejects_bad_markers(entries, exits, error, match) -> None:
    with pytest.raises(error, match=match):
        EntryExit(entries=entries, exits=exits)


#region ConnectorConventions
def test_default_conventions() -> None:
    assert ConnectorConventions() == DEFAULT_CONNECTOR_CONVENTIONS
    assert hash(ConnectorConventions()) == hash(DEFAULT_CONNECTOR_CONVENTIONS)
    assert DEFAULT_CONNECTOR_CONVENTIONS.compatibility == PairedMarkers()
    assert DEFAULT_CONNECTOR_CONVENTIONS.traversal == OddToEven()


def test_plain_functions_are_wrapped() -> None:
    def same_marker(marker):
        return [marker]

    def first_to_last(markers):
        return [(0, len(markers) - 1)]

    conventions = ConnectorConventions(
        compatibility=same_marker,
        traversal=first_to_last,
        traversal_overrides={"aa": first_to_last},
    )
    assert conventions.partners(3) == {3}
    assert conventions.traversal.walks((1, 1, 1)) == ((0, 2),)
    assert conventions.traversal_overrides["aa"].walks((1, 1)) == ((0, 1),)
    assert "same_marker" in repr(conventions)
    assert conventions == ConnectorConventions(compatibility=same_marker, traversal=first_to_last, traversal_overrides={"aa": first_to_last})


def test_rejects_non_rules() -> None:
    with pytest.raises(TypeError):
        ConnectorConventions(compatibility=3)
    with pytest.raises(TypeError):
        ConnectorConventions(traversal="odd")
    with pytest.raises(TypeError):
        ConnectorConventions(traversal_overrides={1: OddToEven()})


def test_markers(raw_styrene) -> None:
    assert DEFAULT_CONNECTOR_CONVENTIONS.markers(raw_styrene) == (1, 2)


def test_a_connector_without_a_marker_is_a_wildcard(raw_styrene) -> None:
    unit = raw_styrene.copy()
    free_connectors(unit)[0].linker.markers = set()
    assert DEFAULT_CONNECTOR_CONVENTIONS.markers(unit) == (WILDCARD, 2)
    assert DEFAULT_CONNECTOR_CONVENTIONS.walks("sty", unit) == ()

    applied = DEFAULT_CONNECTOR_CONVENTIONS.apply_compatibility(unit)
    assert [connector.anchor.markers for connector in free_connectors(applied)] == [set(), {1}]


def test_connector_marker_and_is_wildcard(raw_styrene) -> None:
    connectors = free_connectors(raw_styrene.copy())
    connectors[0].linker.markers = set()
    assert (connector_marker(connectors[0]), connector_marker(connectors[1])) == (WILDCARD, 2)
    assert (is_wildcard(connectors[0]), is_wildcard(connectors[1])) == (True, False)

    connectors[1].linker.markers = {1, 2}
    with pytest.raises(ConnectorError, match="at most one linker marker"):
        connector_marker(connectors[1])


def test_markers_reject_several_markers(raw_styrene) -> None:
    unit = raw_styrene.copy()
    free_connectors(unit)[0].linker.markers = {1, 3}
    with pytest.raises(ConnectorError, match="'sty'"):
        DEFAULT_CONNECTOR_CONVENTIONS.markers(unit)


def test_markers_reject_invalid_marker(raw_styrene) -> None:
    unit = raw_styrene.copy()
    free_connectors(unit)[0].linker.markers = {"head"}
    with pytest.raises(ConnectorError):
        DEFAULT_CONNECTOR_CONVENTIONS.markers(unit)


def test_apply_compatibility_sets_anchors_on_a_copy(raw_styrene) -> None:
    unit = DEFAULT_CONNECTOR_CONVENTIONS.apply_compatibility(raw_styrene)
    assert unit is not raw_styrene

    # the copy's anchors are set; linkers and the original are untouched
    assert [conn.anchor.markers for conn in free_connectors(unit)] == [{2}, {1}]
    assert [conn.linker.markers for conn in free_connectors(unit)] == [{1}, {2}]
    assert [conn.anchor.markers for conn in free_connectors(raw_styrene)] == [set(), set()]
    assert [conn.linker.markers for conn in free_connectors(raw_styrene)] == [{1}, {2}]


def test_apply_compatibility_is_idempotent(raw_styrene) -> None:
    unit = DEFAULT_CONNECTOR_CONVENTIONS.apply_compatibility(raw_styrene)
    assert DEFAULT_CONNECTOR_CONVENTIONS.apply_compatibility(unit) is unit


def test_apply_compatibility_makes_units_bondable(raw_styrene) -> None:
    unit = DEFAULT_CONNECTOR_CONVENTIONS.apply_compatibility(raw_styrene)
    first, second = free_connectors(unit)
    assert first.bondable_with(second)
    assert not first.bondable_with(free_connectors(unit.copy())[0])


def test_apply_compatibility_rejects_asymmetric_rule(raw_styrene) -> None:
    conventions = ConnectorConventions(compatibility=lambda marker: [2])  # 1 -> 2, but 2 -> 2
    with pytest.raises(ConventionError, match="symmetric"):
        conventions.apply_compatibility(raw_styrene)


def test_apply_compatibility_rejects_invalid_partners(raw_styrene) -> None:
    conventions = ConnectorConventions(compatibility=lambda marker: [0])
    with pytest.raises(ConventionError):
        conventions.apply_compatibility(raw_styrene)


def test_walks(raw_styrene) -> None:
    assert DEFAULT_CONNECTOR_CONVENTIONS.walks("sty", raw_styrene) == ((0, 1),)


def test_walks_use_override() -> None:
    adipoyl = imported_unit("[*:1]C(=O)CCCCC(=O)[*:1]", label="aa")
    conventions = ConnectorConventions(traversal_overrides={"aa": lambda markers: [(0, 1)]})
    assert DEFAULT_CONNECTOR_CONVENTIONS.walks("aa", adipoyl) == ()
    assert conventions.walks("aa", adipoyl) == ((0, 1),)
    assert conventions.walks("other", adipoyl) == ()  # the override is for "aa" only


@pytest.mark.parametrize(
    "walks, match",
    [
        ([(0, 2)], "range"),
        ([(1, 1)], "differ"),
        ([(0,)], "pairs"),
        ([(0, True)], "pairs"),
    ],
)
def test_walks_rejects_invalid_walks(raw_styrene, walks, match) -> None:
    conventions = ConnectorConventions(traversal=lambda markers: walks)
    with pytest.raises(ConventionError, match=match):
        conventions.walks("sty", raw_styrene)
