"""Tests for IsomerSpec and UnitKey"""

import pytest

from mupt.polymers.isomers import IsomerSpec, UnitKey


#region IsomerSpec
def test_equality_and_hash_ignore_value_order() -> None:
    a = IsomerSpec.of(tacticity="+", regiochemistry="swapped")
    b = IsomerSpec.of(regiochemistry="swapped", tacticity="+")

    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1

def test_different_values_are_unequal() -> None:
    assert IsomerSpec.of(tacticity="+") != IsomerSpec.of(tacticity="-")
    assert IsomerSpec.of(tacticity="+") != IsomerSpec.of(tacticity="+", regiochemistry="normal")

def test_not_equal_to_a_plain_dict() -> None:
    spec = IsomerSpec.of(tacticity="+")

    assert spec != {"tacticity": "+"}
    assert {"tacticity": "+"} != spec

def test_mapping_interface() -> None:
    spec = IsomerSpec.of(tacticity="+", regiochemistry="swapped")

    assert spec["tacticity"] == "+"
    assert "regiochemistry" in spec
    assert "missing" not in spec
    assert list(spec) == ["regiochemistry", "tacticity"]  # sorted by axis name
    assert len(spec) == 2
    assert dict(spec) == {"tacticity": "+", "regiochemistry": "swapped"}
    with pytest.raises(KeyError):
        spec["missing"]

def test_of_merges_mapping_and_keywords() -> None:
    spec = IsomerSpec.of({"tacticity": "+", "regiochemistry": "normal"}, regiochemistry="swapped")

    assert spec == IsomerSpec.of(tacticity="+", regiochemistry="swapped")

def test_with_replaces_and_adds_values() -> None:
    spec = IsomerSpec.of(tacticity="+")

    assert spec.with_(tacticity="-") == IsomerSpec.of(tacticity="-")
    assert spec.with_(regiochemistry="swapped") == IsomerSpec.of(tacticity="+", regiochemistry="swapped")
    assert spec == IsomerSpec.of(tacticity="+")  # unchanged

@pytest.mark.parametrize(
    "query, expected",
    [
        ({}, True),  # every axis is a wildcard
        ({"tacticity": "+"}, True),
        ({"tacticity": "-"}, False),
        ({"tacticity": "+", "regiochemistry": "swapped"}, True),
        ({"missing": "x"}, False),  # an axis the spec doesn't have can't match
    ],
)
def test_matches(query: dict, expected: bool) -> None:
    spec = IsomerSpec.of(tacticity="+", regiochemistry="swapped")

    assert spec.matches(query) is expected

def test_repr() -> None:
    assert repr(IsomerSpec.of(tacticity="+", regiochemistry="swapped")) == "{regiochemistry=swapped, tacticity=+}"
    assert repr(IsomerSpec()) == "{}"

def test_empty_spec_is_valid() -> None:
    spec = IsomerSpec()

    assert len(spec) == 0
    assert spec == IsomerSpec.of()
    assert spec.matches({})

def test_rejects_unhashable_values() -> None:
    with pytest.raises(TypeError, match="hashable"):
        IsomerSpec.of(tacticity=["+"])

def test_rejects_non_str_axis_names() -> None:
    with pytest.raises(TypeError, match="Axis names must be str"):
        IsomerSpec.of({1: "+"})

def test_rejects_duplicate_axis_names() -> None:
    with pytest.raises(ValueError, match="unique"):
        IsomerSpec((("tacticity", "+"), ("tacticity", "-")))

def test_is_immutable() -> None:
    spec = IsomerSpec.of(tacticity="+")

    with pytest.raises(AttributeError):
        spec._items = ()


#region UnitKey
def test_unit_key_defaults() -> None:
    key = UnitKey("sty")

    assert key.isomer == IsomerSpec()
    assert key.component == ()

def test_equal_keys_hash_the_same() -> None:
    a = UnitKey("sty", IsomerSpec.of(tacticity="+"))
    b = UnitKey("sty", IsomerSpec.of(tacticity="+"))

    assert a == b
    assert hash(a) == hash(b)
    assert a != UnitKey("sty", IsomerSpec.of(tacticity="-"))
    assert a != UnitKey("mma", IsomerSpec.of(tacticity="+"))
    assert a != UnitKey("sty", IsomerSpec.of(tacticity="+"), component=("PS",))

@pytest.mark.parametrize("label", [1, ("PS", "sty"), None, b"sty"])
def test_unit_key_rejects_non_str_labels(label: object) -> None:
    with pytest.raises(TypeError, match="Unit labels must be str"):
        UnitKey(label)

def test_unit_key_rejects_a_dict_isomer() -> None:
    with pytest.raises(TypeError, match="IsomerSpec"):
        UnitKey("sty", {"tacticity": "+"})

@pytest.mark.parametrize("component", [["PS"], ("PS", 1), "PS"])
def test_unit_key_rejects_bad_components(component: object) -> None:
    with pytest.raises(TypeError, match="tuple of str"):
        UnitKey("sty", component=component)
