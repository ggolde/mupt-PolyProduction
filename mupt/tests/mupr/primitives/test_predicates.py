"""Unit tests for pre-compiled predicates on Primitives"""

import pytest

from dataclasses import dataclass

from mupt.mupr.primitives.primitive import Primitive
from mupt.mupr.primitives import predicates
from mupt.mupr.primitives.composite import CompositePrimitive
from mupt.mupr.primitives.primitives_legacy import PrimitiveLegacy
from mupt.mupr.primitives.roles import PrimitiveRole


@dataclass
class PrimitivePredicateExample:
    """Encapsulation for predicate tests with expected answers"""

    primitive: Primitive
    foo_expected: bool
    ...


PRIM_EXAMPLES: list[PrimitivePredicateExample] = []  # TODO: populate


@pytest.mark.parametrize("prim_example", PRIM_EXAMPLES)
def test_predicate_foo(prim_example: PrimitivePredicateExample) -> None:
    """Test that predicate <foo> evaluates as expected on several example Primitives"""
    assert predicates.is_simple(prim_example.primitive) is prim_example.foo_expected


# Role predicates


@pytest.mark.parametrize("role", list(PrimitiveRole))
def test_has_role_matches_only_its_role(role: PrimitiveRole) -> None:
    """A role predicate is True for a Primitive with that role, and False for every other role"""
    has_role = predicates.has_role_factory(role)
    prim = CompositePrimitive()
    for other in PrimitiveRole:
        prim.role = other
        assert has_role(prim) is (other is role)


def test_has_role_matches_an_alias() -> None:
    """An alias (UNIT for RESIDUE) gives the same predicate as its canonical role"""
    prim = CompositePrimitive()
    prim.role = PrimitiveRole.UNIT
    assert predicates.has_role_factory(PrimitiveRole.RESIDUE)(prim)
    assert predicates.has_role_factory(PrimitiveRole.UNIT)(prim)


def test_has_role_reads_a_legacy_primitive_s_enum_role() -> None:
    """PrimitiveLegacy stores its role as a PrimitiveRole rather than its str value; both are read"""
    legacy = PrimitiveLegacy(role=PrimitiveRole.COMPONENT)
    assert predicates.has_role_factory(PrimitiveRole.COMPONENT)(legacy)
    assert not predicates.has_role_factory(PrimitiveRole.SEGMENT)(legacy)


def test_has_role_names_its_role_in_its_docstring() -> None:
    assert "COMPONENT" in predicates.has_role_factory(PrimitiveRole.COMPONENT).__doc__
