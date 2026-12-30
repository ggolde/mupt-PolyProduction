"""Tests for the growth models (models of which unit fills each open site of a tree)"""

from collections import Counter

import numpy as np
import pytest

from mupt.polymers.models import (
    GrowthFixed,
    GrowthMarkov,
    GrowthModel,
    GrowthRandom,
    coerce_growth,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


#region Labels and support
def test_fixed_labels_and_support() -> None:
    model = GrowthFixed("A")
    assert model.labels == frozenset({"A"})
    assert model.support("core") == frozenset({"A"})
    assert model.label == "A"


def test_random_lists_zero_weight_labels_but_not_in_support() -> None:
    model = GrowthRandom({"A": 1, "B": 0, "cap": 1})
    assert model.labels == frozenset({"A", "B", "cap"})
    assert model.support("core") == model.support("A") == frozenset({"A", "cap"})


def test_markov_labels_parents_and_support() -> None:
    model = GrowthMarkov({"core": {"A": 1, "B": 0}, "A": {"A": 3, "cap": 1}})
    assert model.labels == frozenset({"A", "B", "cap"})
    assert model.parents == frozenset({"core", "A"})
    assert model.support("core") == frozenset({"A"})
    assert model.support("A") == frozenset({"A", "cap"})


def test_markov_support_of_a_parent_with_no_row_raises() -> None:
    model = GrowthMarkov({"core": {"A": 1}})
    with pytest.raises(ValueError, match=r"no row for the parent 'A'.*rows for \['core'\]"):
        model.support("A")


#region Sampling
def test_fixed_fills_every_site_and_draws_nothing() -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    assert GrowthFixed("A").sample(["core"] * 3, 1, rng) == ["A", "A", "A"]
    assert rng.bit_generator.state == state


@pytest.mark.parametrize("model", [
    GrowthRandom({"A": 1, "cap": 1}),
    GrowthMarkov({"core": {"A": 1}, "A": {"A": 1, "cap": 1}}),
])
def test_stochastic_models_draw_one_uniform_per_site(model) -> None:
    parents = ["core", "A", "A", "A", "core"]
    drawn, reference = np.random.default_rng(7), np.random.default_rng(7)
    model.sample(parents, 2, drawn)
    reference.random(len(parents))
    assert drawn.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize("model", [
    GrowthRandom({"A": 1, "cap": 1}),
    GrowthMarkov({"core": {"A": 1}, "A": {"A": 1, "cap": 1}}),
])
def test_sampling_reproduces_with_a_seed(model) -> None:
    parents = ["core"] + ["A"] * 20
    first = model.sample(parents, 1, np.random.default_rng(42))
    assert model.sample(parents, 1, np.random.default_rng(42)) == first


def test_random_frequencies_match_probabilities(rng) -> None:
    children = GrowthRandom({"A": 9, "cap": 1}).sample(["A"] * 20_000, 3, rng)
    assert children.count("cap") / len(children) == pytest.approx(0.1, abs=0.01)
    assert all(type(label) is str for label in children)


def test_markov_conditions_on_each_sites_parent(rng) -> None:
    model = GrowthMarkov({"core": {"A": 1}, "A": {"A": 1, "B": 3}, "B": {"cap": 1}})
    parents = ["core", "A", "B"] * 10_000
    counts = {parent: Counter() for parent in ("core", "A", "B")}
    for parent, child in zip(parents, model.sample(parents, 1, rng)):
        counts[parent][child] += 1

    assert counts["core"] == Counter({"A": 10_000})
    assert counts["B"] == Counter({"cap": 10_000})
    assert counts["A"]["B"] / 10_000 == pytest.approx(0.75, abs=0.02)


def test_markov_with_one_parent_draws_like_random() -> None:
    weights = {"A": 2, "B": 1, "cap": 1}
    parents = ["A"] * 50
    markov = GrowthMarkov({"A": weights}).sample(parents, 1, np.random.default_rng(3))
    assert markov == GrowthRandom(weights).sample(parents, 1, np.random.default_rng(3))


def test_markov_uniforms_follow_site_order_not_parent_order() -> None:
    # N.B.: each site keeps its own uniform when the parents are interleaved, so the draws match those of the
    # sites taken one parent at a time
    model = GrowthMarkov({"P": {"A": 1, "B": 1}, "Q": {"C": 1, "D": 1}})
    uniforms = np.random.default_rng(5).random(6)
    expected = [
        ("A", "B")[int(u >= 0.5)] if parent == "P" else ("C", "D")[int(u >= 0.5)]
        for parent, u in zip("PQPQQP", uniforms)
    ]
    assert model.sample(list("PQPQQP"), 1, np.random.default_rng(5)) == expected


def test_markov_sample_with_an_unknown_parent_raises(rng) -> None:
    with pytest.raises(ValueError, match="no row for the parent 'cap'"):
        GrowthMarkov({"core": {"A": 1}}).sample(["core", "cap"], 1, rng)


@pytest.mark.parametrize("model", [
    GrowthFixed("A"),
    GrowthRandom({"A": 1}),
    GrowthMarkov({"core": {"A": 1}}),
])
def test_sample_no_sites(model, rng) -> None:
    state = rng.bit_generator.state
    assert model.sample([], 1, rng) == []
    assert rng.bit_generator.state == state


@pytest.mark.parametrize(("parents", "generation", "error", "match"), [
    ("core", 1, TypeError, "parents must be a sequence"),
    ([1], 1, TypeError, "Unit labels must be str"),
    (["core"], 0, ValueError, "at least 1"),
    (["core"], 1.0, TypeError, "generation must be an int"),
    (["core"], True, TypeError, "generation must be an int"),
])
def test_sample_rejects_bad_arguments(parents, generation, error, match, rng) -> None:
    with pytest.raises(error, match=match):
        GrowthFixed("A").sample(parents, generation, rng)


def test_sample_accepts_numpy_ints(rng) -> None:
    assert GrowthFixed("A").sample(["core"], np.int64(2), rng) == ["A"]


class _Broken(GrowthModel):
    def __init__(self, children: list[str], support: frozenset[str] = frozenset({"A"})) -> None:
        self._children = children
        self._drawable = support

    @property
    def labels(self) -> frozenset[str]:
        return frozenset({"A"})

    def _support(self, parent: str) -> frozenset[str]:
        return self._drawable

    def _sample(self, parents, generation, rng) -> list[str]:
        return self._children


@pytest.mark.parametrize(("children", "match"), [
    (["A", "A"], "produced 2 labels, expected 1"),
    (["B"], "drew 'B' on a site of 'core'"),
])
def test_sample_checks_the_children_drawn(children, match, rng) -> None:
    with pytest.raises(RuntimeError, match=match):
        _Broken(children).sample(["core"], 1, rng)


def test_support_checks_its_labels_are_the_models() -> None:
    with pytest.raises(RuntimeError, match=r"can draw \['Z'\] on a site of 'core', which aren't in its labels \['A'\]"):
        _Broken([], support=frozenset({"A", "Z"})).support("core")


def test_support_is_a_frozenset() -> None:
    assert _Broken([], support={"A"}).support("core") == frozenset({"A"})
    assert isinstance(_Broken([], support={"A"}).support("core"), frozenset)


#region Construction
@pytest.mark.parametrize(("make", "error", "match"), [
    (lambda: GrowthFixed(1), TypeError, "Unit labels must be str"),
    (lambda: GrowthRandom(["A"]), TypeError, "probabilities must be a mapping"),
    (lambda: GrowthRandom({"A": -1}), ValueError, "non-negative"),
    (lambda: GrowthRandom({"A": 0}), ValueError, "positive sum"),
    (lambda: GrowthMarkov(["A"]), TypeError, "transitions must be a mapping"),
    (lambda: GrowthMarkov({}), ValueError, "at least one row"),
    (lambda: GrowthMarkov({1: {"A": 1}}), TypeError, "Unit labels must be str"),
    (lambda: GrowthMarkov({"core": {"A": 0}}), ValueError, r"transitions\['core'\] must have a positive sum"),
])
def test_constructors_reject_bad_parameters(make, error, match) -> None:
    with pytest.raises(error, match=match):
        make()


def test_parameters_are_copies() -> None:
    random = GrowthRandom({"A": 3, "cap": 1})
    random.probabilities["A"] = 0
    assert random.probabilities == {"A": 0.75, "cap": 0.25}

    markov = GrowthMarkov({"core": {"A": 1}})
    markov.transitions["core"]["A"] = 0
    assert markov.transitions == {"core": {"A": 1.0}}


#region coerce_growth
def test_coerce_growth() -> None:
    model = GrowthRandom({"A": 1})
    assert coerce_growth(model) is model
    fixed = coerce_growth("A")
    assert isinstance(fixed, GrowthFixed) and fixed.label == "A"
    with pytest.raises(TypeError, match="growth must be a GrowthModel or a unit label"):
        coerce_growth(3)


@pytest.mark.parametrize(("model", "expected"), [
    (GrowthFixed("A"), "GrowthFixed('A')"),
    (GrowthRandom({"A": 3, "cap": 1}), "GrowthRandom({'A': 0.75, 'cap': 0.25})"),
    (GrowthMarkov({"core": {"A": 1}}), "GrowthMarkov({'core': {'A': 1.0}})"),
])
def test_reprs(model, expected) -> None:
    assert repr(model) == expected
