"""Tests for the regiochemistry models"""

from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from mupt.polymers.exceptions import IsomerValueError
from mupt.polymers.isomers import UNSWAPPED, MarkerSwap
from mupt.polymers.lexicon import Lexicon, UnitEntry
from mupt.polymers.models import MarkovChain
from mupt.polymers.models.isomerism import (
    Atactic,
    IsomerismModel,
    RegioMarkov,
    RegioModel,
    RegioRandom,
    axes_by_unit,
    draw_isomers,
    gaps_between,
)

SWAPPED = "swapped"
FLIP = {SWAPPED: (1, 2)}
STICKY_TABLE = {UNSWAPPED: {UNSWAPPED: 0.7, SWAPPED: 0.3}, SWAPPED: {UNSWAPPED: 0.4, SWAPPED: 0.6}}
UNITS = {"sty": "[*:1]CC(c1ccccc1)[*:2]", "ethylene": "[*:1]CC[*:2]"}


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture(scope="module")
def entries() -> dict[str, UnitEntry]:
    """Bare entries, embedded once for the module"""
    return {label: UnitEntry.from_smiles(label, smiles) for label, smiles in UNITS.items()}


def draw(model: IsomerismModel, gaps: int | list[int], rng: np.random.Generator) -> list[str]:
    """Sample a model for styrene units; an int n means n adjacent units"""
    gaps = [0] * gaps if isinstance(gaps, int) else gaps
    return model.sample(["sty"] * len(gaps), gaps, rng)


def transitions(variants: list[str]) -> dict[str, dict[str, float]]:
    """Empirical P(next | current) between consecutive variants"""
    counts = Counter(zip(variants, variants[1:]))
    totals = Counter(variants[:-1])
    return {(current, following): count / totals[current] for (current, following), count in counts.items()}


#region Interface
ALL_MODELS = [
    RegioRandom(FLIP, {UNSWAPPED: 0.8, SWAPPED: 0.2}),
    RegioRandom({"a": (1, 2), "b": (3, 4)}, {UNSWAPPED: 1, "a": 1, "b": 1}),
    RegioMarkov(FLIP, STICKY_TABLE),
    RegioMarkov(FLIP, STICKY_TABLE, across_gaps="carry"),
    RegioMarkov(FLIP, STICKY_TABLE, initial={SWAPPED: 1}),
]


@pytest.mark.parametrize("model", ALL_MODELS, ids=repr)
def test_axis(model) -> None:
    assert model.axis == MarkerSwap(dict(model.axis.swaps))
    assert model.axis_type is MarkerSwap
    assert model.variants == model.axis.variants


@pytest.mark.parametrize("model", ALL_MODELS, ids=repr)
def test_models_emit_variant_names(model, rng) -> None:
    variants = draw(model, [0, 0, 3, 0, 1, 0] * 50, rng)
    assert len(variants) == 300
    assert all(type(variant) is str for variant in variants)
    assert set(variants) <= model.values


@pytest.mark.parametrize("model", ALL_MODELS, ids=repr)
def test_one_uniform_per_unit_whatever_the_gaps(model) -> None:
    for gaps in ([0, 0, 0, 0], [0, 4, 1, 7], [5, 4, 1, 7]):
        used, reference = np.random.default_rng(3), np.random.default_rng(3)
        draw(model, gaps, used)
        reference.random(len(gaps))
        assert used.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize("model", ALL_MODELS, ids=repr)
def test_labels_dont_change_draws(model) -> None:
    as_sty = model.sample(["sty"] * 4, [0, 1, 0, 0], np.random.default_rng(7))
    as_other = model.sample(["pim", "sty", "pim", "sty"], [0, 1, 0, 0], np.random.default_rng(7))
    assert as_sty == as_other


def test_handles_empty(rng) -> None:
    assert draw(RegioRandom(FLIP, {UNSWAPPED: 1}), 0, rng) == []
    assert draw(RegioMarkov(FLIP, STICKY_TABLE), 0, rng) == []


def test_applies_to(entries) -> None:
    sty = entries["sty"]
    assert RegioRandom(FLIP, {UNSWAPPED: 1}).applies_to(sty)
    assert not RegioRandom({SWAPPED: {(1, 2), (3, 4)}}, {UNSWAPPED: 1}).applies_to(sty)  # no markers 3 and 4
    assert not RegioRandom(FLIP, {UNSWAPPED: 1}, units=["ethylene"]).applies_to(sty)


def test_unswapped_constant() -> None:
    assert RegioModel.UNSWAPPED == RegioRandom.UNSWAPPED == RegioMarkov.UNSWAPPED == UNSWAPPED == "unswapped"


#region RegioRandom
@pytest.mark.parametrize(
    "swaps, prob",
    [
        (FLIP, {UNSWAPPED: 0.9, SWAPPED: 0.1}),
        ({"a": (1, 2), "b": (3, 4)}, {UNSWAPPED: 0.5, "a": 0.3, "b": 0.2}),
    ],
)
def test_random_frequencies(swaps, prob, rng) -> None:
    variants = draw(RegioRandom(swaps, prob), 20_000, rng)
    for variant, probability in prob.items():
        assert variants.count(variant) / len(variants) == pytest.approx(probability, abs=0.015)


def test_random_never_swapping(rng) -> None:
    model = RegioRandom(FLIP, {UNSWAPPED: 1})
    assert model.values == {UNSWAPPED}
    assert model.prob == {UNSWAPPED: 1.0, SWAPPED: 0.0}
    assert set(draw(model, 1000, rng)) == {UNSWAPPED}


def test_any_real_number_is_accepted() -> None:
    # N.B.: e.g. a Fraction, which numpy's isfinite can't take
    assert RegioRandom(FLIP, {UNSWAPPED: Fraction(9, 10), SWAPPED: Fraction(1, 10)}).prob == pytest.approx(
        {UNSWAPPED: 0.9, SWAPPED: 0.1}
    )
    table = {
        current: {following: Fraction(p).limit_denominator() for following, p in row.items()}
        for current, row in STICKY_TABLE.items()
    }
    assert RegioMarkov(FLIP, table, initial={SWAPPED: Fraction(1)}).initial == {UNSWAPPED: 0.0, SWAPPED: 1.0}


def test_random_weights_are_normalized() -> None:
    weights = RegioRandom(FLIP, {UNSWAPPED: 9, SWAPPED: 1})
    probabilities = RegioRandom(FLIP, {UNSWAPPED: 0.9, SWAPPED: 0.1})
    assert weights.prob == pytest.approx({UNSWAPPED: 0.9, SWAPPED: 0.1})
    assert draw(weights, 500, np.random.default_rng(5)) == draw(probabilities, 500, np.random.default_rng(5))


@pytest.mark.parametrize(
    "prob, error, match",
    [
        ({UNSWAPPED: 1, "flipped": 1}, IsomerValueError, "allowed: \\['unswapped', 'swapped'\\]"),
        ({UNSWAPPED: 1, SWAPPED: -0.1}, ValueError, "non-negative"),
        ({UNSWAPPED: 0, SWAPPED: 0}, ValueError, "positive sum"),
        ({}, ValueError, "positive sum"),
        ({UNSWAPPED: True}, TypeError, "numbers"),
        ({UNSWAPPED: float("nan")}, ValueError, "finite"),
        ([(UNSWAPPED, 1)], TypeError, "mapping"),
    ],
)
def test_random_rejects(prob, error, match) -> None:
    with pytest.raises(error, match=match):
        RegioRandom(FLIP, prob)


#region RegioMarkov
def test_markov_conditional_transitions(rng) -> None:
    variants = draw(RegioMarkov(FLIP, STICKY_TABLE), 40_000, rng)
    empirical = transitions(variants)
    for current, row in STICKY_TABLE.items():
        for following, probability in row.items():
            assert empirical[(current, following)] == pytest.approx(probability, abs=0.015)


def test_markov_first_variant_follows_stationary(rng) -> None:
    model = RegioMarkov(FLIP, STICKY_TABLE)
    assert model.stationary == pytest.approx({UNSWAPPED: 4 / 7, SWAPPED: 3 / 7})
    assert model.initial is None
    firsts = [draw(model, 1, rng)[0] for _ in range(5000)]
    assert firsts.count(UNSWAPPED) / len(firsts) == pytest.approx(4 / 7, abs=0.02)


def test_markov_first_variant_follows_initial(rng) -> None:
    model = RegioMarkov(FLIP, STICKY_TABLE, initial={SWAPPED: 2})
    assert model.initial == {UNSWAPPED: 0.0, SWAPPED: 1.0}
    assert {draw(model, 1, rng)[0] for _ in range(200)} == {SWAPPED}


def test_chain_and_mapping_give_identical_draws() -> None:
    chain = MarkovChain.from_mapping(STICKY_TABLE, states=(UNSWAPPED, SWAPPED))
    from_chain, from_mapping = RegioMarkov(FLIP, chain), RegioMarkov(FLIP, STICKY_TABLE)
    assert from_chain.transition is chain
    gaps = [0, 0, 2, 0, 0, 1, 0] * 50
    assert draw(from_chain, gaps, np.random.default_rng(9)) == draw(from_mapping, gaps, np.random.default_rng(9))


def test_chain_states_in_any_order() -> None:
    chain = MarkovChain.from_mapping(STICKY_TABLE, states=(SWAPPED, UNSWAPPED))
    assert RegioMarkov(FLIP, chain).stationary == pytest.approx({UNSWAPPED: 4 / 7, SWAPPED: 3 / 7})


def test_chain_whose_states_arent_the_variants_raises() -> None:
    chain = MarkovChain.independent({UNSWAPPED: 0.5, "flipped": 0.5})
    with pytest.raises(IsomerValueError, match="exactly the variants"):
        RegioMarkov(FLIP, chain)


def test_chain_with_initial_raises() -> None:
    chain = MarkovChain.from_mapping(STICKY_TABLE)
    with pytest.raises(ValueError, match="its own initial"):
        RegioMarkov(FLIP, chain, initial={UNSWAPPED: 1})


def test_reset_decorrelates_isolated_units(rng) -> None:
    # a chain that never changes variant: only a reset can change it
    stuck = {UNSWAPPED: {UNSWAPPED: 1}, SWAPPED: {SWAPPED: 1}}
    model = RegioMarkov(FLIP, stuck, initial={UNSWAPPED: 1, SWAPPED: 1})
    variants = draw(model, [0] + [1] * 20_000, rng)
    same = [a == b for a, b in zip(variants, variants[1:])]
    assert sum(same) / len(same) == pytest.approx(0.5, abs=0.02)


def test_carry_keeps_a_sticky_variant_across_gaps(rng) -> None:
    stuck = {UNSWAPPED: {UNSWAPPED: 1}, SWAPPED: {SWAPPED: 1}}
    model = RegioMarkov(FLIP, stuck, initial={UNSWAPPED: 1, SWAPPED: 1}, across_gaps="carry")
    for _ in range(50):
        assert len(set(draw(model, [0] + [3] * 20, rng))) == 1


def test_markov_weights_are_normalized() -> None:
    weights = {UNSWAPPED: {UNSWAPPED: 7, SWAPPED: 3}, SWAPPED: {UNSWAPPED: 2, SWAPPED: 3}}
    from_weights, from_table = RegioMarkov(FLIP, weights), RegioMarkov(FLIP, STICKY_TABLE)
    gaps = [0, 0, 2, 0, 0, 1, 0] * 50
    assert draw(from_weights, gaps, np.random.default_rng(9)) == draw(from_table, gaps, np.random.default_rng(9))


def test_reducible_table_needs_initial() -> None:
    stuck = {UNSWAPPED: {UNSWAPPED: 1}, SWAPPED: {SWAPPED: 1}}
    with pytest.raises(ValueError, match="pass initial"):
        RegioMarkov(FLIP, stuck)
    assert RegioMarkov(FLIP, stuck, initial={UNSWAPPED: 1}).values == {UNSWAPPED}


def test_stationary_of_a_chain_without_a_unique_one() -> None:
    # N.B.: the model is fine (it starts from initial), but its chain has no unique stationary distribution
    stuck = {UNSWAPPED: {UNSWAPPED: 1}, SWAPPED: {SWAPPED: 1}}
    model = RegioMarkov(FLIP, stuck, initial={UNSWAPPED: 1, SWAPPED: 1})
    with pytest.raises(ValueError, match="starts from its initial distribution instead"):
        model.stationary


def test_markov_values_are_the_reachable_variants() -> None:
    assert RegioMarkov(FLIP, STICKY_TABLE).values == {UNSWAPPED, SWAPPED}
    absorbing = {UNSWAPPED: {UNSWAPPED: 1}, SWAPPED: {UNSWAPPED: 1}}
    assert RegioMarkov(FLIP, absorbing).values == {UNSWAPPED}  # stationary: all unswapped
    assert RegioMarkov(FLIP, absorbing, initial={SWAPPED: 1}).values == {UNSWAPPED, SWAPPED}


@pytest.mark.parametrize(
    "transition, initial, error, match",
    [
        ({UNSWAPPED: {"flipped": 1}, SWAPPED: {SWAPPED: 1}}, None, IsomerValueError, "allowed"),
        ({"flipped": {UNSWAPPED: 1}, **{v: {v: 1} for v in (UNSWAPPED, SWAPPED)}}, None, IsomerValueError, "allowed"),
        ({UNSWAPPED: {UNSWAPPED: 1}}, None, ValueError, "no transitions"),
        ({UNSWAPPED: {UNSWAPPED: 1}, SWAPPED: {SWAPPED: 0}}, {UNSWAPPED: 1}, ValueError, "all-zero"),
        ({UNSWAPPED: {UNSWAPPED: -1}, SWAPPED: {SWAPPED: 1}}, None, ValueError, "non-negative"),
        (STICKY_TABLE, {"flipped": 1}, IsomerValueError, "allowed"),
        (STICKY_TABLE, {UNSWAPPED: 0}, ValueError, "all-zero"),
        ([STICKY_TABLE], None, TypeError, "MarkovChain or a mapping"),
    ],
)
def test_markov_rejects(transition, initial, error, match) -> None:
    with pytest.raises(error, match=match):
        RegioMarkov(FLIP, transition, initial)


def test_markov_rejects_bad_across_gaps() -> None:
    with pytest.raises(ValueError, match="across_gaps"):
        RegioMarkov(FLIP, STICKY_TABLE, across_gaps="keep")


#region Independence
def test_regio_draws_dont_depend_on_tacticity(entries) -> None:
    chain = ["ethylene", "sty", "sty", "ethylene", "ethylene", "sty", "ethylene", "sty", "sty", "sty"] * 20
    regio = RegioMarkov(FLIP, STICKY_TABLE, units=["sty"])

    def regio_draws(models) -> list[str]:
        lexicon = Lexicon.from_units(entries)
        lexicon.add_axes(axes_by_unit(models, lexicon))
        keys = draw_isomers(chain, models, lexicon, np.random.default_rng(11))
        return [key.isomer["regiochemistry"] for key in keys if key.label == "sty"]

    alone, with_tacticity = regio_draws([regio]), regio_draws([regio, Atactic()])
    assert alone == with_tacticity

    # the ethylene units are the regio model's gaps
    mask = [label == "sty" for label in chain]
    labels = [label for label in chain if label == "sty"]
    assert alone == regio.sample(labels, gaps_between(mask), np.random.default_rng(11))


#region reprs
def test_reprs() -> None:
    assert repr(RegioRandom(FLIP, {UNSWAPPED: 9, SWAPPED: 1}, units=["sty"])) == (
        "RegioRandom(swaps={'swapped': [(1, 2)]}, prob={'unswapped': 0.9, 'swapped': 0.1}, units=['sty'])"
    )
    assert repr(RegioMarkov(FLIP, STICKY_TABLE)) == (
        "RegioMarkov(swaps={'swapped': [(1, 2)]}, "
        "transition={'unswapped': {'unswapped': 0.7, 'swapped': 0.3}, 'swapped': {'unswapped': 0.4, 'swapped': 0.6}}, "
        "across_gaps='reset')"
    )
    assert repr(RegioMarkov(FLIP, STICKY_TABLE, initial={SWAPPED: 1}, across_gaps="carry")) == (
        "RegioMarkov(swaps={'swapped': [(1, 2)]}, "
        "transition={'unswapped': {'unswapped': 0.7, 'swapped': 0.3}, 'swapped': {'unswapped': 0.4, 'swapped': 0.6}}, "
        "initial={'unswapped': 0.0, 'swapped': 1.0}, across_gaps='carry')"
    )
