"""Tests for the sequence models (ported from the old models' tests)"""

from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from mupt.polymers.models import (
    SequenceAlternating,
    SequenceBlock,
    SequenceExplicit,
    SequenceHomopolymer,
    SequenceMayoLewis,
    SequenceModel,
    SequenceRandom,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


#region Ported
def test_random_copolymer_composition(rng) -> None:
    seq = SequenceRandom({"A": 3, "B": 1}).sample(20_000, rng)
    assert seq.count("A") / len(seq) == pytest.approx(0.75, abs=0.02)
    assert all(type(label) is str for label in seq)


def test_terminal_model_ideal_reduces_to_random() -> None:
    model = SequenceMayoLewis({"A": 1, "B": 3})
    np.testing.assert_allclose(model.transition, [[0.25, 0.75], [0.25, 0.75]])
    np.testing.assert_allclose(model.stationary, [0.25, 0.75])


def test_terminal_model_stationary_and_sampling(rng) -> None:
    model = SequenceMayoLewis({"A": 1, "B": 1}, reactivity={("A", "B"): 0.5, ("B", "A"): 2.0})
    np.testing.assert_allclose(model.transition.sum(axis=1), 1.0)
    np.testing.assert_allclose(model.stationary @ model.transition, model.stationary)

    seq = model.sample(50_000, rng)
    assert seq.count("A") / len(seq) == pytest.approx(model.stationary[0], abs=0.02)


@pytest.mark.parametrize("reactivity", [{("A", "B"): 0.0}, {("A", "C"): 1.0}, {("A", "A"): 2.0}])
def test_terminal_model_rejects_bad_reactivity(reactivity) -> None:
    with pytest.raises(ValueError):
        SequenceMayoLewis({"A": 1, "B": 1}, reactivity=reactivity)


def test_alternating_block_explicit(rng) -> None:
    assert SequenceAlternating(["A", "B"]).sample(5, rng) == ["A", "B", "A", "B", "A"]
    assert SequenceBlock([("A", 1), ("B", 2)]).sample(10, rng) == ["A"] * 3 + ["B"] * 7
    assert SequenceExplicit(["A", "B"]).sample(2, rng) == ["A", "B"]
    with pytest.raises(ValueError):
        SequenceExplicit(["A", "B"]).sample(3, rng)


#region Labels never emitted
def test_random_lists_zero_ratio_labels_but_never_emits_them(rng) -> None:
    model = SequenceRandom({"A": 1, "B": 0})
    assert model.labels == {"A", "B"}
    assert set(model.sample(1000, rng)) == {"A"}


def test_random_zero_ratio_first_never_emitted(rng) -> None:
    # N.B.: a uniform of exactly 0 must not land on a leading zero-probability state
    model = SequenceRandom({"B": 0, "A": 1})
    assert model._chain.walk([0.0, 0.5]) == ["A", "A"]
    assert set(model.sample(1000, rng)) == {"A"}


def test_mayo_lewis_unfed_unit(rng) -> None:
    model = SequenceMayoLewis({"A": 1, "B": 1, "C": 0}, reactivity={("A", "B"): 0.5})
    assert model.labels == {"A", "B", "C"}
    assert model.stationary[model.order.index("C")] == 0
    assert "C" not in model.sample(5000, rng)


#region Draw counts
MARKOV_MODELS = [
    SequenceRandom({"A": 3, "B": 1}),
    SequenceMayoLewis({"A": 1, "B": 1}, reactivity={("A", "B"): 0.5}),
    SequenceAlternating(["A", "B"]),
    SequenceAlternating(["A", "B", "C"], random_start=True),
]
DETERMINISTIC_MODELS = [
    SequenceHomopolymer("A"),
    SequenceBlock([("A", 1), ("B", 1)]),
    SequenceExplicit(["A", "B", "A", "B", "A", "B", "A"]),
]


def next_uniform_after(model: SequenceModel, n_units: int, seed: int = 7) -> float:
    """The uniform the stream gives after a model samples n_units"""
    rng = np.random.default_rng(seed)
    model.sample(n_units, rng)
    return rng.random()


def next_uniform_after_drawing(n_uniforms: int, seed: int = 7) -> float:
    """The uniform the stream gives after n_uniforms are drawn"""
    rng = np.random.default_rng(seed)
    rng.random(n_uniforms)
    return rng.random()


@pytest.mark.parametrize("model", MARKOV_MODELS, ids=repr)
def test_markov_models_draw_one_uniform_per_unit(model) -> None:
    assert next_uniform_after(model, 7) == next_uniform_after_drawing(7)


@pytest.mark.parametrize("model", DETERMINISTIC_MODELS, ids=repr)
def test_deterministic_models_draw_nothing(model) -> None:
    assert next_uniform_after(model, 7) == next_uniform_after_drawing(0)


#region SequenceAlternating
def test_alternating_cycle_may_repeat_a_label(rng) -> None:
    assert SequenceAlternating(["A", "B", "B"]).sample(7, rng) == ["A", "B", "B", "A", "B", "B", "A"]


def test_alternating_random_start_starts_at_each_position_equally(rng) -> None:
    model = SequenceAlternating(["A", "B", "C"], random_start=True)
    starts = Counter(tuple(model.sample(3, rng)) for _ in range(6000))
    assert set(starts) == {("A", "B", "C"), ("B", "C", "A"), ("C", "A", "B")}
    for count in starts.values():
        assert count / 6000 == pytest.approx(1 / 3, abs=0.03)


def test_alternating_random_start_with_a_repeated_label(rng) -> None:
    model = SequenceAlternating(["A", "B", "B"], random_start=True)
    starts = Counter(model.sample(1, rng)[0] for _ in range(6000))
    assert starts["B"] / 6000 == pytest.approx(2 / 3, abs=0.03)


#region SequenceBlock
def test_block_lengths_sum_to_the_chain(rng) -> None:
    for n_units in range(3, 30):
        seq = SequenceBlock([("A", 1), ("B", 2), ("A", 1)]).sample(n_units, rng)
        assert len(seq) == n_units


def test_block_chain_too_short_raises(rng) -> None:
    with pytest.raises(ValueError, match="too short"):
        SequenceBlock([("A", 1), ("B", 1), ("C", 1)]).sample(2, rng)


#region sample
@pytest.mark.parametrize("model", [*MARKOV_MODELS, SequenceHomopolymer("A")], ids=repr)
def test_sample_zero_units(model, rng) -> None:
    assert model.sample(0, rng) == []


@pytest.mark.parametrize(("n_units", "error"), [(-1, ValueError), (True, TypeError), (2.0, TypeError)])
def test_sample_rejects_bad_n_units(n_units, error, rng) -> None:
    with pytest.raises(error, match="n_units"):
        SequenceHomopolymer("A").sample(n_units, rng)


def test_sample_accepts_numpy_ints(rng) -> None:
    assert SequenceHomopolymer("A").sample(np.int64(2), rng) == ["A", "A"]


class _Broken(SequenceModel):
    """A model returning whatever it's given, to check sample's output checks"""

    def __init__(self, sequence: list[str]) -> None:
        self.sequence = sequence

    @property
    def labels(self) -> frozenset[str]:
        return frozenset({"A"})

    def _sample(self, n_units: int, rng: np.random.Generator) -> list[str]:
        return self.sequence

    def __repr__(self) -> str:
        return "_Broken()"


@pytest.mark.parametrize(("sequence", "match"), [(["A"], "produced 1 labels"), (["A", "Z"], "wasn't given")])
def test_sample_checks_the_sequence_drawn(sequence, match, rng) -> None:
    with pytest.raises(RuntimeError, match=match):
        _Broken(sequence).sample(2, rng)


#region Parameters
@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda: SequenceHomopolymer(1), TypeError, "str"),
        (lambda: SequenceRandom({"A": -1, "B": 2}), ValueError, "non-negative"),
        (lambda: SequenceRandom({"A": 0, "B": 0}), ValueError, "positive sum"),
        (lambda: SequenceRandom({}), ValueError, "positive sum"),
        (lambda: SequenceRandom({"A": True}), TypeError, "ratios"),
        (lambda: SequenceRandom({"A": float("nan")}), ValueError, "finite"),
        (lambda: SequenceRandom({1: 1.0}), TypeError, "str"),
        (lambda: SequenceRandom([("A", 1.0)]), TypeError, "mapping"),
        (lambda: SequenceMayoLewis({"A": 1, "B": 1}, {"A": 1.0}), TypeError, "pairs"),
        (lambda: SequenceMayoLewis({"A": 1, "B": 1}, {("A", "B"): -1.0}), ValueError, "SequenceAlternating"),
        (lambda: SequenceMayoLewis({"A": 1, "B": 1}, {("A", "B"): float("inf")}), ValueError, "finite"),
        (lambda: SequenceMayoLewis({"A": 0, "B": 0}), ValueError, "feed"),
        (lambda: SequenceAlternating(["A"]), ValueError, "at least 2"),
        (lambda: SequenceAlternating("AB"), TypeError, "sequence"),
        (lambda: SequenceAlternating(["A", "B"], random_start=1), TypeError, "random_start"),
        (lambda: SequenceBlock([]), ValueError, "empty"),
        (lambda: SequenceBlock([("A", 0), ("B", 1)]), ValueError, "positive"),
        (lambda: SequenceBlock([("A", 1, 2)]), TypeError, "pair"),
        (lambda: SequenceExplicit([]), ValueError, "empty"),
        (lambda: SequenceExplicit(["A", 2]), TypeError, "str"),
    ],
)
def test_constructors_reject_bad_parameters(make, error, match) -> None:
    with pytest.raises(error, match=match):
        make()


def test_any_real_number_is_accepted() -> None:
    # N.B.: e.g. a Fraction, which numpy's isfinite can't take
    assert SequenceRandom({"A": Fraction(3, 4), "B": Fraction(1, 4)}).probabilities == {"A": 0.75, "B": 0.25}
    model = SequenceMayoLewis({"A": Fraction(1), "B": 3}, reactivity={("A", "B"): Fraction(1, 2)})
    assert model.reactivity == {("A", "B"): 0.5}
    assert SequenceBlock([("A", Fraction(1, 4)), ("B", Fraction(3, 4))]).blocks == (("A", 0.25), ("B", 0.75))


def test_explicit_length_mismatch_names_monodisperse(rng) -> None:
    with pytest.raises(ValueError, match=r"SizeMonodisperse\(2\)"):
        SequenceExplicit(["A", "B"]).sample(3, rng)


def test_parameters_are_read_only() -> None:
    model = SequenceMayoLewis({"A": 1, "B": 3}, reactivity={("A", "B"): 0.5})
    assert model.feed == {"A": 0.25, "B": 0.75}
    assert model.reactivity == {("A", "B"): 0.5}
    assert model.order == ("A", "B")
    model.feed["A"] = 1.0  # a copy
    assert model.feed["A"] == 0.25
    with pytest.raises(ValueError):
        model.transition[0, 0] = 1.0
    with pytest.raises(AttributeError):
        model.feed = {}


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (SequenceHomopolymer("A"), "SequenceHomopolymer('A')"),
        (SequenceRandom({"A": 3, "B": 1}), "SequenceRandom({'A': 0.75, 'B': 0.25})"),
        (
            SequenceMayoLewis({"S": 1, "M": 1}, {("S", "M"): 0.52}),
            "SequenceMayoLewis(feed={'S': 0.5, 'M': 0.5}, reactivity={('S', 'M'): 0.52})",
        ),
        (SequenceAlternating(["A", "B"]), "SequenceAlternating(['A', 'B'], random_start=False)"),
        (SequenceBlock([("A", 1), ("B", 3)]), "SequenceBlock([('A', 0.25), ('B', 0.75)])"),
        (SequenceExplicit(["A", "B"]), "SequenceExplicit(['A', 'B'])"),
    ],
)
def test_reprs(model, expected) -> None:
    assert repr(model) == expected
