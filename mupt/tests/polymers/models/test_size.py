"""Tests for the chain-size distributions (ported from the old models' tests)"""

from fractions import Fraction

import numpy as np
import pytest

from mupt.polymers.models import (
    SizeDistribution,
    SizeFlory,
    SizeMonodisperse,
    SizePoisson,
    SizeSchulzZimm,
    SizeUniform,
    coerce_size,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


def dp_stats(sizes: list[int]) -> tuple[float, float]:
    """The number-average size and the dispersity, DPw / DPn"""
    sizes = np.asarray(sizes, dtype=float)
    return sizes.mean(), (sizes**2).sum() / sizes.sum() / sizes.mean()


#region Ported
def test_monodisperse_and_coercion(rng) -> None:
    assert SizeMonodisperse(5).sample(3, rng) == [5, 5, 5]
    assert isinstance(coerce_size(7), SizeMonodisperse)
    with pytest.raises(TypeError):
        coerce_size(None)


def test_uniform_size_is_inclusive(rng) -> None:
    assert set(SizeUniform(2, 4).sample(2000, rng)) == {2, 3, 4}


def test_schulz_zimm_moments(rng) -> None:
    mean, pdi = dp_stats(SizeSchulzZimm(200, 1.5).sample(50_000, rng))
    assert mean == pytest.approx(200, rel=0.02)
    assert pdi == pytest.approx(1.5, rel=0.02)
    with pytest.raises(ValueError):
        SizeSchulzZimm(200, 1.0)


def test_flory_moments(rng) -> None:
    sizes = SizeFlory(50).sample(50_000, rng)
    mean, pdi = dp_stats(sizes)
    assert min(sizes) >= 1
    assert mean == pytest.approx(50, rel=0.03)
    assert pdi == pytest.approx(2 - 1 / 50, rel=0.03)


def test_poisson_moments(rng) -> None:
    sizes = SizePoisson(20).sample(50_000, rng)
    mean, pdi = dp_stats(sizes)
    assert min(sizes) >= 1
    assert mean == pytest.approx(20, rel=0.01)
    assert pdi == pytest.approx(1 + 19 / 20**2, rel=0.005)


def test_poisson_of_one_is_all_ones(rng) -> None:
    assert SizePoisson(1).sample(100, rng) == [1] * 100


def test_poisson_small_mean_includes_one(rng) -> None:
    # N.B.: the shift puts the Poisson's zeros at 1, so a small mean gives mostly 1s and 2s
    counts = np.bincount(SizePoisson(1.5).sample(20_000, rng))
    assert counts[0] == 0
    assert counts[1] / counts.sum() == pytest.approx(np.exp(-0.5), abs=0.01)


def test_poisson_is_one_draw_from_the_stream_per_call(rng) -> None:
    drawn, reference = np.random.default_rng(9), np.random.default_rng(9)
    SizePoisson(12).sample(50, drawn)
    reference.poisson(lam=11.0, size=50)
    assert drawn.bit_generator.state == reference.bit_generator.state


def test_poisson_reproduces_with_a_seed() -> None:
    first = SizePoisson(7.5).sample(20, np.random.default_rng(3))
    assert SizePoisson(7.5).sample(20, np.random.default_rng(3)) == first


ALL_DISTRIBUTIONS = [SizeMonodisperse(5), SizeUniform(2, 9), SizeSchulzZimm(3, 2.0), SizeFlory(10), SizePoisson(4)]


@pytest.mark.parametrize("distribution", ALL_DISTRIBUTIONS, ids=repr)
def test_samples_are_native_ints(distribution, rng) -> None:
    assert all(type(size) is int for size in distribution.sample(100, rng))


#region Seeded equality with the old module
# N.B.: recorded from polymers_old/models/polydispersity.py with np.random.default_rng(2024) and 8 chains; that
# package no longer imports as a whole, so the values are fixed here rather than compared live
OLD_SEEDED_SIZES = [
    (SizeMonodisperse(5), [5, 5, 5, 5, 5, 5, 5, 5]),
    (SizeUniform(2, 9), [3, 7, 2, 3, 4, 4, 9, 8]),
    (SizeSchulzZimm(20, 1.5), [34, 36, 4, 30, 53, 26, 6, 17]),
    (SizeFlory(10), [9, 2, 2, 13, 23, 3, 5, 5]),
]


@pytest.mark.parametrize(("distribution", "expected"), OLD_SEEDED_SIZES, ids=repr)
def test_seeded_sizes_match_the_old_module(distribution, expected) -> None:
    assert distribution.sample(8, np.random.default_rng(2024)) == expected


#region sample
@pytest.mark.parametrize("n_chains", [0, -1])
def test_sample_rejects_too_few_chains(n_chains, rng) -> None:
    with pytest.raises(ValueError, match="n_chains"):
        SizeMonodisperse(5).sample(n_chains, rng)


@pytest.mark.parametrize("n_chains", [True, 2.0, "2"])
def test_sample_rejects_non_int_chains(n_chains, rng) -> None:
    with pytest.raises(TypeError, match="n_chains"):
        SizeMonodisperse(5).sample(n_chains, rng)


def test_sample_accepts_numpy_ints(rng) -> None:
    assert SizeMonodisperse(np.int64(4)).sample(np.int32(2), rng) == [4, 4]


class _Broken(SizeDistribution):
    """A distribution returning whatever it's given, to check sample's output checks"""

    def __init__(self, sizes: np.ndarray) -> None:
        self.sizes = sizes

    def _sample(self, n_chains: int, rng: np.random.Generator) -> np.ndarray:
        return self.sizes

    def __repr__(self) -> str:
        return "_Broken()"


@pytest.mark.parametrize(
    ("sizes", "match"),
    [
        (np.array([1, 2, 3]), "shape"),
        (np.array([1.0, 2.0]), "non-integer"),
        (np.array([1, 0]), "smaller than 1"),
    ],
)
def test_sample_checks_the_sizes_drawn(sizes, match, rng) -> None:
    with pytest.raises(RuntimeError, match=match):
        _Broken(sizes).sample(2, rng)


#region Parameters
@pytest.mark.parametrize(
    ("make", "error", "name"),
    [
        (lambda: SizeMonodisperse(0), ValueError, "DPn"),
        (lambda: SizeMonodisperse(2.5), TypeError, "DPn"),
        (lambda: SizeMonodisperse(True), TypeError, "DPn"),
        (lambda: SizeUniform(0, 4), ValueError, "min_dp"),
        (lambda: SizeUniform(5, 4), ValueError, "max_dp"),
        (lambda: SizeUniform(2.0, 4), TypeError, "min_dp"),
        (lambda: SizeUniform(2, 4.0), TypeError, "max_dp"),
        (lambda: SizeSchulzZimm(0.5, 1.5), ValueError, "DPn"),
        (lambda: SizeSchulzZimm(float("nan"), 1.5), ValueError, "DPn"),
        (lambda: SizeSchulzZimm("20", 1.5), TypeError, "DPn"),
        (lambda: SizeSchulzZimm(20, 1.0), ValueError, "PDI"),
        (lambda: SizeSchulzZimm(20, float("inf")), ValueError, "PDI"),
        (lambda: SizeSchulzZimm(20, True), TypeError, "PDI"),
        (lambda: SizeFlory(0.5), ValueError, "DPn"),
        (lambda: SizeFlory(float("inf")), ValueError, "DPn"),
        (lambda: SizeFlory(None), TypeError, "DPn"),
        (lambda: SizePoisson(0.5), ValueError, "DPn"),
        (lambda: SizePoisson(float("nan")), ValueError, "DPn"),
        (lambda: SizePoisson(True), TypeError, "DPn"),
    ],
)
def test_constructors_reject_bad_parameters_by_name(make, error, name) -> None:
    with pytest.raises(error, match=name):
        make()


def test_any_real_number_is_accepted() -> None:
    # N.B.: e.g. a Fraction, which numpy's isfinite can't take
    assert SizeSchulzZimm(Fraction(41, 2), Fraction(3, 2)).sample(3, np.random.default_rng(0))
    assert (SizeFlory(Fraction(21, 2)).DPn, SizeSchulzZimm(20, Fraction(3, 2)).PDI) == (10.5, 1.5)


def test_parameters_are_read_only_properties() -> None:
    distribution = SizeSchulzZimm(20, 1.5)
    assert (distribution.DPn, distribution.PDI) == (20, 1.5)
    with pytest.raises(AttributeError):
        distribution.DPn = 30


@pytest.mark.parametrize(
    ("distribution", "expected"),
    [
        (SizeMonodisperse(np.int64(5)), "SizeMonodisperse(DPn=5)"),
        (SizeUniform(2, 9), "SizeUniform(min_dp=2, max_dp=9)"),
        (SizeSchulzZimm(np.int64(20), 1.5), "SizeSchulzZimm(DPn=20, PDI=1.5)"),
        (SizeFlory(10.5), "SizeFlory(DPn=10.5)"),
        (SizePoisson(np.int64(4)), "SizePoisson(DPn=4)"),
    ],
)
def test_reprs(distribution, expected) -> None:
    assert repr(distribution) == expected


def test_coerce_size() -> None:
    flory = SizeFlory(10)
    assert coerce_size(flory) is flory
    assert coerce_size(np.int64(3)).DPn == 3
    with pytest.raises(TypeError, match="SizeDistribution or an int"):
        coerce_size(True)
    with pytest.raises(TypeError):
        coerce_size(3.0)
