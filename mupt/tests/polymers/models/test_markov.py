"""Tests for the shared Markov chains: construction, analysis, and sampling from pre-drawn uniforms"""

import pickle
from collections import Counter

import numpy as np
import pytest

from mupt.polymers.models import START, MarkovChain, currents, stationary_distribution


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


def two_state(p_aa: float, p_ba: float) -> MarkovChain[str]:
    """A chain over "a" and "b": P(a | a) = p_aa, P(a | b) = p_ba"""
    return MarkovChain.from_mapping({"a": {"a": p_aa, "b": 1 - p_aa}, "b": {"a": p_ba, "b": 1 - p_ba}})


#region Stationary distribution
def test_two_state_stationary_matches_closed_form() -> None:
    chain = two_state(0.9, 0.3)
    p_a = 0.3 / (1 - 0.9 + 0.3)
    np.testing.assert_allclose(chain.stationary, [p_a, 1 - p_a])
    np.testing.assert_allclose(chain.stationary @ chain.transition, chain.stationary)


def test_mayo_lewis_stationary() -> None:
    # styrene-MMA terminal model, as SequenceMayoLewis builds it: P(i -> j) ∝ f_j / r_ij
    feed, reactivity = {"S": 0.5, "M": 0.5}, {("S", "M"): 0.52, ("M", "S"): 0.46}
    weights = {i: {j: feed[j] / reactivity.get((i, j), 1.0) for j in feed} for i in feed}
    chain = MarkovChain.from_mapping(weights, normalize=True)

    transition = np.array([[0.5 / 1, 0.5 / 0.52], [0.5 / 0.46, 0.5 / 1]])
    transition /= transition.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(chain.transition, transition)
    # pi_S = P(M -> S) / (P(S -> M) + P(M -> S))
    p_s = transition[1, 0] / (transition[0, 1] + transition[1, 0])
    np.testing.assert_allclose(chain.stationary, [p_s, 1 - p_s])


def test_unreachable_state_has_zero_stationary_probability() -> None:
    # "c" is never entered (an unfed monomer)
    chain = MarkovChain.from_mapping({"a": {"a": 0.5, "b": 0.5}, "b": {"a": 0.5, "b": 0.5}, "c": {"a": 1.0}})
    np.testing.assert_allclose(chain.stationary, [0.5, 0.5, 0.0])


def test_reducible_chain_has_no_unique_stationary() -> None:
    chain = two_state(1.0, 0.0)  # never leaves its first state
    with pytest.raises(ValueError, match="isn't unique"):
        chain.stationary
    with pytest.raises(ValueError, match="isn't unique"):
        stationary_distribution(np.eye(3))


@pytest.mark.parametrize("eps", [1e-6, 1e-10, 1e-15])
def test_slowly_mixing_chain_has_its_unique_stationary(eps) -> None:
    # nearly decomposable, but irreducible: the second eigenvalue (1 - 3 eps) is within any fixed tolerance of 1
    chain = MarkovChain.from_mapping({"a": {"a": 1 - eps, "b": eps}, "b": {"a": 2 * eps, "b": 1 - 2 * eps}})
    np.testing.assert_allclose(chain.stationary, [2 / 3, 1 / 3], rtol=1e-12)


def test_periodic_chain_stationary() -> None:
    chain = MarkovChain.from_mapping({"a": {"b": 1.0}, "b": {"c": 1.0}, "c": {"a": 1.0}})
    np.testing.assert_allclose(chain.stationary, [1 / 3, 1 / 3, 1 / 3])


def test_stationary_of_a_dense_chain() -> None:
    transition = np.random.default_rng(0).random((6, 6))
    transition /= transition.sum(axis=1, keepdims=True)
    stationary = stationary_distribution(transition)
    np.testing.assert_allclose(stationary @ transition, stationary, atol=1e-14)
    assert stationary.sum() == pytest.approx(1.0)


def test_transient_states_feeding_one_closed_class_get_zero() -> None:
    # "t" leaks into the closed class {a, b} and is never re-entered
    chain = MarkovChain.from_mapping({"t": {"t": 0.5, "a": 0.5}, "a": {"b": 1.0}, "b": {"a": 0.5, "b": 0.5}})
    np.testing.assert_allclose(chain.stationary, [0.0, 1 / 3, 2 / 3])


def test_two_closed_classes_have_no_unique_stationary() -> None:
    chain = MarkovChain.from_mapping({"t": {"a": 0.5, "b": 0.5}, "a": {"a": 1.0}, "b": {"b": 1.0}})
    with pytest.raises(ValueError, match="2 closed classes"):
        chain.stationary


def test_reducible_chain_walks_with_an_initial() -> None:
    chain = MarkovChain.from_mapping({"a": {"a": 1.0}, "b": {"b": 1.0}}, {"a": 0.5, "b": 0.5})
    assert chain.walk([0.7, 0.1, 0.9]) == ["b", "b", "b"]


#region Construction
def test_from_mapping_fills_missing_entries_and_keeps_order() -> None:
    chain = MarkovChain.from_mapping({"b": {"b": 1.0}, "a": {"b": 1.0}}, states=["a", "b"])
    assert chain.states == ("a", "b")
    np.testing.assert_array_equal(chain.transition, [[0.0, 1.0], [0.0, 1.0]])


def test_from_mapping_default_order_is_order_of_appearance() -> None:
    chain = MarkovChain.from_mapping({"b": {"c": 1.0}, "c": {"a": 1.0}, "a": {"b": 1.0}})
    assert chain.states == ("b", "c", "a")


def test_rows_must_sum_to_one_unless_normalized() -> None:
    weights = {"a": {"a": 2.0, "b": 6.0}, "b": {"a": 1.0}}
    with pytest.raises(ValueError, match="normalize=True"):
        MarkovChain.from_mapping(weights)
    np.testing.assert_allclose(MarkovChain.from_mapping(weights, normalize=True).transition, [[0.25, 0.75], [1, 0]])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(transitions={"a": {"a": 1.0}, "b": {"a": 1.0}}, states=["a"]), "isn't a state"),
        (dict(transitions={"a": {"b": 1.0}}), "no transitions"),
        (dict(transitions={"a": {"a": -0.5, "b": 1.5}, "b": {"b": 1.0}}), "non-negative"),
        (dict(transitions={"a": {"a": 1.0}}, initial={"a": 0.5}), "sum to 1"),
        (dict(transitions={"a": {"a": 0.0}}, normalize=True), "all-zero"),
        (dict(transitions={START: {START: 1.0}}), "reserved"),
    ],
)
def test_from_mapping_rejects(kwargs, match) -> None:
    with pytest.raises((ValueError, KeyError), match=match):
        MarkovChain.from_mapping(**kwargs)


def test_constructor_checks_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        MarkovChain(("a", "b"), np.eye(3))
    with pytest.raises(ValueError, match="distinct"):
        MarkovChain(("a", "a"), np.eye(2))


def test_chain_is_frozen_with_read_only_arrays() -> None:
    chain = two_state(0.9, 0.3)
    with pytest.raises(AttributeError):
        chain.states = ("x", "y")
    with pytest.raises(ValueError):
        chain.transition[0, 0] = 0.0
    with pytest.raises(ValueError):
        chain.power(3)[0, 0] = 0.0


def test_constructor_copies_its_arrays() -> None:
    matrix = np.eye(2)
    chain = MarkovChain(("a", "b"), matrix, np.array([0.5, 0.5]))
    matrix[0, 0] = 0.0
    assert chain.transition[0, 0] == 1.0


def test_independent_rows_are_identical() -> None:
    chain = MarkovChain.independent({"A": 3, "B": 1}, normalize=True)
    np.testing.assert_allclose(chain.transition, [[0.75, 0.25], [0.75, 0.25]])
    np.testing.assert_allclose(chain.start(), [0.75, 0.25])
    # the previous state doesn't matter: the same uniform gives the same state after either
    assert chain.walk([0.1, 0.8, 0.8]) == ["A", "B", "B"]
    assert chain.walk([0.9, 0.8]) == ["B", "B"]


def test_start_sentinel() -> None:
    assert repr(START) == "START"
    assert pickle.loads(pickle.dumps(START)) is START


#region Analysis
def test_power_and_probability() -> None:
    chain = two_state(0.9, 0.3)
    np.testing.assert_allclose(chain.power(3), np.linalg.matrix_power(chain.transition, 3))
    assert chain.power(3) is chain.power(3)  # cached
    assert chain.probability("a", "b", steps=2) == pytest.approx(0.9 * 0.1 + 0.1 * 0.7)
    with pytest.raises(KeyError):
        chain.probability("a", "z")
    with pytest.raises(ValueError, match="steps"):
        chain.power(0)


def test_start_is_initial_or_stationary() -> None:
    np.testing.assert_allclose(two_state(0.9, 0.3).start(), two_state(0.9, 0.3).stationary)
    chain = MarkovChain.from_mapping({"a": {"a": 0.9, "b": 0.1}, "b": {"a": 0.3, "b": 0.7}}, {"b": 1.0})
    np.testing.assert_allclose(chain.start(), [0.0, 1.0])


#region Walks
def test_walk_is_inverse_cdf() -> None:
    # rows: a -> [0.9, 1.0], b -> [0.3, 1.0]; start (stationary) -> [0.75, 1.0]
    chain = two_state(0.9, 0.3)
    assert chain.walk([0.74, 0.89, 0.91, 0.29, 0.31]) == ["a", "a", "b", "a", "a"]
    assert chain.walk([0.76]) == ["b"]  # N.B.: not 0.75, which round-off may put a hair either side of
    assert chain.walk([]) == []


def test_walk_never_draws_a_zero_probability_state() -> None:
    chain = MarkovChain.from_mapping({"a": {"b": 1.0}, "b": {"a": 1.0}, "c": {"a": 1.0}}, {"a": 1.0})
    assert chain.walk([0.0, 0.0, 0.999999, 0.5]) == ["a", "b", "a", "b"]


def test_walk_restarts_draw_from_start() -> None:
    chain = MarkovChain.from_mapping({"a": {"a": 1.0}, "b": {"b": 1.0}}, {"a": 0.5, "b": 0.5})
    restarts = [False, False, True, False]
    assert chain.walk([0.1, 0.9, 0.9, 0.1], restarts=restarts) == ["a", "a", "b", "b"]


def test_walk_lead_advances_the_first_position_only() -> None:
    chain = MarkovChain.from_mapping({"a": {"b": 1.0}, "b": {"a": 1.0}}, {"a": 1.0})
    assert chain.walk([0.5, 0.5]) == ["a", "b"]
    assert chain.walk([0.5, 0.5], lead=1) == ["b", "a"]
    assert chain.walk([0.5, 0.5], lead=2) == ["a", "b"]
    # restarts draw from start() itself, not advanced
    assert chain.walk([0.5, 0.5, 0.5], lead=1, restarts=[False, False, True]) == ["b", "a", "a"]
    assert chain.walk([], lead=3) == []


def test_walk_lead_matches_the_advanced_distribution(rng) -> None:
    chain = two_state(0.9, 0.3)
    advanced = MarkovChain(chain.states, chain.transition, np.array([1.0, 0.0]) @ chain.power(4))
    started = MarkovChain(chain.states, chain.transition, np.array([1.0, 0.0]))
    uniforms = rng.random(50)
    assert started.walk(uniforms, lead=4) == advanced.walk(uniforms)


def test_walk_steps_follow_the_matrix_power() -> None:
    chain = two_state(0.9, 0.3)
    uniforms = np.random.default_rng(0).random(200)
    steps = [1] + [2] * 199
    two_step = MarkovChain(chain.states, chain.power(2), chain.start())
    assert chain.walk(uniforms, steps=steps) == two_step.walk(uniforms)


@pytest.mark.parametrize(
    "uniforms, kwargs, match",
    [
        ([0.5, 1.0], {}, r"\[0, 1\)"),
        ([0.5, -0.1], {}, r"\[0, 1\)"),
        ([[0.5]], {}, "1-dimensional"),
        ([0.5, 0.5], dict(restarts=[False]), "restarts"),
        ([0.5, 0.5], dict(steps=[1, 0]), "steps"),
        ([0.5, 0.5], dict(steps=[1, 1.5]), "steps"),
        ([0.5, 0.5], dict(lead=-1), "lead"),
        ([0.5, 0.5], dict(lead=1.0), "lead"),
    ],
)
def test_walk_rejects(uniforms, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        two_state(0.9, 0.3).walk(uniforms, **kwargs)


def test_walk_frequencies_approach_the_chain(rng) -> None:
    chain = two_state(0.9, 0.3)
    walk = chain.walk(rng.random(100_000))

    assert walk.count("a") / len(walk) == pytest.approx(chain.stationary[0], abs=0.01)
    pairs = Counter(zip(walk, walk[1:]))
    after_a = pairs[("a", "a")] + pairs[("a", "b")]
    assert pairs[("a", "a")] / after_a == pytest.approx(0.9, abs=0.01)


#region Second order
def diad_chain(p_mm: float, p_mr: float, p_first: float) -> MarkovChain:
    """A second-order chain over +1/-1: the next is the same as the current with p_mm after a match, else p_mr"""
    def row(current, p_same):
        return {current: p_same, -current: 1 - p_same}
    return MarkovChain.second_order(
        transitions={(a, b): row(b, p_mm if a == b else p_mr) for a in (1, -1) for b in (1, -1)},
        initial={1: 0.5, -1: 0.5},
        first={s: row(s, p_first) for s in (1, -1)},
    )


def test_second_order_states_and_one_uniform_per_position() -> None:
    chain = diad_chain(0.9, 0.3, 0.75)
    assert chain.states[:2] == ((START, 1), (START, -1))
    assert len(chain.walk(np.zeros(7))) == 7


def test_second_order_walk_by_hand() -> None:
    chain = diad_chain(0.9, 0.3, 0.75)
    # start +1 (u < 0.5); first: same (0.7 < 0.75); after a match, same (0.85 < 0.9), then flip (0.95);
    # after a mismatch, same only below 0.3: 0.5 flips
    assert currents(chain.walk([0.2, 0.7, 0.85, 0.95, 0.5])) == [1, 1, 1, -1, 1]


def test_second_order_stationary_gives_the_diad_fraction() -> None:
    chain = diad_chain(0.9, 0.3, 0.75)
    meso = sum(p for (previous, current), p in zip(chain.states, chain.stationary) if previous == current)
    assert meso == pytest.approx(0.3 / (1 - 0.9 + 0.3))
    assert all(p == 0 for (previous, _), p in zip(chain.states, chain.stationary) if previous is START)


def test_second_order_restart_forgets_the_previous_state() -> None:
    chain = diad_chain(1.0, 1.0, 1.0)  # always the same within a run
    restarts = [False, False, True, False]
    assert currents(chain.walk([0.1, 0.5, 0.9, 0.5], restarts=restarts)) == [1, 1, -1, -1]


def test_second_order_needs_every_reachable_pair() -> None:
    with pytest.raises(ValueError, match="no row"):
        MarkovChain.second_order(
            transitions={("a", "a"): {"a": 1.0}},
            initial={"a": 1.0},
            first={"a": {"b": 1.0}},  # reaches ("a", "b"), which has no row
        )
    with pytest.raises(ValueError, match="no row in first"):
        MarkovChain.second_order(transitions={("a", "a"): {"a": 1.0}}, initial={"a": 1.0}, first={})
