"""
Sequences: models of the order of repeat units along a chain

The stochastic models are Markov chains (see models.markov) over unit labels, or over positions in a cycle, built once
per model. Random numbers: each of them draws exactly one uniform per unit (rng.random(n_units)), whatever its
parameters; the deterministic models (SequenceHomopolymer, SequenceBlock, SequenceExplicit) draw none.

Every model reports the labels it was given (see SequenceModel.labels), including any it can never emit, so a
generator can check them all against the lexicon.

Sources:
    - terminal (Mayo-Lewis) copolymerization model: Mayo & Lewis, J. Am. Chem. Soc. 1944, 66, 1594
      doi:10.1021/ja01237a052
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Final

import numpy as np

from .._common import UnitLabel
from .markov import MarkovChain

type ReactivityPair = tuple[UnitLabel, UnitLabel]

_NO_PREFERENCE: Final = 1.0  # the reactivity ratio of a pair not given, and of every (i, i) pair


#region SequenceModel
class SequenceModel(ABC):
    """
    Draws the sequence of unit labels along a chain

    Subclasses implement labels and _sample; sample checks its arguments and the sequence drawn
    """

    @property
    @abstractmethod
    def labels(self) -> frozenset[UnitLabel]:
        """Every label the model was given, including any it can never emit (e.g. one with a ratio of 0)"""
        ...

    def sample(self, n_units: int, rng: np.random.Generator) -> list[UnitLabel]:
        """
        Draw the labels of a chain's units, in chain order

        Parameters
        ----------
        n_units : int
            The number of units in the chain; at least 0
        rng : np.random.Generator
            The random stream; stochastic models draw one uniform per unit, deterministic ones none

        Returns
        -------
        sequence : list[UnitLabel]
            One label per unit, each in `labels`
        """
        _check_n_units(n_units)
        n_units = int(n_units)
        sequence = list(self._sample(n_units, rng))
        self._check_sequence(sequence, n_units)

        return sequence

    @abstractmethod
    def _sample(self, n_units: int, rng: np.random.Generator) -> list[UnitLabel]:
        """Draw the labels, given a checked n_units (see sample)"""
        ...

    #region SequenceModel validation
    def _check_sequence(self, sequence: list[UnitLabel], n_units: int) -> None:
        """Check _sample returned one known label per unit; anything else is a bug in the model"""
        if len(sequence) != n_units:
            raise RuntimeError(f"{self!r} produced {len(sequence)} labels, expected {n_units}")
        unknown = set(sequence) - self.labels
        if unknown:
            raise RuntimeError(f"{self!r} produced labels it wasn't given: {sorted(unknown, key=repr)}")


#region Stochastic
class SequenceRandom(SequenceModel):
    """
    Each unit drawn independently, in proportion to the given ratios (Bernoullian statistics)

    Parameters
    ----------
    ratios : Mapping[UnitLabel, float]
        Each unit's relative amount; non-negative with a positive sum, normalized, so {"A": 3, "B": 1} and
        {"A": 0.75, "B": 0.25} are the same. A unit with a ratio of 0 is never drawn, but is still in `labels`
    """

    def __init__(self, ratios: Mapping[UnitLabel, float]) -> None:
        _check_weights("ratios", ratios)
        self._chain = MarkovChain.independent(dict(ratios), normalize=True)

    @property
    def labels(self) -> frozenset[UnitLabel]:
        return frozenset(self._chain.states)

    @property
    def probabilities(self) -> dict[UnitLabel, float]:
        """Each unit's probability: the ratios, normalized (a copy)"""
        return dict(zip(self._chain.states, self._chain.start().tolist()))

    def _sample(self, n_units: int, rng: np.random.Generator) -> list[UnitLabel]:
        return self._chain.walk(rng.random(n_units))  # one uniform per unit

    def __repr__(self) -> str:
        return f"SequenceRandom({self.probabilities})"


class SequenceMayoLewis(SequenceModel):
    """
    Terminal (Mayo-Lewis) copolymerization model, generalized to any number of units

    In the terminal model, the rate at which a chain adds its next unit depends only on the unit at its growing end.
    The sequence is then a Markov chain: unit i is followed by unit j with a probability set by the feed and the
    reactivity ratios. The first unit is drawn from the chain's stationary distribution, as if the chain were cut
    from the middle of a very long one

    Parameters
    ----------
    feed : Mapping[UnitLabel, float]
        Each unit's relative amount in the monomer feed; non-negative with a positive sum, normalized. An unfed unit
        (a feed of 0) is never drawn, but is still in `labels`
    reactivity : Mapping[(UnitLabel, UnitLabel), float], optional
        Reactivity RATIOS (not rate constants), keyed by ordered pair:

            r_ij = k_ii / k_ij

        how much faster a chain ending in i adds another i than it adds a j. r_ij > 1 favors runs of i; r_ij < 1
        favors i -> j steps. Missing pairs default to 1 (no preference), and r_ii is 1 by definition.

        The usual binary ratios map as r_1 = r_12 and r_2 = r_21, e.g. styrene-MMA:

            SequenceMayoLewis(feed={"S": 1, "M": 1}, reactivity={("S", "M"): 0.52, ("M", "S"): 0.46})

    Notes
    -----
    The feed is fixed ("instantaneous"): every chain is drawn as if formed at the same moment, as at low conversion.
    Composition drift, as monomers are used up at different rates, isn't modelled
    """

    def __init__(
        self,
        feed: Mapping[UnitLabel, float],
        reactivity: Mapping[ReactivityPair, float] | None = None,
    ) -> None:
        _check_weights("feed", feed)
        reactivity = {} if (reactivity is None) else reactivity
        _check_reactivity(reactivity, feed)
        self._reactivity = {(label_i, label_j): float(r_ij) for (label_i, label_j), r_ij in reactivity.items()}

        ## 1) transition weights, row i for a chain ending in unit i
        # N.B.: a chain ending in i adds j at rate k_ij [M_j]. Writing k_ij = k_ii / r_ij and [M_j] in proportion to
        # f_j, that rate is k_ii f_j / r_ij. k_ii is the same for every j in row i, so it cancels when the row is
        # normalized: P(i -> j) = (f_j / r_ij) / sum_k (f_k / r_ik). Only ratios appear, which is why the model takes
        # reactivity ratios (what's measured and tabulated) and never needs absolute rate constants
        labels = tuple(feed)
        transitions = {
            label_i: {label_j: feed[label_j] / self._ratio(label_i, label_j) for label_j in labels}
            for label_i in labels
        }

        ## 2) the chain, started from its stationary distribution (no initial)
        # N.B.: every r_ij is positive, so each fed unit is reachable from every unit, and the stationary distribution
        # is unique (an unfed unit just gets 0)
        self._chain = MarkovChain.from_mapping(transitions, states=labels, normalize=True)
        total = sum(feed.values())
        self._feed = {label: float(feed[label]) / total for label in labels}

    @property
    def labels(self) -> frozenset[UnitLabel]:
        return frozenset(self._chain.states)

    @property
    def order(self) -> tuple[UnitLabel, ...]:
        """The units in feed order, which indexes transition and stationary"""
        return self._chain.states

    @property
    def feed(self) -> dict[UnitLabel, float]:
        """Each unit's share of the feed, normalized (a copy)"""
        return dict(self._feed)

    @property
    def reactivity(self) -> dict[ReactivityPair, float]:
        """The reactivity ratios given (a copy); any other pair is 1"""
        return dict(self._reactivity)

    @property
    def transition(self) -> np.ndarray:
        """transition[i, j] = P(next is order[j] | current is order[i]), read-only"""
        return self._chain.transition

    @property
    def stationary(self) -> np.ndarray:
        """The copolymer's composition: the chain's stationary distribution, indexed by order, read-only"""
        return self._chain.stationary

    def _ratio(self, label_i: UnitLabel, label_j: UnitLabel) -> float:
        """The reactivity ratio r_ij, defaulting to 1"""
        return self._reactivity.get((label_i, label_j), _NO_PREFERENCE)

    def _sample(self, n_units: int, rng: np.random.Generator) -> list[UnitLabel]:
        return self._chain.walk(rng.random(n_units))  # one uniform per unit

    def __repr__(self) -> str:
        return f"SequenceMayoLewis(feed={self._feed}, reactivity={self._reactivity})"


class SequenceAlternating(SequenceModel):
    """
    The given labels repeated cyclically, from the cycle's start or from a random point in it

    Sampled as a chain over positions in the cycle, not labels, so a cycle may repeat a label (["A", "B", "B"])

    Parameters
    ----------
    labels : Sequence[UnitLabel]
        One cycle, at least 2 labels long
    random_start : bool, default False
        Start each chain at a random position in the cycle, each equally likely, rather than at its first
    """

    def __init__(self, labels: Sequence[UnitLabel], random_start: bool = False) -> None:
        _check_labels("labels", labels)
        _check_cycle(labels)
        _check_bool("random_start", random_start)
        self._cycle = tuple(labels)
        self._random_start = random_start

        positions = tuple(range(len(self._cycle)))
        self._chain = MarkovChain.from_mapping(
            {position: {(position + 1) % len(positions): 1.0} for position in positions},
            {position: 1.0 for position in positions} if random_start else {0: 1.0},
            states=positions,
            normalize=True,
        )

    @property
    def labels(self) -> frozenset[UnitLabel]:
        return frozenset(self._cycle)

    @property
    def cycle(self) -> tuple[UnitLabel, ...]:
        """The labels repeated, in order"""
        return self._cycle

    @property
    def random_start(self) -> bool:
        """Whether each chain starts at a random position in the cycle"""
        return self._random_start

    def _sample(self, n_units: int, rng: np.random.Generator) -> list[UnitLabel]:
        # N.B.: one uniform per unit even though only the first matters, so every Markov-based model draws alike
        return [self._cycle[position] for position in self._chain.walk(rng.random(n_units))]

    def __repr__(self) -> str:
        return f"SequenceAlternating({list(self._cycle)}, random_start={self._random_start})"


#region Deterministic
class SequenceHomopolymer(SequenceModel):
    """
    Every unit is the same

    Parameters
    ----------
    label : UnitLabel
        The unit
    """

    def __init__(self, label: UnitLabel) -> None:
        _check_label(label)
        self._label = label

    @property
    def labels(self) -> frozenset[UnitLabel]:
        return frozenset((self._label,))

    @property
    def label(self) -> UnitLabel:
        """The unit"""
        return self._label

    def _sample(self, n_units: int, rng: np.random.Generator) -> list[UnitLabel]:
        return [self._label] * n_units

    def __repr__(self) -> str:
        return f"SequenceHomopolymer({self._label!r})"


class SequenceBlock(SequenceModel):
    """
    Contiguous blocks, each of one unit, sized as fractions of the chain

    Block lengths are rounded by largest remainder, so they sum to the chain's size exactly

    Parameters
    ----------
    blocks : Sequence[tuple[UnitLabel, float]]
        Each block's unit and relative length, in chain order; lengths are positive, normalized. A unit may head
        more than one block (an ABA triblock is [("A", 1), ("B", 2), ("A", 1)])

    Raises (at sample)
    ------
    ValueError
        If a chain is too short to give every block at least one unit
    """

    def __init__(self, blocks: Sequence[tuple[UnitLabel, float]]) -> None:
        _check_blocks(blocks)
        total = sum(fraction for _, fraction in blocks)
        self._blocks = tuple((label, float(fraction) / total) for label, fraction in blocks)

    @property
    def labels(self) -> frozenset[UnitLabel]:
        return frozenset(label for label, _ in self._blocks)

    @property
    def blocks(self) -> tuple[tuple[UnitLabel, float], ...]:
        """Each block's unit and fraction of the chain, in chain order"""
        return self._blocks

    def _sample(self, n_units: int, rng: np.random.Generator) -> list[UnitLabel]:
        ## 1) largest-remainder rounding, so block lengths sum exactly to n_units
        exact = np.array([fraction * n_units for _, fraction in self._blocks])
        lengths = np.floor(exact).astype(int)
        for idx in np.argsort(-(exact - lengths), kind="stable")[: n_units - lengths.sum()]:
            lengths[idx] += 1
        self._check_long_enough(lengths, n_units)

        ## 2) the blocks, in order
        return [label for (label, _), length in zip(self._blocks, lengths) for _ in range(length)]

    def _check_long_enough(self, lengths: np.ndarray, n_units: int) -> None:
        """Check every block got at least one unit"""
        if (lengths == 0).any():
            raise ValueError(
                f"A chain of {n_units} units is too short for {len(self._blocks)} blocks with fractions "
                f"{[round(fraction, 6) for _, fraction in self._blocks]}"
            )

    def __repr__(self) -> str:
        return f"SequenceBlock({list(self._blocks)})"


class SequenceExplicit(SequenceModel):
    """
    One fixed sequence, given in full; every chain must have its length

    Parameters
    ----------
    sequence : Sequence[UnitLabel]
        The labels, in chain order; at least one

    Raises (at sample)
    ------
    ValueError
        If n_units isn't the sequence's length; use SizeMonodisperse(len(sequence)) for the chain size
    """

    def __init__(self, sequence: Sequence[UnitLabel]) -> None:
        _check_labels("sequence", sequence)
        _check_not_empty("sequence", sequence)
        self._sequence = tuple(sequence)

    @property
    def labels(self) -> frozenset[UnitLabel]:
        return frozenset(self._sequence)

    @property
    def sequence(self) -> tuple[UnitLabel, ...]:
        """The labels, in chain order"""
        return self._sequence

    def _sample(self, n_units: int, rng: np.random.Generator) -> list[UnitLabel]:
        self._check_length(n_units)
        return list(self._sequence)

    def _check_length(self, n_units: int) -> None:
        """Check the chain has the sequence's length"""
        if n_units != len(self._sequence):
            raise ValueError(
                f"The explicit sequence has {len(self._sequence)} units, but {n_units} were requested; "
                f"use size=SizeMonodisperse({len(self._sequence)})"
            )

    def __repr__(self) -> str:
        return f"SequenceExplicit({list(self._sequence)})"


#region Sequence validation
def _check_n_units(n_units: object) -> None:
    """Check the number of units is an int, at least 0"""
    if isinstance(n_units, bool) or not isinstance(n_units, (int, np.integer)):
        raise TypeError(f"n_units must be an int, not {type(n_units).__name__}")
    if n_units < 0:
        raise ValueError(f"n_units must be at least 0, got {n_units}")


def _check_label(label: object) -> None:
    """Check a unit label is a str"""
    if not isinstance(label, str):
        raise TypeError(f"Unit labels must be str, not {type(label).__name__} ({label!r})")


def _check_labels(name: str, labels: object) -> None:
    """Check labels are a sequence (not one str) of str labels"""
    if isinstance(labels, str) or not isinstance(labels, Sequence):
        raise TypeError(f"{name} must be a sequence of unit labels (e.g. a list), not {labels!r}")
    for label in labels:
        _check_label(label)


def _check_not_empty(name: str, values: Sequence[object]) -> None:
    """Check a sequence isn't empty"""
    if len(values) == 0:
        raise ValueError(f"{name} must not be empty")


def _check_bool(name: str, value: object) -> None:
    """Check a flag is a bool"""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, not {type(value).__name__} ({value!r})")


def _check_weight(name: str, weight: object) -> None:
    """Check a weight is a finite, non-negative real number (not a bool)"""
    if isinstance(weight, bool) or not isinstance(weight, Real):
        raise TypeError(f"{name} must be numbers, not {type(weight).__name__} ({weight!r})")
    if not (math.isfinite(weight) and weight >= 0):
        raise ValueError(f"{name} must be finite and non-negative, got {weight}")


def _check_weights(name: str, weights: object) -> None:
    """Check weights map str labels to non-negative numbers, with a positive sum"""
    if not isinstance(weights, Mapping):
        raise TypeError(f"{name} must be a mapping of unit labels to numbers, not {type(weights).__name__}")
    for label, weight in weights.items():
        _check_label(label)
        _check_weight(name, weight)
    if sum(weights.values()) <= 0:
        raise ValueError(f"{name} must have a positive sum, got {dict(weights)}")


def _check_reactivity(reactivity: object, feed: Mapping[UnitLabel, float]) -> None:
    """Check reactivity ratios are keyed by pairs of units in the feed, positive, and 1 for (i, i)"""
    if not isinstance(reactivity, Mapping):
        raise TypeError(
            f"reactivity must be a mapping of (unit, unit) pairs to ratios, not {type(reactivity).__name__}"
        )
    for pair, r_ij in reactivity.items():
        if not (isinstance(pair, tuple) and len(pair) == 2):
            raise TypeError(f"Reactivity ratios are keyed by (unit, unit) pairs, got {pair!r}")
        label_i, label_j = pair
        if (label_i not in feed) or (label_j not in feed):
            raise ValueError(f"Reactivity pair {pair} names a unit not in the feed {sorted(feed)}")
        if isinstance(r_ij, bool) or not isinstance(r_ij, Real):
            raise TypeError(f"Reactivity ratios must be numbers, got {r_ij!r} for {pair}")
        if not (math.isfinite(r_ij) and r_ij > 0):
            raise ValueError(
                f"Reactivity ratio for {pair} must be finite and positive, got {r_ij}; "
                "use SequenceAlternating for strictly alternating sequences"
            )
        if (label_i == label_j) and (r_ij != _NO_PREFERENCE):
            raise ValueError(f"The self reactivity ratio r_ii is 1 by definition, got {r_ij} for {label_i!r}")


def _check_cycle(labels: Sequence[UnitLabel]) -> None:
    """Check an alternating cycle has at least 2 labels"""
    if len(labels) < 2:
        raise ValueError(f"An alternating cycle needs at least 2 labels, got {list(labels)}")


def _check_blocks(blocks: object) -> None:
    """Check blocks are a non-empty sequence of (str label, positive fraction) pairs"""
    if isinstance(blocks, str) or not isinstance(blocks, Sequence):
        raise TypeError(f"blocks must be a sequence of (unit, fraction) pairs, not {blocks!r}")
    _check_not_empty("blocks", blocks)
    for block in blocks:
        if not (isinstance(block, tuple) and len(block) == 2):
            raise TypeError(f"Each block must be a (unit, fraction) pair, got {block!r}")
        label, fraction = block
        _check_label(label)
        _check_weight("Block fractions", fraction)
        if fraction == 0:
            raise ValueError(f"Block fractions must be positive, got 0 for {label!r}")
