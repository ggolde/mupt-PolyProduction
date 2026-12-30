"""
Growth: models of which unit fills each open site of a tree, one generation at a time

A tree generator grows outward from a core, one generation (shell) at a time. Each generation has open sites, each on
a parent unit already in the tree, and a growth model draws one child label per site. A model may condition on the
site's parent; it never sees the rest of the tree.

Random numbers: each stochastic model draws exactly one uniform per site (rng.random(n_sites)), whatever its
parameters; GrowthFixed draws none.

Every model reports the labels it was given (see GrowthModel.labels), including any it can never draw, so a generator
can check them all against the lexicon; support(parent) gives the labels it CAN draw on a site of that parent, so a
generator can check every bond it might be asked to make before drawing anything.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np

from .._common import UnitLabel
from .markov import MarkovChain
from .sequence import _check_label, _check_labels, _check_weights


#region GrowthModel
class GrowthModel(ABC):
    """
    Draws the label of the child on each open site of a generation

    Subclasses implement labels, _support and _sample; support and sample check what they return
    """

    @property
    @abstractmethod
    def labels(self) -> frozenset[UnitLabel]:
        """Every label the model was given, including any it can never draw (e.g. one with a weight of 0)"""
        ...

    def support(self, parent: UnitLabel) -> frozenset[UnitLabel]:
        """
        The labels the model can draw on a site of `parent`: those with a positive probability, each in `labels`

        Raises
        ------
        ValueError
            If the model can't draw on a site of `parent` at all (e.g. GrowthMarkov has no row for it)
        """
        support = frozenset(self._support(parent))
        self._check_support(support, parent)

        return support

    @abstractmethod
    def _support(self, parent: UnitLabel) -> frozenset[UnitLabel]:
        """The labels the model can draw on a site of `parent` (see support)"""
        ...

    def sample(
        self,
        parents: Sequence[UnitLabel],
        generation: int,
        rng: np.random.Generator,
    ) -> list[UnitLabel]:
        """
        Draw the child on each open site of one generation

        Parameters
        ----------
        parents : Sequence[UnitLabel]
            The label of each open site's parent, one per site, in the order the sites are filled
        generation : int
            The generation being drawn; at least 1 (generation 0 is the core)
        rng : np.random.Generator
            The random stream; stochastic models draw one uniform per site, GrowthFixed none

        Returns
        -------
        children : list[UnitLabel]
            One label per site, each in support(parent) of its site's parent
        """
        _check_labels("parents", parents)
        _check_generation(generation)
        children = list(self._sample(parents, int(generation), rng))
        self._check_children(children, parents)

        return children

    @abstractmethod
    def _sample(self, parents: Sequence[UnitLabel], generation: int, rng: np.random.Generator) -> list[UnitLabel]:
        """Draw the children, given checked parents and generation (see sample)"""
        ...

    #region GrowthModel validation
    def _check_support(self, support: frozenset[UnitLabel], parent: UnitLabel) -> None:
        """Check _support returned only labels the model was given; anything else is a bug in the model"""
        if unknown := support - self.labels:
            raise RuntimeError(
                f"{self!r} can draw {sorted(unknown, key=repr)} on a site of {parent!r}, which aren't in its labels "
                f"{sorted(self.labels, key=repr)}"
            )

    def _check_children(self, children: list[UnitLabel], parents: Sequence[UnitLabel]) -> None:
        """Check _sample returned one label per site, each one the model can draw there; anything else is a bug"""
        if len(children) != len(parents):
            raise RuntimeError(f"{self!r} produced {len(children)} labels, expected {len(parents)}")
        supports = {parent: self.support(parent) for parent in dict.fromkeys(parents)}  # once per distinct parent
        for parent, child in zip(parents, children):
            if child not in supports[parent]:
                raise RuntimeError(
                    f"{self!r} drew {child!r} on a site of {parent!r}, which it can't: "
                    f"its support there is {sorted(supports[parent], key=repr)}"
                )


#region Deterministic
class GrowthFixed(GrowthModel):
    """
    Every site gets the same unit: a perfect dendrimer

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

    def _support(self, parent: UnitLabel) -> frozenset[UnitLabel]:
        return self.labels

    def _sample(self, parents: Sequence[UnitLabel], generation: int, rng: np.random.Generator) -> list[UnitLabel]:
        return [self._label] * len(parents)

    def __repr__(self) -> str:
        return f"GrowthFixed({self._label!r})"


#region Stochastic
class GrowthRandom(GrowthModel):
    """
    Each site's unit drawn independently, in proportion to the given weights, whatever its parent

    Parameters
    ----------
    probabilities : Mapping[UnitLabel, float]
        Each unit's relative weight; non-negative with a positive sum, normalized, so {"A": 9, "cap": 1} and
        {"A": 0.9, "cap": 0.1} are the same. A unit with a weight of 0 is never drawn, but is still in `labels`
    """

    def __init__(self, probabilities: Mapping[UnitLabel, float]) -> None:
        _check_weights("probabilities", probabilities)
        self._chain = MarkovChain.independent(dict(probabilities), normalize=True)
        self._drawable = _positive(self._chain)

    @property
    def labels(self) -> frozenset[UnitLabel]:
        return frozenset(self._chain.states)

    @property
    def probabilities(self) -> dict[UnitLabel, float]:
        """Each unit's probability: the weights, normalized (a copy)"""
        return _row(self._chain)

    def _support(self, parent: UnitLabel) -> frozenset[UnitLabel]:
        return self._drawable

    def _sample(self, parents: Sequence[UnitLabel], generation: int, rng: np.random.Generator) -> list[UnitLabel]:
        return self._chain.walk(rng.random(len(parents)))  # one uniform per site

    def __repr__(self) -> str:
        return f"GrowthRandom({self.probabilities})"


class GrowthMarkov(GrowthModel):
    """
    Each site's unit drawn independently, from a distribution set by the label of the site's parent

    Parameters
    ----------
    transitions : Mapping[UnitLabel, Mapping[UnitLabel, float]]
        transitions[parent][child]: the relative weight of `child` on a site of `parent`; each row non-negative with a
        positive sum, normalized. Every parent that can have open sites needs a row, the core's included; a unit with
        no exits (a terminator) needs none. A child with a weight of 0 in every row is never drawn, but is still in
        `labels`

    Examples
    --------
    A defective dendrimer whose core always gets a branch, and whose branches are capped early 10 % of the time:

        GrowthMarkov({"core": {"A": 1}, "A": {"A": 0.9, "cap": 0.1}})
    """

    def __init__(self, transitions: Mapping[UnitLabel, Mapping[UnitLabel, float]]) -> None:
        _check_transitions(transitions)
        # N.B.: one independent chain per parent, not one chain over every label: MarkovChain.from_mapping needs a row
        # for every state, and a terminator has no children
        self._chains = {
            parent: MarkovChain.independent(dict(row), normalize=True) for parent, row in transitions.items()
        }
        self._supports = {parent: _positive(chain) for parent, chain in self._chains.items()}

    @property
    def labels(self) -> frozenset[UnitLabel]:
        return frozenset(label for chain in self._chains.values() for label in chain.states)

    @property
    def parents(self) -> frozenset[UnitLabel]:
        """The parents the model has a row for"""
        return frozenset(self._chains)

    @property
    def transitions(self) -> dict[UnitLabel, dict[UnitLabel, float]]:
        """Each parent's row, normalized (a copy)"""
        return {parent: _row(chain) for parent, chain in self._chains.items()}

    def _support(self, parent: UnitLabel) -> frozenset[UnitLabel]:
        self._check_parent(parent)
        return self._supports[parent]

    def _sample(self, parents: Sequence[UnitLabel], generation: int, rng: np.random.Generator) -> list[UnitLabel]:
        ## 1) one uniform per site, in site order, whatever the parents
        for parent in dict.fromkeys(parents):
            self._check_parent(parent)
        uniforms = rng.random(len(parents))

        ## 2) each parent's sites drawn from its row, in one walk
        children: list[UnitLabel | None] = [None] * len(parents)
        sites_of: dict[UnitLabel, list[int]] = {}
        for site, parent in enumerate(parents):
            sites_of.setdefault(parent, []).append(site)
        for parent, sites in sites_of.items():
            for site, child in zip(sites, self._chains[parent].walk(uniforms[sites])):
                children[site] = child

        return children

    def _check_parent(self, parent: UnitLabel) -> None:
        """Check the model has a row for a parent"""
        if parent not in self._chains:
            raise ValueError(
                f"GrowthMarkov has no row for the parent {parent!r}, so it can't grow on it; "
                f"it has rows for {sorted(self._chains, key=repr)}"
            )

    def __repr__(self) -> str:
        return f"GrowthMarkov({self.transitions})"


#region Functions
def coerce_growth(growth: GrowthModel | UnitLabel) -> GrowthModel:
    """A GrowthModel as is, or a unit label as a GrowthFixed of that unit"""
    if isinstance(growth, GrowthModel):
        return growth
    if isinstance(growth, str):
        return GrowthFixed(growth)
    raise TypeError(f"growth must be a GrowthModel or a unit label (str), not {type(growth).__name__}")


def _row(chain: MarkovChain[UnitLabel]) -> dict[UnitLabel, float]:
    """An independent chain's distribution, by label"""
    return dict(zip(chain.states, chain.start().tolist()))


def _positive(chain: MarkovChain[UnitLabel]) -> frozenset[UnitLabel]:
    """The labels an independent chain can draw: those with a positive probability"""
    return frozenset(label for label, probability in _row(chain).items() if probability > 0)


#region Growth validation
def _check_generation(generation: object) -> None:
    """Check the generation is an int, at least 1"""
    if isinstance(generation, bool) or not isinstance(generation, Integral):
        raise TypeError(f"generation must be an int, not {type(generation).__name__}")
    if generation < 1:
        raise ValueError(f"generation must be at least 1 (generation 0 is the core), got {generation}")


def _check_transitions(transitions: object) -> None:
    """Check transitions map str parents to rows of weights, with at least one row"""
    if not isinstance(transitions, Mapping):
        raise TypeError(
            f"transitions must be a mapping of parent labels to rows of weights, not {type(transitions).__name__}"
        )
    if len(transitions) == 0:
        raise ValueError("transitions must have at least one row")
    for parent, row in transitions.items():
        _check_label(parent)
        _check_weights(f"transitions[{parent!r}]", row)
