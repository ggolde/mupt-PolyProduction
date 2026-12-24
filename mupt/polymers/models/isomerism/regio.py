"""
Regiochemistry: statistical models of which way round each unit sits in the chain

Each model draws, for every unit it applies to, one variant of a MarkerSwap axis: UNSWAPPED, or one of the swaps the
user named (see isomers.axes.regio). What a swap means chemically (e.g. a head-to-head junction) is up to whoever
defines it; the models only give the statistics of the variants.

Every model is a Markov chain (see models.markov) over the variants, built once per model, and draws exactly one
uniform per unit it draws for. Probabilities are always normalized, so they may be given as weights.

Under the independence assumption (see models.isomerism.base), a regio model knows nothing of other isomerism models:
its draws don't depend on tacticity, and its gaps are whichever units it doesn't apply to.
"""

import math
from collections.abc import Collection, Mapping
from numbers import Real
from typing import ClassVar, Optional

import numpy as np

from ..._common import UnitLabel
from ...exceptions import IsomerValueError
from ...isomers.axes.regio import UNSWAPPED, MarkerSwap, SwapLike, SwapName
from ..markov import MarkovChain
from .base import AcrossGaps, IsomerismModel, _check_across_gaps, restarts_after_gaps

type Weights = Mapping[SwapName, float]


#region RegioModel
class RegioModel(IsomerismModel[SwapName]):
    """
    Base class for models drawing each unit's regiochemistry variant (see MarkerSwap)

    Parameters
    ----------
    swaps : Mapping[SwapName, SwapLike]
        Each variant's name and the marker pairs it exchanges, e.g. {"swapped": (1, 2)}; see MarkerSwap
    units : Collection[UnitLabel], optional
        The units this model draws for; None (default) means every unit all the swaps fit
    """
    axis_type = MarkerSwap
    UNSWAPPED: ClassVar[SwapName] = UNSWAPPED

    def __init__(self, swaps: Mapping[SwapName, SwapLike], *, units: Optional[Collection[UnitLabel]] = None) -> None:
        super().__init__(units)
        self._axis = MarkerSwap(swaps)

    @property
    def axis(self) -> MarkerSwap:
        """The regiochemistry axis, pinned by the model's swaps"""
        return self._axis

    @property
    def variants(self) -> tuple[SwapName, ...]:
        """Every variant of the axis: UNSWAPPED, then the swap names in sorted order"""
        return self._axis.variants

    def _swaps_repr(self) -> str:
        """The swaps argument for a repr"""
        return f"swaps={ {name: sorted(pairs) for name, pairs in self._axis.swaps} }"


#region RegioRandom
class RegioRandom(RegioModel):
    """
    Each unit's variant drawn independently, with the given probabilities

    E.g. for polystyrene with 10% of units reversed:
        RegioRandom(
            swaps={"swapped": (1, 2)},
            prob={RegioRandom.UNSWAPPED: 0.9, "swapped": 0.1},
            units=["sty"],
        )

    Parameters
    ----------
    swaps : Mapping[SwapName, SwapLike]
        Each variant's name and the marker pairs it exchanges; see MarkerSwap
    prob : Mapping[SwapName, float]
        Each variant's probability, keyed by variant name (UNSWAPPED and the swap names); a missing variant has 0.
        Non-negative weights with a positive sum, normalized, so {UNSWAPPED: 9, "swapped": 1} is the same as
        {UNSWAPPED: 0.9, "swapped": 0.1}
    units : Collection[UnitLabel], optional
        The units this model draws for; None (default) means every unit all the swaps fit

    Raises
    ------
    IsomerValueError
        If prob names a variant the swaps don't define
    """

    def __init__(
        self,
        swaps: Mapping[SwapName, SwapLike],
        prob: Weights,
        *,
        units: Optional[Collection[UnitLabel]] = None,
    ) -> None:
        super().__init__(swaps, units=units)
        _check_weights(self._axis, "prob", prob)
        _check_positive_sum("prob", prob)
        self._chain = MarkovChain.independent(
            {variant: prob.get(variant, 0.0) for variant in self.variants},
            normalize=True,
        )

    @property
    def prob(self) -> dict[SwapName, float]:
        """Each variant's probability, normalized (a copy)"""
        return dict(zip(self._chain.states, self._chain.start().tolist()))

    @property
    def values(self) -> frozenset[SwapName]:
        """The variants with positive probability"""
        return frozenset(variant for variant, probability in self.prob.items() if probability > 0)

    def _sample(self, labels: list[UnitLabel], gaps: list[int], rng: np.random.Generator) -> list[SwapName]:
        return self._chain.walk(rng.random(len(gaps)))  # one per unit drawn for; gaps don't matter

    def __repr__(self) -> str:
        return _repr(self, self._swaps_repr(), f"prob={self.prob}")


#region RegioMarkov
class RegioMarkov(RegioModel):
    """
    Each unit's variant depends on the previous one's (a first-order Markov process)

    E.g. for a PIM ladder unit, flipping both strands together, with flips tending to cluster:
        RegioMarkov(
            swaps={"swapped": {(1, 2), (3, 4)}},
            transition={
                RegioMarkov.UNSWAPPED: {RegioMarkov.UNSWAPPED: 0.95, "swapped": 0.05},
                "swapped": {RegioMarkov.UNSWAPPED: 0.60, "swapped": 0.40},
            },
            units=["pim"],
        )

    Parameters
    ----------
    swaps : Mapping[SwapName, SwapLike]
        Each variant's name and the marker pairs it exchanges; see MarkerSwap
    transition : Mapping[SwapName, Mapping[SwapName, float]] or MarkovChain[SwapName]
        Either nested weights {current: {next: weight}} over variant names, where every variant needs a row, missing
        entries are 0, and each row is normalized; or a MarkovChain whose states are exactly the variants, used as is
        (with its own initial distribution)
    initial : Mapping[SwapName, float], optional
        Weights of the first variant, and of the variant after every reset, normalized; None (default) means the
        chain's stationary distribution. Not allowed with a MarkovChain, which carries its own
    across_gaps : {"reset", "carry"}, default "reset"
        What a gap (units the model doesn't apply to) does: "reset" starts afresh from the initial distribution;
        "carry" continues as if the units drawn for were adjacent
    units : Collection[UnitLabel], optional
        The units this model draws for; None (default) means every unit all the swaps fit

    Raises
    ------
    IsomerValueError
        If transition or initial names a variant the swaps don't define, or a MarkovChain's states aren't the variants
    ValueError
        If a row's weights sum to 0, a MarkovChain comes with initial, or initial is None and the chain has no unique
        stationary distribution (e.g. it never leaves its first variant)
    """

    def __init__(
        self,
        swaps: Mapping[SwapName, SwapLike],
        transition: Mapping[SwapName, Weights] | MarkovChain[SwapName],
        initial: Optional[Weights] = None,
        across_gaps: AcrossGaps = "reset",
        *,
        units: Optional[Collection[UnitLabel]] = None,
    ) -> None:
        super().__init__(swaps, units=units)
        _check_across_gaps(across_gaps)
        self._across_gaps = across_gaps

        ## 1) the chain: as given, or from nested weights
        if isinstance(transition, MarkovChain):
            _check_chain_states(self._axis, transition)
            _check_no_initial(initial)
            self._chain = transition
        else:
            _check_transition_mapping(self._axis, transition)
            if initial is not None:
                _check_weights(self._axis, "initial", initial)
            self._chain = MarkovChain.from_mapping(
                {current: dict(row) for current, row in transition.items()},
                None if (initial is None) else dict(initial),
                states=self.variants,
                normalize=True,
            )

        ## 2) the start distribution, now, so a chain without a unique stationary one fails here
        _check_start(self._chain)
        self._values = _reachable_variants(self._chain)

    @property
    def transition(self) -> MarkovChain[SwapName]:
        """The chain over variants"""
        return self._chain

    @property
    def initial(self) -> Optional[dict[SwapName, float]]:
        """The initial distribution, normalized (a copy); None means the stationary distribution"""
        if self._chain.initial is None:
            return None
        return dict(zip(self._chain.states, self._chain.initial.tolist()))

    @property
    def stationary(self) -> dict[SwapName, float]:
        """
        The chain's stationary distribution over variants (a copy)

        Raises
        ------
        ValueError
            If the chain has no unique one (it has several closed classes of variants); such a model was given an
            initial distribution, and starts from that instead
        """
        _check_unique_stationary(self._chain)
        return dict(zip(self._chain.states, self._chain.stationary.tolist()))

    @property
    def across_gaps(self) -> AcrossGaps:
        """What a gap does: 'reset' to the initial distribution, or 'carry' on as if adjacent"""
        return self._across_gaps

    @property
    def values(self) -> frozenset[SwapName]:
        """The variants the chain can reach from its start distribution"""
        return self._values

    def _sample(self, labels: list[UnitLabel], gaps: list[int], rng: np.random.Generator) -> list[SwapName]:
        uniforms = rng.random(len(gaps))  # one per unit drawn for
        return self._chain.walk(uniforms, restarts=restarts_after_gaps(gaps, self._across_gaps))

    def __repr__(self) -> str:
        index, matrix = self._chain.index, self._chain.transition
        rows = {
            current: {following: float(matrix[index[current], index[following]]) for following in self.variants}
            for current in self.variants
        }
        initial = self.initial
        return _repr(
            self,
            self._swaps_repr(),
            f"transition={rows}",
            "" if (initial is None) else f"initial={ {variant: initial[variant] for variant in self.variants} }",
            f"across_gaps={self._across_gaps!r}",
        )


#region Helpers
def _reachable_variants(chain: MarkovChain[SwapName]) -> frozenset[SwapName]:
    """The states reachable from the support of a chain's start distribution, along non-zero transitions"""
    frontier = [idx for idx, probability in enumerate(chain.start()) if probability > 0]
    reached = set(frontier)
    while frontier:
        idx = frontier.pop()
        for following in np.flatnonzero(chain.transition[idx] > 0).tolist():
            if following not in reached:
                reached.add(following)
                frontier.append(following)

    return frozenset(chain.states[idx] for idx in reached)


def _repr(model: RegioModel, *arguments: str) -> str:
    """A model's repr, with its units if given"""
    arguments = [*arguments, model._units_repr()]
    return f"{type(model).__name__}({', '.join(argument for argument in arguments if argument)})"


#region Regio validation
def _check_weights(axis: MarkerSwap, name: str, weights: object) -> None:
    """Check weights map the axis's variant names to finite, non-negative numbers"""
    if not isinstance(weights, Mapping):
        raise TypeError(f"{name} must be a mapping of variant names to numbers, not {type(weights).__name__}")
    for variant, weight in weights.items():
        _check_variant(axis, name, variant)
        if isinstance(weight, bool) or not isinstance(weight, Real):
            raise TypeError(f"{name} must hold numbers, got {weight!r} for {variant!r}")
        if not (math.isfinite(weight) and weight >= 0):
            raise ValueError(f"{name} must be finite and non-negative, got {weight} for {variant!r}")


def _check_variant(axis: MarkerSwap, name: str, variant: object) -> None:
    """Check a key names one of the axis's variants"""
    if not (isinstance(variant, str) and variant in axis.variants):
        raise IsomerValueError(f"{name} names {variant!r}, which isn't a variant; allowed: {list(axis.variants)}")


def _check_positive_sum(name: str, weights: Weights) -> None:
    """Check weights don't all vanish, so they can be normalized"""
    if sum(weights.values()) <= 0:
        raise ValueError(f"{name} must have a positive sum, got {dict(weights)}")


def _check_transition_mapping(axis: MarkerSwap, transition: object) -> None:
    """Check nested transition weights are keyed by the axis's variants, each row a mapping of weights"""
    if not isinstance(transition, Mapping):
        raise TypeError(
            "transition must be a MarkovChain or a mapping {current: {next: weight}} over variant names, "
            f"not {type(transition).__name__}"
        )
    for current, row in transition.items():
        _check_variant(axis, "transition", current)
        _check_weights(axis, f"transition[{current!r}]", row)


def _check_chain_states(axis: MarkerSwap, chain: MarkovChain) -> None:
    """Check a given chain's states are exactly the axis's variants"""
    if (len(chain.states) != len(axis.variants)) or (set(chain.states) != set(axis.variants)):
        raise IsomerValueError(
            f"The chain's states {list(chain.states)} must be exactly the variants {list(axis.variants)}"
        )


def _check_no_initial(initial: object) -> None:
    """Check no initial distribution comes with a MarkovChain, which carries its own"""
    if initial is not None:
        raise ValueError("A MarkovChain carries its own initial distribution; don't also pass initial")


def _check_unique_stationary(chain: MarkovChain) -> None:
    """Check a chain has a unique stationary distribution"""
    try:
        chain.stationary
    except ValueError as error:
        raise ValueError(
            "This RegioMarkov's chain has no unique stationary distribution (it has several closed classes of "
            "variants, which it never leaves once entered); it starts from its initial distribution instead"
        ) from error


def _check_start(chain: MarkovChain) -> None:
    """Check a chain has a start distribution: its initial one, or a unique stationary one"""
    try:
        chain.start()
    except ValueError as error:
        raise ValueError(f"{error}; for RegioMarkov, pass initial={{variant: weight, ...}}") from error
