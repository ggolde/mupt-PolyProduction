"""
Finite Markov chains over hashable states, sampled from pre-drawn uniforms

Shared by the statistical models (isomerism models now, sequence models and a joint model over units and isomers
later). The module knows nothing about units, axes, gaps or diads: states are any hashables, and each model decides
what they mean and how its gaps map onto restarts and steps.

Sampling is inverse-CDF on uniforms the caller draws, one per position, so a model's random-number use is fixed per
call and per unit whatever its gaps; gaps then never shift the random stream later chains see.

Zeroth order (Bernoulli, multinomial) is `MarkovChain.independent`; second order is lifted to a first-order chain
over (previous, current) pairs by `MarkovChain.second_order`, so one sampler serves every order.
"""

from bisect import bisect_right
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Final, Optional

import numpy as np

_ROW_SUM_TOLERANCE: Final = 1e-9  # how far a probability row may sum from 1


#region START
class _Start:
    """The "previous state" before a chain's first state, in second-order chains; a singleton"""
    _instance: Optional["_Start"] = None

    def __new__(cls) -> "_Start":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "START"

    def __reduce__(self) -> str:
        return "START"  # N.B.: pickles as the module-level singleton


START: Final = _Start()


#region MarkovChain
@dataclass(frozen=True, eq=False)
class MarkovChain[S: Hashable]:
    """
    A finite, time-homogeneous Markov chain over hashable states, sampled from pre-drawn uniforms

    Compared by identity, since it holds arrays

    Parameters
    ----------
    states : Sequence[S]
        The distinct states, in the order the arrays index them
    transition : array-like, shape (n, n)
        transition[i, j] = P(next is states[j] | current is states[i]); each row sums to 1
    initial : array-like, shape (n,), optional
        Distribution of the first state, and of every restart; None means the stationary distribution
    """
    states: tuple[S, ...]
    transition: np.ndarray
    initial: Optional[np.ndarray] = None
    _powers: dict[int, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _cumulative: dict[int, tuple[list[float], ...]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        states = tuple(self.states)
        _check_states(states)
        transition = _as_probabilities(self.transition, "transition", ndim=2)
        _check_transition(transition, states)
        initial = None
        if self.initial is not None:
            initial = _as_probabilities(self.initial, "initial", ndim=1)
            _check_initial(initial, states)

        object.__setattr__(self, "states", states)
        object.__setattr__(self, "transition", _read_only(transition))
        object.__setattr__(self, "initial", None if (initial is None) else _read_only(initial))

    # Construction
    @classmethod
    def from_mapping(
        cls,
        transitions: Mapping[S, Mapping[S, float]],
        initial: Optional[Mapping[S, float]] = None,
        *,
        states: Optional[Sequence[S]] = None,
        normalize: bool = False,
    ) -> "MarkovChain[S]":
        """
        A chain from sparse nested mappings: transitions[current][next] = probability; missing entries are 0

        Parameters
        ----------
        transitions : Mapping[S, Mapping[S, float]]
            Each state's outgoing probabilities; every state needs a row
        initial : Mapping[S, float], optional
            Distribution of the first state; None means the stationary distribution
        states : Sequence[S], optional
            The order of the states; by default, the order they first appear in (rows, then their entries, then
            initial)
        normalize : bool, default False
            Rescale each row (and initial) to sum to 1, e.g. to give raw weights
        """
        if states is None:
            states = _states_in_order_of_appearance(transitions, initial)
        states = tuple(states)
        _check_states(states)
        index = {state: idx for idx, state in enumerate(states)}
        _check_mapping_states(transitions, index)
        _check_rows_present(transitions, states)

        matrix = np.zeros((len(states), len(states)), dtype=float)
        for current, row in transitions.items():
            for next_state, probability in row.items():
                matrix[index[current], index[next_state]] = probability
        start = None
        if initial is not None:
            start = np.zeros(len(states), dtype=float)
            for state, probability in initial.items():
                start[index[state]] = probability

        if normalize:
            matrix = _normalized(matrix, "transition", states)
            start = None if (start is None) else _normalized(start, "initial", states)

        return cls(states, matrix, start)

    @classmethod
    def independent(cls, probabilities: Mapping[S, float], *, normalize: bool = False) -> "MarkovChain[S]":
        """
        A zeroth-order chain (Bernoulli, multinomial): every state is drawn from `probabilities`, whatever came
        before; also the initial distribution
        """
        return cls.from_mapping(
            {state: probabilities for state in probabilities},
            probabilities,
            states=tuple(probabilities),
            normalize=normalize,
        )

    @classmethod
    def second_order(
        cls,
        transitions: Mapping[tuple[S, S], Mapping[S, float]],
        initial: Mapping[S, float],
        first: Mapping[S, Mapping[S, float]],
        *,
        normalize: bool = False,
    ) -> "MarkovChain[tuple[S, S]]":
        """
        A second-order chain, lifted to a first-order chain over (previous, current) pairs

        The first position is (START, s), drawn from `initial`; the second is drawn from first[s], as there's no
        previous state yet; every later one from transitions[(previous, current)]. A walk gives one pair per uniform,
        and `currents` projects it to states

        Parameters
        ----------
        transitions : Mapping[tuple[S, S], Mapping[S, float]]
            transitions[(previous, current)][next]; every pair a walk can reach needs a row
        initial : Mapping[S, float]
            Distribution of the first state, and of every restart
        first : Mapping[S, Mapping[S, float]]
            first[s][next]: the second state, given the first; every state of `initial` needs a row
        normalize : bool, default False
            Rescale each row (and initial) to sum to 1
        """
        lifted: dict[tuple[object, S], dict[tuple[S, S], float]] = {}
        for state in initial:
            _check_row_present(first, state, "first")
            lifted[(START, state)] = {(state, next_state): p for next_state, p in first[state].items()}
        for (previous, current), row in transitions.items():
            lifted[(previous, current)] = {(current, next_state): p for next_state, p in row.items()}

        _check_pairs_have_rows(lifted)
        start = {(START, state): probability for state, probability in initial.items()}

        return cls.from_mapping(lifted, start, states=tuple(lifted), normalize=normalize)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(states={list(self.states)!r})"

    # Analysis
    @property
    def num_states(self) -> int:
        """The number of states"""
        return len(self.states)

    @cached_property
    def index(self) -> Mapping[S, int]:
        """Each state's index into the arrays"""
        return {state: idx for idx, state in enumerate(self.states)}

    @cached_property
    def stationary(self) -> np.ndarray:
        """
        The stationary distribution pi (pi @ transition = pi), read-only

        Raises
        ------
        ValueError
            If it isn't unique (the chain has several closed classes of states, e.g. it never leaves its first
            state); give such a chain an initial distribution instead
        """
        return _read_only(stationary_distribution(self.transition))

    def start(self) -> np.ndarray:
        """The distribution of the first state: initial, or the stationary distribution if there's none"""
        return self.stationary if (self.initial is None) else self.initial

    def power(self, steps: int) -> np.ndarray:
        """The transition matrix over `steps` steps (transition ** steps), read-only and cached per steps"""
        _check_steps((steps,))
        if steps not in self._powers:
            self._powers[steps] = _read_only(np.linalg.matrix_power(self.transition, steps))
        return self._powers[steps]

    def probability(self, current: S, next_state: S, steps: int = 1) -> float:
        """P(the state `steps` steps after `current` is `next_state`)"""
        _check_known(current, self.index)
        _check_known(next_state, self.index)
        return float(self.power(steps)[self.index[current], self.index[next_state]])

    # Sampling
    def walk(
        self,
        uniforms: Sequence[float] | np.ndarray,
        *,
        restarts: Optional[Sequence[bool]] = None,
        steps: Optional[Sequence[int]] = None,
        lead: int = 0,
    ) -> list[S]:
        """
        Walk the chain, one state per uniform

        Position 0 is drawn from start() advanced by `lead` transitions (start() @ power(lead)), and every restart
        from start(); every other position from the row of the previous state in power(steps[i]). Each draw is
        inverse-CDF: the first state whose cumulative probability exceeds the uniform, so a state of probability 0 is
        never drawn

        Parameters
        ----------
        uniforms : Sequence[float]
            One uniform in [0, 1) per position, e.g. rng.random(n)
        restarts : Sequence[bool], optional
            Whether each position starts afresh from start() instead of following the previous state; restarts[0]
            is ignored (position 0 always starts)
        steps : Sequence[int], optional
            The number of transitions since the previous position, each >= 1 (default 1); steps[0] is ignored (see
            lead)
        lead : int, default 0
            The number of transitions taken from start() before position 0, e.g. insertions a model doesn't draw
            for at the start of a chain; uses no uniforms

        Returns
        -------
        states : list[S]
            The state at each position
        """
        uniforms = np.asarray(uniforms, dtype=float)
        _check_uniforms(uniforms)
        num_positions = len(uniforms)
        restarts = [False] * num_positions if (restarts is None) else list(restarts)
        steps = [1] * num_positions if (steps is None) else list(steps)
        _check_same_length(num_positions, restarts, "restarts")
        _check_same_length(num_positions, steps, "steps")
        _check_steps(steps[1:])
        _check_lead(lead)
        steps = [1] + [int(step) for step in steps[1:]]  # N.B.: steps[0] is ignored

        start = _cumulative_row(self.start())
        first = start if (lead == 0) else _cumulative_row(self.start() @ self.power(int(lead)))
        idxs: list[int] = []
        for position, uniform in enumerate(uniforms.tolist()):
            if position == 0:
                idxs.append(bisect_right(first, uniform))
            elif restarts[position]:
                idxs.append(bisect_right(start, uniform))
            else:
                idxs.append(bisect_right(self._cumulative_rows(steps[position])[idxs[-1]], uniform))

        return [self.states[idx] for idx in idxs]

    def _cumulative_rows(self, steps: int) -> tuple[list[float], ...]:
        """Cumulative rows of power(steps), as lists for bisect; cached per steps"""
        if steps not in self._cumulative:
            self._cumulative[steps] = tuple(_cumulative_row(row) for row in self.power(steps))
        return self._cumulative[steps]


#region Functions
def stationary_distribution(transition: np.ndarray) -> np.ndarray:
    """
    The stationary distribution pi of a transition matrix (pi @ transition = pi, summing to 1)

    Uniqueness is decided from the chain's structure (which transitions are non-zero), not from eigenvalues, so a
    chain that mixes very slowly still has its unique distribution: it is unique exactly when the chain has one
    closed class of states (a set it can't leave, in which every state reaches every other). Only that class gets
    probability; every other state (e.g. an unfed monomer, or a second-order chain's START pairs) gets 0. Within
    the class, pi is computed by GTH (Grassmann-Taksar-Heyman) elimination, which never subtracts, so it stays
    accurate when transitions between states are tiny

    Raises
    ------
    ValueError
        If the stationary distribution isn't unique (several closed classes)
    """
    transition = np.asarray(transition, dtype=float)
    closed = _closed_classes(transition)
    _check_unique_stationary(len(closed))

    (members,) = closed
    stationary = np.zeros(len(transition), dtype=float)
    stationary[members] = _gth_stationary(transition[np.ix_(members, members)])

    return stationary


def currents[S](pairs: Iterable[tuple[object, S]]) -> list[S]:
    """The current state of each (previous, current) pair, e.g. of a walk on a second-order chain"""
    return [current for _, current in pairs]


def _closed_classes(transition: np.ndarray) -> list[list[int]]:
    """
    The closed communicating classes of a chain: sets of states that reach each other and nothing else

    Found from the non-zero transitions; each class is a sorted list of state indices
    """
    successors = [np.flatnonzero(row > 0).tolist() for row in transition]
    reachable = [_reachable_from(idx, successors) for idx in range(len(transition))]

    closed: list[list[int]] = []
    assigned: set[int] = set()
    for idx in range(len(transition)):
        if idx in assigned:
            continue
        communicating = {other for other in reachable[idx] if idx in reachable[other]}
        assigned |= communicating
        if reachable[idx] <= communicating:  # N.B.: nothing outside the class can be reached
            closed.append(sorted(communicating))

    return closed


def _reachable_from(start: int, successors: list[list[int]]) -> set[int]:
    """Every state reachable from `start` (itself included)"""
    reached, frontier = {start}, [start]
    while frontier:
        for successor in successors[frontier.pop()]:
            if successor not in reached:
                reached.add(successor)
                frontier.append(successor)

    return reached


def _gth_stationary(transition: np.ndarray) -> np.ndarray:
    """
    The stationary distribution of an irreducible chain, by GTH elimination

    Each state is eliminated in turn (last first), folding its transitions into the rest; the normalizer is the sum
    of the eliminated state's remaining off-diagonal transitions, never 1 - (its self-transition), so no accuracy
    is lost to cancellation. Back-substitution then builds pi up from the first state
    """
    matrix = np.array(transition, dtype=float)
    num_states = len(matrix)
    for idx in range(num_states - 1, 0, -1):
        leaving = matrix[idx, :idx].sum()  # N.B.: > 0 in an irreducible chain
        matrix[:idx, idx] /= leaving
        matrix[:idx, :idx] += np.outer(matrix[:idx, idx], matrix[idx, :idx])

    stationary = np.zeros(num_states, dtype=float)
    stationary[0] = 1.0
    for idx in range(1, num_states):
        stationary[idx] = stationary[:idx] @ matrix[:idx, idx]

    return stationary / stationary.sum()


def _cumulative_row(row: np.ndarray) -> list[float]:
    """A probability row's cumulative sums, ending exactly at 1 so every uniform in [0, 1) lands on a state"""
    cumulative = np.cumsum(row)
    return (cumulative / cumulative[-1]).tolist()


def _states_in_order_of_appearance(
    transitions: Mapping[Hashable, Mapping[Hashable, float]],
    initial: Optional[Mapping[Hashable, float]],
) -> tuple[Hashable, ...]:
    """States in the order they first appear: rows, then the rows' entries, then initial"""
    seen: dict[Hashable, None] = dict.fromkeys(transitions)
    for row in transitions.values():
        seen.update(dict.fromkeys(row))
    seen.update(dict.fromkeys(initial or {}))

    return tuple(seen)


def _as_probabilities(values: object, name: str, ndim: int) -> np.ndarray:
    """A float array copy of probabilities, checked for shape, finiteness and sign"""
    array = np.array(values, dtype=float)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    if np.any(array < 0):
        raise ValueError(f"{name} must be non-negative")

    return array


def _normalized(array: np.ndarray, name: str, states: tuple[Hashable, ...]) -> np.ndarray:
    """Rows (or a vector) rescaled to sum to 1"""
    array = _as_probabilities(array, name, ndim=array.ndim)
    sums = array.sum(axis=-1, keepdims=True)
    _check_nonzero_sums(sums, name, states)
    return array / sums


def _read_only(array: np.ndarray) -> np.ndarray:
    """An array that can't be written to"""
    array.setflags(write=False)
    return array


#region MarkovChain validation
def _check_states(states: tuple[object, ...]) -> None:
    """Check states are hashable and distinct, and START isn't one"""
    try:
        distinct = len(set(states))
    except TypeError:
        raise TypeError(f"States must be hashable, got {states}") from None
    if distinct != len(states):
        raise ValueError(f"States must be distinct, got {states}")
    if START in states:
        raise ValueError("START is reserved for second-order chains, and can't be a state")


def _check_transition(transition: np.ndarray, states: tuple[Hashable, ...]) -> None:
    """Check a transition matrix is square, matches the states, and has rows summing to 1"""
    if transition.shape != (len(states), len(states)):
        raise ValueError(
            f"transition must have shape {(len(states), len(states))} for {len(states)} states, got {transition.shape}"
        )
    _check_sums_to_one(transition, "transition", states)


def _check_initial(initial: np.ndarray, states: tuple[Hashable, ...]) -> None:
    """Check an initial distribution matches the states and sums to 1"""
    if initial.shape != (len(states),):
        raise ValueError(f"initial must have shape {(len(states),)} for {len(states)} states, got {initial.shape}")
    _check_sums_to_one(initial, "initial", states)


def _check_sums_to_one(array: np.ndarray, name: str, states: tuple[Hashable, ...]) -> None:
    """Check each row of probabilities sums to 1"""
    sums = np.atleast_1d(array.sum(axis=-1))
    bad = np.flatnonzero(np.abs(sums - 1.0) > _ROW_SUM_TOLERANCE)
    if bad.size:
        where = "" if (array.ndim == 1) else f" (rows of {[states[idx] for idx in bad[:5]]})"
        raise ValueError(
            f"{name} probabilities must sum to 1, got sums {sums[bad[:5]].tolist()}{where}; "
            "pass normalize=True to rescale weights"
        )


def _check_nonzero_sums(sums: np.ndarray, name: str, states: tuple[Hashable, ...]) -> None:
    """Check rows to be normalized aren't all zero"""
    zero = np.flatnonzero(np.ravel(sums) == 0)
    if zero.size:
        where = "" if (sums.ndim == 1) else f" for states {[states[idx] for idx in zero[:5]]}"
        raise ValueError(f"{name} has all-zero probabilities{where}, which can't be normalized")


def _check_mapping_states(
    transitions: Mapping[Hashable, Mapping[Hashable, float]],
    index: Mapping[Hashable, int],
) -> None:
    """Check a mapping names only known states"""
    for current, row in transitions.items():
        _check_known(current, index)
        for next_state in row:
            _check_known(next_state, index)


def _check_rows_present(
    transitions: Mapping[Hashable, Mapping[Hashable, float]],
    states: tuple[Hashable, ...],
) -> None:
    """Check every state has a row of outgoing probabilities"""
    missing = [state for state in states if state not in transitions]
    if missing:
        raise ValueError(f"States {missing} have no transitions; every state needs a row")


def _check_row_present(first: Mapping[Hashable, Mapping[Hashable, float]], state: Hashable, name: str) -> None:
    """Check a second-order chain's initial state has a row in `first`"""
    if state not in first:
        raise ValueError(f"State {state!r} of initial has no row in {name}")


def _check_pairs_have_rows(
    lifted: Mapping[tuple[object, Hashable], Mapping[tuple[Hashable, Hashable], float]],
) -> None:
    """Check every pair a second-order walk can reach has a row in transitions"""
    missing = sorted({repr(pair) for row in lifted.values() for pair in row if pair not in lifted})
    if missing:
        raise ValueError(f"Pairs {missing} can be reached but have no row in transitions")


def _check_known(state: object, index: Mapping[Hashable, int]) -> None:
    """Check a state is one of the chain's"""
    try:
        known = state in index
    except TypeError:
        known = False
    if not known:
        raise KeyError(f"{state!r} isn't a state of the chain")


def _check_unique_stationary(num_closed_classes: int) -> None:
    """Check the chain has one closed class of states, so its stationary distribution is unique"""
    if num_closed_classes != 1:
        raise ValueError(
            f"The stationary distribution isn't unique (the chain has {num_closed_classes} closed classes of states, "
            "which it never leaves once entered); give the chain an initial distribution"
        )


def _check_uniforms(uniforms: np.ndarray) -> None:
    """Check uniforms are a 1-D array of values in [0, 1)"""
    if uniforms.ndim != 1:
        raise ValueError(f"uniforms must be 1-dimensional, got shape {uniforms.shape}")
    if np.any((uniforms < 0) | (uniforms >= 1)) or not np.all(np.isfinite(uniforms)):
        raise ValueError("uniforms must be in [0, 1)")


def _check_same_length(num_positions: int, values: list[object], name: str) -> None:
    """Check a per-position argument has one entry per uniform"""
    if len(values) != num_positions:
        raise ValueError(f"{name} needs one entry per uniform ({num_positions}), got {len(values)}")


def _check_lead(lead: object) -> None:
    """Check a lead is a non-negative int"""
    if isinstance(lead, bool) or not isinstance(lead, (int, np.integer)) or lead < 0:
        raise ValueError(f"lead must be an int >= 0, got {lead!r}")


def _check_steps(steps: Iterable[int]) -> None:
    """Check step counts are positive ints"""
    for step in steps:
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1:
            raise ValueError(f"steps must be ints >= 1, got {step!r}")
