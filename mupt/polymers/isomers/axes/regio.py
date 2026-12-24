"""
Regiochemistry: which way round a unit sits in the chain, as user-defined swaps of its connector markers

A MarkerSwap axis offers a unit its unswapped form and one variant per named swap. Each swap exchanges the markers of
some pairs of free Connectors, e.g. {"swapped": (1, 2)} for styrene, or {"swapped": {(1, 2), (3, 4)}} for a ladder
unit whose two strands reverse together. Applying a variant only permutes markers: the walks through the unit, and
which Connectors may bond, then change through the conventions (see conventions). Coordinates never change.

The axis has no notion of head or tail and infers nothing: what a swap means chemically is up to whoever defines it.
A swap on a symmetric unit (ethylene's (1, 2)) is allowed, and gives two templates of the same molecule.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final

from ....mupr.primitives.primitive import Primitive

from ..._common import AxisName, Marker
from ...conventions import ConnectorConventions, free_connectors
from ...exceptions import ConventionError, IsomerValueError
from .base import IsomerismAxis

if TYPE_CHECKING:
    from ...lexicon.entry import UnitEntry

type SwapName = str
type MarkerPair = tuple[Marker, Marker]
type SwapLike = MarkerPair | Iterable[MarkerPair]  # (1, 2), or {(1, 2), (3, 4)}
type Swap = frozenset[MarkerPair]  # normalized: each pair as (low, high)

UNSWAPPED: Final[SwapName] = "unswapped"


#region MarkerSwap
@dataclass(frozen=True)
class MarkerSwap(IsomerismAxis[SwapName]):
    """
    A unit's regiochemistry: unswapped, or one of the given marker swaps

    Each swap exchanges the markers of some pairs of free Connectors, e.g. {"swapped": (1, 2)}; applying it permutes
    the unit's connector markers, so its walks and bonding change through the conventions. Applies to a unit only if
    every marker named by every swap is on one of its free Connectors

    Parameters
    ----------
    swaps : Mapping[SwapName, SwapLike]
        Each variant's name and the marker pairs it exchanges: one pair (1, 2), or several disjoint pairs
        {(1, 2), (3, 4)}. Normalized (sorted by name, each pair as (low, high)), so equal definitions compare and hash
        equal

    Raises
    ------
    TypeError, ValueError
        If the swaps aren't well-formed (see the module's validation functions)
    """
    swaps: tuple[tuple[SwapName, Swap], ...]
    name: ClassVar[AxisName] = "regiochemistry"
    order: ClassVar[int] = 0
    UNSWAPPED: ClassVar[SwapName] = UNSWAPPED

    def __post_init__(self) -> None:
        object.__setattr__(self, "swaps", _normalized_swaps(self.swaps))

    @property
    def variants(self) -> tuple[SwapName, ...]:
        """The values of this axis: UNSWAPPED, then the swap names in sorted order"""
        return (UNSWAPPED, *(name for name, _ in self.swaps))

    def permutation(self, variant: SwapName) -> dict[Marker, Marker]:
        """
        The markers a variant exchanges, both ways (marker -> marker); empty for UNSWAPPED

        Raises
        ------
        IsomerValueError
            If the variant isn't one of this axis's
        """
        self._check_variant(variant)
        pairs = dict(self.swaps).get(variant, frozenset())

        return {
            marker: partner
            for low, high in sorted(pairs)
            for marker, partner in ((low, high), (high, low))
        }

    def domain(self, entry: "UnitEntry") -> tuple[SwapName, ...]:
        ## 1) the axis applies only if every swap fits the unit (all or nothing)
        markers = set(entry.conventions.markers(entry.primitive))
        named = {marker for _, pairs in self.swaps for pair in pairs for marker in pair}
        if not (named <= markers):
            return ()

        ## 2) every swapped form must have valid walks
        for variant in self.variants[1:]:
            swapped = swap_markers(entry.primitive, self.permutation(variant), entry.conventions)
            self._check_walks(entry, variant, swapped)

        return self.variants

    def apply(self, unit: Primitive, value: SwapName, entry: "UnitEntry") -> Primitive:
        self._check_variant(value)
        if value == UNSWAPPED:
            return unit

        # N.B.: permutes whatever markers `unit` carries, so doesn't rely on running first
        return swap_markers(unit, self.permutation(value), entry.conventions)

    def coerce(self, value: object) -> SwapName:
        """
        Accepts any str, as a variant name; anything else raises IsomerValueError

        Whether the name is one of a unit's variants is left to the unit's domain, as for every axis: resolving an
        unknown name raises, listing the unit's variants, and a query with it matches nothing. So a lexicon-wide query
        for a variant only some units' axes define (e.g. get_keys(regiochemistry="a") when another unit's swaps are
        named "b") matches those units, rather than raising for the others
        """
        _check_variant_type(value, self.variants)
        return value

    def __repr__(self) -> str:
        swaps = {name: sorted(pairs) for name, pairs in self.swaps}
        return f"{type(self).__name__}(swaps={swaps})"

    #region MarkerSwap validation
    def _check_variant(self, value: object) -> None:
        """Check a value is one of this axis's variants"""
        if not (isinstance(value, str) and value in self.variants):
            raise IsomerValueError(
                f"{value!r} isn't a value of axis {self.name!r}; allowed: {list(self.variants)}"
            )

    def _check_walks(self, entry: "UnitEntry", variant: SwapName, swapped: Primitive) -> None:
        """Check a swapped form of a unit has valid walks under the entry's conventions"""
        try:
            entry.conventions.walks(entry.label, swapped)
        except ConventionError as error:
            raise ConventionError(
                f"Swap {variant!r} ({sorted(dict(self.swaps)[variant])}) leaves unit {entry.label!r} without valid "
                f"walks: {error}"
            ) from error


def _check_variant_type(value: object, variants: tuple[SwapName, ...]) -> None:
    """Check a value could name a variant: it's a str"""
    if not isinstance(value, str):
        raise IsomerValueError(
            f"{value!r} isn't a value of axis {MarkerSwap.name!r}; values are variant names (str), e.g. "
            f"{list(variants)}"
        )


#region Swapping markers
def swap_markers(unit: Primitive, permutation: Mapping[Marker, Marker], conventions: ConnectorConventions) -> Primitive:
    """
    A copy of a unit with each free Connector's marker m replaced by permutation.get(m, m), and its anchor markers set
    to the partners of the new marker

    Swaps by marker value, not Connector index, so units with repeated markers behave predictably. Coordinates, atom
    order and free_connectors order are kept, and `unit` is never mutated

    Parameters
    ----------
    unit : Primitive
        The unit
    permutation : Mapping[Marker, Marker]
        The new marker of each marker that changes
    conventions : ConnectorConventions
        Give each new marker's partners

    Returns
    -------
    unit : Primitive
        `unit` itself if no marker changes, otherwise a copy with the markers permuted
    """
    markers = conventions.markers(unit)
    if all(permutation.get(marker, marker) == marker for marker in markers):
        return unit

    # N.B.: copy() keeps the hierarchy's atom order, and so the order of the free Connectors
    swapped = unit.copy()
    for connector, marker in zip(free_connectors(swapped), markers, strict=True):
        new = permutation.get(marker, marker)
        connector.linker.markers = {new}
        connector.anchor.markers = set(conventions.partners(new))

    return swapped


#region Normalizing swaps
def _normalized_swaps(swaps: object) -> tuple[tuple[SwapName, Swap], ...]:
    """Swaps sorted by name, each a frozenset of (low, high) pairs; checked"""
    if isinstance(swaps, tuple) and all(isinstance(item, tuple) and len(item) == 2 for item in swaps):
        swaps = dict(swaps)  # N.B.: already normalized (e.g. dataclasses.replace), or given as (name, swap) items
    _check_swaps_mapping(swaps)

    normalized = {}
    for name, swap in swaps.items():
        _check_swap_name(name)
        normalized[name] = _normalized_swap(name, swap)
    _check_distinct_swaps(normalized)

    return tuple(sorted(normalized.items()))


def _normalized_swap(name: SwapName, swap: object) -> Swap:
    """One swap as a frozenset of (low, high) pairs; checked"""
    pairs = [swap] if _is_one_pair(swap) else _pairs_of(name, swap)
    for pair in pairs:
        _check_pair(name, pair)
    normalized = frozenset((min(pair), max(pair)) for pair in pairs)
    _check_disjoint(name, normalized, num_given=len(pairs))

    return normalized


def _is_one_pair(swap: object) -> bool:
    """Whether a swap was given as a single pair, e.g. (1, 2), rather than a collection of pairs"""
    return isinstance(swap, tuple) and (len(swap) == 2) and not any(isinstance(item, tuple) for item in swap)


def _pairs_of(name: SwapName, swap: object) -> list[object]:
    """The pairs of a swap given as a collection of pairs; checked"""
    if isinstance(swap, (str, bytes, Mapping)) or not isinstance(swap, Iterable):
        raise TypeError(f"Swap {name!r} must be a marker pair (1, 2) or a collection of pairs, not {swap!r}")
    pairs = list(swap)
    if not pairs:
        raise ValueError(f"Swap {name!r} has no marker pairs; the unswapped variant is always present")

    return pairs


#region Swap validation
def _check_swaps_mapping(swaps: object) -> None:
    """Check swaps are a non-empty mapping of names to swaps"""
    if not isinstance(swaps, Mapping):
        raise TypeError(f"swaps must be a mapping of variant names to marker swaps, not {type(swaps).__name__}")
    if not swaps:
        raise ValueError("Give at least one swap, e.g. {'swapped': (1, 2)}")


def _check_swap_name(name: object) -> None:
    """Check a swap's name is a non-empty str, other than UNSWAPPED"""
    if not isinstance(name, str):
        raise TypeError(f"Swap names must be str, not {type(name).__name__} ({name!r})")
    if not name:
        raise ValueError("Swap names must not be empty")
    if name == UNSWAPPED:
        raise ValueError(f"{UNSWAPPED!r} is the variant without swaps, and can't name a swap")


def _check_pair(name: SwapName, pair: object) -> None:
    """Check a marker pair is a tuple of two different markers (ints >= 1, not bools)"""
    if not (isinstance(pair, tuple) and len(pair) == 2):
        raise TypeError(f"Swap {name!r}: marker pairs must be 2-tuples like (1, 2), not {pair!r}")
    for marker in pair:
        if isinstance(marker, bool) or not isinstance(marker, int):
            raise TypeError(f"Swap {name!r}: markers must be ints, not {type(marker).__name__} ({marker!r})")
        if marker < 1:
            raise ValueError(f"Swap {name!r}: markers must be >= 1, not {marker}")
    if pair[0] == pair[1]:
        raise ValueError(f"Swap {name!r}: pair {pair} exchanges a marker with itself")


def _check_disjoint(name: SwapName, pairs: Swap, num_given: int) -> None:
    """Check no marker appears twice within a swap (so it's a well-defined permutation)"""
    markers = [marker for pair in pairs for marker in pair]
    if (len(pairs) != num_given) or (len(set(markers)) != len(markers)):
        raise ValueError(f"Swap {name!r}: each marker may appear only once, got pairs {sorted(pairs)}")


def _check_distinct_swaps(swaps: Mapping[SwapName, Swap]) -> None:
    """Check no two swaps exchange the same pairs (one variant under two names)"""
    seen: dict[Swap, SwapName] = {}
    for name, pairs in swaps.items():
        if pairs in seen:
            raise ValueError(f"Swaps {seen[pairs]!r} and {name!r} exchange the same pairs {sorted(pairs)}")
        seen[pairs] = name
