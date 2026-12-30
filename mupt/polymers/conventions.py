"""
Connector conventions: what a repeat unit's free Connectors may bond to, and which way a chain runs through it

Each free Connector of a unit carries one integer marker, its linker marker (the map number of its "*" linker atom
in SMILES, e.g. [*:1]CC(c1ccccc1)[*:2]). Two rules turn those markers into chemistry:

* a compatibility rule gives the markers each marker may bond to; it's written onto each Connector's anchor markers,
  so the core Connector.bondable_with enforces it
* a traversal rule gives a unit's walks: (entry, exit) pairs of its free Connectors, along which a chain runs

A free Connector with no marker (an unnumbered "*" linker, e.g. [*]C) is a wildcard: it may bond a Connector with any
marker, so one cap like [*][H] fits every chain end. The core's bondable_with doesn't know wildcards, so pairing goes
through topology.bondable, and topology.pair_connectors prefers numbered connectors over wildcards when a group could
pair several ways. Rules see a wildcard's marker as WILDCARD (0): it has no partners and is on no walk
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from ..mupr.connection.connectors import Connector
from ..mupr.primitives.primitive import Primitive

from ._common import Marker, UnitLabel, Walk
from .exceptions import ConnectorError, ConventionError

WILDCARD: Marker = 0  # the marker a wildcard Connector (an unnumbered "*" linker) reads as; never a real marker


def free_connectors(unit: Primitive) -> tuple[Connector, ...]:
    """
    A unit's free Connectors, in hierarchy (atom) order, then in the order each atom's Connectors were attached

    Parameters
    ----------
    unit : Primitive
        The unit; may be an atom or a composite of atoms

    Returns
    -------
    connectors : tuple[Connector, ...]
        The unit's free Connectors; the same objects its atoms hold
    """
    return tuple(unit.connections.connectors_free)


#region Compatibility rules
class CompatibilityRule(ABC):
    """
    Which markers a marker may bond to

    Must be symmetric: if b is a partner of a, a is a partner of b. Subclasses should compare equal when they
    describe the same rule, so lexicons can compare conventions
    """
    @abstractmethod
    def partners(self, marker: Marker) -> frozenset[Marker]:
        """The markers a Connector with this marker may bond to"""
        ...


@dataclass(frozen=True)
class PairedMarkers(CompatibilityRule):
    """The default compatibility rule: odd marker m bonds to m + 1 and back (1 <-> 2, 3 <-> 4, 5 <-> 6, ...)"""
    def partners(self, marker: Marker) -> frozenset[Marker]:
        _check_marker(marker)
        partner = (marker + 1) if (marker % 2 == 1) else (marker - 1)

        return frozenset({partner})


class MarkerPairs(CompatibilityRule):
    """
    A compatibility rule given as an explicit table

    Parameters
    ----------
    pairs : Mapping[Marker, Iterable[Marker]]
        The partners of each marker; must be symmetric. A marker may be its own partner (e.g. {5: [5]})

    Raises
    ------
    ConventionError
        If the table isn't symmetric
    """
    def __init__(self, pairs: Mapping[Marker, Iterable[Marker]]) -> None:
        table = {marker: frozenset(partners) for marker, partners in pairs.items()}
        _check_pairs_table(table)
        self._table: Mapping[Marker, frozenset[Marker]] = MappingProxyType(table)

    def partners(self, marker: Marker) -> frozenset[Marker]:
        _check_marker(marker)
        _check_marker_in_table(marker, self._table)

        return self._table[marker]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MarkerPairs):
            return NotImplemented
        return dict(self._table) == dict(other._table)

    def __hash__(self) -> int:
        return hash(frozenset(self._table.items()))

    def __repr__(self) -> str:
        table = {marker: sorted(partners) for marker, partners in sorted(self._table.items())}
        return f"{type(self).__name__}({table})"


@dataclass(frozen=True)
class _FunctionCompatibility(CompatibilityRule):
    """A plain function used as a compatibility rule"""
    function: Callable[[Marker], Iterable[Marker]]

    def partners(self, marker: Marker) -> frozenset[Marker]:
        return frozenset(self.function(marker))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({_function_name(self.function)})"


#region Traversal rules
class TraversalRule(ABC):
    """
    The walks through one unit: (entry index, exit index) pairs into its free Connectors

    Rules get markers and return indices, so units with repeated markers still have well-defined walks
    """
    @abstractmethod
    def walks(self, markers: tuple[Marker, ...]) -> tuple[Walk, ...]:
        """The walks through a unit whose free Connectors carry these markers, in free_connectors order"""
        ...


@dataclass(frozen=True)
class OddToEven(TraversalRule):
    """
    The default traversal rule: a walk from each connector with an odd marker m to each connector with marker m + 1

    E.g. markers (1, 2) give ((0, 1),); (2, 1) give ((1, 0),); (1, 2, 2) give ((0, 1), (0, 2)); (1, 1) give ()
    """
    def walks(self, markers: tuple[Marker, ...]) -> tuple[Walk, ...]:
        return tuple(
            (entry, exit_)
            for entry, entry_marker in enumerate(markers)
            if entry_marker % 2 == 1
            for exit_, exit_marker in enumerate(markers)
            if exit_marker == entry_marker + 1
        )


@dataclass(frozen=True)
class EntryExit(TraversalRule):
    """
    A traversal rule from marker roles: a walk from every connector with an entry marker to every connector with an
    exit marker

    For chains whose junctions vary in width, which OddToEven can't describe (its walks run from m to m + 1 only, so
    one entry can't lead to exits with different markers). E.g. with entries {1, 4, 6} and exits {2, 3, 5},
    [*:1]Cc1cc([*:3])c([*:5])cc1 has the walks 1 -> 3 and 1 -> 5, and [*:4]c1ccc([*:2])cc1[*:6] has 4 -> 2 and 6 -> 2,
    so alternating them gives junctions of two bonds, then one.

    Markers in neither set are side connectors, on no walk. N.B.: on a ladder unit every entry walks to every exit, so
    strands aren't kept apart (1 -> 4 and 3 -> 2 as well); OddToEven keeps them apart

    Parameters
    ----------
    entries : Iterable[Marker]
        The markers of connectors a chain enters a unit through
    exits : Iterable[Marker]
        The markers of connectors a chain leaves a unit through; must share no marker with entries

    Raises
    ------
    TypeError, ConnectorError
        If a marker isn't an int >= 1
    ConventionError
        If a marker is both an entry and an exit
    """
    entries: frozenset[Marker]
    exits: frozenset[Marker]

    def __post_init__(self) -> None:
        for name in ("entries", "exits"):
            object.__setattr__(self, name, _as_marker_set(getattr(self, name), name))
        _check_entry_exit_disjoint(self.entries, self.exits)

    def walks(self, markers: tuple[Marker, ...]) -> tuple[Walk, ...]:
        return tuple(
            (entry, exit_)
            for entry, entry_marker in enumerate(markers)
            if entry_marker in self.entries
            for exit_, exit_marker in enumerate(markers)
            if exit_marker in self.exits
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(entries={sorted(self.entries)}, exits={sorted(self.exits)})"


@dataclass(frozen=True)
class _FunctionTraversal(TraversalRule):
    """A plain function used as a traversal rule"""
    function: Callable[[tuple[Marker, ...]], Iterable[Walk]]

    def walks(self, markers: tuple[Marker, ...]) -> tuple[Walk, ...]:
        return tuple(tuple(walk) for walk in self.function(markers))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({_function_name(self.function)})"


def is_wildcard(connector: Connector) -> bool:
    """Whether a free Connector is a wildcard: its linker has no marker (an unnumbered "*" in SMILES)"""
    return not connector.linker.markers


def connector_marker(connector: Connector) -> Marker:
    """
    A free Connector's one marker, or WILDCARD for a wildcard

    Raises
    ------
    ConnectorError
        If the Connector's linker has several markers
    """
    markers = connector.linker.markers
    if not markers:
        return WILDCARD
    if len(markers) != 1:
        raise ConnectorError(f"A free Connector needs at most one linker marker, got {sorted(markers)}")

    (marker,) = markers
    return marker


#region ConnectorConventions
type CompatibilityLike = CompatibilityRule | Callable[[Marker], Iterable[Marker]]
type TraversalLike = TraversalRule | Callable[[tuple[Marker, ...]], Iterable[Walk]]


@dataclass(frozen=True)
class ConnectorConventions:
    """
    The compatibility and traversal rules for every unit of a lexicon

    Parameters
    ----------
    compatibility : CompatibilityRule or Callable[[Marker], Iterable[Marker]], default PairedMarkers()
        Which markers each marker may bond to; a plain function is wrapped as a rule
    traversal : TraversalRule or Callable[[tuple[Marker, ...]], Iterable[Walk]], default OddToEven()
        The walks through a unit, from its markers; a plain function is wrapped as a rule
    traversal_overrides : Mapping[UnitLabel, TraversalRule or Callable], optional
        Traversal rules for particular units (e.g. an AA unit [*:1]...[*:1], which OddToEven gives no walks)
    """
    compatibility: CompatibilityLike = PairedMarkers()
    traversal: TraversalLike = OddToEven()
    traversal_overrides: Mapping[UnitLabel, TraversalLike] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_overrides(self.traversal_overrides)

        # N.B.: plain functions are wrapped, so rules can be compared, printed in errors, and validated
        object.__setattr__(self, "compatibility", _as_compatibility_rule(self.compatibility))
        object.__setattr__(self, "traversal", _as_traversal_rule(self.traversal))
        object.__setattr__(
            self,
            "traversal_overrides",
            MappingProxyType({
                label: _as_traversal_rule(rule)
                for label, rule in self.traversal_overrides.items()
            }),
        )

    def __hash__(self) -> int:
        return hash((self.compatibility, self.traversal, frozenset(self.traversal_overrides.items())))

    def markers(self, unit: Primitive) -> tuple[Marker, ...]:
        """
        The marker of each of a unit's free Connectors, in free_connectors order; WILDCARD for a wildcard

        Raises
        ------
        ConnectorError
            If a free Connector has several linker markers, or one that isn't an int >= 1
        """
        return tuple(
            _connector_marker(connector, idx, unit)
            for idx, connector in enumerate(free_connectors(unit))
        )

    def partners(self, marker: Marker) -> frozenset[Marker]:
        """The markers a Connector with this marker may bond to, per the compatibility rule"""
        partners = frozenset(self.compatibility.partners(marker))
        _check_partners(marker, partners, self.compatibility)

        return partners

    def apply_compatibility(self, unit: Primitive) -> Primitive:
        """
        Set each free Connector's anchor markers to the partners of its marker (none for a wildcard)

        Never mutates its argument (templates are shared): returns `unit` itself if every anchor already matches,
        and otherwise a copy with the anchors set. Linker markers are never changed

        Raises
        ------
        ConnectorError
            If a free Connector doesn't carry a valid marker
        ConventionError
            If the compatibility rule isn't symmetric over the unit's markers
        """
        ## 1) the anchor markers each free Connector should have
        markers = self.markers(unit)
        self._check_symmetric(markers, unit)
        # N.B.: a wildcard's anchor stays empty; topology.bondable matches it to any marker
        targets = [set() if (marker == WILDCARD) else set(self.partners(marker)) for marker in markers]

        if all(
            connector.anchor.markers == target
            for connector, target in zip(free_connectors(unit), targets)
        ):
            return unit

        ## 2) set them on a copy
        # N.B.: copy() keeps the hierarchy's atom order, and so the order of the free Connectors
        unit = unit.copy()
        for connector, target in zip(free_connectors(unit), targets, strict=True):
            connector.anchor.markers = target

        return unit

    def walks(self, label: UnitLabel, unit: Primitive) -> tuple[Walk, ...]:
        """
        The walks through a unit: (entry index, exit index) pairs into its free_connectors

        Uses the unit's traversal override, if it has one, and the traversal rule otherwise

        Raises
        ------
        ConventionError
            If a walk isn't a pair of distinct indices of free Connectors
        """
        rule = self.traversal_overrides.get(label, self.traversal)
        markers = self.markers(unit)
        walks = tuple(tuple(walk) for walk in rule.walks(markers))
        _check_walks(walks, markers, label, rule)

        return walks

    #region ConnectorConventions validation
    def _check_symmetric(self, markers: tuple[Marker, ...], unit: Primitive) -> None:
        """Check the compatibility rule is symmetric over the markers present on a unit"""
        for marker in sorted(set(markers) - {WILDCARD}):
            for partner in sorted(self.partners(marker)):
                if marker not in self.partners(partner):
                    raise ConventionError(
                        f"Compatibility rule {self.compatibility!r} isn't symmetric for unit {unit.label!r}: "
                        f"{partner} is a partner of {marker}, but {marker} isn't a partner of {partner}"
                    )


#region Module validation
def _check_marker(marker: Any) -> None:
    """Check a marker is an int (not a bool) and >= 1"""
    if isinstance(marker, bool) or not isinstance(marker, int):
        raise TypeError(f"Connector markers must be ints, not {type(marker).__name__} ({marker!r})")
    if marker < 1:
        raise ConnectorError(f"Connector markers must be >= 1, not {marker}")


def _as_marker_set(markers: Any, name: str) -> frozenset[Marker]:
    """A collection of markers as a frozenset, each marker checked"""
    if isinstance(markers, (str, bytes)) or not isinstance(markers, Iterable):
        raise TypeError(f"EntryExit {name} must be a collection of markers, not {type(markers).__name__} ({markers!r})")
    markers = frozenset(markers)
    for marker in markers:
        _check_marker(marker)

    return markers


def _check_entry_exit_disjoint(entries: frozenset[Marker], exits: frozenset[Marker]) -> None:
    """Check no marker is both an entry and an exit"""
    if shared := sorted(entries & exits):
        raise ConventionError(
            f"Marker(s) {shared} are both entries and exits (entries {sorted(entries)}, exits {sorted(exits)}); "
            "each marker has one role"
        )


def _check_marker_in_table(marker: Marker, table: Mapping[Marker, frozenset[Marker]]) -> None:
    """Check a marker has an entry in a MarkerPairs table"""
    if marker not in table:
        raise ConventionError(f"Marker {marker} has no partners in MarkerPairs; markers with partners: {sorted(table)}")


def _check_pairs_table(table: Mapping[Marker, frozenset[Marker]]) -> None:
    """Check a MarkerPairs table holds valid markers and is symmetric"""
    for marker, partners in table.items():
        _check_marker(marker)
        for partner in partners:
            _check_marker(partner)
            if marker not in table.get(partner, frozenset()):
                raise ConventionError(
                    f"MarkerPairs must be symmetric: {partner} is a partner of {marker}, "
                    f"but {marker} isn't a partner of {partner}"
                )


def _check_partners(marker: Marker, partners: frozenset[Marker], rule: CompatibilityRule) -> None:
    """Check every partner a compatibility rule gives is a valid marker"""
    for partner in partners:
        try:
            _check_marker(partner)
        except (TypeError, ConnectorError) as error:
            raise ConventionError(
                f"Compatibility rule {rule!r} gave an invalid partner of marker {marker}: {error}"
            ) from None


def _check_overrides(overrides: Any) -> None:
    """Check traversal overrides are a mapping keyed by unit label"""
    if not isinstance(overrides, Mapping):
        raise TypeError(f"traversal_overrides must be a mapping of unit label to rule, not {type(overrides).__name__}")
    for label in overrides:
        if not isinstance(label, str):
            raise TypeError(f"traversal_overrides keys must be unit labels (str), not {type(label).__name__}")


def _check_walks(
    walks: tuple[tuple, ...],
    markers: tuple[Marker, ...],
    label: UnitLabel,
    rule: TraversalRule,
) -> None:
    """Check every walk is a pair of distinct indices into a unit's free Connectors"""
    num_connectors = len(markers)
    for walk in walks:
        if (len(walk) != 2) or not all(
            isinstance(idx, int) and not isinstance(idx, bool) for idx in walk
        ):
            raise ConventionError(
                f"Traversal rule {rule!r} gave {walk!r} for unit {label!r}; walks are (entry, exit) index pairs"
            )

        entry, exit_ = walk
        if not ((0 <= entry < num_connectors) and (0 <= exit_ < num_connectors)):
            raise ConventionError(
                f"Traversal rule {rule!r} gave walk {walk!r} for unit {label!r}, which has {num_connectors} free "
                f"Connectors (markers {markers}); indices must be in range(0, {num_connectors})"
            )
        if entry == exit_:
            raise ConventionError(
                f"Traversal rule {rule!r} gave walk {walk!r} for unit {label!r}; a walk's entry and exit must differ"
            )


def _connector_marker(connector: Connector, idx: int, unit: Primitive) -> Marker:
    """The single linker marker of a free Connector, checked; WILDCARD for a wildcard"""
    markers = connector.linker.markers
    if not markers:
        return WILDCARD
    if len(markers) != 1:
        raise ConnectorError(
            f"Free Connector {idx} of unit {unit.label!r} has linker markers {markers}; each free Connector needs "
            "one integer marker (e.g. from a linker map number in SMILES like [*:1]CC[*:2]), or none for a wildcard"
        )

    (marker,) = markers
    try:
        _check_marker(marker)
    except (TypeError, ConnectorError) as error:
        raise ConnectorError(f"Free Connector {idx} of unit {unit.label!r}: {error}") from None

    return marker


#region Rule normalization
def _as_compatibility_rule(rule: Any) -> CompatibilityRule:
    """A compatibility rule, wrapping a plain function"""
    if isinstance(rule, CompatibilityRule):
        return rule
    if callable(rule):
        return _FunctionCompatibility(rule)
    raise TypeError(f"compatibility must be a CompatibilityRule or a function, not {type(rule).__name__}")


def _as_traversal_rule(rule: Any) -> TraversalRule:
    """A traversal rule, wrapping a plain function"""
    if isinstance(rule, TraversalRule):
        return rule
    if callable(rule):
        return _FunctionTraversal(rule)
    raise TypeError(f"traversal must be a TraversalRule or a function, not {type(rule).__name__}")


def _function_name(function: Callable) -> str:
    """A function's qualified name, for reprs"""
    return getattr(function, "__qualname__", repr(function))


#region Defaults
DEFAULT_CONNECTOR_CONVENTIONS = ConnectorConventions()
