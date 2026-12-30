"""
Helpers the generators share: reading a unit's walk entries and exits, planning end groups, and checking that a
composite's connector selectors can pick something

A unit's sides are its distinct walk entries and exits (see ConnectorConventions.walks): a chain runs into a unit
through its entries and out through its exits, and a tree attaches a unit to its parent through its entry and grows
on its exits. End groups are planned once, at construction, so generation never searches: each group of a unit's
open connectors that a selector picks (see topology.group_sites), and how the selector's end group bonds it (see
topology.pair_connectors, with partial=True)
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple, Optional

from ...mupr.primitives.primitive import Primitive

from .._common import ConnectorSelector, Marker, UnitLabel, Walk
from ..conventions import WILDCARD, connector_marker, free_connectors
from ..exceptions import ConventionError
from ..isomers.keys import UnitKey
from ..lexicon import UnitEntry
from ..topology import _as_tuple, _check_selectors, group_sites, pair_connectors
from .base import SimpleGenerator, TopologyGenerator, _check_label_types

type UnitLike = str | Primitive | UnitEntry


class _Cap(NamedTuple):
    """One end group on one group of a unit's open connectors: which cap, and how it bonds"""
    selector: ConnectorSelector
    key: UnitKey
    bonds: tuple[tuple[int, int], ...]  # (unit connector index, cap connector index) per bond, in group order
    leftovers: tuple[int, ...]  # the cap's other connectors, which stay free (a chain's new ends)


#region Sides
def _walk_sides(key: UnitKey, walks: Iterable[Walk]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """
    A key's entries and exits: its distinct walk entries and exits, in walk order, as indices into its free connectors

    Raises
    ------
    ConventionError
        If a connector is both an entry and an exit, since it would be bonded twice
    """
    walks = tuple(walks)
    entries, exits = _distinct(entry for entry, _ in walks), _distinct(exit_ for _, exit_ in walks)
    _check_disjoint_sides(key, entries, exits)

    return entries, exits


#region End groups
def _plan_caps(
    key: UnitKey,
    idxs: Sequence[int],
    end_groups: Mapping[ConnectorSelector, UnitLabel],
    template: Callable[[UnitKey], Primitive],
    where: str,
) -> tuple[_Cap, ...]:
    """
    The end groups on some open connectors of a key: each group of them a selector picks, and how that selector's end
    group bonds it

    Parameters
    ----------
    key : UnitKey
        The unit the connectors belong to
    idxs : Sequence[int]
        The open connectors, as indices into the key's free connectors, in order
    end_groups : Mapping[ConnectorSelector, UnitLabel]
        Which end group bonds which connectors, by connector selector
    template : Callable[[UnitKey], Primitive]
        The template of a key (the unit's, and each end group's)
    where : str
        Where the connectors are, for messages, e.g. "the start of UnitKey('A')"

    Raises
    ------
    ConventionError
        If a selector picks an incomplete or ambiguous group, or an end group can't bond its group in exactly one way,
        naming where and the selector
    """
    connectors = free_connectors(template(key))
    sites, markers = [(0, idx) for idx in idxs], [connector_marker(connectors[idx]) for idx in idxs]
    try:
        groups = group_sites(sites, markers, end_groups)
    except ConventionError as error:
        raise ConventionError(f"Can't pick the end groups at {where}: {error}") from error

    caps = []
    for selector, group in groups:
        cap_key = UnitKey(end_groups[selector])
        cap_connectors = free_connectors(template(cap_key))
        group_idxs = tuple(idx for _, idx in group)
        try:
            pairs = pair_connectors([connectors[idx] for idx in group_idxs], cap_connectors, partial=True)
        except ConventionError as error:
            raise ConventionError(
                f"The end group {selector!r}: {cap_key.label!r} can't cap connector(s) {list(group_idxs)} at "
                f"{where}: {error}"
            ) from error

        bonds = tuple((group_idxs[i], j) for i, j in pairs)
        bonded = {j for _, j in bonds}
        leftovers = tuple(k for k in range(len(cap_connectors)) if k not in bonded)
        caps.append(_Cap(selector, cap_key, bonds, leftovers))

    return tuple(caps)


#region Formatting
def _distinct(indices: Iterable[int]) -> tuple[int, ...]:
    """Indices without repeats, in first-seen order"""
    return tuple(dict.fromkeys(indices))


def _count(items: Sequence, singular: str, plural: Optional[str] = None) -> str:
    """E.g. "2 exits", "1 entry\""""
    return f"{len(items)} {singular if len(items) == 1 else (plural or singular + 's')}"


def _shown(markers: Iterable[Marker]) -> list:
    """Distinct markers for messages, sorted, with a wildcard shown as '*'"""
    markers = set(markers)
    return sorted(marker for marker in markers if marker != WILDCARD) + (["*"] if WILDCARD in markers else [])


#region Shared validation
def _check_selectors_can_pick(
    selectors: Iterable[ConnectorSelector],
    generator: TopologyGenerator,
    what: str,
    whose: str,
) -> None:
    """
    Require each connector selector to be able to pick some connector of a simple generator's units

    A selector can pick something only if every one of its markers is carried by some unit of the generator's lexicon,
    so one that can't is a typo. Composite generators don't expose their units' markers, so they aren't checked, and
    a simple generator's draws may still leave a selector nothing to pick (e.g. a random sequence with no unit of its
    marker), which isn't an error

    Raises
    ------
    ConventionError
        If a selector has a marker no unit of a simple generator carries, naming `what` selectors and `whose` units
    """
    if not isinstance(generator, SimpleGenerator):
        return
    markers = {
        connector_marker(connector)
        for key in generator.keys
        for connector in free_connectors(generator.template(key))
    }
    if unpickable := [selector for selector in selectors if not set(_as_tuple(selector)) <= markers]:
        raise ConventionError(
            f"{what} selector(s) {unpickable} can never pick a connector of {whose}, whose units carry marker(s) "
            f"{_shown(markers)}; check the selectors for a typo"
        )


def _check_end_groups(end_groups: object, lexicon: Mapping[UnitLabel, object]) -> None:
    """Require a mapping of valid connector selectors to labels of the lexicon"""
    if not isinstance(end_groups, Mapping):
        raise TypeError(
            f"End groups must be a mapping of connector selector to unit label, got {type(end_groups).__name__}"
        )
    _check_selectors(end_groups)
    _check_label_types(end_groups.values(), "End groups")
    if unknown := sorted({label for label in end_groups.values() if label not in lexicon}, key=repr):
        raise ValueError(
            f"End group(s) {unknown} aren't in the lexicon {list(lexicon)}; add each end group's unit to it"
        )


def _check_no_axes(lexicon: Mapping[UnitLabel, object], labels: Iterable[UnitLabel], what: str, why: str) -> None:
    """Require the named units not to be UnitEntries with isomerism axes, since the generator looks up their one isomer"""
    if bad := {
        label: list(unit.axes) for label in labels
        if isinstance(unit := lexicon[label], UnitEntry) and unit.axes
    }:
        raise ValueError(
            f"{what} {sorted(bad)} carry isomerism axes {bad}; {why}. Give each one as a SMILES, a Primitive, or a "
            "UnitEntry without axes"
        )


def _check_disjoint_sides(key: UnitKey, entries: tuple[int, ...], exits: tuple[int, ...]) -> None:
    """Require no connector to be both an entry and an exit, since it would be bonded twice"""
    if shared := sorted(set(entries) & set(exits)):
        raise ConventionError(
            f"Connector(s) {shared} of {key!r} are both a walk entry and a walk exit (entries {entries}, exits "
            f"{exits}); they would be bonded twice"
        )
