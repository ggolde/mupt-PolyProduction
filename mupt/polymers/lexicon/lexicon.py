"""The lexicon: every repeat unit of a system, the isomers of each, and their templates, queried by keyword"""

from collections.abc import Iterable, Iterator, Mapping
from keyword import iskeyword
from typing import ClassVar, Optional

from ...mupr.primitives.primitive import Primitive

from .._common import AxisName, UnitLabel, Walk
from ..conventions import DEFAULT_CONNECTOR_CONVENTIONS, WILDCARD, ConnectorConventions
from ..exceptions import (
    AmbiguousIsomerError,
    ConventionError,
    LexiconError,
    NoMatchingIsomerError,
    UnknownAxisError,
    UnknownUnitError,
)
from ..isomers.axes.base import IsomerismAxis
from ..isomers.keys import UnitKey
from .entry import UnitEntry


#region Lexicon
class Lexicon:
    """
    The templates for every isomer of every unit, queried by unit label and axis values

    Human-facing queries take keyword values, with omitted axes as wildcards:
    `lexicon.get_template(unit="sty", tacticity="+")`. Internal code looks templates up by exact key:
    `lexicon[UnitKey("sty", IsomerSpec.of(tacticity=StereoSense.PLUS))]`

    Templates are shared and must not be mutated; copy one before changing it

    Parameters
    ----------
    entries : Iterable[UnitEntry]
        The units; the lexicon takes ownership of them (from_units copies UnitEntry instances it's given)
    conventions : ConnectorConventions, default DEFAULT_CONNECTOR_CONVENTIONS
        The connector conventions every unit must use, so units that bond to each other share one compatibility rule
    """
    RESERVED: ClassVar[frozenset[str]] = frozenset({"unit", "component"})  # query keywords that aren't axis names

    def __init__(
        self,
        entries: Iterable[UnitEntry],
        *,
        conventions: ConnectorConventions = DEFAULT_CONNECTOR_CONVENTIONS,
    ) -> None:
        entries = tuple(entries)
        _check_conventions(conventions)
        _check_entries(entries)
        _check_unique_labels(entries)
        _check_entry_conventions(entries, conventions)

        self._conventions = conventions
        self._entries: dict[UnitLabel, UnitEntry] = {entry.label: entry for entry in entries}
        self._check_markers_and_walks()
        _check_axis_names(self._axes_by_name(), self.RESERVED)

    @classmethod
    def from_units(
        cls,
        units: Mapping[UnitLabel, UnitEntry | str | Primitive],
        axes: Optional[Mapping[UnitLabel, Iterable[IsomerismAxis]]] = None,
        *,
        conventions: ConnectorConventions = DEFAULT_CONNECTOR_CONVENTIONS,
        embed_random_seed: int = 0,
    ) -> "Lexicon":
        """
        A lexicon of units given as SMILES, Primitives, or UnitEntries, optionally with isomerism axes

        Parameters
        ----------
        units : Mapping[UnitLabel, UnitEntry | str | Primitive]
            Each unit by label. SMILES and Primitives become new entries with these conventions and seed; a UnitEntry
            (whose label must match its key) is copied, so adding axes never reaches the caller's object
        axes : Mapping[UnitLabel, Iterable[IsomerismAxis]], optional
            Axes to add to each unit (see add_axes)
        conventions : ConnectorConventions, default DEFAULT_CONNECTOR_CONVENTIONS
            The connector conventions of every unit
        embed_random_seed : int, default 0
            Seed for the entries created here
        """
        entries = []
        for label, unit in units.items():
            if isinstance(unit, UnitEntry):
                _check_entry_label(label, unit)
                entries.append(unit.copy())
            else:
                entries.append(UnitEntry.from_unit(
                    label,
                    unit,
                    conventions=conventions,
                    embed_random_seed=embed_random_seed,
                ))

        lexicon = cls(entries, conventions=conventions)
        if axes:
            lexicon.add_axes(axes)

        return lexicon

    @property
    def conventions(self) -> ConnectorConventions:
        """The connector conventions every unit uses; generators read them to chain units"""
        return self._conventions

    # Human-facing
    def entry(self, unit: UnitLabel) -> UnitEntry:
        """
        One unit's entry

        Raises
        ------
        UnknownUnitError
            If there is no such unit (the message lists the units)
        """
        self._check_known_unit(unit)
        return self._entries[unit]

    def add_axes(self, axes: Mapping[UnitLabel, Iterable[IsomerismAxis]]) -> None:
        """
        Add isomerism axes to units, in place (see UnitEntry.add_axes)

        Every check runs before any unit changes, so a failing call leaves the lexicon as it was

        Raises
        ------
        UnknownUnitError
            If a unit isn't in the lexicon
        LexiconError
            If a unit's templates were already built, an axis name is reserved or not an identifier,
            or one name would mean two axis types
        """
        axes = {label: tuple(unit_axes) for label, unit_axes in axes.items()}
        for label, unit_axes in axes.items():
            self._check_known_unit(label)
            _check_axis_types(unit_axes, label)
        self._check_not_built(axes)

        # check names across the lexicon as it would be, before any entry changes
        candidates = self._axes_by_name()
        for unit_axes in axes.values():
            for axis in unit_axes:
                candidates.setdefault(axis.name, []).append(axis)
        _check_axis_names(candidates, self.RESERVED)

        for label, unit_axes in axes.items():
            self._entries[label].add_axes(unit_axes)

    def get_keys(self, unit: Optional[UnitLabel] = None, **query: object) -> list[UnitKey]:
        """The key of every isomer matching a query; omitted axes are wildcards, and unit=None searches every unit"""
        return list(self._match(unit, query))

    def get_key(self, unit: UnitLabel, **query: object) -> UnitKey:
        """
        The key of the one isomer of a unit matching a query

        Raises
        ------
        NoMatchingIsomerError
            If no isomer matches
        AmbiguousIsomerError
            If several do (the message lists them, and the axes still free)
        """
        return self._one(unit, query)

    def get_templates(self, unit: Optional[UnitLabel] = None, **query: object) -> dict[UnitKey, Primitive]:
        """The (shared) template of every isomer matching a query, by key; built on first request"""
        return {key: self[key] for key in self._match(unit, query)}

    def get_template(self, unit: Optional[UnitLabel] = None, **query: object) -> Primitive:
        """
        The (shared) template of the one isomer matching a query; built on first request

        Raises
        ------
        NoMatchingIsomerError
            If no isomer matches
        AmbiguousIsomerError
            If several do (the message lists them, and the axes still free)
        """
        return self[self._one(unit, query)]

    # Internal
    def __getitem__(self, key: UnitKey) -> Primitive:
        """
        The (shared) template of an exact key, built on first request

        The key's isomer must name a value for every axis of its unit (see UnitEntry.resolve)
        """
        _check_key(key)
        return self.entry(key.label).template(key.isomer)

    def walks(self, key: UnitKey) -> tuple[Walk, ...]:
        """
        The walks of an exact key's template: (entry, exit) pairs of indices into free_connectors(template)

        Unlike UnitEntry.walks, which describe the base Primitive, these follow the template after its axes were
        applied, e.g. after a regio swap moved markers between connectors
        """
        return self._conventions.walks(key.label, self[key])

    def build_all(self) -> None:
        """Build (and cache) the template of every isomer of every unit, so e.g. embedding failures surface now"""
        for entry in self._entries.values():
            entry.build_all()

    def __contains__(self, unit: object) -> bool:
        return unit in self._entries

    def __iter__(self) -> Iterator[UnitLabel]:
        return iter(self._entries)

    def __repr__(self) -> str:
        units = []
        for label, entry in self._entries.items():
            num_isomers = sum(1 for _ in entry.isomers())
            axes = f" [{', '.join(entry.axes)}]" if entry.axes else ""
            units.append(f"{label}: {num_isomers} isomer{'s' if num_isomers != 1 else ''}{axes}")

        return f"{type(self).__name__}({', '.join(units)})"

    # Matching
    def _match(self, unit: Optional[UnitLabel], query: Mapping[AxisName, object]) -> Iterator[UnitKey]:
        """
        Keys of every isomer matching a query: the one matcher behind every get_* method

        With a unit named, every query axis must be one of its axes. With unit=None every unit is searched, and units
        without a query axis just don't match; an axis no unit has raises, since it's probably a typo
        """
        if unit is not None:
            for isomer in self.entry(unit).match(**query):
                yield UnitKey(unit, isomer)
            return

        self._check_axes_exist(query)
        for label, entry in self._entries.items():
            if all(name in entry.axes for name in query):
                for isomer in entry.match(**query):
                    yield UnitKey(label, isomer)

    def _one(self, unit: Optional[UnitLabel], query: Mapping[AxisName, object]) -> UnitKey:
        """The single key matching a query"""
        keys = list(self._match(unit, query))
        self._check_one_match(keys, unit, query)

        return keys[0]

    def _axes_by_name(self) -> dict[AxisName, list[IsomerismAxis]]:
        """Every axis of every unit, grouped by name"""
        by_name: dict[AxisName, list[IsomerismAxis]] = {}
        for entry in self._entries.values():
            for name, axis in entry.axes.items():
                by_name.setdefault(name, []).append(axis)

        return by_name

    #region Lexicon validation (instance)
    def _check_known_unit(self, unit: object) -> None:
        """Check a unit is in the lexicon"""
        if unit not in self._entries:
            raise UnknownUnitError(f"No unit {unit!r} in the lexicon; its units are {list(self._entries)}")

    def _check_not_built(self, axes: Mapping[UnitLabel, tuple[IsomerismAxis, ...]]) -> None:
        """Check no unit getting axes has built templates yet"""
        if (built := [label for label, unit_axes in axes.items() if unit_axes and self._entries[label].built]):
            raise LexiconError(
                f"Can't add axes to units {built} after their templates were built; add every axis before building"
            )

    def _check_axes_exist(self, query: Mapping[AxisName, object]) -> None:
        """Check every query axis is an axis of some unit"""
        known = self._axes_by_name()
        if (unknown := [name for name in query if name not in known]):
            raise UnknownAxisError(
                f"No unit in the lexicon has axes {unknown}; the lexicon's axes are {sorted(known) or 'none'}"
            )

    def _check_one_match(self, keys: list[UnitKey], unit: Optional[UnitLabel], query: Mapping[AxisName, object]) -> None:
        """Check a query matched exactly one isomer"""
        described = f"unit={unit!r}, {dict(query)}" if (unit is not None) else f"{dict(query)}"
        if not keys:
            raise NoMatchingIsomerError(f"No isomer matches {described}")
        if len(keys) > 1:
            matches = ", ".join(f"{key.label} {key.isomer!r}" for key in keys)
            free = sorted({name for key in keys for name in key.isomer if name not in query})
            units = sorted({key.label for key in keys})
            raise AmbiguousIsomerError(
                f"{len(keys)} isomers match {described}: {matches}; still free: "
                f"{'the unit ' + str(units) + ', ' if len(units) > 1 else ''}axes {free}"
            )

    def _check_markers_and_walks(self) -> None:
        """Check the compatibility rule is symmetric over every marker in the lexicon, and every unit's walks are valid"""
        markers = sorted({
            marker
            for entry in self._entries.values()
            for marker in self._conventions.markers(entry.primitive)
            if marker != WILDCARD  # N.B.: a wildcard has no partners to check
        })
        for marker in markers:
            for partner in self._conventions.partners(marker):
                if marker not in self._conventions.partners(partner):
                    raise ConventionError(
                        f"Compatibility rule {self._conventions.compatibility!r} isn't symmetric over the lexicon's "
                        f"markers {markers}: {partner} is a partner of {marker}, but not the reverse"
                    )

        for entry in self._entries.values():
            entry.walks  # N.B.: computed (and validated) by the conventions on first access


#region Lexicon validation
def _check_conventions(conventions: object) -> None:
    """Check conventions are a ConnectorConventions"""
    if not isinstance(conventions, ConnectorConventions):
        raise TypeError(f"conventions must be a ConnectorConventions, not {type(conventions).__name__}")


def _check_entries(entries: tuple[object, ...]) -> None:
    """Check every entry is a UnitEntry"""
    for entry in entries:
        if not isinstance(entry, UnitEntry):
            raise TypeError(
                f"Lexicon entries must be UnitEntry instances, not {type(entry).__name__}; "
                "use Lexicon.from_units for SMILES or Primitives"
            )


def _check_unique_labels(entries: tuple[UnitEntry, ...]) -> None:
    """Check no two entries share a unit label"""
    labels = [entry.label for entry in entries]
    if (repeated := sorted({label for label in labels if labels.count(label) > 1})):
        raise LexiconError(f"Units {repeated} appear more than once in the lexicon")


def _check_entry_label(label: UnitLabel, entry: UnitEntry) -> None:
    """Check a UnitEntry given to from_units is keyed by its own label"""
    if entry.label != label:
        raise LexiconError(f"UnitEntry {entry.label!r} was given under the label {label!r}; the two must match")


def _check_entry_conventions(entries: tuple[UnitEntry, ...], conventions: ConnectorConventions) -> None:
    """Check every entry uses the lexicon's conventions"""
    if (others := [entry.label for entry in entries if entry.conventions != conventions]):
        raise ConventionError(
            f"Units {others} use different connector conventions from the lexicon's ({conventions!r}); "
            "units that bond to each other need one compatibility rule"
        )


def _check_axis_types(axes: tuple[object, ...], label: UnitLabel) -> None:
    """Check axes are IsomerismAxis instances"""
    for axis in axes:
        if not isinstance(axis, IsomerismAxis):
            raise TypeError(f"Axes of unit {label!r} must be IsomerismAxis instances, not {type(axis).__name__}")


def _check_axis_names(axes_by_name: Mapping[object, list[IsomerismAxis]], reserved: frozenset[str]) -> None:
    """Check axis names are usable as query keywords, and each means one axis type across the lexicon"""
    for name, axes in axes_by_name.items():
        if not (isinstance(name, str) and name.isidentifier() and not iskeyword(name)):
            raise LexiconError(f"Axis name {name!r} must be a Python identifier, since queries take it as a keyword")
        if name in reserved:
            raise LexiconError(f"Axis name {name!r} is reserved for queries; reserved names: {sorted(reserved)}")
        if len(types := {type(axis) for axis in axes}) > 1:
            raise LexiconError(
                f"Axis name {name!r} means several axis types ({sorted(cls.__name__ for cls in types)}); "
                "one name must mean one type across the lexicon, so queries over every unit make sense"
            )


def _check_key(key: object) -> None:
    """Check a key is a UnitKey outside any composite (composites aren't supported yet)"""
    if not isinstance(key, UnitKey):
        raise TypeError(f"Lexicon lookups take a UnitKey, not {type(key).__name__}; use get_template for queries")
    if key.component:
        raise LexiconError(f"Composite components aren't supported yet (key {key!r})")
