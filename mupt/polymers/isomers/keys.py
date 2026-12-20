"""Keys naming one isomer of one repeat unit: IsomerSpec (which isomer) and UnitKey (which unit, and where)"""

from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass
from typing import Optional

from .._common import AxisName, ComponentLabel, UnitLabel


#region IsomerSpec
@dataclass(frozen=True, slots=True)
class IsomerSpec(Mapping[AxisName, Hashable]):
    """
    One point in a unit's isomer space: a value for each of its isomerism axes

    Hashable and independent of the order values were given in. Equal only to
    another IsomerSpec, never to a plain dict with the same items, so keys never
    mix with dicts.

    Values are stored as given; callers coerce them first (see UnitEntry.resolve),
    so one spec never holds both 1 and StereoSense.PLUS for the same meaning.

    Parameters
    ----------
    _items : tuple[tuple[AxisName, Hashable], ...], default ()
        (axis name, value) pairs; build specs with IsomerSpec.of rather than directly
    """
    _items: tuple[tuple[AxisName, Hashable], ...] = ()

    def __post_init__(self) -> None:
        _validate_items(self._items)

        # N.B.: kept sorted by axis name, so equality and hashing ignore the order values were given in
        object.__setattr__(self, "_items", tuple(sorted(self._items)))

    @classmethod
    def of(cls, mapping: Optional[Mapping[AxisName, Hashable]] = None, /, **values: Hashable) -> "IsomerSpec":
        """
        Build an IsomerSpec from a mapping and/or keyword values

        As with dict(mapping, **values), a keyword value replaces the
        mapping's value for the same axis
        """
        merged = dict(mapping or {})
        merged.update(values)

        return cls(tuple(merged.items()))

    def with_(self, **values: Hashable) -> "IsomerSpec":
        """A copy with the given axes' values replaced or added"""
        return type(self).of(self, **values)

    def matches(self, query: Mapping[AxisName, Hashable]) -> bool:
        """
        Whether every axis in query is in this spec with an equal value

        Axes not in query are wildcards: they match any value
        """
        return all(
            (name in self) and (self[name] == value)
            for name, value in query.items()
        )

    # Mapping interface
    def __getitem__(self, name: AxisName) -> Hashable:
        for item_name, value in self._items:
            if item_name == name:
                return value
        raise KeyError(name)

    def __iter__(self) -> Iterator[AxisName]:
        return (name for name, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return "{" + ", ".join(f"{name}={value}" for name, value in self._items) + "}"


#region IsomerSpec validation
def _validate_items(items: tuple[tuple[AxisName, Hashable], ...]) -> None:
    """Require every (axis name, value) pair to be valid, and every axis name to be unique"""
    for name, value in items:
        _check_axis_name(name)
        _check_hashable(name, value)
    _check_unique_names([name for name, _ in items])


def _check_axis_name(name: object) -> None:
    """Require an axis name to be a str"""
    if not isinstance(name, str):
        raise TypeError(f"Axis names must be str, got {name!r} ({type(name).__name__})")


def _check_hashable(name: AxisName, value: object) -> None:
    """Require an axis value to be hashable"""
    try:
        hash(value)
    except TypeError:
        raise TypeError(
            f"Value of axis {name!r} must be hashable, got {value!r} ({type(value).__name__})"
        ) from None


def _check_unique_names(names: list[AxisName]) -> None:
    """Require no axis name to be given more than once"""
    if len(set(names)) != len(names):
        duplicated = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"Axis names must be unique within an IsomerSpec, got {duplicated} more than once")


#region UnitKey
@dataclass(frozen=True, slots=True)
class UnitKey:
    """
    Address of one template: which unit, which isomer of it, and which components it sits in

    Parameters
    ----------
    label : UnitLabel
        The unit's label in its lexicon
    isomer : IsomerSpec, default IsomerSpec()
        The isomer of the unit; empty for a unit that varies along no axis
    component : tuple[ComponentLabel, ...], default ()
        Path of the composite components the unit sits in, outermost first;
        () outside composites
    """
    label: UnitLabel
    isomer: IsomerSpec = IsomerSpec()
    component: tuple[ComponentLabel, ...] = ()

    def __post_init__(self) -> None:
        _check_label(self.label)
        _check_isomer(self.isomer)
        _check_component(self.component)


#region UnitKey validation
def _check_label(label: object) -> None:
    """Require a unit label to be a str"""
    if not isinstance(label, str):
        raise TypeError(f"Unit labels must be str, got {label!r} ({type(label).__name__})")


def _check_isomer(isomer: object) -> None:
    """Require a key's isomer to be an IsomerSpec, never a plain mapping"""
    if not isinstance(isomer, IsomerSpec):
        raise TypeError(f"A UnitKey's isomer must be an IsomerSpec, got {type(isomer).__name__}")


def _check_component(component: object) -> None:
    """Require a key's component path to be a tuple of str"""
    if not (isinstance(component, tuple) and all(isinstance(name, str) for name in component)):
        raise TypeError(f"A UnitKey's component must be a tuple of str, got {component!r}")
