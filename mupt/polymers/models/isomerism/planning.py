"""
Planning isomers for chains: which axes each unit varies along, and the isomer of every unit in a chain

The flow a generator follows:
    1. lexicon = Lexicon.from_units(units, conventions=...), with bare entries (no axes)
    2. lexicon.add_axes(axes_by_unit(models, lexicon)), which probes the bare entries
    3. per chain, draw_isomers(labels, models, lexicon, rng)
"""

from collections.abc import Hashable, Iterable, Sequence
from warnings import warn

import numpy as np

from ..._common import AxisName, UnitLabel
from ...exceptions import ModelError, UnknownUnitError
from ...isomers.axes.base import IsomerismAxis
from ...isomers.keys import UnitKey
from ...lexicon.entry import UnitEntry
from ...lexicon.lexicon import Lexicon
from .base import IsomerismModel, gaps_between

type _Drawn = dict[AxisName, Hashable]  # the values drawn for one position, by axis name


#region Axes
def axes_by_unit(models: Iterable[IsomerismModel], lexicon: Lexicon) -> dict[UnitLabel, list[IsomerismAxis]]:
    """
    Which axes each unit varies along, given the models; validates the models against the lexicon's entries

    Probes each entry with each model (see IsomerismModel.applies_to), so call it on bare entries, then pass the
    result to lexicon.add_axes. Units no model applies to are left out. Warns about a model that applies to no unit

    Raises
    ------
    UnknownUnitError
        If a model lists a unit the lexicon doesn't have
    ModelError
        If a model lists a unit its axis doesn't apply to, two models claim one axis of a unit, or a model can emit
        a value outside a unit's domain
    """
    models = tuple(models)
    _check_models(models)

    axes: dict[UnitLabel, list[IsomerismAxis]] = {}
    claims: dict[tuple[UnitLabel, AxisName], IsomerismModel] = {}  # N.B.: by name, as axes may be parameterized
    for model in models:
        _check_listed_units(model, lexicon)
        applied = [label for label in lexicon if model.applies_to(lexicon.entry(label))]
        if not applied:
            warn(f"{model!r} applies to no unit of the lexicon, so draws nothing", stacklevel=2)

        for label in applied:
            _check_unclaimed(claims, label, model)
            _check_values_in_domain(model, lexicon.entry(label))
            claims[(label, model.axis.name)] = model
            axes.setdefault(label, []).append(model.axis)

    return axes


#region Drawing
def draw_isomers(
    labels: Sequence[UnitLabel],
    models: Iterable[IsomerismModel],
    lexicon: Lexicon,
    rng: np.random.Generator,
) -> list[UnitKey]:
    """
    One key per position of a chain: each model, in list order, draws values for the positions of its units

    A model draws for a position when its unit has the model's axis in the lexicon (see axes_by_unit) and is one
    of the model's units. Keys are resolved once per distinct (label, values), so repeated ones are the same object

    Parameters
    ----------
    labels : Sequence[UnitLabel]
        The unit at each position of the chain
    models : Iterable[IsomerismModel]
        The models; their order fixes the order of random draws (axes are applied in their own priority order)
    lexicon : Lexicon
        The lexicon, with the axes from axes_by_unit added
    rng : np.random.Generator
        The random stream

    Raises
    ------
    UnknownUnitError
        If a label isn't in the lexicon
    ModelError
        If two models draw one axis for one position, or a model draws the wrong number of values
    AmbiguousIsomerError
        If a unit has an axis no model draws for
    """
    labels, models = list(labels), tuple(models)
    _check_models(models)
    _check_rng(rng)
    entries = {label: lexicon.entry(label) for label in dict.fromkeys(labels)}

    ## 1) each model draws for the positions of its units
    drawn: list[_Drawn] = [{} for _ in labels]
    for model in models:
        draws_for = {label: _draws_for(model, entry) for label, entry in entries.items()}
        mask = [draws_for[label] for label in labels]
        positions = [position for position, is_drawn in enumerate(mask) if is_drawn]
        _check_not_drawn(model, drawn, positions)

        values = model.sample([labels[position] for position in positions], gaps_between(mask), rng)
        _check_one_value_per_position(model, values, positions)
        for position, value in zip(positions, values):
            drawn[position][model.axis.name] = value

    ## 2) resolve each distinct (label, values) to a key once
    keys: dict[tuple[UnitLabel, tuple[tuple[AxisName, Hashable], ...]], UnitKey] = {}
    chain: list[UnitKey] = []
    for label, values in zip(labels, drawn):
        memo = (label, tuple(sorted(values.items())))
        if memo not in keys:
            keys[memo] = UnitKey(label, entries[label].resolve(values))
        chain.append(keys[memo])

    return chain


def _draws_for(model: IsomerismModel, entry: UnitEntry) -> bool:
    """Whether a model draws for a unit: it's one of the model's units, and has the model's axis"""
    if (model.units is not None) and (entry.label not in model.units):
        return False
    return entry.axes.get(model.axis.name) == model.axis


#region Planning validation
def _check_models(models: tuple[object, ...]) -> None:
    """Check models are IsomerismModels"""
    for model in models:
        if not isinstance(model, IsomerismModel):
            raise TypeError(f"Models must be IsomerismModel instances, not {type(model).__name__}")


def _check_rng(rng: object) -> None:
    """Check the random stream is a numpy Generator"""
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy Generator (e.g. np.random.default_rng(seed)), not {type(rng).__name__}")


def _check_listed_units(model: IsomerismModel, lexicon: Lexicon) -> None:
    """Check every unit a model lists is in the lexicon, and the model's axis applies to it"""
    for label in sorted(model.units or ()):
        if label not in lexicon:
            raise UnknownUnitError(f"{model!r} lists unit {label!r}, which isn't in the lexicon")
        if not model.applies_to(lexicon.entry(label)):
            raise ModelError(f"{model!r} lists unit {label!r}, but its axis {model.axis.name!r} doesn't apply to it")


def _check_unclaimed(
    claims: dict[tuple[UnitLabel, AxisName], IsomerismModel],
    label: UnitLabel,
    model: IsomerismModel,
) -> None:
    """
    Check no earlier model claimed this model's axis name on a unit

    By name, not by axis equality: two models with unequal axes of one name (e.g. MarkerSwaps with different swaps)
    would otherwise both pass here, but a unit can have only one axis per name
    """
    if (earlier := claims.get((label, model.axis.name))) is not None:
        raise ModelError(
            f"{earlier!r} and {model!r} both draw axis {model.axis.name!r} of unit {label!r}; "
            "give them disjoint units"
        )


def _check_values_in_domain(model: IsomerismModel, entry: UnitEntry) -> None:
    """Check every value a model can emit is in its axis's domain for a unit"""
    outside = model.values - frozenset(model.axis.domain(entry))
    if outside:
        raise ModelError(
            f"{model!r} can emit {sorted(map(str, outside))} for unit {entry.label!r}, "
            f"outside the domain of its axis {model.axis.name!r}"
        )


def _check_not_drawn(model: IsomerismModel, drawn: list[_Drawn], positions: list[int]) -> None:
    """Check no earlier model drew this model's axis at any of its positions"""
    if any(model.axis.name in drawn[position] for position in positions):
        raise ModelError(f"Axis {model.axis.name!r} is drawn by more than one model, including {model!r}")


def _check_one_value_per_position(model: IsomerismModel, values: list[object], positions: list[int]) -> None:
    """Check a model drew one value per position"""
    if len(values) != len(positions):
        raise ModelError(f"{model!r} drew {len(values)} values for {len(positions)} positions")
