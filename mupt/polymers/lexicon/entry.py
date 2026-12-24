"""
One repeat unit of a lexicon: its base Primitive, how its connectors behave, its RDKit views, its isomer space,
and its built templates

UnitEntry is also the polymer layer's only route between Primitives and RDKit: a unit is stored as one MuPT
Primitive, exported to an RDKit "view" only to read or edit its chemistry (e.g. stereocenters), and imported back
(unit_from_mol) when an edit needs new coordinates
"""

from collections.abc import Hashable, Iterable, Iterator, Mapping
from enum import Enum
from functools import cached_property
from itertools import product
from types import MappingProxyType
from typing import Optional

from rdkit import Chem
from rdkit.Chem import Mol
from rdkit.Chem.rdmolfiles import MolFromSmiles

from ...chemistry.rdkit.linkers import is_linker, renumber_linkers_as_last
from ...chemistry.rdkit.sanitization import sanitized_mol
from ...chemistry.smiles import DEFAULT_SMILES_READ_PARAMS
from ...interfaces.rdkit import EMBED_CONFORMER, primitive_from_rdkit, primitive_to_rdkit
from ...interfaces.saamr import MetadataField
from ...mupr.connection.connectors import Connector
from ...mupr.primitives.primitive import Primitive

from .._common import AxisName, UnitLabel, Walk
from ..conventions import DEFAULT_CONNECTOR_CONVENTIONS, ConnectorConventions, free_connectors
from ..exceptions import (
    AmbiguousIsomerError,
    ConnectorError,
    IsomerValueError,
    LexiconError,
    UnknownAxisError,
)
from ..isomers.axes.base import IsomerismAxis
from ..isomers.keys import IsomerSpec


#region UnitEntry
class UnitEntry:
    """
    One repeat unit: its base Primitive, how its connectors behave, its isomer space, and its built templates

    Parameters
    ----------
    label : UnitLabel
        The unit's label
    primitive : Primitive
        The unit; used as the base template as is, after conventions.apply_compatibility (which copies it only if
        its anchor markers need setting) and relabelling (a copy, only if its label isn't `label`). Shared, and
        never mutated
    conventions : ConnectorConventions, default DEFAULT_CONNECTOR_CONVENTIONS
        What the unit's connectors may bond to, and its walks
    embed_random_seed : int, default 0
        Seed for every coordinate embedding of this unit (from SMILES, and while building isomers)

    An entry starts with no isomerism axes, and so one isomer, IsomerSpec(), whose template is the base Primitive.
    Axes are added in place (add_axes) and are fixed once a template has been built

    The entry owns its templates' unit-level data, which copies carry: every template's label is the entry's
    label (what exporters take as the residue name), and its metadata holds its isomer, one plain value per axis
    under the axis name (see isomer_field). Templates hold nothing about where copies of them go (no indices, no
    components): that is recorded by the hierarchy they are realized into
    """
    def __init__(
        self,
        label: UnitLabel,
        primitive: Primitive,
        *,
        conventions: ConnectorConventions = DEFAULT_CONNECTOR_CONVENTIONS,
        embed_random_seed: int = 0,
    ) -> None:
        _check_label(label)
        _check_primitive(primitive, label)
        _check_conventions(conventions)

        self._label = label
        self._conventions = conventions
        self._primitive = _labelled(conventions.apply_compatibility(primitive), label)
        self._embed_random_seed = embed_random_seed

        self._axes: dict[AxisName, IsomerismAxis] = {}  # in priority order
        self._domains: dict[AxisName, tuple[Hashable, ...]] = {}  # each axis's domain, computed on the base Primitive
        self._templates: dict[IsomerSpec, Primitive] = {}

    @classmethod
    def from_smiles(
        cls,
        label: UnitLabel,
        smiles: str,
        *,
        conventions: ConnectorConventions = DEFAULT_CONNECTOR_CONVENTIONS,
        embed_random_seed: int = 0,
    ) -> "UnitEntry":
        """
        An entry for a unit given as SMILES with mapped linkers (e.g. [*:1]CC(c1ccccc1)[*:2])

        Each "*" linker must carry its Connector's marker as a map number; no real atom may have one. The SMILES is
        parsed, made H-explicit, embedded (respecting its stereo) and imported once, here

        Raises
        ------
        ValueError
            If RDKit can't parse or embed the SMILES
        ConnectorError
            If a real atom has a map number, or a linker has none
        """
        mol = MolFromSmiles(smiles, params=DEFAULT_SMILES_READ_PARAMS)
        _check_parsed(mol, smiles, label)
        _check_map_numbers(mol, label)

        primitive = _import_unit(
            sanitized_mol(mol, add_Hs=True),
            label,
            conventions,
            embed_random_seed,
        )

        return cls(label, primitive, conventions=conventions, embed_random_seed=embed_random_seed)

    @classmethod
    def from_unit(cls, label: UnitLabel, unit: str | Primitive, **kwargs) -> "UnitEntry":
        """An entry for a unit given as SMILES or as a Primitive; keyword arguments go to the constructor"""
        if isinstance(unit, str):
            return cls.from_smiles(label, unit, **kwargs)

        return cls(label, unit, **kwargs)

    def copy(self) -> "UnitEntry":
        """
        A new entry sharing this one's base Primitive and cached RDKit view, with its own copy of the axes and an
        empty template cache
        """
        entry = type(self)(
            self._label,
            self._primitive,  # N.B.: its anchors already match, so the constructor keeps this very object
            conventions=self._conventions,
            embed_random_seed=self._embed_random_seed,
        )
        for name in ("view", "connectors", "walks"):  # share whatever cached properties were already built
            if name in vars(self):
                vars(entry)[name] = vars(self)[name]
        entry._axes = dict(self._axes)
        entry._domains = dict(self._domains)

        return entry

    def __repr__(self) -> str:
        axes = f", axes={list(self._axes)}" if self._axes else ""
        return f"{type(self).__name__}({self._label!r}{axes})"

    # The unit
    @property
    def label(self) -> UnitLabel:
        """The unit's label"""
        return self._label

    @property
    def primitive(self) -> Primitive:
        """The base template: shared, never mutated"""
        return self._primitive

    @property
    def conventions(self) -> ConnectorConventions:
        """What the unit's connectors may bond to, and its walks"""
        return self._conventions

    @property
    def embed_random_seed(self) -> int:
        """Seed for every coordinate embedding of this unit"""
        return self._embed_random_seed

    @cached_property
    def connectors(self) -> tuple[Connector, ...]:
        """The base Primitive's free Connectors"""
        return free_connectors(self._primitive)

    @cached_property
    def walks(self) -> tuple[Walk, ...]:
        """The base Primitive's walks: (entry, exit) pairs of indices into connectors"""
        return self._conventions.walks(self._label, self._primitive)

    # RDKit
    @cached_property
    def view(self) -> Mol:
        """The base Primitive's RDKit view (see view_of), built on first need"""
        return _rdkit_view(self._primitive)

    def view_of(self, unit: Primitive) -> Mol:
        """
        A unit's RDKit view, for reading or editing; never stored as the unit's data

        The view is sanitized, H-explicit, and carries the unit's coordinates. Real atoms come first, in hierarchy
        order, then one "*" linker per free Connector, in free_connectors order, each with its Connector's marker as
        its map number. No real atom has a map number. Stereo is read from the coordinates

        The cached base view is returned for the base Primitive; any other unit is exported anew
        """
        if unit is self._primitive:
            return self.view

        return _rdkit_view(unit)

    def unit_from_mol(self, mol: Mol) -> Primitive:
        """
        A new Primitive of this unit from an H-explicit Mol, typically an edited view

        A conformer is embedded for it (with the entry's seed, respecting its chiral tags; any conformers the Mol
        already has are ignored), it is imported with the linkers' map numbers as the Connectors' linker markers, and
        the conventions' anchor markers are set. A Mol in view order gives a Primitive with the same atom and
        Connector order. The Mol isn't modified

        Raises
        ------
        ValueError
            If RDKit can't embed the Mol
        ConnectorError
            If a real atom has a map number, or a linker has none
        """
        return _import_unit(mol, self._label, self._conventions, self._embed_random_seed)

    # The isomer space
    @property
    def axes(self) -> Mapping[AxisName, IsomerismAxis]:
        """The unit's isomerism axes by name, in priority order (read-only)"""
        return MappingProxyType(self._axes)

    def add_axes(self, axes: Iterable[IsomerismAxis]) -> None:
        """
        Add isomerism axes to the unit, in place

        Only axes that apply to the unit (whose domain is non-empty) are kept. Axes are kept in priority order,
        (order, name), whatever order they were added in

        Raises
        ------
        LexiconError
            If a template has already been built (cached templates are keyed on complete isomers)
        ValueError
            If an axis's name is already present, or two new axes share a name
        """
        axes = tuple(axes)
        self._check_not_built()
        _check_axes(axes, self._label)
        self._check_new_names(axes)

        for axis in axes:
            domain = tuple(axis.domain(self))
            _check_domain(domain, axis, self._label)
            if domain:
                self._axes[axis.name] = axis
                self._domains[axis.name] = domain

        # N.B.: re-sorted by priority (decision 4); names break ties so the order is deterministic
        priority = sorted(self._axes, key=lambda name: (self._axes[name].order, name))
        self._axes = {name: self._axes[name] for name in priority}
        self._domains = {name: self._domains[name] for name in priority}

    def domains(self) -> dict[AxisName, tuple[Hashable, ...]]:
        """The values each axis offers for this unit, in priority order"""
        return dict(self._domains)

    def isomers(self) -> Iterator[IsomerSpec]:
        """Every isomer of the unit: the product of its axes' domains (just IsomerSpec() if it has no axes)"""
        names = tuple(self._domains)
        for values in product(*self._domains.values()):
            yield IsomerSpec(tuple(zip(names, values)))

    def resolve(self, isomer: Optional[Mapping[AxisName, object]] = None, /, **values: object) -> IsomerSpec:
        """
        The complete isomer named by a mapping and/or keyword values, with every value coerced (e.g. "+" -> PLUS)

        As with dict(isomer, **values), a keyword value replaces the mapping's value for the same axis

        Raises
        ------
        UnknownAxisError
            If an axis isn't one of the unit's (the message lists the unit's axes)
        IsomerValueError
            If a value isn't in its axis's domain (the message lists the allowed values)
        AmbiguousIsomerError
            If an axis of the unit is left out
        """
        given = dict(isomer or {})
        given.update(values)
        self._check_known_axes(given)
        self._check_complete(given)

        return IsomerSpec(tuple(
            (name, self._coerce_in_domain(name, value))
            for name, value in given.items()
        ))

    def match(self, **query: object) -> list[IsomerSpec]:
        """
        Every isomer whose values equal the (coerced) query, in isomers() order; omitted axes are wildcards

        A value outside its axis's domain for this unit simply matches nothing

        Raises
        ------
        UnknownAxisError
            If an axis isn't one of the unit's (the message lists the unit's axes)
        IsomerValueError
            If the axis can't coerce a value at all
        """
        self._check_known_axes(query)
        coerced = {name: self._axes[name].coerce(value) for name, value in query.items()}

        return [isomer for isomer in self.isomers() if isomer.matches(coerced)]

    # Templates
    @property
    def built(self) -> bool:
        """Whether any template has been built (after which axes are fixed)"""
        return bool(self._templates)

    def build(self, isomer: Optional[Mapping[AxisName, object]] = None, /, **values: object) -> Primitive:
        """
        Build the template of one isomer, bypassing the cache

        Starts from the base Primitive and applies every axis in priority order, each to the unit the axes before it
        left, then records the isomer in the result's metadata (see isomer_field) and gives it the entry's label.
        Without axes, that is the base Primitive itself. If the axes left the base unchanged, it is a copy of the
        base (so no embedding), since the base is shared and holds no isomer
        """
        isomer = self.resolve(isomer, **values)

        ## 1) apply the axes
        unit = self._primitive
        for name, axis in self._axes.items():
            unit = axis.apply(unit, isomer[name], self)

        ## 2) record the isomer
        if not isomer:
            return unit  # N.B.: the base, already labelled
        if unit is self._primitive:
            unit = unit.copy()
        unit.label = self._label  # N.B.: unit_from_mol already labels units; this keeps custom axes in line
        for name, value in isomer.items():
            isomer_field(name).write(unit, _plain_value(value))

        return unit

    def template(self, isomer: Optional[Mapping[AxisName, object]] = None, /, **values: object) -> Primitive:
        """
        The (shared) template of one isomer, built on first request and cached

        Templates are shared and must not be mutated; copy one before changing it
        """
        isomer = self.resolve(isomer, **values)
        if isomer not in self._templates:
            self._templates[isomer] = self.build(isomer)

        return self._templates[isomer]

    def build_all(self) -> None:
        """Build (and cache) the template of every isomer, so e.g. embedding failures surface now"""
        for isomer in self.isomers():
            self.template(isomer)

    #region UnitEntry validation (instance)
    def _check_not_built(self) -> None:
        """Check no template has been built yet, so axes can still change"""
        if self.built:
            raise LexiconError(
                f"Can't add axes to unit {self._label!r} after its templates were built "
                f"(built: {list(self._templates)}); add every axis before building"
            )

    def _check_new_names(self, axes: tuple[IsomerismAxis, ...]) -> None:
        """Check new axes don't share a name with each other or with the unit's axes"""
        names = [axis.name for axis in axes]
        if (repeated := sorted({name for name in names if names.count(name) > 1})):
            raise ValueError(f"Axes added to unit {self._label!r} share names {repeated}")
        if (present := sorted(set(names) & set(self._axes))):
            raise ValueError(f"Unit {self._label!r} already has axes {present}")

    def _check_known_axes(self, values: Mapping[AxisName, object]) -> None:
        """Check every named axis is one of the unit's"""
        if (unknown := [name for name in values if name not in self._axes]):
            raise UnknownAxisError(
                f"Unit {self._label!r} has no axes {unknown}; its axes are {list(self._axes) or 'none'}"
            )

    def _check_complete(self, values: Mapping[AxisName, object]) -> None:
        """Check a value is given for every axis of the unit"""
        if (missing := [name for name in self._axes if name not in values]):
            options = {name: list(self._domains[name]) for name in missing}
            raise AmbiguousIsomerError(
                f"An isomer of unit {self._label!r} needs a value for every axis; missing {options}"
            )

    def _coerce_in_domain(self, name: AxisName, value: object) -> Hashable:
        """An axis's coerced value, checked against its domain for this unit"""
        coerced = self._axes[name].coerce(value)
        if coerced not in self._domains[name]:
            raise IsomerValueError(
                f"{value!r} isn't a value of axis {name!r} for unit {self._label!r}; "
                f"allowed: {list(self._domains[name])}"
            )

        return coerced


#region Template data
PlainValue = bool | int | float | str


def isomer_field(name: AxisName) -> MetadataField[Optional[PlainValue]]:
    """
    The metadata field holding one axis's value on a unit's templates, stored under the axis name

    Values are plain (bool, int, float or str), so exporters keep their types, e.g. tacticity StereoSense.PLUS is
    stored as 1; the axis's coerce turns one back into its value type
    """
    return MetadataField(name, default=None)


def _plain_value(value: object) -> PlainValue:
    """A value as an exact builtin bool/int/float/str; an Enum member becomes its value (see _check_domain)"""
    if isinstance(value, Enum):
        return _plain_value(value.value)
    for plain_type in (bool, int, float, str):  # N.B.: bool first, since it subclasses int
        if isinstance(value, plain_type):
            return plain_type(value)
    raise TypeError(f"{value!r} has no plain form")


def _labelled(unit: Primitive, label: UnitLabel) -> Primitive:
    """A unit labelled `label`: the unit itself if it already is, else a relabelled copy (so it's never mutated)"""
    if unit.label == label:
        return unit
    unit = unit.copy()
    unit.label = label

    return unit


#region RDKit conversion
# atom props RDKit's stereo perception sets on a view; not chemistry of the unit, so never imported as metadata
_STEREO_PERCEPTION_PROPS: tuple[str, ...] = (
    "_CIPCode",
    "_CIPRank",
    "_ChiralityPossible",
    "_NonExplicit3DChirality",
    "_UnknownStereo",
)


def _rdkit_view(unit: Primitive) -> Mol:
    """A unit's RDKit view (see UnitEntry.view_of)"""
    ## 1) export, with free Connectors as linkers carrying their markers as map numbers
    # N.B.: the exporter writes each linker right after its atom; this order is deliberate in core and stays there
    mol = primitive_to_rdkit(unit, saamr="off")

    ## 2) move linkers to the end, keeping their order, so the i-th linker belongs to free Connector i
    mol = renumber_linkers_as_last(mol)

    ## 3) clear map numbers on real atoms
    # N.B.: defensive; the exporter writes atom metadata as properties, so a stray map number in metadata would show up
    _clear_real_atom_map_numbers(mol)

    ## 4) sanitize, and read stereo from the coordinates
    mol = sanitized_mol(mol)
    Chem.AssignStereochemistryFrom3D(mol)

    return mol


def _import_unit(
    mol: Mol,
    label: UnitLabel,
    conventions: ConnectorConventions,
    embed_random_seed: int,
) -> Primitive:
    """Embed, import and apply compatibility to a unit's Mol (see UnitEntry.unit_from_mol)"""
    _check_map_numbers(mol, label)

    # N.B.: the importer embeds into a copy, with linkers as placeholder atoms so they sit at a bond length
    unit = primitive_from_rdkit(
        _without_stereo_perception_props(mol),
        conformer_idx=EMBED_CONFORMER,
        label=label,
        embed_random_seed=embed_random_seed,
    )

    return conventions.apply_compatibility(unit)


def _without_stereo_perception_props(mol: Mol) -> Mol:
    """
    A copy of a Mol without the atom props RDKit's stereo perception sets

    N.B.: the importer reads every non-computed private atom prop into atom metadata, so without this a template
    built from an edited view would carry e.g. a stored CIP label ("_CIPCode") that its base template doesn't, and
    that could go stale once the unit is in a chain
    """
    mol = Mol(mol)
    for atom in mol.GetAtoms():
        for prop in _STEREO_PERCEPTION_PROPS:
            if atom.HasProp(prop):
                atom.ClearProp(prop)

    return mol


def _clear_real_atom_map_numbers(mol: Mol) -> None:
    """Remove the map number of every real (non-linker) atom, in place"""
    for atom in mol.GetAtoms():
        if not is_linker(atom):
            atom.SetAtomMapNum(0)


def _linker_form(mol: Mol) -> str:
    """
    SMILES with each real atom's map number moved to its unmapped linkers, for error messages

    E.g. *[CH2:1][CH:2](c1ccccc1)* -> [*:1]CC(c1ccccc1)[*:2]
    """
    mol = Mol(mol)
    for atom in mol.GetAtoms():
        if is_linker(atom) or not (map_num := atom.GetAtomMapNum()):
            continue

        for neighbor in atom.GetNeighbors():
            if is_linker(neighbor) and not neighbor.GetAtomMapNum():
                neighbor.SetAtomMapNum(map_num)
        atom.SetAtomMapNum(0)

    return Chem.MolToSmiles(mol, canonical=False)


#region UnitEntry validation
def _check_label(label: object) -> None:
    """Check a unit label is a str"""
    if not isinstance(label, str):
        raise TypeError(f"Unit labels must be str, not {type(label).__name__} ({label!r})")


def _check_primitive(primitive: object, label: UnitLabel) -> None:
    """Check a unit is given as a Primitive"""
    if not isinstance(primitive, Primitive):
        raise TypeError(f"Unit {label!r} must be a Primitive, not {type(primitive).__name__}")


def _check_axes(axes: tuple[object, ...], label: UnitLabel) -> None:
    """Check axes are IsomerismAxis instances with str names"""
    for axis in axes:
        if not isinstance(axis, IsomerismAxis):
            raise TypeError(f"Axes of unit {label!r} must be IsomerismAxis instances, not {type(axis).__name__}")
        if not isinstance(axis.name, str):
            raise TypeError(f"Axis names must be str, not {type(axis.name).__name__} ({axis!r})")


def _check_domain(domain: tuple[object, ...], axis: IsomerismAxis, label: UnitLabel) -> None:
    """Check an axis's domain holds distinct, hashable values, each with a distinct plain form for metadata"""
    try:
        distinct = len(set(domain))
    except TypeError:
        raise TypeError(f"Axis {axis.name!r} gave unit {label!r} unhashable values: {domain}") from None
    if distinct != len(domain):
        raise ValueError(f"Axis {axis.name!r} gave unit {label!r} repeated values: {domain}")
    try:
        plain = [_plain_value(value) for value in domain]
    except TypeError as error:
        raise TypeError(
            f"Axis {axis.name!r} gave unit {label!r} a value templates can't hold as metadata ({error}); "
            "axis values must be bool, int, float or str, or an Enum of them"
        ) from None
    if len(set(plain)) != len(plain):
        raise ValueError(f"Axis {axis.name!r} gave unit {label!r} values with the same plain form: {domain}")


def _check_conventions(conventions: object) -> None:
    """Check conventions are a ConnectorConventions"""
    if not isinstance(conventions, ConnectorConventions):
        raise TypeError(f"conventions must be a ConnectorConventions, not {type(conventions).__name__}")


def _check_parsed(mol: Mol | None, smiles: str, label: UnitLabel) -> None:
    """Check RDKit parsed a unit's SMILES"""
    if mol is None:
        raise ValueError(f"RDKit couldn't parse the SMILES {smiles!r} of unit {label!r}")


def _check_map_numbers(mol: Mol, label: UnitLabel) -> None:
    """Check every linker has a map number (its marker), and no real atom has one"""
    mapped_real_atoms = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if (not is_linker(atom)) and atom.GetAtomMapNum()
    ]
    if mapped_real_atoms:
        raise ConnectorError(
            f"Unit {label!r} has map numbers on real atoms {mapped_real_atoms}; markers belong on the '*' linkers, "
            f"e.g. {_linker_form(mol)}"
        )

    unmapped_linkers = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if is_linker(atom) and not atom.GetAtomMapNum()
    ]
    if unmapped_linkers:
        raise ConnectorError(
            f"Unit {label!r} has linkers {unmapped_linkers} without map numbers; each '*' linker needs its "
            "Connector's marker as a map number, e.g. [*:1]CC[*:2]"
        )
