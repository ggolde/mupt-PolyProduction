"""One repeat unit of a lexicon: its base Primitive, how its connectors behave, and its RDKit view"""

from functools import cached_property

from rdkit.Chem import Mol

from ...mupr.connection.connectors import Connector
from ...mupr.primitives.primitive import Primitive

from .._common import UnitLabel, Walk
from ..conventions import DEFAULT_CONNECTOR_CONVENTIONS, ConnectorConventions, free_connectors
from ..isomers.rdkit_io import primitive_from_smiles, rdkit_view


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
        its anchor markers need setting). Shared, and never mutated
    conventions : ConnectorConventions, default DEFAULT_CONNECTOR_CONVENTIONS
        What the unit's connectors may bond to, and its walks
    embed_random_seed : int, default 0
        Seed for any coordinate embedding while building isomers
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
        self._primitive = conventions.apply_compatibility(primitive)
        self._embed_random_seed = embed_random_seed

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

        The SMILES is parsed, embedded and imported once, here
        """
        primitive = primitive_from_smiles(
            smiles,
            label,
            conventions,
            embed_random_seed=embed_random_seed,
        )

        return cls(label, primitive, conventions=conventions, embed_random_seed=embed_random_seed)

    @classmethod
    def from_unit(cls, label: UnitLabel, unit: str | Primitive, **kwargs) -> "UnitEntry":
        """An entry for a unit given as SMILES or as a Primitive; keyword arguments go to the constructor"""
        if isinstance(unit, str):
            return cls.from_smiles(label, unit, **kwargs)

        return cls(label, unit, **kwargs)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._label!r})"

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
        """Seed for any coordinate embedding while building isomers"""
        return self._embed_random_seed

    @cached_property
    def view(self) -> Mol:
        """The base Primitive's RDKit view, built on first need"""
        return rdkit_view(self._primitive)

    def view_of(self, unit: Primitive) -> Mol:
        """The RDKit view of a unit: the cached base view for the base Primitive, a new one for anything else"""
        if unit is self._primitive:
            return self.view

        return rdkit_view(unit)

    @cached_property
    def connectors(self) -> tuple[Connector, ...]:
        """The base Primitive's free Connectors"""
        return free_connectors(self._primitive)

    @cached_property
    def walks(self) -> tuple[Walk, ...]:
        """The base Primitive's walks: (entry, exit) pairs of indices into connectors"""
        return self._conventions.walks(self._label, self._primitive)


#region UnitEntry validation
def _check_label(label: object) -> None:
    """Check a unit label is a str"""
    if not isinstance(label, str):
        raise TypeError(f"Unit labels must be str, not {type(label).__name__} ({label!r})")


def _check_primitive(primitive: object, label: UnitLabel) -> None:
    """Check a unit is given as a Primitive"""
    if not isinstance(primitive, Primitive):
        raise TypeError(f"Unit {label!r} must be a Primitive, not {type(primitive).__name__}")


def _check_conventions(conventions: object) -> None:
    """Check conventions are a ConnectorConventions"""
    if not isinstance(conventions, ConnectorConventions):
        raise TypeError(f"conventions must be a ConnectorConventions, not {type(conventions).__name__}")
