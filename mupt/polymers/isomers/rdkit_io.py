"""
Every conversion between a unit's Primitive and RDKit

RDKit is a tool here, not storage: a unit is stored as one MuPT Primitive, exported to an RDKit "view" only to read
or edit its chemistry (e.g. stereocenters), and imported back when an edit needs new coordinates
"""

from rdkit import Chem
from rdkit.Chem import Mol
from rdkit.Chem.rdDistGeom import EmbedMolecule
from rdkit.Chem.rdmolfiles import MolFromSmiles

from ...chemistry.rdkit.linkers import is_linker, renumber_linkers_as_last
from ...chemistry.rdkit.sanitization import sanitized_mol
from ...chemistry.smiles import DEFAULT_SMILES_READ_PARAMS
from ...interfaces.rdkit import primitive_from_rdkit, primitive_to_rdkit
from ...mupr.primitives.primitive import Primitive

from .._common import UnitLabel
from ..conventions import ConnectorConventions
from ..exceptions import ConnectorError

type ConnectorAtoms = tuple[int, int]  # (anchor idx, linker idx) of one free Connector in a view


#region Views
def rdkit_view(unit: Primitive) -> Mol:
    """
    A unit's Primitive exported to RDKit, for reading or editing; never stored as the unit's data

    The view is H-explicit and carries the Primitive's coordinates. Real atoms come first, in hierarchy order, then
    one "*" linker per free Connector, in free_connectors order, each with its Connector's marker as its map number.
    No real atom has a map number. Stereo is read from the coordinates

    Parameters
    ----------
    unit : Primitive
        The unit to view; must have coordinates and only atomic leaves

    Returns
    -------
    view : Mol
        The unit as a sanitized RDKit Mol
    """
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


def connector_atoms(mol: Mol) -> tuple[ConnectorAtoms, ...]:
    """
    The anchor and linker atom indices of each free Connector in a view, in free_connectors order

    Parameters
    ----------
    mol : Mol
        A view from rdkit_view (or a Mol with the same layout)

    Returns
    -------
    atoms : tuple[tuple[int, int], ...]
        (anchor idx, linker idx) for each linker, in index order

    Raises
    ------
    ConnectorError
        If a linker isn't bonded to exactly one atom
    """
    pairs = []
    for atom in mol.GetAtoms():
        if not is_linker(atom):
            continue

        _check_single_neighbor(atom)
        (anchor,) = atom.GetNeighbors()
        pairs.append((anchor.GetIdx(), atom.GetIdx()))

    return tuple(pairs)


#region Import
def primitive_from_smiles(
    smiles: str,
    label: UnitLabel,
    conventions: ConnectorConventions,
    *,
    embed_random_seed: int = 0,
) -> Primitive:
    """
    Build a unit's Primitive from SMILES

    Each "*" linker must carry its Connector's marker as a map number, e.g. [*:1]CC(c1ccccc1)[*:2]; no real atom
    may have one. The SMILES is made H-explicit, embedded (respecting its stereo), imported, and given the
    conventions' anchor markers

    Parameters
    ----------
    smiles : str
        The unit, with mapped linkers
    label : UnitLabel
        The unit's label, used for the Primitive and in errors
    conventions : ConnectorConventions
        The conventions setting what each Connector may bond to
    embed_random_seed : int, default 0
        Seed for RDKit's coordinate embedding

    Returns
    -------
    unit : Primitive
        The unit, with coordinates and one free Connector per linker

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

    return primitive_from_mol(
        sanitized_mol(mol, add_Hs=True),
        label,
        conventions,
        embed_random_seed=embed_random_seed,
    )


def primitive_from_mol(
    mol: Mol,
    label: UnitLabel,
    conventions: ConnectorConventions,
    embed_random_seed: int = 0,
) -> Primitive:
    """
    Build a unit's Primitive from an H-explicit RDKit Mol, embedding new coordinates

    Used both for units given as SMILES and for isomers whose stereo differs from a unit's base template (an edited
    view). The embedding respects the Mol's chiral tags, and the linkers' map numbers become the Connectors' linker
    markers. A Mol in view order (real atoms first) gives a Primitive with the same atom and Connector order

    Parameters
    ----------
    mol : Mol
        The unit, H-explicit, with mapped linkers; not modified
    label : UnitLabel
        The unit's label, used for the Primitive and in errors
    conventions : ConnectorConventions
        The conventions setting what each Connector may bond to
    embed_random_seed : int, default 0
        Seed for RDKit's coordinate embedding

    Returns
    -------
    unit : Primitive
        The unit, with coordinates and one free Connector per linker

    Raises
    ------
    ValueError
        If RDKit can't embed the Mol
    ConnectorError
        If a real atom has a map number, or a linker has none
    """
    _check_map_numbers(mol, label)

    ## 1) embed coordinates on a copy
    mol = Mol(mol)
    mol.RemoveAllConformers()
    conformer_idx = _embed_with_linker_placeholders(mol, random_seed=embed_random_seed)
    _check_embedded(conformer_idx, label)

    ## 2) import, then set what each Connector may bond to
    unit = primitive_from_rdkit(mol, conformer_idx=conformer_idx, label=label)

    return conventions.apply_compatibility(unit)


def _embed_with_linker_placeholders(
    rdmol: Mol,
    random_seed: int = -1,
    placeholder_atomic_num: int = 6,
) -> int:
    """
    Embed a 3D conformer into a Mol in place, returning its ID (negative on failure)

    Linker atoms are swapped for hydrogen-free placeholder atoms (carbon by default) while embedding, which places
    the linkers at realistic bond lengths and avoids RDKit's distance-geometry failures on "*" atoms (e.g. two
    linkers 4 bonds apart). Chiral tags are respected

    N.B.: copied from with-prim-refactor (mupt/chemistry/rdkit/linkers.py) so core stays untouched
    """
    placeholder_mol = Chem.RWMol(rdmol)
    for atom in placeholder_mol.GetAtoms():
        if is_linker(atom):
            atom.SetAtomicNum(placeholder_atomic_num)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
    placeholder_mol.UpdatePropertyCache(strict=False)

    conformer_id = EmbedMolecule(placeholder_mol, randomSeed=random_seed)
    if conformer_id < 0:
        return conformer_id

    # atom indices are unchanged, so the conformer transfers directly
    return rdmol.AddConformer(
        Chem.Conformer(placeholder_mol.GetConformer(conformer_id)),
        assignId=True,
    )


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


#region Validation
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


def _check_embedded(conformer_idx: int, label: UnitLabel) -> None:
    """Check RDKit embedded coordinates for a unit"""
    if conformer_idx < 0:
        raise ValueError(f"RDKit failed to embed coordinates for unit {label!r}")


def _check_single_neighbor(linker: Chem.Atom) -> None:
    """Check a linker atom is bonded to exactly one atom"""
    if linker.GetDegree() != 1:
        raise ConnectorError(
            f"Linker atom {linker.GetIdx()} is bonded to {linker.GetDegree()} atoms; a linker must have exactly one"
        )
