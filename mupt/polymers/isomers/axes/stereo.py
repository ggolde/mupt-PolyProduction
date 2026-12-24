"""
Stereo isomerism axes, and the backbone frame their values are defined in

A stereo value (StereoSense) is defined relative to a unit's BACKBONE, not to how its SMILES happens to be written.
The backbone is the unit's walks (see conventions): one path per walk, from the entry linker to the exit linker. At
each backbone stereocenter, the neighbors are put in a canonical order:
    1. the entry-side backbone neighbor, then the exit-side one (walk by walk)
    2. the side group X: the side neighbor of highest CIP rank (H always ranks lowest), with ties broken by
       closeness to the entry-side backbone neighbor, avoiding the center (i.e. around a shared ring)
    3. the remaining neighbor (usually H)
PLUS is counterclockwise in that order, and MINUS clockwise. Equivalently, with the backbone drawn vertically (entry
up) in a Fischer projection, X sits on one fixed side for PLUS and on the other for MINUS, so equal values always mean
"same side", for any pair of units and however their SMILES were written. That is what makes "isotactic" meaningful
between different units (e.g. styrene and methyl methacrylate).

A center whose side neighbors still tie after the tie-break isn't stereogenic in this frame, and is left out.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from operator import itemgetter
from typing import TYPE_CHECKING, ClassVar, Optional

from rdkit import Chem
from rdkit.Chem import Mol

from ....chemistry.rdkit.linkers import anchor_and_linker_idxs, is_linker, num_linkers
from ....mupr.primitives.primitive import Primitive

from ..._common import Walk
from ...exceptions import ConnectorError, IsomerValueError
from ..identity import canonical_identity
from .base import IsomerismAxis

if TYPE_CHECKING:
    from ...lexicon.entry import UnitEntry

type ConnectorAtoms = tuple[int, int]  # (anchor idx, linker idx) of one free Connector in a view
type Path = list[int]  # atom indices along one walk: entry linker, entry anchor, ..., exit anchor, exit linker
type Frame = dict[int, tuple[int, ...]]  # backbone stereocenter -> its neighbors in canonical order


#region StereoSense
class StereoSense(IntEnum):
    """The sense of a stereo element in the backbone frame: PLUS (counterclockwise) or MINUS (clockwise)"""
    PLUS = 1
    MINUS = -1

    def __neg__(self) -> "StereoSense":
        return StereoSense(-int(self))

    def __str__(self) -> str:
        return "+" if (self is StereoSense.PLUS) else "-"


# friendly spellings accepted by coerce, besides StereoSense members and the ints 1 and -1
_SENSE_ALIASES: dict[str, StereoSense] = {
    "+": StereoSense.PLUS,
    "plus": StereoSense.PLUS,
    "-": StereoSense.MINUS,
    "minus": StereoSense.MINUS,
}

# a sense's chiral tag, for neighbors in canonical order
_CANONICAL_TAG = {
    StereoSense.PLUS: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    StereoSense.MINUS: Chem.ChiralType.CHI_TETRAHEDRAL_CW,
}
_OPPOSITE_TAG = {
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
}


#region BackboneTacticity
@dataclass(frozen=True)
class BackboneTacticity(IsomerismAxis[StereoSense]):
    """
    The sense of every backbone stereocenter of a unit, all set to one value

    Has no parameters, so every unit's tacticity axis is the same axis. Applies to a unit when a walk through it
    passes a stereocenter whose side group can be chosen
    """
    name: ClassVar[str] = "tacticity"
    order: ClassVar[int] = 10

    def domain(self, entry: "UnitEntry") -> tuple[StereoSense, ...]:
        frame = backbone_frame(entry.view, walk_paths(entry.view, entry.walks))
        return (StereoSense.PLUS, StereoSense.MINUS) if frame else ()

    def apply(
        self,
        unit: Primitive,
        value: StereoSense,
        entry: "UnitEntry",
    ) -> Primitive:
        _check_sense(value)

        ## 1) the unit as it is now, and its backbone
        mol = entry.view_of(unit)
        paths = walk_paths(mol, entry.conventions.walks(entry.label, unit))

        ## 2) the target stereo, set at every backbone stereocenter
        target = stereo_variant(mol, backbone_frame(mol, paths), value)

        ## 3) reuse the unit if its geometry already has that stereo; otherwise embed the target
        if canonical_identity(target) == canonical_identity(mol):
            return unit

        return entry.unit_from_mol(target)

    def coerce(self, value: object) -> StereoSense:
        """Accepts StereoSense, 1, -1, "+", "-", "plus" and "minus" (any case)"""
        if isinstance(value, StereoSense):
            return value
        if isinstance(value, int) and not isinstance(value, bool) and value in (1, -1):
            return StereoSense(value)
        if isinstance(value, str) and (value.lower() in _SENSE_ALIASES):
            return _SENSE_ALIASES[value.lower()]

        raise IsomerValueError(
            f"{value!r} isn't a value of axis {self.name!r}; allowed: StereoSense.PLUS / MINUS, 1 / -1, "
            f"or one of {sorted(_SENSE_ALIASES)}"
        )


#region The backbone
def connector_atoms(mol: Mol) -> tuple[ConnectorAtoms, ...]:
    """
    The anchor and linker atom indices of each free Connector in a view, in free_connectors order

    Relies on the view's layout (see UnitEntry.view_of): linkers come last, in free_connectors order

    Raises
    ------
    ConnectorError
        If a linker isn't bonded to exactly one real atom
    """
    pairs = tuple(sorted(anchor_and_linker_idxs(mol), key=itemgetter(1)))
    _check_every_linker_matched(mol, pairs)

    return pairs


def walk_paths(mol: Mol, walks: Sequence[Walk]) -> list[Path]:
    """
    Atom indices along each walk of a view: entry linker, entry anchor, ..., exit anchor, exit linker

    Between the anchors is the shortest path, or the single anchor when both connectors sit on one atom
    """
    connectors = connector_atoms(mol)

    paths = []
    for entry, exit_ in walks:
        (entry_anchor, entry_linker), (exit_anchor, exit_linker) = connectors[entry], connectors[exit_]
        if entry_anchor == exit_anchor:
            between = [entry_anchor]  # single-atom backbone, e.g. [*:1][CH](C)[*:2]
        else:
            between = list(Chem.GetShortestPath(mol, entry_anchor, exit_anchor))
        paths.append([entry_linker, *between, exit_linker])

    return paths


def backbone_atoms(paths: Sequence[Path]) -> set[int]:
    """Real atoms on any walk's path (linkers excluded)"""
    return {idx for path in paths for idx in path[1:-1]}


def backbone_frame(mol: Mol, paths: Sequence[Path]) -> Frame:
    """
    Every backbone stereocenter of a view, with its neighbors in canonical order (see module docstring)

    Centers whose side neighbors tie are left out, since they aren't stereogenic in the backbone frame
    """
    centers = _potential_backbone_stereocenters(mol, paths)
    if not centers:
        return {}

    ranks = _cip_ranks(mol)
    frame = {}
    for center in centers:
        if (order := canonical_neighbors(mol, center, paths, ranks)) is not None:
            frame[center] = order

    return frame


def _potential_backbone_stereocenters(mol: Mol, paths: Sequence[Path]) -> list[int]:
    """Indices of potential tetrahedral stereocenters on the backbone"""
    backbone = backbone_atoms(paths)
    return sorted(
        info.centeredOn
        for info in Chem.FindPotentialStereo(Chem.Mol(mol), cleanIt=True, flagPossible=True)
        if (info.type == Chem.StereoType.Atom_Tetrahedral) and (info.centeredOn in backbone)
    )


#region Canonical neighbor order
def canonical_neighbors(
    mol: Mol,
    center: int,
    paths: Sequence[Path],
    cip_ranks: Optional[Sequence[int]] = None,
) -> Optional[tuple[int, ...]]:
    """
    A backbone stereocenter's neighbors in canonical order (see module docstring)

    Returns None if its side neighbors tie, so it has no side group to choose
    """
    _check_four_neighbors(mol, center)

    ## 1) backbone neighbors, entry side before exit side, walk by walk
    ordered: list[int] = []
    for path in paths:
        if center in path[1:-1]:
            i = path.index(center)
            ordered += [idx for idx in (path[i - 1], path[i + 1]) if idx not in ordered]

    ## 2) side neighbors, X first. Ranked by CIP rank; ties between constitutionally equivalent groups (e.g. TTSBI's
    # two CH2 arms) are broken by closeness to the entry-side backbone neighbor, avoiding the center
    side = [nbr.GetIdx() for nbr in mol.GetAtomWithIdx(center).GetNeighbors() if nbr.GetIdx() not in ordered]
    if side:
        ranks = cip_ranks if (cip_ranks is not None) else _cip_ranks(mol)
        distance = _distances_avoiding(mol, start=ordered[0], avoid=center)

        def priority(idx: int) -> tuple[int, float]:
            return (ranks[idx], -distance.get(idx, float("inf")))

        side.sort(key=priority, reverse=True)
        if (len(side) > 1) and (priority(side[0]) == priority(side[1])):
            return None
        ordered += side

    return tuple(ordered)


def _cip_ranks(mol: Mol) -> list[int]:
    """Legacy CIP rank of every atom (higher = higher priority), ignoring map numbers"""
    ranked = Chem.Mol(mol)
    for atom in ranked.GetAtoms():
        atom.SetAtomMapNum(0)  # markers would otherwise sway the ranks

    Chem.AssignStereochemistry(ranked, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    _check_cip_ranks(ranked)

    return [int(atom.GetProp("_CIPRank")) for atom in ranked.GetAtoms()]


def _distances_avoiding(mol: Mol, start: int, avoid: int) -> dict[int, int]:
    """Bond distances from one atom to every atom reachable without passing through another"""
    distances = {start: 0}
    frontier = [start]
    while frontier:
        next_frontier = []
        for idx in frontier:
            for nbr in mol.GetAtomWithIdx(idx).GetNeighbors():
                j = nbr.GetIdx()
                if (j != avoid) and (j not in distances):
                    distances[j] = distances[idx] + 1
                    next_frontier.append(j)
        frontier = next_frontier

    return distances


def _permutation_parity(first: Sequence[int], second: Sequence[int]) -> int:
    """0 if second is an even permutation of first, 1 if odd"""
    position = {idx: i for i, idx in enumerate(first)}
    permutation = [position[idx] for idx in second]

    parity = 0
    for i in range(len(permutation)):
        while permutation[i] != i:  # sort by swaps, counting them
            j = permutation[i]
            permutation[i], permutation[j] = permutation[j], permutation[i]
            parity ^= 1

    return parity


#region Setting stereo
def stereo_variant(mol: Mol, frame: Frame, sense: StereoSense) -> Mol:
    """
    A copy of a Mol with every stereocenter of a backbone frame set to one sense

    Any stereo the input had at those centers is replaced; other stereocenters (e.g. in side chains) are untouched
    """
    _check_sense(sense)

    variant = Chem.Mol(mol)
    for center, canonical in frame.items():
        # RDKit tags are relative to the order of the atom's bonds, so convert
        atom = variant.GetAtomWithIdx(center)
        bond_order = [bond.GetOtherAtomIdx(center) for bond in atom.GetBonds()]
        tag = _CANONICAL_TAG[sense]
        if _permutation_parity(canonical, bond_order):
            tag = _OPPOSITE_TAG[tag]
        atom.SetChiralTag(tag)

    Chem.AssignStereochemistry(variant, cleanIt=False, force=True)
    return variant


#region Validation
def _check_sense(sense: object) -> None:
    """Check a value is a StereoSense (coerce friendly input first)"""
    if not isinstance(sense, StereoSense):
        raise IsomerValueError(f"Expected a StereoSense (PLUS or MINUS), got {sense!r}; coerce friendly input first")


def _check_every_linker_matched(mol: Mol, pairs: tuple[ConnectorAtoms, ...]) -> None:
    """Check every linker atom was found bonded to exactly one real atom"""
    if len(pairs) != (expected := num_linkers(mol)):
        matched = {linker_idx for _, linker_idx in pairs}
        unmatched = [atom.GetIdx() for atom in mol.GetAtoms() if is_linker(atom) and atom.GetIdx() not in matched]
        raise ConnectorError(
            f"Linker atoms {unmatched} aren't bonded to exactly one real atom ({len(pairs)} of {expected} linkers are)"
        )


def _check_four_neighbors(mol: Mol, center: int) -> None:
    """Check a stereocenter has 4 explicit neighbors"""
    if (degree := mol.GetAtomWithIdx(center).GetDegree()) != 4:
        raise ValueError(f"Stereocenter {center} needs 4 explicit neighbors (add hydrogens), has {degree}")


def _check_cip_ranks(mol: Mol) -> None:
    """Check RDKit assigned a CIP rank to every atom"""
    if not all(atom.HasProp("_CIPRank") for atom in mol.GetAtoms()):
        raise RuntimeError("RDKit didn't assign CIP ranks; legacy stereo perception may be turned off")
