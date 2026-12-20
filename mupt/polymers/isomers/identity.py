"""Identity of a unit's isomer: canonical isomeric SMILES of its RDKit view"""

from rdkit import Chem
from rdkit.Chem import Mol

from ...chemistry.rdkit.linkers import is_linker


def canonical_identity(mol: Mol) -> str:
    """
    A string equal for two views exactly when they are the same isomer

    Canonical isomeric SMILES, keeping each linker's map number (its Connector's marker) and dropping any map number
    on a real atom. Independent of atom order; differs when stereo or the markers' placement differs

    Parameters
    ----------
    mol : Mol
        A unit's view (see rdkit_view), with stereo assigned; not modified

    Returns
    -------
    identity : str
        Canonical isomeric SMILES
    """
    mol = Mol(mol)
    for atom in mol.GetAtoms():
        if not is_linker(atom):
            atom.SetAtomMapNum(0)

    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
