"""Writers which convert the MuPT molecular representation out to RDKit Mols"""

from typing import Optional

import numpy as np
from networkx import Graph, MultiGraph

from rdkit.Chem.rdchem import Atom, BondType, Mol, RWMol, Conformer
from rdkit.Geometry import Point3D

from ... import TOOLKIT_NAME
from ...trees.subselect import NodePredicate, primoprogenitors
from ...chemistry.core import BOND_ORDER, BOND_ORDER_ATTR
from ...chemistry.rdkit.rdprops import assign_property_to_rdobj
from ...chemistry.rdkit.labelling import RDMOL_NAME_WRITE_PROP
from ...chemistry.conversion import element_to_rdkit_atom
from ...geometry.arraytypes import Vector3

from ...mupr.primitives.primitive import Primitive
from ...mupr.primitives.simple.atomic import AtomicPrimitive
from ...mupr.primitives.predicates import is_atom, is_atomizable
from ...mupr.connection.connectors import Connector

LINKER_ATTR: str = "is_linker"  # node attribute flagging Connector-valued linker nodes

# bond orders are assumed to map to covalent bonds only (e.g. 1.0 <- SINGLE, 1.5 <- AROMATIC);
BONDTYPE_FROM_ORDER: dict[float, BondType] = {
    1.0 : BondType.SINGLE,
    1.5 : BondType.AROMATIC,
    2.0 : BondType.DOUBLE,
}

# GG: this can be moved to be integrated into a class method 
# or combined with the normal method
# I do not believe adding external primitives (not satisfying the predicate)
# into a vertical + horizontal cross section is intuitive behavior
def cross_section_with_linkers(
    primitive: Primitive,
    predicate: NodePredicate[Primitive],
    add_linker_nodes: bool = True,
) -> Graph:
    """
    Cross-section of a Primitive bounded to its own hierarchy that replaces
    both free and external connectors with linker nodes that are Connector objects.

    Nodes are the sub-Primitives selected by the predicate (attr LINKER_ATTR=False),
    plus one Connector node (attr LINKER_ATTR=True) for every Connector which is
    either free or bonded to something outside the Primitive

    Edges carry only the bond order
    Upconverted to a MultiGraph if any pair of nodes share more than one connection
    """
    nodes: list[Primitive] = list(primoprogenitors(primitive, predicate=predicate))
    internal: set[Primitive] = set(nodes)

    xsec: Graph | MultiGraph = Graph()
    xsec.add_nodes_from(nodes, **{LINKER_ATTR: False})
    multigraph_conversion_made: bool = False
    visited: set[Primitive] = set()

    for node in nodes:
        # bonds to other nodes in the cross-section
        bonded_inside: set[Connector] = set()
        seen_neighbors: set[Primitive] = set()
        for our_conn, _, neighbor in node.neighbors_with_connectors(predicate):
            if neighbor not in internal:
                continue  # becomes a linker below
            bonded_inside.add(our_conn)  # must be marked even if the edge was already added

            if neighbor in visited:
                continue  # edge already added from the neighbor's side; avoid double-counting

            # upconvert to multigraph the first time a duplicate edge is encountered
            if (not multigraph_conversion_made) and (neighbor in seen_neighbors):
                xsec = MultiGraph(xsec)
                multigraph_conversion_made = True

            xsec.add_edge(node, neighbor, **{BOND_ORDER_ATTR: our_conn.bond_order})
            seen_neighbors.add(neighbor)

        # everything else leading out of the node becomes a linker
        if add_linker_nodes:
            external_conns: list[Connector] = list(node.connections.connectors_free) + [
                conn
                for conn in node.connections.connectors_bound
                if node not in conn.neighbor.holder.path  # skip bonds internal to a coarse node
            ]
            for conn in external_conns:
                if conn not in bonded_inside:
                    xsec.add_node(conn, **{LINKER_ATTR: True})
                    xsec.add_edge(node, conn, **{BOND_ORDER_ATTR: conn.bond_order})

        visited.add(node)

    return xsec


def atomic_primitive_to_rdkit_atom(atomic_primitive: AtomicPrimitive) -> Atom:
    """Convert an atomic Primitive to an RDKit Atom"""
    if not isinstance(atomic_primitive, AtomicPrimitive):
        raise ValueError("Cannot export non-atomic Primitive to RDKit Atom")

    # GG: aromaticity and stereo are not jobs for the atomic converter
    # they are properties of atoms when in a molecule, should be handled
    # during RDKit mol construction
    atom = element_to_rdkit_atom(atomic_primitive.element)
    for key, value in atomic_primitive.metadata.items():
        assign_property_to_rdobj(atom, key, value, preserve_type=True)

    return atom

def _add_atom(
    atom: AtomicPrimitive,
    mol: RWMol,
    conf: Conformer,
    default_atom_position: Vector3,
) -> int:
    """Add an atomic Primitive to a writable Mol and Conformer, returning its index"""
    # add atom
    idx = mol.AddAtom(atomic_primitive_to_rdkit_atom(atom))

    # update conformer position
    position = atom.shape.centroid if (atom.shape is not None) else default_atom_position
    conf.SetAtomPosition(idx, Point3D(*map(float, position)))

    return idx


def _add_linker(
    conn: Connector,
    mol: RWMol,
    conf: Conformer,
    default_atom_position: Vector3,
) -> int:
    """Add a "*" linker atom for a Connector to a writable Mol and Conformer, returning its index"""
    # add linker, carrying integer labels as atom map numbers
    linker = Atom(0)
    if isinstance(conn.label, int) and not isinstance(conn.label, bool):
        linker.SetAtomMapNum(conn.label)
    idx = mol.AddAtom(linker)

    # update conformer position
    position = conn.linker.position if conn.has_bond_vector else default_atom_position
    conf.SetAtomPosition(idx, Point3D(*map(float, position)))

    return idx


def _add_bond(
    mol: RWMol,
    idx1: int,
    idx2: int,
    bondtype: BondType,
    metadata: dict,
) -> None:
    """Add a bond (with metadata as props) to a writable Mol, flagging aromaticity"""
    # add bond
    mol.AddBond(idx1, idx2, order=bondtype)
    bond = mol.GetBondBetweenAtoms(idx1, idx2)

    # update atom info if aromatic
    if bondtype == BondType.AROMATIC:
        bond.SetIsAromatic(True)
        mol.GetAtomWithIdx(idx1).SetIsAromatic(True)
        mol.GetAtomWithIdx(idx2).SetIsAromatic(True)

    for key, value in metadata.items():
        assign_property_to_rdobj(bond, key, value, preserve_type=True)

# DEV: should normal rdkit export require RES name map? 
# I think PDB logic should be a seperate module
def primitive_to_rdkit(
    primitive: Primitive,
    default_atom_position: Optional[Vector3] = None,
) -> Mol:
    """
    Convert an atomizable Primitive hierarchy to a single RDKit Mol

    Atoms and bonds are read from the atomic cross-section of the hierarchy.
    Every Connector which does not lead to another exported atom (i.e. free Connectors,
    or bonds out of the exported Primitive) becomes a "*" linker atom, carrying
    the Connector's label as its atom map number if that label is an int
    """
    # validate
    if not is_atomizable(primitive):
        raise ValueError("Cannot export Primitive with non-atomic parts to RDKit Mol")

    xsec = cross_section_with_linkers(primitive, is_atom)
    if xsec.is_multigraph():
        raise ValueError("Atoms joined by more than one connection can't be exported as RDKit bonds")

    # handle default position
    if default_atom_position is None:
        default_atom_position = np.zeros(3, dtype=float)

    ## instantiate (linkers are nodes too, so the node count is the final atom count)
    mol = RWMol()
    conf = Conformer(xsec.number_of_nodes())
    idxs: dict[AtomicPrimitive | Connector, int] = {}

    ## 1) add atoms and linkers
    for node, is_linker in xsec.nodes(data=LINKER_ATTR):
        if is_linker:
            idxs[node] = _add_linker(
                conn=node, 
                mol=mol, 
                conf=conf,
                default_atom_position=default_atom_position,
            )
        else:
            idxs[node] = _add_atom(
                atom=node,
                mol=mol,
                conf=conf,
                default_atom_position=default_atom_position,
            )

    ## 2) add bonds
    for node1, node2, bond_order in xsec.edges(data=BOND_ORDER_ATTR):
        linker = next((node for node in (node1, node2) if xsec.nodes[node][LINKER_ATTR]), None)
        if linker is None:  # atom-atom: only the (lossy) bond order is known
            bondtype, metadata = BONDTYPE_FROM_ORDER[bond_order], {}
        else:  # atom-linker: the Connector knows its exact bond type
            bondtype, metadata = linker.bondtype, linker.metadata

        _add_bond(
            mol=mol,
            idx1=idxs[node1],
            idx2=idxs[node2],
            bondtype=bondtype,
            metadata=metadata,
        )

    ## 3) add geometry
    mol.AddConformer(conf, assignId=True)

    ## 4) add Mol-level data
    assign_property_to_rdobj(mol, "origin", TOOLKIT_NAME, preserve_type=True)
    for key, value in primitive.metadata.items():
        assign_property_to_rdobj(mol, key, value, preserve_type=True)
    if primitive.label is not None:
        mol.SetProp(RDMOL_NAME_WRITE_PROP, str(primitive.label))

    mol = mol.GetMol()
    mol.UpdatePropertyCache(strict=False)  # exporter doesn't sanitize; left to the caller

    return mol
