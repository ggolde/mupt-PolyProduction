"""Tests for the unit library: every SMILES is a usable unit, and the units build the polymers they're named for"""

import numpy as np
import pytest
from rdkit import Chem

from mupt.interfaces.rdkit.exporters import primitive_to_rdkit
from mupt.polymers import (
    BranchedGenerator,
    ChainGenerator,
    GraftGenerator,
    SequenceAlternating,
    SeriesGenerator,
    SizePoisson,
    TreeGenerator,
    UnitGenerator,
    library,
)
from mupt.polymers.library import (
    BRANCH_UNITS,
    CONJUGATED,
    CORES,
    END_GROUPS,
    GRAFT_UNITS,
    LADDER,
    RING_OPENING,
    STEP_GROWTH,
    UNITS,
    VINYL,
)

CATEGORIES = [VINYL, RING_OPENING, STEP_GROWTH, CONJUGATED, LADDER, CORES, BRANCH_UNITS, GRAFT_UNITS, END_GROUPS]
CHAIN_UNITS = {**VINYL, **RING_OPENING, **STEP_GROWTH, **CONJUGATED, "pim1": LADDER["pim1"]}
AA_BB = {  # the units that alternate, and the whole repeat unit they make
    "pet": ("ethylene_glycol", "terephthaloyl"),
    "nylon66": ("hexamethylenediamine", "adipoyl"),
    "pim1": ("ttsbi", "tftpn"),
}


def _molecule(generator) -> Chem.Mol:
    return primitive_to_rdkit(generator.realize(1, seed=0))


def _one_fragment(generator) -> bool:
    return len(Chem.GetMolFrags(_molecule(generator))) == 1


#region The units
def test_units_holds_every_category_with_unique_labels() -> None:
    assert sum(len(category) for category in CATEGORIES) == len(UNITS)
    assert all(UNITS[label] == smiles for category in CATEGORIES for label, smiles in category.items())
    assert library.UNITS is UNITS


@pytest.mark.parametrize("label", sorted(UNITS))
def test_every_unit_is_a_smiles_a_generator_accepts(label) -> None:
    assert isinstance(UNITS[label], str)
    assert Chem.MolFromSmiles(UNITS[label]) is not None
    UnitGenerator(UNITS[label], label=label)


@pytest.mark.parametrize("label", sorted(CHAIN_UNITS))
def test_every_chain_unit_builds_one_chain(label) -> None:
    assert _one_fragment(ChainGenerator({label: CHAIN_UNITS[label]}, size=3))


@pytest.mark.parametrize("whole", sorted(AA_BB))
def test_aa_bb_units_alternate_into_their_whole_repeat_unit(whole) -> None:
    a, b = AA_BB[whole]
    halves = ChainGenerator({a: UNITS[a], b: UNITS[b]}, size=6, sequence=SequenceAlternating([a, b]))
    repeat = ChainGenerator({whole: UNITS[whole]}, size=3)
    smiles = [Chem.MolToSmiles(Chem.RemoveHs(_molecule(generator))) for generator in (halves, repeat)]
    assert smiles[0] == smiles[1]


def test_pim1_is_a_ladder() -> None:
    G = ChainGenerator({"pim1": UNITS["pim1"]}, size=3).generate_topology(np.random.default_rng(0))
    assert [len(bonds) for _, _, bonds in G.edges(data="bonds")] == [2, 2]


#region The architectures they build
def test_a_star_on_a_core() -> None:
    arm = ChainGenerator({"sty": UNITS["styrene"], "H": UNITS["H"]}, size=4, end_groups={2: "H"})
    assert _one_fragment(GraftGenerator({"core": UNITS["silicon_core"], "arm": arm}, "core", {2: "arm"}))


def test_a_dendrimer_from_a_core_and_a_branch_unit() -> None:
    tree = TreeGenerator({"core": UNITS["eda_core"], "pamam": UNITS["pamam_branch"], "H": UNITS["H"]}, core="core",
                         generations=2, growth="pamam", end_groups={2: "H"})
    assert _one_fragment(tree)


def test_a_bottlebrush_from_the_graft_units() -> None:
    backbone = ChainGenerator({"m": UNITS["mma_graftable"], "H": UNITS["H"]}, size=5, end_groups={1: "H", 2: "H"})
    side = ChainGenerator({"eo": UNITS["peg_side"], "Me": UNITS["methyl"]}, size=3, end_groups={6: "Me"})
    assert _one_fragment(GraftGenerator({"backbone": backbone, "side": side}, "backbone", {6: "side"}))


def test_a_branched_polymer_from_a_branch_point() -> None:
    strand = ChainGenerator({"e": UNITS["ethylene"]}, size=4)
    branched = BranchedGenerator({"strand": strand, "branch": UNITS["lcb_branch"], "H": UNITS["H"]}, "strand",
                                 SizePoisson(3), "branch", end_groups={1: "H", 2: "H"})
    assert _one_fragment(branched)


def test_a_block_copolymer_with_initiator_fragments() -> None:
    mpeg = ChainGenerator({"eo": UNITS["ethylene_oxide"], "OMe": UNITS["methoxy"]}, size=4, end_groups={1: "OMe"})
    pla = ChainGenerator({"la": UNITS["lactic_acid"], "H": UNITS["H"]}, size=4, end_groups={2: "H"})
    assert _one_fragment(SeriesGenerator({"peg": mpeg, "pla": pla}, order=["peg", "pla"]))
