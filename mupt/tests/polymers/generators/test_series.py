"""Tests for SeriesGenerator, and through it CompositeGenerator's helpers (adding and joining components)"""

import warnings

import numpy as np
import pytest
from networkx import Graph
from rdkit import Chem

from mupt.interfaces.rdkit.exporters import primitive_to_rdkit
from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.polymers.exceptions import ConventionError, UnknownComponentError
from mupt.polymers.generators import SeriesGenerator, ChainGenerator
from mupt.polymers.isomers import UnitKey
from mupt.polymers.models.isomerism import Isotactic, Syndiotactic
from mupt.polymers.models.sequence import SequenceAlternating
from mupt.polymers.models.size import SizeUniform
from mupt.polymers.topology import EDGE_BONDS, GRAPH_ENDS, NODE_COMPONENT_IDS, NODE_UNIT, validate_topology

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
MMA = "[*:1]CC(C)(C(=O)OC)[*:2]"
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
TFTPN = "N#Cc1c([*:1])c([*:3])c(C#N)c([*:2])c1[*:4]"


@pytest.fixture(scope="module")
def ps() -> ChainGenerator:
    return ChainGenerator({"sty": STYRENE}, size=3)


@pytest.fixture(scope="module")
def pmma() -> ChainGenerator:
    return ChainGenerator({"mma": MMA}, size=SizeUniform(2, 6))


def _graph(generator, seed: int = 0) -> Graph:
    G = generator.generate_topology(np.random.default_rng(seed))
    validate_topology(G, generator.template)
    return G


def _keys(G) -> list[UnitKey]:
    return [key for _, key in sorted(G.nodes(data=NODE_UNIT))]


#region Diblocks
def test_a_diblock_joins_the_last_exit_to_the_first_entry(ps, pmma) -> None:
    G = _graph(SeriesGenerator({"PS": ps, "PMMA": pmma}, order=["PS", "PMMA"]))
    n = G.number_of_nodes()

    assert [key.component for key in _keys(G)] == [("PS",)] * 3 + [("PMMA",)] * (n - 3)
    assert [ids for _, ids in sorted(G.nodes(data=NODE_COMPONENT_IDS))] == [(0,)] * 3 + [(1,)] * (n - 3)
    assert G.edges[2, 3][EDGE_BONDS] == (((2, 1), (3, 0)),)
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((n - 1, 1),)}


def test_a_diblock_realizes_under_block_composites(ps, pmma) -> None:
    universe = SeriesGenerator({"PS": ps, "PMMA": pmma}, order=["PS", "PMMA"]).realize(1, seed=0)
    chain = universe.children[0]

    assert [block.label for block in chain.children] == ["PS", "PMMA"]
    assert {unit.label for unit in chain.children[0].children} == {"sty"}
    assert {unit.label for unit in chain.children[1].children} == {"mma"}
    assert all(block.role == PrimitiveRole.UNASSIGNED.value for block in chain.children)
    assert len(Chem.GetMolFrags(primitive_to_rdkit(universe))) == 1


def test_the_length_is_the_sum_of_the_blocks(ps, pmma) -> None:
    generator = SeriesGenerator({"PS": ps, "PMMA": pmma}, order=["PS", "PMMA"])
    rng = np.random.default_rng(4)  # blocks draw in block order, from one stream
    expected = ps.generate_topology(rng).number_of_nodes() + pmma.generate_topology(rng).number_of_nodes()
    assert generator.generate_topology(np.random.default_rng(4)).number_of_nodes() == expected


def test_template_is_the_component_lexicon_s_object(ps, pmma) -> None:
    generator = SeriesGenerator({"PS": ps, "PMMA": pmma}, order=["PS", "PMMA"])
    assert generator.template(UnitKey("mma", component=("PMMA",))) is pmma.lexicon[UnitKey("mma")]


def test_each_block_keeps_its_own_isomerism() -> None:
    iso = ChainGenerator({"sty": STYRENE}, size=10, isomerism=[Isotactic()])
    syndio = ChainGenerator({"sty": STYRENE}, size=10, isomerism=[Syndiotactic()])
    keys = _keys(_graph(SeriesGenerator({"iso": iso, "syndio": syndio}, order=["iso", "syndio"])))
    senses = [key.isomer["tacticity"] for key in keys]

    assert len(set(senses[:10])) == 1
    assert all(a != b for a, b in zip(senses[10:], senses[11:]))


def test_a_seed_reproduces_a_batch(ps, pmma) -> None:
    generator = SeriesGenerator({"PS": ps, "PMMA": pmma}, order=["PS", "PMMA"])
    first, second = generator.generate_topologies(5, seed=9), generator.generate_topologies(5, seed=9)
    assert [_keys(G) for G in first] == [_keys(G) for G in second]


#region Repeats, nesting and bare units
def test_an_aba_triblock_gives_three_composites(ps, pmma) -> None:
    universe = SeriesGenerator({"PS": ps, "PMMA": pmma}, order=["PS", "PMMA", "PS"]).realize(1, seed=0)
    assert [block.label for block in universe.children[0].children] == ["PS", "PMMA", "PS"]


def test_block_copolymers_nest(ps, pmma) -> None:
    diblock = SeriesGenerator({"PS": ps, "PMMA": pmma}, order=["PS", "PMMA"])
    generator = SeriesGenerator({"AB": diblock, "C": ps}, order=["AB", "C"])
    G = _graph(generator)

    assert _keys(G)[0].component == ("AB", "PS")
    assert G.nodes[0][NODE_COMPONENT_IDS] == (0, 0)
    assert _keys(G)[-1].component == ("C",)

    chain = generator.realize(1, seed=0).children[0]
    assert [block.label for block in chain.children] == ["AB", "C"]
    assert [block.label for block in chain.children[0].children] == ["PS", "PMMA"]


def test_a_bare_unit_is_a_block(ps) -> None:
    G = _graph(SeriesGenerator({"PS": ps, "link": "[*:1]C(=O)[*:2]"}, order=["PS", "link", "PS"]))
    assert [key.label for key in _keys(G)] == ["sty"] * 3 + ["link"] + ["sty"] * 3


def test_ladder_blocks_join_both_strands() -> None:
    pim1 = ChainGenerator(
        {"ttsbi": TTSBI, "tftpn": TFTPN}, size=4, sequence=SequenceAlternating(["ttsbi", "tftpn"]),
    )
    G = _graph(SeriesGenerator({"A": pim1, "B": pim1}, order=["A", "B"]))
    assert len(G.edges[3, 4][EDGE_BONDS]) == 2


def test_a_wildcard_end_joins_the_next_block(pmma) -> None:
    linked = ChainGenerator({"sty": STYRENE, "link": "[*:1]CC[*]"}, size=2, end_groups={2: "link"})
    G = _graph(SeriesGenerator({"PS": linked, "PMMA": pmma}, order=["PS", "PMMA"]))

    link, first_mma = 2, 3
    assert G.edges[link, first_mma][EDGE_BONDS] == (((link, 1), (first_mma, 0)),)  # the wildcard bonds mma's 1


#region Join errors
def test_a_capped_inner_end_raises(pmma) -> None:
    capped = ChainGenerator({"sty": STYRENE, "MeE": "[*:1]C"}, size=3, end_groups={2: "MeE"})
    generator = SeriesGenerator({"PS": capped, "PMMA": pmma}, order=["PS", "PMMA"])
    with pytest.raises(ConventionError, match=r"Can't join the sites \[\] to"):
        generator.generate_topology(np.random.default_rng(0))


def test_incompatible_ends_raise(ps) -> None:
    reversed_ = SeriesGenerator({"PS": ps, "end": "[*:2]C[*:2]"}, order=["PS", "end"])  # 2 can't bond 2
    with pytest.raises(ConventionError, match="Can't join"):
        reversed_.generate_topology(np.random.default_rng(0))


#region Construction
@pytest.mark.parametrize(("order", "error", "match"), [
    (["PS"], ValueError, "at least two components in its order"),
    (["PS", "PI"], ValueError, r"Component\(s\) \['PI'\] of the order"),
    ("PS", TypeError, "sequence of component labels"),
    (["PS", ["PS"]], TypeError, r"The order must be labels \(str\), got \[\['PS'\]\] \(list\)"),
])
def test_bad_orders_raise(ps, order, error, match) -> None:
    with pytest.raises(error, match=match):
        SeriesGenerator({"PS": ps}, order=order)


def test_unused_components_warn(ps, pmma) -> None:
    with pytest.warns(UserWarning, match=r"\['PMMA'\] are never used"):
        SeriesGenerator({"PS": ps, "PMMA": pmma}, order=["PS", "PS"])


def test_adding_an_unknown_component_raises(ps) -> None:
    generator = SeriesGenerator({"PS": ps, "B": ps}, order=["PS", "B"])
    with pytest.raises(UnknownComponentError, match="'PI'"):
        generator._add_component(Graph(), "PI", np.random.default_rng(0))
