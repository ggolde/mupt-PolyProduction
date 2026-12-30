"""Tests for end groups: units of the lexicon, bonded to chain-end connectors picked by connector selectors"""

import numpy as np
import pytest
from rdkit import Chem

from mupt.interfaces.rdkit.exporters import primitive_to_rdkit
from mupt.polymers.conventions import ConnectorConventions, EntryExit, MarkerPairs
from mupt.polymers.exceptions import ConventionError, ModelError
from mupt.polymers.generators import ChainGenerator
from mupt.polymers.isomers import MarkerSwap
from mupt.polymers.lexicon import UnitEntry
from mupt.polymers.models.isomerism import Atactic, RegioRandom
from mupt.polymers.models.sequence import SequenceAlternating, SequenceRandom
from mupt.polymers.topology import EDGE_BONDS, GRAPH_ENDS, NODE_UNIT, validate_topology

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
TFTPN = "N#Cc1c([*:1])c([*:3])c(C#N)c([*:2])c1[*:4]"
PIM1 = {"ttsbi": TTSBI, "tftpn": TFTPN}
PIM1_SEQUENCE = SequenceAlternating(["ttsbi", "tftpn"])
METHYLS = {"MeS": "[*:2]C", "MeE": "[*:1]C"}  # under PairedMarkers, one cap per end
METHYL_CAPS = {1: "MeS", 2: "MeE"}


def _graph(generator, seed: int = 0):
    G = generator.generate_topology(np.random.default_rng(seed))
    validate_topology(G, generator.template)
    return G


def _labels(G) -> list:
    return [key.label for _, key in sorted(G.nodes(data=NODE_UNIT))]


def _smiles(generator, seed: int = 0) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(primitive_to_rdkit(generator.realize(1, seed=seed))))


def _canonical(smiles: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


#region Single-connector end groups
def test_end_groups_cap_both_ends_in_chain_order() -> None:
    generator = ChainGenerator({"sty": STYRENE} | METHYLS, size=3, end_groups=METHYL_CAPS)
    G = _graph(generator)

    assert _labels(G) == ["MeS", "sty", "sty", "sty", "MeE"]  # start cap, units, end cap
    assert G.edges[0, 1][EDGE_BONDS] == (((0, 0), (1, 0)),)  # cap first at the start
    assert G.edges[3, 4][EDGE_BONDS] == (((3, 1), (4, 0)),)  # chain first at the end
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}
    assert "*" not in _smiles(generator)  # no linkers left
    assert _smiles(generator) == _canonical("CCC(c1ccccc1)CC(c1ccccc1)CC(C)c1ccccc1")


def test_realized_residues_follow_the_chain() -> None:
    generator = ChainGenerator({"sty": STYRENE} | METHYLS, size=3, end_groups=METHYL_CAPS)
    chain = generator.realize(1, seed=0).children[0]
    assert [unit.label for unit in chain.children] == ["MeS", "sty", "sty", "sty", "MeE"]


def test_a_start_only_end_group_leaves_the_end_free() -> None:
    G = _graph(ChainGenerator({"sty": STYRENE, "MeS": "[*:2]C"}, size=3, end_groups={1: "MeS"}))
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ((3, 1),)}


def test_one_end_group_for_both_ends() -> None:
    conventions = ConnectorConventions(compatibility=MarkerPairs({1: {2, 5}, 2: {1, 5}, 5: {1, 2}}))
    generator = ChainGenerator(
        {"sty": STYRENE, "Me": "[*:5]C"}, size=3, end_groups={1: "Me", 2: "Me"}, conventions=conventions,
    )

    assert _labels(_graph(generator)) == ["Me", "sty", "sty", "sty", "Me"]
    assert "*" not in _smiles(generator)


def test_a_linker_end_group_s_other_connector_becomes_the_end() -> None:
    generator = ChainGenerator({"sty": STYRENE, "link": "[*:2]CCO[*:5]"}, size=3, end_groups={1: "link"})
    G = _graph(generator)

    assert _labels(G) == ["link", "sty", "sty", "sty"]
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 1),), "end": ((3, 1),)}


#region Wildcards
def test_a_wildcard_caps_both_ends() -> None:
    generator = ChainGenerator(
        {"sty": STYRENE, "init": "CC(C)(C#N)[*:2]", "H": "[*][H]"}, size=3, end_groups={1: "init", 2: "H"},
    )
    G = _graph(generator)

    assert _labels(G) == ["init", "sty", "sty", "sty", "H"]
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}
    assert _smiles(generator) == _canonical("CC(C)(C#N)CC(c1ccccc1)CC(c1ccccc1)CCc1ccccc1")


def test_a_wildcard_caps_every_strand_of_a_ladder() -> None:
    generator = ChainGenerator(
        PIM1 | {"H": "[*][H]"}, size=4, sequence=PIM1_SEQUENCE, end_groups={1: "H", 2: "H", 3: "H", 4: "H"},
    )
    G = _graph(generator)

    assert _labels(G) == ["H", "H", "ttsbi", "tftpn", "ttsbi", "tftpn", "H", "H"]
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}


def test_a_wildcard_in_a_repeat_unit_raises() -> None:
    with pytest.raises(ConventionError, match="'sty' has a wildcard"):
        ChainGenerator({"sty": "[*:1]CC(c1ccccc1)*"}, size=3)


def test_a_linker_cap_bonds_through_its_numbered_connector() -> None:
    generator = ChainGenerator({"sty": STYRENE, "link": "[*:1]CC[*]"}, size=3, end_groups={2: "link"})
    G = _graph(generator)

    assert G.edges[2, 3][EDGE_BONDS] == (((2, 1), (3, 0)),)  # the chain's 2 bonds the cap's 1
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((3, 1),)}  # the wildcard is the new end


#region Ladders
def test_one_cap_spans_both_strands() -> None:
    generator = ChainGenerator(
        PIM1 | {"span": "[*:2]c1ccccc1[*:4]", "H": "[*][H]"},
        size=4,
        sequence=PIM1_SEQUENCE,
        end_groups={(1, 3): "span", 2: "H", 4: "H"},
    )
    G = _graph(generator)

    assert _labels(G) == ["span", "ttsbi", "tftpn", "ttsbi", "tftpn", "H", "H"]  # one span, not one per strand
    assert len(G.edges[0, 1][EDGE_BONDS]) == 2
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}
    assert len(Chem.GetMolFrags(primitive_to_rdkit(generator.realize(1, seed=0)))) == 1


def test_each_ladder_strand_gets_its_own_cap() -> None:
    generator = ChainGenerator(
        PIM1 | {"H1": "[*:2][H]", "H3": "[*:4][H]", "F2": "[*:1]F", "F4": "[*:3]F"},
        size=4,
        sequence=PIM1_SEQUENCE,
        end_groups={1: "H1", 3: "H3", 2: "F2", 4: "F4"},
    )
    G = _graph(generator)

    assert _labels(G) == ["H1", "H3", "ttsbi", "tftpn", "ttsbi", "tftpn", "F2", "F4"]
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}
    assert all(len(bonds) == 1 for u, v, bonds in G.edges(data=EDGE_BONDS) if min(u, v) < 2 or max(u, v) > 5)


def test_separate_selectors_give_separate_copies() -> None:
    generator = ChainGenerator(
        PIM1 | {"span": "[*:2]c1ccccc1[*:4]"}, size=4, sequence=PIM1_SEQUENCE, end_groups={1: "span", 3: "span"},
    )
    G = _graph(generator)

    assert _labels(G)[:2] == ["span", "span"]  # one copy per strand, each bonded once
    assert len(G.edges[0, 2][EDGE_BONDS]) == len(G.edges[1, 2][EDGE_BONDS]) == 1
    assert len(G.graph[GRAPH_ENDS]["start"]) == 2  # each copy's other connector


def test_a_selector_spanning_both_ends_raises() -> None:
    with pytest.raises(ConventionError, match=r"start of .*only part of one of the connector selector \(3, 4\)"):
        ChainGenerator(PIM1 | {"cap": "[*:4]CC[*:3]"}, size=4, sequence=PIM1_SEQUENCE, end_groups={(3, 4): "cap"})


#region Varying widths
def test_end_groups_on_a_chain_of_varying_widths() -> None:
    conventions = ConnectorConventions(traversal=EntryExit(entries={1, 4, 6}, exits={2, 3, 5}))
    generator = ChainGenerator(
        {"A": "[*:1]Cc1cc([*:3])c([*:5])cc1", "B": "[*:4]c1ccc([*:2])cc1[*:6]", "Me": "[*:2]C", "H": "[*][H]"},
        size=3,
        sequence=SequenceAlternating(["A", "B"]),
        end_groups={1: "Me", 3: "H", 5: "H"},
        conventions=conventions,
    )
    G = _graph(generator)

    assert _labels(G) == ["Me", "A", "B", "A", "H", "H"]
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}


#region Construction checks
def test_a_selector_that_picks_nothing_raises() -> None:
    with pytest.raises(ConventionError, match=r"selector\(s\) \[5\] pick no connector.*starts carry markers \[1\]"):
        ChainGenerator({"sty": STYRENE, "H": "[*][H]"}, size=3, end_groups={5: "H"})


def test_an_end_group_that_cant_bond_its_group_raises() -> None:
    with pytest.raises(ConventionError, match=r"end group 1: 'bad' can't cap connector\(s\) \[0\] at the start"):
        ChainGenerator({"sty": STYRENE, "bad": "[*:1]C"}, size=3, end_groups={1: "bad"})


def test_an_end_group_that_bonds_its_group_two_ways_raises() -> None:
    with pytest.raises(ConventionError, match="2 ways to bond"):
        ChainGenerator({"sty": STYRENE, "bis": "[*:2]CC[*:2]"}, size=3, end_groups={1: "bis"})


def test_end_groups_get_no_axes_from_unrestricted_models() -> None:
    swap = RegioRandom({"swapped": (1, 2)}, prob={RegioRandom.UNSWAPPED: 0.5, "swapped": 0.5})
    generator = ChainGenerator(
        {"sty": STYRENE} | METHYLS, size=6, isomerism=[Atactic(), swap], end_groups={1: "MeS", 2: "MeE"},
    )

    assert generator.lexicon.entry("MeS").axes == {}
    assert len(generator.lexicon.get_keys("MeS")) == 1
    for G in generator.generate_topologies(10, seed=0):  # a swapped unit's start is marker 2, so MeE caps it
        assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}


def test_the_default_sequence_uses_repeat_units_only() -> None:
    generator = ChainGenerator({"sty": STYRENE} | METHYLS, size=2, end_groups=METHYL_CAPS)
    assert generator.sequence.labels == {"sty"}
    assert generator.end_groups == METHYL_CAPS


@pytest.mark.parametrize(("kwargs", "error", "match"), [
    ({"end_groups": {1: "nope"}}, ValueError, r"End group\(s\) \['nope'\] aren't in the lexicon"),
    ({"end_groups": {1: ["MeS"]}}, TypeError, r"End groups must be labels \(str\), got \[\['MeS'\]\] \(list\)"),
    ({"end_groups": ["MeS"]}, TypeError, "End groups must be a mapping"),
    ({"end_groups": {"MeS": "MeS"}}, TypeError, "ints >= 1"),
    ({"end_groups": {1: "MeS", (1, 3): "MeE"}}, ValueError, "Marker 1 is in two connector selectors"),
    ({"end_groups": {1: "sty"}}, ValueError, r"Every unit of the lexicon is an end group"),
    ({"end_groups": METHYL_CAPS, "isomerism": [Atactic(units=["MeS"])]}, ModelError, r"end group\(s\) \['MeS'\]"),
    ({"end_groups": METHYL_CAPS, "sequence": SequenceRandom({"sty": 1, "MeS": 1})}, ValueError, "can emit end group"),
])
def test_bad_end_groups_raise(kwargs, error, match) -> None:
    lexicon = {"sty": STYRENE} | (METHYLS if kwargs.get("end_groups") != {1: "sty"} else {})
    with pytest.raises(error, match=match):
        ChainGenerator(lexicon, size=3, **kwargs)


def test_an_end_group_with_isomerism_axes_raises() -> None:
    cap = UnitEntry.from_smiles("cap", "[*:1]CC[*:2]")
    cap.add_axes([MarkerSwap({"swapped": (1, 2)})])
    with pytest.raises(ValueError, match=r"End group\(s\) \['cap'\] carry isomerism axes .*end groups have no isomers"):
        ChainGenerator({"eg": "[*:1]CCO[*:2]", "cap": cap}, size=2, end_groups={2: "cap"})
