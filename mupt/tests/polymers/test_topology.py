"""Tests for topology graphs: connector pairing, free sites, validation, and the walks of a key's template"""

from dataclasses import replace

import pytest
from networkx import Graph

from mupt.polymers.conventions import free_connectors
from mupt.polymers.exceptions import ConventionError, TopologyError
from mupt.polymers.isomers import UnitKey
from mupt.polymers.isomers.axes.regio import MarkerSwap
from mupt.polymers.lexicon import Lexicon
from mupt.polymers.topology import (
    EDGE_BONDS,
    NODE_COMPONENT_IDS,
    NODE_UNIT,
    free_sites,
    pair_connectors,
    validate_topology,
)

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
DOUBLED = "[*:1]CC([*:1])CC([*:2])C[*:2]"  # two strands with the same markers, so pairing is ambiguous

STY = UnitKey("sty")


@pytest.fixture(scope="module")
def lexicon() -> Lexicon:
    """styrene, TTSBI with a flip (markers 1 <-> 3: the entries trade strands), and a doubled-marker unit"""
    return Lexicon.from_units(
        {"sty": STYRENE, "ttsbi": TTSBI, "doubled": DOUBLED},
        axes={"ttsbi": [MarkerSwap({"flipped": (1, 3)})]},
    )


def _markers(connectors) -> list[int]:
    return [next(iter(connector.linker.markers)) for connector in connectors]


def _exits(lexicon: Lexicon, key: UnitKey) -> list:
    connectors = free_connectors(lexicon[key])
    return [connectors[exit_] for _, exit_ in lexicon.walks(key)]


def _entries(lexicon: Lexicon, key: UnitKey) -> list:
    connectors = free_connectors(lexicon[key])
    return [connectors[entry] for entry, _ in lexicon.walks(key)]


def _dimer() -> Graph:
    """A valid styrene dimer: node 0's exit (connector 1) bonded to node 1's entry (connector 0)"""
    G = Graph()
    G.add_nodes_from([(0, {NODE_UNIT: STY}), (1, {NODE_UNIT: STY})])
    G.add_edge(0, 1, **{EDGE_BONDS: (((0, 1), (1, 0)),)})
    return G


#region Lexicon.walks
def test_walks_follow_the_template_after_its_axes(lexicon) -> None:
    unswapped = lexicon.get_key("ttsbi", regiochemistry="unswapped")
    flipped = lexicon.get_key("ttsbi", regiochemistry="flipped")

    assert lexicon.walks(unswapped) == lexicon.entry("ttsbi").walks == ((2, 0), (3, 1))
    assert lexicon.walks(flipped) == ((2, 1), (3, 0))  # the entries trade strands; the exits don't move


#region Pairing
def test_pair_connectors_bonds_an_exit_to_the_next_entry(lexicon) -> None:
    assert pair_connectors(_exits(lexicon, STY), _entries(lexicon, STY)) == ((0, 0),)


def test_pair_connectors_pairs_ladder_strands_by_marker(lexicon) -> None:
    key = lexicon.get_key("ttsbi", regiochemistry="unswapped")
    exits, entries = _exits(lexicon, key), _entries(lexicon, key)

    assert _markers(exits) == [2, 4] and _markers(entries) == [1, 3]
    assert pair_connectors(exits, entries) == ((0, 0), (1, 1))
    assert pair_connectors(list(reversed(exits)), entries) == ((0, 1), (1, 0))


def test_a_flipped_unit_bonds_the_other_strand(lexicon) -> None:
    upstream = lexicon.get_key("ttsbi", regiochemistry="unswapped")
    exits = _exits(lexicon, upstream)

    partners = {}
    for variant in ("unswapped", "flipped"):
        key = lexicon.get_key("ttsbi", regiochemistry=variant)
        entries = _entries(lexicon, key)
        ((_, j), _) = pair_connectors(exits, entries)  # the partner of the marker-2 exit
        partners[variant] = free_connectors(lexicon[key]).index(entries[j])

    assert partners == {"unswapped": 2, "flipped": 3}  # the same marker, on the other entry atom


def test_pair_connectors_raises_when_nothing_bonds(lexicon) -> None:
    with pytest.raises(ConventionError, match=r"No way to bond upstream markers \[1\]"):
        pair_connectors(_entries(lexicon, STY), _entries(lexicon, STY))


def test_pair_connectors_raises_on_mismatched_widths(lexicon) -> None:
    ladder = lexicon.get_key("ttsbi", regiochemistry="unswapped")
    with pytest.raises(ConventionError, match="Can't pair 1 upstream"):
        pair_connectors(_exits(lexicon, STY), _entries(lexicon, ladder))


def test_pair_connectors_raises_with_nothing_to_pair(lexicon) -> None:
    with pytest.raises(ConventionError, match="Nothing to pair"):
        pair_connectors([], _entries(lexicon, STY))


def test_pair_connectors_raises_when_ambiguous(lexicon) -> None:
    connectors = free_connectors(lexicon[UnitKey("doubled")])
    exits = [c for c in connectors if _markers([c]) == [2]]
    entries = [c for c in connectors if _markers([c]) == [1]]

    with pytest.raises(ConventionError, match="2 ways to bond"):
        pair_connectors(exits, entries)


#region Reading
def test_free_sites_are_the_unbonded_connectors(lexicon) -> None:
    assert free_sites(_dimer(), lexicon.__getitem__) == ((0, 0), (1, 1))


#region Validation
def test_a_valid_topology_passes(lexicon) -> None:
    validate_topology(_dimer(), lexicon.__getitem__)


def test_component_ids_may_accompany_a_component_path(lexicon) -> None:
    G = _dimer()
    for node in G:
        G.nodes[node][NODE_UNIT] = replace(STY, component=("PS",))
        G.nodes[node][NODE_COMPONENT_IDS] = (0,)

    validate_topology(G, lambda key: lexicon[replace(key, component=())])


def _set_unit(value):
    def mutate(G):
        G.nodes[0][NODE_UNIT] = value
    return mutate


def _set_bonds(value):
    def mutate(G):
        G.edges[0, 1][EDGE_BONDS] = value
    return mutate


def _no_unit(G):
    del G.nodes[0][NODE_UNIT]


def _self_loop(G):
    G.add_edge(0, 0, **{EDGE_BONDS: (((0, 0), (0, 1)),)})


def _bond_on_other_nodes(G):
    G.add_node(2, **{NODE_UNIT: STY})
    G.edges[0, 1][EDGE_BONDS] = (((0, 1), (2, 0)),)


def _connector_used_twice(G):
    G.add_node(2, **{NODE_UNIT: STY})
    G.add_edge(1, 2, **{EDGE_BONDS: (((1, 0), (2, 0)),)})  # node 1's entry is already bonded to node 0


def _component_ids_wrong_length(G):
    G.nodes[0][NODE_UNIT] = replace(STY, component=("PS",))
    G.nodes[0][NODE_COMPONENT_IDS] = (0, 1)


def _component_path_without_ids(G):
    G.nodes[0][NODE_UNIT] = replace(STY, component=("PS",))


@pytest.mark.parametrize(
    "mutate, match",
    [
        (_no_unit, "needs a UnitKey"),
        (_set_unit("sty"), "needs a UnitKey"),
        (_set_unit(UnitKey("nylon")), "can't be looked up"),
        (_component_ids_wrong_length, "needs a tuple of 1 int"),
        (_component_path_without_ids, "needs a tuple of 1 int"),
        (_self_loop, "self-loop"),
        (_set_bonds(()), "non-empty tuple of bonds"),
        (_set_bonds(((0, 1),)), "isn't of the form"),
        (_bond_on_other_nodes, "joins nodes 0 and 2"),
        (_set_bonds((((0, 2), (1, 0)),)), r"has 2 free connector\(s\)"),
        (_set_bonds((((0, True), (1, 0)),)), r"has 2 free connector\(s\)"),
        (_connector_used_twice, "bonded on edge"),
        (_set_bonds((((0, 0), (1, 0)),)), "can't bond"),  # entry to entry
    ],
)
def test_validate_topology_rejects(lexicon, mutate, match) -> None:
    G = _dimer()
    mutate(G)

    # N.B.: lookups go through a router that strips component paths, so only the component_ids checks fire for them
    with pytest.raises(TopologyError, match=match):
        validate_topology(G, lambda key: lexicon[replace(key, component=())])


def test_a_lexicon_rejects_component_keys_as_a_topology_error(lexicon) -> None:
    G = _dimer()
    G.nodes[0][NODE_UNIT] = replace(STY, component=("PS",))
    G.nodes[0][NODE_COMPONENT_IDS] = (0,)

    with pytest.raises(TopologyError, match="can't be looked up"):
        validate_topology(G, lexicon.__getitem__)
