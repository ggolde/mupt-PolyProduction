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
    bondable,
    free_sites,
    group_sites,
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
        {"sty": STYRENE, "ttsbi": TTSBI, "doubled": DOUBLED, "H": "[*][H]", "link": "[*:2]CCO[*:5]",
         "wild_link": "[*:1]CC[*]", "two_wild": "[*]CC[*]"},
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

    with pytest.raises(ConventionError, match="2 ways to bond") as error:
        pair_connectors(exits, entries)
    assert "strand" not in str(error.value) and "wildcard" not in str(error.value)


#region Numbered connectors before wildcards
def test_a_numbered_connector_is_preferred_over_a_wildcard(lexicon) -> None:
    wild_link = free_connectors(lexicon[UnitKey("wild_link")])  # marker 1, then a wildcard
    (_, exit_) = free_connectors(lexicon[STY])
    assert pair_connectors([exit_], wild_link, partial=True) == ((0, 0),)  # 2 bonds 1, not the wildcard


def test_the_preference_is_over_the_whole_pairing(lexicon) -> None:
    wild_link = list(reversed(free_connectors(lexicon[UnitKey("wild_link")])))  # the wildcard first
    entry, exit_ = free_connectors(lexicon[STY])
    # N.B.: exit_ bonds 1 or the wildcard, entry only the wildcard; only one pairing bonds both
    assert pair_connectors([exit_, entry], wild_link) == ((0, 1), (1, 0))


def test_wildcards_that_tie_still_raise(lexicon) -> None:
    (_, exit_) = free_connectors(lexicon[STY])
    with pytest.raises(ConventionError, match="2 ways to bond.*each with 1 wildcard bond"):
        pair_connectors([exit_], free_connectors(lexicon[UnitKey("two_wild")]), partial=True)


def test_a_wildcard_bonds_any_marker_but_not_a_wildcard(lexicon) -> None:
    (wildcard,), (entry, exit_) = free_connectors(lexicon[UnitKey("H")]), free_connectors(lexicon[STY])
    assert bondable(wildcard, entry) and bondable(exit_, wildcard)
    assert not bondable(wildcard, wildcard)
    assert bondable(exit_, entry) and not bondable(entry, entry)  # otherwise, Connector.bondable_with


def test_partial_pairing_leaves_extra_downstream_connectors_free(lexicon) -> None:
    link = free_connectors(lexicon[UnitKey("link")])  # markers 2 and 5
    assert pair_connectors(_entries(lexicon, STY), link, partial=True) == ((0, 0),)
    with pytest.raises(ConventionError, match="Can't pair 1 upstream"):
        pair_connectors(_entries(lexicon, STY), link)
    with pytest.raises(ConventionError, match="Can't pair 2 upstream"):
        pair_connectors(link, _entries(lexicon, STY), partial=True)  # upstream may not be the wider


#region Grouping
SITES = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]
MARKERS = [2, 1, 4, 3, 2, 2]


def test_a_bare_marker_picks_each_connector_alone() -> None:
    assert group_sites(SITES, MARKERS, [2]) == ((2, ((0, 0),)), (2, ((1, 0),)), (2, ((1, 1),)))


def test_a_tuple_picks_one_connector_per_marker_on_a_node() -> None:
    assert group_sites(SITES, MARKERS, [(3, 1), 4]) == (((3, 1), ((0, 1), (0, 3))), (4, ((0, 2),)))


def test_a_repeated_marker_in_a_tuple_is_a_multiset() -> None:
    sites, markers = [(0, 0), (0, 1), (1, 0), (1, 1)], [2, 2, 2, 2]
    assert group_sites(sites, markers, [(2, 2)]) == (((2, 2), ((0, 0), (0, 1))), ((2, 2), ((1, 0), (1, 1))))


@pytest.mark.parametrize(("selectors", "match"), [
    ([(1, 2)], "only part of one"),  # node 1 has two 2s but no 1
    ([(2, 2), 1], "only part of one"),  # node 0 has one 2
])
def test_bad_groups_raise(selectors, match) -> None:
    with pytest.raises(ConventionError, match=match):
        group_sites(SITES, MARKERS, selectors)


def test_more_than_one_group_on_a_node_raises() -> None:
    with pytest.raises(ConventionError, match=r"Node 1 has 2 of marker 2, which make more than one group of .* \(2,\)"):
        group_sites(SITES, MARKERS, [(2,)])


@pytest.mark.parametrize(("selectors", "error", "match"), [
    ([0], TypeError, "ints >= 1"),
    ([(1, "a")], TypeError, "ints >= 1"),
    ([True], TypeError, "ints >= 1"),
    ([()], ValueError, "at least one marker"),
    ([1, (1, 3)], ValueError, "Marker 1 is in two connector selectors"),
])
def test_bad_selectors_raise(selectors, error, match) -> None:
    with pytest.raises(error, match=match):
        group_sites(SITES, MARKERS, selectors)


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
