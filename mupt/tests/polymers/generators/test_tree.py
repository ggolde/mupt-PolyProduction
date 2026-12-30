"""Tests for TreeGenerator: roles, core sites and bond checks at construction, drawing trees, and trees in composites"""

import warnings

from collections import Counter

import networkx as nx
import numpy as np
import pytest
from rdkit import Chem

from mupt.interfaces.rdkit.exporters import primitive_to_rdkit
from mupt.polymers.exceptions import ConventionError
from mupt.polymers.generators import ChainGenerator, GraftGenerator, SeriesGenerator, TreeGenerator
from mupt.polymers.isomers import MarkerSwap
from mupt.polymers.lexicon import UnitEntry
from mupt.polymers.models import GrowthFixed, GrowthMarkov, GrowthRandom
from mupt.polymers.topology import EDGE_BONDS, GRAPH_ENDS, NODE_UNIT, free_sites, validate_topology

CORE = "CCC(CO[*:2])(CO[*:2])CO[*:2]"  # TMP: three marker-2 connectors, no walks
BIS_MPA = "[*:1]C(=O)C(C)(CO[*:2])CO[*:2]"  # AB2: entry 0, exits 1 and 2
AB3 = "[*:1]C(=O)CCC(CO[*:2])(CO[*:2])CO[*:2]"  # AB3: entry 0, exits 1, 2 and 3
TERMINATOR = "[*][H]"  # no walks; its wildcard bonds any marker
NUMBERED_TERMINATOR = "[*:1][H]"  # no walks; bonds a marker 2 through a numbered connector
LINKER_CAP = "[*:1]CC[*]"  # no walks; bonds a marker 2 through its marker 1, leaving its wildcard free
CORE_WITH_5 = "CCC(CO[*:5])(CO[*:2])CO[*:2]"  # nothing in these tests bonds marker 5
OTHER = "[*:3]CC[*:4]"  # entry marker 3: bonds a marker 4, not a marker 2
TWO_ENTRIES = "[*:1]C([*:2])C([*:3])[*:4]"  # walks 1 -> 2 and 3 -> 4: two entries
WILD_BRANCH = "[*:1]C([*:2])[*]"  # a walk, and a wildcard
PEG = "[*:1]CCO[*:2]"


@pytest.fixture(scope="module")
def dendrimer() -> TreeGenerator:
    return TreeGenerator(
        {"core": CORE, "A": BIS_MPA, "terminator": TERMINATOR},
        core="core",
        generations=5,
        growth="A",
        end_groups={2: "terminator"},
    )


@pytest.fixture(scope="module")
def mixed() -> TreeGenerator:
    return TreeGenerator(
        {"core": CORE, "A": BIS_MPA, "B": AB3, "terminator": TERMINATOR},
        core="core",
        generations=3,
        growth=GrowthRandom({"A": 1, "B": 1, "terminator": 1}),
        end_groups={2: "terminator"},
    )


#region The example
def test_dendrimer_parameters(dendrimer) -> None:
    assert dendrimer.core == "core"
    assert dendrimer.generations == 5
    assert isinstance(dendrimer.growth, GrowthFixed) and dendrimer.growth.label == "A"
    assert dendrimer.end_groups == {2: "terminator"}
    assert dendrimer.allow_free_core_connectors is False
    assert repr(dendrimer) == "TreeGenerator(core='core', generations=5, growth=GrowthFixed('A'))"


def test_end_groups_are_a_copy(dendrimer) -> None:
    dendrimer.end_groups[2] = "A"
    assert dendrimer.end_groups == {2: "terminator"}


def test_every_core_connector_grows(dendrimer) -> None:
    assert dendrimer.growing_core_connectors == (0, 1, 2)
    assert dendrimer.free_core_connectors == ()


def test_roles_are_read_from_walks(mixed) -> None:
    assert mixed.branch_units == frozenset({"A", "B"})
    assert mixed.terminators == frozenset({"terminator"})
    assert (mixed.entry("A"), mixed.exits("A")) == (0, (1, 2))
    assert (mixed.entry("B"), mixed.exits("B")) == (0, (1, 2, 3))


def test_a_dendron_core_is_a_branch_unit_too() -> None:
    # N.B.: a core's sites come from compatibility, a branch unit's from its walks, so one label can be both. A's
    # entry (marker 1) bonds no A entry, so it stays free: the focal point of a dendron
    tree = TreeGenerator({"A": BIS_MPA}, core="A", generations=2, growth="A", allow_free_core_connectors=True)
    assert tree.growing_core_connectors == (1, 2)
    assert tree.free_core_connectors == (0,)
    assert tree.branch_units == frozenset({"A"})


def test_a_terminator_attaches_through_its_one_bondable_connector() -> None:
    tree = TreeGenerator(
        {"core": CORE, "A": BIS_MPA, "cap": LINKER_CAP},
        core="core",
        generations=2,
        growth=GrowthRandom({"A": 1, "cap": 1}),
    )
    assert tree.terminators == frozenset({"cap"})
    assert tree._attachments[("core", 0, "cap")] == 0  # its marker-1 connector, not its wildcard
    assert tree._attachments[("A", 1, "cap")] == 0


#region Core sites, by compatibility
def test_a_core_connector_nothing_bonds_raises() -> None:
    with pytest.raises(ConventionError, match=r"Core connector\(s\) \[0\] of 'core' have marker\(s\) \[5\].*"
                                              r"allow_free_core_connectors=True"):
        TreeGenerator({"core": CORE_WITH_5, "A": BIS_MPA}, core="core", generations=2, growth="A")


def test_a_core_connector_nothing_bonds_may_stay_free() -> None:
    tree = TreeGenerator(
        {"core": CORE_WITH_5, "A": BIS_MPA}, core="core", generations=2, growth="A", allow_free_core_connectors=True,
    )
    assert tree.growing_core_connectors == (1, 2)
    assert tree.free_core_connectors == (0,)


def test_free_core_connectors_get_no_end_groups() -> None:
    with pytest.raises(ConventionError, match=r"selector\(s\) \[5\] pick no open connector.*markers \[2\]"):
        TreeGenerator(
            {"core": CORE_WITH_5, "A": BIS_MPA, "t": TERMINATOR},
            core="core",
            generations=0,
            growth="A",
            end_groups={5: "t"},
            allow_free_core_connectors=True,
        )


def test_a_core_connector_only_some_children_bond_raises() -> None:
    with pytest.raises(ConventionError, match=r"Core connector 0 of 'core' \(marker 2\) grows, since \['A'\] bond "
                                              r"it through numbered connectors, but \['C'\] can't attach to it"):
        TreeGenerator({"core": CORE, "A": BIS_MPA, "C": OTHER}, core="core", generations=1,
                      growth=GrowthRandom({"A": 1, "C": 1}))


def test_a_core_nothing_can_grow_on_raises() -> None:
    with pytest.raises(ConventionError, match=r"Nothing the growth model can place on the core \(\['A'\]\) bonds any "
                                              r"connector of 'core' \(markers \[5\]\) without a wildcard"):
        TreeGenerator({"core": "C([*:5])[*:5]", "A": BIS_MPA}, core="core", generations=1, growth="A",
                      allow_free_core_connectors=True)


def test_a_core_without_connectors_raises_if_it_must_grow() -> None:
    with pytest.raises(ConventionError, match="no generation can grow"):
        TreeGenerator({"core": "C", "A": BIS_MPA}, core="core", generations=1, growth="A")


def test_a_bare_core_needs_no_growth() -> None:
    tree = TreeGenerator({"core": "C([*:5])[*:5]", "A": BIS_MPA}, core="core", generations=0, growth="A",
                         allow_free_core_connectors=True)
    assert tree.growing_core_connectors == ()


def test_a_wildcard_terminator_doesnt_make_a_reserved_core_connector_grow() -> None:
    # N.B.: only t's wildcard could bond the marker-5 handle, so it stays free; t still caps the marker-2 connectors
    tree = TreeGenerator(
        {"core": CORE_WITH_5, "A": BIS_MPA, "t": TERMINATOR},
        core="core",
        generations=2,
        growth=GrowthRandom({"A": 9, "t": 1}),
        allow_free_core_connectors=True,
    )
    assert tree.growing_core_connectors == (1, 2)
    assert tree.free_core_connectors == (0,)
    assert tree._attachments[("core", 1, "t")] == 0


def test_a_reserved_connector_only_a_wildcard_bonds_still_needs_the_flag() -> None:
    with pytest.raises(ConventionError, match=r"Core connector\(s\) \[0\] of 'core' have marker\(s\) \[5\].*"
                                              r"bonds without a wildcard"):
        TreeGenerator({"core": CORE_WITH_5, "A": BIS_MPA, "t": TERMINATOR}, core="core", generations=2,
                      growth=GrowthRandom({"A": 9, "t": 1}))


def test_a_dendron_can_grow_with_early_caps() -> None:
    tree = TreeGenerator(
        {"A": BIS_MPA, "t": TERMINATOR},
        core="A",
        generations=3,
        growth=GrowthRandom({"A": 9, "t": 1}),
        end_groups={2: "t"},
        allow_free_core_connectors=True,
    )
    assert (tree.growing_core_connectors, tree.free_core_connectors) == ((1, 2), (0,))
    for seed in range(5):
        G = _draw(tree, seed=seed)
        assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ()}
        assert free_sites(G, tree.template) == ((0, 0),)


def test_a_model_of_wildcard_terminators_alone_grows_nothing() -> None:
    with pytest.raises(ConventionError, match=r"Core connector\(s\) \[0, 1, 2\]"):
        TreeGenerator({"core": CORE, "t": TERMINATOR}, core="core", generations=1, growth="t")
    with pytest.raises(ConventionError, match="without a wildcard, so no generation can grow"):
        TreeGenerator({"core": CORE, "t": TERMINATOR}, core="core", generations=1, growth="t",
                      allow_free_core_connectors=True)
    bare = TreeGenerator({"core": CORE, "t": TERMINATOR}, core="core", generations=0, growth="t",
                         allow_free_core_connectors=True)
    assert bare.free_core_connectors == (0, 1, 2)


def test_a_numbered_terminator_makes_a_connector_grow() -> None:
    tree = TreeGenerator({"core": CORE, "t": NUMBERED_TERMINATOR}, core="core", generations=1, growth="t")
    assert tree.growing_core_connectors == (0, 1, 2)
    assert _labels(_draw(tree)) == Counter({"core": 1, "t": 3})


def test_a_wildcard_core_connector_stays_free() -> None:
    # N.B.: A's entry could bond the core's wildcard, but only through it, so it isn't a branch point
    tree = TreeGenerator({"core": "C([*])[*:2]", "A": BIS_MPA}, core="core", generations=1, growth="A",
                         allow_free_core_connectors=True)
    assert (tree.growing_core_connectors, tree.free_core_connectors) == ((1,), (0,))


#region Branch units
def test_a_branch_unit_with_two_entries_raises() -> None:
    with pytest.raises(ConventionError, match=r"branch unit 'L' has 2 distinct walk entries \[0, 2\]"):
        TreeGenerator({"core": CORE, "L": TWO_ENTRIES}, core="core", generations=1, growth="L")


def test_a_branch_unit_with_a_wildcard_raises() -> None:
    with pytest.raises(ConventionError, match="branch unit 'W' has a wildcard connector"):
        TreeGenerator({"core": CORE, "W": WILD_BRANCH}, core="core", generations=1, growth="W")


def test_a_child_that_cant_bond_an_exit_raises() -> None:
    growth = GrowthMarkov({"core": {"A": 1}, "A": {"A": 1, "C": 1}})
    with pytest.raises(ConventionError, match=r"The branch unit 'C' can't attach to connector 1 of 'A' \(marker 2\)"):
        TreeGenerator({"core": CORE, "A": BIS_MPA, "C": OTHER}, core="core", generations=2, growth=growth)


def test_only_parents_before_the_last_generation_are_checked() -> None:
    # N.B.: with one generation, A sits at the last one and gets no children, so neither C nor A's row matters
    growth = GrowthMarkov({"core": {"A": 1}, "A": {"A": 1, "C": 1}})
    TreeGenerator({"core": CORE, "A": BIS_MPA, "C": OTHER}, core="core", generations=1, growth=growth)
    TreeGenerator({"core": CORE, "A": BIS_MPA}, core="core", generations=1, growth=GrowthMarkov({"core": {"A": 1}}))


def test_a_parent_the_growth_model_has_no_row_for_raises() -> None:
    with pytest.raises(ValueError, match=r"can't grow on 'A', which the tree can reach at generation 1.*"
                                         r"no row for the parent 'A'"):
        TreeGenerator({"core": CORE, "A": BIS_MPA}, core="core", generations=2, growth=GrowthMarkov({"core": {"A": 1}}))


def test_the_core_needs_a_row() -> None:
    with pytest.raises(ValueError, match=r"can't grow on 'core', which the tree can reach at the core"):
        TreeGenerator({"core": CORE, "A": BIS_MPA}, core="core", generations=0, growth=GrowthMarkov({"A": {"A": 1}}))


def test_a_terminator_that_cant_bond_raises() -> None:
    with pytest.raises(ConventionError, match=r"The terminator 'C' can't attach to connector 0 of 'core'"):
        TreeGenerator({"core": "C([*:2])[*:2]", "A": BIS_MPA, "C": "[*:3]C"}, core="core", generations=1,
                      growth=GrowthRandom({"A": 1, "C": 1}))


#region End groups
def test_end_groups_cap_the_last_generations_exits(dendrimer) -> None:
    caps = dendrimer._caps
    assert list(caps) == ["A"]
    assert [(cap.selector, cap.key.label, cap.bonds, cap.leftovers) for cap in caps["A"]] == [
        (2, "terminator", ((1, 0),), ()),
        (2, "terminator", ((2, 0),), ()),
    ]


def test_end_groups_cap_every_branch_unit_that_can_be_last(mixed) -> None:
    assert set(mixed._caps) == {"A", "B"}
    assert len(mixed._caps["B"]) == 3


def test_with_no_generations_end_groups_cap_the_core() -> None:
    tree = TreeGenerator({"core": CORE, "A": BIS_MPA, "t": TERMINATOR}, core="core", generations=0, growth="A",
                         end_groups={2: "t"})
    assert list(tree._caps) == ["core"]
    assert len(tree._caps["core"]) == 3


def test_an_unused_end_group_selector_raises() -> None:
    with pytest.raises(ConventionError, match=r"selector\(s\) \[3\] pick no open connector after the last "
                                              r"generation \(2\); the open connectors there carry markers \[2\]"):
        TreeGenerator({"core": CORE, "A": BIS_MPA, "t": TERMINATOR}, core="core", generations=2, growth="A",
                      end_groups={3: "t"})


def test_end_groups_with_no_open_connectors_raise() -> None:
    # N.B.: every branch ends in a terminator, so nothing is open after the last generation
    with pytest.raises(ConventionError, match="there are none"):
        TreeGenerator({"core": CORE, "t": NUMBERED_TERMINATOR}, core="core", generations=2, growth="t",
                      end_groups={2: "t"})


def test_an_end_group_that_cant_cap_raises() -> None:
    with pytest.raises(ConventionError, match=r"The end group 2: 'bad' can't cap connector\(s\) \[1\] at the exits "
                                              r"of 'A' in the last generation"):
        TreeGenerator({"core": CORE, "A": BIS_MPA, "bad": "[*:3]C"}, core="core", generations=1, growth="A",
                      end_groups={2: "bad"})


#region Arguments
def test_an_unused_unit_warns() -> None:
    with pytest.warns(UserWarning, match=r"Unit\(s\) \['extra'\] of the lexicon are neither"):
        TreeGenerator({"core": CORE, "A": BIS_MPA, "extra": TERMINATOR}, core="core", generations=1, growth="A")


def test_a_unit_that_is_both_a_growth_unit_and_an_end_group_doesnt_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TreeGenerator({"core": CORE, "A": BIS_MPA, "t": TERMINATOR}, core="core", generations=1,
                      growth=GrowthRandom({"A": 1, "t": 1}), end_groups={2: "t"})


@pytest.mark.parametrize(("kwargs", "error", "match"), [
    (dict(lexicon=[CORE]), TypeError, "must be a mapping of label to unit"),
    (dict(lexicon={}), ValueError, "needs at least the core"),
    (dict(core=1), TypeError, "The core must be labels"),
    (dict(core="nope"), ValueError, "The core 'nope' isn't in the lexicon"),
    (dict(generations=-1), ValueError, "at least 0"),
    (dict(generations=True), TypeError, "generations must be an int"),
    (dict(generations=1.0), TypeError, "generations must be an int"),
    (dict(growth=3), TypeError, "growth must be a GrowthModel or a unit label"),
    (dict(growth="nope"), ValueError, r"can place unit\(s\) \['nope'\], which aren't in the lexicon"),
    (dict(end_groups={2: "nope"}), ValueError, r"End group\(s\) \['nope'\] aren't in the lexicon"),
    (dict(end_groups=[2]), TypeError, "End groups must be a mapping"),
])
def test_bad_arguments_raise(kwargs, error, match) -> None:
    arguments = dict(lexicon={"core": CORE, "A": BIS_MPA}, core="core", generations=1, growth="A") | kwargs
    with pytest.raises(error, match=match):
        TreeGenerator(arguments.pop("lexicon"), **arguments)


def test_numpy_generations_are_accepted() -> None:
    tree = TreeGenerator({"core": CORE, "A": BIS_MPA}, core="core", generations=np.int64(2), growth="A")
    assert tree.generations == 2 and type(tree.generations) is int


#region Drawing trees
def _draw(tree: TreeGenerator, seed: int = 0) -> nx.Graph:
    G = tree.generate_topology(np.random.default_rng(seed))
    validate_topology(G, tree.template)
    return G


def _labels(G: nx.Graph) -> Counter:
    return Counter(label for _, label in _node_labels(G))


def _node_labels(G: nx.Graph) -> list[tuple[int, str]]:
    return [(node, key.label) for node, key in G.nodes(data=NODE_UNIT)]


@pytest.fixture(scope="module")
def bis_mpa_lexicon() -> dict[str, str]:
    return {"core": CORE, "A": BIS_MPA, "terminator": TERMINATOR}


@pytest.mark.parametrize("generations", [0, 1, 2, 3, 5])
def test_a_perfect_dendrimer_has_the_formulas_unit_count(generations, bis_mpa_lexicon) -> None:
    tree = TreeGenerator(bis_mpa_lexicon, core="core", generations=generations, growth="A",
                         end_groups={2: "terminator"})
    G = _draw(tree)
    # N.B.: f = 3 core connectors, b = 2 exits per unit: 1 + f(b^g - 1)/(b - 1) units, f b^g open exits
    assert _labels(G) == Counter({"core": 1, "A": 3 * (2 ** generations - 1), "terminator": 3 * 2 ** generations})
    assert G.number_of_edges() == G.number_of_nodes() - 1 and nx.is_tree(G)


def test_nodes_are_numbered_core_then_generations_then_end_groups(dendrimer) -> None:
    G = _draw(dendrimer)
    depth = nx.single_source_shortest_path_length(G, 0)
    caps = [node for node, label in _node_labels(G) if label == "terminator"]
    units = [node for node, label in _node_labels(G) if label != "terminator"]
    assert [depth[node] for node in units] == sorted(depth[node] for node in units)
    assert min(caps) > max(units)
    assert [depth[node] for node in range(4)] == [0, 1, 1, 1]


def test_edges_are_written_parent_first(dendrimer) -> None:
    G = _draw(dendrimer)
    depth = nx.single_source_shortest_path_length(G, 0)
    for u, v, bonds in G.edges(data=EDGE_BONDS):
        ((parent, _), (child, _)), = bonds
        assert depth[child] == depth[parent] + 1


def test_children_attach_through_their_entries_to_their_parents_exits(dendrimer) -> None:
    G = _draw(dendrimer)
    for _, _, bonds in G.edges(data=EDGE_BONDS):
        ((parent, i), (child, j)), = bonds
        if parent == 0:
            assert i in (0, 1, 2)
        else:
            assert i in dendrimer.exits("A")
        assert j == 0  # A's entry, and the terminator's only connector


def test_a_perfect_dendrimer_leaves_nothing_free(dendrimer) -> None:
    G = _draw(dendrimer)
    assert free_sites(G, dendrimer.template) == ()
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}


def test_growth_fixed_draws_nothing(dendrimer) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    dendrimer.generate_topology(rng)
    assert rng.bit_generator.state == state


def test_terminators_end_their_branches(mixed) -> None:
    G = _draw(mixed, seed=3)
    depth = nx.single_source_shortest_path_length(G, 0)
    exits = {"A": 2, "B": 3}
    for node, label in _node_labels(G):
        children = [n for n in G.neighbors(node) if depth[n] > depth[node]]
        if label in exits:
            assert len(children) == exits[label]  # every exit filled, by a child or (at the last) an end group
        elif node != 0:
            assert children == []
    assert {label for _, label in _node_labels(G)} == {"core", "A", "B", "terminator"}


def test_one_uniform_per_open_site_per_generation(mixed) -> None:
    rng, reference = np.random.default_rng(11), np.random.default_rng(11)
    G = mixed.generate_topology(rng)
    depth = nx.single_source_shortest_path_length(G, 0)
    # N.B.: every node at generation 1 to 3 was drawn, one per open site; end groups (one deeper) draw nothing
    sites = Counter(depth[node] for node in G if 1 <= depth[node] <= mixed.generations)
    assert sites[1] == 3
    for generation in range(1, mixed.generations + 1):
        if sites[generation]:
            reference.random(sites[generation])
    assert rng.bit_generator.state == reference.bit_generator.state


def test_drawing_reproduces_with_a_seed(mixed) -> None:
    first = _draw(mixed, seed=5)
    again = _draw(mixed, seed=5)
    assert list(first.nodes(data=NODE_UNIT)) == list(again.nodes(data=NODE_UNIT))
    assert list(first.edges(data=EDGE_BONDS)) == list(again.edges(data=EDGE_BONDS))
    assert any(_labels(_draw(mixed, seed=seed)) != _labels(first) for seed in range(6, 12))


def test_growth_stops_early_once_every_branch_has_ended() -> None:
    tree = TreeGenerator({"core": CORE, "t": NUMBERED_TERMINATOR}, core="core", generations=4, growth="t")
    G = _draw(tree)
    assert _labels(G) == Counter({"core": 1, "t": 3})


def test_markov_growth_conditions_on_the_parent() -> None:
    tree = TreeGenerator(
        {"core": CORE, "A": BIS_MPA, "B": AB3, "t": TERMINATOR},
        core="core",
        generations=2,
        growth=GrowthMarkov({"core": {"B": 1}, "B": {"A": 1}}),
        end_groups={2: "t"},
    )
    G = _draw(tree)
    depth = nx.single_source_shortest_path_length(G, 0)
    by_depth = {d: {label for node, label in _node_labels(G) if depth[node] == d} for d in range(4)}
    assert by_depth == {0: {"core"}, 1: {"B"}, 2: {"A"}, 3: {"t"}}
    assert _labels(G) == Counter({"core": 1, "B": 3, "A": 9, "t": 18})


def test_a_linker_terminators_wildcard_stays_free_and_isnt_an_end() -> None:
    tree = TreeGenerator({"core": CORE, "cap": LINKER_CAP}, core="core", generations=1, growth="cap")
    G = _draw(tree)
    assert free_sites(G, tree.template) == ((1, 1), (2, 1), (3, 1))
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}


def test_no_generations_caps_the_core() -> None:
    tree = TreeGenerator({"core": CORE, "A": BIS_MPA, "t": TERMINATOR}, core="core", generations=0, growth="A",
                         end_groups={2: "t"})
    G = _draw(tree)
    assert _labels(G) == Counter({"core": 1, "t": 3})
    assert sorted(G.edges) == [(0, 1), (0, 2), (0, 3)]


def test_free_core_connectors_are_the_trees_start() -> None:
    tree = TreeGenerator({"A": BIS_MPA, "t": TERMINATOR}, core="A", generations=2, growth="A", end_groups={2: "t"},
                         allow_free_core_connectors=True)
    G = _draw(tree)
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ()}
    assert free_sites(G, tree.template) == ((0, 0),)
    assert _labels(G) == Counter({"A": 1 + 2 + 4, "t": 8})


def test_a_realized_dendrimer_is_one_molecule(bis_mpa_lexicon) -> None:
    tree = TreeGenerator(bis_mpa_lexicon, core="core", generations=2, growth="A", end_groups={2: "terminator"})
    universe = tree.realize(2, seed=0)
    assert len(universe.children) == 2
    for molecule in universe.children:
        assert len(molecule.children) == 1 + 9 + 12  # core, 3 + 6 A, 12 terminators
    assert len(Chem.GetMolFrags(primitive_to_rdkit(universe))) == 2


#region Composites
@pytest.fixture(scope="module")
def dendron() -> TreeGenerator:
    # N.B.: a bis-MPA core grows on its exits; its entry (marker 1) is the focal point, the tree's start
    return TreeGenerator({"A": BIS_MPA, "t": TERMINATOR}, core="A", generations=2, growth="A", end_groups={2: "t"},
                         allow_free_core_connectors=True)


def test_a_dendron_joins_a_chain_as_a_block(dendron) -> None:
    peg = ChainGenerator({"eg": PEG}, size=4)
    block = SeriesGenerator({"peg": peg, "dendron": dendron}, order=["peg", "dendron"])
    G = block.generate_topology(np.random.default_rng(0))
    validate_topology(G, block.template)

    labels = Counter(key.label for _, key in G.nodes(data=NODE_UNIT))
    assert labels == Counter({"eg": 4, "A": 7, "t": 8})
    ((u, i), (v, j)), = G.edges[3, 4][EDGE_BONDS]  # the last eg, then the dendron's core
    assert (u, v, j) == (3, 4, 0) and G.nodes[4][NODE_UNIT].component == ("dendron",)
    assert G.graph[GRAPH_ENDS]["start"] == ((0, 0),)  # the chain's free start; the dendron's end is empty
    assert G.graph[GRAPH_ENDS]["end"] == ()
    assert len(Chem.GetMolFrags(primitive_to_rdkit(block.realize(1, seed=0)))) == 1


def test_a_tree_cant_be_followed_by_a_block(dendron) -> None:
    peg = ChainGenerator({"eg": PEG}, size=2)
    block = SeriesGenerator({"peg": peg, "dendron": dendron}, order=["dendron", "peg"])
    with pytest.raises(ConventionError, match="Can't join the sites"):
        block.generate_topology(np.random.default_rng(0))


def test_dendrons_on_a_star_core_make_a_dendrimer(dendron, bis_mpa_lexicon) -> None:
    star = GraftGenerator({"core": CORE, "dendron": dendron}, backbone="core", grafts={2: "dendron"})
    G = star.generate_topology(np.random.default_rng(0))
    validate_topology(G, star.template)
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}
    whole = _draw(TreeGenerator(bis_mpa_lexicon, core="core", generations=3, growth="A", end_groups={2: "terminator"}))

    assert Counter(key.label for _, key in G.nodes(data=NODE_UNIT)) == Counter({"core": 1, "A": 21, "t": 24})
    assert _labels(whole) == Counter({"core": 1, "A": 21, "terminator": 24})


#region Only units the tree can place are checked
def _with_axes(label: str, smiles: str) -> UnitEntry:
    entry = UnitEntry.from_smiles(label, smiles)
    entry.add_axes([MarkerSwap({"swapped": (1, 2)})])
    return entry


@pytest.mark.parametrize(("lexicon", "core", "growth", "end_groups"), [
    ({"core": CORE, "A": "A-axes"}, "core", "A", {}),
    ({"A": "A-axes"}, "A", "A", {}),
    ({"core": CORE, "A": BIS_MPA, "t": "t-axes"}, "core", "A", {2: "t"}),
])
def test_a_unit_with_isomerism_axes_raises(lexicon, core, growth, end_groups) -> None:
    lexicon = {
        # N.B.: a marker swap needs both markers, so the end group is a linker
        label: (_with_axes(label, BIS_MPA if label == "A" else "[*:1]CC[*:2]") if unit.endswith("-axes") else unit)
        for label, unit in lexicon.items()
    }
    with pytest.raises(ValueError, match=r"carry isomerism axes .*'regiochemistry'.*doesn't support isomerism yet"):
        TreeGenerator(lexicon, core=core, generations=1, growth=growth, end_groups=end_groups,
                      allow_free_core_connectors=True)


def test_a_unit_entry_without_axes_is_fine() -> None:
    tree = TreeGenerator({"core": CORE, "A": UnitEntry.from_smiles("A", BIS_MPA)}, core="core", generations=1,
                         growth="A")
    assert tree.branch_units == frozenset({"A"})


def test_a_unit_the_model_never_draws_isnt_checked() -> None:
    tree = TreeGenerator({"core": CORE, "A": BIS_MPA, "L": TWO_ENTRIES}, core="core", generations=2,
                         growth=GrowthRandom({"A": 1, "L": 0}))
    assert tree.branch_units == frozenset({"A"})
    assert tree.terminators == frozenset()


def test_a_unit_beyond_the_last_generation_isnt_checked() -> None:
    # N.B.: L could only be drawn on A's exits, which get no children with one generation
    growth = GrowthMarkov({"core": {"A": 1}, "A": {"L": 1}})
    tree = TreeGenerator({"core": CORE, "A": BIS_MPA, "L": TWO_ENTRIES}, core="core", generations=1, growth=growth)
    assert tree.branch_units == frozenset({"A"})
    with pytest.raises(ConventionError, match="branch unit 'L' has 2 distinct walk entries"):
        TreeGenerator({"core": CORE, "A": BIS_MPA, "L": TWO_ENTRIES}, core="core", generations=2, growth=growth)


def test_terminators_are_the_placed_units_without_walks(mixed) -> None:
    assert mixed.terminators == frozenset({"terminator"})
