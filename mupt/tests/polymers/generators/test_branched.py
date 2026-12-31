"""Tests for BranchedGenerator, and the composite helpers it adds: partial joins and end groups"""

import networkx as nx
import numpy as np
import pytest
from networkx import Graph
from rdkit import Chem

from mupt.interfaces.rdkit.exporters import primitive_to_rdkit

from mupt.polymers.conventions import connector_marker, free_connectors
from mupt.polymers.exceptions import ConventionError
from mupt.polymers.generators import FREE, ChainGenerator, GraftGenerator, SeriesGenerator
from mupt.polymers.generators.base import CompositeGenerator, _next_instance
from mupt.polymers._common import ComponentLabel
from mupt.polymers.generators.branched import ROOT, BranchedGenerator
from mupt.polymers.models import (
    GrowthFixed,
    GrowthMarkov,
    GrowthRandom,
    SizeMonodisperse,
    SizePoisson,
    SizeUniform,
    coerce_growth,
)
from mupt.polymers.topology import EDGE_BONDS, GRAPH_ENDS, NODE_COMPONENT_IDS, NODE_UNIT, free_sites, validate_topology

STRAND = "[*:1]CC[*:2]"
AB2 = "[*:1]C(C[*:2])C[*:2]"  # one entry (marker 1), two exits (marker 2)
AB3 = "[*:1]C(C[*:2])(C[*:2])C[*:2]"
LINEAR = "[*:1]CO[*:2]"  # one exit only: not a branch point
TWO_ENTRIES = "[*:1]C([*:1])C[*:2]"
H_START = "[*:2][H]"  # caps a marker-1 connector
H_END = "[*:1][H]"  # caps a marker-2 connector
LINKER = "[*:2]CC[*]"  # caps a marker-1 connector through its marker 2, its wildcard left free


@pytest.fixture(scope="module")
def strand() -> ChainGenerator:
    return ChainGenerator({"a": STRAND}, size=3)


#region Composite helpers
class _Probe(CompositeGenerator):
    """A composite whose generation is a test's own calls to the helpers"""

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        raise NotImplementedError


def _probe(strand: ChainGenerator, **caps: str) -> tuple[_Probe, Graph, dict]:
    """A probe with the strand and some caps, and a graph holding one strand"""
    probe = _Probe({"strand": strand, **caps})
    G = Graph()
    ends = probe._add_component(G, "strand", np.random.default_rng(0))
    return probe, G, ends


def test_instance_ids_follow_the_order_components_are_added(strand) -> None:
    probe, G, _ = _probe(strand, he=H_END)
    for label in ("he", "strand", "he"):
        probe._add_component(G, label, np.random.default_rng(0))
    assert [G.nodes[node][NODE_COMPONENT_IDS][0] for node in G.nodes] == [0, 0, 0, 1, 2, 2, 2, 3]
    assert _next_instance(G) == 4
    assert _next_instance(Graph()) == 0


def test_the_next_instance_of_a_graph_built_otherwise_is_found_by_a_scan() -> None:
    G = Graph()
    G.add_node(0, **{NODE_COMPONENT_IDS: (5,)})
    G.add_node(7, **{NODE_COMPONENT_IDS: (2,)})  # N.B.: not numbered 0, 1, ...: the last node isn't n - 1
    assert _next_instance(G) == 6


def test_a_partial_join_leaves_the_extra_sites_free(strand) -> None:
    probe, G, ends = _probe(strand, linker=LINKER)
    probe._add_component(G, "linker", np.random.default_rng(0))
    probe._join(G, ends["start"], probe._free_sites_of(G, [3]), partial=True)
    assert G.edges[0, 3][EDGE_BONDS] == (((0, 0), (3, 0)),)  # through the linker's marker 2, not its wildcard
    assert probe._free_sites_of(G, [3]) == [(3, 1)]
    validate_topology(G, probe.template)


def test_a_join_without_partial_needs_equal_sites(strand) -> None:
    probe, G, ends = _probe(strand, linker=LINKER)
    probe._add_component(G, "linker", np.random.default_rng(0))
    with pytest.raises(ConventionError, match="Can't join the sites"):
        probe._join(G, ends["start"], probe._free_sites_of(G, [3]))


def test_free_sites_of_skip_bonded_connectors(strand) -> None:
    probe, G, ends = _probe(strand)
    assert probe._free_sites_of(G, G.nodes) == [*ends["start"], *ends["end"]]


def test_end_groups_cap_each_picked_site(strand) -> None:
    probe, G, ends = _probe(strand, hs=H_START, he=H_END)
    probe._add_end_groups(G, [*ends["start"], *ends["end"]], {1: "hs", 2: "he"}, np.random.default_rng(0), "the test")
    assert G.number_of_nodes() == 3 + 2
    assert [G.nodes[node][NODE_UNIT].component for node in (3, 4)] == [("hs",), ("he",)]
    assert probe._free_sites_of(G, G.nodes) == []
    validate_topology(G, probe.template)


def test_end_groups_leave_unpicked_sites_and_a_cap_s_other_connectors_free(strand) -> None:
    probe, G, ends = _probe(strand, linker=LINKER)
    probe._add_end_groups(G, [*ends["start"], *ends["end"]], {1: "linker"}, np.random.default_rng(0), "the test")
    assert probe._free_sites_of(G, G.nodes) == [*ends["end"], (3, 1)]


def test_each_end_group_is_its_own_instance(strand) -> None:
    probe = _Probe({"strand": strand, "he": H_END})
    G = Graph()
    ends = [probe._add_component(G, "strand", np.random.default_rng(0))["end"] for _ in range(2)]
    probe._add_end_groups(G, [*ends[0], *ends[1]], {2: "he"}, np.random.default_rng(0), "the test")
    assert G.number_of_nodes() == 6 + 2
    assert probe._free_sites_of(G, G.nodes) == [(0, 0), (3, 0)]


def test_an_end_group_that_cant_cap_raises(strand) -> None:
    probe, G, ends = _probe(strand, he=H_END)
    with pytest.raises(ConventionError, match=r"The end group 1: 'he' can't cap \[\(0, 0\)\] at the test"):
        probe._add_end_groups(G, ends["start"], {1: "he"}, np.random.default_rng(0), "the test")


def test_an_incomplete_end_group_raises(strand) -> None:
    probe, G, ends = _probe(strand, he=H_END)
    with pytest.raises(ConventionError, match="Can't pick the end groups at the test"):
        probe._add_end_groups(G, [*ends["start"], *ends["end"]], {(1, 2): "he"}, np.random.default_rng(0), "the test")


#region Branched construction
MIXED_UNITS = {"ab2": AB2, "ab3": AB3, "h": H_END}


def _branched(strand, **kwargs) -> BranchedGenerator:
    components = kwargs.pop("components", {"strand": strand, "ab2": AB2, "h": H_END})
    kwargs = {"linear_chain": "strand", "n_branch_points": 3, "branch_points": "ab2", "end_groups": {2: "h"}} | kwargs
    return BranchedGenerator(components, **kwargs)


def test_properties_and_repr(strand) -> None:
    branched = _branched(strand)
    assert branched.linear_chain == "strand"
    assert isinstance(branched.n_branch_points, SizeMonodisperse) and branched.n_branch_points.DPn == 3
    assert isinstance(branched.branch_points, GrowthFixed)
    assert branched.end_groups == {2: "h"}
    assert branched.placeable == frozenset({"ab2"})
    assert repr(branched).startswith("BranchedGenerator(linear_chain='strand', n_branch_points=")


def test_end_groups_are_a_copy_and_default_to_none(strand) -> None:
    branched = _branched(strand, end_groups=None, components={"strand": strand, "ab2": AB2})
    branched.end_groups[2] = "h"
    assert branched.end_groups == {}


def test_a_size_distribution_of_branch_points_is_kept(strand) -> None:
    size = SizePoisson(4)
    assert _branched(strand, n_branch_points=size).n_branch_points is size


def test_markov_branch_points_follow_their_support_from_the_root(strand) -> None:
    model = GrowthMarkov({ROOT: {"ab2": 1}, "ab2": {"ab2": 1, "ab3": 1}, "ab3": {"ab2": 1}})
    branched = _branched(strand, branch_points=model, components={"strand": strand} | MIXED_UNITS)
    assert branched.placeable == frozenset({"ab2", "ab3"})


def test_a_root_component_raises(strand) -> None:
    with pytest.raises(ValueError, match="'root' is reserved"):
        _branched(strand, components={"strand": strand, "ab2": AB2, "h": H_END, ROOT: AB3})


def test_markov_without_a_root_row_raises(strand) -> None:
    with pytest.raises(ValueError, match="can't draw after the root"):
        _branched(strand, branch_points=GrowthMarkov({"ab2": {"ab2": 1}}))


def test_markov_without_a_row_for_a_placeable_branch_point_raises(strand) -> None:
    model = GrowthMarkov({ROOT: {"ab2": 1}, "ab2": {"ab3": 1}})
    with pytest.raises(ValueError, match="can't draw after the branch point 'ab3'"):
        _branched(strand, branch_points=model, components={"strand": strand} | MIXED_UNITS)


def test_a_zero_weight_branch_point_isn_t_placeable(strand) -> None:
    model = GrowthRandom({"ab2": 1, "ab3": 0})
    with pytest.warns(UserWarning, match=r"\['ab3'\]"):
        branched = _branched(strand, branch_points=model, components={"strand": strand} | MIXED_UNITS)
    assert branched.placeable == frozenset({"ab2"})


@pytest.mark.parametrize(
    "unit, match",
    [
        (LINEAR, r"its end has 1 site\(s\) \[\(0, 1\)\], and a branch point needs at least two exits"),
        (TWO_ENTRIES, r"its start has 2 sites \[\(0, 0\), \(0, 1\)\], and a branch point needs exactly one entry"),
        ("C([*:2])([*:2])[*:2]", "its start has 0 sites"),
    ],
)
def test_a_unit_branch_point_with_wrong_ends_raises(strand, unit, match) -> None:
    with pytest.raises(ConventionError, match=match):
        _branched(strand, components={"strand": strand, "ab2": unit, "h": H_END})


@pytest.mark.parametrize("end_groups", [{3: "h"}, {2: "h", 3: "h"}, {(2, 3): "h"}])
def test_an_end_group_a_simple_strand_can_never_pick_raises(strand, end_groups) -> None:
    # N.B.: the strand's units carry markers 1 and 2, so a selector with marker 3 is a typo
    with pytest.raises(ConventionError, match=r"End-group selector\(s\) \[(3|\(2, 3\))\] can never pick a connector "
                                              r"of the strand 'strand', whose units carry marker\(s\) \[1, 2\]"):
        _branched(strand, end_groups=end_groups)


def test_a_composite_strand_s_end_groups_are_not_checked(strand) -> None:
    # N.B.: a composite doesn't expose its units' markers, so a selector that never picks leaves the ends free
    series = SeriesGenerator({"x": strand, "y": strand}, order=["x", "y"])
    generator = BranchedGenerator({"strand": series, "ab2": AB2, "h": H_END}, "strand", 2, "ab2", end_groups={3: "h"})
    G = generator.generate_topology(np.random.default_rng(0))
    assert len(free_sites(G, generator.template)) == 1 + 3  # the root strand's start, and three leaf ends


def test_unused_components_warn(strand) -> None:
    with pytest.warns(UserWarning, match=r"Component\(s\) \['spare'\] are neither"):
        _branched(strand, components={"strand": strand, "ab2": AB2, "h": H_END, "spare": AB3})


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"linear_chain": "nope"}, ValueError, "The linear chain 'nope' isn't among the components"),
        ({"linear_chain": 1}, TypeError, "The linear chain"),
        ({"branch_points": "nope"}, ValueError, r"can draw \['nope'\], which aren't among the components"),
        ({"branch_points": 1}, TypeError, "growth must be"),
        ({"n_branch_points": "3"}, TypeError, "size must be"),
        ({"end_groups": {2: "nope"}}, ValueError, r"End group\(s\) \['nope'\] aren't among the components"),
        ({"end_groups": [2]}, TypeError, "End groups must be a mapping"),
        ({"end_groups": {0: "h"}}, TypeError, "Connector selectors are markers"),
    ],
)
def test_bad_arguments_raise(strand, kwargs, error, match) -> None:
    with pytest.raises(error, match=match):
        _branched(strand, **kwargs)


#region Generation
FUNCTIONALITY = {"A": 3, "B": 4}  # AB2 and AB3


def _mixed(strand, **kwargs) -> BranchedGenerator:
    """Mixed AB2 (A) and AB3 (B) branch points, capped at both strand ends; only the components used are given"""
    kwargs = {"branch_points": GrowthRandom({"A": 0.5, "B": 0.5}), "end_groups": {1: "hs", 2: "he"}} | kwargs
    used = coerce_growth(kwargs["branch_points"]).labels | set((kwargs["end_groups"] or {}).values())
    units = {"A": AB2, "B": AB3, "hs": H_START, "he": H_END}
    return BranchedGenerator({"strand": strand} | {label: units[label] for label in used}, "strand", **kwargs)


def _graph(generator, seed: int = 0) -> Graph:
    G = generator.generate_topology(np.random.default_rng(seed))
    validate_topology(G, generator.template)
    return G


def _instances(G: Graph) -> dict[ComponentLabel, int]:
    """The number of instances of each top-level component"""
    labels = {data[NODE_COMPONENT_IDS][0]: data[NODE_UNIT].component[0] for _, data in G.nodes(data=True)}
    counts: dict[ComponentLabel, int] = {}
    for label in labels.values():
        counts[label] = counts.get(label, 0) + 1
    return counts


@pytest.mark.parametrize("n", range(1, 7))
def test_strand_and_cap_counts_follow_the_functionalities(strand, n) -> None:
    for seed in range(4):
        counts = _instances(_graph(_mixed(strand, n_branch_points=n), seed))
        assert counts.get("A", 0) + counts.get("B", 0) == n
        excess = sum(counts.get(label, 0) * (f - 1) for label, f in FUNCTIONALITY.items())
        assert counts["strand"] == 1 + excess
        assert counts["he"] == 1 + excess - n  # a leaf strand on every exit left open: 1 + sum(f - 2)
        assert counts["hs"] == 1  # the root strand's start


def test_every_molecule_is_a_tree_with_no_ends(strand) -> None:
    generator = _mixed(strand, n_branch_points=SizePoisson(5))
    for seed in range(10):
        G = _graph(generator, seed)
        assert nx.is_tree(G)
        assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}
        assert free_sites(G, generator.template) == ()


def test_without_end_groups_the_leaf_ends_stay_free(strand) -> None:
    generator = _mixed(strand, n_branch_points=2, end_groups=None)
    G = _graph(generator)
    counts = _instances(G)
    assert len(free_sites(G, generator.template)) == 1 + counts["strand"] - 2  # root strand start, leaf strand ends


def test_one_branch_point_is_a_star_of_strands(strand) -> None:
    G = _graph(_mixed(strand, n_branch_points=1, branch_points="B"))
    assert _instances(G) == {"B": 1, "strand": 4, "hs": 1, "he": 3}
    assert G.nodes[0][NODE_UNIT].component == ("B",)


def _parent_child_pairs(G: Graph) -> list[tuple[str, str]]:
    """(parent, child) branch-point labels across each inner strand, for one-unit strands"""
    pairs = []
    for node, data in G.nodes(data=True):
        if data[NODE_UNIT].component[0] != "strand":
            continue
        parent = child = None
        for nbr in G[node]:
            (upstream, _), *_ = G.edges[node, nbr][EDGE_BONDS]
            label = G.nodes[nbr][NODE_UNIT].component[0]
            if label in FUNCTIONALITY:
                if upstream[0] == node:
                    child = label
                else:
                    parent = label
        if parent and child:
            pairs.append((parent, child))
    return pairs


def test_markov_branch_points_condition_on_their_parent() -> None:
    unit_strand = ChainGenerator({"a": STRAND}, size=1)
    model = GrowthMarkov({ROOT: {"A": 1}, "A": {"B": 1}, "B": {"A": 1}})
    G = _graph(_mixed(unit_strand, n_branch_points=8, branch_points=model))
    assert G.nodes[0][NODE_UNIT].component == ("A",)
    pairs = _parent_child_pairs(G)
    assert len(pairs) == 7
    assert all(parent != child for parent, child in pairs)


class _Recording(GrowthFixed):
    """A GrowthFixed that records the parents and generation of each draw"""

    def __init__(self, label: str) -> None:
        super().__init__(label)
        self.calls: list[tuple[list[str], int]] = []

    def _sample(self, parents, generation, rng):
        self.calls.append((list(parents), generation))
        return super()._sample(parents, generation, rng)


def test_generations_count_branch_points_from_the_root() -> None:
    unit_strand = ChainGenerator({"a": STRAND}, size=1)
    model = _Recording("A")
    G = _graph(_mixed(unit_strand, n_branch_points=6, branch_points=model), seed=3)
    assert model.calls[0] == ([ROOT], 1)
    assert all(parents == ["A"] for parents, _ in model.calls[1:])

    ## each branch point's generation is its depth in the tree of branch points, counted from 1 at the root
    points = [node for node, data in G.nodes(data=True) if data[NODE_UNIT].component[0] == "A"]
    depths = sorted(1 + nx.shortest_path_length(G, points[0], node) // 2 for node in points)
    assert sorted(generation for _, generation in model.calls) == depths


def test_attachment_is_uniform_over_open_exits() -> None:
    # N.B.: the third AB2 branch point sees 3 open exits, one on the root: uniform attachment puts it there 1/3 of the
    # time, where breadth-first filling would always put it there
    unit_strand = ChainGenerator({"a": STRAND}, size=1)
    generator = _mixed(unit_strand, n_branch_points=3, branch_points="A", end_groups=None)
    on_root = 0
    for seed in range(600):
        G = generator.generate_topology(np.random.default_rng(seed))
        on_root += 0 in G[4]  # nodes: root 0, its strand 1, strand 2, branch point 3, strand 4, branch point 5
    assert on_root / 600 == pytest.approx(1 / 3, abs=0.06)


def test_random_numbers_follow_the_documented_order() -> None:
    sized_strand = ChainGenerator({"a": STRAND}, size=SizeUniform(1, 4))
    n_points = SizeUniform(2, 5)
    model = GrowthRandom({"A": 1})
    generator = _mixed(sized_strand, n_branch_points=n_points, branch_points=model)

    rng, reference = np.random.default_rng(13), np.random.default_rng(13)
    generator.generate_topology(rng)
    n = n_points.sample(1, reference)[0]
    model.sample([ROOT], 1, reference)
    sized_strand.generate_topology(reference)
    n_open = 2
    for _ in range(n - 1):
        reference.integers(n_open)
        model.sample(["A"], 2, reference)
        sized_strand.generate_topology(reference)
        n_open += 1  # one exit taken, two opened
    for _ in range(n_open):
        sized_strand.generate_topology(reference)
    assert rng.bit_generator.state == reference.bit_generator.state


def test_drawing_reproduces_with_a_seed(strand) -> None:
    generator = _mixed(strand, n_branch_points=SizePoisson(4))
    first, again = _graph(generator, seed=5), _graph(generator, seed=5)
    assert list(first.nodes(data=True)) == list(again.nodes(data=True))
    assert list(first.edges(data=EDGE_BONDS)) == list(again.edges(data=EDGE_BONDS))


def test_a_branched_molecule_realizes_as_one_molecule(strand) -> None:
    generator = _mixed(strand, n_branch_points=3)
    assert len(Chem.GetMolFrags(primitive_to_rdkit(generator.realize(1, seed=0)))) == 1


def test_graft_polymer_strands_make_a_branched_bottlebrush() -> None:
    backbone = ChainGenerator({"b": "[*:1]CC([*:6])[*:2]"}, size=3)
    side = ChainGenerator({"eg": "[*:5]CCO[*:6]"}, size=1)
    graft = GraftGenerator({"bb": backbone, "side": side}, backbone="bb",
                           grafts={6: GrowthRandom({"side": 0.5, FREE: 0.5})})
    generator = BranchedGenerator({"strand": graft, "A": AB2, "hs": H_START, "he": H_END}, "strand", 3, "A",
                                  end_groups={1: "hs", 2: "he"})
    G = _graph(generator, seed=2)

    assert _instances(G) == {"A": 3, "strand": 7, "hs": 1, "he": 4}
    assert {key.component for _, key in G.nodes(data=NODE_UNIT)} == {
        ("A",), ("strand", "bb"), ("strand", "side"), ("hs",), ("he",),
    }
    assert nx.is_tree(G)

    ## only marker-6 connectors stay free (side chains' far ends, and backbone sites drawn FREE): the strands' ends
    ## are all joined or capped
    free = free_sites(G, generator.template)
    templates = {node: generator.template(G.nodes[node][NODE_UNIT]) for node, _ in free}
    markers = {connector_marker(free_connectors(templates[node])[idx]) for node, idx in free}
    assert free and markers == {6}
    assert len(Chem.GetMolFrags(primitive_to_rdkit(generator.realize(1, seed=2)))) == 1


#region Generation checks
def test_a_composite_branch_point_with_one_exit_raises(strand) -> None:
    chain = ChainGenerator({"c": STRAND}, size=2)
    generator = BranchedGenerator({"strand": strand, "c": chain}, "strand", 2, "c")
    with pytest.raises(ConventionError, match=r"The branch point 'c' can't be one: its end has 1 site"):
        generator.generate_topology(np.random.default_rng(0))


def test_a_strand_with_empty_ends_raises() -> None:
    generator = BranchedGenerator({"strand": "C([*:2])[*:2]", "A": AB2}, "strand", 2, "A")
    with pytest.raises(ConventionError, match="The strand 'strand' can't be one: its start and end are empty"):
        generator.generate_topology(np.random.default_rng(0))


def test_a_strand_that_cant_join_a_branch_point_raises() -> None:
    other = ChainGenerator({"o": "[*:3]CC[*:4]"}, size=2)
    generator = BranchedGenerator({"strand": other, "A": AB2}, "strand", 2, "A")
    with pytest.raises(ConventionError, match="The strand 'strand' can't join the root branch point 'A''s entry"):
        generator.generate_topology(np.random.default_rng(0))


def test_an_end_group_that_cant_cap_a_leaf_raises(strand) -> None:
    generator = _mixed(strand, n_branch_points=2, end_groups={2: "hs"})
    with pytest.raises(ConventionError, match="The end group 2: 'hs' can't cap .* at the free ends of the leaf"):
        generator.generate_topology(np.random.default_rng(0))
