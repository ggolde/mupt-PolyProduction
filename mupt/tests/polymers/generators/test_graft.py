"""Tests for GraftGenerator: side chains on a backbone's free connectors, chosen per group by a growth model"""

from collections import Counter

import numpy as np
import pytest
from networkx import Graph
from rdkit import Chem

from mupt.interfaces.rdkit.exporters import primitive_to_rdkit
from mupt.polymers.exceptions import ConventionError
from mupt.polymers.generators import (
    FREE,
    ChainGenerator,
    GraftGenerator,
    SeriesGenerator,
    TreeGenerator,
)
from mupt.polymers.models import (
    GrowthFixed,
    GrowthMarkov,
    GrowthRandom,
    SequenceAlternating,
    SequenceRandom,
    SizeFlory,
    SizeUniform,
)
from mupt.polymers.topology import (
    EDGE_BONDS,
    GRAPH_ENDS,
    NODE_COMPONENT_IDS,
    NODE_UNIT,
    free_sites,
    validate_topology,
)

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
BACKBONE = "[*:1]CC([*:6])[*:2]"  # a chain unit with one side connector, marker 6
OTHER_BACKBONE = "[*:1]CC(C)([*:6])[*:2]"
SIDE = "[*:5]CCO[*:6]"  # a side chain starting at marker 5, which bonds a marker 6
HUB = "C([*:2])([*:2])[*:2]"  # a star's core: three marker-2 connectors and no walks, so no ends
MMA_34 = "[*:3]CC(C)(C(=O)OC)[*:4]"  # MMA on markers 3 -> 4, so it bonds a marker 4
LADDER_HUB = "[*:6]c1cc([*:2])c([*:4])cc1[*:6]"  # a (2, 4) pair for a ladder side chain, and two marker-6 connectors
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
TFTPN = "N#Cc1c([*:1])c([*:3])c(C#N)c([*:2])c1[*:4]"


@pytest.fixture(scope="module")
def backbone() -> ChainGenerator:
    return ChainGenerator({"b": BACKBONE}, size=4)


@pytest.fixture(scope="module")
def side() -> ChainGenerator:
    return ChainGenerator({"eg": SIDE}, size=2)


@pytest.fixture(scope="module")
def ps() -> ChainGenerator:
    return ChainGenerator({"sty": STYRENE}, size=2)


def _graph(generator, seed: int = 0) -> Graph:
    G = generator.generate_topology(np.random.default_rng(seed))
    validate_topology(G, generator.template)
    return G


def _side_chains(G: Graph) -> int:
    """The number of side-chain instances: distinct component ids under the 'side' component"""
    return len({ids[0] for _, key, ids in _nodes(G) if key.component[:1] == ("side",)})


def _nodes(G: Graph):
    return [(node, data[NODE_UNIT], data[NODE_COMPONENT_IDS]) for node, data in G.nodes(data=True)]


#region Grafting every group
def test_a_bare_label_grafts_every_picked_connector(backbone, side) -> None:
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone", grafts={6: "side"})
    G = _graph(graft)
    assert _side_chains(G) == 4
    assert G.number_of_nodes() == 4 + 4 * 2
    assert isinstance(graft.grafts[6], GrowthFixed)


def _backbone_bonds(G: Graph, backbone_nodes) -> dict[tuple[int, int], tuple[int, int]]:
    """Each grafted backbone site's bond partner, by backbone site, for the bonds leaving the backbone"""
    bonds = {}
    for u, v, edge_bonds in G.edges(data=EDGE_BONDS):
        for site_a, site_b in edge_bonds:
            if (site_a[0] in backbone_nodes) != (site_b[0] in backbone_nodes):
                inner, outer = (site_a, site_b) if site_a[0] in backbone_nodes else (site_b, site_a)
                bonds[inner] = outer
    return bonds


def test_every_site_grafting_bonds_each_side_chain_at_its_start(backbone, side) -> None:
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone", grafts={6: "side"})
    G = _graph(graft)

    # N.B.: the backbone is nodes 0-3; the side chains follow in group order, 2 nodes each, bonded at their start
    assert _backbone_bonds(G, range(4)) == {(i, 1): (4 + 2 * i, 0) for i in range(4)}
    assert [ids for _, _, ids in _nodes(G)] == [(0,)] * 4 + [(i,) for i in (1, 1, 2, 2, 3, 3, 4, 4)]
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((3, 2),)}


def test_a_unit_backbone_is_a_star(ps) -> None:
    graft = GraftGenerator({"hub": HUB, "PS": ps}, backbone="hub", grafts={2: "PS"})
    G = _graph(graft)

    assert G.number_of_nodes() == 1 + 3 * 2
    assert _backbone_bonds(G, {0}) == {(0, 0): (1, 0), (0, 1): (3, 0), (0, 2): (5, 0)}  # each arm at its start
    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}  # a hub has no walks, so a star has no ends
    universe = graft.realize(1, seed=0)
    assert [child.label for child in universe.children[0].children] == ["hub", "PS", "PS", "PS"]
    assert len(Chem.GetMolFrags(primitive_to_rdkit(universe))) == 1


def test_two_selectors_graft_two_side_chains(ps) -> None:
    pmma = ChainGenerator({"mma": MMA_34}, size=3)
    graft = GraftGenerator({"hub": "C([*:2])([*:2])([*:4])[*:4]", "PS": ps, "PMMA": pmma}, backbone="hub",
                           grafts={2: "PS", 4: "PMMA"})
    G = _graph(graft)
    bonds = _backbone_bonds(G, {0})
    side_of = {site[1]: G.nodes[partner[0]][NODE_UNIT].component[0] for site, partner in bonds.items()}
    assert side_of == {0: "PS", 1: "PS", 2: "PMMA", 3: "PMMA"}


def test_side_chains_are_drawn_independently() -> None:
    arm = ChainGenerator({"sty": STYRENE}, size=SizeFlory(20))
    G = _graph(GraftGenerator({"hub": HUB, "arm": arm}, backbone="hub", grafts={2: "arm"}), seed=1)
    sizes = Counter(ids[0] for _, key, ids in _nodes(G) if key.component[:1] == ("arm",))
    assert len(sizes) == 3
    assert len(set(sizes.values())) > 1


def test_a_linker_cap_joins_a_side_chain_through_its_leftover_connector() -> None:
    arm = ChainGenerator(
        {"sty": STYRENE, "ester": "[*:2]C(=O)O[*:5]", "MeE": "[*:1]C"}, size=2, end_groups={1: "ester", 2: "MeE"},
    )
    graft = GraftGenerator({"hub": "C([*:6])([*:6])[*:6]", "arm": arm}, backbone="hub", grafts={6: "arm"})
    G = _graph(graft)

    for node, idx in _backbone_bonds(G, {0}).values():
        assert G.nodes[node][NODE_UNIT].label == "ester"
        assert idx == 1  # the ester's marker-5 connector
    assert free_sites(G, graft.template) == ()


#region Grafts on groups of connectors
def test_a_ladder_side_chain_bonds_its_group_twice() -> None:
    pim1 = ChainGenerator({"ttsbi": TTSBI, "tftpn": TFTPN}, size=2, sequence=SequenceAlternating(["ttsbi", "tftpn"]))
    ps56 = ChainGenerator({"sty": "[*:5]CC(c1ccccc1)[*:6]"}, size=2)
    graft = GraftGenerator({"hub": LADDER_HUB, "pim": pim1, "PS": ps56}, backbone="hub",
                           grafts={6: "PS", (2, 4): "pim"})
    G = _graph(graft)

    bonds_by_label: dict[str, list[int]] = {}
    for _, node, bonds in G.edges(0, data=EDGE_BONDS):
        bonds_by_label.setdefault(G.nodes[node][NODE_UNIT].component[0], []).append(len(bonds))
    assert bonds_by_label == {"PS": [1, 1], "pim": [2]}
    assert len(Chem.GetMolFrags(primitive_to_rdkit(graft.realize(1, seed=0)))) == 1


def test_an_incomplete_group_on_a_unit_backbone_raises_at_construction(ps) -> None:
    # N.B.: the hub carries both markers, so the selector can pick; one marker 2 is only part of a (2, 2, 4) group
    with pytest.raises(ConventionError, match=r"only part of one of the connector selector \(2, 2, 4\)"):
        GraftGenerator({"hub": "C([*:2])[*:4]", "PS": ps}, backbone="hub", grafts={(2, 2, 4): "PS"})


def test_a_one_connector_side_chain_on_a_pair_raises(ps) -> None:
    graft = GraftGenerator({"hub": LADDER_HUB, "PS": ps}, backbone="hub", grafts={(2, 4): "PS"})
    with pytest.raises(ConventionError, match="Can't join"):
        graft.generate_topology(np.random.default_rng(0))


#region FREE and random grafting
def test_free_leaves_every_group_free(backbone, side) -> None:
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone",
                           grafts={6: GrowthRandom({FREE: 1, "side": 0})})
    G = _graph(graft)
    assert _side_chains(G) == 0
    assert [site for site in free_sites(G, graft.template)] == [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2)]
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((3, 2),)}


def test_random_grafting_density_matches_its_probability(side) -> None:
    long_backbone = ChainGenerator({"b": BACKBONE}, size=400)
    graft = GraftGenerator({"backbone": long_backbone, "side": side}, backbone="backbone",
                           grafts={6: GrowthRandom({"side": 0.3, FREE: 0.7})})
    assert _side_chains(_graph(graft, seed=1)) / 400 == pytest.approx(0.3, abs=0.05)


def test_markov_grafting_conditions_on_the_backbone_unit(side) -> None:
    backbone = ChainGenerator({"b": BACKBONE, "c": OTHER_BACKBONE}, size=6, sequence=SequenceAlternating(["b", "c"]))
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone",
                           grafts={6: GrowthMarkov({"b": {"side": 1}, "c": {FREE: 1}})})
    G = _graph(graft)
    grafted_units = {G.nodes[u][NODE_UNIT].label for u, v in G.edges if u < 6 and v >= 6}
    assert grafted_units == {"b"}
    assert _side_chains(G) == 3


def test_random_numbers_are_backbone_then_one_call_per_selector_then_side_chains() -> None:
    backbone = ChainGenerator({"b": BACKBONE}, size=SizeUniform(3, 6))
    side = ChainGenerator({"eg": SIDE}, size=SizeUniform(1, 4))
    model = GrowthRandom({"side": 0.5, FREE: 0.5})
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone", grafts={6: model})

    rng, reference = np.random.default_rng(21), np.random.default_rng(21)
    graft.generate_topology(rng)
    n = backbone.generate_topology(reference).number_of_nodes()
    for child in model.sample(["b"] * n, 1, reference):
        if child != FREE:
            side.generate_topology(reference)
    assert rng.bit_generator.state == reference.bit_generator.state


def test_drawing_reproduces_with_a_seed(backbone, side) -> None:
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone",
                           grafts={6: GrowthRandom({"side": 0.5, FREE: 0.5})})
    first, again = _graph(graft, seed=8), _graph(graft, seed=8)
    assert list(first.edges(data=EDGE_BONDS)) == list(again.edges(data=EDGE_BONDS))


#region Ends
def test_unpicked_backbone_ends_stay_ends(backbone, side) -> None:
    G = _graph(GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone", grafts={6: "side"}))
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((3, 2),)}


def test_a_grafted_backbone_end_is_no_longer_an_end(ps) -> None:
    # N.B.: ends aren't reserved, so selector 2 picks the chain's free marker-2 end and grafts a PS onto it
    backbone = ChainGenerator({"sty": STYRENE}, size=3)
    G = _graph(GraftGenerator({"backbone": backbone, "arm": ps}, backbone="backbone", grafts={2: "arm"}))
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ()}
    assert G.number_of_nodes() == 5


def test_a_graft_joins_a_series(backbone, side, ps) -> None:
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone", grafts={6: "side"})
    series = SeriesGenerator({"graft": graft, "ps": ps}, order=["graft", "ps"])
    G = _graph(series)
    assert G.number_of_nodes() == 12 + 2
    assert len(Chem.GetMolFrags(primitive_to_rdkit(series.realize(1, seed=0)))) == 1


def test_dendrons_grafted_on_a_backbone_make_a_dendronized_polymer(backbone) -> None:
    # N.B.: the dendron's focal unit F grows bis-MPA on its marker-2 connectors; its marker 5 bonds nothing in the
    # tree, so it stays free as the dendron's start, and bonds the backbone's marker-6 side connectors
    focal = "[*:5]C(=O)C(C)(CO[*:2])CO[*:2]"
    bis_mpa = "[*:1]C(=O)C(C)(CO[*:2])CO[*:2]"
    dendron = TreeGenerator({"F": focal, "A": bis_mpa, "t": "[*][H]"}, core="F", generations=2, growth="A",
                            end_groups={2: "t"}, allow_free_core_connectors=True)
    graft = GraftGenerator({"backbone": backbone, "dendron": dendron}, backbone="backbone", grafts={6: "dendron"})
    G = _graph(graft)

    labels = Counter(key.label for _, key in G.nodes(data=NODE_UNIT))
    assert labels == Counter({"b": 4, "F": 4, "A": 4 * 6, "t": 4 * 8})  # 2 + 4 bis-MPA and 8 caps per dendron
    assert {key.component for _, key in G.nodes(data=NODE_UNIT)} == {("backbone",), ("dendron",)}
    assert len({ids[0] for _, key, ids in _nodes(G) if key.component == ("dendron",)}) == 4
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((3, 2),)}
    assert len(Chem.GetMolFrags(primitive_to_rdkit(graft.realize(1, seed=0)))) == 1


#region Checks
def test_an_uncovered_wildcard_is_shown_as_a_star(ps) -> None:
    with pytest.raises(ConventionError, match=r"\[\(0, 2\)\] of 'hub' have marker\(s\) \['\*'\]"):
        GraftGenerator({"hub": "C([*:2])([*:2])[*]", "PS": ps}, backbone="hub", grafts={2: "PS"},
                       allow_free_backbone_connectors=False)


def test_free_backbone_connectors_raise_when_not_allowed(backbone, side) -> None:
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone", grafts={6: "side"},
                           allow_free_backbone_connectors=False)
    with pytest.raises(ConventionError, match=r"Backbone connector\(s\) \[\(0, 0\), \(3, 2\)\].*marker\(s\) \[1, 2\]"):
        graft.generate_topology(np.random.default_rng(0))


@pytest.mark.parametrize("grafts", [{8: "side"}, {6: "side", 8: "side"}, {(6, 8): "side"}])
def test_a_selector_a_chain_backbone_can_never_pick_raises_at_construction(backbone, side, grafts) -> None:
    # N.B.: the backbone's units carry markers 1, 2 and 6, so any selector with marker 8 is a typo
    with pytest.raises(ConventionError, match=r"Graft selector\(s\) \[(8|\(6, 8\))\] can never pick a connector of "
                                              r"the backbone 'backbone', whose units carry marker\(s\) \[1, 2, 6\]"):
        GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone", grafts=grafts)


def test_a_unit_backbone_checks_its_selectors_at_construction(ps) -> None:
    with pytest.raises(ConventionError, match=r"Graft selector\(s\) \[4\] can never pick a connector of the backbone"):
        GraftGenerator({"hub": HUB, "arm": ps}, backbone="hub", grafts={2: "arm", 4: "arm"})


def test_a_composite_backbone_s_selectors_are_not_checked(backbone, side) -> None:
    # N.B.: a composite doesn't expose its units' markers, so a selector that never picks leaves the graft ungrafted
    series = SeriesGenerator({"x": backbone, "y": backbone}, order=["x", "y"])
    graft = GraftGenerator({"series": series, "side": side}, backbone="series", grafts={8: "side"})
    G = _graph(graft)
    assert G.number_of_nodes() == 8
    assert _side_chains(G) == 0


def test_a_backbone_drawn_with_nothing_to_graft_stays_ungrafted(side) -> None:
    # N.B.: with 1 graftable unit in 10, most 3-unit backbones have none; each is a molecule, not an error
    sequence = SequenceRandom({"b": 0.1, "x": 0.9})
    sparse = ChainGenerator({"b": BACKBONE, "x": "[*:1]CC[*:2]"}, size=3, sequence=sequence)
    graft = GraftGenerator({"backbone": sparse, "side": side}, backbone="backbone", grafts={6: "side"})
    graphs = graft.generate_topologies(50, seed=0)
    counts = [_side_chains(G) for G in graphs]
    assert counts.count(0) > 25 and max(counts) > 0
    bare = graphs[counts.index(0)]
    assert bare.number_of_nodes() == 3
    assert bare.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((2, 1),)}


def test_a_unit_backbone_checks_its_models_at_construction(ps) -> None:
    with pytest.raises(ValueError, match="no row for the parent 'hub'"):
        GraftGenerator({"hub": HUB, "arm": ps}, backbone="hub", grafts={2: GrowthMarkov({"x": {"arm": 1}})})


def test_an_incomplete_group_raises(backbone, side) -> None:
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone", grafts={(1, 6): "side"})
    # N.B.: only the first unit has a free marker 1, so the others have only part of a (1, 6) group
    with pytest.raises(ConventionError, match="Can't group the free connectors of the backbone 'backbone'"):
        graft.generate_topology(np.random.default_rng(0))


def test_a_side_chain_that_cant_join_raises(backbone, ps) -> None:
    graft = GraftGenerator({"backbone": backbone, "arm": ps}, backbone="backbone", grafts={6: "arm"})
    with pytest.raises(ConventionError, match=r"The side chain 'arm' can't join the group \[\(0, 1\)\] that the "
                                              r"graft selector 6 picks on the backbone 'backbone': Can't join"):
        graft.generate_topology(np.random.default_rng(0))


def test_unused_components_warn(backbone, side, ps) -> None:
    with pytest.warns(UserWarning, match=r"\['ps'\] are neither the backbone nor a side chain"):
        GraftGenerator({"backbone": backbone, "side": side, "ps": ps}, backbone="backbone", grafts={6: "side"})


@pytest.mark.parametrize(("kwargs", "error", "match"), [
    (dict(components={"backbone": BACKBONE, FREE: SIDE}), ValueError, "'free' is reserved"),
    (dict(backbone="nope"), ValueError, "The backbone 'nope' isn't among the components"),
    (dict(backbone=1), TypeError, "The backbone must be labels"),
    (dict(grafts=[6]), TypeError, "Grafts must be a mapping"),
    (dict(grafts={}), ValueError, "at least one graft selector"),
    (dict(grafts={0: "side"}), TypeError, "Connector selectors are markers"),
    (dict(grafts={6: 3}), TypeError, "Each graft must be a GrowthModel or a component label"),
    (dict(grafts={6: GrowthRandom({"nope": 1})}), ValueError, r"can draw \['nope'\], which aren't among"),
])
def test_bad_arguments_raise(kwargs, error, match, side) -> None:
    arguments = dict(components={"backbone": BACKBONE, "side": side}, backbone="backbone", grafts={6: "side"}) | kwargs
    with pytest.raises(error, match=match):
        GraftGenerator(**arguments)


def test_properties_and_repr(backbone, side) -> None:
    graft = GraftGenerator({"backbone": backbone, "side": side}, backbone="backbone", grafts={6: "side"})
    assert graft.backbone == "backbone"
    assert graft.allow_free_backbone_connectors is True
    graft.grafts[7] = GrowthFixed("side")
    assert list(graft.grafts) == [6]
    assert repr(graft) == "GraftGenerator(backbone='backbone', grafts={6: GrowthFixed('side')})"
