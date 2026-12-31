"""
Tests for the generator hierarchy: batches of topologies from one seeded stream, realization, simple generators built
from one lexicon, and composites routing template lookups to their components
"""

from dataclasses import replace

import numpy as np
import pytest
from networkx import Graph, relabel_nodes

from mupt.mupr.primitives.roles import PrimitiveRole
from mupt.polymers.conventions import ConnectorConventions, MarkerPairs
from mupt.polymers.exceptions import UnknownComponentError
from mupt.polymers.generators import CompositeGenerator, SimpleGenerator, TopologyGenerator, UnitGenerator
from mupt.polymers.isomers import UnitKey
from mupt.polymers.isomers.axes.regio import MarkerSwap
from mupt.polymers.lexicon import Lexicon
from mupt.polymers.topology import EDGE_BONDS, NODE_COMPONENT_IDS, NODE_UNIT, validate_topology

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
MMA = "[*:1]CC(C)(C(=O)OC)[*:2]"
STY = UnitKey("sty")


class _StyrenePaths(TopologyGenerator):
    """A minimal generator straight on the interface, that draws: styrene paths of 1 to 5 units"""

    def __init__(self) -> None:
        self.lexicon = Lexicon.from_units({"sty": STYRENE})

    def template(self, key):
        return self.lexicon[key]

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        n_units = int(rng.integers(1, 6))
        G = Graph()
        G.add_nodes_from((node, {NODE_UNIT: STY}) for node in range(n_units))
        for node in range(n_units - 1):
            G.add_edge(node, node + 1, **{EDGE_BONDS: (((node, 1), (node + 1, 0)),)})
        return G


@pytest.fixture(scope="module")
def generator() -> _StyrenePaths:
    return _StyrenePaths()


def _sizes(graphs: list[Graph]) -> list[int]:
    return [G.number_of_nodes() for G in graphs]


#region One topology
def test_one_topology_takes_a_seed(generator) -> None:
    assert _sizes([generator.generate_topology(7)]) == _sizes(generator.generate_topologies(1, seed=7))
    assert isinstance(generator.generate_topology(), Graph)  # None: a fresh stream


def test_one_topology_continues_a_generator_s_stream(generator) -> None:
    rng = np.random.default_rng(3)
    drawn = [generator.generate_topology(rng) for _ in range(5)]
    assert _sizes(drawn) == _sizes(generator.generate_topologies(5, seed=3))


#region Batches
def test_a_seed_reproduces_a_batch(generator) -> None:
    assert _sizes(generator.generate_topologies(20, seed=7)) == _sizes(generator.generate_topologies(20, seed=7))
    assert _sizes(generator.generate_topologies(20, seed=7)) != _sizes(generator.generate_topologies(20, seed=8))


def test_a_batch_is_one_stream(generator) -> None:
    rng = np.random.default_rng(3)
    first, second = generator.generate_topologies(5, rng), generator.generate_topologies(5, rng)
    assert _sizes(first + second) == _sizes(generator.generate_topologies(10, seed=3))


def test_no_topologies(generator) -> None:
    assert generator.generate_topologies(0, seed=0) == []


@pytest.mark.parametrize(("n", "error"), [(-1, ValueError), (1.5, TypeError), (True, TypeError), ("2", TypeError)])
def test_a_bad_count_raises(generator, n, error) -> None:
    with pytest.raises(error, match="number of topologies"):
        generator.generate_topologies(n, seed=0)


#region Realization
def test_realize_makes_a_universe(generator) -> None:
    universe = generator.realize(3, seed=0, label="box")

    assert universe.label == "box"
    assert universe.role == PrimitiveRole.UNIVERSE.value
    assert [chain.label for chain in universe.children] == ["chain_0", "chain_1", "chain_2"]
    assert [len(chain.children) for chain in universe.children] == _sizes(generator.generate_topologies(3, seed=0))


def test_realize_into_a_universe_combines(generator) -> None:
    given = generator.realize(2, seed=0)
    combined = generator.realize(3, seed=1, universe=given)

    assert len(given.children) == 2  # unchanged
    assert [chain.label for chain in combined.children] == [f"chain_{i}" for i in range(5)]
    assert [len(chain.children) for chain in combined.children] == (
        [len(chain.children) for chain in given.children] + _sizes(generator.generate_topologies(3, seed=1))
    )


#region SimpleGenerator
class _Homopolymer(SimpleGenerator):
    """A minimal simple generator: a fixed styrene dimer"""

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        G = Graph()
        G.add_nodes_from((node, {NODE_UNIT: STY}) for node in range(2))
        G.add_edge(0, 1, **{EDGE_BONDS: (((0, 1), (1, 0)),)})
        return G


def test_a_simple_generator_reads_everything_from_its_lexicon() -> None:
    conventions = ConnectorConventions(compatibility=MarkerPairs({1: {2}, 2: {1}}))
    lexicon = Lexicon.from_units({"sty": STYRENE}, conventions=conventions)
    generator = _Homopolymer(lexicon)

    assert generator.lexicon is lexicon
    assert generator.conventions == conventions
    assert generator.keys == (STY,)
    assert generator.template(STY) is lexicon[STY]
    assert len(generator.realize(1, seed=0).children[0].children) == 2


def test_keys_list_every_isomer() -> None:
    lexicon = Lexicon.from_units({"sty": STYRENE}, axes={"sty": [MarkerSwap({"flipped": (1, 2)})]})
    assert len(_Homopolymer(lexicon).keys) == 2


def test_every_template_is_built_at_construction(monkeypatch) -> None:
    lexicon = Lexicon.from_units({"sty": STYRENE})
    built = []
    monkeypatch.setattr(lexicon, "build_all", lambda: built.append(True))

    _Homopolymer(lexicon)
    assert built == [True]


def test_a_simple_generator_needs_a_lexicon() -> None:
    with pytest.raises(TypeError, match="built from a Lexicon"):
        _Homopolymer({"sty": STYRENE})


#region CompositeGenerator
class _Side(CompositeGenerator):
    """A minimal composite: one graph of every component, side by side and unjoined, namespaced as composites will"""

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        G = Graph()
        for instance, (label, component) in enumerate(self.components.items()):
            part = relabel_nodes(component.generate_topology(rng), lambda node: G.number_of_nodes() + node)
            for node, data in part.nodes(data=True):
                key = data[NODE_UNIT]
                G.add_node(node, **{
                    NODE_UNIT: replace(key, component=(label, *key.component)),
                    NODE_COMPONENT_IDS: (instance, *data.get(NODE_COMPONENT_IDS, ())),
                })
            G.add_edges_from(part.edges(data=True))
        return G


@pytest.fixture(scope="module")
def ps() -> UnitGenerator:
    return UnitGenerator(STYRENE, label="sty")


def test_a_bare_smiles_is_wrapped_and_labelled_by_its_component(ps) -> None:
    composite = _Side({"PS": ps, "link": "[*:1]C(=O)[*:2]"})

    assert composite.components["PS"] is ps
    link = composite.components["link"]
    assert isinstance(link, UnitGenerator)
    assert link.label == "link"
    assert link.conventions == ConnectorConventions()  # the UnitGenerator defaults


def test_template_routes_to_the_component_s_own_object(ps) -> None:
    composite = _Side({"PS": ps, "PMMA": UnitGenerator(MMA, label="mma")})

    assert composite.template(UnitKey("sty", component=("PS",))) is ps.template(STY)
    assert composite.template(UnitKey("mma", component=("PMMA",))) is composite.components["PMMA"].template(
        UnitKey("mma")
    )


def test_template_routes_through_nested_composites(ps) -> None:
    outer = _Side({"block": _Side({"PS": ps}), "end": "[*:1]C"})

    assert outer.template(UnitKey("sty", component=("block", "PS"))) is ps.template(STY)
    G = outer.generate_topology(np.random.default_rng(0))
    validate_topology(G, outer.template)
    assert G.nodes[0][NODE_UNIT] == UnitKey("sty", component=("block", "PS"))
    assert G.nodes[0][NODE_COMPONENT_IDS] == (0, 0)


@pytest.mark.parametrize("component", [(), ("PMMA",)])
def test_an_unknown_component_path_raises(ps, component) -> None:
    with pytest.raises(UnknownComponentError, match="'PS'"):
        _Side({"PS": ps}).template(UnitKey("sty", component=component))


def test_components_may_use_different_conventions(ps) -> None:
    other = ConnectorConventions(compatibility=MarkerPairs({1: {2, 5}, 2: {1, 5}, 5: {1, 2}}))
    composite = _Side({"PS": ps, "link": UnitGenerator("[*:5]C(=O)[*:5]", label="link", conventions=other)})
    assert composite.components["link"].conventions == other


@pytest.mark.parametrize(("components", "error", "match"), [
    ({}, ValueError, "at least one component"),
    ([("PS", STYRENE)], TypeError, "mapping"),
    ({("PS",): STYRENE}, TypeError, "Component labels must be str"),
    ({"PS": 42}, TypeError, "Component 'PS' must be"),
])
def test_bad_components_raise(components, error, match) -> None:
    with pytest.raises(error, match=match):
        _Side(components)


def test_a_composite_realizes_under_component_composites(ps) -> None:
    universe = _Side({"PS": ps, "link": "[*:1]C(=O)[*:2]"}).realize(1, seed=0)
    chain = universe.children[0]

    assert [child.label for child in chain.children] == ["PS", "link"]
    assert [unit.label for child in chain.children for unit in child.children] == ["sty", "link"]
