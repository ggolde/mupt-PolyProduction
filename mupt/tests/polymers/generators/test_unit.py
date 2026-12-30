"""Tests for UnitGenerator: one node per graph, its ends from the unit's walks, and no random draws"""

import numpy as np
import pytest

from mupt.polymers.conventions import ConnectorConventions, OddToEven, free_connectors
from mupt.polymers.generators import UnitGenerator
from mupt.polymers.isomers import UnitKey
from mupt.polymers.lexicon import UnitEntry
from mupt.polymers.topology import GRAPH_ENDS, NODE_UNIT, free_sites, validate_topology

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
HUB = "C([*:2])([*:2])([*:2])[*:2]"  # four exits and no entry, so no walks


@pytest.fixture(scope="module")
def styrene() -> UnitGenerator:
    return UnitGenerator(STYRENE, label="sty")


@pytest.fixture(scope="module")
def ttsbi() -> UnitGenerator:
    return UnitGenerator(TTSBI, label="ttsbi")


#region Topology
def test_one_node_keyed_by_the_label(styrene) -> None:
    G = styrene.generate_topology(np.random.default_rng(0))

    assert list(G.nodes(data=NODE_UNIT)) == [(0, UnitKey("sty"))]
    assert G.number_of_edges() == 0
    validate_topology(G, styrene.template)


def test_the_ends_are_the_walks(styrene, ttsbi) -> None:
    assert styrene.generate_topology(np.random.default_rng(0)).graph[GRAPH_ENDS] == {
        "start": ((0, 0),),
        "end": ((0, 1),),
    }

    ends = ttsbi.generate_topology(np.random.default_rng(0)).graph[GRAPH_ENDS]
    walks = ttsbi.lexicon.walks(ttsbi.key)
    assert len(walks) == 2  # a ladder unit: two strands
    assert ends == {"start": tuple((0, i) for i, _ in walks), "end": tuple((0, j) for _, j in walks)}


def test_a_connector_shared_by_walks_is_one_end() -> None:
    ab2 = UnitGenerator("[*:1]C([*:2])[*:2]", label="ab2")  # walks ((0, 1), (0, 2)) share their entry
    assert ab2.generate_topology(np.random.default_rng(0)).graph[GRAPH_ENDS] == {
        "start": ((0, 0),),
        "end": ((0, 1), (0, 2)),
    }


def test_a_hub_has_empty_ends_and_every_connector_free() -> None:
    hub = UnitGenerator(HUB, label="core")
    G = hub.generate_topology(np.random.default_rng(0))

    assert G.graph[GRAPH_ENDS] == {"start": (), "end": ()}
    assert free_sites(G, hub.template) == tuple((0, i) for i in range(4))


def test_graphs_dont_share_their_ends(styrene) -> None:
    first = styrene.generate_topology(np.random.default_rng(0))
    first.graph[GRAPH_ENDS]["start"] = ()
    assert styrene.generate_topology(np.random.default_rng(0)).graph[GRAPH_ENDS]["start"] == ((0, 0),)


def test_no_random_numbers_are_drawn(styrene) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    styrene.generate_topologies(3, rng)
    assert rng.bit_generator.state == state


#region Templates and conventions
def test_the_template_is_the_lexicon_s(styrene) -> None:
    assert styrene.template(styrene.key) is styrene.lexicon[UnitKey("sty")]
    assert len(free_connectors(styrene.template(styrene.key))) == 2


def test_conventions_are_passed_through() -> None:
    conventions = ConnectorConventions(traversal_overrides={"aa": OddToEven()})
    assert UnitGenerator(STYRENE, label="aa", conventions=conventions).conventions == conventions


def test_a_unit_entry_is_accepted() -> None:
    generator = UnitGenerator(UnitEntry.from_unit("sty", STYRENE), label="sty")
    assert generator.generate_topology(np.random.default_rng(0)).graph[GRAPH_ENDS]["end"] == ((0, 1),)


def test_a_label_that_isnt_a_str_raises() -> None:
    with pytest.raises(TypeError, match="Unit labels must be str"):
        UnitGenerator(STYRENE, label=("sty",))


#region Realization
def test_realize_names_the_residue_by_label(styrene) -> None:
    universe = styrene.realize(2, seed=0)

    assert [chain.label for chain in universe.children] == ["chain_0", "chain_1"]
    assert all(chain.children[0].label == "sty" for chain in universe.children)
