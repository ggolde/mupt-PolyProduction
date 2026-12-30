"""Tests for draw_topology: one labelled, coloured node per unit, and optional connector labels on edges"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from networkx import Graph  # noqa: E402

from mupt.polymers import (  # noqa: E402
    BranchedGenerator,
    SeriesGenerator,
    ChainGenerator,
    Isotactic,
    SequenceAlternating,
    TreeGenerator,
    UnitGenerator,
    draw_topology,
)
from mupt.polymers.topology import NODE_UNIT  # noqa: E402

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
MMA = "[*:1]CC(C)(C(=O)OC)[*:2]"
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
TFTPN = "N#Cc1c([*:1])c([*:3])c(C#N)c([*:2])c1[*:4]"
TMP = "CCC(CO[*:2])(CO[*:2])CO[*:2]"
BIS_MPA = "[*:1]C(=O)C(C)(CO[*:2])CO[*:2]"


@pytest.fixture
def ax():
    figure, ax = plt.subplots()
    yield ax
    plt.close(figure)


def _texts(ax) -> list[str]:
    return [child.get_text() for child in ax.get_children() if isinstance(child, Text) and child.get_text()]


def test_nodes_are_labelled_by_unit_and_isomer(ax) -> None:
    generator = ChainGenerator({"sty": STYRENE}, size=3, isomerism=[Isotactic()])
    G = generator.generate_topologies(1, seed=0)[0]

    assert draw_topology(G, ax=ax) is ax
    texts = _texts(ax)
    assert len(texts) == 3
    assert all(text.startswith("sty\n") and text[-1] in "+-" for text in texts)


def test_blocks_get_their_own_colours(ax) -> None:
    ps = ChainGenerator({"sty": STYRENE}, size=2)
    pmma = ChainGenerator({"mma": MMA}, size=2)
    G = SeriesGenerator({"A": ps, "B": pmma, "C": ps}, order=["A", "B", "C"]).generate_topologies(1, seed=0)[0]
    draw_topology(G, ax=ax)

    (nodes,) = ax.collections[:1]
    assert len({tuple(colour) for colour in nodes.get_facecolors()}) == 3  # A and C share sty, but not a colour


def test_connector_labels_show_every_bond(ax) -> None:
    pim1 = ChainGenerator({"ttsbi": TTSBI, "tftpn": TFTPN}, size=3, sequence=SequenceAlternating(["ttsbi", "tftpn"]))
    G = pim1.generate_topologies(1, seed=0)[0]
    draw_topology(G, ax=ax, show_connectors=True)

    edge_texts = [text for text in _texts(ax) if "-" in text and "\n" in text]
    assert len(edge_texts) == 2  # two junctions, two bonds (lines) each
    assert all(len(text.split("\n")) == 2 for text in edge_texts)


def test_a_dendrimer_draws(ax) -> None:
    tree = TreeGenerator({"core": TMP, "A": BIS_MPA, "H": "[*][H]"}, core="core", generations=3, growth="A",
                         end_groups={2: "H"})
    G = tree.generate_topologies(1, seed=0)[0]
    draw_topology(G, ax=ax, show_connectors=True)

    texts = _texts(ax)
    assert sorted(text for text in texts if "\n" not in text and "-" not in text) == sorted(
        ["core"] + ["A"] * 21 + ["H"] * 24
    )
    (nodes,) = ax.collections[:1]
    assert len({tuple(colour) for colour in nodes.get_facecolors()}) == 3


def test_a_branched_molecule_draws(ax) -> None:
    strand = ChainGenerator({"sty": STYRENE}, size=2)
    branched = BranchedGenerator({"strand": strand, "A": BIS_MPA, "H": "[*][H]"}, "strand", 3, "A",
                                 end_groups={1: "H", 2: "H"})
    G = branched.generate_topologies(1, seed=0)[0]
    draw_topology(G, ax=ax)

    # N.B.: 3 AB2 branch points need 1 + 3 * 2 = 7 strands, 4 of them leaves; the root strand's start is capped too
    assert sorted(_texts(ax)) == sorted(["A"] * 3 + ["sty"] * 14 + ["H"] * 5)
    (nodes,) = ax.collections[:1]
    assert len({tuple(colour) for colour in nodes.get_facecolors()}) == 3


def test_a_single_node_draws(ax) -> None:
    G = UnitGenerator(STYRENE, label="sty").generate_topologies(1, seed=0)[0]
    draw_topology(G, ax=ax)
    assert _texts(ax) == ["sty"]


def test_a_graph_without_unit_keys_raises() -> None:
    G = Graph()
    G.add_node(0, **{NODE_UNIT: "sty"})
    with pytest.raises(TypeError, match=r"needs a UnitKey.*\[0\]"):
        draw_topology(G)
