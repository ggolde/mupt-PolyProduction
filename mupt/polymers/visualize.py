"""
Quick plots of topology graphs, for inspection while building systems

matplotlib is imported only when something is drawn, so the rest of mupt.polymers doesn't depend on it
"""

from collections.abc import Hashable

import networkx as nx
from networkx import Graph

from .isomers.keys import UnitKey
from .topology import EDGE_BONDS, NODE_UNIT


#region Drawing
def draw_topology(G: Graph, ax=None, show_connectors: bool = False):
    """
    Quick plot of a topology graph: one node per unit, labelled and coloured by unit

    Each node shows its unit label, then its isomer's values (e.g. "sty" over "+,swapped"). Nodes are coloured by
    their full component path and label, so blocks and arms stand out even when they share units

    Parameters
    ----------
    G : Graph
        A topology graph, e.g. from a generator's generate_topology()
    ax : matplotlib Axes, optional
        Where to draw; the current Axes by default
    show_connectors : bool, default False
        Whether to label each edge with its bonds' connector indices, upstream first, one line per bond (so a ladder
        junction shows two), e.g. "1-0"

    Returns
    -------
    ax : matplotlib Axes
        The Axes drawn on
    """
    _check_units(G)
    ax = ax or _pyplot().gca()

    keys: dict[Hashable, UnitKey] = dict(G.nodes(data=NODE_UNIT))
    labels = {node: _short(key) for node, key in keys.items()}
    colours = _colours_by(["/".join((*key.component, key.label)) for key in keys.values()])

    # N.B.: kamada_kawai suits chains, stars and combs, but needs two nodes to place
    pos = nx.kamada_kawai_layout(G) if (G.number_of_nodes() > 1) else {node: (0.0, 0.0) for node in G}
    nx.draw(G, pos, ax=ax, labels=labels, node_color=colours, node_size=500, font_size=8)

    if show_connectors:
        edge_labels = {
            (u, v): "\n".join(f"{idx_a}-{idx_b}" for (_, idx_a), (_, idx_b) in bonds)
            for u, v, bonds in G.edges(data=EDGE_BONDS)
        }
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax, font_size=7)

    return ax


def _short(key: UnitKey) -> str:
    """A node's text: its unit label, and its isomer's values below it, if it has any"""
    if not key.isomer:
        return key.label
    return f"{key.label}\n{','.join(str(value) for value in key.isomer.values())}"


def _colours_by(values: list[str]) -> list:
    """One tab10 colour per distinct value, in sorted order of the values"""
    plt = _pyplot()
    colour = {value: plt.cm.tab10(i % 10) for i, value in enumerate(sorted(set(values)))}
    return [colour[value] for value in values]


def _pyplot():
    """matplotlib.pyplot, imported on first use"""
    import matplotlib.pyplot as plt
    return plt


#region Drawing validation
def _check_units(G: object) -> None:
    """Require a graph whose every node has a UnitKey"""
    if not isinstance(G, Graph):
        raise TypeError(f"draw_topology draws a networkx Graph, got {type(G).__name__}")
    if missing := [node for node, key in G.nodes(data=NODE_UNIT) if not isinstance(key, UnitKey)]:
        raise TypeError(f"Every node of a topology needs a UnitKey as its {NODE_UNIT!r} attribute; nodes {missing} don't")
