"""
Unbranched chains: linear and ladder polymers, and chains whose junctions vary in width

Every chain built here is a path of repeat units. A chain runs along its units' walks: each unit's entries (its
distinct walk entries) bond to the previous unit's exits (its distinct walk exits), paired by compatibility (see
topology.pair_connectors). A junction has as many bonds as the units on either side give it, so one generator builds
linear polymers (one bond per junction), ladder polymers (several, e.g. PIM-1) and chains whose junction widths vary
along the sequence.

End groups are units of the lexicon too, named by connector selectors (see topology.group_sites): e.g.
{1: "initiator", 2: "H"} bonds an initiator to the chain's free marker-1 connector and an H to its free marker-2
connector, and {(1, 3): "span"} bonds one cap across both strands of a ladder's start. A cap's other connectors become
the chain's new start or end, so a linker cap can join a composite
"""

from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from typing import Optional

import numpy as np
from networkx import Graph

from .._common import ConnectorSelector, Node, Site, UnitLabel, Walk
from ..conventions import (
    DEFAULT_CONNECTOR_CONVENTIONS,
    WILDCARD,
    ConnectorConventions,
    connector_marker,
    free_connectors,
)
from ..exceptions import ConventionError, ModelError
from ..isomers.keys import UnitKey
from ..lexicon import Lexicon
from ..models.isomerism import IsomerismModel, axes_by_unit, draw_isomers
from ..models.sequence import SequenceModel, SequenceRandom
from ..models.size import SizeDistribution, coerce_size
from ..topology import EDGE_BONDS, GRAPH_ENDS, NODE_UNIT, pair_connectors
from ._shared import UnitLike, _Cap, _check_end_groups, _check_no_axes, _count, _plan_caps, _walk_sides
from .base import SimpleGenerator

type Side = str  # "start" (a unit's entries) or "end" (its exits)

SIDES: tuple[Side, Side] = ("start", "end")



#region Chains
class ChainGenerator(SimpleGenerator):
    """
    Unbranched chains of repeat units: linear and ladder polymers, and chains whose junction widths vary

    Each junction bonds one unit's exits to the next unit's entries, paired by compatibility; a unit's entries and
    exits are its distinct walk entries and exits, in walk order. Junction widths may differ between pairs of units,
    so a sequence can put two units side by side that can't join: that raises ConventionError when the topology is
    generated, naming both keys.

    Ladder polymers (e.g. PIM-1) have units with several walks (strands), so several bonds per junction. A junction
    flip is a regio swap of a unit's entry markers:
        RegioRandom({"flipped": (1, 3)}, prob={RegioRandom.UNSWAPPED: 1 - p, "flipped": p}, units=["ttsbi"])
    For junction widths that vary along a chain, give a traversal rule such as EntryExit, since OddToEven can't lead
    one entry to exits with different markers.

    Each chain is numbered in chain order: its start caps, its units, then its end caps.

    Parameters
    ----------
    lexicon : Mapping[UnitLabel, str | Primitive | UnitEntry]
        Every unit by label, repeat units and end groups alike, as SMILES with linker map numbers, Primitives, or
        UnitEntries. The labels that aren't end groups are the repeat units. An end group may carry wildcard
        connectors (an unnumbered "*", e.g. "[*][H]"), which bond any marker; a repeat unit may not. An end group has
        one isomer, so it may not be a UnitEntry with isomerism axes
    size : SizeDistribution | int
        The number of units per chain; an int is a monodisperse size
    sequence : SequenceModel, optional
        The order of repeat units along a chain; by default an equimolar SequenceRandom over the repeat units
    isomerism : IsomerismModel | Sequence[IsomerismModel], default ()
        The isomerism models (e.g. Atactic(), RegioRandom(...)), or one model alone; their order fixes the order of
        random draws. They draw
        for repeat units only, and may not list an end group
    end_groups : Mapping[ConnectorSelector, UnitLabel], optional
        Which end group bonds which chain-end connectors, by connector selector (a marker, or a tuple of markers):
        e.g. {1: "initiator", 2: "H"}, or {(1, 3): "span"} for one cap across a ladder's two strands. Each group of
        free connectors a selector picks at a chain end gets its own copy of the end group; connectors no selector
        picks stay free. Separate selectors give separate copies: {1: "span", 3: "span"} bonds one span to each
        strand, each once, and their other connectors become chain ends. An end group bonds through its numbered
        connectors before its wildcards (see topology.pair_connectors), so a linker cap like [*:1]CC[*] leaves its
        wildcard as the chain's new end
    conventions : ConnectorConventions, default DEFAULT_CONNECTOR_CONVENTIONS
        What each unit's connectors bond to, and the walks through each unit
    embed_random_seed : int, default 0
        Seed for embedding the units' coordinates

    Raises
    ------
    ConventionError
        If some isomer of a repeat unit has no walks, a connector that is both an entry and an exit, or a wildcard; or
        if an end-group selector picks no chain end, an incomplete or ambiguous group, or a group its end group can't
        bond in exactly one way
    """

    def __init__(
        self,
        lexicon: Mapping[UnitLabel, UnitLike],
        *,
        size: SizeDistribution | int,
        sequence: Optional[SequenceModel] = None,
        isomerism: IsomerismModel | Sequence[IsomerismModel] = (),
        end_groups: Optional[Mapping[ConnectorSelector, UnitLabel]] = None,
        conventions: ConnectorConventions = DEFAULT_CONNECTOR_CONVENTIONS,
        embed_random_seed: int = 0,
    ) -> None:
        ## 1) which labels repeat and which cap, then the statistics, with an equimolar random sequence by default
        _check_lexicon(lexicon)
        end_groups = {} if (end_groups is None) else end_groups
        _check_end_groups(end_groups, lexicon)
        caps = set(end_groups.values())
        _check_no_axes(lexicon, sorted(caps), "End group(s)", "end groups have no isomers")
        repeat_labels = [label for label in lexicon if label not in caps]
        _check_has_repeat_units(repeat_labels, caps)
        self._size = coerce_size(size)
        self._sequence = sequence if (sequence is not None) else SequenceRandom({label: 1.0 for label in repeat_labels})
        _check_sequence(self._sequence, repeat_labels, caps)
        self._isomerism = _as_models(isomerism)
        _check_models_skip_caps(self._isomerism, caps)

        ## 2) one lexicon of units and caps, with axes for the repeat units only, every template built
        combined = Lexicon.from_units(dict(lexicon), conventions=conventions, embed_random_seed=embed_random_seed)
        # N.B.: models are probed against the repeat units alone, so a cap never gets an axis

        # GG: FLAG:OPTO is a seperate lexicon construction needed?
        repeat_units = Lexicon([combined.entry(label) for label in repeat_labels], conventions=conventions)
        for label in repeat_labels:
            _check_no_wildcards(label, conventions.markers(combined.entry(label).primitive))
        combined.add_axes(axes_by_unit(self._isomerism, repeat_units))
        super().__init__(combined)

        ## 3) every repeat key's sides: its distinct walk entries ("start") and exits ("end")
        walks = {key: self._lexicon.walks(key) for key in self.keys if key.label not in caps}
        _check_has_walks(walks)
        self._sides: dict[tuple[UnitKey, Side], tuple[int, ...]] = {}
        for key, key_walks in walks.items():
            self._sides[(key, "start")], self._sides[(key, "end")] = _walk_sides(key, key_walks)

        ## 4) the end groups at each end of each repeat key, so generation never searches
        self._end_groups = dict(end_groups)
        self._caps: dict[tuple[UnitKey, Side], tuple[_Cap, ...]] = {
            (key, side): self._caps_at(key, side) for key, side in self._sides
        }
        self._check_selectors_used()

        self._junctions: dict[tuple[UnitKey, UnitKey], tuple[tuple[int, int], ...]] = {}  # cached on first meeting

    @property
    def size(self) -> SizeDistribution:
        """The distribution of the number of units per chain"""
        return self._size

    @property
    def sequence(self) -> SequenceModel:
        """The model of the order of units along a chain"""
        return self._sequence

    @property
    def isomerism(self) -> tuple[IsomerismModel, ...]:
        """The isomerism models, in the order they draw"""
        return self._isomerism

    @property
    def end_groups(self) -> Mapping[ConnectorSelector, UnitLabel]:
        """Which end group bonds which chain-end connectors, by connector selector (a copy)"""
        return dict(self._end_groups)

    def entries(self, key: UnitKey) -> tuple[int, ...]:
        """A repeat key's entries: its distinct walk entries, in walk order, as indices into its free connectors"""
        return self._sides[(key, "start")]

    def exits(self, key: UnitKey) -> tuple[int, ...]:
        """A repeat key's exits: its distinct walk exits, in walk order, as indices into its free connectors"""
        return self._sides[(key, "end")]

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        """
        Draw one chain: a path of units, each one's exits bonded to the next one's entries, with its end groups

        Nodes are numbered in chain order: start caps, units, end caps. Random numbers are drawn in a fixed order:
        size, sequence, then each isomerism model in list order; capping draws nothing

        Raises
        ------
        ConventionError
            If the drawn sequence puts two units side by side whose exits and entries can't be paired one way
        """
        ## 1) which units, and which isomer of each
        n_units = self._size.sample(1, rng)[0]
        labels = self._sequence.sample(n_units, rng)
        keys = draw_isomers(labels, self._isomerism, self._lexicon, rng)

        ## 2) every node, in chain order
        start_caps, end_caps = self._caps[(keys[0], "start")], self._caps[(keys[-1], "end")]
        first = len(start_caps)
        last = first + n_units - 1
        start_cap_nodes = tuple(range(first))
        end_cap_nodes = tuple(range(last + 1, last + 1 + len(end_caps)))

        G = Graph()
        G.add_nodes_from((node, {NODE_UNIT: cap.key}) for node, cap in zip(start_cap_nodes, start_caps))
        G.add_nodes_from((first + i, {NODE_UNIT: key}) for i, key in enumerate(keys))
        G.add_nodes_from((node, {NODE_UNIT: cap.key}) for node, cap in zip(end_cap_nodes, end_caps))

        ## 3) the path of units
        for node, (key_u, key_v) in enumerate(pairwise(keys), start=first):
            G.add_edge(node, node + 1, **{EDGE_BONDS: tuple(
                ((node, i), (node + 1, j)) for i, j in self._junction(key_u, key_v)
            )})

        ## 4) the end groups, and the chain's ends: the first unit's entries and the last unit's exits, as capped
        G.graph[GRAPH_ENDS] = {
            "start": self._bond_caps(G, first, keys[0], "start", start_cap_nodes),
            "end": self._bond_caps(G, last, keys[-1], "end", end_cap_nodes),
        }
        return G

    def _caps_at(self, key: UnitKey, side: Side) -> tuple[_Cap, ...]:
        """
        The end groups at one end of a repeat key: each group of its side's connectors a selector picks, and how that
        selector's end group bonds it

        Raises
        ------
        ConventionError
            If a selector picks an incomplete or ambiguous group, or an end group can't bond its group in exactly one
            way, naming the key, the end and the selector
        """
        return _plan_caps(key, self._sides[(key, side)], self._end_groups, self.template, f"the {side} of {key!r}")

    def _bond_caps(
        self,
        G: Graph,
        node: Node,
        key: UnitKey,
        side: Side,
        cap_nodes: Sequence[Node],
    ) -> tuple[Site, ...]:
        """
        Bond one end's caps (already added as cap_nodes) in place, and return that end's sites

        Bonds are written upstream first: cap to chain at the start, chain to cap at the end. Each end connector stays
        an end if no cap bonds it; otherwise its cap's leftover connectors take its place, once per cap
        """
        caps = self._caps[(key, side)]
        for cap_node, cap in zip(cap_nodes, caps, strict=True):
            if side == "start":
                G.add_edge(cap_node, node, **{EDGE_BONDS: tuple(((cap_node, j), (node, i)) for i, j in cap.bonds)})
            else:
                G.add_edge(node, cap_node, **{EDGE_BONDS: tuple(((node, i), (cap_node, j)) for i, j in cap.bonds)})

        cap_of = {i: n for n, cap in enumerate(caps) for i, _ in cap.bonds}
        ends: list[Site] = []
        placed: set[int] = set()
        for idx in self._sides[(key, side)]:
            if (n := cap_of.get(idx)) is None:
                ends.append((node, idx))
            elif n not in placed:
                placed.add(n)
                ends.extend((cap_nodes[n], k) for k in caps[n].leftovers)

        return tuple(ends)

    def _junction(self, key_u: UnitKey, key_v: UnitKey) -> tuple[tuple[int, int], ...]:
        """
        The bonds between two consecutive units: (u's connector index, v's connector index) per bond

        Pairs u's exits with v's entries by compatibility; cached, since it depends only on the two keys

        Raises
        ------
        ConventionError
            If the exits and entries can't be paired one way (none, or several), naming both keys and their widths
        """
        if (key_u, key_v) not in self._junctions:
            exits, entries = self.exits(key_u), self.entries(key_v)
            connectors_u, connectors_v = free_connectors(self.template(key_u)), free_connectors(self.template(key_v))
            try:
                pairs = pair_connectors([connectors_u[i] for i in exits], [connectors_v[j] for j in entries])
            except ConventionError as error:
                raise ConventionError(
                    f"Can't join {key_u!r} to the next unit {key_v!r} ({_count(exits, 'exit')}, "
                    f"{_count(entries, 'entry', 'entries')}): {error}"
                ) from error
            self._junctions[(key_u, key_v)] = tuple((exits[i], entries[j]) for i, j in pairs)

        return self._junctions[(key_u, key_v)]

    def _check_selectors_used(self) -> None:
        """Require every end-group selector to pick a group at some end of some repeat key"""
        used = {cap.selector for caps in self._caps.values() for cap in caps}
        if unused := [selector for selector in self._end_groups if selector not in used]:
            markers = {
                side: sorted({
                    connector_marker(free_connectors(self.template(key))[idx])
                    for (key, key_side), idxs in self._sides.items() if key_side == side
                    for idx in idxs
                })
                for side in SIDES
            }
            raise ConventionError(
                f"End-group selector(s) {unused} pick no connector at either end of any repeat unit; chain starts "
                f"carry markers {markers['start']} and chain ends {markers['end']}"
            )

    def __repr__(self) -> str:
        return f"ChainGenerator(labels={sorted({key.label for key, _ in self._sides})})"


def _as_models(isomerism: object) -> tuple[IsomerismModel, ...]:
    """Isomerism models as a tuple: one model alone is wrapped, and any other collection is checked item by item"""
    if isinstance(isomerism, IsomerismModel):
        return (isomerism,)
    _check_isomerism_collection(isomerism)
    # N.B.: made a tuple before its items are checked, so an iterator isn't used up by the check
    models = tuple(isomerism)
    _check_isomerism_models(models)

    return models


#region Chain validation
def _check_lexicon(lexicon: object) -> None:
    """Require a non-empty mapping of units"""
    if not isinstance(lexicon, Mapping):
        raise TypeError(f"The lexicon must be a mapping of label to unit, got {type(lexicon).__name__}")
    if not lexicon:
        raise ValueError("The lexicon needs at least one repeat unit")


def _check_isomerism_collection(isomerism: object) -> None:
    """Require a collection (not a str) to read isomerism models from"""
    if isinstance(isomerism, (str, bytes)) or not isinstance(isomerism, Iterable):
        raise TypeError(
            f"isomerism must be an IsomerismModel or a sequence of them, got {isomerism!r} "
            f"({type(isomerism).__name__})"
        )


def _check_isomerism_models(models: tuple[object, ...]) -> None:
    """Require every item to be an isomerism model"""
    if bad := [model for model in models if not isinstance(model, IsomerismModel)]:
        raise TypeError(
            f"isomerism must be an IsomerismModel or a sequence of them; {bad} "
            f"({', '.join(type(model).__name__ for model in bad)}) aren't models"
        )


def _check_has_repeat_units(repeat_labels: Sequence[UnitLabel], caps: set[UnitLabel]) -> None:
    """Require at least one label of the lexicon not to be an end group"""
    if not repeat_labels:
        raise ValueError(f"Every unit of the lexicon is an end group ({sorted(caps)}); a chain needs a repeat unit")


def _check_models_skip_caps(models: Sequence[IsomerismModel], caps: set[UnitLabel]) -> None:
    """Require no isomerism model to list an end group: end groups have no isomers"""
    for model in models:
        if isinstance(model, IsomerismModel) and (listed := sorted(set(model.units or ()) & caps)):
            raise ModelError(f"{model!r} lists end group(s) {listed}; isomerism models draw for repeat units only")


def _check_sequence(sequence: object, repeat_labels: Sequence[UnitLabel], caps: set[UnitLabel]) -> None:
    """Require a sequence model that emits only repeat units"""
    if not isinstance(sequence, SequenceModel):
        raise TypeError(f"The sequence must be a SequenceModel, got {sequence!r} ({type(sequence).__name__})")
    if emitted_caps := sorted(sequence.labels & caps):
        raise ValueError(f"{sequence!r} can emit end group(s) {emitted_caps}; a sequence emits repeat units only")
    if unknown := sorted(sequence.labels - set(repeat_labels)):
        raise ValueError(
            f"{sequence!r} can emit unit(s) {unknown}, which aren't repeat units of the lexicon {list(repeat_labels)}"
        )


def _check_no_wildcards(label: UnitLabel, markers: Sequence[int]) -> None:
    """Require a repeat unit to have no wildcard connector, since a chain can't run through one"""
    if WILDCARD in markers:
        raise ConventionError(
            f"The repeat unit {label!r} has a wildcard connector (an unnumbered '*'); wildcards are for end groups "
            "only, since a chain can't run through one"
        )


def _check_has_walks(walks: Mapping[UnitKey, tuple[Walk, ...]]) -> None:
    """Require every repeat key to have at least one walk, so it can sit inside a chain"""
    if missing := sorted({key.label for key, key_walks in walks.items() if not key_walks}):
        raise ConventionError(
            f"The unit(s) {missing} have no walks, so they can't form a chain; check their markers, or give a "
            "traversal rule (e.g. EntryExit)"
        )
