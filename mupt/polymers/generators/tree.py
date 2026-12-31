"""
Trees: dendrimers and hyperbranched polymers, grown outward from a core one generation at a time

A tree starts from its core (generation 0). Each next generation puts one child on every open site of the one before,
the child drawn by a growth model (see models.growth), until the last generation, whose open sites get end groups.
A child's role is read from its walks:

    branch unit     has walks: it attaches to its parent's site through its one walk entry, and its walk exits are
                    the next generation's sites (e.g. bis-MPA, [*:1]C(=O)C(C)(CO[*:2])CO[*:2]); its side connectors,
                    on no walk, stay free
    terminator      has no walks (e.g. [*][H]): it attaches through whichever of its connectors bonds the site,
                    numbered ones before wildcards (see topology.pair_connectors), and ends its branch

The core's walks aren't used. Its sites are inferred from compatibility instead, through numbered bonds only: a core
connector grows if some unit the growth model can place on the core bonds it without a wildcard, and then every such
unit must be able to attach there, wildcards included. A connector only a wildcard can bond stays free (which raises,
unless free core connectors are allowed): a wildcard bonds anything, so it says nothing about where the tree branches.
E.g. with GrowthRandom({"A": 9, "t": 1}) and t = [*][H], the core's marker-2 connectors grow (A bonds them, and t can
cap them early), while a marker-5 handle only t could bond stays free, as numbered connectors are preferred over
wildcards everywhere (see topology.pair_connectors).

Every bond the tree might need is checked at construction, over every parent the tree can reach and every child the
growth model can place on it (see GrowthModel.support), so drawing a tree never fails on bonding
"""

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Optional
from warnings import warn

import numpy as np
from networkx import Graph

from .._common import ConnectorSelector, Marker, Node, UnitLabel
from ..conventions import (
    DEFAULT_CONNECTOR_CONVENTIONS,
    WILDCARD,
    ConnectorConventions,
    connector_marker,
    free_connectors,
    is_wildcard,
)
from ..exceptions import ConventionError
from ..isomers.keys import UnitKey
from ..lexicon import Lexicon
from ..models.growth import GrowthModel, coerce_growth
from ..topology import EDGE_BONDS, GRAPH_ENDS, NODE_UNIT, pair_connectors
from ._shared import UnitLike, _Cap, _check_end_groups, _check_no_axes, _plan_caps, _shown, _walk_sides
from .base import SimpleGenerator, _check_label_types


#region Trees
class TreeGenerator(SimpleGenerator):
    """
    Trees of units grown from a core, one generation at a time: dendrimers and hyperbranched polymers

    Generation 0 is the core. Each next generation puts one child on every open site of the one before: the core's
    growing connectors, then each branch unit's walk exits. The growth model draws every child, so GrowthFixed gives a
    perfect dendrimer, and a model that can place a terminator gives a defective or hyperbranched one. After the last
    generation, the open sites get end groups. A terminator's and an end group's other connectors stay free, and so
    do branch units' side connectors.

    Parameters
    ----------
    lexicon : Mapping[UnitLabel, str | Primitive | UnitEntry]
        Every unit by label: the core, the units the growth model places, and the end groups, as SMILES with linker
        map numbers, Primitives, or UnitEntries
    core : UnitLabel
        The unit of generation 0. A core connector grows if some unit the growth model can place on the core bonds it
        through numbered connectors (no wildcard), and every such unit must then be able to attach there; a connector
        only a wildcard can bond, or none, stays free
    generations : int
        The number of generations grown on the core, at least 0; 0 is the core alone (with its end groups)
    growth : GrowthModel | UnitLabel
        Draws the child on each open site; a label is a GrowthFixed of that unit. A unit it places with walks is a
        branch unit, which must have exactly one distinct walk entry and no wildcard connector; one without walks is
        a terminator. Only the units the tree can place are checked: those in the model's support of some parent the
        tree reaches within its generations (a unit with a weight of 0 never is)
    end_groups : Mapping[ConnectorSelector, UnitLabel], optional
        Which end group bonds which open connectors after the last generation, by connector selector, as for
        ChainGenerator: e.g. {2: "H"} caps every open marker-2 exit. Connectors no selector picks stay free, and free
        core connectors are never capped
    allow_free_core_connectors : bool, default False
        Whether core connectors that nothing the growth model places bonds without a wildcard may stay free; if not,
        they raise. Free
        core connectors are the tree's start, so a dendron (a core with one free connector, its focal point) can be
        joined to other components, e.g. in a SeriesGenerator
    conventions : ConnectorConventions, default DEFAULT_CONNECTOR_CONVENTIONS
        What each unit's connectors bond to, and the walks through each unit
    embed_random_seed : int, default 0
        Seed for embedding the units' coordinates

    Raises
    ------
    ConventionError
        If a branch unit has more than one walk entry or a wildcard; if some unit the growth model can place can't
        bond some site it may be placed on; if a core connector nothing bonds without a wildcard is free (and that
        isn't allowed), or nothing can grow on the core at all; or if an end-group selector picks no open connector, an incomplete or
        ambiguous group, or one its end group can't bond in exactly one way
    ValueError
        If the growth model can't draw on a parent the tree can reach (e.g. a GrowthMarkov with no row for it), or the
        core, an end group or a unit the tree can place is a UnitEntry with isomerism axes (isomerism isn't supported
        yet)

    Warns
    -----
    UserWarning
        If some unit of the lexicon is neither the core, a unit the growth model places, nor an end group
    """

    def __init__(
        self,
        lexicon: Mapping[UnitLabel, UnitLike],
        *,
        core: UnitLabel,
        generations: int,
        growth: GrowthModel | UnitLabel,
        end_groups: Optional[Mapping[ConnectorSelector, UnitLabel]] = None,
        allow_free_core_connectors: bool = False,
        conventions: ConnectorConventions = DEFAULT_CONNECTOR_CONVENTIONS,
        embed_random_seed: int = 0,
    ) -> None:
        ## 1) the arguments, and the units they name
        _check_lexicon(lexicon)
        _check_core(core, lexicon)
        _check_generations(generations)
        growth = coerce_growth(growth)
        _check_growth_labels(growth, lexicon)
        end_groups = {} if (end_groups is None) else end_groups
        _check_end_groups(end_groups, lexicon)
        _check_no_axes(lexicon, [core, *sorted(set(end_groups.values()))], "Unit(s)", _NO_ISOMERISM)
        self._core = core
        self._generations = int(generations)
        self._growth = growth
        self._end_groups = dict(end_groups)
        self._allow_free = bool(allow_free_core_connectors)
        if unused := [label for label in lexicon if label not in {core, *growth.labels, *end_groups.values()}]:
            warn(f"Unit(s) {unused} of the lexicon are neither the core, a growth unit nor an end group", stacklevel=2)

        ## 2) one lexicon, every template built
        super().__init__(Lexicon.from_units(dict(lexicon), conventions=conventions, embed_random_seed=embed_random_seed))

        ## 3) roles, read as each unit the tree can place is first met (see _classify): a branch unit's entry and
        # exits, or a terminator. N.B.: a label the model can never draw, or not within the generations, isn't checked
        self._entry: dict[UnitLabel, int] = {}
        self._exits: dict[UnitLabel, tuple[int, ...]] = {}
        self._terminators: set[UnitLabel] = set()

        ## 4) which core connectors grow, by compatibility, and how each child attaches to each site
        self._attachments: dict[tuple[UnitLabel, int, UnitLabel], int] = {}  # (parent, site, child): child connector
        self._growing, self._free = self._infer_core_sites()
        core_markers = [connector_marker(c) for c in free_connectors(self.template(UnitKey(core)))]
        _check_free_core(core, self._free, core_markers, self._allow_free)
        _check_core_grows(core, self._growing, core_markers, self._generations, self._support(core, "the core"))

        ## 5) every branch unit the tree can reach before its last generation bonds every child on every exit
        last = self._check_reachable()

        ## 6) the end groups on the open connectors after the last generation, so generation never searches
        open_sites = {core: self._growing} if (self._generations == 0) else {label: self._exits[label] for label in last}
        self._caps: dict[UnitLabel, tuple[_Cap, ...]] = {
            label: _plan_caps(UnitKey(label), idxs, self._end_groups, self.template, self._where(label))
            for label, idxs in open_sites.items()
        }
        self._check_selectors_used(open_sites)

    @property
    def core(self) -> UnitLabel:
        """The unit of generation 0"""
        return self._core

    @property
    def generations(self) -> int:
        """The number of generations grown on the core"""
        return self._generations

    @property
    def growth(self) -> GrowthModel:
        """The model drawing the child on each open site"""
        return self._growth

    @property
    def end_groups(self) -> Mapping[ConnectorSelector, UnitLabel]:
        """Which end group bonds which open connectors after the last generation, by connector selector (a copy)"""
        return dict(self._end_groups)

    @property
    def allow_free_core_connectors(self) -> bool:
        """Whether core connectors that nothing can bond may stay free"""
        return self._allow_free

    @property
    def growing_core_connectors(self) -> tuple[int, ...]:
        """The core connectors children grow on, as indices into its free connectors"""
        return self._growing

    @property
    def free_core_connectors(self) -> tuple[int, ...]:
        """The core connectors nothing the growth model places can bond, which stay free"""
        return self._free

    @property
    def branch_units(self) -> frozenset[UnitLabel]:
        """The units the tree can place that have walks, which open sites for the next generation"""
        return frozenset(self._entry)

    @property
    def terminators(self) -> frozenset[UnitLabel]:
        """The units the tree can place that have no walks, which end their branch"""
        return frozenset(self._terminators)

    def entry(self, label: UnitLabel) -> int:
        """A branch unit's entry: the connector it attaches to its parent by, as an index into its free connectors"""
        return self._entry[label]

    def exits(self, label: UnitLabel) -> tuple[int, ...]:
        """A branch unit's exits: its distinct walk exits, in walk order, which its children attach to"""
        return self._exits[label]

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        """
        Draw one tree: the core, then each generation breadth first, then the end groups on the last one's exits

        Nodes are numbered core first, then each generation in order (each in the order of its parents' sites), then
        the end groups. Every edge is written parent first. Random numbers: one call to the growth model per
        generation, with one parent per open site, in that order; growth stops early (with no more draws) once every
        branch has ended. The tree's start holds its free core connectors, and its end is empty
        """
        ## 1) the core, and its growing connectors as the first open sites
        G = Graph()
        G.add_node(0, **{NODE_UNIT: UnitKey(self._core)})
        open_sites: list[tuple[Node, UnitLabel, int]] = [(0, self._core, idx) for idx in self._growing]

        ## 2) each generation: one child per open site, and the exits of the branch units among them
        for generation in range(1, self._generations + 1):
            if not open_sites:
                break
            children = self._growth.sample([parent for _, parent, _ in open_sites], generation, rng)
            next_open: list[tuple[Node, UnitLabel, int]] = []
            for (node, parent, idx), child in zip(open_sites, children, strict=True):
                child_node = G.number_of_nodes()
                G.add_node(child_node, **{NODE_UNIT: UnitKey(child)})
                j = self._attachments[(parent, idx, child)]
                G.add_edge(node, child_node, **{EDGE_BONDS: (((node, idx), (child_node, j)),)})
                next_open.extend((child_node, child, exit_) for exit_ in self._exits.get(child, ()))
            open_sites = next_open

        ## 3) the end groups, on each last-generation node's exits (or on the core's sites, with no generations)
        for node in dict.fromkeys(node for node, _, _ in open_sites):
            for cap in self._caps[G.nodes[node][NODE_UNIT].label]:
                cap_node = G.number_of_nodes()
                G.add_node(cap_node, **{NODE_UNIT: cap.key})
                G.add_edge(node, cap_node, **{EDGE_BONDS: tuple(((node, i), (cap_node, j)) for i, j in cap.bonds)})

        G.graph[GRAPH_ENDS] = {"start": tuple((0, idx) for idx in self._free), "end": ()}
        return G

    def _infer_core_sites(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """
        The core's growing and free connectors, by numbered bonds: a connector grows if a unit the growth model can
        place on the core bonds it without a wildcard, and is free otherwise, even if a wildcard could bond it

        Raises
        ------
        ConventionError
            If a connector grows but some unit the model can place on the core can't attach there, since any of them
            may be drawn there
        """
        children = sorted(self._support(self._core, "the core"))
        for child in children:
            self._classify(child)
        connectors = free_connectors(self.template(UnitKey(self._core)))
        growing, free = [], []
        for idx, site in enumerate(connectors):
            ## 1) how each child attaches here, if it can, and whether through numbered connectors only
            attached: dict[UnitLabel, int] = {}
            errors: dict[UnitLabel, ConventionError] = {}
            for child in children:
                try:
                    attached[child] = self._attachment(self._core, idx, child)
                except ConventionError as error:
                    errors[child] = error
            numbered = [
                child for child, j in attached.items()
                if not (is_wildcard(site) or is_wildcard(free_connectors(self.template(UnitKey(child)))[j]))
            ]

            ## 2) a branch point only if some numbered bond says so; then every child must attach
            if not numbered:
                free.append(idx)
                continue
            if errors:
                _raise_partly_bondable(self._core, idx, site, numbered, errors)
            self._attachments.update({(self._core, idx, child): j for child, j in attached.items()})
            growing.append(idx)

        return tuple(growing), tuple(free)

    def _check_reachable(self) -> frozenset[UnitLabel]:
        """
        Check every child the growth model can place bonds every exit of every branch unit the tree can reach before
        its last generation, and return the branch units that can sit at the last generation

        Raises
        ------
        ConventionError
            If some child can't bond some exit it may be placed on
        """
        branch = self._entry.keys()
        frontier = (self._support(self._core, "the core") & branch) if self._growing else frozenset()  # generation 1
        for generation in range(1, self._generations):
            children_of = {parent: self._support(parent, f"generation {generation}") for parent in frontier}
            for child in sorted({child for children in children_of.values() for child in children}):
                self._classify(child)
            for parent, children in sorted(children_of.items()):
                for idx in self._exits[parent]:
                    for child in sorted(children):
                        if (parent, idx, child) not in self._attachments:
                            self._attachments[(parent, idx, child)] = self._attachment(parent, idx, child)
            frontier = frozenset(child for children in children_of.values() for child in children if child in branch)
            if not frontier:
                break

        return frontier

    def _classify(self, label: UnitLabel) -> None:
        """
        Read the role of a unit the tree can place, once: a branch unit's entry and exits, or a terminator

        Raises
        ------
        ValueError
            If the unit carries isomerism axes
        ConventionError
            If a branch unit has a wildcard connector, a connector that is both an entry and an exit, or more than one
            distinct entry
        """
        if (label in self._entry) or (label in self._terminators):
            return
        _check_no_axes({label: self._lexicon.entry(label)}, [label], "Unit(s)", _NO_ISOMERISM)
        key = UnitKey(label)
        if not (walks := self._lexicon.walks(key)):
            self._terminators.add(label)
            return

        _check_no_wildcards(label, [connector_marker(c) for c in free_connectors(self.template(key))])
        entries, exits = _walk_sides(key, walks)
        _check_one_entry(label, entries)
        self._entry[label], self._exits[label] = entries[0], exits

    def _support(self, parent: UnitLabel, where: str) -> frozenset[UnitLabel]:
        """The units the growth model can place on a site of `parent`, which sits at `where`"""
        try:
            return self._growth.support(parent)
        except ValueError as error:
            raise ValueError(
                f"The growth model {self._growth!r} can't grow on {parent!r}, which the tree can reach at {where}: "
                f"{error}"
            ) from error

    def _attachment(self, parent: UnitLabel, idx: int, child: UnitLabel) -> int:
        """
        The child's connector that bonds connector idx of the parent: a branch unit's entry, or the one of a
        terminator's connectors that bonds it (numbered ones before wildcards)

        Raises
        ------
        ConventionError
            If the child can't bond the parent's connector in exactly one way
        """
        site = free_connectors(self.template(UnitKey(parent)))[idx]
        child_connectors = free_connectors(self.template(UnitKey(child)))
        role = "branch unit" if (child in self._entry) else "terminator"
        try:
            if child in self._entry:
                pair_connectors([site], [child_connectors[self._entry[child]]])
                return self._entry[child]
            (_, j), = pair_connectors([site], child_connectors, partial=True)
            return j
        except ConventionError as error:
            raise ConventionError(
                f"The {role} {child!r} can't attach to connector {idx} of {parent!r} (marker "
                f"{_shown([connector_marker(site)])[0]!r}), which the growth model may place it on: {error}"
            ) from error

    def _where(self, label: UnitLabel) -> str:
        """Where a unit's open connectors are after the last generation, for messages"""
        if self._generations == 0:
            return f"the core {label!r}"
        return f"the exits of {label!r} in the last generation"

    def _check_selectors_used(self, open_sites: Mapping[UnitLabel, tuple[int, ...]]) -> None:
        """Require every end-group selector to pick a group of some unit's open connectors after the last generation"""
        used = {cap.selector for caps in self._caps.values() for cap in caps}
        if unused := [selector for selector in self._end_groups if selector not in used]:
            markers = _shown(
                connector_marker(free_connectors(self.template(UnitKey(label)))[idx])
                for label, idxs in open_sites.items()
                for idx in idxs
            )
            raise ConventionError(
                f"End-group selector(s) {unused} pick no open connector after the last generation "
                f"({self._generations}); "
                + (f"the open connectors there carry markers {markers}" if markers else "there are none")
            )

    def __repr__(self) -> str:
        return f"TreeGenerator(core={self._core!r}, generations={self._generations}, growth={self._growth!r})"


_NO_ISOMERISM = "TreeGenerator doesn't support isomerism yet"


#region Tree validation
def _check_lexicon(lexicon: object) -> None:
    """Require a non-empty mapping of units"""
    if not isinstance(lexicon, Mapping):
        raise TypeError(f"The lexicon must be a mapping of label to unit, got {type(lexicon).__name__}")
    if not lexicon:
        raise ValueError("The lexicon needs at least the core")


def _check_core(core: object, lexicon: Mapping[UnitLabel, UnitLike]) -> None:
    """Require the core to be a unit of the lexicon"""
    _check_label_types([core], "The core")
    if core not in lexicon:
        raise ValueError(f"The core {core!r} isn't in the lexicon {list(lexicon)}")


def _check_generations(generations: object) -> None:
    """Require the number of generations to be an int, at least 0"""
    if isinstance(generations, bool) or not isinstance(generations, Integral):
        raise TypeError(f"generations must be an int, got {generations!r} ({type(generations).__name__})")
    if generations < 0:
        raise ValueError(f"generations must be at least 0 (0 is the core alone), got {generations}")


def _check_growth_labels(growth: GrowthModel, lexicon: Mapping[UnitLabel, UnitLike]) -> None:
    """Require every unit the growth model was given to be in the lexicon"""
    if unknown := sorted(growth.labels - set(lexicon)):
        raise ValueError(
            f"{growth!r} can place unit(s) {unknown}, which aren't in the lexicon {list(lexicon)}; add them to it"
        )


def _check_no_wildcards(label: UnitLabel, markers: Sequence[Marker]) -> None:
    """Require a branch unit to have no wildcard connector, since a tree can't grow through one"""
    if WILDCARD in markers:
        raise ConventionError(
            f"The branch unit {label!r} has a wildcard connector (an unnumbered '*'); wildcards are for terminators "
            "and end groups only, since a tree can't grow through one"
        )


def _check_one_entry(label: UnitLabel, entries: tuple[int, ...]) -> None:
    """Require a branch unit to have exactly one distinct walk entry, since it attaches to its parent by one bond"""
    if len(entries) != 1:
        raise ConventionError(
            f"The branch unit {label!r} has {len(entries)} distinct walk entries {list(entries)}; a tree attaches "
            "each branch unit to its parent by one connector, so it needs exactly one (units with several, like "
            "ladder units, aren't supported yet)"
        )


def _raise_partly_bondable(
    core: UnitLabel,
    idx: int,
    connector: object,
    numbered: Sequence[UnitLabel],
    errors: Mapping[UnitLabel, ConventionError],
) -> None:
    """Raise for a growing core connector that some unit the growth model can place on the core can't attach to"""
    error = next(iter(errors.values()))
    raise ConventionError(
        f"Core connector {idx} of {core!r} (marker {_shown([connector_marker(connector)])[0]!r}) grows, since "
        f"{list(numbered)} bond it through numbered connectors, but {sorted(errors)} can't attach to it, and the growth "
        f"model can also place them on the core; give the core's connectors markers that every unit the model places "
        f"can bond, or that only wildcards can: {error}"
    ) from error


def _check_free_core(core: UnitLabel, free: Sequence[int], markers: Sequence[Marker], allow_free: bool) -> None:
    """Require every core connector to grow, unless free ones are allowed"""
    if free and not allow_free:
        raise ConventionError(
            f"Core connector(s) {list(free)} of {core!r} have marker(s) {_shown(markers[idx] for idx in free)}, which "
            "nothing the growth model can place on the core bonds without a wildcard (a wildcard bond doesn't make a "
            "connector grow); give them compatible markers, or pass allow_free_core_connectors=True"
        )


def _check_core_grows(
    core: UnitLabel,
    growing: Sequence[int],
    markers: Sequence[Marker],
    generations: int,
    children: frozenset[UnitLabel],
) -> None:
    """Require some core connector to grow, if the tree has any generation past the core"""
    if generations >= 1 and not growing:
        raise ConventionError(
            f"Nothing the growth model can place on the core ({sorted(children)}) bonds any connector of {core!r} "
            f"(markers {_shown(markers)}) without a wildcard, so no generation can grow"
        )
