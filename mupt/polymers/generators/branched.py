"""
Randomly branched polymers: branch-point components joined by linear strands into a random tree

Each molecule has N branch points, N drawn from a size distribution. A branch point is any component whose start is
one site (its entry) and whose end is two or more sites (its exits), e.g. an AB2 unit [*:1]C(C[*:2])C[*:2]. The root
branch point's entry gets a strand; each further branch point is attached by a new strand to an open exit chosen
uniformly at random among all open exits so far (a random recursive tree); every exit still open at the end gets a
leaf strand. A growth model draws which branch-point component goes at each branch point, conditioned on the branch
point at the other end of its incoming strand (ROOT for the root). End groups cap the leaf strands' free ends

Sources:
    - branch points per molecule as the descriptor of a branched molecule: Zimm & Stockmayer, J. Chem. Phys. 1949,
      17, 1301  doi:10.1063/1.1747157
"""

from collections.abc import Mapping, Sequence
from typing import Final, Optional
from warnings import warn

import numpy as np
from networkx import Graph

from ...mupr.primitives.primitive import Primitive

from .._common import ComponentLabel, ConnectorSelector, Site
from ..exceptions import ConventionError
from ..lexicon import UnitEntry
from ..models.growth import GrowthModel, coerce_growth
from ..models.size import SizeDistribution, coerce_size
from ..topology import GRAPH_ENDS, _check_selectors
from ._shared import _check_selectors_can_pick
from .base import CompositeGenerator, TopologyGenerator, _check_label_types
from .unit import UnitGenerator

ROOT: Final[str] = "root"  # the parent label the branch-point model is given for the root branch point


#region Branched polymers
class BranchedGenerator(CompositeGenerator):
    """
    Randomly branched polymers: N branch points joined by linear strands, wired by uniform random attachment

    Every strand is an independent draw of one component (linear_chain), so strand lengths follow its size model. A
    molecule with branch points of functionalities f_i (1 entry + f_i - 1 exits each) has 1 + sum(f_i - 1) strands, of
    which 1 + sum(f_i - 2) are leaves. A branched molecule's ends are empty, so it can't be joined to other components

    Parameters
    ----------
    components : Mapping[ComponentLabel, TopologyGenerator | str | Primitive | UnitEntry]
        The strand, branch-point and end-group generators by label; a bare unit is wrapped as a UnitGenerator. No
        component may be labelled ROOT
    linear_chain : ComponentLabel
        The component drawn for every strand; its start and end must be free
    n_branch_points : SizeDistribution | int
        The number of branch points N per molecule, drawn once per molecule; an int is a fixed count. N >= 1, so every
        molecule is branched
    branch_points : GrowthModel | ComponentLabel
        Draws the branch-point component at each branch point; a label is a GrowthFixed of it. Its parent is the
        label of the branch point at the other end of the incoming strand, or ROOT for the root, so a GrowthMarkov
        needs a ROOT row, and a row for every branch point it can place
    end_groups : Mapping[ConnectorSelector, ComponentLabel], optional
        Which end-group component caps which free leaf-strand connectors, by connector selector, e.g. {1: "H",
        2: "H"}; each group a selector picks gets its own instance, bonded through its free connectors (numbered ones
        before wildcards). Connectors no selector picks stay free

    Raises
    ------
    ConventionError
        If an end-group selector has a marker no unit of a simple strand carries (at construction); if a branch
        point's start isn't exactly one site or its end has fewer than two (at construction for a bare unit,
        otherwise at generation), a strand's start or end is empty, or a strand can't join a branch point (at
        generation)
    ValueError
        If the branch-point model can't draw on ROOT or on a branch point it can place

    Warns
    -----
    UserWarning
        If some component is neither the strand, a branch point the model can draw, nor an end group
    """

    def __init__(
        self,
        components: Mapping[ComponentLabel, "TopologyGenerator | str | Primitive | UnitEntry"],
        linear_chain: ComponentLabel,
        n_branch_points: SizeDistribution | int,
        branch_points: GrowthModel | ComponentLabel,
        end_groups: Optional[Mapping[ConnectorSelector, ComponentLabel]] = None,
    ) -> None:
        ## 1) the components, and the roles each label plays
        _check_no_root_component(components)
        super().__init__(components)
        _check_linear_chain(linear_chain, self._components)
        self._linear_chain = linear_chain
        self._n_branch_points = coerce_size(n_branch_points)
        self._branch_points = coerce_growth(branch_points)
        _check_branch_point_labels(self._branch_points, self._components)
        end_groups = {} if (end_groups is None) else end_groups
        _check_end_groups(end_groups, self._components)
        strand = self._components[linear_chain]
        _check_selectors_can_pick(end_groups, strand, "End-group", f"the strand {linear_chain!r}")
        self._end_groups = dict(end_groups)

        ## 2) every branch point the model can place, from the root on, and each one's support
        self._placeable = self._check_reachable()
        used = {linear_chain, *self._placeable, *end_groups.values()}
        if unused := [label for label in self._components if label not in used]:
            warn(
                f"Component(s) {unused} are neither the strand, a branch point the model can draw, nor an end group",
                stacklevel=2,
            )

        ## 3) a bare-unit branch point's ends are known now, so check them now
        for label in sorted(self._placeable):
            if isinstance(generator := self._components[label], UnitGenerator):
                ends = generator.generate_topology(np.random.default_rng(0)).graph[GRAPH_ENDS]
                _check_branch_point_ends(label, ends)

    @property
    def linear_chain(self) -> ComponentLabel:
        """The component drawn for every strand"""
        return self._linear_chain

    @property
    def n_branch_points(self) -> SizeDistribution:
        """The distribution of the number of branch points per molecule"""
        return self._n_branch_points

    @property
    def branch_points(self) -> GrowthModel:
        """The model drawing the branch-point component at each branch point"""
        return self._branch_points

    @property
    def end_groups(self) -> Mapping[ConnectorSelector, ComponentLabel]:
        """Which end-group component caps which free leaf-strand connectors, by connector selector (a copy)"""
        return dict(self._end_groups)

    @property
    def placeable(self) -> frozenset[ComponentLabel]:
        """The branch-point components the model can place, from the root on"""
        return self._placeable

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        """
        Draw one branched molecule: N branch points wired by uniform random attachment, strands between them, a leaf
        strand on every exit left open, and end groups on the leaf strands' free ends

        Random numbers are drawn in this order: N; the root's type, the root's own draws, its strand's draws; then for
        each further branch point, the open exit it attaches to, its type, its strand's draws and its own draws; then
        each leaf strand's draws, in the order of the open exits; then the caps' draws. Nodes follow the same order.
        A branch point's type is drawn with its parent's label (ROOT for the root) and its generation, the number of
        branch points from the root to it, inclusive (the root's is 1)

        Raises
        ------
        ConventionError
            If a branch point's start isn't exactly one site or its end has fewer than two, a strand's start or end is
            empty, a strand can't join a branch point, or an end group can't cap its group
        """
        G = Graph()
        n_branch_points = int(self._n_branch_points.sample(1, rng)[0])

        ## 1) the root, and the strand into its entry, whose start is the molecule's first free end
        root = self._branch_points.sample([ROOT], 1, rng)[0]
        entry, exits = self._add_branch_point(G, root, rng)
        strand = self._add_strand(G, rng)
        self._join_strand(G, strand["end"], entry, f"the root branch point {root!r}'s entry")
        leaf_ends = list(strand["start"])
        open_exits = [(site, root, 1) for site in exits]  # (exit site, its branch point's label, its generation)

        ## 2) each further branch point, on an open exit drawn uniformly
        for _ in range(n_branch_points - 1):
            site, parent, generation = open_exits.pop(int(rng.integers(len(open_exits))))
            label = self._branch_points.sample([parent], generation + 1, rng)[0]
            strand = self._add_strand(G, rng)
            self._join_strand(G, (site,), strand["start"], f"an exit {site} of the branch point {parent!r}")
            entry, exits = self._add_branch_point(G, label, rng)
            self._join_strand(G, strand["end"], entry, f"the branch point {label!r}'s entry")
            open_exits.extend((exit_site, label, generation + 1) for exit_site in exits)

        ## 3) a leaf strand on every exit left open
        for site, parent, _ in open_exits:
            strand = self._add_strand(G, rng)
            self._join_strand(G, (site,), strand["start"], f"an exit {site} of the branch point {parent!r}")
            leaf_ends.extend(strand["end"])

        ## 4) the caps; a branched molecule has no ends to join
        if self._end_groups:
            self._add_end_groups(G, leaf_ends, self._end_groups, rng, "the free ends of the leaf strands")
        G.graph[GRAPH_ENDS] = {"start": (), "end": ()}

        return G

    def _add_branch_point(
        self, G: Graph, label: ComponentLabel, rng: np.random.Generator,
    ) -> tuple[tuple[Site, ...], tuple[Site, ...]]:
        """Add one branch point of a component, and return its entry and its exits"""
        ends = self._add_component(G, label, rng)
        _check_branch_point_ends(label, ends)
        return ends["start"], ends["end"]

    def _add_strand(self, G: Graph, rng: np.random.Generator) -> dict[str, tuple[Site, ...]]:
        """Add one strand, and return its ends"""
        ends = self._add_component(G, self._linear_chain, rng)
        _check_strand_ends(self._linear_chain, ends)
        return ends

    def _join_strand(self, G: Graph, upstream: Sequence[Site], downstream: Sequence[Site], where: str) -> None:
        """Join a strand and a branch point, naming where in the message if they can't"""
        try:
            self._join(G, upstream, downstream)
        except ConventionError as error:
            raise ConventionError(f"The strand {self._linear_chain!r} can't join {where}: {error}") from error

    def _check_reachable(self) -> frozenset[ComponentLabel]:
        """
        Every branch point the model can place, following its support from ROOT; each one is a possible parent, so
        each must have a support too

        Raises
        ------
        ValueError
            If the model can't draw on ROOT or on a branch point it can place (e.g. a GrowthMarkov with no row for it)
        """
        placeable: set[ComponentLabel] = set()
        frontier = {ROOT}
        while frontier:
            children = set()
            for parent in sorted(frontier):
                children |= self._support(parent)
            frontier = children - placeable
            placeable |= children

        return frozenset(placeable)

    def _support(self, parent: str) -> frozenset[ComponentLabel]:
        """The branch points the model can place after `parent`"""
        try:
            return self._branch_points.support(parent)
        except ValueError as error:
            where = "the root" if parent == ROOT else f"the branch point {parent!r}"
            raise ValueError(
                f"The branch-point model {self._branch_points!r} can't draw after {where}, which a molecule can "
                f"contain: {error}"
            ) from error

    def __repr__(self) -> str:
        return (
            f"BranchedGenerator(linear_chain={self._linear_chain!r}, n_branch_points={self._n_branch_points!r}, "
            f"branch_points={self._branch_points!r})"
        )


#region Branched validation
def _check_no_root_component(components: object) -> None:
    """Require no component to be labelled ROOT, which is the root branch point's parent label"""
    if isinstance(components, Mapping) and ROOT in components:
        raise ValueError(
            f"{ROOT!r} is reserved: it is the parent label the branch-point model is given for the root; give that "
            "component another label"
        )


def _check_linear_chain(linear_chain: object, components: Mapping[ComponentLabel, TopologyGenerator]) -> None:
    """Require the strand to be a component"""
    _check_label_types([linear_chain], "The linear chain")
    if linear_chain not in components:
        raise ValueError(f"The linear chain {linear_chain!r} isn't among the components {list(components)}")


def _check_branch_point_labels(model: GrowthModel, components: Mapping[ComponentLabel, TopologyGenerator]) -> None:
    """Require every label the branch-point model was given to be a component"""
    if unknown := sorted(model.labels - set(components)):
        raise ValueError(
            f"The branch-point model {model!r} can draw {unknown}, which aren't among the components "
            f"{list(components)}"
        )


def _check_end_groups(end_groups: object, components: Mapping[ComponentLabel, TopologyGenerator]) -> None:
    """Require a mapping of valid connector selectors to component labels"""
    if not isinstance(end_groups, Mapping):
        raise TypeError(
            f"End groups must be a mapping of connector selector to component label, got {type(end_groups).__name__}"
        )
    _check_selectors(end_groups)
    _check_label_types(end_groups.values(), "End groups")
    if unknown := sorted({label for label in end_groups.values() if label not in components}):
        raise ValueError(f"End group(s) {unknown} aren't among the components {list(components)}")


def _check_branch_point_ends(label: ComponentLabel, ends: Mapping[str, Sequence[Site]]) -> None:
    """Require a branch point's start to be one site (its entry) and its end at least two (its exits)"""
    start, end = ends.get("start", ()), ends.get("end", ())
    if len(start) != 1:
        raise _branch_point_error(label, f"its start has {len(start)} sites {list(start)}", "exactly one entry")
    if len(end) < 2:
        raise _branch_point_error(label, f"its end has {len(end)} site(s) {list(end)}", "at least two exits")


def _check_strand_ends(label: ComponentLabel, ends: Mapping[str, Sequence[Site]]) -> None:
    """Require a strand's start and end both to have sites, so it can join a branch point at each"""
    if empty := [side for side in ("start", "end") if not ends.get(side)]:
        raise ConventionError(
            f"The strand {label!r} can't be one: its {' and '.join(empty)} {'is' if len(empty) == 1 else 'are'} "
            "empty, and a strand needs both (its start bonds a branch point's exit, its end the next branch point's "
            "entry); check its markers, or give a traversal rule"
        )


def _branch_point_error(label: ComponentLabel, found: str, needed: str) -> ConventionError:
    """The error for a branch point with the wrong ends"""
    return ConventionError(
        f"The branch point {label!r} can't be one: {found}, and a branch point needs {needed} (its start is the entry "
        "its incoming strand bonds, its end the exits its outgoing strands bond); check its markers, or give a "
        "traversal rule"
    )
