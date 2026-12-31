"""
Grafts: side chains attached to the free connectors of a backbone, chosen per group by a growth model

Combs, bottlebrushes and graft copolymers: the backbone is any component (a chain, a series, a unit), and each group
of its free connectors that a connector selector picks gets one draw from that selector's growth model. A draw names
the side chain to attach there, or FREE to leave the group as it is. Only the backbone's free connectors are ever
grafted, never a side chain's
"""

from collections.abc import Mapping, Sequence
from typing import Final
from warnings import warn

import numpy as np
from networkx import Graph

from ...mupr.primitives.primitive import Primitive

from .._common import ComponentLabel, ConnectorSelector, Marker, Site, UnitLabel
from ..conventions import connector_marker, free_connectors
from ..exceptions import ConventionError
from ..lexicon import UnitEntry
from ..models.growth import GrowthModel, coerce_growth
from ..topology import GRAPH_ENDS, NODE_UNIT, _check_selectors, free_sites, group_sites
from ._shared import _check_selectors_can_pick, _shown
from .base import CompositeGenerator, TopologyGenerator, _check_label_types
from .unit import UnitGenerator

FREE: Final[str] = "free"  # the label a graft model draws to leave a group of backbone connectors free

type Group = tuple[ConnectorSelector, tuple[Site, ...]]


#region Grafts
class GraftGenerator(CompositeGenerator):
    """
    Side chains grafted onto the free connectors of a backbone: combs, bottlebrushes and graft copolymers

    The backbone is a component like any other: a chain, a series, or a bare unit (which gives a star). The drawn
    backbone's free connectors are grouped by the keys of grafts (see topology.group_sites): a bare marker picks each
    connector with that marker on its own, and a tuple picks one connector per listed marker on a unit. Each group
    gets one draw from its selector's growth model, whose parent is the label of the backbone unit at the group's
    first connector (so a GrowthMarkov can graft differently on different units). A draw names the side chain bonded
    at the group, at the side chain's start, or FREE to leave the group free. Side chains are drawn independently,
    in the order of the groups' first connectors, so their sizes and isomers differ.

    The graft's ends are its backbone's ends, less any connectors that got a side chain, so a graft can be a component
    of a series. Backbone ends aren't reserved: to keep a chain end free, give it a marker no selector picks.

    Parameters
    ----------
    components : Mapping[ComponentLabel, TopologyGenerator | str | Primitive | UnitEntry]
        The backbone and side-chain generators by label; a bare unit is wrapped as a UnitGenerator. No component may
        be labelled FREE
    backbone : ComponentLabel
        The label of the backbone component
    grafts : Mapping[ConnectorSelector, GrowthModel | ComponentLabel]
        Which side chains each group of backbone connectors may get, by connector selector: a growth model over
        side-chain labels and FREE, e.g. {5: GrowthRandom({"PEG": 0.3, FREE: 0.7})}, or a bare label, which grafts
        that side chain on every group the selector picks. Each side chain's start must pair with its group in
        exactly one way
    allow_free_backbone_connectors : bool, default True
        Whether free backbone connectors no selector picks may stay free; if not, they raise. Groups that draw FREE
        are always allowed

    Raises
    ------
    ConventionError
        If a selector has a marker no backbone unit carries (at construction, for a simple backbone: a chain, tree or
        bare unit); a free backbone connector no selector picks isn't allowed, or a selector picks an incomplete or
        ambiguous group (at construction for a bare-unit backbone, otherwise at generation); or a side chain can't
        join its group (at generation). A drawn backbone with nothing to graft (e.g. a random copolymer with no
        unit of a selector's marker) isn't an error: it is the molecule, ungrafted
    ValueError
        If the growth model can't draw on a backbone unit (e.g. a GrowthMarkov with no row for it)

    Warns
    -----
    UserWarning
        If some component is neither the backbone nor a side chain any graft model can draw
    """

    def __init__(
        self,
        components: Mapping[ComponentLabel, "TopologyGenerator | str | Primitive | UnitEntry"],
        backbone: ComponentLabel,
        grafts: Mapping[ConnectorSelector, GrowthModel | ComponentLabel],
        *,
        allow_free_backbone_connectors: bool = True,
    ) -> None:
        _check_no_free_component(components)
        super().__init__(components)
        _check_backbone(backbone, self._components)
        _check_grafts(grafts)
        self._backbone = backbone
        self._grafts: dict[ConnectorSelector, GrowthModel] = {
            selector: coerce_growth(model) for selector, model in grafts.items()
        }
        _check_side_chains(self._grafts, self._components)
        self._allow_free = bool(allow_free_backbone_connectors)
        side_chains = {label for model in self._grafts.values() for label in model.labels} - {FREE}
        if unused := [label for label in self._components if label not in {backbone, *side_chains}]:
            warn(f"Component(s) {unused} are neither the backbone nor a side chain", stacklevel=2)

        ## a simple backbone's markers are known now: a selector none of whose units carry is a typo
        backbone_generator = self._components[backbone]
        _check_selectors_can_pick(self._grafts, backbone_generator, "Graft", f"the backbone {backbone!r}")

        ## a bare-unit backbone's free connectors are known too, so its groups and models are checked now
        if isinstance(backbone_generator, UnitGenerator):
            key = backbone_generator.key
            connectors = free_connectors(backbone_generator.template(key))
            sites, markers = [(0, idx) for idx in range(len(connectors))], [connector_marker(c) for c in connectors]
            groups = self._group(sites, markers)
            for selector in {selector for selector, _ in groups}:
                self._grafts[selector].support(key.label)  # N.B.: raises if the model can't draw on this unit

    @property
    def backbone(self) -> ComponentLabel:
        """The label of the backbone component"""
        return self._backbone

    @property
    def grafts(self) -> Mapping[ConnectorSelector, GrowthModel]:
        """Each selector's growth model, bare labels as GrowthFixed (a copy)"""
        return dict(self._grafts)

    @property
    def allow_free_backbone_connectors(self) -> bool:
        """Whether free backbone connectors no selector picks may stay free"""
        return self._allow_free

    def _generate_topology(self, rng: np.random.Generator) -> Graph:
        """
        Draw one graft: the backbone, then a side chain on each group of its free connectors that draws one

        Random numbers are drawn for the backbone first, then by each selector's growth model (one call per selector,
        in the order of its first group, one parent per group), then for each side chain, in the order of the groups'
        first connectors
        """
        ## 1) the backbone, and its free connectors grouped before any side chain is added
        G = Graph()
        ends = self._add_component(G, self._backbone, rng)
        backbone_sites = free_sites(G, self.template)
        markers = [connector_marker(connector) for connector in self._connectors_at(G, backbone_sites)]
        groups = self._group(backbone_sites, markers)  # N.B.: may be empty, leaving this backbone ungrafted

        ## 2) what each group gets: one call per selector, its groups' parents in group order
        drawn: dict[int, UnitLabel] = {}
        for selector in dict.fromkeys(selector for selector, _ in groups):
            idxs = [i for i, (group_selector, _) in enumerate(groups) if group_selector == selector]
            parents = [G.nodes[groups[i][1][0][0]][NODE_UNIT].label for i in idxs]
            drawn.update(zip(idxs, self._grafts[selector].sample(parents, 1, rng)))

        ## 3) the side chains, in group order, each joined at its start
        grafted: set[Site] = set()
        for i, (selector, group) in enumerate(groups):
            if drawn[i] == FREE:
                continue
            side_chain = self._add_component(G, drawn[i], rng)
            try:
                self._join(G, list(group), side_chain["start"])
            except ConventionError as error:
                raise ConventionError(
                    f"The side chain {drawn[i]!r} can't join the group {list(group)} that the graft selector "
                    f"{selector!r} picks on the backbone {self._backbone!r}: {error}"
                ) from error
            grafted.update(group)

        G.graph[GRAPH_ENDS] = {side: tuple(site for site in ends[side] if site not in grafted) for side in ends}
        return G

    def _group(self, sites: Sequence[Site], markers: Sequence[Marker]) -> tuple[Group, ...]:
        """
        The backbone's free sites grouped by the grafts' selectors, every site covered unless free ones are allowed

        Raises
        ------
        ConventionError
            If a selector picks an incomplete or ambiguous group, or a site gets no selector (and that isn't allowed)
        """
        try:
            groups = group_sites(sites, markers, self._grafts)
        except ConventionError as error:
            raise ConventionError(
                f"Can't group the free connectors of the backbone {self._backbone!r}: {error}"
            ) from error
        self._check_covered(sites, markers, groups)

        return groups

    def _check_covered(self, sites: Sequence[Site], markers: Sequence[Marker], groups: Sequence[Group]) -> None:
        """Require every free backbone connector to be picked by a selector, unless free ones are allowed"""
        if self._allow_free:
            return
        covered = {site for _, group in groups for site in group}
        if uncovered := [(site, marker) for site, marker in zip(sites, markers) if site not in covered]:
            raise ConventionError(
                f"Backbone connector(s) {[site for site, _ in uncovered]} of {self._backbone!r} have marker(s) "
                f"{_shown(marker for _, marker in uncovered)}, which no graft selector picks (grafts: "
                f"{list(self._grafts)}); give them a selector, or pass allow_free_backbone_connectors=True"
            )

    def __repr__(self) -> str:
        return f"GraftGenerator(backbone={self._backbone!r}, grafts={self._grafts!r})"


#region Graft validation
def _check_no_free_component(components: object) -> None:
    """Require no component to be labelled FREE, which graft models draw to leave a group free"""
    if isinstance(components, Mapping) and FREE in components:
        raise ValueError(
            f"{FREE!r} is reserved: graft models draw it to leave a group of backbone connectors free; "
            "give that component another label"
        )


def _check_backbone(backbone: object, components: Mapping[ComponentLabel, TopologyGenerator]) -> None:
    """Require the backbone to be a component"""
    _check_label_types([backbone], "The backbone")
    if backbone not in components:
        raise ValueError(f"The backbone {backbone!r} isn't among the components {list(components)}")


def _check_grafts(grafts: object) -> None:
    """Require a non-empty mapping of connector selectors to growth models or component labels"""
    if not isinstance(grafts, Mapping):
        raise TypeError(
            f"Grafts must be a mapping of connector selector to growth model or component label, "
            f"got {type(grafts).__name__}"
        )
    if not grafts:
        raise ValueError("A graft needs at least one graft selector")
    _check_selectors(grafts)
    if bad := {selector: model for selector, model in grafts.items() if not isinstance(model, (GrowthModel, str))}:
        raise TypeError(
            f"Each graft must be a GrowthModel or a component label (str), got {bad} "
            f"({', '.join(type(model).__name__ for model in bad.values())})"
        )


def _check_side_chains(
    grafts: Mapping[ConnectorSelector, GrowthModel],
    components: Mapping[ComponentLabel, TopologyGenerator],
) -> None:
    """Require every label a graft model can draw to be a component, or FREE"""
    for selector, model in grafts.items():
        if unknown := sorted(model.labels - {FREE} - set(components)):
            raise ValueError(
                f"The graft model for selector {selector!r}, {model!r}, can draw {unknown}, which aren't among the "
                f"components {list(components)} (or {FREE!r})"
            )
