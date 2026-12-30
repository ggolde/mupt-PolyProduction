"""
Topology generators: recipes that draw topology graphs for one kind of polymer, and realize them as universes

Modules
-------
base
    The generator hierarchy: TopologyGenerator (the interface: batches of graphs, and realization), SimpleGenerator
    (built from one lexicon) and CompositeGenerator (built from other generators)
unit
    UnitGenerator, a single unit as a generator (e.g. a star's core)
chain
    ChainGenerator, unbranched chains: linear and ladder polymers, and chains whose junction widths vary
series
    SeriesGenerator, components joined end to end, in order (e.g. block copolymers)
graft
    GraftGenerator, side chains grafted onto a backbone's free connectors by growth model (combs, bottlebrushes,
    graft copolymers, and stars, whose backbone is a single unit); FREE leaves a group free
branched
    BranchedGenerator, randomly branched molecules: branch points joined by strands, wired by uniform random
    attachment; ROOT is the root branch point's parent label
tree
    TreeGenerator, trees grown from a core one generation at a time by a growth model: dendrimers, dendrons and
    hyperbranched polymers
"""

from .base import (
    CompositeGenerator as CompositeGenerator,
    SimpleGenerator as SimpleGenerator,
    TopologyGenerator as TopologyGenerator,
)
from .unit import UnitGenerator as UnitGenerator
from .chain import ChainGenerator as ChainGenerator
from .series import SeriesGenerator as SeriesGenerator
from .graft import FREE as FREE, GraftGenerator as GraftGenerator
from .branched import ROOT as ROOT, BranchedGenerator as BranchedGenerator
from .tree import TreeGenerator as TreeGenerator
