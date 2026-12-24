"""Type aliases shared across the polymers package"""

from collections.abc import Hashable

type UnitLabel = str  # name of a repeat unit, e.g. "sty"
type ComponentLabel = str  # name of a component in a composite, e.g. "PS"
type AxisName = str  # name of an isomerism axis, e.g. "tacticity"; also its keyword in queries
type Marker = int  # the one integer marker of a free Connector (its linker marker), >= 1
type Walk = tuple[int, int]  # (entry index, exit index) into a unit's free Connectors

# Topologies (see topology.py)
type Node = Hashable  # node of a topology graph
type Site = tuple[Node, int]  # (node, index into the free Connectors of that node's template)
type Bond = tuple[Site, Site]  # one bond between two units, upstream site first
