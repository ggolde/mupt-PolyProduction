"""Type aliases shared across the polymers package"""

type UnitLabel = str  # name of a repeat unit, e.g. "sty"
type ComponentLabel = str  # name of a component in a composite, e.g. "PS"
type AxisName = str  # name of an isomerism axis, e.g. "tacticity"; also its keyword in queries
type Marker = int  # the one integer marker of a free Connector (its linker marker), >= 1
type Walk = tuple[int, int]  # (entry index, exit index) into a unit's free Connectors
