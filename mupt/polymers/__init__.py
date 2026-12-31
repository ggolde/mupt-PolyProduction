"""
Generation of polymer systems, built around a lexicon of repeat units and their isomers

Modules
-------
conventions
    What a unit's free Connectors may bond to, and which way a chain runs through the unit
topology
    The topology graphs generators draw and realization builds: their schema, checks, and connector pairing
realize
    Turning topology graphs into Primitive hierarchies: chains, universes, and combining universes
visualize
    Quick plots of topology graphs (matplotlib is imported only when drawing)
library
    Common repeat units, cores, branch units and end groups as SMILES dicts, for demos (e.g. library.UNITS["styrene"])

Subpackages
-----------
generators
    Topology generators: recipes that draw topology graphs for one kind of polymer, and realize them
isomers
    Chemistry of one repeat unit: keys for its isomers, and the axes its template varies along
lexicon
    Every repeat unit of a system, its isomers, and their templates
models
    Statistical models for drawing chains and trees (sizes, sequences, growth, Markov chains, isomerism models)

Every public name of the subpackages (models.isomerism included) is also re-exported here, with the main names of the
modules (library's dictionaries excepted: import them from mupt.polymers.library), e.g.
`from mupt.polymers import ChainGenerator, Atactic, SizeSchulzZimm, realize_universe`
"""

from .exceptions import (
    AmbiguousIsomerError as AmbiguousIsomerError,
    ConnectorError as ConnectorError,
    ConventionError as ConventionError,
    IsomerValueError as IsomerValueError,
    LexiconError as LexiconError,
    ModelError as ModelError,
    NoMatchingIsomerError as NoMatchingIsomerError,
    TopologyError as TopologyError,
    UnknownAxisError as UnknownAxisError,
    UnknownComponentError as UnknownComponentError,
    UnknownUnitError as UnknownUnitError,
)

# connector conventions
from .conventions import (
    DEFAULT_CONNECTOR_CONVENTIONS as DEFAULT_CONNECTOR_CONVENTIONS,
    WILDCARD as WILDCARD,
    CompatibilityRule as CompatibilityRule,
    ConnectorConventions as ConnectorConventions,
    EntryExit as EntryExit,
    MarkerPairs as MarkerPairs,
    OddToEven as OddToEven,
    PairedMarkers as PairedMarkers,
    TraversalRule as TraversalRule,
    connector_marker as connector_marker,
    free_connectors as free_connectors,
    is_wildcard as is_wildcard,
)

# units, isomers and lexicons
from .isomers import (
    UNSWAPPED as UNSWAPPED,
    BackboneTacticity as BackboneTacticity,
    IsomerismAxis as IsomerismAxis,
    IsomerSpec as IsomerSpec,
    MarkerSwap as MarkerSwap,
    StereoSense as StereoSense,
    UnitKey as UnitKey,
)
from .lexicon import (
    Lexicon as Lexicon,
    UnitEntry as UnitEntry,
    isomer_field as isomer_field,
)

# statistical models
from .models import (
    START as START,
    GrowthFixed as GrowthFixed,
    GrowthMarkov as GrowthMarkov,
    GrowthModel as GrowthModel,
    GrowthRandom as GrowthRandom,
    MarkovChain as MarkovChain,
    SequenceAlternating as SequenceAlternating,
    SequenceBlock as SequenceBlock,
    SequenceExplicit as SequenceExplicit,
    SequenceHomopolymer as SequenceHomopolymer,
    SequenceMayoLewis as SequenceMayoLewis,
    SequenceModel as SequenceModel,
    SequenceRandom as SequenceRandom,
    SizeDistribution as SizeDistribution,
    SizeFlory as SizeFlory,
    SizeMonodisperse as SizeMonodisperse,
    SizePoisson as SizePoisson,
    SizeSchulzZimm as SizeSchulzZimm,
    SizeUniform as SizeUniform,
    coerce_growth as coerce_growth,
    coerce_size as coerce_size,
    currents as currents,
    stationary_distribution as stationary_distribution,
)
from .models import (  # isomerism models, re-exported by models
    AcrossGaps as AcrossGaps,
    Atactic as Atactic,
    IsomerismModel as IsomerismModel,
    Isotactic as Isotactic,
    RegioMarkov as RegioMarkov,
    RegioModel as RegioModel,
    RegioRandom as RegioRandom,
    SyndiospecificSite as SyndiospecificSite,
    Syndiotactic as Syndiotactic,
    TacticityBernoullian as TacticityBernoullian,
    TacticityConstant as TacticityConstant,
    TacticityEnantiomorphicSite as TacticityEnantiomorphicSite,
    TacticityMarkov as TacticityMarkov,
    TacticityModel as TacticityModel,
    axes_by_unit as axes_by_unit,
    configs_to_diads as configs_to_diads,
    draw_isomers as draw_isomers,
    gaps_between as gaps_between,
    meso_fraction as meso_fraction,
    restarts_after_gaps as restarts_after_gaps,
)

# topologies, realization and drawing
from .topology import (
    EDGE_BONDS as EDGE_BONDS,
    GRAPH_ENDS as GRAPH_ENDS,
    NODE_COMPONENT_IDS as NODE_COMPONENT_IDS,
    NODE_UNIT as NODE_UNIT,
    bondable as bondable,
    free_sites as free_sites,
    group_sites as group_sites,
    pair_connectors as pair_connectors,
    validate_topology as validate_topology,
)
from .realize import (
    combine_universes as combine_universes,
    realize_topology as realize_topology,
    realize_universe as realize_universe,
)
from .visualize import draw_topology as draw_topology

# generators
from .generators import (
    FREE as FREE,
    ROOT as ROOT,
    BranchedGenerator as BranchedGenerator,
    ChainGenerator as ChainGenerator,
    CompositeGenerator as CompositeGenerator,
    GraftGenerator as GraftGenerator,
    SeriesGenerator as SeriesGenerator,
    SimpleGenerator as SimpleGenerator,
    TopologyGenerator as TopologyGenerator,
    TreeGenerator as TreeGenerator,
    UnitGenerator as UnitGenerator,
)
