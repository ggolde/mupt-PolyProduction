"""
Statistical models for drawing polymer chains

Modules
-------
markov
    Finite Markov chains over hashable states, sampled from pre-drawn uniforms; shared by every model
sequence
    Models of the order of repeat units along a chain
size
    Distributions of chain sizes (degrees of polymerization)

Subpackages
-----------
isomerism
    Models drawing the isomer of each unit in a chain, and the planning helpers a generator calls
"""

from .markov import (
    START as START,
    MarkovChain as MarkovChain,
    currents as currents,
    stationary_distribution as stationary_distribution,
)
from .sequence import (
    SequenceAlternating as SequenceAlternating,
    SequenceBlock as SequenceBlock,
    SequenceExplicit as SequenceExplicit,
    SequenceHomopolymer as SequenceHomopolymer,
    SequenceMayoLewis as SequenceMayoLewis,
    SequenceModel as SequenceModel,
    SequenceRandom as SequenceRandom,
)
from .size import (
    SizeDistribution as SizeDistribution,
    SizeFlory as SizeFlory,
    SizeMonodisperse as SizeMonodisperse,
    SizeSchulzZimm as SizeSchulzZimm,
    SizeUniform as SizeUniform,
    coerce_size as coerce_size,
)
