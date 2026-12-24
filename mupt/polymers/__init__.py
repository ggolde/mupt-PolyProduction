"""
Generation of polymer systems, built around a lexicon of repeat units and their isomers

Modules
-------
conventions
    What a unit's free Connectors may bond to, and which way a chain runs through the unit
topology
    The topology graphs generators draw and realization builds: their schema, checks, and connector pairing

Subpackages
-----------
isomers
    Chemistry of one repeat unit: keys for its isomers, and the axes its template varies along
lexicon
    Every repeat unit of a system, its isomers, and their templates
models
    Statistical models for drawing chains (Markov chains, isomerism models)
"""
