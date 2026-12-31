"""The public API: every subpackage's names, and the main names of the modules, are re-exported from mupt.polymers"""

import types

import pytest

import mupt.polymers
from mupt.polymers import conventions, exceptions, generators, isomers, lexicon, models, realize, topology, visualize
from mupt.polymers.models import isomerism


def _public_names(module) -> set[str]:
    """A module's public names, leaving out submodules"""
    return {
        name for name, value in vars(module).items()
        if not name.startswith("_") and not isinstance(value, types.ModuleType)
    }


@pytest.mark.parametrize("subpackage", [generators, isomers, lexicon, models, isomerism, exceptions])
def test_every_subpackage_name_is_reexported(subpackage) -> None:
    for name in _public_names(subpackage):
        assert getattr(mupt.polymers, name) is getattr(subpackage, name), name


def test_models_reexports_every_isomerism_name() -> None:
    for name in _public_names(isomerism):
        assert getattr(models, name) is getattr(isomerism, name), name


@pytest.mark.parametrize(("module", "names"), [
    (realize, ["realize_topology", "realize_universe", "combine_universes"]),
    (topology, ["NODE_UNIT", "NODE_COMPONENT_IDS", "EDGE_BONDS", "GRAPH_ENDS", "pair_connectors", "free_sites",
                "validate_topology", "bondable", "group_sites"]),
    (conventions, ["ConnectorConventions", "DEFAULT_CONNECTOR_CONVENTIONS", "PairedMarkers", "MarkerPairs",
                   "OddToEven", "EntryExit", "CompatibilityRule", "TraversalRule", "free_connectors",
                   "WILDCARD", "is_wildcard", "connector_marker"]),
    (visualize, ["draw_topology"]),
])
def test_the_main_module_names_are_reexported(module, names) -> None:
    for name in names:
        assert getattr(mupt.polymers, name) is getattr(module, name), name


def test_the_main_entry_points_are_top_level() -> None:
    from mupt.polymers import (  # noqa: F401
        Atactic,
        SeriesGenerator,
        ChainGenerator,
        EntryExit,
        Lexicon,
        RegioRandom,
        SeriesGenerator,
        SizePoisson,
        SizeSchulzZimm,
        FREE,
        ROOT,
        BranchedGenerator,
        GraftGenerator,
        GrowthRandom,
        TreeGenerator,
        realize_universe,
    )


def test_renamed_generators_have_no_aliases() -> None:
    assert not hasattr(mupt.polymers, "BlockCopolymerGenerator")
    assert not hasattr(generators, "BlockCopolymerGenerator")


def test_the_star_generator_is_gone() -> None:
    # N.B.: a star is a GraftGenerator whose backbone is a single unit
    assert not hasattr(mupt.polymers, "StarPolymerGenerator")
    assert not hasattr(generators, "StarPolymerGenerator")
