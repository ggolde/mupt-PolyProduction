"""Tests for planning isomers: which axes each unit varies along, and drawing the isomers of a chain"""

import numpy as np
import pytest

from rdkit import Chem

from mupt.polymers.exceptions import AmbiguousIsomerError, ModelError, UnknownUnitError
from mupt.polymers.isomers import UNSWAPPED, BackboneTacticity, IsomerSpec, MarkerSwap, StereoSense, UnitKey
from mupt.polymers.lexicon import Lexicon, UnitEntry
from mupt.polymers.models.isomerism import (
    Atactic,
    IsomerismModel,
    Isotactic,
    RegioRandom,
    Syndiotactic,
    TacticityConstant,
    axes_by_unit,
    draw_isomers,
)

PLUS, MINUS = StereoSense.PLUS, StereoSense.MINUS
UNITS = {"sty": "[*:1]CC(c1ccccc1)[*:2]", "mma": "[*:1]CC(C)(C(=O)OC)[*:2]", "ethylene": "[*:1]CC[*:2]"}
CHAIN = ["ethylene", "sty", "sty", "mma", "ethylene", "ethylene", "sty", "mma", "mma"]


@pytest.fixture(scope="module")
def entries() -> dict[str, UnitEntry]:
    """Bare entries, embedded once for the module; each lexicon copies them"""
    return {label: UnitEntry.from_smiles(label, smiles) for label, smiles in UNITS.items()}


@pytest.fixture
def lexicon(entries) -> Lexicon:
    return Lexicon.from_units(entries)


def planned(lexicon: Lexicon, models) -> Lexicon:
    """The lexicon with the models' axes added"""
    lexicon.add_axes(axes_by_unit(models, lexicon))
    return lexicon


def tacticity(keys: list[UnitKey]) -> list[StereoSense | None]:
    return [key.isomer.get("tacticity") for key in keys]


class Unswapped(IsomerismModel[str]):
    """A test-only model along a MarkerSwap axis, always drawing UNSWAPPED (the regio models land in R3)"""
    axis_type = MarkerSwap

    def __init__(self, swaps, *, units=None) -> None:
        super().__init__(units)
        self._axis = MarkerSwap(swaps)

    @property
    def axis(self) -> MarkerSwap:
        return self._axis

    @property
    def values(self) -> frozenset[str]:
        return frozenset({UNSWAPPED})

    def _sample(self, labels, gaps, rng) -> list[str]:
        return [UNSWAPPED] * len(labels)

    def __repr__(self) -> str:
        return f"Unswapped({self._axis.swaps[0][0]!r})"


#region axes_by_unit
def test_axes_by_unit_varies_only_tactic_units(lexicon) -> None:
    assert axes_by_unit([Atactic()], lexicon) == {"sty": [BackboneTacticity()], "mma": [BackboneTacticity()]}


def test_axes_by_unit_respects_units(lexicon) -> None:
    assert axes_by_unit([Atactic(units=["sty"])], lexicon) == {"sty": [BackboneTacticity()]}


def test_listed_unit_axis_doesnt_apply_to_raises(lexicon) -> None:
    with pytest.raises(ModelError, match="'ethylene'"):
        axes_by_unit([Atactic(units=["ethylene"])], lexicon)


def test_listed_unknown_unit_raises(lexicon) -> None:
    with pytest.raises(UnknownUnitError, match="'nylon'"):
        axes_by_unit([Atactic(units=["nylon"])], lexicon)


def test_two_models_claiming_one_axis_raise(lexicon) -> None:
    with pytest.raises(ModelError, match="both draw axis 'tacticity' of unit 'sty'"):
        axes_by_unit([Isotactic(units=["sty"]), Atactic()], lexicon)


def test_unequal_axes_of_one_name_claim_the_same_axis(lexicon) -> None:
    # N.B.: different swaps make unequal axes, but a unit still has only one regiochemistry axis
    first, second = Unswapped({"a": (1, 2)}), Unswapped({"b": (1, 2)})
    assert first.axis != second.axis
    with pytest.raises(ModelError, match="both draw axis 'regiochemistry' of unit 'sty'") as error:
        axes_by_unit([first, second], lexicon)
    assert ("Unswapped('a')" in str(error.value)) and ("Unswapped('b')" in str(error.value))


def test_two_regio_models_with_different_swaps_on_one_unit_raise(lexicon) -> None:
    first = RegioRandom({"a": (1, 2)}, {UNSWAPPED: 0.9, "a": 0.1})
    second = RegioRandom({"b": (1, 2)}, {UNSWAPPED: 0.9, "b": 0.1}, units=["sty"])
    with pytest.raises(ModelError, match="both draw axis 'regiochemistry' of unit 'sty'"):
        axes_by_unit([first, second], lexicon)


def test_unequal_axes_of_one_name_on_disjoint_units(lexicon) -> None:
    first, second = Unswapped({"a": (1, 2)}, units=["sty"]), Unswapped({"b": (1, 2)}, units=["mma"])
    axes = axes_by_unit([first, second], lexicon)
    assert axes == {"sty": [first.axis], "mma": [second.axis]}

    lexicon.add_axes(axes)
    assert lexicon.entry("sty").axes["regiochemistry"] != lexicon.entry("mma").axes["regiochemistry"]


def test_models_on_disjoint_units(lexicon) -> None:
    axes = axes_by_unit([Isotactic(units=["sty"]), Syndiotactic(units=["mma"])], lexicon)
    assert axes == {"sty": [BackboneTacticity()], "mma": [BackboneTacticity()]}


def test_model_applying_to_nothing_warns(entries) -> None:
    lexicon = Lexicon.from_units({"ethylene": entries["ethylene"]})
    with pytest.warns(UserWarning, match="applies to no unit"):
        assert axes_by_unit([Atactic()], lexicon) == {}


def test_values_outside_domain_raise(lexicon) -> None:
    class Overreaching(Atactic):
        @property
        def values(self):
            return frozenset({PLUS, MINUS, "sideways"})

    with pytest.raises(ModelError, match="sideways"):
        axes_by_unit([Overreaching()], lexicon)


def test_non_models_raise(lexicon) -> None:
    with pytest.raises(TypeError, match="IsomerismModel"):
        axes_by_unit(["atactic"], lexicon)


#region draw_isomers
def test_units_without_axes_get_the_empty_isomer(lexicon) -> None:
    models = [Atactic()]
    keys = draw_isomers(CHAIN, models, planned(lexicon, models), np.random.default_rng(0))

    assert [key.label for key in keys] == CHAIN
    for key in keys:
        if key.label == "ethylene":
            assert key.isomer == IsomerSpec()
        else:
            assert key.isomer["tacticity"] in (PLUS, MINUS)


def test_keys_resolve_in_the_lexicon(lexicon) -> None:
    models = [Atactic()]
    keys = draw_isomers(CHAIN, models, planned(lexicon, models), np.random.default_rng(0))
    for key in keys:
        assert lexicon[key].metadata == {name: int(value) for name, value in key.isomer.items()}


def test_fixed_seed_gives_the_same_keys(lexicon) -> None:
    models = [Atactic()]
    lexicon = planned(lexicon, models)
    first = draw_isomers(CHAIN * 20, models, lexicon, np.random.default_rng(42))
    second = draw_isomers(CHAIN * 20, models, lexicon, np.random.default_rng(42))
    assert first == second


def test_isotactic_chain_has_one_sense(lexicon) -> None:
    models = [Isotactic(across_gaps="carry")]  # carry: one stereo run across the ethylene gaps
    lexicon = planned(lexicon, models)
    for seed in range(20):
        keys = draw_isomers(CHAIN, models, lexicon, np.random.default_rng(seed))
        assert len({sense for sense in tacticity(keys) if sense is not None}) == 1


def test_models_draw_only_their_units(lexicon) -> None:
    models = [TacticityConstant(PLUS, units=["sty"]), TacticityConstant(MINUS, units=["mma"])]
    keys = draw_isomers(CHAIN, models, planned(lexicon, models), np.random.default_rng(0))
    expected = {"sty": PLUS, "mma": MINUS, "ethylene": None}
    assert tacticity(keys) == [expected[label] for label in CHAIN]


def test_models_see_their_gaps(lexicon) -> None:
    # under reset, sty runs separated by other units restart; within a run they hold
    models = [Isotactic(units=["sty"]), Atactic(units=["mma"])]
    lexicon = planned(lexicon, models)
    chain = ["sty", "sty", "ethylene", "sty", "sty"]
    starts_differ = []
    for seed in range(400):
        senses = tacticity(draw_isomers(chain, models, lexicon, np.random.default_rng(seed)))
        assert senses[0] == senses[1] and senses[3] == senses[4]
        starts_differ.append(senses[0] != senses[3])
    assert 0.35 < sum(starts_differ) / len(starts_differ) < 0.65


def test_repeated_keys_are_the_same_objects(lexicon) -> None:
    models = [Atactic()]
    keys = draw_isomers(CHAIN * 10, models, planned(lexicon, models), np.random.default_rng(1))
    by_value: dict[UnitKey, UnitKey] = {}
    for key in keys:
        assert by_value.setdefault(key, key) is key
    assert len(by_value) <= 5  # ethylene, and two isomers each of sty and mma


def test_empty_chain(lexicon) -> None:
    assert draw_isomers([], [Atactic()], planned(lexicon, [Atactic()]), np.random.default_rng(0)) == []


def test_unknown_label_raises(lexicon) -> None:
    with pytest.raises(UnknownUnitError):
        draw_isomers(["nylon"], [], lexicon, np.random.default_rng(0))


def test_axis_without_a_model_raises(lexicon) -> None:
    lexicon = planned(lexicon, [Atactic()])
    with pytest.raises(AmbiguousIsomerError, match="tacticity"):
        draw_isomers(["sty"], [], lexicon, np.random.default_rng(0))


def test_two_models_drawing_one_axis_raise(lexicon) -> None:
    # axes added by hand, so axes_by_unit's check never ran
    lexicon.add_axes({"sty": [BackboneTacticity()]})
    with pytest.raises(ModelError, match="more than one model"):
        draw_isomers(["sty"], [Atactic(), Isotactic()], lexicon, np.random.default_rng(0))


def test_rng_must_be_a_generator(lexicon) -> None:
    with pytest.raises(TypeError, match="Generator"):
        draw_isomers(["ethylene"], [], lexicon, 42)


#region Regiochemistry and tacticity together
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
FLIP = {"swapped": (1, 2)}
REGIO_CHAIN = ["sty", "mma", "ethylene", "sty", "sty", "ethylene", "mma", "ttsbi", "sty", "mma"] * 5


def regio(**kwargs) -> RegioRandom:
    return RegioRandom(FLIP, {UNSWAPPED: 0.9, "swapped": 0.1}, **kwargs)


@pytest.fixture(scope="module")
def regio_entries(entries) -> dict[str, UnitEntry]:
    """The module's entries plus TTSBI, embedded once"""
    return {**entries, "ttsbi": UnitEntry.from_smiles("ttsbi", TTSBI)}


@pytest.fixture
def regio_lexicon(regio_entries) -> Lexicon:
    return Lexicon.from_units(regio_entries)


def plain(key: UnitKey) -> dict[str, object]:
    """A key's isomer as template metadata stores it"""
    return {name: int(value) if isinstance(value, StereoSense) else value for name, value in key.isomer.items()}


def structure(mol: Chem.Mol) -> str:
    """Canonical isomeric SMILES without map numbers or hydrogens"""
    mol = Chem.RemoveHs(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def test_regio_and_tacticity_axes(regio_lexicon) -> None:
    models = [regio(units=["sty", "mma"]), Atactic()]
    swap = MarkerSwap(FLIP)
    assert axes_by_unit(models, regio_lexicon) == {
        "sty": [swap, BackboneTacticity()],
        "mma": [swap, BackboneTacticity()],
        "ttsbi": [BackboneTacticity()],
    }


def test_regio_without_units_applies_to_ethylene(regio_lexicon) -> None:
    # N.B.: no inference (decision 2): ethylene gets two templates of one molecule, which is why units= matters
    axes = axes_by_unit([regio()], regio_lexicon)
    assert set(axes) == {"sty", "mma", "ethylene", "ttsbi"}

    regio_lexicon.add_axes(axes)
    ethylene = regio_lexicon.entry("ethylene")
    unswapped, swapped = (ethylene.template(regiochemistry=variant) for variant in (UNSWAPPED, "swapped"))
    assert unswapped is not swapped
    assert structure(ethylene.view_of(unswapped)) == structure(ethylene.view_of(swapped))


def test_regio_swap_that_doesnt_fit_a_listed_unit_raises(regio_lexicon) -> None:
    ladder = RegioRandom({"swapped": {(1, 2), (3, 4)}}, {UNSWAPPED: 1}, units=["sty"])
    with pytest.raises(ModelError, match="'regiochemistry' doesn't apply"):
        axes_by_unit([ladder], regio_lexicon)


def test_regio_and_tacticity_repr(regio_lexicon) -> None:
    lexicon = planned(regio_lexicon, [regio(units=["sty", "mma"]), Atactic()])
    assert "sty: 4 isomers [regiochemistry, tacticity]" in repr(lexicon)
    assert "ethylene: 1 isomer," in repr(lexicon)


def test_regio_and_tacticity_keys(regio_lexicon) -> None:
    models = [regio(units=["sty", "mma"]), Atactic()]
    lexicon = planned(regio_lexicon, models)
    keys = draw_isomers(REGIO_CHAIN, models, lexicon, np.random.default_rng(3))

    assert [key.label for key in keys] == REGIO_CHAIN
    for key in keys:
        names = {"sty": {"regiochemistry", "tacticity"}, "mma": {"regiochemistry", "tacticity"}, "ttsbi": {"tacticity"}}
        assert set(key.isomer) == names.get(key.label, set())
    assert {key.isomer["regiochemistry"] for key in keys if "regiochemistry" in key.isomer} == {UNSWAPPED, "swapped"}

    by_value: dict[UnitKey, UnitKey] = {}
    for key in keys:
        assert by_value.setdefault(key, key) is key
    assert keys == draw_isomers(REGIO_CHAIN, models, lexicon, np.random.default_rng(3))


def test_regio_and_tacticity_keys_resolve(regio_lexicon) -> None:
    models = [regio(units=["sty", "mma"]), Atactic(units=["sty", "mma"])]
    lexicon = planned(regio_lexicon, models)
    chain = [label for label in REGIO_CHAIN if label != "ttsbi"]
    for key in set(draw_isomers(chain, models, lexicon, np.random.default_rng(3))):
        assert lexicon[key].metadata == plain(key)


def test_regio_and_tacticity_get_template(regio_lexicon) -> None:
    lexicon = planned(regio_lexicon, [regio(units=["sty", "mma"]), Atactic(units=["sty", "mma"])])
    template = lexicon.get_template(unit="sty", regiochemistry="swapped", tacticity="+")
    assert template.metadata == {"regiochemistry": "swapped", "tacticity": 1}


def test_regio_models_with_different_swaps_on_disjoint_units(regio_lexicon) -> None:
    flip = RegioRandom({"flip": (1, 2)}, {UNSWAPPED: 0.9, "flip": 0.1}, units=["sty"])
    ladder = RegioRandom({"ladder": {(1, 2), (3, 4)}}, {UNSWAPPED: 0.9, "ladder": 0.1}, units=["ttsbi"])
    lexicon = planned(regio_lexicon, [flip, ladder])

    assert lexicon.entry("sty").axes["regiochemistry"] == flip.axis
    assert lexicon.entry("ttsbi").axes["regiochemistry"] == ladder.axis
    assert flip.axis != ladder.axis

    # a lexicon-wide query for a variant only one unit's axis defines matches that unit, and nothing else
    assert {key.label for key in lexicon.get_keys(regiochemistry="flip")} == {"sty"}
    assert {key.label for key in lexicon.get_keys(regiochemistry="ladder")} == {"ttsbi"}
    assert {key.label for key in lexicon.get_keys(regiochemistry=UNSWAPPED)} == {"sty", "ttsbi"}

    keys = draw_isomers(["sty", "ttsbi", "ethylene", "sty"], [flip, ladder], lexicon, np.random.default_rng(0))
    assert all(key.isomer["regiochemistry"] in (UNSWAPPED, "flip") for key in keys if key.label == "sty")
    assert all(key.isomer["regiochemistry"] in (UNSWAPPED, "ladder") for key in keys if key.label == "ttsbi")
