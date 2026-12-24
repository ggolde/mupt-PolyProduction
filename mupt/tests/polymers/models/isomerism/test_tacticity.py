"""Tests for the tacticity models (ported from the old models' tests) and the isomerism model interface"""

import numpy as np
import pytest

from mupt.polymers.exceptions import IsomerValueError
from mupt.polymers.isomers import BackboneTacticity, StereoSense
from mupt.polymers.lexicon import UnitEntry
from mupt.polymers.models.isomerism import (
    Atactic,
    IsomerismModel,
    Isotactic,
    Syndiotactic,
    SyndiospecificSite,
    TacticityBernoullian,
    TacticityConstant,
    TacticityEnantiomorphicSite,
    TacticityMarkov,
    configs_to_diads,
    gaps_between,
    meso_fraction,
    restarts_after_gaps,
)

PLUS, MINUS = StereoSense.PLUS, StereoSense.MINUS


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


def draw(model: IsomerismModel, gaps: int | list[int], rng: np.random.Generator) -> list[StereoSense]:
    """Sample a model for styrene units; an int n means n adjacent units"""
    gaps = [0] * gaps if isinstance(gaps, int) else gaps
    return model.sample(["sty"] * len(gaps), gaps, rng)


#region Interface
ALL_MODELS = [
    TacticityBernoullian(0.7),
    TacticityMarkov(0.8, 0.3),
    TacticityEnantiomorphicSite(0.6),
    TacticityEnantiomorphicSite(0.6, p_flip=0.4),
    SyndiospecificSite(0.9, p_skip=0.1, site_handedness="+"),
    TacticityConstant(),
    TacticityConstant(MINUS),
    Isotactic(),
    Syndiotactic("carry"),
    Atactic(),
]


@pytest.mark.parametrize("model", ALL_MODELS)
def test_models_emit_stereo_senses(model, rng) -> None:
    senses = draw(model, [0, 0, 3, 0, 1, 0], rng)
    assert len(senses) == 6
    assert all(type(sense) is StereoSense for sense in senses)
    assert set(senses) <= model.values


@pytest.mark.parametrize("model", ALL_MODELS)
def test_models_draw_along_backbone_tacticity(model) -> None:
    assert model.axis == BackboneTacticity()
    assert model.axis_type is BackboneTacticity


@pytest.mark.parametrize("model", ALL_MODELS)
def test_one_draw_count_whatever_the_gaps(model) -> None:
    gapped, adjacent = np.random.default_rng(2), np.random.default_rng(2)
    draw(model, [0, 3, 0, 1, 0], gapped)
    draw(model, 5, adjacent)
    assert gapped.bit_generator.state == adjacent.bit_generator.state


@pytest.mark.parametrize("model", ALL_MODELS)
def test_labels_dont_change_draws(model) -> None:
    as_sty = model.sample(["sty"] * 4, [0, 1, 0, 0], np.random.default_rng(7))
    as_mma = model.sample(["mma", "sty", "mma", "sty"], [0, 1, 0, 0], np.random.default_rng(7))
    assert as_sty == as_mma


@pytest.mark.parametrize(
    "model, draws_per_unit",
    [
        (TacticityBernoullian(0.7), 1),
        (TacticityMarkov(0.8, 0.3), 1),
        (TacticityConstant(), 1),
        (TacticityEnantiomorphicSite(0.9), 2),  # the site's state, then the face
        (SyndiospecificSite(0.9, p_skip=0.1, site_handedness=PLUS), 2),
    ],
)
def test_draw_counts(model, draws_per_unit) -> None:
    for gaps in ([0, 0, 0, 0], [0, 4, 1, 7], [5, 4, 1, 7]):
        used, reference = np.random.default_rng(3), np.random.default_rng(3)
        draw(model, gaps, used)
        reference.random(draws_per_unit * len(gaps))
        assert used.bit_generator.state == reference.bit_generator.state


def test_sample_checks_labels_and_gaps(rng) -> None:
    with pytest.raises(ValueError, match="one gap per label"):
        Atactic().sample(["sty", "sty"], [0], rng)
    with pytest.raises(ValueError, match="non-negative"):
        Atactic().sample(["sty", "sty"], [0, -1], rng)


def test_handles_empty(rng) -> None:
    assert draw(Atactic(), 0, rng) == []
    assert draw(TacticityEnantiomorphicSite(0.9), 0, rng) == []


def test_units(rng) -> None:
    assert Atactic().units is None
    assert Atactic(units=["sty", "mma"]).units == frozenset({"sty", "mma"})
    with pytest.raises(TypeError, match="collection"):
        Atactic(units="sty")
    with pytest.raises(TypeError, match="str"):
        Atactic(units=[1])


def test_applies_to() -> None:
    sty = UnitEntry.from_smiles("sty", "[*:1]CC(c1ccccc1)[*:2]")
    eth = UnitEntry.from_smiles("eth", "[*:1]CC[*:2]")
    assert Atactic().applies_to(sty)
    assert not Atactic().applies_to(eth)  # no backbone stereocenter
    assert not Atactic(units=["mma"]).applies_to(sty)


def test_values() -> None:
    assert Atactic().values == frozenset({PLUS, MINUS})
    assert TacticityConstant("+").values == frozenset({PLUS})
    assert TacticityEnantiomorphicSite(1.0, site_handedness=-1).values == frozenset({MINUS})
    assert TacticityEnantiomorphicSite(0.9, site_handedness=-1).values == frozenset({PLUS, MINUS})


def test_reprs() -> None:
    assert repr(Atactic(units=["sty"])) == "Atactic(units=['sty'])"
    assert repr(Isotactic("carry")) == "Isotactic(across_gaps='carry')"
    assert repr(SyndiospecificSite(0.9, 0.1, "+")) == (
        "SyndiospecificSite(sigma=0.9, p_skip=0.1, site_handedness=StereoSense.PLUS)"
    )
    assert repr(TacticityConstant()) == "TacticityConstant(sense=None)"


#region Chain-end control
@pytest.mark.parametrize("model,expected", [(Isotactic(), 1.0), (Syndiotactic(), 0.0)])
def test_tacticity_presets(model, expected, rng) -> None:
    assert meso_fraction(draw(model, 50, rng)) == expected


@pytest.mark.parametrize("p_m", [0.2, 0.5, 0.8])
def test_bernoullian_meso_fraction(p_m, rng) -> None:
    assert meso_fraction(draw(TacticityBernoullian(p_m), 20_000, rng)) == pytest.approx(p_m, abs=0.02)


def test_first_order_markov_conditional_diads(rng) -> None:
    diads = configs_to_diads(draw(TacticityMarkov(0.9, 0.3), 50_000, rng))
    after_m = [b for a, b in zip(diads[:-1], diads[1:]) if a == "m"]
    after_r = [b for a, b in zip(diads[:-1], diads[1:]) if a == "r"]
    assert after_m.count("m") / len(after_m) == pytest.approx(0.9, abs=0.02)
    assert after_r.count("m") / len(after_r) == pytest.approx(0.3, abs=0.02)


def test_markov_first_diad_is_stationary(rng) -> None:
    model = TacticityMarkov(0.9, 0.3)
    firsts = [configs_to_diads(draw(model, 2, rng))[0] for _ in range(20_000)]
    assert firsts.count("m") / len(firsts) == pytest.approx(model.stationary_meso_probability, abs=0.015)


def test_reset_makes_each_run_its_own_stereo_block(rng) -> None:
    # two runs of three adjacent units, separated by a gap
    gaps = [0, 0, 0, 4, 0, 0]
    for _ in range(20):
        senses = draw(Isotactic(), gaps, rng)
        assert senses[0] == senses[1] == senses[2]
        assert senses[3] == senses[4] == senses[5]


@pytest.mark.parametrize("model", [Isotactic(), Syndiotactic(), TacticityMarkov(1.0, 1.0)])
def test_reset_decorrelates_isolated_units(model, rng) -> None:
    # every tactic unit isolated: chain-end control has nothing to act on
    gaps = [0] + [1] * 20_000
    senses = draw(model, gaps, rng)
    assert meso_fraction(senses, gaps, include_gapped=True) == pytest.approx(0.5, abs=0.02)


def test_carry_treats_gapped_units_as_adjacent(rng) -> None:
    gaps = [0] + [2] * 50
    assert len(set(draw(Isotactic(across_gaps="carry"), gaps, rng))) == 1

    alternating = draw(Syndiotactic(across_gaps="carry"), gaps, rng)
    assert all(a != b for a, b in zip(alternating, alternating[1:]))


def test_isotactic_runs_may_invert_across_gaps(rng) -> None:
    # the documented contrast with TacticityConstant: under Isotactic() (reset), each run is isotactic, but the
    # runs on either side of a gap differ in about half of chains
    gaps = [0, 0, 0, 2, 0, 0]
    flipped = [senses[0] != senses[3] for senses in (draw(Isotactic(), gaps, rng) for _ in range(2_000))]
    assert sum(flipped) / len(flipped) == pytest.approx(0.5, abs=0.05)


def test_across_gaps_is_validated() -> None:
    with pytest.raises(ValueError, match="across_gaps"):
        TacticityBernoullian(0.5, across_gaps="sometimes")
    with pytest.raises(ValueError, match="across_gaps"):
        TacticityMarkov(0.5, 0.5, across_gaps="sometimes")


@pytest.mark.parametrize("make", [lambda: TacticityBernoullian(1.5), lambda: TacticityMarkov(0.5, -0.1)])
def test_probabilities_are_validated(make) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        make()


#region Site control
def test_enantiomorphic_site_meso_fraction(rng) -> None:
    sigma = 0.8
    senses = draw(TacticityEnantiomorphicSite(sigma), 20_000, rng)
    assert meso_fraction(senses) == pytest.approx(sigma**2 + (1 - sigma) ** 2, abs=0.02)


def test_enantiomorphic_site_ignores_gaps() -> None:
    model = TacticityEnantiomorphicSite(0.9)
    assert draw(model, [0, 5, 0, 2], np.random.default_rng(3)) == draw(model, 4, np.random.default_rng(3))


def test_racemic_sites_split_chains_between_handednesses(rng) -> None:
    # a perfectly selective site: every sense in a chain is the site's handedness
    firsts = [draw(TacticityEnantiomorphicSite(1.0), 5, rng)[0] for _ in range(4_000)]
    assert firsts.count(PLUS) / len(firsts) == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("handedness", [PLUS, MINUS, 1, "-"])
def test_enantiopure_sites_fix_the_handedness(handedness, rng) -> None:
    expected = BackboneTacticity().coerce(handedness)
    assert draw(TacticityEnantiomorphicSite(1.0, site_handedness=handedness), 20, rng) == [expected] * 20


def test_fixed_handedness_site_faces(rng) -> None:
    # site_handedness=PLUS with no flips: the site walk is fixed, and each sense is PLUS when its face uniform is
    # below sigma; the face uniforms are the second block of n
    for seed in range(10):
        reference = np.random.default_rng(seed)
        reference.random(25)  # the site's states
        expected = [PLUS if uniform < 0.8 else MINUS for uniform in reference.random(25)]
        assert draw(TacticityEnantiomorphicSite(0.8, site_handedness=PLUS), 25, np.random.default_rng(seed)) == expected


@pytest.mark.parametrize(
    "kwargs",
    [dict(sigma=0.3), dict(sigma=1.2), dict(sigma=0.9, p_flip=1.5), dict(sigma=0.9, site_handedness=0)],
)
def test_site_model_validates_its_arguments(kwargs) -> None:
    with pytest.raises(ValueError):
        TacticityEnantiomorphicSite(**kwargs)


def test_perfect_syndioselective_site_alternates(rng) -> None:
    assert configs_to_diads(draw(SyndiospecificSite(), 50, rng)) == ["r"] * 49


def test_syndioselective_meso_fraction(rng) -> None:
    sigma = 0.8
    senses = draw(SyndiospecificSite(sigma), 20_000, rng)
    assert meso_fraction(senses) == pytest.approx(2 * sigma * (1 - sigma), abs=0.02)


def m_runs(senses) -> list[int]:
    """Lengths of the runs of consecutive meso diads in a chain"""
    runs, length = [], 0
    for diad in configs_to_diads(senses) + ["r"]:
        if diad == "m":
            length += 1
        elif length:
            runs.append(length)
            length = 0
    return runs


def test_facial_errors_give_meso_pairs(rng) -> None:
    # an isolated wrong face at a syndioselective site: ...rr mm rr... (rmmr pentads)
    runs = [run for _ in range(200) for run in m_runs(draw(SyndiospecificSite(0.97), 100, rng))]
    assert runs.count(2) / len(runs) > 0.9


def test_skips_give_isolated_meso_diads(rng) -> None:
    # a back-skip at a perfectly selective site: ...rr m rr... (rmrr pentads)
    runs = [run for _ in range(200) for run in m_runs(draw(SyndiospecificSite(1.0, p_skip=0.03), 100, rng))]
    assert runs.count(1) / len(runs) > 0.9


@pytest.mark.parametrize("gap", [0, 1, 3])
def test_site_switches_once_per_insertion_across_gaps(gap, rng) -> None:
    # with sigma = 1 each sense is the site state, so a changed sense means a net switch
    model = TacticityEnantiomorphicSite(1.0, p_flip=0.3)
    changed = [a != b for a, b in (draw(model, [0, gap], rng) for _ in range(20_000))]
    assert sum(changed) / len(changed) == pytest.approx(model.net_flip_probability(gap + 1), abs=0.015)


@pytest.mark.parametrize("lead, expected", [(0, [PLUS, MINUS]), (1, [MINUS, PLUS]), (2, [PLUS, MINUS])])
def test_site_switches_before_the_first_tactic_unit(lead, expected, rng) -> None:
    # a perfect syndioselective site of fixed handedness: each leading comonomer insertion switches it
    assert draw(SyndiospecificSite(1.0, site_handedness=PLUS), [lead, 0], rng) == expected


@pytest.mark.parametrize("lead", [0, 1, 3])
def test_site_flips_before_the_first_tactic_unit(lead, rng) -> None:
    # sigma = 1 and fixed handedness: the first sense differs from it after a net switch over the leading insertions
    model = TacticityEnantiomorphicSite(1.0, p_flip=0.3, site_handedness=PLUS)
    flipped = [draw(model, [lead], rng)[0] == MINUS for _ in range(10_000)]
    assert sum(flipped) / len(flipped) == pytest.approx(model.net_flip_probability(lead), abs=0.02)


def test_syndiospecific_site_validates_p_skip() -> None:
    with pytest.raises(ValueError, match="p_skip"):
        SyndiospecificSite(p_skip=2.0)


#region Constant
def test_constant_holds_one_sense_across_gaps(rng) -> None:
    gaps = [0, 3, 0, 1, 5, 0]
    chains = [draw(TacticityConstant(), gaps, rng) for _ in range(200)]

    assert all(len(set(senses)) == 1 for senses in chains)  # one sense per chain
    assert {senses[0] for senses in chains} == {PLUS, MINUS}  # chosen at random between chains


@pytest.mark.parametrize("sense", [PLUS, MINUS])
def test_constant_with_a_fixed_sense(sense, rng) -> None:
    assert draw(TacticityConstant(sense), [0, 2, 0, 7], rng) == [sense] * 4


def test_constant_rejects_other_senses() -> None:
    with pytest.raises(IsomerValueError):
        TacticityConstant(0)


#region Gaps and diads
def test_gaps_between() -> None:
    # E S E E S S  ->  styrenes preceded by 1, 2, and 0 ethylenes
    assert gaps_between([False, True, False, False, True, True]) == [1, 2, 0]
    assert gaps_between([True, True, True]) == [0, 0, 0]
    assert gaps_between([False, False]) == []


def test_restarts_after_gaps() -> None:
    assert restarts_after_gaps([2, 0, 3, 0], "reset") == [True, False, True, False]
    assert restarts_after_gaps([2, 0, 3, 0], "carry") == [False] * 4
    assert restarts_after_gaps([], "reset") == []
    with pytest.raises(ValueError, match="across_gaps"):
        restarts_after_gaps([0], "keep")


def test_diads_count_only_adjacent_pairs_by_default() -> None:
    senses = [PLUS, PLUS, MINUS, MINUS]
    gaps = [0, 0, 3, 0]  # the second and third units are separated by a gap

    assert configs_to_diads(senses) == ["m", "r", "m"]  # no gaps: all adjacent
    assert configs_to_diads(senses, gaps) == ["m", "m"]  # the gapped pair is skipped
    assert configs_to_diads(senses, gaps, include_gapped=True) == ["m", "r", "m"]
    assert meso_fraction(senses, gaps) == 1.0


def test_diads_need_one_gap_per_sense() -> None:
    with pytest.raises(ValueError):
        configs_to_diads([PLUS, PLUS, PLUS], [0, 0])


def test_meso_fraction_without_diads_is_nan() -> None:
    assert np.isnan(meso_fraction([PLUS, MINUS], [0, 2]))
