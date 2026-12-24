"""
Tacticity: statistical models of relative backbone configuration

Each tactic unit gets a StereoSense (PLUS or MINUS) along the BackboneTacticity axis. Two ADJACENT tactic units form
a diad: meso ('m') if their senses match, racemo ('r') otherwise. Senses mean the same thing for every unit (see
isomers.axes.stereo), so equal senses are "same side" even between different monomers.

In copolymers, tactic units can be separated by non-tactic ones (e.g. ethylene units in an ethylene-styrene
copolymer). Models are told the size of each such gap (see gaps_between); what a gap does depends on the mechanism:
    - isoselective site control: nothing; the catalyst sets every sense independently
    - syndioselective site control: the site switches between its two coordination positions at EVERY insertion,
      non-tactic ones included, so a gap of g units means g + 1 chances for the site to have switched
    - chain-end control: after a non-tactic unit, the chain end has no stereocenter to steer the next one, so by
      default the correlation is lost ('reset'); 'carry' treats gapped tactic units as if they were adjacent
For one sense throughout a chain regardless of gaps, use TacticityConstant.

Every model is a Markov chain (see models.markov) over senses, or over the catalyst site's state, built once per
model. Random numbers: each model draws a fixed number of uniforms per call and per tactic unit, never depending on
the gaps.

Sources:
    - definitions (tacticity, meso/racemo diads): IUPAC, Pure Appl. Chem. 1981, 53, 733
      doi:10.1351/pac198153030733
    - Bernoullian chain-end statistics: Bovey & Tiers, J. Polym. Sci. 1960, 44, 173  doi:10.1002/pol.1960.1204414315
    - first-order Markov statistics: Coleman & Fox, J. Polym. Sci. A 1963, 1, 3183  doi:10.1002/pol.1963.100011013
    - enantiomorphic-site model: Shelden, Fueno, Tsunetsugu & Furukawa, J. Polym. Sci. B 1965, 3, 23
      doi:10.1002/pol.1965.110030107
    - syndioselective (Cs) sites: Ewen, Jones, Razavi & Ferrara, J. Am. Chem. Soc. 1988, 110, 6255
      doi:10.1021/ja00226a056
    - polypropylene microstructure and error signatures: Busico & Cipullo, Prog. Polym. Sci. 2001, 26, 443
      doi:10.1016/S0079-6700(00)00046-0

Not covered (extension points):
    - cotacticity: diads between DIFFERENT tactic units (e.g. styrene-MMA) are drawn with the same statistics as
      diads between identical ones; a model can condition on the labels sample is given
    - two-site (mixture) models, e.g. heterogeneous Ziegler-Natta catalysts
    - chain-end and site control combined within one chain
    - hemi-isotactic (C1-symmetric) sites: a different sigma for each site state
"""

from collections.abc import Collection, Sequence
from typing import Final, Literal, Optional

import numpy as np

from ..._common import UnitLabel
from ...isomers.axes.stereo import BackboneTacticity, StereoSense
from ..markov import MarkovChain, currents
from .base import AcrossGaps, IsomerismModel, _check_across_gaps, _check_probability, restarts_after_gaps

type Diad = Literal["m", "r"]

PLUS, MINUS = StereoSense.PLUS, StereoSense.MINUS
_SENSES: Final = (PLUS, MINUS)
_UNBIASED: Final = {PLUS: 0.5, MINUS: 0.5}
_RACEMIC: Final = "racemic"


#region TacticityModel
class TacticityModel(IsomerismModel[StereoSense]):
    """Base class for models drawing the backbone tacticity (a StereoSense) of the tactic units in a chain"""
    axis_type = BackboneTacticity

    @property
    def axis(self) -> BackboneTacticity:
        """The backbone tacticity axis"""
        return BackboneTacticity()

    @property
    def values(self) -> frozenset[StereoSense]:
        """Both senses, unless a model pins one"""
        return frozenset(_SENSES)


#region Chain-end control
class TacticityBernoullian(TacticityModel):
    """
    Chain-end control: each diad is meso with probability p_m, independently

    across_gaps='reset' (default) starts a fresh, unbiased sense after any gap; 'carry' treats tactic units
    separated by a gap as if they were adjacent
    """

    def __init__(
        self,
        p_m: float,
        across_gaps: AcrossGaps = "reset",
        *,
        units: Optional[Collection[UnitLabel]] = None,
    ) -> None:
        super().__init__(units)
        _check_probability("p_m", p_m)
        _check_across_gaps(across_gaps)
        self._p_m = float(p_m)
        self._across_gaps = across_gaps
        self._chain = MarkovChain.from_mapping(
            {sense: {sense: p_m, -sense: 1.0 - p_m} for sense in _SENSES},
            _UNBIASED,
            states=_SENSES,
        )

    @property
    def p_m(self) -> float:
        """The probability that a diad is meso"""
        return self._p_m

    @property
    def across_gaps(self) -> AcrossGaps:
        """What a gap does: 'reset' the chain end's memory, or 'carry' on as if adjacent"""
        return self._across_gaps

    def _sample(self, labels: list[UnitLabel], gaps: list[int], rng: np.random.Generator) -> list[StereoSense]:
        uniforms = rng.random(len(gaps))  # one per tactic unit
        return self._chain.walk(uniforms, restarts=restarts_after_gaps(gaps, self._across_gaps))

    def __repr__(self) -> str:
        return _repr(self, f"p_m={self._p_m}", f"across_gaps={self._across_gaps!r}")


class Isotactic(TacticityBernoullian):
    """
    Chain-end controlled isotactic: every diad between ADJACENT tactic units is meso

    With the default across_gaps='reset', a run of tactic units after a non-tactic one starts from a random sense,
    so in a copolymer separate runs may be inverted relative to each other. Use across_gaps='carry', or
    TacticityConstant, for one sense throughout the chain
    """

    def __init__(self, across_gaps: AcrossGaps = "reset", *, units: Optional[Collection[UnitLabel]] = None) -> None:
        super().__init__(1.0, across_gaps, units=units)

    def __repr__(self) -> str:
        return _repr(self, f"across_gaps={self._across_gaps!r}")


class Syndiotactic(TacticityBernoullian):
    """
    Chain-end controlled syndiotactic: every diad between ADJACENT tactic units is racemo

    With the default across_gaps='reset', a run of tactic units after a non-tactic one starts from a random sense,
    so the alternation isn't kept across gaps. Use across_gaps='carry' to keep alternating through them
    """

    def __init__(self, across_gaps: AcrossGaps = "reset", *, units: Optional[Collection[UnitLabel]] = None) -> None:
        super().__init__(0.0, across_gaps, units=units)

    def __repr__(self) -> str:
        return _repr(self, f"across_gaps={self._across_gaps!r}")


class Atactic(TacticityBernoullian):
    """Random relative configurations: every diad is meso with probability 1/2"""

    def __init__(self, *, units: Optional[Collection[UnitLabel]] = None) -> None:
        super().__init__(0.5, units=units)

    def __repr__(self) -> str:
        return _repr(self)


class TacticityMarkov(TacticityModel):
    """
    Chain-end control with memory: each diad's type depends on the previous diad

    P(m | previous m) and P(m | previous r) are given; the first diad of each run is drawn from the stationary
    distribution. across_gaps behaves as for TacticityBernoullian, and a reset also forgets the previous diad.
    Equivalently, a second-order Markov chain over senses
    """

    def __init__(
        self,
        p_m_given_m: float,
        p_m_given_r: float,
        across_gaps: AcrossGaps = "reset",
        *,
        units: Optional[Collection[UnitLabel]] = None,
    ) -> None:
        super().__init__(units)
        _check_probability("p_m_given_m", p_m_given_m)
        _check_probability("p_m_given_r", p_m_given_r)
        _check_across_gaps(across_gaps)
        self._p_m_given_m = float(p_m_given_m)
        self._p_m_given_r = float(p_m_given_r)
        self._across_gaps = across_gaps

        p_first = self.stationary_meso_probability
        self._chain = MarkovChain.second_order(
            transitions={
                (previous, current): _diad_row(current, p_m_given_m if (previous == current) else p_m_given_r)
                for previous in _SENSES for current in _SENSES
            },
            initial=_UNBIASED,
            first={sense: _diad_row(sense, p_first) for sense in _SENSES},
        )

    @property
    def p_m_given_m(self) -> float:
        """P(a diad is meso | the previous diad is meso)"""
        return self._p_m_given_m

    @property
    def p_m_given_r(self) -> float:
        """P(a diad is meso | the previous diad is racemo)"""
        return self._p_m_given_r

    @property
    def across_gaps(self) -> AcrossGaps:
        """What a gap does: 'reset' the chain end's memory, or 'carry' on as if adjacent"""
        return self._across_gaps

    @property
    def stationary_meso_probability(self) -> float:
        """Long-run fraction of meso diads, used for the first diad of each run"""
        denominator = 1.0 - self._p_m_given_m + self._p_m_given_r
        return (self._p_m_given_r / denominator) if (denominator > 0) else 1.0

    def _sample(self, labels: list[UnitLabel], gaps: list[int], rng: np.random.Generator) -> list[StereoSense]:
        uniforms = rng.random(len(gaps))  # one per tactic unit
        return currents(self._chain.walk(uniforms, restarts=restarts_after_gaps(gaps, self._across_gaps)))

    def __repr__(self) -> str:
        return _repr(
            self,
            f"p_m_given_m={self._p_m_given_m}",
            f"p_m_given_r={self._p_m_given_r}",
            f"across_gaps={self._across_gaps!r}",
        )


#region Site control
class TacticityEnantiomorphicSite(TacticityModel):
    """
    Catalyst-site control (enantiomorphic-site model): the catalyst site sets each sense

    The site has a state, the sense it currently favors. At each insertion the new unit takes that sense with
    probability sigma (the site's selectivity) and the other otherwise; errors aren't remembered. After each
    insertion the site switches state with probability p_flip:
        - p_flip = 0 (default): isoselective sites (e.g. C2-symmetric metallocenes)
        - p_flip near 1: syndioselective sites (e.g. Cs-symmetric metallocenes), whose two coordination positions
          favor opposite faces; see SyndiospecificSite

    Random numbers: one uniform per tactic unit for the site's state (the first one picks a racemic site's
    handedness), then one per tactic unit for the face it takes

    Parameters
    ----------
    sigma : float in [1/2, 1]
        Selectivity: probability that an insertion follows the site's preference
    p_flip : float in [0, 1], default 0
        Probability that the site switches state after an insertion (any insertion, including non-tactic
        comonomers in a gap or before the chain's first tactic unit)
    site_handedness : 'racemic' or a StereoSense (or anything BackboneTacticity.coerce accepts), default 'racemic'
        Each chain's starting site state, at the chain's first insertion (tactic or not): drawn at random per
        chain for a racemic catalyst, or fixed (an enantiopure catalyst)
    units : Collection[UnitLabel], optional
        The units this model draws for; None means every tactic unit
    """

    def __init__(
        self,
        sigma: float,
        p_flip: float = 0.0,
        site_handedness: object = _RACEMIC,
        *,
        units: Optional[Collection[UnitLabel]] = None,
    ) -> None:
        super().__init__(units)
        _check_sigma(sigma)
        _check_probability("p_flip", p_flip)
        self._sigma = float(sigma)
        self._p_flip = float(p_flip)
        self._site_handedness = _RACEMIC if (site_handedness == _RACEMIC) else self.axis.coerce(site_handedness)
        self._site = MarkovChain.from_mapping(
            {state: {state: 1.0 - p_flip, -state: p_flip} for state in _SENSES},
            _UNBIASED if (self._site_handedness == _RACEMIC) else {self._site_handedness: 1.0},
            states=_SENSES,
        )

    @property
    def sigma(self) -> float:
        """The site's selectivity: probability that an insertion follows the site's preference"""
        return self._sigma

    @property
    def p_flip(self) -> float:
        """Probability that the site switches state after an insertion"""
        return self._p_flip

    @property
    def site_handedness(self) -> StereoSense | str:
        """Each chain's starting site state: 'racemic', or a fixed StereoSense"""
        return self._site_handedness

    @property
    def values(self) -> frozenset[StereoSense]:
        """Both senses, unless a perfectly selective, never-switching site of fixed handedness pins one"""
        if (self._sigma == 1.0) and (self._p_flip == 0.0) and (self._site_handedness != _RACEMIC):
            return frozenset({self._site_handedness})
        return frozenset(_SENSES)

    def net_flip_probability(self, n_insertions: int) -> float:
        """Probability that the site has switched state an odd number of times over n insertions"""
        return 0.5 * (1.0 - (1.0 - 2.0 * self._p_flip) ** n_insertions)

    def _sample(self, labels: list[UnitLabel], gaps: list[int], rng: np.random.Generator) -> list[StereoSense]:
        site_uniforms = rng.random(len(gaps))
        face_uniforms = rng.random(len(gaps))

        # N.B.: since the previous tactic unit, the site had its own insertion plus one per non-tactic unit; before
        # the first tactic unit, one per non-tactic unit since the chain's start (no uniforms used)
        sites = self._site.walk(
            site_uniforms,
            steps=[gap + 1 for gap in gaps],  # N.B.: steps[0] is ignored
            lead=gaps[0] if gaps else 0,
        )
        return [site if (face < self._sigma) else -site for site, face in zip(sites, face_uniforms.tolist())]

    def __repr__(self) -> str:
        return _repr(
            self,
            f"sigma={self._sigma}",
            f"p_flip={self._p_flip}",
            f"site_handedness={_format(self._site_handedness)}",
        )


class SyndiospecificSite(TacticityEnantiomorphicSite):
    """
    Syndioselective catalyst-site control (e.g. Cs-symmetric metallocenes)

    The site switches between its two coordination positions, which favor opposite faces, at every insertion. sigma
    is the facial selectivity: a facial error gives an isolated inverted unit (an rmmr pentad). p_skip is the
    probability that the site does NOT switch between two insertions, i.e. an odd number of "back-skips" (site
    epimerizations): a skip gives an isolated meso diad (an rmrr pentad)
    """

    def __init__(
        self,
        sigma: float = 1.0,
        p_skip: float = 0.0,
        site_handedness: object = _RACEMIC,
        *,
        units: Optional[Collection[UnitLabel]] = None,
    ) -> None:
        _check_probability("p_skip", p_skip)
        super().__init__(sigma, 1.0 - p_skip, site_handedness, units=units)
        self._p_skip = float(p_skip)  # N.B.: kept as given, so the repr doesn't show 1 - (1 - p_skip) round-off

    @property
    def p_skip(self) -> float:
        """Probability that the site doesn't switch between two insertions"""
        return self._p_skip

    def __repr__(self) -> str:
        return _repr(
            self,
            f"sigma={self._sigma}",
            f"p_skip={self._p_skip}",
            f"site_handedness={_format(self._site_handedness)}",
        )


#region Constant
class TacticityConstant(TacticityModel):
    """
    Every tactic unit of a chain gets the same sense, whatever the gaps between them

    With sense=None, each chain's sense is chosen at random; otherwise every chain gets the given sense (a
    StereoSense, or anything BackboneTacticity.coerce accepts)
    """

    def __init__(self, sense: object = None, *, units: Optional[Collection[UnitLabel]] = None) -> None:
        super().__init__(units)
        self._sense = None if (sense is None) else self.axis.coerce(sense)
        self._chain = MarkovChain.from_mapping(
            {state: {state: 1.0} for state in _SENSES},
            _UNBIASED if (self._sense is None) else {self._sense: 1.0},
            states=_SENSES,
        )

    @property
    def sense(self) -> Optional[StereoSense]:
        """The sense of every chain, or None if drawn at random per chain"""
        return self._sense

    @property
    def values(self) -> frozenset[StereoSense]:
        """The given sense, or both"""
        return frozenset(_SENSES) if (self._sense is None) else frozenset({self._sense})

    def _sample(self, labels: list[UnitLabel], gaps: list[int], rng: np.random.Generator) -> list[StereoSense]:
        return self._chain.walk(rng.random(len(gaps)))  # one per tactic unit, like every model

    def __repr__(self) -> str:
        return _repr(self, f"sense={_format(self._sense)}")


#region Diad statistics
def configs_to_diads(
    senses: Sequence[StereoSense | int],
    gaps: Optional[Sequence[int]] = None,
    *,
    include_gapped: bool = False,
) -> list[Diad]:
    """
    Classify pairs of consecutive tactic units as meso ('m') or racemo ('r')

    Without gaps, all units are taken as adjacent. With gaps, only truly adjacent pairs count as diads (as measured
    experimentally), unless include_gapped is set
    """
    _check_one_gap_per_sense(senses, gaps)

    diads: list[Diad] = []
    for idx in range(1, len(senses)):
        if (gaps is not None) and (gaps[idx] > 0) and not include_gapped:
            continue
        diads.append("m" if (senses[idx] == senses[idx - 1]) else "r")

    return diads


def meso_fraction(
    senses: Sequence[StereoSense | int],
    gaps: Optional[Sequence[int]] = None,
    *,
    include_gapped: bool = False,
) -> float:
    """Fraction of diads which are meso (NaN if there are none); see configs_to_diads"""
    diads = configs_to_diads(senses, gaps, include_gapped=include_gapped)
    return diads.count("m") / len(diads) if diads else float("nan")


#region Helpers
def _diad_row(current: StereoSense, p_m: float) -> dict[StereoSense, float]:
    """The next sense: the same as `current` (a meso diad) with probability p_m"""
    return {current: p_m, -current: 1.0 - p_m}


def _format(value: object) -> str:
    """A value for a repr: StereoSense.PLUS rather than <StereoSense.PLUS: 1>"""
    return f"StereoSense.{value.name}" if isinstance(value, StereoSense) else repr(value)


def _repr(model: TacticityModel, *arguments: str) -> str:
    """A model's repr, with its units if given"""
    arguments = [*arguments, model._units_repr()]
    return f"{type(model).__name__}({', '.join(argument for argument in arguments if argument)})"


#region Tacticity validation
def _check_sigma(sigma: float) -> None:
    """Check a site's selectivity is in [1/2, 1]"""
    if not (0.5 <= sigma <= 1.0):
        raise ValueError(
            f"sigma is the site's selectivity and must be in [1/2, 1], got {sigma}; "
            "to favor the opposite sense, set site_handedness instead"
        )


def _check_one_gap_per_sense(senses: Sequence[object], gaps: Optional[Sequence[int]]) -> None:
    """Check gaps, if given, have one entry per sense"""
    if (gaps is not None) and (len(gaps) != len(senses)):
        raise ValueError(f"Need one gap per sense, got {len(gaps)} gaps for {len(senses)} senses")
