"""
Chain sizes: distributions of the degree of polymerization of each chain

Sizes are degrees of polymerization (DP), counted in repeat units and EXCLUDING end groups. Dispersities are on a
number (DP) basis, not a mass basis.

Sources:
    - Schulz-Zimm (gamma) distribution: Schulz, Z. Phys. Chem. 1939, 43B, 25  doi:10.1515/zpch-1939-4304;
      Zimm, J. Chem. Phys. 1948, 16, 1099  doi:10.1063/1.1746740
    - Flory (most probable) distribution: Flory, J. Am. Chem. Soc. 1936, 58, 1877  doi:10.1021/ja01301a016
    - Poisson distribution (living polymerization): Flory, J. Am. Chem. Soc. 1940, 62, 1561  doi:10.1021/ja01863a066
"""

import math
from abc import ABC, abstractmethod
from numbers import Integral, Real

import numpy as np


#region SizeDistribution
class SizeDistribution(ABC):
    """
    A distribution of chain sizes (degrees of polymerization)

    Subclasses implement _sample; sample checks its arguments and the sizes drawn
    """

    def sample(self, n_chains: int, rng: np.random.Generator) -> list[int]:
        """
        Draw degrees of polymerization for a collection of chains

        Parameters
        ----------
        n_chains : int
            The number of chain sizes to draw; must be at least 1
        rng : np.random.Generator
            The random stream; deterministic distributions may ignore it, but none draws from numpy's global state

        Returns
        -------
        sizes : list[int]
            One degree of polymerization (>= 1) per chain, as native Python ints
        """
        _check_n_chains(n_chains)
        n_chains = int(n_chains)
        sizes = np.asarray(self._sample(n_chains, rng))
        self._check_sizes(sizes, n_chains)

        return [int(size) for size in sizes]  # N.B.: native ints, not numpy scalars

    @abstractmethod
    def _sample(self, n_chains: int, rng: np.random.Generator) -> np.ndarray:
        """Draw the sizes, given a checked n_chains: an integer array of shape (n_chains,), every entry >= 1"""
        ...

    #region SizeDistribution validation
    def _check_sizes(self, sizes: np.ndarray, n_chains: int) -> None:
        """Check _sample returned one integer size >= 1 per chain; anything else is a bug in the distribution"""
        if sizes.shape != (n_chains,):
            raise RuntimeError(f"{self!r} produced sizes of shape {sizes.shape}, expected ({n_chains},)")
        if not np.issubdtype(sizes.dtype, np.integer):
            raise RuntimeError(f"{self!r} produced non-integer sizes of dtype {sizes.dtype}")
        if (sizes < 1).any():
            raise RuntimeError(f"{self!r} produced sizes smaller than 1: {sizes.min()}")


#region Distributions
class SizeMonodisperse(SizeDistribution):
    """
    Every chain has exactly DPn units

    Parameters
    ----------
    DPn : int
        The degree of polymerization of every chain; at least 1
    """

    def __init__(self, DPn: int) -> None:
        _check_int_at_least("DPn", DPn, 1)
        self._DPn = int(DPn)

    @property
    def DPn(self) -> int:
        """The degree of polymerization of every chain"""
        return self._DPn

    def _sample(self, n_chains: int, rng: np.random.Generator) -> np.ndarray:
        return np.full(n_chains, self._DPn)

    def __repr__(self) -> str:
        return f"SizeMonodisperse(DPn={self._DPn})"


class SizeUniform(SizeDistribution):
    """
    Chain sizes drawn uniformly from [min_dp, max_dp], inclusive on both ends

    Parameters
    ----------
    min_dp : int
        The smallest size; at least 1
    max_dp : int
        The largest size; at least min_dp
    """

    def __init__(self, min_dp: int, max_dp: int) -> None:
        _check_int_at_least("min_dp", min_dp, 1)
        _check_int_at_least("max_dp", max_dp, min_dp)
        self._min_dp = int(min_dp)
        self._max_dp = int(max_dp)

    @property
    def min_dp(self) -> int:
        """The smallest size"""
        return self._min_dp

    @property
    def max_dp(self) -> int:
        """The largest size"""
        return self._max_dp

    def _sample(self, n_chains: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(
            size=n_chains,
            low=self._min_dp,
            high=self._max_dp,
            endpoint=True,
        )

    def __repr__(self) -> str:
        return f"SizeUniform(min_dp={self._min_dp}, max_dp={self._max_dp})"


class SizeSchulzZimm(SizeDistribution):
    """
    Schulz-Zimm (gamma) number distribution, with number-average DPn and dispersity PDI

    Sizes are rounded and clipped to >= 1, which biases the realized mean and PDI at small DPn

    Parameters
    ----------
    DPn : float
        The number-average degree of polymerization; at least 1
    PDI : float
        The dispersity, DPw / DPn; greater than 1 (for PDI = 1, use SizeMonodisperse)
    """

    def __init__(self, DPn: float, PDI: float) -> None:
        _check_real_at_least("DPn", DPn, 1)
        _check_PDI(PDI)
        self._DPn = _native(DPn)
        self._PDI = _native(PDI)

    @property
    def DPn(self) -> float:
        """The number-average degree of polymerization"""
        return self._DPn

    @property
    def PDI(self) -> float:
        """The dispersity, DPw / DPn"""
        return self._PDI

    def _sample(self, n_chains: int, rng: np.random.Generator) -> np.ndarray:
        ## 1) a gamma distribution with mean DPn and variance DPn^2 (PDI - 1)
        shape = 1.0 / (self._PDI - 1.0)
        scale = self._DPn / shape
        sizes = rng.gamma(shape=shape, scale=scale, size=n_chains)

        ## 2) to whole units, at least one each
        return np.clip(sizes.round(0), 1, None).astype(int)

    def __repr__(self) -> str:
        return f"SizeSchulzZimm(DPn={self._DPn}, PDI={self._PDI})"


class SizeFlory(SizeDistribution):
    """
    Flory (most probable, geometric) number distribution, with number-average DPn

    Its dispersity is 2 - 1/DPn

    Parameters
    ----------
    DPn : float
        The number-average degree of polymerization; at least 1
    """

    def __init__(self, DPn: float) -> None:
        _check_real_at_least("DPn", DPn, 1)
        self._DPn = _native(DPn)

    @property
    def DPn(self) -> float:
        """The number-average degree of polymerization"""
        return self._DPn

    def _sample(self, n_chains: int, rng: np.random.Generator) -> np.ndarray:
        return rng.geometric(1 / self._DPn, n_chains)

    def __repr__(self) -> str:
        return f"SizeFlory(DPn={self._DPn})"


class SizePoisson(SizeDistribution):
    """
    Poisson number distribution, shifted to start at 1, with number-average DPn

    The distribution of a living polymerization, where every chain starts at once and adds units at the same rate:
    each size is 1 + Poisson(DPn - 1), so every size is at least 1 and the mean is exactly DPn. Its dispersity is
    1 + (DPn - 1) / DPn^2, close to 1 for long chains. Also a natural distribution for counts of independent events,
    e.g. branch points per molecule

    Parameters
    ----------
    DPn : float
        The number-average degree of polymerization; at least 1 (DPn = 1 gives every size as 1)
    """

    def __init__(self, DPn: float) -> None:
        _check_real_at_least("DPn", DPn, 1)
        self._DPn = _native(DPn)

    @property
    def DPn(self) -> float:
        """The number-average degree of polymerization"""
        return self._DPn

    def _sample(self, n_chains: int, rng: np.random.Generator) -> np.ndarray:
        # N.B.: one Poisson draw per chain, whatever DPn (numpy draws nothing from the stream for a mean of 0)
        return 1 + rng.poisson(lam=float(self._DPn) - 1.0, size=n_chains)

    def __repr__(self) -> str:
        return f"SizePoisson(DPn={self._DPn})"


#region Coercion
def coerce_size(size: SizeDistribution | int) -> SizeDistribution:
    """A SizeDistribution as is, or an int as a SizeMonodisperse of that size"""
    if isinstance(size, SizeDistribution):
        return size
    if isinstance(size, Integral) and not isinstance(size, bool):
        return SizeMonodisperse(int(size))
    raise TypeError(f"size must be a SizeDistribution or an int, not {type(size).__name__}")


def _native(value: Real) -> int | float:
    """A checked number as a native int or float, so reprs show 20 rather than np.int64(20)"""
    return int(value) if isinstance(value, Integral) else float(value)


#region Size validation
def _check_n_chains(n_chains: object) -> None:
    """Check the number of chains is an int, at least 1"""
    if isinstance(n_chains, bool) or not isinstance(n_chains, Integral):
        raise TypeError(f"n_chains must be an int, not {type(n_chains).__name__}")
    if n_chains < 1:
        raise ValueError(f"n_chains must be at least 1, got {n_chains}")


def _check_int_at_least(name: str, value: object, minimum: int) -> None:
    """Check a parameter is an int (not a bool or a float), at least `minimum`"""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an int, not {type(value).__name__} ({value!r})")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def _check_real_at_least(name: str, value: object, minimum: float) -> None:
    """Check a parameter is a finite real number (not a bool), at least `minimum`"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number, not {type(value).__name__} ({value!r})")
    if not (math.isfinite(value) and value >= minimum):  # N.B.: also rejects NaN, for which every comparison is False
        raise ValueError(f"{name} must be a finite number, at least {minimum}, got {value}")


def _check_PDI(PDI: object) -> None:
    """Check a Schulz-Zimm dispersity is a finite real number greater than 1"""
    if isinstance(PDI, bool) or not isinstance(PDI, Real):
        raise TypeError(f"PDI must be a number, not {type(PDI).__name__} ({PDI!r})")
    if not (math.isfinite(PDI) and PDI > 1):
        raise ValueError(f"PDI must be a finite number greater than 1, got {PDI}; for PDI = 1, use SizeMonodisperse")
