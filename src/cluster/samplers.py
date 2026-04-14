import numpy as np


def sample_normal_inverse_chisquared(rng, parameters: tuple, shape=None) -> tuple:
    """
    Args:
        parameters: normal-inverse chi-squared parameters: normal mean and precision,
            number of inverse-chisquared degrees of freedom and expected variance.
        rng: Numpy random number generator.
        shape: Output shape.

    Returns: Standard deviation and mean.
    """
    m, kappa, nu, tausq = parameters
    # Inverse-chisquared <-> gamma distribution.
    a = nu / 2
    b = tausq * nu / 2
    precision = rng.gamma(shape=a, scale=1 / b, size=shape)
    sigma_sq = 1 / precision
    sigma = np.sqrt(sigma_sq)
    mu = rng.normal(loc=m, scale=sigma / kappa**0.5, size=shape)
    return sigma, mu
