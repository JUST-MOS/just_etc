"""Optional relative spectrophotometry from repeated point sources.

These routines consume measured log rates and focal-plane coordinates.
They do not change the exposure calculator or its throughput curves.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RepeatFit:
    """Coefficients (P, B), stellar log levels (S, B) and residuals (N, B).

    Stars are in sorted target_id order. Residual rows retain input order.
    Condition number is for the projected, weighted design in its input units.
    """

    target_id: np.ndarray
    stellar: np.ndarray
    coefficients: np.ndarray
    residual: np.ndarray
    dof: int
    condition: float


def _finite(values):
    a = np.ma.asarray(values, dtype=float).filled(np.nan)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("Nonempty, finite, unmasked values required")
    return a


def fit_repeats(target_id, log_rate, design):
    """Fit a linear log response with a free constant per star and band.

    target_id is a vector of N exact integer identifiers. log_rate (N, B)
    contains natural logs of positive measurements in consistent units,
    optionally minus known log corrections. design (N, P) contains known
    regressors, e.g. indicator columns for exposures and cameras, omitting
    reference levels. All stars must repeat. Rows have weight 1/(n-1) for
    n visits of a given star, equivalent to least squares on the mean of
    squared pair differences per star (up to a constant).

    Subtraction of within-star means eliminates any fixed stellar spectrum.
    This does not identify absolute throughput. A singular design, including
    a disconnected comparison or fixed stellar properties, raises ValueError.
    """
    ids = np.asarray(target_id)
    y, x = _finite(log_rate), _finite(design)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.ma.is_masked(target_id)
            or x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) != len(ids)):
        raise ValueError("Expected integer star IDs and two aligned matrices")
    stars, first, index, count = np.unique(
        ids, return_index=True, return_inverse=True, return_counts=True)
    if np.any(count < 2):
        raise ValueError("Remove singletons before fitting repeated stars")

    def means(a):
        return np.column_stack([np.bincount(index, weights=v) for v in a.T]) / count[:, None]

    # Difference first: averaging three identical 0.1 values can otherwise
    # leave a spurious nonzero column and imply a rank that is not present.
    dx, dy = x - x[first[index]], y - y[first[index]]
    mx, my = means(dx), means(dy)
    weights = 1 / np.sqrt(count[index, None] - 1)
    a = (dx - mx[index]) * weights
    b = (dy - my[index]) * weights
    coef, _, rank, singular = np.linalg.lstsq(a, b, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("Response is not identifiable within stars")
    stellar = y[first] + my - (x[first] + mx) @ coef
    return RepeatFit(stars, stellar, coef, y - stellar[index] - x @ coef,
                     len(ids) - len(stars) - rank, float(singular[0] / singular[-1]))


def point_acceptance(sigma_um, offset_um, chromatic_um, *, sigma_grid_um,
                     radius_grid_um, fractions):
    """Interpolate point-source fiber fractions with signed color offsets.

    sigma_um (N, W) is the PSF width at each star and wavelength. Supply
    reference-wavelength source minus fiber offsets (N, 2) and source
    displacements relative to that wavelength (N, W, 2), all in microns
    and in the same focal-plane axes. The PSF table must use the same
    width convention. Its rows are sigma, columns are radial separation,
    both strictly increasing. The returned fractions (N, W) assume
    circular symmetry. Out-of-grid evaluations raise ValueError.

    For data taken with an atmospheric dispersion corrector, supply
    residual chromatic shifts including the corrector and field optics.
    """
    from scipy.interpolate import RegularGridInterpolator

    sigma = _finite(sigma_um)
    offset, color = _finite(offset_um), _finite(chromatic_um)
    if (sigma.ndim != 2 or offset.shape != (len(sigma), 2)
            or color.shape != sigma.shape + (2,) or np.any(sigma <= 0)):
        raise ValueError("Expected positive widths and matched 2D offset vectors")
    axes = _finite(sigma_grid_um), _finite(radius_grid_um)
    if any(a.ndim != 1 or len(a) < 2 or a[0] < 0 or np.any(np.diff(a) <= 0)
           for a in axes):
        raise ValueError("Invalid PSF table coordinates")
    values = _finite(fractions)
    if (values.shape != tuple(map(len, axes))
            or np.any(values < 0) or np.any(values > 1)):
        raise ValueError("Expected a rectangular table of fractions in [0, 1]")
    radius = np.linalg.norm(offset[:, None, :] + color, axis=-1)
    interpolate = RegularGridInterpolator(axes, values, bounds_error=True)
    return interpolate((sigma, radius))

