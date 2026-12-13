"""Optional standard-star diagnostics for a flat-fielded point response.

All ratios refer to multiplicative electron responses at fixed incident
flux. No functions in this module alter exposure forecasts or sky flux.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CouplingTerms:
    """Natural log contributions for N stars on W bins, shape (N, W).

    The normalization is wavelength independent and stored as (N, 1).
    Raw position loss is already included in the decomposition. Do not
    add it again.
    """

    raw_position: np.ndarray
    position: np.ndarray
    plate: np.ndarray
    normalization: np.ndarray

    @property
    def total(self):
        """Log of the corrected stellar response / centered reference."""
        return self.position + self.plate + self.normalization


def _finite(values):
    x = np.ma.asarray(values, dtype=float).filled(np.nan)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Expected nonempty, finite inputs with no masked values")
    return x


def coupling_terms(*, center, offset, reference, plate_scale, reference_scale,
                   fixed_center, fixed_offset, fixed_reference, correction, camera_median):
    """Separate true aperture changes from a fixed relative pipeline correction.

    center and offset are dimensionless acceptance fractions (N, W) at
    each star's plate scale, without and with its measured displacement.
    reference (W,) is the on-axis centered acceptance. fixed_center,
    fixed_offset (N,) and fixed_reference (scalar) use identical geometry
    but the fixed achromatic PSF assumed by the reduction. Supply local
    plate_scale (N,) and scalar reference_scale in the same units (e.g.
    micrometers/arcsecond). correction (N,) multiplies flat-fielded counts
    before fitting standards. camera_median is its positive reference over
    the full camera, in the same arbitrary normalization.

    The position term measures offset loss relative to that already
    compensated at fixed PSF. The plate term contains the change in
    centered acceptance across the field. Normalization retains both the
    relative flat-to-point convention and the plate-scale squared factor
    from angular area. Their sum equals log[(offset/reference) *
    (plate_scale/reference_scale)**2 * correction/camera_median].
    Using a geometry correction normalized over *only* the selected stars
    generally changes the inferred camera zero point.

    Invalid dimensions, missing data, nonpositive values or acceptance
    above unity raise ValueError. Select supported stars explicitly and
    preserve their mask outside this function.
    """
    centered = _finite(center)
    if centered.ndim != 2:
        raise ValueError("Need star by wavelength acceptance arrays")
    n, w = centered.shape

    def log_value(data, shape, fraction=False):
        a = _finite(data)
        if a.shape != shape or np.any(a <= 0) or (fraction and np.any(a > 1)):
            raise ValueError("Invalid shape, scale or acceptance fraction")
        return np.log(a)

    lc = log_value(centered, (n, w), True)
    lo = log_value(offset, (n, w), True)
    lr = log_value(reference, (w,), True)
    fc = log_value(fixed_center, (n,), True)[:, None]
    fo = log_value(fixed_offset, (n,), True)[:, None]
    fr = log_value(fixed_reference, (), True)
    scale = log_value(plate_scale, (n,))[:, None] - log_value(reference_scale, ())
    relative = log_value(correction, (n,))[:, None] - log_value(camera_median, ())
    return CouplingTerms(raw_position=lo-lc, position=(lo-lc)-(fo-fc),
                         plate=(lc-lr)-(fc-fr), normalization=fo-fr+2*scale+relative)


@dataclass(frozen=True)
class StandardScale:
    """Log harmonic scale (W,) and leave-one-star-out scales (N, W)."""

    log_scale: np.ndarray
    leave_one_out: np.ndarray


def log_response_scale(log_ratios):
    """Aggregate finite stellar log response ratios in an (N, W) array.

    Compute log[N / sum_i(exp(-log_ratios[i]))] per wavelength. This
    reproduces the harmonic normalization of given positive star scales.
    It does not refit templates, noise weights, clipping or the LSF.
    Leave-one-out rows omit the corresponding star, in input order,
    with NaN for the sole star in a one-star solution. Forward and reverse
    log sums avoid cancellation for a single very faint star. Nonfinite,
    empty, masked or nonmatrix inputs raise ValueError.
    """
    x = _finite(log_ratios)
    if x.ndim != 2:
        raise ValueError("Expected a star by wavelength matrix")
    n = len(x)
    left = np.logaddexp.accumulate(-x, axis=0)
    omitted = np.full_like(x, np.nan)
    if n > 1:
        right = np.logaddexp.accumulate(-x[::-1], axis=0)[::-1]
        omitted[0] = right[1]
        omitted[-1] = left[-2]
        omitted[1:-1] = np.logaddexp(left[:-2], right[2:])
        omitted = np.log(n-1) - omitted
    return StandardScale(np.log(n)-left[-1], omitted)
