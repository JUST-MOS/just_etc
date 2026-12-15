"""Optional diagnostics for simultaneous cameras and paired atmospheric states.

Work in natural logs of measured / physical-prior continuum response.
The prior should already include throughput, exposure, mean extinction,
aperture losses and the measured grey transmission exactly once.
"""

from dataclasses import dataclass

import numpy as np


def _finite(values):
    x = np.ma.asarray(values, dtype=float).filled(np.nan)
    if not np.isfinite(x).all():
        raise ValueError("Expected complete finite data")
    return x


def _scalar(value):
    x = _finite(value)
    if x.ndim:
        raise ValueError("Expected a scalar")
    return float(x)


def _tau(transparency):
    t = _finite(transparency)
    if np.any(t <= 0):
        raise ValueError("Transparency must be positive")
    return np.maximum(-np.log(t), 0.)


def split_log_response(log_ratio):
    """Return common (..., W) and relative (..., C, W) log responses.

    Supply simultaneous log ratios in a consistent camera order on a
    common wavelength grid (..., C, W). Require at least two cameras.
    Missing bins or cameras must be dealt with before decomposition.
    The relative term sums to zero over cameras at every wavelength.
    Common-mode instrumental changes are indistinguishable from a uniform
    atmospheric change in this decomposition. Spatially varying extinction
    and calibration noise can enter the relative term.
    """
    y = _finite(log_ratio)
    if y.ndim < 2 or y.shape[-2] < 2 or not y.shape[-1] or not y.size:
        raise ValueError("Expected at least two simultaneous camera spectra")
    common = y.mean(axis=-2)
    return common, y - common[..., None, :]


@dataclass(frozen=True)
class ExtinctionResidual:
    """Empirical optical-depth coefficients, with one row per training pair."""

    gray: float
    slope: float
    coefficient: np.ndarray
    nightly: np.ndarray

    def factor(self, transparency):
        """Multiplicative residual on the fitting grid, shape (..., W).

        Transparency is a finite positive relative measurement of shape
        (...,). Measurements above unity need no extra attenuation. Both
        signs of the residual are allowed, including overcorrection in
        the original prior. Check the training range before extrapolating.
        """
        with np.errstate(over="ignore", under="ignore"):
            result = np.exp(-_tau(transparency)[..., None] * self.coefficient)
        if not np.all(np.isfinite(result) & (result > 0)):
            raise ValueError("Nonphysical response factor")
        return result


def paired_extinction(wave, log_ratio, transparency, *, anchor, reference):
    """Estimate a wavelength-dependent residual from matched pairs.

    Use N >= 3 independent nights in training, each with one comparison
    visit followed *in array order* by one less transparent visit. Provide
    log ratios (N, 2, C, W), contemporaneous transparencies (N, 2), and
    positive ascending bin centers (W,). Use the same length units for
    wave, the inclusive fitting interval anchor, and the reference wavelength.
    Supply finite, fully covered bins and well-separated atmospheric states.

    At each night, regress minus the change in common log response per
    change in clipped optical depth on reference/wave - 1 centered over
    the anchor. The median intercept and slope define the correction.
    The residual law assumes stable common throughput within pairs.
    Extrapolation outside the anchor is a diagnostic. Neither coefficient
    measures an aerosol property directly. Invalid inputs raise ValueError.
    """
    w = _finite(wave)
    limits = _finite(anchor)
    ref = _scalar(reference)
    if (w.ndim != 1 or np.any(w <= 0) or np.any(np.diff(w) <= 0)
            or limits.shape != (2,) or limits[0] <= 0 or ref <= 0):
        raise ValueError("Invalid wavelengths, anchor or reference")
    use = (w >= limits[0]) & (w <= limits[1])
    if use.sum() < 2:
        raise ValueError("Need two or more anchor bins")
    common, _ = split_log_response(log_ratio)
    tau = _tau(transparency)
    if (common.ndim != 3 or common.shape[1:] != (2, w.size)
            or common.shape[0] < 3 or tau.shape != common.shape[:2]):
        raise ValueError("Expected at least three complete paired nights")
    dtau = tau[:, 1] - tau[:, 0]
    if np.any(dtau <= 0):
        raise ValueError("Need positive differential optical depth in each pair")
    x = ref / w - 1.
    x -= x[use].mean()
    response = (common[:, 0, use] - common[:, 1, use]) / dtau[:, None]
    design = np.column_stack((np.ones(use.sum()), x[use]))
    params = np.linalg.lstsq(design, response.T, rcond=None)[0].T
    gray, slope = np.median(params, axis=0)
    return ExtinctionResidual(float(gray), float(slope), _finite(gray + slope*x), params)


@dataclass(frozen=True)
class RelativeResponse:
    """Long-term and forecast log factors on the input camera grid (C, W)."""

    static: np.ndarray
    forecast: np.ndarray


def differential_history(mjd, log_ratio, *, target_mjd, timescale):
    """Predict relative camera response using only earlier clear references.

    Provide increasing mid-exposure dates in days (N,), one per night,
    and matching log ratios (N, C, W) in a fixed camera order, N >= 3.
    The caller must exclude all target-night visits and overlapping fields.
    The short-term state is the exponentially weighted mean at the last
    reference. It relaxes towards the equal-night mean during gaps.
    Both time constants equal timescale in days. Target time must be
    strictly later than all references. Invalid inputs raise ValueError.
    Exponentiate the returned log factors to multiply a common prediction.
    """
    t = _finite(mjd)
    target = _scalar(target_mjd)
    scale = _scalar(timescale)
    _, delta = split_log_response(log_ratio)
    if (delta.ndim != 3 or t.shape != (len(delta),) or t.size < 3
            or np.any(np.diff(t) <= 0) or t[-1] >= target or scale <= 0):
        raise ValueError("Expected increasing, strictly earlier history and positive timescale")
    static = delta.mean(axis=0)
    recent = np.average(delta, axis=0, weights=np.exp((t - t[-1]) / scale))
    forecast = static + (recent - static) * np.exp((t[-1] - target) / scale)
    return RelativeResponse(static, forecast)

