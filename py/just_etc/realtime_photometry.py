"""Convert calibrated, same-band monitor readings to relative photon rates.

These are photometric conversions. The mapping of a JUST monitor band to a
spectrograph window must be measured on sky. Scalars or broadcast-compatible
arrays may be used, for example one value per wavelength in the chosen window.
"""

import numpy as np


def _finite(value, name):
    arr = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(arr)) or not arr.size:
        raise ValueError("{} must contain finite measurements".format(name))
    return arr


def fiber_signal_scale(guide_rate_ratio, *, target_fraction, target_reference_fraction,
                       guide_fraction=1.0, guide_reference_fraction=1.0):
    """Relative target flux entering the science fiber, compared to reference.

    guide_rate_ratio is the sky-subtracted star electron rate divided by its
    reference rate for the same stars and band, after instrumental and field
    calibration. Rates must already account for the guide exposure length.
    If the guide photometry measures *total* flux, use unit guide fractions.
    If it uses a fixed aperture, supply its measured current and reference
    encircled fractions. target_fraction and target_reference_fraction are
    fractions of the target's total flux in the science fiber, including the
    PSF, target profile and centering in each state. Atmospheric changes
    already present in the guide ratio must not be applied a second time.
    For a delivered target-profile throughput ratio, pass that ratio directly
    to the ETC rate adapter without calling this function.
    """
    ratio = _finite(guide_rate_ratio, "guide_rate_ratio")
    if np.any(ratio < 0):
        raise ValueError("guide_rate_ratio must be non-negative")
    fractions = []
    for value, name, zero_ok in [
            (target_fraction, "target_fraction", True),
            (target_reference_fraction, "target_reference_fraction", False),
            (guide_fraction, "guide_fraction", False),
            (guide_reference_fraction, "guide_reference_fraction", False)]:
        arr = _finite(value, name)
        if np.any(arr > 1) or np.any(arr < 0 if zero_ok else arr <= 0):
            raise ValueError("Invalid fractional light in {}".format(name))
        fractions.append(arr)
    target, target_ref, guide, guide_ref = fractions
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        value = ratio * (guide_ref / guide) * (target / target_ref)
    return _finite(value, "derived source scale")


def sky_rate_scale_from_magnitudes(sky_ab, reference_sky_ab):
    """Return a photon-rate ratio for same-band sky AB mag per square arcsec.

    Both magnitudes must refer to delivered sky light in the same calibrated
    passband and surface-brightness convention. If the sky spectral shape
    changes, extending a scalar ratio beyond this band needs a color model.
    Multiply only sky-dependent terms by this ratio. Detector dark current
    and read noise are independent of the sky brightness.
    """
    mag = _finite(sky_ab, "sky_ab")
    ref = _finite(reference_sky_ab, "reference_sky_ab")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        value = np.power(10.0, -0.4 * (mag - ref))
    if np.any(value == 0):
        raise ValueError("Sky rate ratio below numerical range")
    return _finite(value, "derived sky scale")
