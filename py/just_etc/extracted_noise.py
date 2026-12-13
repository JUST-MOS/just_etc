"""Expected diagonal noise of locally stationary, optimally extracted spectra."""
import numpy as np


def _physical(name, value, *, positive=False):
    x = np.ma.asarray(value, dtype=float).filled(np.nan)
    if not np.all(np.isfinite(x) & (x > 0. if positive else x >= 0.)):
        raise ValueError(f"Invalid {name}, expected finite "
                         + ("positive" if positive else "nonnegative") + " values")
    return x


def profile_variance(mean_flux, response_e, sky_e, profile, *, rows, read_noise,
                     dark_e=0., extra_pixel_var_e2=0., sky_fit_var_e2=0.):
    """Return a one-exposure electron budget for an isolated continuum trace.

    The last axis of profile contains fractions of a unit source in each
    spatial column, summed over dispersion. The profile also describes the
    dispersed sky in that fiber. rows is the number of CCD rows per output
    wavelength bin and can be nonintegral. The other axes broadcast against
    mean_flux in calibrated flux units, response_e in electrons per flux
    unit per bin, sky_e in electrons per bin, read_noise in RMS electrons per
    CCD pixel and dark_e in electrons per CCD pixel per exposure.

    Supply response_e and sky_e after their respective throughput losses.
    Pre-extraction extra_pixel_var_e2 is per CCD pixel. Independent
    sky_fit_var_e2 is per extracted bin, after weighting. Supply any
    additional flat or calibration uncertainties separately. The returned
    variance_e2 is the sum of components_e2. variance_flux divides this by
    response_e squared. n_eff is the effective detector area in pixels at
    this illumination. S/N is per bin and undefined at zero total variance.

    Assumes a smooth continuum, independent CCD errors, constant local
    dispersion and uniform detector noise across the trace. No neighbor
    overlap, line gradients or inter-bin covariance. Select valid bins
    first. Nonphysical, nonfinite or masked inputs raise ValueError.
    """
    p = _physical("profile", profile)
    if (p.ndim == 0 or p.shape[-1] == 0 or
            not np.allclose(p.sum(axis=-1), 1., rtol=1.e-6, atol=0.)):
        raise ValueError("Spatial profile must sum to one along its last axis")
    p = p / p.sum(axis=-1, keepdims=True)
    flux, gain, sky, nrow, read, dark, extra, fit, _ = np.broadcast_arrays(
        _physical("mean_flux", mean_flux), _physical("response_e", response_e, positive=True),
        _physical("sky_e", sky_e), _physical("rows", rows, positive=True),
        _physical("read_noise", read_noise), _physical("dark_e", dark_e),
        _physical("extra_pixel_var_e2", extra_pixel_var_e2),
        _physical("sky_fit_var_e2", sky_fit_var_e2), p[..., 0])
    signal = flux*gain
    pixel = read**2 + dark + extra
    v = (signal + sky)[..., None]*p + (nrow*pixel)[..., None]
    # Minimum-variance weights with unit response. At exactly zero noise
    # use the uniform detector-noise limit. Empty columns carry no weight.
    w = np.divide(p, v, out=np.broadcast_to(p, v.shape).copy(), where=v > 0.)
    w /= np.sum(p*w, axis=-1, keepdims=True)
    shot = np.sum(p*w**2, axis=-1)
    area = nrow*np.sum(w**2, axis=-1)
    components = dict(source=signal*shot, sky=sky*shot, read=area*read**2,
                      dark=area*dark, extra_pixel=area*extra, sky_fit=fit)
    variance = sum(components.values())
    snr = np.divide(signal, np.sqrt(variance), out=np.full_like(variance, np.nan),
                    where=variance > 0.)
    return dict(variance_e2=variance, variance_flux=variance/gain**2,
                n_eff=area, signal_e=signal, components_e2=components, snr=snr)
