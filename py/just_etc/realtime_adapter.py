"""Convert a static, native JUST ETC window into inputs for one open shutter.

The input photometry and its point/galaxy coupling belong to the reference
scene. Telemetry factors are dimensionless changes relative to that same
scene. Both are gray across the selected arm. The sky factor applies across
the *whole* arm because diffuse stray light depends on its mean sky level.
A different sky spectrum, source colour or instrumental configuration needs
a new reference (or new independently calibrated spectral rates).

The native one-dimensional ETC supplies diagonal per-pixel variances. It
provides no interpixel covariance. Its systematic sky residual is correlated
in time within one exposure, so the advisor integrates its amplitude before
squaring. This adapter does no resampling, smoothing, or wavelength coaddition.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from . import ETC_py_optimized as engine
from .just_etc_api import JUSTExposureTimeCalculator
from .realtime import RateSample


@dataclass(frozen=True)
class WindowReference:
    """Reference electron budget on the original pixels within a closed Å window.

    Source and systematic rates are e⁻/s per native pixel, the four named
    photon/detector variance rates are e⁻²/s per pixel, and read_variance
    is e⁻²/pixel for one detector read. source_variance_rate already includes
    the detector sample factor. sky_variance_rate is the photon term alone;
    stray_variance_rate is the spatially diffuse arm-wide sky contribution.
    valid_mask follows the native static mask. Supported zero-flux pixels
    retain the sky and detector budget.
    """

    arm: int
    window_A: tuple
    wavelength_A: np.ndarray
    pixel_width_A: np.ndarray
    valid_mask: np.ndarray
    sample_factor: float
    source_rate: np.ndarray
    source_variance_rate: np.ndarray
    sky_variance_rate: np.ndarray
    stray_variance_rate: np.ndarray
    dark_variance_rate: np.ndarray
    read_variance: np.ndarray
    sky_systematic_rate: np.ndarray

    def sample(self, timestamp_s, *, source_factor=1., sky_factor=1., valid=True, valid_until_s=None):
        """Build a RateSample, scaling the in-fiber source and detected sky once.

        source_factor includes whatever throughput or fiber-loss correction
        has already been derived relative to the reference source. sky_factor
        is the relative *detected* sky electron rate, including the departure
        from the reference sky in the selected arm. Dark current and read noise
        are unchanged. Valid telemetry can have a zero source or sky factor.
        valid_until_s optionally carries the absolute expiry of the oldest
        constituent measurement through to the exposure advisor.
        """
        if not isinstance(valid, (bool, np.bool_)):
            raise ValueError("valid must be a boolean quality flag")
        if not valid:
            # Outages may have no calibrated rates. Unknown values must not
            # silently enter an exposure as either good data or a zero sky.
            return RateSample(timestamp_s=timestamp_s, source_rate=np.nan,
                              source_variance_rate=np.nan, background_variance_rate=np.nan,
                              read_variance=self.read_variance, sky_systematic_rate=np.nan,
                              valid=False, valid_until_s=valid_until_s)
        a = _factor(source_factor, "source_factor")
        b = _factor(sky_factor, "sky_factor")
        return RateSample(
            timestamp_s=timestamp_s, source_rate=a*self.source_rate,
            source_variance_rate=a*self.source_variance_rate,
            background_variance_rate=b*(self.sky_variance_rate+self.stray_variance_rate)+self.dark_variance_rate,
            read_variance=self.read_variance, sky_systematic_rate=b*self.sky_systematic_rate,
            valid=valid, valid_until_s=valid_until_s,
        )


def _factor(value, name):
    a = np.asarray(value)
    if a.ndim != 0 or a.dtype.kind not in "iuf" or not np.isfinite(a) or a < 0:
        raise ValueError(f"{name} must be a finite nonnegative scalar")
    return float(a)


def _readonly(arr):
    a = np.array(arr, copy=True)
    a.setflags(write=False)
    return a


def build_reference(calculator, wave_aa, flux_flam, *, arm, window_A,
                    galaxy_profile=None, offset_angle_deg=0.):
    """Compute a one-second JUST ETC budget for an arm and inclusive Å limits.

    Uses the source and static-noise physics of compute_snr(n_exp=1) on its
    native grid. wave_aa and flux_flam give a finite sampled source spectrum
    in Å and erg/s/cm²/Å. Pass the same galaxy_profile and offset_angle_deg
    as for the static reference calculation. A subclass with a custom source
    atmospheric transmission is supported. An alternative noise kernel needs
    its own variance decomposition; an integrated variance cannot determine
    how its independent parts change with the sky.
    """
    if not isinstance(calculator, JUSTExposureTimeCalculator):
        raise TypeError("calculator must be a JUSTExposureTimeCalculator")
    if getattr(calculator._arm_noise, "__func__", None) is not JUSTExposureTimeCalculator._arm_noise:
        raise ValueError("custom _arm_noise requires an explicit component decomposition")
    sp = calculator._spectro
    if isinstance(arm, (bool, np.bool_)) or not isinstance(arm, Integral) or not 0 <= arm < sp.N_arms:
        raise ValueError("arm must be a valid native arm index")
    arm = int(arm)
    w = np.ma.asarray(wave_aa, dtype=float).filled(np.nan)
    f = np.ma.asarray(flux_flam, dtype=float).filled(np.nan)
    if (w.ndim != 1 or f.shape != w.shape or len(w) < 2 or not np.all(np.isfinite(w))
            or np.any(np.diff(w) <= 0) or not np.all(np.isfinite(f))):
        raise ValueError("expected finite, wavelength-ordered one-dimensional input spectrum")
    limits = np.asarray(window_A, dtype=float)
    if limits.shape != (2,) or not np.all(np.isfinite(limits)) or limits[0] > limits[1]:
        raise ValueError("window_A must contain ordered finite wavelength limits in Angstroms")
    nominal = calculator.compute_snr(w, f, t_exp=1., n_exp=1, galaxy_profile=galaxy_profile,
                                     offset_angle_deg=offset_angle_deg)[arm]
    centers = np.asarray(nominal["wave_aa"])
    window = (centers >= limits[0]) & (centers <= limits[1])
    native_valid = nominal["valid_mask"]
    if not (window & native_valid).any():
        raise ValueError("window has no valid native source pixels")
    # The engine returns pre-dark/pre-read sky electrons *without* its sampling
    # factor. Evaluate the arm before cropping so both non-local terms are exact.
    bg_total, sky, sf = engine.gsGetNoise(sp, calculator._make_obs(), arm,
                                          calculator._obs_params["field_angle"], 1., 0)
    sky = np.asarray(sky, dtype=float)
    sky_var = sf * sky
    stray = np.full_like(sky, sf*sp.diffuse_stray*np.mean(sky)*sp.width[arm]*sp.pix[arm]/sp.sep[arm])
    dark = np.full_like(sky, sf*sp.dark[arm]*sp.width[arm])
    read = np.full_like(sky, sp.read[arm]**2*sp.width[arm])
    max_sky = np.maximum.reduce([np.r_[sky[0], sky[:-1]], sky, np.r_[sky[1:], sky[-1]]])
    sys_amp = sp.sysfrac*max_sky
    src = nominal["signal"]
    components = (src, sf*src, sky_var, stray, dark, read, sys_amp)
    if any(np.any(~np.isfinite(x[window])) or np.any(x[window] < 0) for x in components):
        raise ValueError("nonfinite or negative native electron budget")
    reconstructed_bg = sky_var+stray+dark+read+sys_amp**2
    valid = window & native_valid
    if (not np.allclose(bg_total[window], reconstructed_bg[window], rtol=2e-12, atol=1e-12)
            or not np.allclose(nominal["noise_var"][valid], (sf*src+reconstructed_bg)[valid],
                               rtol=2e-12, atol=1e-12)):
        raise ValueError("native static noise does not match the component decomposition")
    # Keep the grid positions of unsupported source samples. Zero their budgets
    # as in compute_snr and use the same validity mask in the exposure advisor.
    arrays = [_readonly(np.where(native_valid[window], x[window], 0.)) for x in components]
    return WindowReference(arm, tuple(limits.tolist()), _readonly(centers[window]),
                           _readonly(np.full(window.sum(), 10.*sp.dl[arm])),
                           _readonly(native_valid[window]), float(sf), *arrays)
