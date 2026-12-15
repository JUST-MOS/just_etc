"""Lenghu sky selection and projection of ground radiance onto detector pixels."""
from functools import lru_cache
import math
import warnings

import numpy as np
from astropy.io import fits

from .resources import DATA_DIR

ZENITH_DEG = math.degrees(math.acos(1 / 1.2))
MODELS = ('auto', 'lenghu-dark', 'lenghu-half-moon', 'legacy', 'lenghu-dynamic')


def select_reference(model, obs):
    if model in ('legacy', 'lenghu-dynamic'):
        return model
    if model not in MODELS:
        raise ValueError(f'Unknown sky_model {model!r}')
    reference = None
    if abs(obs.zenithangle - ZENITH_DEG) < 0.001:
        if obs.lunarZA > 90:
            reference = 'lenghu-dark'
        elif (abs(obs.lunarZA - 45.) < 0.001 and abs(obs.lunarangle - 60.) < 0.001 and
              min(abs(obs.lunarphase % 1 - q) for q in (0.25, 0.75)) < 1e-6):
            reference = 'lenghu-half-moon'
    if reference and model in ('auto', reference):
        return reference
    if model != 'auto':
        raise ValueError(f'{model} requires its reference airmass and lunar geometry')
    warnings.warn('No Lenghu 4300 m reference at this geometry. Using legacy sky.', UserWarning,
                  stacklevel=3)
    return 'legacy'


@lru_cache(maxsize=2)
def reference_spectrum(model):
    """Vacuum wavelength [nm] and ground radiance [photons/s/m²/µm/arcsec²]."""
    name = {'lenghu-dark': 'DARK', 'lenghu-half-moon': 'HALF_MOON'}[model]
    with fits.open(DATA_DIR / 'sky' / 'lenghu_4300.fits', memmap=False) as h:
        w = h[name].data['lam'].astype(float)
        f = h[name].data['flux'].astype(float)
    w.setflags(write=False)
    f.setflags(write=False)
    return w, f


def pixel_counts(sp, obs, arm, field, seconds):
    """Integrate incident photons and redistribute them using the native instrument LSF."""
    from . import ETC_py_optimized as engine

    if obs.sky_model == 'lenghu-dynamic':
        wave, flux = obs.ground_sky
    else:
        wave, flux = reference_spectrum(obs.sky_model)
    n, dl = int(sp.npix[arm]), sp.dl[arm]
    lo, hi = sp.lmin[arm], sp.lmin[arm] + n * dl
    if lo < wave[0] - 1e-8 or hi > wave[-1] + 1e-8:
        raise ValueError('Lenghu sky covers only 365–925 nm')
    centers = lo + (np.arange(n) + 0.5) * dl
    # Include partial boundary cells for arbitrary detector edges.
    x = np.r_[lo, wave[(wave > lo + 1e-8) & (wave < hi - 1e-8)], hi]
    dx = np.diff(x)
    weights_nm = 0.5 * (np.r_[dx, 0.] + np.r_[0., dx])
    nodes = np.linspace(centers[0], centers[-1], 33)
    trace = np.array([engine.gsFracTrace(sp, obs, arm, w, 1) for w in nodes])
    area = [engine.gsAeff(sp, obs, arm, w, field) for w in centers]
    efl = np.interp(field, np.linspace(0., sp.rfov, 5), sp.EFL[:5])
    radius = sp.fiber_ent_rad / efl * engine.ARCSEC_PER_URAD
    sens = area * np.interp(centers, nodes, trace) * math.pi * radius**2 * seconds
    photons = (np.interp(x, wave, flux) * weights_nm / 1000.) * np.interp(x, centers, sens)
    pos = (x - centers[0]) / dl
    left = np.floor(pos).astype(int)
    frac = pos - left
    raw = np.zeros(n)
    for index, weight in ((left, 1-frac), (left+1, frac)):
        use = (index >= 0) & (index < n)
        raw += np.bincount(index[use], weights=(photons * weight)[use], minlength=n)

    # Each interior input pixel distributes unit total weight. Photons scattered
    # over a detector boundary leave the arm, as in the 4200 m pilot.
    half = 16
    lsf_nodes = np.linspace(centers[0], centers[-1], 5)
    profiles = np.empty((len(lsf_nodes), 2*half+1))
    for w, p in zip(lsf_nodes, profiles):
        engine.gsSpectroDist(sp, obs, arm, w, float(half), 0., len(p), p)
        if not np.all(np.isfinite(p)) or p.min() < -1e-6 or p.sum() <= 0:
            raise ValueError('Invalid JUST sky line-spread function')
        np.maximum(p, 0., out=p)
        p /= p.sum()
    out = np.zeros(n)
    for k in range(-min(half, n-1), min(half, n-1)+1):
        a, b = max(0, -k), min(n, n-k)
        out[a+k:b+k] += raw[a:b] * np.interp(centers[a:b], lsf_nodes, profiles[:, k+half])
    return out
