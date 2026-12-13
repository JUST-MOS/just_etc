"""Ground sky in vacuum nm and photons s^-1 m^-2 micron^-1 arcsec^-2.

Monitor filters are photon responses. Their wavelengths refer to the same
vacuum grid convention as the incident spectrum, before the spectrograph.
"""
from collections.abc import Mapping
from functools import lru_cache
import warnings

from astropy.io import fits

import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator

from .lenghu_sky import ZENITH_DEG
from .resources import DATA_DIR

_AB0 = 3631.e-26 / 6.62607015e-34  # F_nu(0 AB) / h, SI


def _vector(v):
    return np.ma.asarray(v, dtype=float).filled(np.nan)


def _curve(wave, values):
    w, v = _vector(wave), _vector(values)
    if (w.ndim != 1 or w.size < 2 or v.shape != w.shape or
            not np.isfinite(w).all() or not np.isfinite(v).all() or
            w[0] <= 0 or not np.all(np.diff(w) > 0) or (v < 0).any()):
        raise ValueError("Expected aligned finite nonnegative values on an increasing nm grid")
    return w, v


def _band(w, filter_nm, throughput):
    """Linear weights for the AB flux ratio and logarithmic filter centroid.

    Integrate the product of the two piecewise-linear functions exactly on
    their joint knots. In particular retain lines between filter samples.
    """
    x, t = _curve(filter_nm, throughput)
    active = np.flatnonzero(t > 0)
    if not active.size:
        raise ValueError("Empty passband")
    i, j = max(active[0]-1, 0), min(active[-1]+1, len(t)-1)
    x, t = x[i:j+1], t[i:j+1]
    if x[0] < w[0]-1.e-8 or x[-1] > w[-1]+1.e-8:
        raise ValueError("Sky grid must cover the full nonzero filter including its wings")
    nodes = np.union1d(x, w[(w > x[0]) & (w < x[-1])])
    r = np.interp(nodes, x, t)
    dl = np.diff(nodes)
    a, b = r[:-1], r[1:]
    weights = np.zeros_like(nodes)
    weights[:-1] += dl*(2*a+b)/6
    weights[1:] += dl*(a+2*b)/6
    # Pull the quadrature back onto the original sky grid.
    indices = np.searchsorted(w, nodes).clip(1, len(w)-1)
    frac = ((nodes-w[indices-1]) / (w[indices]-w[indices-1])).clip(0., 1.)
    q = (np.bincount(indices-1, weights*(1-frac), minlength=len(w)) +
         np.bincount(indices, weights*frac, minlength=len(w)))
    # Analytic integral of a linear photon response times d(lambda)/lambda.
    u = dl/nodes[:-1]
    ll = np.log1p(u)
    norm = np.sum(a*ll + (b-a)*(1.-ll/u))
    pivot = np.average(np.log(nodes), weights=weights/nodes)
    return q/(1000.*_AB0*norm), pivot


def sky_ab(wave_nm, photons, filter_nm, throughput):
    """Photon-counting AB sky brightness in mag arcsec^-2. Both grids in nm."""
    w, f = _curve(wave_nm, photons)
    q, _ = _band(w, filter_nm, throughput)
    value = np.sum(q*f)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("No positive photon integral in this filter")
    return -2.5*np.log10(value)


def match_photometry(wave_nm, photons, bands):
    """Match calibrated monitor sky magnitudes, returning new photon radiances.

    bands maps names to (vacuum nm, photon response, AB mag arcsec^-2).
    Use one grey gain or solve for log gains at the filter log centroids.
    Interpolate log gain linearly in log wavelength, constant outside the
    outer centroids. All lines within a band inherit this smooth correction.
    Reject missing coverage, degenerate bands and inconsistent constraints.
    """
    w, f = _curve(wave_nm, photons)
    if not isinstance(bands, Mapping) or not bands:
        raise ValueError("Expected one or more calibrated sky bands")
    rows = []
    for x, t, mag in bands.values():
        m = _vector(mag)
        if m.ndim or not np.isfinite(m):
            raise ValueError("Expected a finite scalar sky AB magnitude")
        q, pivot = _band(w, x, t)
        rows.append((pivot, q*f, float(m)))
    rows.sort(key=lambda row: row[0])
    pivots, rates, mags = map(np.asarray, zip(*rows))
    totals = rates.sum(axis=1)
    if (not np.all(np.isfinite(totals) & (totals > 0)) or
            np.any(np.diff(pivots) < 1.e-8)):
        raise ValueError("Missing photons or degenerate monitor filters")
    rates /= totals[:, None]
    target = -.4*np.log(10.)*mags - np.log(totals)
    if np.any(np.abs(target) >= 100.):
        raise ValueError("Sky magnitude outside numerical range")
    basis = np.array([np.interp(np.log(w), pivots, row) for row in np.eye(len(rows))])

    def gain(params):
        return np.exp(np.einsum('i,ij->j', params, basis))

    def residual(params):
        return np.log(np.einsum('ij,j->i', rates, gain(params))) - target

    def jacobian(params):
        weighted = rates*gain(params)
        return np.einsum('ij,kj->ik', weighted, basis) / weighted.sum(axis=1)[:, None]

    fit = least_squares(residual, target, jac=jacobian, bounds=(-100., 100.), gtol=1.e-12)
    if (not fit.success or np.max(np.abs(fit.fun)) > 1.e-8 or
            np.linalg.cond(fit.jac) > 1.e6):
        raise ValueError("Cannot resolve sky colors from these monitor filters")
    out = f*gain(fit.x)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite corrected sky")
    return out


@lru_cache(maxsize=1)
def _components():
    """Load the checked, offline component grid only for the dynamic model."""
    with fits.open(DATA_DIR/'sky'/'lenghu_dynamic.fits', memmap=False) as hdus:
        if (hdus[0].header['PWVGRID'] != '0.5,1.5,3.5' or hdus[0].header['ALT_TGT'] != 4300
                or any(h.verify_checksum() != 1 or h.verify_datasum() != 1 for h in hdus)):
            raise ValueError("Invalid Lenghu dynamic component file")
        data = hdus['COMPONENTS'].data
        result = {k.lower(): data[k].astype(float) for k in data.names}
    for v in result.values():
        v.setflags(write=False)
    return result


def _parameter(name, value, lower, upper):
    v = _vector(value)
    if v.ndim or not lower <= v <= upper or not np.isfinite(v):
        raise ValueError(f"{name} must be finite in [{lower}, {upper}]")
    return float(v)


def _airglow(z, ray, mie, ozone):
    """Relative path and effective extinction, Noll et al. 2012, Eqs. 21–25."""
    h = (1. - .972*np.sin(np.deg2rad(z))**2)**-.5
    logh = np.log10(h)
    tau = (1.669*logh-.146)*ray + (1.732*logh-.318)*mie
    return h*np.exp(-h*tau - ozone/np.cos(np.deg2rad(z)))


def _moon(z, zm, sep, phase, ray, mie, ozone):
    """Relative scattered continuum, adapted from Noll et al. 2012, Eqs. 11–17."""
    x, xm = (1. - .96*np.sin(np.deg2rad([z, zm]))**2)**-.5
    alpha = 360.*abs(phase-.5)
    brightness = 10.**(-.4*(.026*alpha + 4.e-9*alpha**4))
    fr = 10.**5.70*(1.06 + np.cos(np.deg2rad(sep))**2)
    fm = 10.**(7.15-sep/40.)
    scatter = -fr*np.expm1(-x*ray) - fm*np.expm1(-x*mie)
    return brightness*np.exp(-xm*(ray+mie+ozone))*scatter


@lru_cache(maxsize=1)
def _angle_residuals():
    """Calibrate the angular law at the reference geometry only."""
    grid = _components()
    tau = grid['rs'], grid['ms'], grid['o3']
    angles = (15., 22.5, 45., 60., 75.)
    ref = _moon(ZENITH_DEG, 45., 60., .25, *tau)
    residuals = []
    for sep in angles:
        expected = _moon(ZENITH_DEG, 45., sep, .25, *tau) / ref
        measured = grid['moon1'] if sep == 60. else grid[f'sep{int(sep*10)}']
        residuals.append(np.log(measured/grid['moon1']/expected))
    return PchipInterpolator(np.log(angles), residuals, axis=0, extrapolate=False)


def ground_spectrum(*, zenith_angle=ZENITH_DEG, lunar_za=135., lunar_angle=90.,
                    lunar_phase=.25, pwv_mm=1.5, airglow_scale=1., sky_bands=None,
                    angular_model='grid'):
    """Return read-only (vacuum nm, photon radiance) at the ground, 365–925 nm.

    Angles are in degrees. Use 0–60 for the target zenith distance. The
    Moon is either down (ZA >= 90) or at least 10 degrees above the horizon
    with target separation >= 15 degrees. Phase runs from new (0) through
    full (0.5) to new (1). No twilight or cloud model. PWV in [0.5,3.5] mm
    only affects additive sky. airglow_scale scales upper-atmosphere lines
    and continuum together. Optional sky_bands has the match_photometry
    format. Use angular_model='analytic' to omit the default SkyCalc angle
    grid correction. Beyond 75 degrees the correction retains its edge
    value. This site extrapolation needs on-sky validation.
    """
    z = _parameter('zenith_angle', zenith_angle, 0., 60.)
    zm = _parameter('lunar_za', lunar_za, 0., 180.)
    sep = _parameter('lunar_angle', lunar_angle, 0., 180.)
    phase = _parameter('lunar_phase', lunar_phase, 0., 1.)
    water = _parameter('pwv_mm', pwv_mm, .5, 3.5)
    scale = _parameter('airglow_scale', airglow_scale, 0., np.inf)
    if angular_model not in ('grid', 'analytic'):
        raise ValueError("Expected angular_model='grid' or 'analytic'")
    if zm < 90.:
        if zm > 80. or sep < 15. or not abs(z-zm)-1.e-8 <= sep <= z+zm+1.e-8:
            raise ValueError("Inconsistent lunar geometry or outside modeled altitude/separation")
        if sep < 30. or 360.*abs(phase-.5) < 7.:
            warnings.warn("Scattered moonlight near full Moon or below 30 deg separation "
                          "is uncertain", UserWarning, stacklevel=2)

    grid = _components()
    # Anchor interpolation is linear in PWV for log radiance and optical depth.
    i = 0 if water < 1.5 else 1
    t = (water-.5) if i == 0 else (water-1.5)/2.

    def interpolate(name):
        a, b = grid[name+str(i)], grid[name+str(i+1)]
        if t == 0. or t == 1.:
            return a if t == 0. else b
        if name == 'ma':
            return (1.-t)*a + t*b
        return np.exp((1.-t)*np.log(a) + t*np.log(b))

    tau = grid['rs'], grid['ms'], grid['o3']
    air = _airglow(z, *tau) / _airglow(ZENITH_DEG, *tau)
    flux = interpolate('other') + scale*air*interpolate('air')
    if zm < 90.:
        ratio = _moon(z, zm, sep, phase, *tau) / _moon(ZENITH_DEG, 45., 60., .25, *tau)
        if angular_model == 'grid':
            ratio *= np.exp(_angle_residuals()(np.log(min(sep, 75.))))
        flux += ratio*interpolate('moon')
    # Only the differential slant path. Each anchor already includes molecular absorption.
    flux *= np.exp(-interpolate('ma')*(1./np.cos(np.deg2rad(z))-1.2))
    if not np.isfinite(flux).all() or np.any(flux < 0):
        raise ValueError("Invalid dynamic photon radiance")
    if sky_bands is not None:
        flux = match_photometry(grid['lam'], flux, sky_bands)
    flux.setflags(write=False)
    return grid['lam'], flux


def configure(obs, *, pwv_mm, airglow_scale, sky_bands):
    """Compute one sky for all arms and record its geometry and spectral digest."""
    from hashlib import sha256

    obs.ground_sky = ground_spectrum(zenith_angle=obs.zenithangle, lunar_za=obs.lunarZA,
                                     lunar_angle=obs.lunarangle, lunar_phase=obs.lunarphase,
                                     pwv_mm=pwv_mm, airglow_scale=airglow_scale,
                                     sky_bands=sky_bands)
    digest = sha256()
    for array in obs.ground_sky:
        digest.update(array.astype('<f8', copy=False).tobytes())
    meta = dict(SKYANG='grid', SKYZD=float(obs.zenithangle), MOONZA=float(obs.lunarZA),
                MOONSEP=float(obs.lunarangle), MOONPH=float(obs.lunarphase),
                SKYPWV=float(pwv_mm), AG_SCALE=float(airglow_scale),
                NSKYBND=len(sky_bands or {}), SKYHASH=digest.hexdigest())
    for i, (label, (x, response, mag)) in enumerate((sky_bands or {}).items()):
        if not isinstance(label, str) or not label or not label.isascii() or not label.isprintable():
            raise ValueError("Monitor names must be printable ASCII strings")
        meta[f'SKYB{i:02d}'] = label
        meta[f'SKYM{i:02d}'] = float(mag)
    obs.sky_metadata = meta
