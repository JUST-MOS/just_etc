"""Theoretical JUST source projection on a native, linear wavelength grid.

The source is piecewise linear in physical F_lambda. The spectrograph kernel
already integrates over the detector pixel. Split the *incident* spectrum
by phase before redistributing its expected electrons, never its noise.
"""
import numpy as np

from . import ETC_py_optimized as engine


NDIAG = 33
NSUBPIX = 16
_HALF = NDIAG // 2
_N_WAVE = 17


def _phase_weights(wave, model, edges):
    """Integrate linear FLAM against linear phase basis functions in each bin.

    The two endpoint weights of each subinterval preserve both its area and
    first moment. Return (npix, NSUBPIX+1) in FLAM, and complete-bin support.
    An invalid input sample affects both adjacent intervals of nonzero length.
    """
    inside = wave[(wave > edges[0]) & (wave < edges[-1])]
    x = np.union1d(edges, inside)
    y = np.interp(x, wave, model, left=np.nan, right=np.nan)
    cell = np.searchsorted(edges, x[:-1], side="right") - 1
    n = (len(edges) - 1) // NSUBPIX
    bad = ~np.isfinite(y[:-1]) | ~np.isfinite(y[1:])
    valid = np.ones(n, dtype=bool)
    valid[cell[bad] // NSUBPIX] = False
    y[~np.isfinite(y)] = 0.

    # Integral of a product of two linears with endpoint values (a,b) and
    # (c,d) is dx * ((2a+b)c + (a+2b)d) / 6. Use local sums to avoid
    # subtracting large cumulative integrals on either side of a faint line.
    step = (edges[-1] - edges[0]) / n
    scale = np.diff(x) / (6 * step)
    a = scale * (2 * y[:-1] + y[1:])
    b = scale * (y[:-1] + 2 * y[1:])
    width = edges[cell + 1] - edges[cell]
    lo = (x[:-1] - edges[cell]) / width
    hi = (x[1:] - edges[cell]) / width
    weights = np.zeros((n, NSUBPIX + 1))
    left = np.bincount(cell, a * (1 - lo) + b * (1 - hi), minlength=n * NSUBPIX)
    right = np.bincount(cell, a * lo + b * hi, minlength=n * NSUBPIX)
    weights[:, :-1] += left.reshape(n, NSUBPIX)
    weights[:, 1:] += right.reshape(n, NSUBPIX)
    weights[~valid] = 0.
    return weights, valid


def _profiles(sp, obs, arm, centers_nm):
    """Return P(output offset | incident pixel, phase) on a 33-pixel support."""
    nodes = np.linspace(centers_nm[0], centers_nm[-1], _N_WAVE)
    kernels = np.empty((_N_WAVE, NSUBPIX + 1, NDIAG))
    for k, wavelength in enumerate(nodes):
        for p, phase in enumerate(np.linspace(-.5, .5, NSUBPIX + 1)):
            kernel = kernels[k, p]
            engine.gsSpectroDist(sp, obs, arm, wavelength, _HALF + phase,
                                 0., NDIAG, kernel)
    # Default optics have weak negative numerical ringing (~3e-8).
    if (not np.isfinite(kernels).all() or kernels.min() < -1e-6
            or np.max(np.abs(kernels.sum(axis=2) - 1.)) > 1e-4):
        raise ValueError("invalid or truncated JUST LSF on 33-pixel support")
    np.maximum(kernels, 0., out=kernels)
    kernels /= kernels.sum(axis=2, keepdims=True)
    index = np.linspace(0, _N_WAVE - 1, centers_nm.size)
    lower = np.minimum(index.astype(int), _N_WAVE - 2)
    frac = (index - lower)[:, None, None]
    return kernels[lower] * (1 - frac) + kernels[lower + 1] * frac


def project_source(sp, obs, arm, wave, model, response):
    """Project a source in Å and FLAM to expected e⁻ per exposure.

    Interpolate the center responses to the phase nodes before spreading
    electrons. Discard incomplete LSF footprints and light falling off-chip.
    """
    n = int(sp.npix[arm])
    if n <= NDIAG:
        raise ValueError("just_lsf requires more than 33 pixels per arm")
    edges = 10. * (sp.lmin[arm] + sp.dl[arm] * np.arange(n * NSUBPIX + 1) / NSUBPIX)
    weights, supported = _phase_weights(wave, model, edges)
    centers = sp.lmin[arm] + sp.dl[arm] * (np.arange(n) + .5)
    profiles = _profiles(sp, obs, arm, centers)
    # Linear interpolation of response * kernel between adjacent phase
    # nodes. Half a pixel at each end is clamped and falls in the edge mask.
    index = np.arange(n)
    phase_nodes = index[:, None] + np.linspace(-.5, .5, NSUBPIX + 1)
    throughput = np.interp(phase_nodes, index, response)
    incident = np.einsum("jp,jp->j", throughput, weights)
    profiles *= throughput[:, :, None]
    counts = np.einsum("jpk,jp->kj", profiles, weights)
    # A native-grid template specifies one bin mean. Project a constant
    # density inside each bin. This response is independent of the source.
    uniform = np.full(NSUBPIX + 1, 1. / NSUBPIX)
    uniform[[0, -1]] *= .5
    native = np.einsum("jpk,p->kj", profiles, uniform)
    signal = np.zeros(n)
    flat = np.zeros(n)
    resolution = np.zeros_like(native)
    for k, delta in enumerate(range(-_HALF, _HALF + 1)):
        start, stop = max(0, -delta), min(n, n - delta)
        dst = slice(start + delta, stop + delta)
        signal[dst] += counts[k, start:stop]
        flat[dst] += native[k, start:stop]
    # DESI DIA data[h+i-j, j] stores row i, column j. Divide each output
    # by the same flat-field response used for flux and inverse variance.
    for k, delta in enumerate(range(-_HALF, _HALF + 1)):
        start, stop = max(0, -delta), min(n, n - delta)
        denom = flat[start + delta:stop + delta]
        np.divide(native[k, start:stop], denom, out=resolution[k, start:stop],
                  where=denom > 0.)
    supported &= response > 0.
    valid = np.convolve(supported.astype(int), np.ones(NDIAG, dtype=int), "same") == NDIAG
    valid &= np.isfinite(flat) & (flat > 0.)
    return weights.sum(axis=1), signal, valid, flat, resolution, incident
