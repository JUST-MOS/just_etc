"""JUST reference seconds for a fixed target, arm, window and S/N unit."""
from typing import NamedTuple, Optional

import numpy as np
from scipy.optimize import brentq

from .realtime_adapter import WindowReference


class DepthResult(NamedTuple):
    """An inversion status and the unique reference exposure, when available."""
    status: str
    seconds: Optional[float]


def _nonnegative(value, name):
    if np.ndim(value) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite nonnegative scalar")
    v = float(value)
    if not np.isfinite(v) or v < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return v


class ReferenceDepth:
    """Invert the median native-pixel S/N under one fixed JUST reference.

    For positive exposure t, each pixel contributes s*t divided by
    sqrt(R + V*t + (K*t)²). R is one read variance, V is the combined source
    and background shot-variance rate, and K is the temporally correlated
    sky amplitude rate. The optional per-√Å scaling precedes the median.
    All factors are held at their native reference values. This quantity
    is meaningful only for the same target, window, mask and unit.
    """
    def __init__(self, reference, snr_unit="per_sqrt_angstrom"):
        if not isinstance(reference, WindowReference):
            raise TypeError("reference must be a calibrated WindowReference")
        if snr_unit not in ("per_sqrt_angstrom", "per_pixel"):
            raise ValueError("snr_unit must be per_sqrt_angstrom or per_pixel")
        self.arm, self.window_A, self.snr_unit = reference.arm, reference.window_A, snr_unit
        mask = np.asarray(reference.valid_mask)
        wave = np.asarray(reference.wavelength_A)
        if mask.dtype.kind != "b" or mask.ndim != 1 or mask.shape != wave.shape:
            raise ValueError("reference valid_mask must be a boolean vector matching wavelength_A")
        mask = mask & (wave >= self.window_A[0]) & (wave <= self.window_A[1])
        if not mask.any():
            raise ValueError("no valid native pixels in the selected window")
        def pixels(values):
            v = np.broadcast_to(np.asarray(values, dtype=float), mask.shape)[mask]
            if np.any(~np.isfinite(v)) or np.any(v < 0):
                raise ValueError("a selected native pixel has invalid rates or width")
            return v
        width = pixels(reference.pixel_width_A)
        if np.any(width <= 0):
            raise ValueError("selected pixel widths must be positive")
        rate = reference.sample(0., source_factor=1., sky_factor=1.)
        self._s = pixels(rate.source_rate)
        self._r = pixels(rate.read_variance)
        self._v = pixels(rate.source_variance_rate) + pixels(rate.background_variance_rate)
        self._k = pixels(rate.sky_systematic_rate)
        self._scale = np.sqrt(width) if snr_unit == "per_sqrt_angstrom" else np.ones_like(width)
        if np.any((self._s > 0) & (self._r == 0) & (self._v == 0) & (self._k == 0)):
            raise ValueError("a positive-signal pixel has no noise model")
        self._rising = (self._s > 0) & ((self._r > 0) | (self._v > 0))
        positive = self._s > 0
        ceiling = np.zeros_like(self._s)
        ceiling[positive & (self._k == 0)] = np.inf
        sky = positive & (self._k > 0)
        ceiling[sky] = (self._s[sky] / self._k[sky]) / self._scale[sky]
        self.asymptotic_snr = float(np.median(ceiling))
        self._floor = np.where(self._rising, 0., ceiling)
        self._fixed = np.sort(self._floor[~self._rising])
        self._right_limit = float(np.median(self._floor))

    def snr_at(self, seconds):
        """Return the reference median S/N for one exposure of seconds."""
        t = _nonnegative(seconds, "seconds")
        if t == 0:
            return 0.
        pixel = self._floor.copy()
        q = self._rising
        # Match the online advisor's arithmetic at ordinary shutter times so
        # a round-off difference cannot shift an exact target by a grid step.
        s, r, v, k = self._s[q], self._r[q], self._v[q], self._k[q]
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            signal, noise = s*t, np.hypot(np.sqrt(r + v*t), k*t)
            score = signal/noise
            fallback = ~np.isfinite(signal) | ~np.isfinite(noise) | (noise == 0)
            if np.any(fallback):
                m = fallback
                sigma = np.hypot(np.hypot(np.sqrt(r[m])/t, np.sqrt(v[m])/np.sqrt(t)), k[m])
                score[m] = s[m]/sigma
            pixel[q] = score / self._scale[q]
        return float(np.median(pixel))

    def _rank_interval(self, level, rank):
        """Open time interval where this order statistic is a constant pixel."""
        n = int(self._rising.sum())
        below = np.searchsorted(self._fixed, level, side="left")
        through = np.searchsorted(self._fixed, level, side="right")
        # Increasing pixels cross a fixed level at most once. For the given
        # rank to select a fixed pixel, the crossing count must be in [lo,hi].
        lo, hi = n + below - rank, n + through - rank - 1
        if hi < 0 or lo > n:
            return np.inf, 0.
        crossing = np.zeros(n)
        if level > 0:
            q = self._rising
            signal = self._s[q] / self._scale[q] / level
            slope = (signal - self._k[q]) * (signal + self._k[q])
            ok = slope > 0
            crossing.fill(np.inf)
            v, r, a = self._v[q][ok], self._r[q][ok], slope[ok]
            crossing[ok] = (v + np.hypot(v, 2*np.sqrt(r)*np.sqrt(a))) / (2*a)
            crossing.sort()
        return (0. if lo <= 0 else crossing[lo-1], np.inf if hi >= n else crossing[hi])

    def _plateau_start(self, target):
        # An odd median is flat only when its middle pixel is constant. For
        # even N both middle pixels must be constant and adjacent in value.
        n = len(self._s)
        left, right = (n-1)//2, n//2
        if left == right:
            if not np.any(self._fixed == target):
                return None
            pairs = [(target, target)]
        else:
            f = self._fixed
            matches = (f[:-1] + f[1:])/2 == target
            pairs = zip(f[:-1][matches], f[1:][matches])
        for a, b in set(pairs):
            al, ah = self._rank_interval(a, left)
            bl, bh = self._rank_interval(b, right)
            if max(al, bl) < min(ah, bh):
                return max(al, bl)
        return None

    def invert(self, snr, *, max_reference_s):
        """Return DepthResult(status, seconds) for a bounded inversion.

        ok includes the convention that zero S/N maps to zero seconds.
        missing denotes None or nonfinite measured S/N. above_bound means
        the requested value is beyond the specified search duration.
        unreachable denotes a value outside the range of this reference.
        asymptotic marks a ceiling attained only at infinite exposure.
        nonunique marks a positive plateau with multiple reference times.
        Negative measurements and invalid exposure bounds raise ValueError.
        """
        cap = _nonnegative(max_reference_s, "max_reference_s")
        if snr is None:
            return DepthResult("missing", None)
        if np.ndim(snr) or isinstance(snr, (bool, np.bool_)):
            raise ValueError("snr must be a nonnegative scalar or None")
        y = float(snr)
        if not np.isfinite(y):
            return DepthResult("missing", None)
        y = _nonnegative(y, "snr")
        if y == 0:
            return DepthResult("ok", 0.)
        if y < self._right_limit or y > self.asymptotic_snr:
            return DepthResult("unreachable", None)
        plateau = self._plateau_start(y)
        if plateau is not None:
            status = "nonunique" if cap >= plateau and cap > 0 else "above_bound"
            return DepthResult(status, None)
        if y == self.asymptotic_snr:
            return DepthResult("asymptotic", None)
        if y == self._right_limit:
            return DepthResult("unreachable", None)
        at_cap = self.snr_at(cap)
        if at_cap < y:
            return DepthResult("above_bound", None)
        if at_cap == y:
            return DepthResult("ok", cap)
        # The median is continuous on t>0, with right limit known at zero.
        def residual(t):
            return (self._right_limit if t == 0 else self.snr_at(t)) - y
        sec = brentq(residual, 0., cap, xtol=np.nextafter(0., 1.), rtol=8*np.finfo(float).eps,
                     maxiter=2048)
        return DepthResult("ok", float(sec))

    def seconds_for_snr(self, snr, *, max_reference_s):
        """Return unique JUST reference seconds, or None (see invert for status)."""
        return self.invert(snr, max_reference_s=max_reference_s).seconds
