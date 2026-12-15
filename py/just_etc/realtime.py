"""Advisory S/N forecasts for one shutter opening, one target and one arm.

The caller supplies calibrated rates on a fixed extraction grid. Each sample
is known at its timestamp and applies forward in time. This module neither
communicates with hardware nor schedules a future stop.
"""
from bisect import bisect_right
from math import floor
from typing import NamedTuple, Optional

import numpy as np


class RateSample(NamedTuple):
    """Rates on the native wavelength grid, or scalars to broadcast to it.

    timestamp_s is in the same clock as start and advise. source_rate is in
    electrons/s/pixel. Both variance rates are in electrons²/s/pixel and must
    already include their extraction weights. read_variance is the variance
    of a single read, in electrons²/pixel. sky_systematic_rate is an RMS
    amplitude in electrons/s/pixel, fully correlated across time for each
    pixel. valid=False explicitly marks conditions unknown from timestamp_s.
    valid_until_s optionally limits freshness on the same absolute clock.
    For combined sensor products use the earliest input expiry, so a newer
    guider measurement cannot extend the lifetime of an old sky reading.
    """
    timestamp_s: float
    source_rate: object
    source_variance_rate: object
    background_variance_rate: object
    read_variance: object
    sky_systematic_rate: object
    valid: bool = True
    valid_until_s: Optional[float] = None


class Advice(NamedTuple):
    """Current modeled S/N and a conditional estimate to reach the target.

    ready means the modeled S/N meets the threshold now. continue identifies
    the earliest satisfactory future decision on the stated time grid.
    limit means no such decision is available within the allowed shutter
    duration, or the hard duration has been reached with unavailable data.
    hold means data quality or coverage prevents a forecast before that limit.
    Unavailable quantities are None. remaining_s and total_s are durations.
    """
    status: str
    elapsed_s: float
    snr: Optional[float]
    remaining_s: Optional[float]
    total_s: Optional[float]
    reason: str
    decision_step_s: float


def _finite(value, name, positive=False):
    value = float(value)
    if not np.isfinite(value) or (positive and value <= 0):
        raise ValueError("{} must be {}".format(name, "finite and positive" if positive else "finite"))
    return value


class ExposureAdvisor:
    """Median native-pixel S/N in a fixed, inclusive wavelength window.

    For per_sqrt_angstrom each pixel's S/N is divided by sqrt(pixel_width_A)
    before taking the median. valid_mask fixes the denominator of this
    median throughout the exposure. The systematics model assumes full
    temporal correlation, with no wavelength averaging of the noise.

    Call update(sample) for each timestamp, start(open_s) once, and
    advise(now_s) at any time with the same seconds-based clock. Before start,
    a forecast assumes the shutter opens at now_s. A fresh sample can be
    projected for the forecast. Observed history can extend a sample by at
    most max_age_s. A gap of positive duration keeps subsequent history
    unknown until the timeline can be reconstructed from contemporaneous
    data. There is no extrapolation across such a past gap.
    """
    def __init__(self, wavelength_A, pixel_width_A, *, arm, window_A, target_snr,
                 max_exposure_s, max_age_s, snr_unit="per_sqrt_angstrom",
                 decision_step_s=1.0, valid_mask=None):
        if isinstance(arm, bool) or not isinstance(arm, (str, int, np.integer)) or arm == "":
            raise ValueError("arm must identify one arm with a name or integer index")
        self.arm = arm
        grid = np.array(wavelength_A, dtype=float, copy=True)
        if (grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid)) or
                np.any(grid <= 0) or np.any(np.diff(grid) <= 0)):
            raise ValueError("wavelength_A must be one increasing finite positive native arm grid")
        self._shape = grid.shape
        lo, hi = map(float, window_A)
        if not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("window_A must have finite ordered edges")
        self.window_A = (lo, hi)
        selected = (grid >= lo) & (grid <= hi)
        if valid_mask is not None:
            mask = np.asarray(valid_mask)
            if mask.shape != grid.shape or mask.dtype.kind != "b":
                raise ValueError("valid_mask must be a boolean vector on the native arm grid")
            selected &= mask
        if not np.any(selected):
            raise ValueError("window contains no valid pixels in this arm")
        self._selected = selected
        widths = self._pixels(pixel_width_A)
        if not np.all(np.isfinite(widths) & (widths > 0)):
            raise ValueError("pixel_width_A must be finite and positive on the selected pixels")
        if snr_unit not in ("per_sqrt_angstrom", "per_pixel"):
            raise ValueError("snr_unit must be per_sqrt_angstrom or per_pixel")
        self.snr_unit = snr_unit
        self._scale = np.sqrt(widths) if snr_unit == "per_sqrt_angstrom" else np.ones_like(widths)
        self.target_snr = _finite(target_snr, "target_snr", positive=True)
        self.max_exposure_s = _finite(max_exposure_s, "max_exposure_s", positive=True)
        self.max_age_s = _finite(max_age_s, "max_age_s", positive=True)
        self.decision_step_s = _finite(decision_step_s, "decision_step_s", positive=True)
        self._times, self._rates, self._expiry = [], [], []
        self._open = None
        self._latest_advice = None

    def _pixels(self, values):
        a = np.ma.asarray(values, dtype=float)
        if a.ndim and a.shape != self._shape:
            raise ValueError("rate arrays and pixel widths must match the single native arm grid")
        return np.broadcast_to(a.filled(np.nan), self._shape)[self._selected]

    def update(self, sample):
        """Append a sample. Invalid measurements mark the interval unknown.

        A nonfinite or negative rate on a selected pixel invalidates the
        sample. Data outside the fixed mask do not affect the decision.
        Update before calling advise at a new observation time. Duplicate or
        out-of-order samples and samples predating any issued advice are
        rejected. Rebuild a separate timeline for offline late-data analysis.
        """
        t = _finite(sample.timestamp_s, "timestamp_s")
        if self._times and t <= self._times[-1]:
            raise ValueError("sample timestamps must increase strictly")
        if self._latest_advice is not None and t < self._latest_advice:
            raise ValueError("late sample predates issued advice and requires a new offline replay")
        until = t + self.max_age_s
        if sample.valid_until_s is not None:
            until = min(until, _finite(sample.valid_until_s, "valid_until_s"))
        rate = None
        if not isinstance(sample.valid, (bool, np.bool_)):
            raise ValueError("valid must be a scalar boolean quality flag")
        if sample.valid:
            s, p, b, r, k = (self._pixels(v) for v in
                             (sample.source_rate, sample.source_variance_rate, sample.background_variance_rate,
                              sample.read_variance, sample.sky_systematic_rate))
            if (all(np.all(np.isfinite(v) & (v >= 0)) for v in (s, p, b, r, k)) and
                    np.all((s == 0) | (p > 0) | (b > 0) | (r > 0) | (k > 0))):
                rate = (s, p + b, r, k)
        self._times.append(t)
        self._rates.append(rate)
        self._expiry.append(until)

    def start(self, open_s):
        """Record the shutter-open timestamp for this single exposure."""
        if self._open is not None:
            raise ValueError("a single ExposureAdvisor has only one shutter opening")
        self._open = _finite(open_s, "open_s")

    def _median(self, signal, variance, amplitude):
        noise = np.hypot(np.sqrt(variance), amplitude)
        pixel = np.divide(signal, noise, out=np.zeros_like(signal), where=noise > 0)
        return np.median(pixel / self._scale, axis=-1)

    def _predict(self, state, rate, elapsed):
        """Scan each discrete time until the first qualifying median S/N."""
        sig, var, amp = state
        s, v, read, k = rate
        cap, step = self.max_exposure_s, self.decision_step_s
        first, last = floor(elapsed / step) + 1, floor(cap / step)
        # Limit temporary time-by-pixel array size for a large wavelength window.
        batch = max(1, min(1024, 200000 // len(sig)))
        for start in range(first, last + 1, batch):
            totals = np.arange(start, min(start + batch, last + 1), dtype=float) * step
            totals = totals[(totals > elapsed) & (totals < cap)]
            if not totals.size:
                continue
            dt = (totals - elapsed)[:, None]
            snr = self._median(sig + s * dt, read + var + v * dt, amp + k * dt)
            passed = np.flatnonzero(snr >= self.target_snr)
            if passed.size:
                return float(totals[passed[0]])
        dt = cap - elapsed
        if dt > 0 and self._median(sig + s * dt, read + var + v * dt, amp + k * dt) >= self.target_snr:
            return cap
        return None

    def advise(self, now_s):
        """Evaluate now, then future multiples of decision_step_s after opening.

        The cap itself is also checked. A peak entirely between two allowed
        decision times may not qualify. A predicted crossing is conditional
        on unchanged rates and requires fresh telemetry at decision time.
        Previously supplied samples dated after now_s are ignored.
        """
        now = _finite(now_s, "now_s")
        if self._latest_advice is None or now > self._latest_advice:
            self._latest_advice = now
        opened = self._open is not None and now >= self._open
        origin = self._open if opened else now
        elapsed = now - origin

        def report(status, reason, snr=None, total=None):
            return Advice(status, elapsed, snr, None if total is None else total - elapsed,
                          total, reason, self.decision_step_s)

        def unknown(reason):
            if opened and elapsed >= self.max_exposure_s:
                return report("limit", "maximum shutter duration reached with unknown S/N due to " + reason)
            return report("hold", reason)

        i = bisect_right(self._times, origin) - 1
        last = bisect_right(self._times, now) - 1
        if i < 0:
            return unknown("no condition sample at or before the opening or forecast time")
        zeros = np.zeros_like(self._scale)
        signal, variance, amplitude = zeros.copy(), zeros.copy(), zeros.copy()
        read = None
        for j in range(i, last + 1):
            end = now if j == last else self._times[j + 1]
            rate = self._rates[j]
            if rate is None:
                return unknown("invalid rates or missing telemetry on the observed timeline")
            if end > self._expiry[j]:
                return unknown("stale telemetry or uncovered elapsed interval")
            s, v, r, k = rate
            if read is None:
                read = r
            elif not np.array_equal(read, r):
                return unknown("single-read variance changed on the fixed extraction grid")
            dt = end - max(origin, self._times[j])
            signal += s * dt
            variance += v * dt
            amplitude += k * dt
        snr = float(self._median(signal, variance + read, amplitude))
        if elapsed > self.max_exposure_s:
            return report("limit", "shutter duration already exceeds maximum exposure", snr)
        if snr >= self.target_snr:
            return report("ready", "current modeled median S/N meets the target", snr, elapsed)
        total = self._predict((signal, variance, amplitude), self._rates[last], elapsed)
        if total is None:
            return report("limit", "target not reached at any allowed future decision time", snr)
        return report("continue", "first qualifying decision if the latest conditions persist", snr, total)
