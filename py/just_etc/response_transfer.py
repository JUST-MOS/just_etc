"""Opt-in, time-ordered calibration of a continuum response on one camera."""
import numpy as np


def _array(data):
    return np.ma.asarray(data, dtype=float).filled(np.nan)


def _identifiers(values, label):
    x = np.asarray(values)
    if (np.ma.is_masked(values) or x.dtype.kind not in 'iu' or (x < 1).any()):
        raise ValueError(f'{label} must be positive integer identifiers')
    return x


def transfer_response(wave, prior, *, measured, expected, nights, fields,
                      night, field, anchor, bin_width, min_nights=3):
    """Predict a camera's response from strictly earlier calibration fields.

    Supply an increasing wavelength array of length W and a positive prior
    response (W,) for the new exposure. The measured and expected arrays
    (N,W) hold reference responses and corresponding physical priors for
    the same camera. Use identical conventions and units for all responses
    (e.g. electrons per Angstrom per unit incident flux density). Include
    exposure time and point-source coupling once in each prediction.
    The wavelength limits in anchor and the bin_width use the units of wave.

    nights and fields are positive integer IDs (N,), with chronological
    nights. Exclude the target field and all nights at or after night. For
    each retained exposure, take the median log ratio over anchor as grey
    offset and the remaining median residual in each wavelength bin as
    color. Give nights equal weight after aggregating repeated exposures.
    Interpolate in log response, hold end values at the edge, and center
    the correction over anchor so the grey factor retains its meaning.

    Return response (W,), multiplicative grey and color (W,), training_nights,
    the row selection used, and scatter_log (1.4826 times the median absolute
    deviation of nightly grey offsets). This scatter is descriptive and does
    not estimate forecast uncertainty or wavelength covariance.

    Masked, nonpositive and nonfinite reference samples are invalid. Require
    at least half the samples in the anchor and in every spectral bin in
    each selected row. Bad inputs or insufficient support raise ValueError.
    This estimator is for a smooth continuum, not narrow lines or sky flux.
    """
    w, p = _array(wave), _array(prior)
    ref, model = _array(measured), _array(expected)
    n, f = _identifiers(nights, 'nights'), _identifiers(fields, 'fields')
    t, obj = _identifiers(night, 'night'), _identifiers(field, 'field')
    if (w.ndim != 1 or len(w) < 2 or not np.isfinite(w).all() or
            np.any(np.diff(w) <= 0) or p.shape != w.shape or
            not np.all(np.isfinite(p) & (p > 0))):
        raise ValueError('Invalid wavelengths or target response')
    if (n.ndim != 1 or f.shape != n.shape or t.ndim or obj.ndim or
            model.shape != (n.size, w.size) or ref.shape != model.shape):
        raise ValueError('Expected matching response rows and identifiers')
    limits = _array(anchor)
    if (limits.shape != (2,) or not w[0] <= limits[0] < limits[1] <= w[-1] or
            not np.isscalar(bin_width) or not np.isfinite(bin_width) or bin_width <= 0 or
            not isinstance(min_nights, (int, np.integer)) or min_nights < 1):
        raise ValueError('Invalid anchor, bin width or minimum number of nights')
    used = (n < t) & (f != obj)
    unique = np.unique(n[used])
    if len(unique) < min_nights:
        raise ValueError('Insufficient prior nights on independent fields')
    ref, model = ref[used], model[used]
    valid = np.isfinite(ref) & np.isfinite(model) & (ref > 0.) & (model > 0.)
    offset = np.full_like(ref, np.nan)
    offset[valid] = np.log(ref[valid]) - np.log(model[valid])

    def center(values, mask):
        if not mask.any() or (valid[:, mask].mean(axis=1) < .5).any():
            raise ValueError('Insufficient spectral support')
        return np.nanmedian(values[:, mask], axis=1)

    def nightly(values):
        return np.stack([np.median(values[n[used] == k], axis=0) for k in unique])

    band = (w >= limits[0]) & (w <= limits[1])
    grey = center(offset, band)
    residual = offset - grey[:, None]
    if bin_width < (w[-1]-w[0])/len(w):
        raise ValueError('Insufficient sampling support for requested bins')
    size = int(np.ceil((w[-1]-w[0])/bin_width))
    index = np.minimum(((w-w[0])/bin_width).astype(int), size-1)
    x, y = [], []
    for i in range(size):
        choose = index == i
        y.append(center(residual, choose))
        x.append(np.median(w[choose]))
    curve = np.interp(w, x, np.median(nightly(np.stack(y, axis=1)), axis=0))
    color = np.exp(curve - np.median(curve[band]))
    shifts = nightly(grey)
    value = np.median(shifts)
    scale = np.exp(value)
    response = p*scale*color
    if not np.all(np.isfinite(response) & (response > 0)):
        raise ValueError('Nonphysical transferred response')
    return dict(response=response, grey=scale, color=color,
                scatter_log=1.4826*np.median(np.abs(shifts-value)),
                training_nights=unique, used=used)
