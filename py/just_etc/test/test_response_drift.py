"""Synthetic identifiability, prediction and boundary checks."""
import numpy as np
import pytest

from just_etc.response_drift import (
    split_log_response, paired_extinction, differential_history,
)


def sample():
    wave = np.array([3800., 4000., 4500., 5000., 5500.])
    x = 6500. / wave - 1.
    extra = .1 + .6 * (x - x[1:].mean())
    t = np.array([[1.04, .4], [.99, .7], [1., .6], [1.01, .8]])
    offset = np.array([.02, -.01, -.01])
    y = (np.arange(4.)[:, None, None, None] / 10 + offset[None, None, :, None]
         + np.minimum(np.log(t), 0.)[:, :, None, None] * extra)
    return wave, extra, t, y


def fit(w, t, y):
    return paired_extinction(w, y, t, anchor=(4000., 5500.), reference=6500.)


def test_separate_common_from_relative_even_with_variable_gray():
    _, _, _, y = sample()
    common, delta = split_log_response(y)
    assert common.shape == (4, 2, 5)
    np.testing.assert_allclose(common[..., None, :] + delta, y)
    np.testing.assert_allclose(delta.sum(axis=-2), 0., atol=1.e-15)
    np.testing.assert_allclose(delta[..., 0, :], .02)
    shifted = y + .17
    np.testing.assert_allclose(split_log_response(shifted)[1], delta)
    np.testing.assert_allclose(split_log_response(shifted)[0], common + .17)


def test_extinction_is_extra_to_gray_and_robust_to_one_bad_night():
    w, extra, t, y = sample()
    y[-1, 1] += 9.
    f = fit(w, t, y)
    np.testing.assert_allclose((f.gray, f.slope), (.1, .6))
    np.testing.assert_allclose(f.coefficient, extra)
    np.testing.assert_allclose(f.factor(1.1), 1.)
    np.testing.assert_allclose(f.factor(.6), .6**extra)
    assert f.factor(t).shape == (4, 2, 5)
    np.testing.assert_allclose(fit(w, t, 0*y).factor(.4), 1.)
    np.testing.assert_allclose(fit(w, t, -y).factor(.6), .6**(-extra))
    np.testing.assert_allclose(fit(w, t, np.repeat(y, 2, axis=2)).coefficient, extra)


def test_drift_recovers_last_state_and_relaxes_to_long_term():
    y = np.array([[-.01, 0., .01], [-.02, 0., .02], [-.04, 0., .04]])[:, :, None]
    mjd = np.array([60000., 60010., 60020.])
    state = differential_history(mjd, y + 3., target_mjd=60030., timescale=10.)
    recent = np.average(y, axis=0, weights=np.exp([-2., -1., 0.]))
    np.testing.assert_allclose(state.static, y.mean(axis=0), atol=1.e-14)
    np.testing.assert_allclose(state.forecast, y.mean(axis=0)+(recent-y.mean(axis=0))/np.e,
                               atol=1.e-14)
    np.testing.assert_allclose(state.forecast.sum(axis=0), 0., atol=1.e-14)
    later = differential_history(mjd, y, target_mjd=62000., timescale=10.)
    np.testing.assert_allclose(later.forecast, state.static, atol=1.e-14)


@pytest.mark.parametrize("ts,target,scale", [
    ([1, 3, 2], 5, 1), ([1, 1, 2], 3, 1), ([1, 2, 3], 3, 2), ([1, 2, 3], 2, 3),
    ([1, 2, 3], 5, 0), ([1, 2, 3], 5, np.inf), ([1, 2], 5, 1),
    ([1, 2, 3], np.nan, 1), ([1, 2, np.nan], 8, 1),
])
def test_invalid_history(ts, target, scale):
    with pytest.raises(ValueError):
        differential_history(ts, np.zeros((3, 3, 5)), target_mjd=target, timescale=scale)


@pytest.mark.parametrize("bad", [0., -1., np.nan, np.inf, np.ma.masked])
def test_invalid_transparency_and_missing_data(bad):
    w, _, t, y = sample()
    with pytest.raises(ValueError):
        fit(w, t, y).factor(bad)
    with pytest.raises(ValueError):
        fit(w, t[:, ::-1], y)
    with pytest.raises(ValueError):
        fit(w, np.ones_like(t), y)
    with pytest.raises(ValueError):
        fit(w, t, np.ma.masked_equal(y, y[0, 0, 0, 0]))
    with pytest.raises(ValueError):
        split_log_response(y[:, :, :1])
    with pytest.raises(ValueError):
        fit(w[::-1], t, y)
    with pytest.raises(ValueError):
        fit(w, t[:2], y[:2])

