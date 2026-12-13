"""Causal continuum-response calibration from overlapping historical spectra."""
import numpy as np
import pytest


def sample():
    wave = np.arange(4000., 4201., 5.)
    # Grey throughput and a log-linear color. Rows 4–6 cannot train this visit.
    log_color = (wave-4100.)*.0003
    prior = np.tile(2.+(wave-4000.)/100., (7, 1))
    obs = prior*np.exp(log_color)*np.array([.8, .8, 1., 1.25, 50., 60., 70.])[:, None]
    return dict(wave=wave, prior=prior[0]*3, measured=obs, expected=prior,
                nights=[1, 1, 2, 3, 4, 5, 1], fields=[1, 2, 3, 4, 5, 6, 7],
                night=4, field=7, anchor=(4000., 4200.), bin_width=50.)


def test_time_field_exclusion_night_weights_and_color():
    from just_etc.response_transfer import transfer_response
    d = sample()
    r = transfer_response(**d)
    np.testing.assert_array_equal(r['training_nights'], [1, 2, 3])
    np.testing.assert_array_equal(r['used'], [True]*4+[False]*3)
    assert r['grey'] == pytest.approx(1.)
    np.testing.assert_allclose(r['response'], r['color']*d['prior']*r['grey'])
    inside = (d['wave'] >= 4030.) & (d['wave'] <= 4170.)
    np.testing.assert_allclose(np.log(r['color'][inside]), (d['wave'][inside]-4100.)*.0003,
                               atol=2.e-14)
    # Arbitrarily bad held-out data must be completely inert.
    d['measured'][4:] = np.nan
    d['expected'][4:] = 0.
    np.testing.assert_array_equal(transfer_response(**d)['response'], r['response'])


def test_constant_response_and_missing_elements():
    from just_etc.response_transfer import transfer_response
    d = sample()
    d['measured'] = np.ma.array(1.72*d['expected'])
    d['measured'][0, 2] = -1.
    d['measured'][1, 3] = np.ma.masked
    d['expected'][1, 7] = np.nan
    r = transfer_response(**d)
    np.testing.assert_allclose(r['response'], d['prior']*1.72)
    np.testing.assert_allclose(r['color'], 1.)
    assert r['grey'] == pytest.approx(1.72)
    assert r['scatter_log'] == pytest.approx(0., abs=1.e-14)
    d['measured'][:, 10:20] = 0.
    with pytest.raises(ValueError, match='support'):
        transfer_response(**d)


@pytest.mark.parametrize('override', [
    dict(night=1), dict(night=3, min_nights=3), dict(nights=[1, 2]),
    dict(nights=[0, 1, 2, 3, 4, 5, 6]), dict(field=None),
    dict(min_nights=0), dict(bin_width=-1.), dict(bin_width=np.inf),
    dict(anchor=(4000., 4500.)), dict(anchor=(4100., 4100.)),
    dict(wave=[1., 3., 2.]), dict(prior=np.zeros(41)),
    dict(prior=np.ma.masked_all(41)), dict(measured=np.ones((7, 40))),
])
def test_invalid_input_or_short_history(override):
    from just_etc.response_transfer import transfer_response
    with pytest.raises(ValueError):
        transfer_response(**dict(sample(), **override))
