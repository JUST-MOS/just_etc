"""Checks on an isolated, locally stationary trace, with one CCD read."""
import numpy as np
import pytest


def test_uniform_trace_and_empty_fiber():
    from just_etc.extracted_noise import profile_variance

    # Four CCD pixels per bin. With dark 1, read noise 3 and sky 12,
    # the empty fiber variance is 4*(9+1)+12=52 electrons squared.
    out = profile_variance([0., 4.], 2., 12., [.5, .5], rows=2.,
                           read_noise=3., dark_e=1.)
    np.testing.assert_allclose(out['variance_e2'], [52., 60.])
    np.testing.assert_allclose(out['variance_flux'], [13., 15.])
    np.testing.assert_allclose(out['signal_e'], [0., 8.])
    np.testing.assert_allclose(out['n_eff'], 4.)
    np.testing.assert_allclose(out['snr'], [0., 4./np.sqrt(15.)])


def test_nonuniform_inverse_variance_weights_and_separate_calibration_terms():
    from just_etc.extracted_noise import profile_variance

    # Two independent columns with p=(3/4,1/4) and v=(7,5).
    # Minimum variance is 1/(9/112+1/80)=140/13. A separate sky
    # measurement adds 3 e² only after the extraction.
    out = profile_variance(1., 2., 2., [.75, .25], rows=1., read_noise=2.,
                           sky_fit_var_e2=3.)
    np.testing.assert_allclose(out['variance_e2'], 140./13 + 3.)
    comp = out['components_e2']
    np.testing.assert_allclose(comp['source'], comp['sky'])
    np.testing.assert_allclose(sum(comp.values()), out['variance_e2'])
    assert comp['read'] > 4./.625
    assert comp['sky_fit'] == 3.


def test_pure_poisson_zero_columns_and_zero_noise():
    from just_etc.extracted_noise import profile_variance

    out = profile_variance([2., 0.], 3., 0., [0., .75, .25], rows=1.5, read_noise=0.)
    np.testing.assert_allclose(out['variance_e2'], [6., 0.])
    np.testing.assert_allclose(out['snr'][0], np.sqrt(6.))
    assert np.isnan(out['snr'][1])


@pytest.mark.parametrize('bad', [dict(profile=[.3, .3]), dict(profile=[-1., 2.]),
                                 dict(profile=[]), dict(profile=.5), dict(sky_e=-.5),
                                 dict(rows=0.), dict(read_noise=-2.), dict(dark_e=-1.),
                                 dict(response_e=0.), dict(mean_flux=-1.),
                                 dict(extra_pixel_var_e2=-.1), dict(sky_fit_var_e2=np.inf),
                                 dict(response_e=np.ma.array([1.,1.],mask=[0,1]))])
def test_invalid_calibration_is_not_a_valid_zero(bad):
    from just_etc.extracted_noise import profile_variance

    params = dict(profile=[.4,.6], rows=1., read_noise=2., mean_flux=1.,
                  sky_e=10., response_e=1.)
    with pytest.raises(ValueError):
        profile_variance(**dict(params, **bad))


def test_row_wave_broadcast_and_variable_readout():
    from just_etc.extracted_noise import profile_variance

    # Same uniform sky, different coupling for a point source in the two fibers.
    out = profile_variance([0.,1.,2.], [[1.],[2.]], 4., [.5,.5], rows=1.5,
                           read_noise=[[1.],[2.]], dark_e=1., extra_pixel_var_e2=1.)
    for x in [*out['components_e2'].values(),out['signal_e'],out['n_eff']]:
        assert x.shape == (2,3)
    np.testing.assert_allclose(out['variance_flux'], [[13.,14.,15.],[5.5,6.,6.5]])
