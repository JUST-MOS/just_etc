import numpy as np
import pytest

from just_etc.realtime_photometry import fiber_signal_scale, sky_rate_scale_from_magnitudes


def test_total_and_aperture_guide_photometry_agree():
    # Same transparency and target, measured with total or small-aperture guides.
    a = fiber_signal_scale(.8, target_fraction=.2, target_reference_fraction=.25)
    b = fiber_signal_scale(.8*.60/.75, target_fraction=.2, target_reference_fraction=.25,
                           guide_fraction=.60, guide_reference_fraction=.75)
    np.testing.assert_allclose([a,b], [.64,.64])
    # For an identical point target and guide aperture the measured ratio suffices.
    assert fiber_signal_scale(.76, target_fraction=.6, target_reference_fraction=.8,
                              guide_fraction=.6, guide_reference_fraction=.8) == pytest.approx(.76)


def test_sky_brightness_sign_and_reference():
    np.testing.assert_allclose(sky_rate_scale_from_magnitudes([20,21,22],21),
                               [10**.4,1,10**(-.4)])
    np.testing.assert_allclose(fiber_signal_scale(.5, target_fraction=[0,.3],
                                                  target_reference_fraction=.3),[0,.5])


@pytest.mark.parametrize("options", [
    dict(guide_rate_ratio=-1),dict(target_fraction=1.1),dict(guide_fraction=0),
    dict(target_reference_fraction=0),dict(guide_reference_fraction=np.nan)])
def test_invalid_measurement_rejected(options):
    pars=dict(guide_rate_ratio=1,target_fraction=.2,target_reference_fraction=.3)
    pars.update(options)
    with pytest.raises(ValueError):
        fiber_signal_scale(**pars)


def test_invalid_sky_rejected():
    for mag in [np.nan, np.inf, -1.e4, 1.e4]:
        with pytest.raises(ValueError):
            sky_rate_scale_from_magnitudes(mag,21)
