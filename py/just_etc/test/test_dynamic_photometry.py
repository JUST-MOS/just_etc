"""Photon surface brightness with irregular filters and narrow sky lines."""
import numpy as np
import pytest


def sky():
    w = np.linspace(365., 925., 56001)
    # AB flat Fnu = 3631 Jy scaled to 22 mag per arcsec^2.
    f = 3631.e-26 / 6.62607015e-34 * 1000. / w * 10.**(-.4*22.)
    return w, f


def test_ab_normalization_and_grey_factor():
    from just_etc.dynamic_sky import sky_ab, match_photometry
    w, f = sky()
    band = ([400., 420., 510., 590.], [0., .65, 1., 0.])
    assert sky_ab(w, f, *band) == pytest.approx(22., abs=1.e-8)
    np.testing.assert_allclose(match_photometry(w, f, {'b': (*band, 21.)}),
                               f*10.**.4, rtol=1.e-8)


def test_integrate_lines_on_native_grid():
    from just_etc.dynamic_sky import sky_ab
    w, f = sky()
    band = ([400., 500., 600.], [0., 1., 0.])
    # Off the coarse filter grid. A triangular line with width 0.02 nm,
    # integral 1 photon/s/m²/arcsec² and mean filter transmission 0.5.
    g = f.copy()
    g[8500] += 100000.
    ref = 3631.e-26 / 6.62607015e-34 * (6*np.log(1.2) - 4*np.log(1.25))
    target = -2.5*np.log10(10**(-.4*22.)+.5/ref)
    assert sky_ab(w, g, *band) == pytest.approx(target, abs=1.e-8)


def test_overlapping_observations_recover_color_and_no_mutation():
    from just_etc.dynamic_sky import sky_ab, match_photometry
    w, f = sky()
    f[32000] *= 2000.
    original = f.copy()
    b = dict(g=([380.,460.,570.],[0.,1.,0.],20.1),
             r=([510.,630.,735.],[0.,1.,0.],21.),
             i=([665.,760.,910.],[0.,1.,0.],20.8))
    corrected = match_photometry(w, f, b)
    for x, t, mag in b.values():
        assert sky_ab(w, corrected, x, t) == pytest.approx(mag, abs=1.e-7)
    assert (corrected>0.).all()
    np.testing.assert_array_equal(f, original)
    np.testing.assert_allclose(corrected, match_photometry(w, f, dict(reversed(list(b.items())))))
    assert corrected[0]/f[0] == pytest.approx(corrected[1]/f[1])


@pytest.mark.parametrize('band', [
    ([320.,370.,380.],[0.,1.,0.]), ([600.,910.,935.],[0.,1.,0.]),
    ([410.,360.],[0.,1.]), ([380.,380.],[1.,0.]), ([400.,410.],[0.,0.]),
    ([400.,410.],[-.5,1.]), ([400.,410.],[np.nan,1.]), ([400.,410.],[1.])])
def test_reject_bad_or_partial_filters(band):
    from just_etc.dynamic_sky import sky_ab
    with pytest.raises(ValueError):
        sky_ab(*sky(), *band)


def test_reject_unidentifiable_or_masked_spectra():
    from just_etc.dynamic_sky import match_photometry, sky_ab
    x,t = [420.,550.],[1.,1.]
    w,f = sky()
    for b in [{}, {'a':(x,t,np.inf)}, {'a':(x,t,20.), 'b':(x,t,21.)}]:
        with pytest.raises(ValueError):
            match_photometry(w,f,b)
    for invalid in [f*0, -f, np.ma.masked_where(w==500.,f)]:
        with pytest.raises(ValueError):
            sky_ab(w,invalid,x,t)
