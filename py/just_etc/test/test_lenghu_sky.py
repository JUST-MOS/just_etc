from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from just_etc import JUSTExposureTimeCalculator, ETC_py_optimized as engine, lenghu_sky
from just_etc.resources import DATA_DIR


def test_fixed_skies_and_legacy_selection():
    calc = JUSTExposureTimeCalculator()
    assert calc._make_obs().sky_model == 'lenghu-dark'
    calc.set_obs_conditions(sky_model='lenghu-half-moon')
    assert calc._make_obs().sky_model == 'lenghu-half-moon'
    calc.set_obs_conditions(lunar_angle=75.)
    with pytest.raises(ValueError, match='geometry'):
        calc._make_obs()
    calc.set_obs_conditions(sky_model='auto')
    with pytest.warns(UserWarning, match='legacy'):
        assert calc._make_obs().sky_model == 'legacy'
    calc.set_obs_conditions(skytype_hex='00000')
    obs = calc._make_obs()
    assert obs.sky_model == 'legacy' and obs.skytype == 0 and obs.zenithangle == 45.
    other = JUSTExposureTimeCalculator(spec_file=DATA_DIR / 'DESI.spec.dat')
    assert other._make_obs().sky_model == 'legacy'


def test_model_tables_and_normalization():
    with fits.open(DATA_DIR / 'sky' / 'lenghu_4300.fits', checksum=True) as h:
        assert all(ext.verify_checksum() == 1 for ext in h)
        assert h[0].header['ALT_TGT'] == 4300
        assert h[0].header['SCALE'] == pytest.approx(0.835010436457, rel=1e-10)
        for name in ('DARK', 'HALF_MOON'):
            w, f = h[name].data['lam'], h[name].data['flux']
            np.testing.assert_allclose(np.diff(w), 0.01, rtol=0, atol=1e-9)
            np.testing.assert_allclose(w[[0, -1]], [365., 925.], atol=1e-9)
            assert np.isfinite(f).all() and (f >= 0).all()
            assert h[name].columns['flux'].unit == 'ph/s/m2/micron/arcsec2'
            assert h[name].data['guard'].sum() == 62
        assert np.mean(h['HALF_MOON'].data['flux']) > np.mean(h['DARK'].data['flux'])


def test_sky_unit_conversion_and_line_conservation(monkeypatch):
    # Flat 1000 photons/s/m²/µm/arcsec², plus an interior line. A unit-area
    # fiber, 2 m² collector and 5 s shutter should yield 10 e-/nm continuum.
    w = np.linspace(500., 510., 1001)
    f = np.full(w.size, 1000.)
    f[501] += 100000.  # 1 photon/s/m²/arcsec² integrated
    monkeypatch.setattr(lenghu_sky, 'reference_spectrum', lambda mode: (w, f))
    monkeypatch.setattr(engine, 'gsAeff', lambda *args: 2.)
    monkeypatch.setattr(engine, 'gsFracTrace', lambda *args: 1.)
    def kernel(sp, obs, arm, wave, pos, sigma, n, p):
        p[:] = 0.
        p[n//2-1:n//2+2] = [0.2, 0.5, 0.3]
    monkeypatch.setattr(engine, 'gsSpectroDist', kernel)
    sp = SimpleNamespace(npix=[100], dl=[0.1], lmin=[500.], rfov=1., EFL=np.ones(5),
                         fiber_ent_rad=1./(engine.ARCSEC_PER_URAD * np.sqrt(np.pi)))
    obs = SimpleNamespace(sky_model='lenghu-dark')
    pix = lenghu_sky.pixel_counts(sp, obs, 0, 0., 5.)
    np.testing.assert_allclose(pix[4:46], 1., atol=1e-10)
    assert np.sum(pix[46:54] - 1.) == pytest.approx(10., abs=1e-9)


def test_sky_enters_detector_budget_once(monkeypatch):
    calc = JUSTExposureTimeCalculator()
    sp = calc._configure_spectro(1)
    for model in ('lenghu-dark', 'lenghu-half-moon'):
        calc.set_obs_conditions(sky_model=model)
        obs = calc._make_obs()
        # Ground-level photons already contain atmosphere and scattered moonlight.
        def unexpected(*args):
            pytest.fail('Legacy sky transmission or continuum was evaluated')
        monkeypatch.setattr(engine, 'gsAtmTrans', unexpected)
        monkeypatch.setattr(engine, 'gsAtmContOp', unexpected)
        noise, sky, sf = engine.gsGetNoise(sp, obs, 1, 0., 650., 0)
        peak = np.maximum.reduce([np.r_[sky[0], sky[:-1]], sky, np.r_[sky[1:], sky[-1]]])
        expected = (sf*sky + (sp.sysfrac*peak)**2 +
                    sp.diffuse_stray * sky.mean() * sp.width[1] * sp.pix[1]/sp.sep[1] * sf +
                    (sp.dark[1]*650.*sf + sp.read[1]**2) * sp.width[1])
        np.testing.assert_allclose(noise, expected)
        _, twice, _ = engine.gsGetNoise(sp, obs, 1, 0., 1300., 0)
        np.testing.assert_allclose(twice, 2*sky, rtol=1e-12)
        if model == 'lenghu-dark':
            dark = sky
        else:
            assert np.mean(sky) > np.mean(dark)
