"""Pixel-level regression against the native static signal and noise engine."""
import numpy as np
import pytest

from just_etc import ETC_py_optimized as engine, JUSTExposureTimeCalculator
from just_etc.realtime_adapter import build_reference


def compact_native(*, sysfrac, sample_detector=False, skytype="10003"):
    """Retain native ETC dispersion/optics and shorten each camera for unit tests."""
    calc = JUSTExposureTimeCalculator(calc_mode="fast")
    s = calc._spectro
    for i,start in enumerate([491., 628., 800.]):
        s.npix[i] = 96
        s.lmin[i] = start
        s.lmax[i] = start + s.npix[i]*s.dl[i]
    if sample_detector:
        s.Dtype[1] = 1
    calc.set_obs_conditions(sysfrac=sysfrac, diffuse_stray=.1, skytype_hex=skytype,
                            lunar_za=135., field_angle=0., decenter=0.)
    w = 10*(s.lmin[1]+s.dl[1]*(np.arange(s.npix[1])+.5))
    f = 3.5e-17*(1. + .4*np.linspace(0,1,len(w)))
    f[19:23] = 0.
    # The literal endpoint values are two native centers and must be included.
    return calc,w,f,(w[8],w[77])


def assert_native(ref, sample, native, t):
    u = (native["wave_aa"] >= ref.window_A[0]) & (native["wave_aa"] <= ref.window_A[1])
    np.testing.assert_array_equal(ref.wavelength_A, native["wave_aa"][u])
    np.testing.assert_allclose(np.diff(ref.wavelength_A), ref.pixel_width_A[:-1],rtol=1e-10)
    np.testing.assert_array_equal(ref.valid_mask, native["noise_var"][u] > 0)
    var = (t*(sample.source_variance_rate+sample.background_variance_rate)
           + sample.read_variance + (t*sample.sky_systematic_rate)**2)
    np.testing.assert_allclose(t*sample.source_rate,native["signal"][u],rtol=2e-12,atol=1e-11)
    np.testing.assert_allclose(var,native["noise_var"][u],rtol=2e-12,atol=1e-10)
    np.testing.assert_allclose((t*sample.source_rate/np.sqrt(np.where(var>0,var,1.)))[ref.valid_mask],
                               native["snr_1exp"][u][ref.valid_mask],rtol=2e-12,atol=1e-12)


@pytest.mark.parametrize("sysfrac,detector", [(0.,False),(.035,True)])
def test_static_native_signal_and_all_variances(sysfrac,detector):
    calc,w,f,window=compact_native(sysfrac=sysfrac,sample_detector=detector)
    f[35] = -1e-17  # Unsupported model, distinct from the valid zeros at 19:23.
    ref=build_reference(calc,w,f,arm=1,window_A=window)
    assert np.any(~ref.valid_mask) and ref.valid_mask.any()
    np.testing.assert_array_equal(ref.valid_mask, f[8:78] >= 0.)
    assert np.all(ref.source_rate[11:15] == 0.)
    assert not ref.wavelength_A.flags.writeable
    assert ref.sample_factor==(1.2 if detector else 1.)
    np.testing.assert_allclose(ref.source_variance_rate,ref.source_rate*ref.sample_factor)
    sp=calc._spectro
    np.testing.assert_allclose(ref.dark_variance_rate[ref.valid_mask],sp.dark[1]*sp.width[1]*ref.sample_factor)
    np.testing.assert_allclose(ref.read_variance[ref.valid_mask],sp.read[1]**2*sp.width[1])
    assert (np.any(ref.sky_systematic_rate>0))==bool(sysfrac)
    for t in [2.,180.,551.]:
        native=calc.compute_snr(w,f,t,n_exp=1)[1]
        assert_native(ref,ref.sample(0.),native,t)


def test_sky_and_source_telemetry_changes_match_real_engine(monkeypatch):
    # A native continuum plus two test lines permit an independent exact
    # sky change by scaling the diffuse trace response upstream of gsGetNoise.
    # The brightest line is just outside the reporting window, so moving the
    # arm mean or neighboring-pixel max inside the window breaks this test.
    calc,w,f,window=compact_native(sysfrac=.08,sample_detector=True,skytype="10003")
    radiance=np.array([3.,25.]);air=(w[[41,78]]/10.)/1.000277
    monkeypatch.setattr(engine,"MODEL_GS_SKY_UVES_NLINES",2)
    monkeypatch.setattr(engine,"MODEL_GS_SKY_UVES_LAMBDA",air)
    monkeypatch.setattr(engine,"MODEL_GS_SKY_UVES_INT",radiance)
    monkeypatch.setattr(engine,"MODEL_N_IR_OH_LINE",0)
    ref=build_reference(calc,w,f,arm=1,window_A=window)
    assert np.max(ref.sky_variance_rate)>0 and np.max(ref.stray_variance_rate)>0
    trace=engine.gsFracTrace
    for source_factor,sky_factor in [(.35,0.),(.65,2.75),(1.7,.4)]:
        def scaled_trace(sp,obs,arm,wl,kind):
            return trace(sp,obs,arm,wl,kind)*(sky_factor if kind==1 else 1.)
        monkeypatch.setattr(engine,"gsFracTrace",scaled_trace)
        native=calc.compute_snr(w,f*source_factor,t_exp=123.,n_exp=1)[1]
        tele=ref.sample(5.,source_factor=source_factor,sky_factor=sky_factor)
        assert_native(ref,tele,native,123.)
        np.testing.assert_array_equal(tele.read_variance,ref.read_variance)
        if sky_factor==0:
            np.testing.assert_array_equal(tele.background_variance_rate,ref.dark_variance_rate)
            assert not np.any(tele.sky_systematic_rate)
    # A closed source path with working sky monitor still accumulates background.
    off=ref.sample(6.,source_factor=0.,sky_factor=1.,valid_until_s=12.)
    assert off.valid_until_s==12.
    assert not np.any(off.source_rate) and not np.any(off.source_variance_rate)
    assert np.any(off.background_variance_rate > ref.dark_variance_rate)


def test_bad_window_and_uncomposable_noise():
    calc,w,f,window=compact_native(sysfrac=0.)
    with pytest.raises(ValueError,match="window"):
        build_reference(calc,w,f,arm=1,window_A=(6800.,6900.))
    with pytest.raises(ValueError,match="arm"):
        build_reference(calc,w,f,arm=True,window_A=window)
    with pytest.raises(ValueError,match="finite"):
        build_reference(calc,w,np.full_like(w,np.nan),arm=1,window_A=window)
    with pytest.raises(ValueError,match="finite"):
        build_reference(calc,w,np.ma.masked_equal(f,0.),arm=1,window_A=window)
    ref=build_reference(calc,w,f,arm=1,window_A=window)
    for invalid in (np.nan,-.1,[1.,2.]):
        with pytest.raises(ValueError,match="sky_factor"):ref.sample(0.,sky_factor=invalid)
    missing=ref.sample(1.,source_factor=None,sky_factor=np.nan,valid=False,valid_until_s=2.)
    assert not missing.valid and np.isnan(missing.source_rate) and missing.valid_until_s==2.
    calc._arm_noise=lambda _obs,_t: []
    with pytest.raises(ValueError,match="component"):
        build_reference(calc,w,f,arm=1,window_A=window)


def test_constant_rates_agree_with_static_window_and_stop_decision():
    from just_etc.realtime import ExposureAdvisor
    calc,w,f,window=compact_native(sysfrac=.02)
    ref=build_reference(calc,w,f,arm=1,window_A=window)
    def static_snr(t):
        a=calc.compute_snr(w,f,t)[1]
        selected=(a["wave_aa"]>=window[0]) & (a["wave_aa"]<=window[1]) & (a["noise_var"]>0)
        return np.median(a["snr"][selected]/np.sqrt(np.median(ref.pixel_width_A)))
    target=.5*(static_snr(179.)+static_snr(180.))
    advisor=ExposureAdvisor(ref.wavelength_A,ref.pixel_width_A,arm=ref.arm,window_A=ref.window_A,
                            valid_mask=ref.valid_mask,target_snr=target,max_exposure_s=300.,
                            max_age_s=500.,decision_step_s=1.)
    advisor.update(ref.sample(0.));advisor.start(0.)
    before=advisor.advise(100.)
    assert before.status=="continue" and before.total_s==180.
    np.testing.assert_allclose(before.snr,static_snr(100.),rtol=2e-12)
    assert advisor.advise(180.).status=="ready"
