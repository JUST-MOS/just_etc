"""Scientific checks for the single-shutter JUST reference time scale."""
from dataclasses import replace

import numpy as np
import pytest

from just_etc import JUSTExposureTimeCalculator
from just_etc.realtime import ExposureAdvisor
from just_etc.realtime_adapter import WindowReference, build_reference
from just_etc.realtime_depth import DepthResult, ReferenceDepth


def reference(source, *, shot=0., read=0., sys=0., width=1., valid=None):
    s = np.atleast_1d(np.array(source, dtype=float))
    def arr(x):
        return np.broadcast_to(np.array(x, dtype=float), s.shape).copy()
    w = np.arange(len(s)) + 6000.
    return WindowReference(1, (w[0], w[-1]), w, arr(width),
                           np.ones(len(s), bool) if valid is None else np.asarray(valid),
                           1., s, arr(shot), arr(0.), arr(0.), arr(0.), arr(read), arr(sys))


def test_explicit_photon_read_and_correlated_terms_and_unit():
    ref = reference([3., 7., 999.], shot=[5, 9, -1], read=[1, 4, 0], sys=[1, .5, 0],
                    width=[4, 1, 1], valid=[True, True, False])
    d = ReferenceDepth(ref)
    t = 20.
    a = (3*t / np.sqrt(1 + 5*t + t*t)) / 2
    b = 7*t / np.sqrt(4 + 9*t + (.5*t)**2)
    assert d.snr_at(t) == pytest.approx((a+b)/2)
    assert d.seconds_for_snr((a+b)/2, max_reference_s=100.) == pytest.approx(t)
    raw = ReferenceDepth(ref, "per_pixel")
    assert raw.snr_at(t) == pytest.approx((2*a+b)/2)
    assert d.snr_at(0.) == 0. and d.seconds_for_snr(0., max_reference_s=0.) == 0.
    assert d.snr_at(2*t) != pytest.approx(np.sqrt(2) * d.snr_at(t))


def test_distinguish_no_measurement_bound_and_infinite_time():
    d = ReferenceDepth(reference(2, shot=1., read=4., sys=.5))
    assert d.asymptotic_snr == 4.
    assert d.invert(4., max_reference_s=1e30) == DepthResult("asymptotic", None)
    assert d.invert(4.1, max_reference_s=1e30).status == "unreachable"
    assert d.invert(d.snr_at(120.), max_reference_s=60.).status == "above_bound"
    assert d.invert(d.snr_at(120.), max_reference_s=120.) == DepthResult("ok", 120.)
    assert d.invert(None, max_reference_s=120.).status == "missing"
    assert d.seconds_for_snr(np.nan, max_reference_s=120.) is None
    for value in (-1, [1]):
        with pytest.raises(ValueError):
            d.seconds_for_snr(value, max_reference_s=120.)
    with pytest.raises(ValueError):
        d.snr_at(np.inf)
    with pytest.raises(ValueError):
        d.seconds_for_snr(0., max_reference_s=-1)


def test_pure_systematic_and_zero_signal_do_not_invent_finite_inverse():
    d = ReferenceDepth(reference([1, 3], sys=[1, 1]))
    assert d.snr_at(.01) == d.snr_at(1000.) == 2.
    assert d.invert(2., max_reference_s=180.).status == "nonunique"
    assert d.invert(1., max_reference_s=180.).status == "unreachable"
    assert d.invert(3., max_reference_s=180.).status == "unreachable"
    assert d.invert(0., max_reference_s=180.).seconds == 0.
    dark = ReferenceDepth(reference([0, 0, 1], read=2.))
    assert dark.invert(1., max_reference_s=1e5).status == "unreachable"
    with pytest.raises(ValueError, match="no noise"):
        ReferenceDepth(reference(1.))
    with pytest.raises(ValueError, match="no valid"):
        ReferenceDepth(replace(reference(1., shot=1), valid_mask=np.array([False])))


@pytest.mark.parametrize("n_even", [False, True])
def test_mixed_window_nonunique_only_on_actual_plateau(n_even):
    # The median is rising, then constant, then rising again. For even N
    # the plateau is the average of two distinct constant pixels.
    if n_even:
        ref = reference([1, 2, 4, .1], read=[1, 0, 0, 1], sys=[0, 1, 1, 0])
        level, first, final = 3., 4., 20.
    else:
        ref = reference([1, 2, .1], read=[1, 0, 1], sys=[0, 1, 0])
        level, first, final = 2., 2., 20.
    d = ReferenceDepth(ref, "per_pixel")
    assert d.snr_at(first + 1) == d.snr_at(final - 1) == level
    assert d.invert(level, max_reference_s=first/2).status == "above_bound"
    assert d.invert(level, max_reference_s=40.).status == "nonunique"
    for t in [1., final+1]:
        assert d.seconds_for_snr(d.snr_at(t), max_reference_s=40.) == pytest.approx(t)


def test_just_static_reference_inverts_the_elapsed_shutter_at_fixed_conditions():
    calc = JUSTExposureTimeCalculator(calc_mode="fast")
    sp = calc._spectro
    for arm, start_nm in enumerate((491., 628., 800.)):
        sp.npix[arm] = 72
        sp.lmin[arm] = start_nm
        sp.lmax[arm] = start_nm + sp.npix[arm]*sp.dl[arm]
    window = tuple(10*(sp.lmin[1]+np.array([8, 60])*sp.dl[1]))
    w = np.linspace(3500, 10500, 400)
    flux = np.full_like(w, 3e-17)
    ref = build_reference(calc, w, flux, arm=1, window_A=window)
    native = calc.compute_snr(w, flux, t_exp=180., n_exp=1)[1]
    m = (native["wave_aa"] >= window[0]) & (native["wave_aa"] <= window[1])
    for unit in ("per_sqrt_angstrom", "per_pixel"):
        d = ReferenceDepth(ref, unit)
        native_snr = native["snr_1exp"][m][ref.valid_mask]
        if unit == "per_sqrt_angstrom":
            native_snr = native_snr / np.sqrt(ref.pixel_width_A[ref.valid_mask])
        assert d.snr_at(180.) == pytest.approx(np.median(native_snr), rel=1e-12)
        a = ExposureAdvisor(ref.wavelength_A, ref.pixel_width_A, arm=ref.arm, window_A=ref.window_A,
                            target_snr=d.snr_at(180.), snr_unit=unit, valid_mask=ref.valid_mask,
                            max_exposure_s=1000., max_age_s=1200.)
        a.update(ref.sample(0))
        a.start(0)
        assert a.advise(0).total_s == 180.
        a.update(ref.sample(27.5))
        for t in (27.5, 83., 180., 550.):
            measured = a.advise(t).snr
            assert d.seconds_for_snr(measured, max_reference_s=1000.) == pytest.approx(t, rel=2e-12)
