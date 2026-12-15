"""Scientific and timing invariants for the single-shutter S/N advisor."""
import numpy as np
import pytest

from just_etc.realtime import ExposureAdvisor, RateSample


def advisor(**kwargs):
    params = dict(arm="R", window_A=(6000, 6001), target_snr=3, snr_unit="per_pixel",
                  max_exposure_s=50, max_age_s=100, decision_step_s=1)
    params.update(kwargs)
    return ExposureAdvisor([6000, 6001], 1, **params)


def sample(t, s=1, p=1, b=0, r=0, k=0, valid=True):
    return RateSample(t, s, p, b, r, k, valid)


def test_constant_rate_preopen_elapsed_shutter_and_queries_are_idempotent():
    a = advisor()
    a.update(sample(95))
    before = a.advise(100)
    assert (before.status, before.snr, before.elapsed_s, before.remaining_s, before.total_s) == (
        "continue", 0, 0, 9, 9)
    a.start(100)
    a.update(sample(107))
    at_four = a.advise(104)
    assert (at_four.elapsed_s, at_four.snr, at_four.remaining_s, at_four.total_s) == (4, 2, 5, 9)
    assert a.advise(104) == at_four
    assert (a.advise(109).status, a.advise(109).remaining_s) == ("ready", 0)
    with pytest.raises(ValueError, match="one shutter"):
        a.start(100)


def test_piecewise_integrals_do_not_rewrite_history_or_repeat_read_noise():
    a = advisor(target_snr=100)
    a.update(sample(0, s=2, p=2, b=1, r=25, k=0.5))
    a.start(0)
    a.update(sample(3, s=1, p=1, b=4, r=25, k=3))
    a.update(sample(4, s=1, p=1, b=4, r=25, k=3))
    # 3 seconds at 2e-/s and 2 seconds at 1e-/s. Linear variance
    # is 3*3+2*5. Systematic amplitudes add before being squared.
    expected = 8 / np.sqrt(25 + 9 + 10 + (1.5 + 6)**2)
    assert a.advise(5).snr == pytest.approx(expected)
    assert a.advise(2).snr == pytest.approx(4 / np.sqrt(25 + 6 + 1))
    a.update(sample(5, r=24))
    assert a.advise(5).status == "hold"


def test_forecast_catches_peak_even_when_end_of_exposure_is_below_target():
    a = advisor(target_snr=1.38)
    a.update(sample(0, s=2, p=2, b=1, r=1))
    a.start(0)
    a.update(sample(1, s=1, p=1, r=1, k=.8))
    # Under the second sample S/N peaks near 4.85 s after shutter opening.
    at_turn = a.advise(1)
    assert at_turn.snr == 1
    assert (at_turn.status, at_turn.total_s, at_turn.remaining_s) == ("continue", 4, 3)
    assert a.advise(3).snr < 1.38 <= a.advise(4).snr
    assert a.advise(50).snr < 1.38 and a.advise(50).status == "limit"


def test_fractional_cap_and_threshold_at_current_off_grid_time():
    a = advisor(target_snr=np.sqrt(5.4), decision_step_s=3, max_exposure_s=5.5)
    a.update(sample(0))
    assert a.advise(0).total_s == 5.5
    a.start(0)
    assert a.advise(5.45).status == "ready"
    over = a.advise(6)
    assert (over.status, over.remaining_s, over.total_s) == ("limit", None, None)
    b = advisor(target_snr=10)
    b.update(sample(0))
    assert b.advise(0).status == "limit"
    assert b.advise(0).total_s is None


def test_fixed_window_mask_and_per_pixel_unit_conversion():
    wave = [5999, 6000, 6001, 6002, 6003]
    widths = [1, 4, 1, 9, 1]
    config = dict(arm=1, window_A=(6000, 6002), target_snr=1, max_age_s=4, max_exposure_s=20,
                  valid_mask=[True, True, True, False, True])
    for unit, expected in [("per_sqrt_angstrom", 2.0), ("per_pixel", 3.0)]:
        a = ExposureAdvisor(wave, widths, snr_unit=unit, **config)
        # Selected signals 4 and 2 with a single unit-variance read.
        a.update(sample(0, s=[100, 4, 2, np.nan, 100], p=0, r=1))
        a.start(0)
        assert a.advise(1).snr == expected
    with pytest.raises(ValueError, match="one arm"):
        ExposureAdvisor(wave, widths, **dict(config, arm=["B", "R"]))
    with pytest.raises(ValueError, match="no valid"):
        ExposureAdvisor(wave, widths, **dict(config, window_A=(6500, 7000)))
    with pytest.raises(ValueError, match="positive"):
        advisor(target_snr=0)


def test_staleness_missing_intervals_do_not_become_future_predictions():
    a = advisor(max_age_s=4)
    assert a.advise(0).status == "hold"
    a.update(sample(0))
    assert a.advise(4).status == "continue"  # forecast can extend past freshness horizon
    assert a.advise(4.01).status == "hold"
    a.start(0)
    a.update(sample(5))
    assert a.advise(5).status == "hold"  # uncovered (4,5) survives a later valid update
    assert a.advise(5).remaining_s is None
    b = advisor(max_age_s=4)
    b.start(0)
    b.update(sample(0))
    b.update(sample(4))
    assert b.advise(7).status == "continue"
    b.update(sample(8, valid=False))
    b.update(sample(9))
    assert b.advise(7).status == "continue"  # future samples remain unknown at 7
    assert b.advise(8).status == "hold" and b.advise(9).status == "hold"
    with pytest.raises(ValueError, match="increase"):
        b.update(sample(3))


@pytest.mark.parametrize("rate", [
    sample(0, s=[1, np.nan]), sample(0, p=-2), sample(0, b=np.inf),
    sample(0, r=-1), sample(0, k=-1), sample(0, s=np.ma.array([1, 2], mask=[False, True])),
])
def test_bad_selected_pixel_marks_sample_invalid_without_changing_median_membership(rate):
    a = advisor()
    a.update(rate)
    assert (a.advise(0).status, a.advise(0).total_s) == ("hold", None)
    with pytest.raises(ValueError, match="grid"):
        a.update(sample(1, s=[1, 2, 3]))


def test_systematic_floor_and_no_signal_cases_have_no_fictitious_crossing():
    a = advisor(target_snr=2, max_exposure_s=100, max_age_s=101)
    a.update(sample(0, s=2, p=2, k=1))  # S/N approaches 2 strictly from below
    a.start(0)
    assert a.advise(0).remaining_s is None and a.advise(100).status == "limit"
    b = advisor()
    b.update(sample(0, s=0, p=0))
    b.start(0)
    assert b.advise(2).snr == 0 and b.advise(2).status == "limit"


def test_independent_sensor_expiry_survives_fresh_updates_and_opening_boundary():
    a = advisor(max_age_s=10)
    a.update(sample(100)._replace(valid_until_s=104))
    a.start(100)
    # A new guider packet at 103 reuses the earlier sky estimate.
    a.update(sample(103)._replace(valid_until_s=104))
    assert a.advise(104).status == "continue"
    assert a.advise(104.01).status == "hold"
    a.update(sample(106)._replace(valid_until_s=200))
    assert a.advise(106).status == "hold"
    b = advisor(max_age_s=10)
    b.update(sample(103)._replace(valid_until_s=104))
    b.start(105)
    assert b.advise(105).status == "hold"
    c = advisor(max_age_s=2)
    c.update(sample(103)._replace(valid_until_s=200))
    assert c.advise(105.5).status == "hold"  # advisor max_age is still enforced


@pytest.mark.parametrize("telemetry", ["missing", "stale", "invalid", "gap"])
def test_elapsed_cap_has_precedence_over_unavailable_snr(telemetry):
    a = advisor(max_exposure_s=5, max_age_s=3)
    a.start(100)
    if telemetry != "missing":
        a.update(sample(100, valid=(telemetry != "invalid")))
    if telemetry == "gap":
        a.update(sample(104))
    assert a.advise(104.5).status == "hold"
    for now in (105, 106):
        result = a.advise(now)
        assert result.status == "limit" and "maximum shutter duration" in result.reason
        assert result.snr is result.total_s is result.remaining_s is None


def test_ready_at_exact_cap_and_reject_late_input_that_would_rewrite_history():
    a = advisor(target_snr=2, max_exposure_s=4)
    a.start(100)
    a.update(sample(100))
    assert a.advise(104).status == "ready"
    with pytest.raises(ValueError, match="late"):
        a.update(sample(101))
    a.update(sample(104))   # current timestamp may receive its first sample
    with pytest.raises(ValueError, match="increase strictly"):
        a.update(sample(104))


def test_median_forecast_matches_scalar_enumeration_on_variable_width_grid():
    # Independent explicit pixel/time calculation, including the exact cap.
    rng = np.random.RandomState(97)
    w = np.linspace(6000, 6010, 7)
    width = rng.uniform(0.6, 2.1, len(w))
    read = rng.uniform(1, 4, len(w))
    rates = [RateSample(t, rng.uniform(.2, 2, len(w)), rng.uniform(.3, 2.2, len(w)),
                        rng.uniform(.1, 1.7, len(w)), read, rng.uniform(.001, .3, len(w)))
             for t in (10, 14, 19)]
    step, cap, elapsed = .75, 30.2, 11.3
    candidates = [elapsed] + [float(t) for t in np.arange(step, cap, step) if t > elapsed] + [cap]
    def expectation(t):
        time_in_segment = [4, 5, t - 9]
        per_pixel = []
        for j in range(len(w)):
            signal = sum(x.source_rate[j] * d for x, d in zip(rates, time_in_segment))
            shot = sum((x.source_variance_rate[j] + x.background_variance_rate[j]) * d
                       for x, d in zip(rates, time_in_segment))
            sys = sum(x.sky_systematic_rate[j] * d for x, d in zip(rates, time_in_segment))
            per_pixel.append(signal / np.sqrt(read[j] + shot + sys**2) / np.sqrt(width[j]))
        return np.median(per_pixel)
    expected = [expectation(t) for t in candidates]
    for threshold in np.linspace(min(expected)-.001, max(expected)+.001, 9):
        a = ExposureAdvisor(w, width, arm="R", window_A=(6000, 6010), target_snr=threshold,
                            max_exposure_s=cap, max_age_s=30, decision_step_s=step)
        for x in rates:
            a.update(x)
        a.start(10)
        actual = a.advise(10 + elapsed)
        assert actual.snr == pytest.approx(expected[0])
        first = next((t for t, score in zip(candidates, expected) if score >= threshold), None)
        if first is None:
            assert actual.status == "limit" and actual.total_s is None
        else:
            assert actual.total_s == pytest.approx(first)
