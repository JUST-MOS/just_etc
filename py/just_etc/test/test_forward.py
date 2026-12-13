"""Science checks on compact, native-dispersion JUST grids."""
import numpy as np
import pytest
from scipy.sparse import dia_matrix

from just_etc import ETC_py_optimized as engine, JUSTExposureTimeCalculator


def compact():
    calc = JUSTExposureTimeCalculator(calc_mode="fast")
    sp = calc._spectro
    for arm, start in enumerate((490., 630., 810.)):
        sp.npix[arm] = 128
        sp.lmin[arm] = start
        sp.lmax[arm] = start + 128 * sp.dl[arm]
    return calc


def test_subpixel_line_between_native_centers_is_detected():
    calc = compact()
    sp = calc._spectro
    step = sp.dl[0] * 10.
    line = 4900. + (64.5 + .237) * step
    # A narrow triangle, entirely between two native sampling points.
    half_width = .01
    wave = np.array([3600., line - half_width, line, line + half_width, 9300.])
    model = np.array([0., 0., 1e-16 / half_width, 0., 0.])
    center = calc.compute_snr(wave, model, 750.)[0]
    assert not center["signal"].any()
    arm = calc.compute_snr(wave, model, 750., spectral_model="just_lsf")[0]
    assert np.any(arm["signal"] > 0.)
    np.testing.assert_allclose(arm["flux_intrinsic"].sum() * step, 1e-16, rtol=1e-9, atol=0.)
    # Integrate a symmetric triangle in a locally linear response. A single
    # center response would bias a narrow line on a throughput slope.
    total = np.interp(line, arm["wave_aa"], arm["source_response_e_per_flam"]) * 1e-16 / step
    np.testing.assert_allclose(arm["signal"].sum(), total, rtol=1e-9)
    probability = arm["signal"] / total
    assert abs(probability @ (arm["wave_aa"] - line)) < 1e-4 * step
    direct = np.zeros(33)
    engine.gsSpectroDist(sp, calc._make_obs(), 0, line / 10., 16.237, 0., 33, direct)
    assert np.sum(abs(probability[48:81] - direct)) < 2e-4
    assert np.all(arm["signal"] >= 0.)


def test_calibrated_matrix_propagates_native_bins_at_a_throughput_step():
    calc = compact()
    dx = 10 * calc._spectro.dl[0]
    edge = 4900. + 64 * dx
    calc._source_atmospheric_transmission = lambda obs, w: .3 if w < edge/10. else .9
    # The unresolved jump is effectively at a bin boundary. Use finite ramps
    # much narrower than one native pixel to describe a piecewise-constant sky.
    x = [3600., edge - 1e-8, edge + 1e-8, 9300.]
    arm = calc.compute_snr(x, [1e-17, 1e-17, 4e-17, 4e-17], 750.,
                           spectral_model="just_lsf")[0]
    valid = arm["valid_mask"]
    assert valid[16:-16].all() and valid.sum() == 96
    matrix = dia_matrix((arm["resolution"], np.arange(16, -17, -1)), shape=(128, 128))
    np.testing.assert_allclose((matrix @ np.ones(128))[valid], 1., rtol=1e-12)
    expected = matrix @ arm["flux_intrinsic"]
    np.testing.assert_allclose(expected[valid], arm["flux_model"][valid], rtol=1e-8, atol=0.)
    np.testing.assert_allclose(arm["flux_model"] * arm["response_e_per_flam"],
                               arm["signal"], rtol=1e-12, atol=0.)
    assert arm["source_response_e_per_flam"][63] < arm["response_e_per_flam"][63]
    assert 2.5e-17 < arm["flux_model"][63] < 4e-17


def test_lsf_requires_complete_input_bins_and_kernel_support():
    calc = compact()
    dx = calc._spectro.dl[0] * 10
    edges = 4900. + dx * np.arange(129)
    # Missing data only inside bin 64, off its center. Both touching
    # intervals are unusable. The partially covered bins 4 and 124 also fail.
    wave = [edges[4] + .1, edges[64] + .01, edges[64] + .02, edges[64] + .03,
            edges[124] + .1]
    blue, red, _ = calc.simulate_mock_observation(
        wave, [0., 0., np.nan, 0., 0.], 750., seed=42, spectral_model="just_lsf")
    valid = np.zeros(128, dtype=bool)
    valid[21:108] = True
    valid[48:81] = False
    np.testing.assert_array_equal(blue["valid_mask"], valid)
    assert not red["valid_mask"].any()
    assert np.all(blue["noise_e"][valid] > 0.)
    assert not blue["signal_e"].any() and not blue["flux_mock"][~valid].any()
    assert np.any(blue["flux_mock"][valid] < 0.)
    with pytest.raises(ValueError, match="spectral_model"):
        calc.compute_snr([3600., 9300.], [0., 0.], 750., spectral_model="typo")


def test_fixed_shutter_split_only_adds_read_variance():
    calc = compact()
    calc._spectro.Dtype[1] = 1  # Include the engine's 1.2 sampling factor.
    args = ([3600., 9300.], [1e-17, 1e-17])
    once = calc.simulate_mock_observation(*args, 1500., seed=42, spectral_model="just_lsf")
    twice = calc.simulate_mock_observation(*args, 750., n_exp=2, seed=42, spectral_model="just_lsf")
    for i, (a, b) in enumerate(zip(once, twice)):
        np.testing.assert_array_equal(a["valid_mask"], b["valid_mask"])
        good = a["valid_mask"]
        for key in ("signal_e", "response_e_per_flam", "source_response_e_per_flam"):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-12)
        v1, v2 = a["variance_components"], b["variance_components"]
        assert set(v1) == {"source", "sky", "stray", "dark", "read", "sky_systematic"}
        np.testing.assert_allclose(sum(v1.values()), a["noise_e"] ** 2, rtol=1e-12)
        np.testing.assert_allclose(sum(v2.values()), b["noise_e"] ** 2, rtol=1e-12)
        for key in v1:
            assert np.all(v1[key][good] > 0.)
            np.testing.assert_allclose(v2[key], (2 if key == "read" else 1) * v1[key], rtol=1e-12)
        np.testing.assert_allclose(v1["source"], a["signal_e"] * (1.2 if i == 1 else 1.))
        read = calc._spectro.width[i] * calc._spectro.read[i] ** 2
        np.testing.assert_allclose((b["noise_e"]**2 - a["noise_e"]**2)[good], read, rtol=1e-11)
        np.testing.assert_allclose(a["flux_model"][good], 1e-17, rtol=1e-12, atol=0.)


@pytest.mark.parametrize("target", [-1., 0., np.nan, np.inf])
def test_solver_rejects_invalid_snr_before_evaluating_source(target):
    with pytest.raises(ValueError, match="target_snr"):
        compact().solve_exposure_time([3600., 9300.], [1e-17, 1e-17], target,
                                      493., spectral_model="just_lsf")


def test_solve_for_lsf_snr_skips_unsupported_arm_in_overlap():
    calc = compact()
    sp = calc._spectro
    # The requested wavelength falls within B's masked edge and R's interior.
    sp.lmin[0] = 550.
    sp.lmin[1] = 550. - 40*sp.dl[1]
    sp.lmax[:2] = sp.lmin[:2] + sp.npix[:2]*sp.dl[:2]
    wave, flux = [3600., 9300.], [1e-17, 1e-17]
    arms = calc.compute_snr(wave, flux, 750., spectral_model="just_lsf")
    ref = arms[0]["wave_nm"][5]
    target = np.interp(ref, arms[1]["wave_nm"], arms[1]["snr"])
    sol = calc.solve_exposure_time(wave, flux, target, ref, t_exp_init=750.,
                                   spectral_model="just_lsf")
    assert sol["converged"] and sol["arm"] == 1
    assert sol["t_exp"] == pytest.approx(750.)


def test_cli_selects_the_lsf_and_summarizes_only_usable_pixels(monkeypatch, capsys):
    import sys
    from just_etc import cli

    monkeypatch.setattr(cli, "JUSTExposureTimeCalculator", lambda **kwargs: compact())
    monkeypatch.setattr(sys, "argv", ["just-etc", "--spectral-model", "just_lsf",
                                      "--texp", "750", "--nexp", "1"])
    cli.main()
    assert capsys.readouterr().out.count("96/128 valid") == 3


def test_cli_does_not_recommend_a_nonconverged_exposure(monkeypatch, capsys):
    import sys
    from just_etc import cli

    calc = compact()

    def unreachable(**options):
        assert options["spectral_model"] == "just_lsf"
        return dict(converged=False, arm=0, t_exp=86400., t_total=86400.,
                    n_iter=12, snr_achieved=2.)

    monkeypatch.setattr(calc, "solve_exposure_time", unreachable)
    monkeypatch.setattr(cli, "JUSTExposureTimeCalculator", lambda **kwargs: calc)
    monkeypatch.setattr(sys, "argv", ["just-etc", "--spectral-model", "just_lsf",
                                      "--target-snr", "20", "--nexp", "1"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    out, err = capsys.readouterr()
    assert exc.value.code != 0 and "did not converge" in err
    assert "Recommended" not in out
