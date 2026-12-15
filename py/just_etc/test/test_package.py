from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from just_etc import JUSTExposureTimeCalculator, list_templates, load_template, normalize_to_mag
from just_etc import ETC_py_optimized as engine
from just_etc.resources import DATA_DIR


def test_installed_resources_from_other_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert engine.MODEL_DATA_AVAILABLE
    assert len(list_templates()) == 40
    for name in list_templates():
        wave, flux = load_template(name)
        assert wave.shape == flux.shape
        assert np.all(np.diff(wave) >= 0)
    etc = JUSTExposureTimeCalculator(calc_mode='fast')
    assert etc._spectro.N_arms == 3
    assert etc.spec_file == DATA_DIR / 'spec.dat'


def test_custom_template_takes_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = DATA_DIR / 'templates/galaxy/elliptical_001.fits'
    local = tmp_path / 'local.fits'
    local.write_bytes(source.read_bytes())
    a = load_template('local.fits')
    b = load_template('templates/galaxy/elliptical_001.fits')
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(FileNotFoundError):
        load_template(tmp_path / 'missing.fits')


def test_magnitude_scaling():
    wave = np.linspace(3000., 10000., 200)
    flux = np.ones_like(wave) * 1e-17
    bright, _ = normalize_to_mag(wave, flux, 20., 'r')
    faint, _ = normalize_to_mag(wave, flux, 22.5, 'r')
    np.testing.assert_allclose(bright / faint, 10.)


def small_calculator():
    etc = JUSTExposureTimeCalculator(calc_mode='fast')
    # Exercise physical kernels on a small native grid, not a mocked engine.
    etc._spectro.npix[:] = 64
    return etc


def test_zero_source_has_the_same_background_as_a_faint_source():
    wave = np.arange(3600., 9301.)
    calc = small_calculator()
    dark = calc.compute_snr(wave, np.zeros_like(wave), t_exp=650.)
    faint = calc.compute_snr(wave, np.full_like(wave, 1e-28), t_exp=650.)
    for zero, weak in zip(dark, faint):
        assert np.all(weak["signal"] > 0)
        assert np.all(zero["signal"] == 0)
        assert np.all(zero["snr"] == 0)
        assert np.all(zero["noise_var"] > 0)
        np.testing.assert_allclose(zero["noise_var"], weak["noise_var"], rtol=1e-9)


def test_line_and_input_gaps_on_native_pixels():
    calc = small_calculator()
    sp = calc._spectro
    centers = 10 * (sp.lmin[0] + sp.dl[0] * (np.arange(64) + .5))
    # Every other native center. Mask both intervals touching a bad sample,
    # even if interpolation of the signed numbers would give a positive value.
    wave = centers[4:61:2]
    flux = np.ma.zeros_like(wave)
    flux[2:5] = [2e-17, -1e-17, 2e-17]
    flux[8] = np.nan
    flux[11] = np.inf
    flux[15] = np.ma.masked
    flux[20] = 1e-17
    blue, red, _ = calc.compute_snr(wave, flux, t_exp=650.)
    valid = (centers >= wave[0]) & (centers <= wave[-1])
    for index in (3, 8, 11, 15):
        valid &= (centers <= wave[index-1]) | (centers >= wave[index+1])
    np.testing.assert_array_equal(blue["noise_var"] > 0, valid)
    np.testing.assert_array_equal(blue["valid_mask"], valid)
    assert not red["valid_mask"].any()
    assert np.all(np.isfinite(blue["signal"]))
    assert np.all(blue["signal"][~valid] == 0)
    assert blue["signal"][44] > 0
    assert blue["signal"][46] == 0 and blue["noise_var"][46] > 0


def test_invalid_wavelength_grid_or_exposure_cannot_define_a_response():
    calc = small_calculator()
    for wave in ([3600., np.nan, 9300.], [3600., 4000., 4000.],
                 np.ma.array([3600., 4000., 9300.], mask=[0, 1, 0])):
        with pytest.raises(ValueError, match="strictly increasing"):
            calc.compute_snr(wave, np.zeros(3), 650.)
    for t, n in ((0., 1), (np.inf, 1), (650., 0), (650., 1.5)):
        with pytest.raises(ValueError, match="exp"):
            calc.simulate_mock_observation([3600., 9300.], [0., 0.], t, n_exp=n)


def test_exposure_scaling_and_seeded_noise():
    wave = np.linspace(3000., 10000., 200)
    flux = np.ones_like(wave) * 1e-17
    etc = small_calculator()
    etc.set_obs_conditions(sysfrac=0.)
    one = etc.compute_snr(wave, flux, t_exp=900, n_exp=1)
    four = etc.compute_snr(wave, flux, t_exp=900, n_exp=4)
    for a, b in zip(one, four):
        assert np.all(np.isfinite(b['snr']))
        assert np.all(b['noise_var'] > 0)
        np.testing.assert_allclose(b['snr'], 2 * a['snr'], rtol=1e-12)
    a = etc.simulate_mock_observation(wave, flux, 900, seed=42)
    b = etc.simulate_mock_observation(wave, flux, 900, seed=42)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x['flux_mock'], y['flux_mock'])


def test_zero_source_mock_and_coadded_response():
    wave = np.arange(3600., 9301.)
    zeros = np.zeros_like(wave)
    calc = small_calculator()
    calc.set_obs_conditions(sysfrac=0.)
    one = calc.simulate_mock_observation(wave, zeros, 650., seed=42)
    four = calc.simulate_mock_observation(wave, zeros, 650., n_exp=4, seed=42)
    bright = calc.simulate_mock_observation(wave, zeros + 1e-17, 650., seed=42)
    for a, b, ref in zip(one, four, bright):
        assert np.any(a["flux_mock"] < 0) and np.any(a["flux_mock"] > 0)
        assert a["valid_mask"].all() and b["valid_mask"].all()
        np.testing.assert_array_equal(a["signal_e"], 0.)
        response = a["response_e_per_flam"]
        np.testing.assert_allclose(response * 1e-17, ref["signal_e"], rtol=1e-13)
        np.testing.assert_allclose(b["response_e_per_flam"], 4 * response)
        np.testing.assert_allclose(b["noise_e"], 2 * a["noise_e"])
        np.testing.assert_allclose(b["flux_mock"], a["flux_mock"] / 2, atol=0.)

    # The default sky subtraction floor is fully correlated across exposures.
    calc.set_obs_conditions(sysfrac=.01)
    sky1 = calc.simulate_mock_observation(wave, zeros, 650., seed=42)
    sky4 = calc.simulate_mock_observation(wave, zeros, 650., n_exp=4, seed=42)
    for base, a, b in zip(one, sky1, sky4):
        independent = base["noise_e"] ** 2
        floor = a["noise_e"] ** 2 - independent
        assert np.any(floor > 0.)
        np.testing.assert_allclose(b["noise_e"] ** 2, 4 * independent + 16 * floor, rtol=1e-12)


def test_cli_imported_entrypoint(tmp_path, monkeypatch, capsys):
    from just_etc import cli
    # Exercise imported main(), including its NumPy usage, on the small grid.
    monkeypatch.setattr(cli, 'JUSTExposureTimeCalculator', lambda **kwargs: small_calculator())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['just-etc', '--texp', '900', '--nexp', '1'])
    cli.main()
    assert 'Mean SNR' in capsys.readouterr().out


def test_cli_help_from_other_directory(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'just_etc.cli', '--help'],
                            cwd=str(tmp_path), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, result.stderr
    assert '--target-snr' in result.stdout


def test_config_example_matches_installed_default():
    root = Path(__file__).resolve().parents[3]
    example = root / 'etc/spec.dat'
    if example.exists():
        assert example.read_bytes() == (DATA_DIR / 'spec.dat').read_bytes()
