"""Public FITS round trips for the optional JUST line-spread model."""

import numpy as np
import pytest
from astropy.io import fits
from scipy.sparse import dia_matrix

from just_etc import (JUSTExposureTimeCalculator, convert_to_redrock_format,
                      write_redrock_mock_spectrum)


def _arms():
    # An asymmetric impulse response exposes a flipped DIA convention.
    n = 65
    valid = np.zeros(n, dtype=bool)
    valid[16:-16] = True
    data = np.zeros((33, n))
    data[15, 1:] = .125
    data[16] = .625
    data[17, :-1] = .25
    return [dict(arm=i, wave_aa=np.arange(n) + 4000. + 2000.*i,
                 spectral_model="just_lsf", sky_model="lenghu-dark",
                 resolution=data.copy(), valid_mask=valid, flux_intrinsic=np.zeros(n),
                 flux_model=np.zeros(n), flux_mock=np.full(n, -5e-18),
                 response_e_per_flam=np.full(n, 1e18), signal_e=np.zeros(n),
                 noise_e=np.full(n, 5.), snr=np.zeros(n)) for i in range(3)]


def _check_header(hdul):
    assert len(hdul) == 15
    assert all(hdu.verify_checksum() == 1 for hdu in hdul)
    header = hdul[0].header
    assert header["SPECMOD"] == "just_lsf"
    # Name the optical kernel even if the supplied spectrograph file differs.
    assert header["LSFMODEL"] == "gsSpectroDist"
    assert header["INPUTLSF"] == "none"
    assert header["NSUBPIX"] == 16
    assert header["SKYMODEL"] == "lenghu-dark"


def test_single_lsf_fits_diagonal_orientation_and_weights(tmp_path):
    path = write_redrock_mock_spectrum(tmp_path / "lsf.fits", _arms())
    with fits.open(path, checksum=True) as hdul:
        assert hdul["B_RESOLUTION"].data.shape == (1, 33, 65)
        _check_header(hdul)
        data = hdul["B_RESOLUTION"].data[0].astype(float)
        matrix = dia_matrix((data, np.arange(16, -17, -1)), shape=(65, 65))
        impulse = np.zeros(65)
        impulse[32] = 1.
        expected = np.zeros(65)
        expected[31:34] = [.125, .625, .25]
        np.testing.assert_array_equal(matrix.dot(impulse), expected)
        ivar = hdul["B_IVAR"].data[0]
        np.testing.assert_array_equal(ivar[16:-16], 4.)
        assert not ivar[:16].any() and not ivar[-16:].any()
        np.testing.assert_array_equal(hdul["B_FLUX"].data[0, 16:-16], -.5)


@pytest.mark.parametrize("bad", [None, np.ones((32, 65)), np.ones((33, 64)),
                                 np.full((33, 65), np.nan), -np.ones((33, 65))])
def test_reject_missing_or_invalid_lsf(tmp_path, bad):
    arms = _arms()
    arms[2]["resolution"] = bad
    with pytest.raises(ValueError, match="resolution"):
        write_redrock_mock_spectrum(tmp_path / "bad.fits", arms)


def test_reject_mixed_arm_models(tmp_path):
    arms = _arms()
    arms[2].pop("spectral_model")
    arms[2].pop("resolution")
    with pytest.raises(ValueError, match="spectral_model"):
        write_redrock_mock_spectrum(tmp_path / "mixed.fits", arms)


@pytest.mark.parametrize("key", ["valid_mask", "response_e_per_flam", "sky_model"])
def test_lsf_never_infers_calibration_from_the_intrinsic_flux(tmp_path, key):
    arms = _arms()
    arms[0].pop(key)
    with pytest.raises(ValueError, match=key):
        write_redrock_mock_spectrum(tmp_path / "missing.fits", arms)


def test_batch_rejects_unknown_spectral_model(tmp_path):
    with pytest.raises(ValueError, match="spectral_model"):
        convert_to_redrock_format([3600., 9300.], [0., 0.], tmp_path / "bad.fits",
                                  nproc=1, spectral_model="invalid")


def test_forward_single_and_batch_fits_match_on_real_arms(tmp_path):
    # Put a narrow line in the B/R overlap and a masked input interval in
    # each arm. A zero model elsewhere should retain both signs of noise.
    wave = np.arange(3600., 9301.)
    model = np.zeros_like(wave)
    model[wave == 5590.] = 3.
    gaps = [4500., 6200., 8200.]
    model[np.isin(wave, gaps)] = np.nan
    setup = dict(t_exp=650., n_exp=2, spectral_model="just_lsf")
    batch = convert_to_redrock_format(wave, model, tmp_path / "batch.fits", **setup,
                                      target_ids=[42], nproc=1, calc_mode="fast")
    calc = JUSTExposureTimeCalculator(calc_mode="fast")
    arms = calc.simulate_mock_observation(wave, model * 1e-17, seed=42, **setup)
    single = write_redrock_mock_spectrum(tmp_path / "single.fits", arms, target_id=42)
    with fits.open(single, checksum=True) as one, fits.open(batch, checksum=True) as many:
        for hdul in (one, many):
            _check_header(hdul)
            assert hdul["FIBERMAP"].data["TARGETID"].tolist() == [42]
        for band, arm, gap in zip("BRZ", arms, gaps):
            for field in ("WAVELENGTH", "FLUX", "IVAR", "RESOLUTION"):
                name = band + "_" + field
                np.testing.assert_array_equal(one[name].data, many[name].data)
            w = one[band + "_WAVELENGTH"].data
            flux = one[band + "_FLUX"].data[0]
            ivar = one[band + "_IVAR"].data[0]
            data = one[band + "_RESOLUTION"].data
            assert data.shape == (1, 33, w.size)
            np.testing.assert_array_equal(w, arm["wave_aa"])
            np.testing.assert_array_equal(data[0], arm["resolution"].astype(np.float32))
            assert np.any(data[0, 15] > 0.) and np.any(data[0, 17] > 0.)
            valid = ivar > 0.
            np.testing.assert_array_equal(valid, arm["valid_mask"])
            matrix = dia_matrix((data[0].astype(float), np.arange(16, -17, -1)),
                                shape=(w.size, w.size))
            np.testing.assert_allclose(matrix.dot(np.ones(w.size))[valid], 1., rtol=1e-7)
            assert not valid[:16].any() and not valid[-16:].any()
            assert not valid[np.abs(w - gap) < 2.].any()
            assert valid[np.abs(w - gap) < 20.].any()
            np.testing.assert_array_equal(flux[~valid], 0.)
            np.testing.assert_allclose(flux[valid], arm["flux_mock"][valid] * 1e17, rtol=1e-7)
            sigma = arm["noise_e"][valid] / arm["response_e_per_flam"][valid] * 1e17
            np.testing.assert_allclose(ivar[valid], 1. / sigma**2, rtol=1e-7)
            blank = valid & (np.abs(w - 5590.) > 20.)
            assert np.any(flux[blank] > 0.) and np.any(flux[blank] < 0.)
            if band in "BR":
                assert np.any(arm["flux_model"][valid] > 0.)
