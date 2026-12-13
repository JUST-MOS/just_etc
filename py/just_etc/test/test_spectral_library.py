import numpy as np
from astropy.io import fits

from just_etc import (JUSTExposureTimeCalculator, convert_to_redrock_format,
                      write_redrock_mock_spectrum)
from just_etc import spectral_library


class _FakeCalculator:
    seen_fluxes = []

    def __init__(self, calc_mode):
        self.calc_mode = calc_mode

    def set_obs_conditions(self, **kwargs):
        self.conditions = kwargs

    def simulate_mock_observation(self, wave, flux, t_exp, n_exp, seed):
        self.seen_fluxes.append(np.array(flux, copy=True))
        result = []
        for arm in range(3):
            intrinsic = np.asarray(flux, dtype=np.float64)
            result.append({
                "arm": arm,
                "sky_model": "lenghu-dark",
                "wave_aa": np.asarray(wave, dtype=np.float64),
                "flux_intrinsic": intrinsic,
                "flux_mock": intrinsic * 1.25,
                "signal_e": np.full(intrinsic.shape, 4.0),
                "noise_e": np.full(intrinsic.shape, 2.0),
                "snr": np.full(intrinsic.shape, 2.0),
            })
        return result


def test_convert_to_redrock_format_writes_spectral_library(tmp_path, monkeypatch):
    _FakeCalculator.seen_fluxes = []
    monkeypatch.setattr(spectral_library, "JUSTExposureTimeCalculator", _FakeCalculator)
    wave = np.array([4000.0, 5000.0, 6000.0])
    flux = np.array([
        [1.0, 2.0, 3.0],
        [np.nan, -1.0, 0.5],
    ])
    input_copy = flux.copy()
    output = tmp_path / "library_redrock.fits"

    result = convert_to_redrock_format(
        wave,
        flux,
        output,
        t_exp=120.0,
        n_exp=2,
        nproc=1,
        target_ids=[77, 88],
    )

    assert result == output
    np.testing.assert_array_equal(flux, input_copy)
    np.testing.assert_allclose(
        _FakeCalculator.seen_fluxes[0], [1.0e-17, 2.0e-17, 3.0e-17]
    )
    np.testing.assert_allclose(
        _FakeCalculator.seen_fluxes[1], [np.nan, -1e-17, 0.5e-17], equal_nan=True
    )

    with fits.open(output, checksum=True) as hdul:
        assert hdul["FIBERMAP"].data["TARGETID"].tolist() == [77, 88]
        fibermap = hdul["FIBERMAP"].data
        np.testing.assert_array_equal(fibermap["TILEID"], [0, 0])
        np.testing.assert_array_equal(fibermap["COADD_FIBERSTATUS"], [0, 0])
        assert fibermap["TILEID"].dtype.kind == "i"
        assert fibermap["TILEID"].dtype.itemsize == 4
        assert fibermap["COADD_FIBERSTATUS"].dtype.kind == "i"
        assert fibermap["COADD_FIBERSTATUS"].dtype.itemsize == 4
        assert hdul["B_WAVELENGTH"].data.shape == (3,)
        assert hdul["B_FLUX"].data.shape == (2, 3)
        assert hdul["B_IVAR"].data.shape == (2, 3)
        assert hdul["B_RESOLUTION"].data.shape == (2, 1, 3)
        np.testing.assert_allclose(hdul["B_FLUX"].data[0], [1.25, 2.5, 3.75])
        assert np.all(np.isfinite(hdul["B_IVAR"].data))
        np.testing.assert_array_equal(hdul["B_IVAR"].data[1, :2], 0.)
        assert hdul["SCORES"].data["MEDIAN_RAW_FLUX_B"][1] == .625
        assert hdul[0].header["EXPTIME"] == 120.0
        assert hdul[0].header["NEXP"] == 2
        assert hdul[0].header["SKYMODEL"] == "lenghu-dark"
        assert all(hdu.verify_checksum() == 1 for hdu in hdul)


def test_single_and_batch_redrock_match_for_a_line_with_gaps(tmp_path):
    # Real native cameras, the same observing conditions and seed = TARGETID.
    wave = np.arange(4000., 9001.)
    model = np.ma.zeros_like(wave)
    model[wave == 6500.] = 3.
    model[wave == 4200.] = np.nan
    model[wave == 6300.] = -1.
    model[wave == 8100.] = np.inf
    model[wave == 8500.] = np.ma.masked
    calc = JUSTExposureTimeCalculator(calc_mode="fast")
    arms = calc.simulate_mock_observation(wave, model * 1e-17, 650., n_exp=2, seed=42)
    single = write_redrock_mock_spectrum(tmp_path / "single.fits", arms, target_id=42)
    batch = convert_to_redrock_format(wave, model, tmp_path / "batch.fits",
                                      t_exp=650., n_exp=2, target_ids=[42],
                                      calc_mode="fast", nproc=1)
    with fits.open(single, checksum=True) as one, fits.open(batch, checksum=True) as many:
        for hdul in (one, many):
            assert hdul["FIBERMAP"].data["TARGETID"][0] == 42
            assert all(hdu.verify_checksum() == 1 for hdu in hdul)
        for band, arm in zip("BRZ", arms):
            for name in ("WAVELENGTH", "FLUX", "IVAR"):
                key = band + "_" + name
                np.testing.assert_array_equal(one[key].data, many[key].data)
            w = one[band + "_WAVELENGTH"].data
            np.testing.assert_array_equal(w, arm["wave_aa"])
            valid = (w >= 4000.) & (w <= 9000.)
            for gap in (4200., 6300., 8100., 8500.):
                valid &= np.abs(w - gap) >= 1.
            flux = one[band + "_FLUX"].data[0]
            ivar = one[band + "_IVAR"].data[0]
            np.testing.assert_array_equal(ivar > 0., valid)
            np.testing.assert_array_equal(flux[~valid], 0.)
            assert np.all(np.isfinite(flux)) and np.all(np.isfinite(ivar))
            off_line = valid & (np.abs(w - 6500.) >= 1.)
            assert np.all(arm["signal_e"][off_line] == 0.)
            assert np.any(flux[off_line] < 0.) and np.any(flux[off_line] > 0.)
            if band == "R":
                assert np.any(arm["signal_e"] > 0.)


def test_convert_to_redrock_format_accepts_single_spectrum(tmp_path, monkeypatch):
    monkeypatch.setattr(spectral_library, "JUSTExposureTimeCalculator", _FakeCalculator)
    wave = np.array([4000.0, 5000.0, 6000.0])
    output = tmp_path / "single_redrock.fits"

    convert_to_redrock_format(
        wave,
        np.ones(wave.size),
        output,
        nproc=1,
        target_ids=[9],
    )

    with fits.open(output) as hdul:
        assert hdul["B_FLUX"].data.shape == (1, wave.size)
        assert hdul["SCORES"].data["TARGETID"].tolist() == [9]


def test_convert_to_redrock_format_validates_input_shapes(tmp_path):
    with np.testing.assert_raises_regex(ValueError, "strictly increasing"):
        convert_to_redrock_format(
            [4000.0, 3999.0],
            [1.0, 2.0],
            tmp_path / "invalid.fits",
            nproc=1,
        )

    with np.testing.assert_raises_regex(ValueError, "flux must have shape"):
        convert_to_redrock_format(
            [4000.0, 5000.0],
            [[1.0, 2.0, 3.0]],
            tmp_path / "invalid.fits",
            nproc=1,
        )
