import numpy as np
from astropy.io import fits

from just_etc import write_redrock_mock_spectrum


def _mock_arm(arm):
    wave = np.array([4000.0, 4001.0]) + 2000.0 * arm
    intrinsic = np.array([2.0e-17, 4.0e-17])
    return {
        "arm": arm,
        "wave_aa": wave,
        "flux_intrinsic": intrinsic,
        "flux_mock": np.array([3.0e-17, 5.0e-17]),
        "signal_e": np.array([10.0, 20.0]),
        "noise_e": np.array([5.0, 10.0]),
        "snr": np.array([2.0, 2.0]),
    }


def test_write_redrock_mock_spectrum(tmp_path):
    output = tmp_path / "mock.fits"
    result = write_redrock_mock_spectrum(
        output,
        [_mock_arm(arm) for arm in range(3)],
        target_id=123,
        ra=12.5,
        dec=-1.5,
        primary_metadata={"SIMZ": (0.1, "Input redshift")},
    )

    assert result == output
    with fits.open(output, checksum=True) as hdul:
        assert [hdu.name for hdu in hdul] == [
            "PRIMARY",
            "FIBERMAP",
            "B_WAVELENGTH",
            "B_FLUX",
            "B_IVAR",
            "B_RESOLUTION",
            "R_WAVELENGTH",
            "R_FLUX",
            "R_IVAR",
            "R_RESOLUTION",
            "Z_WAVELENGTH",
            "Z_FLUX",
            "Z_IVAR",
            "Z_RESOLUTION",
            "SCORES",
        ]
        assert hdul[0].header["SIMZ"] == 0.1
        assert hdul["FIBERMAP"].data["TARGETID"][0] == 123
        np.testing.assert_allclose(hdul["B_FLUX"].data, [[3.0, 5.0]])
        np.testing.assert_allclose(hdul["B_IVAR"].data, [[1.0, 0.25]])
        assert hdul["B_RESOLUTION"].data.shape == (1, 1, 2)
        assert all(hdu.verify_checksum() == 1 for hdu in hdul)


def test_write_redrock_mock_spectrum_rejects_wrong_arm_count(tmp_path):
    with np.testing.assert_raises_regex(ValueError, "expected 3 spectrograph arms"):
        write_redrock_mock_spectrum(tmp_path / "bad.fits", [_mock_arm(0)])


def test_redrock_zero_source_weights_and_explicit_mask(tmp_path):
    arms = [_mock_arm(i) for i in range(3)]
    for arm in arms:
        # A flux of one Redrock unit gives 10 electrons. At 5 e- noise,
        # sigma is 0.5 Redrock units, even for a negative draw on blank sky.
        arm.update(flux_intrinsic=np.array([0., 4e-17]),
                   signal_e=np.array([0., 20.]), flux_mock=np.array([-5e-18, 5e-17]),
                   snr=np.array([0., 2.]), response_e_per_flam=np.array([1e18, 5e17]),
                   valid_mask=np.array([True, False]))
    arms[1]["response_e_per_flam"][0] = 0.
    arms[2]["flux_mock"][0] = np.nan
    path = write_redrock_mock_spectrum(tmp_path / "zero.fits", arms)
    with fits.open(path, checksum=True) as hdul:
        np.testing.assert_array_equal(hdul["B_IVAR"].data, [[4., 0.]])
        np.testing.assert_array_equal(hdul["B_FLUX"].data, [[-.5, 0.]])
        for band in ("R", "Z"):
            np.testing.assert_array_equal(hdul[band + "_IVAR"].data, 0.)
            np.testing.assert_array_equal(hdul[band + "_FLUX"].data, 0.)
        assert hdul["SCORES"].data["MEDIAN_RAW_FLUX_B"][0] == -.5
        assert all(hdu.verify_checksum() == 1 for hdu in hdul)


def test_redrock_legacy_zero_has_no_recoverable_response(tmp_path):
    arms = [_mock_arm(i) for i in range(3)]
    arms[0]["flux_intrinsic"][0] = arms[0]["signal_e"][0] = 0.
    arms[1]["flux_mock"] = np.ma.array(arms[1]["flux_mock"], mask=[False, True])
    arms[2]["noise_e"] = np.ma.array(arms[2]["noise_e"], mask=[True, False])
    path = write_redrock_mock_spectrum(tmp_path / "legacy.fits", arms)
    with fits.open(path) as hdul:
        np.testing.assert_array_equal(hdul["B_IVAR"].data, [[0., .25]])
        np.testing.assert_array_equal(hdul["R_IVAR"].data, [[1., 0.]])
        np.testing.assert_array_equal(hdul["Z_IVAR"].data, [[0., .25]])
