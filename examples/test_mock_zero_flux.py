"""A clipped negative template sample must not gain blank-sky weight."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from simulate_mock_spectrum import simulate_mock_spectrum


def test_template_zero_and_negative_values_have_different_weights(tmp_path):
    wave = np.arange(3600., 9301.)
    flux = np.ones_like(wave)
    flux[wave == 6300.] = -1.
    flux[(wave >= 6399.) & (wave <= 6401.)] = 0.
    template = tmp_path / "model.fits"
    Table(dict(WAVELENGTH=wave, FLUX=flux)).write(template)
    with pytest.warns(RuntimeWarning, match="negative"):
        path = simulate_mock_spectrum(template=template, redshift=0., exposures=1,
                                      output=tmp_path / "mock.fits")
    with fits.open(path, checksum=True) as hdul:
        w = hdul["R_WAVELENGTH"].data
        np.testing.assert_array_equal(hdul["R_IVAR"].data[0] > 0, np.abs(w - 6300.) >= 1.)
        assert np.all(hdul["R_IVAR"].data[0, np.abs(w - 6400.) < 1.] > 0)


def test_template_lsf_is_opt_in(tmp_path):
    template = tmp_path / "continuum.fits"
    Table(dict(WAVELENGTH=[3600., 6200., 9300.], FLUX=[1., 1., 1.])).write(template)
    path = simulate_mock_spectrum(template=template, redshift=0., exposures=1,
                                  spectral_model="just_lsf", output=tmp_path / "physical.fits")
    with fits.open(path, checksum=True) as hdul:
        assert hdul[0].header["SPECMOD"] == "just_lsf"
        assert hdul["B_RESOLUTION"].data.shape == (1, 33, 4096)
        assert np.count_nonzero(hdul["Z_IVAR"].data) == 4064
