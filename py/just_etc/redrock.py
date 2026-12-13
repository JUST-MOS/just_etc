"""Helpers for writing JUST mock observations in a Redrock FITS layout."""

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table


ARM_BANDS = ("b", "r", "z")
FLUX_UNIT = "10**-17 erg/(s cm**2 Angstrom)"
IVAR_UNIT = "10**34 (s**2 cm**4 Angstrom**2)/erg**2"


def _arm_array(values):
    """Carry masked samples into the finite-value checks for legacy arrays."""
    return np.ma.asarray(values, dtype=np.float64).filled(np.nan)


def _arm_resolution(arm, nwave, spectral_model):
    """One float32 DESI DIA array. Data[k, j] maps column j to j + k - half."""
    if arm.get("spectral_model", "center") != spectral_model:
        raise ValueError("spectral_model must match across all arms and targets")
    if spectral_model == "center":
        return np.ones((1, nwave), dtype=np.float32)
    if spectral_model != "just_lsf":
        raise ValueError("spectral_model must be 'center' or 'just_lsf'")
    from .forward import NDIAG

    # A convolved signal cannot be divided by intrinsic FLAM to recover
    # the calibration, even at positive input flux.
    for key in ("valid_mask", "response_e_per_flam", "sky_model", "resolution"):
        if arm.get(key) is None:
            raise ValueError(f"just_lsf requires {key} for each arm")
    data = _arm_array(arm["resolution"])
    if nwave <= NDIAG or data.shape != (NDIAG, nwave):
        raise ValueError(f"expected resolution shape ({NDIAG}, {nwave}) with nwave > {NDIAG}")
    if (not np.all(np.isfinite(data)) or np.any(data < 0.)
            or np.any(data > np.finfo(np.float32).max)):
        raise ValueError("resolution must be finite, nonnegative and representable as float32")
    return data.astype(np.float32)


def _set_lsf_header(header, sky_model):
    """Record physical assumptions on the optional forward-model path."""
    from .forward import NSUBPIX

    header["SPECMOD"] = "just_lsf"
    header["LSFMODEL"] = ("gsSpectroDist", "Theoretical optical kernel")
    header["INPUTLSF"] = ("none", "Assumed instrumental broadening of input")
    header["NSUBPIX"] = (NSUBPIX, "Subpixels per native pixel")
    header["SKYMODEL"] = sky_model


def _sky_metadata(arms):
    """Reject inconsistent conditions before writing a shared sky header."""
    if not any(a.get("sky_model") == "lenghu-dynamic" for a in arms):
        return {}
    meta = arms[0].get("sky_metadata")
    if not meta or any(a.get("sky_model") != "lenghu-dynamic" or
                       a.get("sky_metadata") != meta for a in arms):
        raise ValueError("Dynamic sky_metadata must match across all arms")
    return meta


def _band_hdus(band, wavelength, flux, ivar, resolution):
    """Build one band's FITS images, including a target axis for the DIA data."""
    wave_hdu = fits.ImageHDU(wavelength, name=f"{band}_WAVELENGTH")
    wave_hdu.header["BUNIT"] = "Angstrom"
    flux_hdu = fits.ImageHDU(flux, name=f"{band}_FLUX")
    flux_hdu.header["BUNIT"] = FLUX_UNIT
    ivar_hdu = fits.ImageHDU(ivar, name=f"{band}_IVAR")
    ivar_hdu.header["BUNIT"] = IVAR_UNIT
    return wave_hdu, flux_hdu, ivar_hdu, fits.ImageHDU(resolution, name=f"{band}_RESOLUTION")


def _flux_and_ivar(arm_result):
    """Convert one ETC mock arm from physical FLAM to Redrock units."""
    intrinsic = _arm_array(arm_result["flux_intrinsic"])
    mock_flux = _arm_array(arm_result["flux_mock"])
    signal_e = _arm_array(arm_result["signal_e"])
    noise_e = _arm_array(arm_result["noise_e"])

    if not (intrinsic.shape == mock_flux.shape == signal_e.shape == noise_e.shape):
        raise ValueError("ETC arm flux, signal, and noise arrays must have matching shapes")

    valid = (np.isfinite(intrinsic) & (intrinsic >= 0.)
             & np.isfinite(signal_e) & (signal_e >= 0.)
             & np.isfinite(noise_e) & (noise_e > 0.) & np.isfinite(mock_flux))
    if "valid_mask" in arm_result:
        mask = np.ma.asarray(arm_result["valid_mask"]).filled(False)
        if mask.shape != valid.shape or mask.dtype.kind != "b":
            raise ValueError("valid_mask must be a boolean array matching the arm flux")
        valid &= mask
    if "response_e_per_flam" in arm_result:
        response = _arm_array(arm_result["response_e_per_flam"])
        if response.shape != valid.shape:
            raise ValueError("response_e_per_flam must match the arm flux shape")
    else:
        # Older dictionaries cannot determine a response at zero model flux.
        response = np.divide(signal_e, intrinsic, out=np.zeros_like(intrinsic),
                             where=valid & (intrinsic > 0.))
    valid &= np.isfinite(response) & (response > 0.)

    # One output flux unit gives R * 1e-17 electrons. Mask values that cannot
    # be represented in the float32 FITS images, including underflowed IVAR.
    flux = np.zeros_like(mock_flux, dtype=np.float32)
    ivar = np.zeros_like(flux)
    with np.errstate(over="ignore", under="ignore"):
        flux[valid] = mock_flux[valid] * 1e17
        ivar[valid] = (response[valid] * 1e-17 / noise_e[valid]) ** 2
    bad = ~np.isfinite(flux) | ~np.isfinite(ivar) | (ivar <= 0.)
    flux[bad] = ivar[bad] = 0.
    return flux, ivar


def _build_fibermap(target_id, ra, dec):
    """Return the minimal DESI-style target metadata used by ``rrdesi``."""
    return Table({
        "TARGETID": np.array([target_id], dtype=np.int64),
        "TARGET_RA": np.array([ra], dtype=np.float64),
        "TARGET_DEC": np.array([dec], dtype=np.float64),
        "RA": np.array([ra], dtype=np.float64),
        "DEC": np.array([dec], dtype=np.float64),
        "OBJTYPE": np.array(["TGT"], dtype="U3"),
        "DESI_TARGET": np.array([1], dtype=np.int64),
        "COADD_FIBERSTATUS": np.array([0], dtype=np.int32),
        "TILEID": np.array([0], dtype=np.int32),
        "PETAL_LOC": np.array([0], dtype=np.int16),
        "FIBER": np.array([0], dtype=np.int32),
        "SPECTROGRAPH": np.array([0], dtype=np.int16),
    })


def write_redrock_mock_spectrum(
    output,
    mock_observation,
    *,
    target_id=10001,
    ra=150.0,
    dec=2.0,
    primary_metadata=None,
):
    """Write one JUST ETC mock observation in a Redrock-compatible layout.

    Parameters
    ----------
    output : str or pathlib.Path
        Destination FITS filename.
    mock_observation : sequence of dict
        Three-arm result returned by
        :meth:`just_etc.JUSTExposureTimeCalculator.simulate_mock_observation`.
    target_id : int
        Unique Redrock target identifier.
    ra, dec : float
        ICRS sky coordinates in degrees.
    primary_metadata : mapping, optional
        Extra FITS primary-header entries. Values may be scalars or
        ``(value, comment)`` tuples accepted by Astropy.

    Returns
    -------
    pathlib.Path
        The output path.

    Notes
    -----
    IVAR = 0 masks unsupported or uncalibrated pixels. Covered zero-flux
    models have positive IVAR when the mock supplies an electron response.
    The sign of a noisy FLUX measurement never determines its weight.
    The default center-sampled model writes an identity matrix. For
    ``just_lsf``, RESOLUTION stores the calibrated theoretical JUST matrix
    in DESI diagonal order. Its input must be free of instrumental broadening.
    """
    output = Path(output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    if len(mock_observation) != len(ARM_BANDS):
        raise ValueError(
            f"expected {len(ARM_BANDS)} spectrograph arms, got {len(mock_observation)}"
        )

    primary = fits.PrimaryHDU()
    primary.header["ORIGIN"] = "JUST ETC"
    primary.header["CONTENT"] = "Redrock-compatible simulated spectra"
    if primary_metadata is not None:
        for key, value in primary_metadata.items():
            primary.header[key] = value

    hdus = [
        primary,
        fits.BinTableHDU(_build_fibermap(target_id, ra, dec), name="FIBERMAP"),
    ]
    score_columns = {"TARGETID": np.array([target_id], dtype=np.int64)}
    spectral_model = mock_observation[0].get("spectral_model", "center")

    for expected_arm, arm_result in enumerate(mock_observation):
        arm = int(arm_result["arm"])
        if arm != expected_arm:
            raise ValueError(
                f"unexpected spectrograph arm order: {arm} at index {expected_arm}"
            )

        band_name = ARM_BANDS[arm].upper()
        wavelength = _arm_array(arm_result["wave_aa"])
        flux, ivar = _flux_and_ivar(arm_result)
        snr = np.asarray(arm_result["snr"], dtype=np.float64)
        if wavelength.ndim != 1 or wavelength.shape != flux.shape or snr.shape != flux.shape:
            raise ValueError(f"arm {arm} wavelength, flux, and SNR must be matching 1D arrays")
        if not np.all(np.isfinite(wavelength)) or not np.all(np.diff(wavelength) > 0.0):
            raise ValueError(f"arm {arm} wavelength grid must be finite and strictly increasing")

        resolution = _arm_resolution(arm_result, wavelength.size, spectral_model)
        hdus.extend(_band_hdus(band_name, wavelength, flux[None, :], ivar[None, :],
                               resolution[None, :, :]))

        valid = ivar > 0.0
        score_columns[f"INTEG_RAW_FLUX_{band_name}"] = np.array(
            [np.mean(flux[valid]) if np.any(valid) else 0.0], dtype=np.float32
        )
        score_columns[f"MEDIAN_RAW_FLUX_{band_name}"] = np.array(
            [np.median(flux[valid]) if np.any(valid) else 0.0], dtype=np.float32
        )
        score_columns[f"SNR_{band_name}"] = np.array(
            [np.nanmedian(snr[valid]) if np.any(valid) else 0.0], dtype=np.float32
        )

    if spectral_model == "just_lsf":
        sky = mock_observation[0]["sky_model"]
        if any(arm["sky_model"] != sky for arm in mock_observation):
            raise ValueError("sky_model must match across all arms")
        _set_lsf_header(primary.header, sky)
    metadata = _sky_metadata(mock_observation)
    if metadata:
        primary.header.update(metadata)
        primary.header["SKYMODEL"] = "lenghu-dynamic"
    hdus.append(fits.BinTableHDU(Table(score_columns), name="SCORES"))
    fits.HDUList(hdus).writeto(output, overwrite=True, checksum=True)
    return output
