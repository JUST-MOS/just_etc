"""
just_etc_api.py — JUST Exposure Time Calculator, User-Facing API
=================================================================
ETC_py_v1: high-level wrapper around ETC_py_optimized.py

Primary classes / functions
---------------------------
JUSTExposureTimeCalculator
    .set_obs_conditions(...)        — change observing conditions
    .compute_snr(wave_a, flux_flam, t_exp, n_exp)
        Given a spectrum (wavelength in Å, flux in FLAM) and exposure
        parameters, return per-pixel (wave, SNR, signal_counts,
        noise_variance) for each spectrograph arm.
    .solve_exposure_time(wave_a, flux_flam, target_snr, ref_wave_nm,
                         n_exp, ...)
        Given a spectrum and target SNR at a reference wavelength,
        return the required single-exposure time t_exp.

load_template(filepath)
    Load a non-stellar FITS BinTable template → (wave_Å, flux_FLAM).

normalize_to_mag(wave_a, flux_flam, target_mag, band)
    Normalise a spectrum to a given AB magnitude in a photometric band.
"""

import sys
import math
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

# ---------------------------------------------------------------------------
# Ensure local ETC engine is on the path
# ---------------------------------------------------------------------------
from .resources import DATA_DIR
from . import lenghu_sky

_V1_DIR = DATA_DIR

from . import ETC_py_optimized as ETC_py

# ---------------------------------------------------------------------------
# Speed of light constants
# ---------------------------------------------------------------------------
_C_NM_S  = 2.99792458e17   # nm / s
_C_AA_S  = 2.99792458e18   # Å  / s

# ---------------------------------------------------------------------------
# Band definitions for magnitude normalisation
# ---------------------------------------------------------------------------
_BAND_EFF_WAVE_AA = {
    # SDSS / Johnson broad-bands (Å)
    'u':  3543.0,
    'g':  4770.0,
    'r':  6231.0,
    'i':  7625.0,
    'z':  9134.0,
    'V':  5510.0,
    'B':  4400.0,
    'R':  6500.0,
    'I':  8060.0,
    # JUST spectrograph arm centres (approximate)
    'arm0': 4675.0,   # blue  365–570 nm
    'arm1': 6425.0,   # green 540–745 nm
    'arm2': 8225.0,   # red   720–925 nm
}

# Approximate FWHM window (Å) used when computing in-band average flux
_BAND_WINDOW_AA = {
    'u': 600, 'g': 1100, 'r': 1200, 'i': 1200, 'z': 1200,
    'V': 800, 'B': 800, 'R': 1500, 'I': 1500,
    'arm0': 2000, 'arm1': 2000, 'arm2': 2000,
}


# ===========================================================================
# Template loading
# ===========================================================================

def load_template(filepath):
    """
    Load a non-stellar galaxy spectral template from a FITS binary or ASCII table.

    The bundled library contains an empty primary HDU followed by a binary
    or ASCII table with WAVELENGTH and FLUX columns. Wavelengths are expected
    in Angstroms and flux density in erg/s/cm²/Å (FLAM).

    Parameters
    ----------
    filepath : str or Path

    Returns
    -------
    wave_aa : ndarray
        Wavelength array in Angstroms.
    flux_flam : ndarray
        Flux array in erg/s/cm²/Å  (FLAM).  The absolute normalisation is
        arbitrary — use normalize_to_mag() to set the desired flux level.
    """
    from .resources import template_path
    fpath = template_path(filepath)
    if not fpath.exists():
        raise FileNotFoundError(f"Template not found: {fpath}")

    with fits.open(fpath) as hdul:
        # Accept binary tables and the supplied infrared ASCII-table templates.
        tbl = None
        for hdu in hdul:
            if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
                tbl = hdu
                break
        if tbl is None:
            raise ValueError(f"No FITS table HDU found in {fpath}")

        cols = [c.name.upper() for c in tbl.columns]
        # wavelength column
        wave_col = next((c for c in tbl.columns if c.name.upper() in ('WAVELENGTH', 'WAVE', 'LAMBDA')), None)
        flux_col = next((c for c in tbl.columns if c.name.upper() in ('FLUX', 'FLAM', 'FFLUX')), None)

        if wave_col is None or flux_col is None:
            raise ValueError(
                f"Cannot identify WAVELENGTH / FLUX columns in {fpath}. "
                f"Found: {[c.name for c in tbl.columns]}"
            )

        wave_aa  = np.asarray(tbl.data[wave_col.name], dtype=np.float64)
        flux_flam = np.asarray(tbl.data[flux_col.name], dtype=np.float64)

    # Ensure ascending wavelength order
    sort_idx = np.argsort(wave_aa)
    wave_aa   = wave_aa[sort_idx]
    flux_flam = flux_flam[sort_idx]

    return wave_aa, flux_flam


def list_templates(template_dir=None):
    """
    Return a dict  { 'category/filename': Path }  of available FITS templates.

    Parameters
    ----------
    template_dir : Path or None
        Defaults to the bundled templates/.
    """
    if template_dir is None:
        template_dir = _V1_DIR / "templates"
    template_dir = Path(template_dir)
    found = {}
    for fits_file in sorted(template_dir.rglob("*.fits")):
        key = str(fits_file.relative_to(template_dir))
        found[key] = fits_file
    return found


# ===========================================================================
# Flux normalisation
# ===========================================================================

def normalize_to_mag(wave_aa, flux_flam, target_mag, band='r'):
    """
    Normalise a spectrum so that its AB magnitude in *band* equals *target_mag*.

    The normalised spectrum can be passed directly to
    JUSTExposureTimeCalculator.compute_snr().

    Parameters
    ----------
    wave_aa : ndarray
        Wavelength in Angstroms.
    flux_flam : ndarray
        Input flux in erg/s/cm²/Å (FLAM).  Absolute normalisation is arbitrary.
    target_mag : float
        Desired AB magnitude in *band*.
    band : str
        Photometric band name.  Supported:
        'u', 'g', 'r', 'i', 'z', 'V', 'B', 'R', 'I', 'arm0', 'arm1', 'arm2'.

    Returns
    -------
    flux_norm : ndarray
        Scaled flux in erg/s/cm²/Å.
    scale_factor : float
        Multiplicative scale factor applied.
    """
    band = band.lower() if band.lower() in _BAND_EFF_WAVE_AA else band
    if band not in _BAND_EFF_WAVE_AA:
        raise ValueError(
            f"Band '{band}' not recognised. Choose from {list(_BAND_EFF_WAVE_AA.keys())}"
        )

    eff_wave_aa = _BAND_EFF_WAVE_AA[band]
    half_window = _BAND_WINDOW_AA.get(band, 1000) / 2.0

    # Target flux density in erg/s/cm²/Hz (AB system)
    target_f_nu = 3.631e-20 * 10.0 ** (-0.4 * target_mag)

    # Convert to FLAM at the effective wavelength: F_λ = F_ν * c / λ²
    target_f_lambda = target_f_nu * _C_AA_S / (eff_wave_aa ** 2)   # erg/s/cm²/Å

    # Current mean FLAM in the band window
    mask = (wave_aa >= eff_wave_aa - half_window) & (wave_aa <= eff_wave_aa + half_window)
    if not np.any(mask):
        # Fall back to simple interpolation if the window is not covered
        current_f_lambda = float(np.interp(eff_wave_aa, wave_aa, flux_flam))
    else:
        current_f_lambda = float(np.mean(flux_flam[mask]))

    if current_f_lambda <= 0:
        raise ValueError(
            f"Template flux is zero or negative around {eff_wave_aa:.1f} Å. "
            "Cannot normalise."
        )

    scale_factor = target_f_lambda / current_f_lambda
    return flux_flam * scale_factor, scale_factor


# ===========================================================================
# Main ETC class
# ===========================================================================

class JUSTExposureTimeCalculator:
    """
    High-level wrapper around ETC_py_optimized for the JUST spectrograph.

    Examples
    --------
    >>> etc = JUSTExposureTimeCalculator()
    >>> wave, flux = load_template('galaxy/elliptical_001.fits')
    >>> flux, scale = normalize_to_mag(wave, flux, target_mag=20.0, band='r')
    >>> result = etc.compute_snr(wave, flux, t_exp=900.0, n_exp=4)
    >>> for arm in result:
    ...     print(arm['arm'], arm['wave_nm'], arm['snr'])
    """

    # Default JUST observing conditions
    _SKY_DEFAULTS = dict(pwv_mm=1.5, airglow_scale=1., sky_bands=None)
    _DEFAULTS = dict(
        **_SKY_DEFAULTS,
        skytype_hex='10003',
        sky_model='auto',
        seeing_fwhm_800=0.8,    # arcsec FWHM at 800 nm
        zenith_angle=lenghu_sky.ZENITH_DEG,  # fixed X=1.2 reference
        ebv=0.03,               # E(B-V)
        field_angle=0.675,      # degrees (typical field position)
        decenter=0.03,          # arcsec (fiber mis-centring)
        lunar_za=135.0,         # Moon zenith angle (>90  →  below horizon)
        lunar_angle=90.0,       # Moon–target separation (degrees)
        lunar_phase=0.25,       # Moon phase (0=new, 0.5=full, 1=new)
        sysfrac=0.01,           # Systematic sky-subtraction floor (rms/pixel)
        diffuse_stray=0.02,     # Diffuse stray light fraction
        r_eff=0.0,              # Galaxy effective radius (arcsec, 0 for point source)
    )

    def __init__(self, spec_file=None, calc_mode='accurate'):
        """
        Parameters
        ----------
        spec_file : str or Path, optional
            Path to the JUST spectrograph configuration file.
            Defaults to the bundled data/spec.dat.
        calc_mode : str
            ETC calculation precision mode: 'fast', 'balanced', or 'accurate'.
        """
        if spec_file is None:
            spec_file = _V1_DIR / 'spec.dat'
        self.spec_file = Path(spec_file)
        if not self.spec_file.exists():
            raise FileNotFoundError(f"Spectrograph config not found: {self.spec_file}")

        self.calc_mode = calc_mode
        self._obs_params = dict(self._DEFAULTS)  # mutable copy

        # Identical copies of the bundled JUST instrument share its site default.
        if self.spec_file.read_bytes() != (_V1_DIR / 'spec.dat').read_bytes():
            self._obs_params.update(sky_model='legacy', zenith_angle=45.)
        self._explicit_zenith = False

        # Load spectrograph configuration once
        self._spectro = ETC_py.SpectroAttrib()
        ETC_py.gsReadSpectrographConfig(str(self.spec_file), self._spectro)

        # Check for atmospheric data tables
        if not ETC_py.MODEL_DATA_AVAILABLE:
            warnings.warn(
                "ETC_py_optimized: modeldata.py not found — sky emission and "
                "atmospheric transmission tables are unavailable. "
                "Results may be incorrect.",
                RuntimeWarning
            )

    # ------------------------------------------------------------------
    # Public: configure observing conditions
    # ------------------------------------------------------------------

    def set_obs_conditions(self, **kwargs):
        """
        Update observing conditions.  Accepts any keyword from _DEFAULTS:
            seeing_fwhm_800, zenith_angle, ebv, field_angle, decenter,
            lunar_za, lunar_angle, lunar_phase, sysfrac, diffuse_stray,
            skytype_hex, sky_model. Explicit legacy sky codes select the legacy
            background unless a Lenghu model is also explicitly supplied.

        With sky_model='lenghu-dynamic', specify pwv_mm, airglow_scale
        and optionally sky_bands. Each band maps a name to (vacuum nm,
        photon response, sky AB mag per square arcsec). Only ground
        radiance changes. Switching out of this model clears these inputs.
        """
        unknown = set(kwargs) - set(self._DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown observing parameters: {unknown}")
        if 'skytype_hex' in kwargs and 'sky_model' not in kwargs:
            kwargs['sky_model'] = 'legacy'
        mode = kwargs.get('sky_model')
        if 'sky_model' in kwargs and mode not in lenghu_sky.MODELS:
            raise ValueError(f'Unknown sky_model {mode!r}')
        if kwargs.get('sky_model', self._obs_params['sky_model']) != 'lenghu-dynamic':
            if set(kwargs).intersection(self._SKY_DEFAULTS):
                raise ValueError("pwv_mm, airglow_scale and sky_bands require lenghu-dynamic")
            self._obs_params.update(self._SKY_DEFAULTS)
        if 'zenith_angle' in kwargs:
            self._explicit_zenith = True
        if mode in ('lenghu-dark', 'lenghu-half-moon'):
            # A named preset supplies its geometry. Explicit arguments in the
            # same call take precedence and are checked before use.
            self._obs_params.update(zenith_angle=lenghu_sky.ZENITH_DEG,
                                    lunar_za=45. if mode == 'lenghu-half-moon' else 135.,
                                    lunar_angle=60., lunar_phase=0.25)
            self._explicit_zenith = 'zenith_angle' in kwargs
        elif mode in ('legacy', 'auto') and not self._explicit_zenith:
            self._obs_params['zenith_angle'] = 45. if mode == 'legacy' else lenghu_sky.ZENITH_DEG
        self._obs_params.update(kwargs)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_obs(self):
        """Build an ObsAttrib from current _obs_params."""
        obs = ETC_py.ObsAttrib()
        obs.skytype       = int(self._obs_params['skytype_hex'], 16)
        obs.seeing_fwhm_800 = self._obs_params['seeing_fwhm_800']
        obs.zenithangle   = self._obs_params['zenith_angle']
        obs.EBV           = self._obs_params['ebv']
        obs.lunarZA       = self._obs_params['lunar_za']
        obs.lunarangle    = self._obs_params['lunar_angle']
        obs.lunarphase    = self._obs_params['lunar_phase']
        obs.sky_model = lenghu_sky.select_reference(self._obs_params["sky_model"], obs)
        if obs.sky_model == 'lenghu-dynamic':
            from .dynamic_sky import configure
            configure(obs, **{k: self._obs_params[k] for k in self._SKY_DEFAULTS})
        return obs

    def _configure_spectro(self, n_exp):
        """
        Apply systematics to the spectrograph object.

        sysfrac scales with sqrt(n_exp) because it represents a correlated
        floor that does not average down (as in the original C code).
        """
        sp = self._spectro
        sp.sysfrac       = self._obs_params['sysfrac'] * math.sqrt(n_exp)
        sp.diffuse_stray = self._obs_params['diffuse_stray']
        return sp

    def _set_mode(self):
        if hasattr(ETC_py, 'set_calculation_mode'):
            ETC_py.set_calculation_mode(self.calc_mode)

    def _arm_noise(self, obs, t_exp):
        """
        Pre-compute the noise vector for every arm.

        Returns
        -------
        list of (noise_vec, sample_factor) per arm.
        """
        sp = self._spectro
        fa = self._obs_params['field_angle']
        results = []
        for ia in range(sp.N_arms):
            noise, _sky, sf = ETC_py.gsGetNoise(sp, obs, ia, fa, t_exp, 0x0)
            results.append((noise, sf))
        return results

    def _source_atmospheric_transmission(self, obs, lambda_nm):
        """Atmospheric transmission of an astronomical source at wavelength [nm].

        The default is the existing ETC atmosphere. Research adapters may
        override this hook with an explicitly documented source transmission;
        it is separate from any ground-level sky-radiance calculation.
        """
        return ETC_py.gsAtmTrans(obs, lambda_nm, 0x0)

    @staticmethod
    def _flam_to_fnu_per_pixel(wave_nm, flux_flam_aa, dl_nm):
        """
        Convert F_λ  [erg/s/cm²/Å]  →  F_ν [erg/s/cm²/Hz] per l-pixel.

        F_ν = F_λ · λ² / c                   (λ in cm, c in cm/s)
        Then multiply by (Δλ_pixel / c) to get per-pixel.

        Here we work entirely in nm so:
            F_ν = F_λ [erg/s/cm²/Å] × 10 [Å/nm] × λ_nm² / c_nm_s

        Parameters
        ----------
        wave_nm : float
            Wavelength [nm].
        flux_flam_aa : float
            Flux density [erg/s/cm²/Å].
        dl_nm : float
            Pixel width [nm].

        Returns
        -------
        float  : F_ν per pixel [erg/s/cm²/Hz · (–)]  (same units expected by the ETC engine).
        """
        # F_lambda_nm = flux in erg/s/cm2/nm (1 Å = 0.1 nm, so *10)
        f_lambda_nm = flux_flam_aa * 10.0
        # F_nu = F_lambda * lambda^2 / c   (both in nm/nm-units system)
        f_nu = f_lambda_nm * wave_nm ** 2 / _C_NM_S   # erg/s/cm2/Hz
        # Multiply by c/lambda^2 * dl gives counts per pixel — but the ETC
        # engine expects F_nu (per Hz) and handles the dl conversion internally.
        return f_nu

    # ------------------------------------------------------------------
    # Public: SNR computation
    # ------------------------------------------------------------------

    def compute_snr(self, wave_aa, flux_flam, t_exp, n_exp=1,
                    galaxy_profile=None, offset_angle_deg=0., *, spectral_model="center"):
        """
        Compute per-pixel SNR for an arbitrary input spectrum.

        Parameters
        ----------
        wave_aa : array-like
            Finite, positive, strictly increasing wavelength samples in Angstroms.
        flux_flam : array-like
            Flux density in erg/s/cm²/Å (FLAM).  Use normalize_to_mag() to
            set the correct brightness before calling this method. Zero is a
            valid model. Masked, negative or nonfinite samples invalidate any linear
            interpolation that needs them.
        t_exp : float
            Single-exposure time in seconds.
        n_exp : int
            Number of co-added exposures.
        galaxy_profile : SersicProfile or None
            Optional elliptical Sersic profile. Its radius replaces the
            ``r_eff`` observing parameter for source coupling. None preserves
            the original circular-exponential ETC calculation.
        offset_angle_deg : float
            Direction of the fiber miscentering relative to the profile's
            major axis. Applied only when galaxy_profile is supplied.
        spectral_model : {"center", "just_lsf"}
            The default samples the source at pixel centers. Use "just_lsf"
            for piecewise-linear FLAM without an instrumental LSF. Integrate
            and disperse source electrons before adding detector noise.

        Returns
        -------
        list of dict, one per spectrograph arm, each containing:
            arm         : int    — arm index (0, 1, 2)
            wave_nm     : ndarray — wavelength grid [nm]
            wave_aa     : ndarray — wavelength grid [Å]
            flux_intrinsic : ndarray — model FLAM on the native grid
            response_e_per_flam : ndarray — e⁻ per unit FLAM per pixel per exposure
            valid_mask  : ndarray — usable pixels, including zero source flux
            snr         : ndarray — SNR per pixel (combined n_exp exposures)
            signal      : ndarray — source photon counts [e⁻/pixel/exposure]
            noise_var   : ndarray — effective variance [e⁻²/pixel/exposure],
                          including the sky floor scaled for n_exp
            snr_1exp    : ndarray — SNR using that effective variance

        With "just_lsf", flux_intrinsic is a bin mean. Additional keys are
        flux_model (noiseless calibrated FLAM), resolution (33 by npix, DESI
        DIA convention for bin-constant inputs), source_response_e_per_flam
        (incident pixel-center response), source_e_before_lsf (incident
        electrons per bin) and variance_components (terms of noise_var).
        The binned matrix loses subpixel information retained in flux_model.
        Only use output pixels where valid_mask is true.
        """
        if spectral_model not in ("center", "just_lsf"):
            raise ValueError("spectral_model must be 'center' or 'just_lsf'")
        self._set_mode()
        wave_aa = np.ma.asarray(wave_aa, dtype=np.float64).filled(np.nan)
        flux_flam = np.ma.asarray(flux_flam, dtype=np.float64).filled(np.nan)
        if (wave_aa.ndim != 1 or wave_aa.size < 2 or not np.all(np.isfinite(wave_aa))
                or np.any(wave_aa <= 0) or np.any(np.diff(wave_aa) <= 0)):
            raise ValueError("wave_aa requires at least two finite, positive, "
                             "strictly increasing samples")
        if flux_flam.shape != wave_aa.shape:
            raise ValueError("flux_flam must match the one-dimensional wave_aa grid")
        if not np.isfinite(t_exp) or t_exp <= 0:
            raise ValueError("t_exp must be finite and positive")
        if isinstance(n_exp, bool) or not isinstance(n_exp, (int, np.integer)) or n_exp < 1:
            raise ValueError("n_exp must be a positive integer")
        # Mask before interpolation so a bad endpoint cannot mimic a valid
        # continuum. Interpolate in Å to preserve exact native endpoints.
        model = np.where(np.isfinite(flux_flam) & (flux_flam >= 0), flux_flam, np.nan)

        obs = self._make_obs()
        sp  = self._configure_spectro(n_exp)
        fa  = self._obs_params['field_angle']
        de  = self._obs_params['decenter']

        geo_nodes = geo_values = None
        if galaxy_profile is not None:
            from .fiber_coupling import etc_fiber_fraction
            # The PSF and aperture fraction vary smoothly with wavelength.
            # Compute sparse nodes once, then interpolate on each native arm.
            geo_nodes = np.linspace(min(sp.lmin[:sp.N_arms]),
                                    max(sp.lmax[:sp.N_arms]), 21)
            geo_values = etc_fiber_fraction(galaxy_profile, sp, obs, geo_nodes,
                    decenter_arcsec=de, field_angle_deg=fa,
                    offset_angle_deg=offset_angle_deg)

        if spectral_model == "just_lsf":
            if getattr(self._arm_noise, "__func__", None) is not JUSTExposureTimeCalculator._arm_noise:
                raise ValueError("just_lsf requires the native background variance components")
        else:
            noise_list = self._arm_noise(obs, t_exp)

        results = []
        for ia in range(sp.N_arms):
            Npix   = sp.npix[ia]
            lmin   = sp.lmin[ia]   # nm
            dl     = sp.dl[ia]     # nm/pixel
            if spectral_model == "just_lsf":
                noise_vec, _, sf, terms = ETC_py.gsGetNoise(
                    sp, obs, ia, fa, t_exp, 0x0, return_components=True)
            else:
                noise_vec, sf = noise_list[ia]

            arm_wave_nm = lmin + dl * (np.arange(Npix) + 0.5)

            arm_wave_aa = arm_wave_nm * 10.0
            if spectral_model == "center":
                flux_interp_aa = np.interp(arm_wave_aa, wave_aa, model, left=np.nan, right=np.nan)
                supported = np.isfinite(flux_interp_aa)
                flux_interp_aa[~supported] = 0.0
            else:
                supported = np.ones(Npix, dtype=bool)

            response = np.zeros(Npix)
            for ipix in np.flatnonzero(supported):
                lambda_nm = arm_wave_nm[ipix]

                # Atmospheric transmission at this pixel
                atm = self._source_atmospheric_transmission(obs, lambda_nm)

                # Galactic extinction
                ext = 10.0 ** (-0.4 * ETC_py.gsGalactic_Alambda__EBV(lambda_nm) * obs.EBV)

                # Geometric throughput
                if geo_values is None:
                    re = self._obs_params.get('r_eff', 0.0)
                    geo = ETC_py.gsGeometricThroughput(sp, obs, lambda_nm, re, de, fa, 0x0)
                else:
                    geo = np.interp(lambda_nm, geo_nodes, geo_values)

                # Fraction of light in spectral trace
                frac_trace = ETC_py.gsFracTrace(sp, obs, ia, lambda_nm, 0)

                # Effective collecting area [cm²]
                aeff = ETC_py.gsAeff(sp, obs, ia, lambda_nm, fa) * 1e4  # m² → cm²

                # F_nu * dnu = FLAM * (10 * dl_nm). The electron response
                # depends on the optics and pixel width, even for a blank sky.
                response[ipix] = (10.0 * dl * atm * ext * geo * frac_trace
                                  * ETC_py.PHOTONS_PER_ERG_1NM * lambda_nm * t_exp * aeff)

            valid = supported & np.isfinite(response) & (response > 0)
            response[~valid] = 0.
            extra = {}
            if obs.sky_model == 'lenghu-dynamic':
                extra['sky_metadata'] = dict(obs.sky_metadata)
            if spectral_model == "just_lsf":
                from .forward import project_source
                extra["source_response_e_per_flam"] = response
                flux_interp_aa, signal, valid, response, resolution, incident = project_source(
                    sp, obs, ia, wave_aa, model, response)
                extra.update(spectral_model=spectral_model, resolution=resolution,
                             source_e_before_lsf=incident)
            else:
                signal = flux_interp_aa * response
            noise_out = sf * signal + noise_vec
            valid &= np.isfinite(noise_out) & (noise_out > 0)
            signal[~valid] = 0.
            noise_out[~valid] = 0.
            if spectral_model == "just_lsf":
                extra["flux_model"] = np.divide(signal, response, out=np.zeros(Npix), where=valid)
                terms["source"] = sf * signal
                extra["variance_components"] = {name: np.where(valid, var, 0.)
                                                for name, var in terms.items()}
            snr_1exp = np.divide(signal, np.sqrt(noise_out), out=np.zeros(Npix), where=valid)

            results.append(dict(
                arm       = ia,
                sky_model = obs.sky_model,
                wave_nm   = arm_wave_nm,
                wave_aa   = arm_wave_aa,
                flux_intrinsic = flux_interp_aa,
                response_e_per_flam = response,
                valid_mask = valid,
                snr_1exp  = snr_1exp,
                snr       = snr_1exp * math.sqrt(n_exp),
                signal    = signal,
                noise_var = noise_out,
                **extra,
            ))

        return results

    # ------------------------------------------------------------------
    # Public: simulate mock observation (intrinsic vs noisy observed spectrum)
    # ------------------------------------------------------------------

    def simulate_mock_observation(self, wave_aa, flux_flam, t_exp, n_exp=1, seed=None,
                                  galaxy_profile=None, offset_angle_deg=0., *,
                                  spectral_model="center"):
        """
        Simulate a mock 1D observed spectrum for JUST based on physical noise modeling.

        Parameters
        ----------
        wave_aa : array-like
            Intrinsic input wavelength in Angstroms.
        flux_flam : array-like
            Intrinsic input flux density in erg/s/cm²/Å (FLAM).
        t_exp : float
            Single-exposure time in seconds.
        n_exp : int
            Number of co-added exposures.
        seed : int or None, optional
            Random seed for reproducible noise realization.
        galaxy_profile : SersicProfile or None
            Optional elliptical galaxy profile for the fiber coupling.
        offset_angle_deg : float
            Direction of fiber miscentering relative to the major axis.
        spectral_model : {"center", "just_lsf"}
            See compute_snr. Supply a spectrum without instrumental
            broadening for "just_lsf". No deconvolution is performed.

        Returns
        -------
        list of dict, one per spectrograph arm, each containing:
            arm            : int — arm index (0, 1, 2)
            wave_aa        : ndarray — wavelength grid [Å]
            flux_intrinsic : ndarray — native input samples or bin means [erg/s/cm²/Å]
            flux_mock      : ndarray — simulated noisy observed spectrum [erg/s/cm²/Å]
            signal_e       : ndarray — total co-added source photon counts [e⁻]
            noise_e        : ndarray — total noise standard deviation [e⁻]
            response_e_per_flam : ndarray — co-added e⁻ per unit physical FLAM
            valid_mask     : ndarray — calibrated pixels, independent of noise sign
            snr            : ndarray — per-pixel SNR

        With "just_lsf", the additional outputs described in compute_snr
        refer to the coadd. variance_components sum to noise_e squared,
        with a fully correlated sky residual across identical exposures.
        flux_model is the expectation of flux_mock on valid pixels.
        """
        options = {}
        if galaxy_profile is not None:
            options.update(galaxy_profile=galaxy_profile, offset_angle_deg=offset_angle_deg)
        if spectral_model != "center":
            options["spectral_model"] = spectral_model
        results_snr = self.compute_snr(wave_aa, flux_flam, t_exp=t_exp, n_exp=n_exp, **options)
        rng = np.random.default_rng(seed)

        mock_results = []
        for arm in results_snr:
            ia      = arm['arm']
            w_arm   = arm['wave_aa']
            snr     = arm['snr']
            sig_exp = arm['signal']     # e⁻ per pixel per exposure
            var_exp = arm['noise_var']  # e⁻² per pixel per exposure

            # Total counts and noise variance over n_exp co-added exposures
            sig_tot = sig_exp * n_exp
            var_tot = var_exp * n_exp
            std_tot = np.sqrt(np.maximum(var_tot, 0.0))

            response = arm["response_e_per_flam"] * n_exp
            valid = arm["valid_mask"]

            # Draw random Gaussian noise realization in electron space (symmetric unbiased noise)
            noise_e_rand = rng.normal(0.0, std_tot)
            obs_e = sig_tot + noise_e_rand

            # Convert noisy electrons back to flux density [erg/s/cm²/Å]
            f_mock = np.divide(obs_e, response, out=np.zeros_like(obs_e), where=valid)

            extra = {}
            if 'sky_metadata' in arm:
                extra['sky_metadata'] = dict(arm['sky_metadata'])
            if spectral_model == "just_lsf":
                extra.update(spectral_model=spectral_model, resolution=arm["resolution"],
                             flux_model=arm["flux_model"],
                             source_response_e_per_flam=arm["source_response_e_per_flam"] * n_exp,
                             source_e_before_lsf=arm["source_e_before_lsf"] * n_exp,
                             variance_components={name: n_exp * var for name, var in
                                                  arm["variance_components"].items()})
            mock_results.append(dict(
                arm            = ia,
                sky_model      = arm["sky_model"],
                wave_aa        = w_arm,
                flux_intrinsic = arm["flux_intrinsic"],
                response_e_per_flam = response,
                valid_mask     = valid,
                flux_mock      = f_mock,
                signal_e       = sig_tot,
                noise_e        = std_tot,
                snr            = snr,
                **extra,
            ))

        return mock_results

    # ------------------------------------------------------------------
    # Public: solve for exposure time
    # ------------------------------------------------------------------

    def solve_exposure_time(self, wave_aa, flux_flam, target_snr,
                            ref_wave_nm, n_exp=1,
                            t_exp_init=600.0,
                            t_exp_min=10.0, t_exp_max=86400.0,
                            rtol=0.01, max_iter=12, galaxy_profile=None,
                            offset_angle_deg=0., *, spectral_model="center"):
        """
        Find the single-exposure time *t_exp* such that the continuum SNR
        at *ref_wave_nm* (after *n_exp* exposures) equals *target_snr*.

        Algorithm
        ---------
        1. Compute SNR(t_init).
        2. Use SNR ∝ √t approximation to refine the initial estimate.
        3. Iterate with the Illinois secant/bisection hybrid until
           ``abs(SNR - target_snr) / target_snr < rtol``  or max_iter reached.

        Parameters
        ----------
        wave_aa : array-like
            Wavelength in Angstroms.
        flux_flam : array-like
            Flux in erg/s/cm²/Å.
        target_snr : float
            Positive finite SNR after n_exp exposures.
        ref_wave_nm : float
            Reference wavelength in nm at which the SNR condition is applied.
            Must lie within the wavelength range of at least one spectrograph arm.
        n_exp : int
            Number of co-added exposures.
        t_exp_init : float
            Initial guess for single-exposure time [s].
        t_exp_min, t_exp_max : float
            Search bounds [s].
        rtol : float
            Relative tolerance on SNR convergence (default 1 %).
        max_iter : int
            Maximum number of ETC evaluations.
        galaxy_profile : SersicProfile or None
            Optional elliptical galaxy profile for the fiber coupling.
        offset_angle_deg : float
            Direction of fiber miscentering relative to the major axis.
        spectral_model : {"center", "just_lsf"}
            See compute_snr. For "just_lsf", use the first arm with valid
            coverage at the reference wavelength. The target is per pixel.

        Returns
        -------
        dict with keys:
            t_exp       : float — solved single-exposure time [s]
            t_total     : float — total integration time = t_exp × n_exp [s]
            snr_achieved: float — SNR at ref_wave_nm at convergence
            n_iter      : int   — number of iterations used
            converged   : bool
            arm         : int   — arm index where ref_wave_nm was found
        """
        if not np.isfinite(target_snr) or target_snr <= 0:
            raise ValueError("target_snr must be finite and positive")
        self._set_mode()

        options = {}
        if galaxy_profile is not None:
            options.update(galaxy_profile=galaxy_profile, offset_angle_deg=offset_angle_deg)
        if spectral_model != "center":
            options["spectral_model"] = spectral_model

        def _snr_at_t(t):
            """Return SNR at ref_wave_nm for a given t_exp."""
            r = self.compute_snr(wave_aa, flux_flam, t_exp=t, n_exp=n_exp, **options)
            for arm_res in r:
                wn = arm_res['wave_nm']
                if wn[0] <= ref_wave_nm <= wn[-1]:
                    if spectral_model == "just_lsf":
                        # Both interpolation endpoints must be calibrated.
                        hi = np.searchsorted(wn, ref_wave_nm)
                        lo = hi if wn[hi] == ref_wave_nm else hi - 1
                        if not arm_res["valid_mask"][lo:hi + 1].all():
                            continue
                    snr_arr = arm_res['snr']
                    arm_idx = arm_res['arm']
                    # Interpolate SNR at the exact reference wavelength
                    snr_val = float(np.interp(ref_wave_nm, wn, snr_arr))
                    return snr_val, arm_idx
            raise ValueError(
                f"ref_wave_nm={ref_wave_nm:.1f} nm is not covered by any usable "
                f"JUST spectrograph arm (arms cover "
                f"{self._spectro.lmin[0]:.0f}–{self._spectro.lmax[self._spectro.N_arms-1]:.0f} nm)."
            )

        # --- Step 1: initial evaluation ---
        snr0, arm_found = _snr_at_t(t_exp_init)
        n_iter = 1

        if snr0 <= 0:
            raise RuntimeError(
                f"SNR is zero at ref_wave_nm={ref_wave_nm:.1f} nm with "
                f"t_exp={t_exp_init:.1f} s. Check that the spectrum has "
                "non-zero flux at that wavelength."
            )

        # --- Step 2: √t scaling estimate ---
        t_guess = t_exp_init * (target_snr / snr0) ** 2
        t_guess = float(np.clip(t_guess, t_exp_min, t_exp_max))

        snr1, _ = _snr_at_t(t_guess)
        n_iter += 1

        # Check convergence already
        if abs(snr1 - target_snr) / target_snr < rtol:
            return dict(t_exp=t_guess, t_total=t_guess * n_exp,
                        snr_achieved=snr1, n_iter=n_iter,
                        converged=True, arm=arm_found)

        # --- Step 3: Illinois false-position / bisection hybrid ---
        # We need to bracket the root  f(t) = SNR(t) - target_snr = 0.
        # SNR increases monotonically with t, so:
        #   f(t_lo) < 0  <=>  SNR(t_lo) < target_snr  → t_lo is too short
        #   f(t_hi) > 0  <=>  SNR(t_hi) > target_snr  → t_hi is too long

        # Build an initial bracket from the two points we already have
        pts = sorted([(t_exp_init, snr0), (t_guess, snr1)], key=lambda x: x[0])
        (t_lo, s_lo), (t_hi, s_hi) = pts

        # Expand bracket if both points are on the same side
        if s_lo > target_snr and s_hi > target_snr:
            # Both too fast: shrink toward t_min
            t_lo, s_lo = t_exp_min, _snr_at_t(t_exp_min)[0]; n_iter += 1
        elif s_lo < target_snr and s_hi < target_snr:
            # Both too slow: expand toward t_max
            t_hi, s_hi = t_exp_max, _snr_at_t(t_exp_max)[0]; n_iter += 1

        converged = False
        for _ in range(max_iter - n_iter):
            if n_iter >= max_iter:
                break
            if abs(s_hi - target_snr) / target_snr < rtol:
                t_guess, snr1 = t_hi, s_hi;  converged = True;  break
            if abs(s_lo - target_snr) / target_snr < rtol:
                t_guess, snr1 = t_lo, s_lo;  converged = True;  break

            # Illinois secant step
            ds = s_hi - s_lo
            if abs(ds) < 1e-12:
                t_new = 0.5 * (t_lo + t_hi)
            else:
                t_new = t_lo + (target_snr - s_lo) * (t_hi - t_lo) / ds
            t_new = float(np.clip(t_new, t_exp_min, t_exp_max))

            snr_new, _ = _snr_at_t(t_new)
            n_iter += 1

            if snr_new < target_snr:
                t_lo, s_lo = t_new, snr_new
            else:
                t_hi, s_hi = t_new, snr_new

            t_guess, snr1 = t_new, snr_new
            if abs(snr_new - target_snr) / target_snr < rtol:
                converged = True;  break

        return dict(t_exp=t_guess, t_total=t_guess * n_exp,
                    snr_achieved=snr1, n_iter=n_iter,
                    converged=converged, arm=arm_found)


# ===========================================================================
# Quick self-test
# ===========================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("JUST ETC API -- Self-test")
    print("=" * 60)

    # --- 1. List available templates ---
    templates = list_templates()
    print(f"\nFound {len(templates)} templates:")
    for k in list(templates.keys())[:6]:
        print(f"  {k}")
    if len(templates) > 6:
        print(f"  ... and {len(templates)-6} more.")

    # --- 2. Load and normalise an elliptical galaxy template ---
    tpl_path = _V1_DIR / "templates" / "galaxy" / "elliptical_001.fits"
    if tpl_path.exists():
        wave, flux = load_template(tpl_path)
        print(f"\nLoaded elliptical template: {len(wave)} points, "
              f"λ=[{wave[0]:.0f}, {wave[-1]:.0f}] Å")

        flux_norm, sf = normalize_to_mag(wave, flux, target_mag=20.0, band='r')
        print(f"Normalised to r=20 AB mag (scale factor = {sf:.4e})")

        # --- 3. Compute SNR ---
        print("\nComputing SNR (t_exp=900s, n_exp=4, 'fast' mode)...")
        etc = JUSTExposureTimeCalculator(calc_mode='fast')
        result = etc.compute_snr(wave, flux_norm, t_exp=900.0, n_exp=4)

        for arm in result:
            ia   = arm['arm']
            snr  = arm['snr']
            wn   = arm['wave_nm']
            mask = snr > 0
            if np.any(mask):
                msnr = np.nanmedian(snr[mask])
                print(f"  Arm {ia} ({wn[0]:.0f}–{wn[-1]:.0f} nm): "
                      f"median SNR = {msnr:.2f}")
            else:
                print(f"  Arm {ia}: no valid SNR pixels")

        # --- 4. Solve for t_exp to reach SNR=10 at 600 nm ---
        print("\nSolving for t_exp to reach SNR=10 at 600 nm (n_exp=4)...")
        sol = etc.solve_exposure_time(wave, flux_norm,
                                      target_snr=10.0, ref_wave_nm=600.0,
                                      n_exp=4, t_exp_init=900.0)
        print(f"  t_exp  = {sol['t_exp']:.1f} s  "
              f"(total = {sol['t_total']/60:.1f} min)")
        print(f"  SNR achieved = {sol['snr_achieved']:.3f}")
        print(f"  Converged: {sol['converged']}  ({sol['n_iter']} iterations)")
    else:
        print(f"\nTemplate not found at {tpl_path} — skipping compute_snr test.")

    print("\nSelf-test complete.")
