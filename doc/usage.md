# API and scientific conventions

## Spectra and instrument data

```python
from just_etc import (
    JUSTExposureTimeCalculator, load_template, list_templates, normalize_to_mag,
)

templates = list_templates()  # category/filename -> installed Path
wave, flux = load_template("starburst/sb4_kinney_fuv_001.fits")
flux, scale = normalize_to_mag(wave, flux, target_mag=21.5, band="r")
etc = JUSTExposureTimeCalculator(calc_mode="fast")
```

`load_template` accepts an existing local file (absolute or relative), a bundled
`category/filename`, or `templates/category/filename`. Existing local paths take
precedence. It loads the first FITS binary or ASCII table with wavelength and flux columns,
then sorts wavelengths in ascending order. Supply wavelength in Å and flux density
in erg/s/cm²/Å; the loader does not perform arbitrary FITS unit conversion.

The instrument default is bundled `data/spec.dat`. Override it explicitly with
`JUSTExposureTimeCalculator(spec_file="/path/to/spec.dat")`.

## Observing conditions

```python
etc.set_obs_conditions(
    seeing_fwhm_800=0.8,  # arcsec at 800 nm
    sky_model="lenghu-dark",  # sets the X=1.2 reference geometry
    ebv=0.03,
    r_eff=0.5,           # arcsec; 0 for a spatial point source
    decenter=0.03,       # arcsec
    lunar_za=135.0,      # degrees; moon below the horizon
)
```

The bundled JUST instrument defaults to the Lenghu 4300 m dark reference.
Use `sky_model="lenghu-half-moon"` for the half-Moon reference, or
`sky_model="legacy"` to reproduce the earlier background. See the
[Lenghu sky model](lenghu_sky.md) for observing geometry, fallback behavior,
and the distinction between sky radiance and source extinction.

To update the ground spectrum for a new observing state, use degrees for
all angles and millimeters for precipitable water vapor (PWV).

```python
etc.set_obs_conditions(sky_model="lenghu-dynamic", zenith_angle=35,
                       lunar_za=55, lunar_angle=42, lunar_phase=0.35,
                       pwv_mm=2.5, airglow_scale=1.0)
```

Additional parameters and defaults are in `JUSTExposureTimeCalculator._DEFAULTS`.
The three calculation modes are `fast`, `balanced`, and `accurate`. The API default
is `accurate`, whereas the CLI default is `fast`. The engine uses global calculation
settings; avoid concurrently using different modes in threads. Batch examples use
separate processes.

## Optional elliptical Sérsic fiber coupling

For a total-light input spectrum, a catalog profile can be used explicitly:

```python
from just_etc import SersicProfile

# SHAPE_R is the half-light semi-major axis in arcsec; E1/E2 are Legacy
# ellipticity components and n is the catalog Sérsic index.
galaxy = SersicProfile(r_eff_arcsec=1.2, e1=0.25, e2=0.10, sersic_index=2.5)
arms = etc.compute_snr(wave, flux, t_exp=900., n_exp=4,
                       galaxy_profile=galaxy, offset_angle_deg=0.)
```

When supplied, `galaxy_profile` replaces the `r_eff` observing parameter for
the source fiber coupling. The original circular exponential is retained when
it is omitted. `offset_angle_deg` is the direction of the fiber miscentering
relative to the galaxy's major axis; the default of 0 means along that axis.
The same optional parameters are accepted by `simulate_mock_observation` and
`solve_exposure_time`. The profile is assumed constant with wavelength; do not
apply this coupling to a spectrum already normalized to fiber flux.

The optional `gaussian_fiber_fraction` function provides a 1.5-arcsec aperture,
1-arcsec Gaussian-seeing comparison with Legacy catalog fiber fluxes. This and
the ETC PSF are model predictions, not on-sky calibration. They do not reproduce Legacy Tractor image rendering exactly, especially for
concentrated galaxies; see the [validation summary](validation_summary_20261213.md)
for scope and modeling notes.

### Optional catalog-consistent Gaussian-mixture coupling

For source profiles supplied as normalized elliptical Gaussian mixtures, an
independent opt-in wrapper can compute the JUST ETC response and noise:

```python
from just_etc.mixture_fiber_coupling import GaussianMixtureProfile, compute_snr_with_mixture

# Coefficients must be supplied by the caller from the appropriate catalog
# model. Their values here are illustrative only, not Legacy coefficients.
galaxy = GaussianMixtureProfile(r_eff_arcsec=1.2, e1=0.25, e2=0.10,
                                amplitudes=[0.6, 0.4], variances=[0.2, 1.0])
arms = compute_snr_with_mixture(etc, wave, flux, t_exp=900., n_exp=4,
                                profile=galaxy, offset_angle_deg=0.)
```

The mixture's `variances` are dimensionless major-axis variances in units of
`SHAPE_R**2`; zero variance represents a central point component. The input
flux must describe total source light. The wrapper uses the existing ETC PSF
and retains its sky and detector noise, replacing source coupling and its Poisson
variance. It does not modify the default `compute_snr` path. Legacy's image pixelization is used only when reproducing its catalog aperture
measurement; it is not applied to the continuous JUST fiber. See the
[validation summary](validation_summary_20261213.md) for scope and verification notes.

## SNR and exposure time

```python
arms = etc.compute_snr(wave, flux, t_exp=900.0, n_exp=4)
solution = etc.solve_exposure_time(
    wave, flux, target_snr=8.0, ref_wave_nm=600.0, n_exp=4,
    t_exp_init=600.0,
)
print(solution["t_exp"], solution["t_total"], solution["snr_achieved"])
```

Each SNR result dictionary contains:

| Key | Meaning |
| --- | --- |
| `arm` | Arm index, 0–2 |
| `wave_nm`, `wave_aa` | Native pixel-center wavelength grids |
| `flux_intrinsic` | Input FLAM interpolated at the pixel centers |
| `response_e_per_flam` | Electrons per pixel per unit physical FLAM for one exposure |
| `valid_mask` | Boolean array selecting calibrated pixels, including valid zero flux |
| `signal` | Source electrons per pixel per exposure |
| `noise_var` | Effective variance per pixel per exposure, with the configured sky floor |
| `snr_1exp` | Per-pixel SNR using that effective variance |
| `snr` | Combined per-pixel SNR for `n_exp` exposures |

Use `arm["snr"][arm["valid_mask"]]` for summaries. The sky subtraction
floor is fully correlated across identical exposures. For N exposures the
coadded variance is N times the independent variance plus N² times the
single-exposure floor variance. The ETC scales the floor amplitude by √N
before computing `noise_var`, so the total is `n_exp * noise_var`.
Use `n_exp=1` for the noise of an isolated exposure.
The solver reference wavelength is in nm. Check the achieved SNR and warnings when
the target cannot be reached within the configured time/iteration bounds.

## Mock observations

```python
mock = etc.simulate_mock_observation(wave, flux, t_exp=900, n_exp=4, seed=42)
```

`signal_e`, `noise_e` (standard deviation) and `response_e_per_flam` refer
to the **coadd** in each mock arm. Both `flux_intrinsic` and `flux_mock` use
physical FLAM in erg/s/cm²/Å. A zero model has zero expected source counts
and SNR. Sky and detector noise still produce signed measurements.

Supply at least two finite, strictly increasing positive wavelengths in Å.
A pixel is invalid outside the input interval or if interpolation uses a
masked, nonfinite or negative model sample. Nonpositive or nonfinite response
or variance also invalidates a pixel. Use `valid_mask` to distinguish
unsupported pixels from true zeros. A negative noisy measurement is valid.

Both Redrock FITS writers encode invalid pixels with zero IVAR and zero
FLUX padding. They retain the existing HDU layout. For a valid mock pixel
the flux uncertainty is `noise_e / response_e_per_flam` in physical units.
FITS uses flux units of 10⁻¹⁷ erg/s/cm²/Å and
`IVAR = (1e-17 * response_e_per_flam / noise_e)**2`. The batch input
to `convert_to_redrock_format` uses the same scaled units as FITS. Legacy
mock dictionaries without a response can recover weights only where both
intrinsic flux and expected source counts are positive.

## Optional source LSF and pixel integration

For an input **without instrumental broadening**, request the theoretical
spectrograph model explicitly. Keep physical broadening such as a galaxy's
velocity dispersion. The code assumes no input instrumental LSF and performs
no deconvolution or resolution matching. Check the template provenance before
using a previously broadened spectrum.

```python
import numpy as np

arms = etc.simulate_mock_observation(
    wave, flux, t_exp=750, n_exp=2, seed=42, spectral_model="just_lsf"
)
blue = arms[0]
good = blue["valid_mask"]
expected = blue["flux_model"][good]
variance = sum(blue["variance_components"].values())[good]
np.testing.assert_allclose(variance, blue["noise_e"][good] ** 2)
```

`compute_snr`, `solve_exposure_time` and `convert_to_redrock_format` accept
the same option. Use `--spectral-model just_lsf` with the CLI or either mock
example. The solver targets per-pixel SNR on the first arm with valid coverage.
The default `center` mode samples pixel centers and exports an identity matrix.

* The model integrates piecewise-linear FLAM using 16 subintervals per input
  pixel. It interpolates the incident photon response between pixel centers
  and the theoretical `gsSpectroDist` profile between 17 wavelengths per arm.
  The kernel already includes detector pixel integration. Only expected source
  electrons are dispersed. The existing sky projection is unchanged.
* `flux_intrinsic` holds pre-LSF bin means. `source_e_before_lsf` gives the
  electron counts before redistribution. `flux_model` is the expected signal
  divided by the dispersed response to unit FLAM. This preserves a flat
  spectrum. At steep throughput gradients the sum of calibrated FLAM times
  pixel width can bias a line flux. Fit the projected line profile there.
* The 33-diagonal DESI matrix treats each native input bin as uniform.
  `resolution[16+i-j, j]` stores the contribution from bin j to output i.
  Its product with bin means can differ from `flux_model` for unresolved
  lines because binning discards their exact positions. Use the original
  finely sampled model for line injection. Each edge loses 16 output pixels.
  Incomplete bins and missing response invalidate the whole affected footprint.
* `variance_components` splits variance into source, sky, dark, stray, read
  and sky_systematic in squared electrons. For N identical exposures the first
  five terms add independently. The sky residual at a given pixel is assumed
  fully correlated across exposures, so its variance grows as N² relative to
  one exposure of the same duration. `compute_snr` reports coadd variance
  divided by N and `simulate_mock_observation` reports coadd variance.
  No wavelength covariance is modeled. The LSF path requires the native
  noise model with all components available.

## Estimating continuum extraction noise

Use `profile_variance` for a single exposure when a local spatial profile and
the CCD sampling are available. This standalone calculation leaves the ETC
defaults unchanged. For example, consider a uniform two-column trace with two
CCD rows per wavelength bin and 3 electrons RMS read noise per pixel.

```python
import numpy as np
from just_etc.extracted_noise import profile_variance

b = profile_variance(mean_flux=4., response_e=2., sky_e=12.,
                     profile=[.5, .5], rows=2., read_noise=3., dark_e=1.)
np.testing.assert_allclose(b["variance_e2"], 60.)
np.testing.assert_allclose(b["variance_flux"], 15.)
```

Here 8 source and 12 sky electrons contribute shot noise. Four pixels add
36 electrons² of read variance and 4 electrons² of dark variance. Supply an
expected nonnegative flux, a source response in electrons per flux unit per
bin including fiber coupling, and a separate sky expectation in electrons per
bin. At zero source flux the sky and detector terms remain active.

The last profile axis sums to one over spatial columns. Optimal weights and
effective area depend on illumination. Include each additional variance once.
Use `extra_pixel_var_e2` per CCD pixel before extraction and
`sky_fit_var_e2` per output bin for independent sky-fit uncertainty. Select
valid bins before calling. This local approximation assumes a smooth
continuum with a common source and sky profile. Sharp features, neighboring
traces, calibration uncertainties and wavelength covariance need separate
modeling. Use instrument-specific inputs for JUST.

## Optional calibration and diagnostics modules

Several standalone diagnostic modules are available under `just_etc` for
empirical calibration studies without altering default ETC behavior:

* `just_etc.response_transfer` — cross-night continuum response transfer
  relative to a physical prior (see [response transfer guide](response_transfer.rst)).
* `just_etc.response_drift` — common-mode vs. camera-differential response
  decomposition and transparency/drift modeling.
* `just_etc.standard_coupling` — standard-star fiber positioning, plate-scale
  and point-source coupling diagnostics.
* `just_etc.repeat_calibration` — self-calibration of relative camera response
  from repeated cross-fiber/cross-spectrograph stars.

See the [2026-12 validation summary](validation_summary_20261213.md) for the
empirical DESI DR1 studies and physical boundaries motivating these modules.

## Model assumptions and limitations

Default ETC physical parameters remain unchanged unless explicitly overridden.
Magnitude normalization uses mean FLAM in approximate band windows and an effective
wavelength; it is not synthetic photometry integrated over a real response curve.
Point/extended source settings describe the spatial profile, independently of the
spectral template. The noise draw assumes independent Gaussian pixel errors.
Consult the source, validation summary, and technical manuals for the adopted
atmosphere, sky, throughput and systematic-noise assumptions before using results
in research.
