# Lenghu 4300 m sky background

The JUST ETC Python API and `just-etc` support five sky modes for the bundled
JUST instrument (default target zenith angle 33.5573°, airmass 1.2):

| `sky_model` | Behavior |
| --- | --- |
| `auto` (default) | Matches airmass and lunar geometry to `lenghu-dark` or `lenghu-half-moon`; warns and falls back to `legacy` outside those presets |
| `lenghu-dark` | Fixed Lenghu 4300 m dark-sky reference (X = 1.2, Moon down, V = 21.874 mag arcsec⁻²) |
| `lenghu-half-moon` | Fixed Lenghu 4300 m half-Moon reference (X = 1.2, 50% illuminated, alt 45°, sep 60°, V = 20.978 mag arcsec⁻²) |
| `lenghu-dynamic` | Offline dynamic ground sky varying with zenith angle, lunar geometry/phase, PWV, airglow, and optional `sky_bands` monitor photometry |
| `legacy` | Original empirical sky model (`skytype_hex`), retained for historical comparison |

Select a mode in Python or at the command line:

```python
from just_etc import JUSTExposureTimeCalculator

etc = JUSTExposureTimeCalculator()                      # Lenghu dark
etc.set_obs_conditions(sky_model="lenghu-half-moon")    # selects the geometry below
# compute_snr and simulate_mock_observation report the selected sky_model per arm
etc.set_obs_conditions(sky_model="legacy")              # earlier background
```

```sh
just-etc --sky-model lenghu-dark --texp 650 --nexp 1
just-etc --sky-model lenghu-half-moon --texp 720 --nexp 1
```

| Sky spectrum | Airmass | Moon | Model V surface brightness (mag arcsec⁻²) |
| --- | ---: | --- | ---: |
| Dark | 1.2 | Below horizon | 21.8740 |
| Half-Moon | 1.2 | 50% illuminated, altitude 45°, separation from target 60° | 20.9783 |
| Zenith dark (normalization) | 1.0 | Below horizon | 22.0000 |

Both observing references assume PWV 1.5 mm and solar F10.7 of 130 sfu.
In default `auto` mode the ETC matches the airmass and lunar geometry to
the available references. At any other geometry it warns and uses the
legacy sky. A named Lenghu preset enforces its geometry. A custom instrument
configuration starts in legacy mode unless its contents match the bundled
JUST configuration. Explicitly supplying `skytype_hex` also selects legacy
mode unless the same call names a sky model. For a historical run, supply
its original geometry and sky code. The original interactive hexadecimal
engine remains available for these calculations.

## Dynamic ground sky

Select `lenghu-dynamic` explicitly to calculate one ground spectrum per
observing state. The installed model runs offline. The fixed presets and
`auto` retain their existing behavior.

```python
from just_etc import JUSTExposureTimeCalculator
from just_etc.dynamic_sky import ground_spectrum, sky_ab

conditions = dict(zenith_angle=35., lunar_za=55., lunar_angle=42.,
                  lunar_phase=0.35, pwv_mm=2.5, airglow_scale=1.)
wave_nm, photons = ground_spectrum(**conditions)
etc = JUSTExposureTimeCalculator()
etc.set_obs_conditions(sky_model="lenghu-dynamic", **conditions)

# Optional synthetic monitor example. Replace both curves and both magnitudes.
bands = {
    "blue": ([380., 420., 510., 555.], [0., .8, 1., 0.], 20.5),
    "red":  ([560., 610., 670., 710.], [0., 1., .85, 0.], 20.9),
}
etc.set_obs_conditions(sky_bands=bands)
wave_nm, matched = ground_spectrum(sky_bands=bands, **conditions)
assert abs(sky_ab(wave_nm, matched, *bands["blue"][:2]) - 20.5) < 1.e-6
etc.set_obs_conditions(sky_bands=None)  # clear the monitor for future calls
```

```sh
just-etc --sky-model lenghu-dynamic --zenith-angle 35 \
  --lunar-za 55 --lunar-angle 42 --lunar-phase 0.35 \
  --pwv-mm 2.5 --airglow-scale 1 --texp 650 --nexp 1 --spectral-model just_lsf
```

To apply measurements, add `--sky-bands monitor.json`. Use a JSON object
with the same structure as `bands` above, replacing tuples with arrays.
Each printable ASCII key identifies a filter. Supply increasing vacuum
wavelengths in nm, nonnegative photon responses and calibrated sky
brightness in AB mag arcsec⁻². Cover the full response including wings
within 365–925 nm. Empty, degenerate and unresolved constraints raise
`ValueError`. A single band sets a grey gain. With several bands the
solver interpolates log gain in log wavelength between filter centroids
and holds it constant outside them. It integrates the joint piecewise
linear filter and spectrum on their combined sampling grid. The gain
also scales sky lines. Broadband colors cannot determine individual line
variations.

| Input | Range and meaning |
| --- | --- |
| `zenith_angle` | Target zenith distance 0–60°, corresponding to secant airmass 1–2 |
| `lunar_za` | Moon zenith distance 0–80° or 90–180° (Moon down) |
| `lunar_angle` | Target–Moon separation 0–180°. For a visible Moon use at least 15° and a separation between the absolute difference and sum of zenith distances |
| `lunar_phase` | Cycle from new (0) through full (0.5) to new (1) |
| `pwv_mm` | Ground sky only, 0.5–3.5 mm, default 1.5 mm |
| `airglow_scale` | Nonnegative common factor for airglow lines and continuum before monitor correction, default 1 |

Inconsistent geometry raises an error. The model warns within 7° of full
phase or below 30° separation. It has no cloud or twilight prediction.
The target uses the configured atmospheric transmission independently.
Changing sky PWV does not update target telluric absorption.

The model combines airglow, scattered moonlight and the remaining diffuse
background on a 0.01 nm grid. It uses the same 4300 m extrapolation and V
normalization as the fixed references below. It interpolates log radiance
and molecular optical depth at PWV 0.5, 1.5 and 3.5 mm. Only the change
in molecular path relative to airmass 1.2 enters the final attenuation.
Airglow and lunar scattering use relative factors adapted from
[Noll et al. (2012), Eqs. 11–17 and 21–25](https://www.aanda.org/articles/aa/pdf/2012/07/aa19040-12.pdf).
The reference Moon has zenith distance 45°, separation 60° and phase 0.25.
At each wavelength, a shape-preserving cubic interpolator corrects the
analytic angular law using log residuals at log separations of 15°, 22.5°,
45°, 60° and 75°. Beyond 75° only the analytic factor keeps varying.
Use `ground_spectrum(angular_model="analytic", **conditions)` for the
uncorrected comparison. These are model predictions pending local calibration.

Set the state before computing S/N, solving exposure time or drawing a mock.
`convert_to_redrock_format` accepts the same sky keywords for a whole batch.
Each interval needs its own state if the sky changes during an exposure.
Rebuild the reference with `just_etc.realtime_adapter.build_reference`
for each interval and keep `sky_factor=1` when its sky is already matched.
Switching to another sky model clears the dynamic-only inputs.
Save the monitor curves alongside your products. Dynamic FITS headers
record the observing parameters, band names, magnitudes and `SKYHASH`,
a SHA-256 over wavelength then final radiance as little-endian float64.

To regenerate `lenghu_dynamic.fits`, supply the original nine files and
the 18 additional input files listed in `tools/lenghu_sky/dynamic.sha256`.
The builder verifies both manifests and requires a fresh output path.

```sh
python tools/lenghu_sky/build_dynamic.py /path/to/eso_inputs /path/to/additional_inputs /tmp/lenghu_dynamic.fits
```

## Origin and normalization

We used the seven photon-radiance components from
[ESO SkyCalc](https://www.eso.org/observing/etc/doc/skycalc/helpskycalc.html)
at 2400, 2640, and 3060 m. At each vacuum wavelength, we fit the log of each
positive component against altitude, anchoring the fit at 3060 m. We evaluate
the fit at the adopted height of 4300 m, then sum the components. All-zero
components stay zero. Wavelengths with input transmission below 1% at any
reference height retain their 3060 m values before normalization.

We use the Lenghu moonless SQM brightness of about 22.0 mag arcsec⁻² from
[Deng et al. (2021)](https://doi.org/10.1038/s41586-021-03711-z) as a
proxy for synthetic Bessell V (AB). The unscaled zenith value is 21.80423.
A common factor of 0.83501044 sets it to 22.0 and preserves the relative
dark and half-Moon brightness. This broadband constraint sets the flux
scale. Spectral shape and lunar brightening come from the model.

The file `py/just_etc/data/sky/lenghu_4300.fits` contains the two observing
spectra on a 365–925 nm vacuum grid with 0.01 nm spacing and the zenith
normalization spectrum with 0.05 nm spacing. All three tables carry a
transmission-guard mask. Flux is in photons s⁻¹ m⁻² µm⁻¹ arcsec⁻² before
instrument response. The ETC integrates the incident spectrum using fiber
solid angle, effective collecting area, extraction fraction, and shutter
time, then applies its theoretical line-spread function. The 16 pixels at
either end of each arm have a truncated kernel. Sky shot noise, subtraction
residuals and stray light use this same sky count vector.

The earlier `10003` setting combined an empirical continuum, UVES/OH
emission and a geometric moonlight prescription. Its default source
transmission uses a Mauna Kea continuous extinction curve and a Kitt Peak
absorption table. The update changes additive ground-level sky radiance.
Source transmission still uses the configured atmospheric model and is
evaluated separately.

## Reproduction and 4200 m comparison

From a repository checkout, run the following command with the archived
directory containing the nine original ESO FITS files.

```sh
python tools/lenghu_sky/build.py /path/to/eso_inputs /tmp/lenghu_4300.fits
```

The three JSON request templates and SVO Bessell V filter are in
`tools/lenghu_sky/`. For new requests use each template with the ESO
SkyCalc CLI for La Silla, Paranal and 3060 m, respectively. Name the outputs
`{lasilla,paranal,3060m}_{dark,bright,zenith_dark}.fits`. The input
manifest records the SHA-256 values of the original files. The generator
checks the observing parameters embedded in their headers. Normal ETC
calculations require only the installed FITS and run offline.

Setting `--height 4200` reproduces the archived dark, half-Moon and
zenith-dark wavelength grids, guard masks and scaled radiances
(relative tolerance 10⁻¹², absolute tolerance 10⁻¹⁰ in radiance).
For a fixed on-axis JUST exposure the fractional changes in total extracted
sky electrons from 4200 to 4300 m are:

| Scenario | Blue arm | Middle arm | Red arm |
| --- | ---: | ---: | ---: |
| Dark | +0.0043% | +0.0111% | +0.0109% |
| Half-Moon | −0.5889% | −0.3167% | −0.0575% |

These are sums over each arm. Individual sky lines may change by different
amounts. The historical 650 s and 720 s Redrock pilot results were computed
with the 4200 m skies.
