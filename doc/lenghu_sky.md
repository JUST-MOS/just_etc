# Lenghu 4300 m sky background

The JUST ETC Python API and `just-etc` use a fixed dark-sky reference for
the bundled JUST instrument. The default target zenith angle is 33.5573°
(airmass 1.2). Select a reference in Python or at the command line.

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
