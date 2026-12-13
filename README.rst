JUST Exposure Time Calculator
=============================

``just_etc`` estimates exposure times and per-pixel signal-to-noise ratios
for the Jiaotong University Spectroscopic Telescope (JUST). It includes a
Numba-accelerated ETC engine, a Python API, a command-line calculator, the
instrument configuration, and 40 example FITS spectral templates.

The `real-time observing guide (中文) <doc/realtime_observing_zh.md>`_
shows how to forecast exposure time for a target S/N or reference depth,
read a live stream of observing conditions, and interpret the output.
The `PDF <doc/validation/realtime_etc_20261210/user_guide_exports/realtime_observing_zh.pdf>`_,
`offline HTML <doc/validation/realtime_etc_20261210/user_guide_exports/realtime_observing_zh.html>`_
and `worked examples <doc/validation/realtime_etc_20261210/user_guide_exports/observing_examples.zip>`_
are available for observers.

Installation
------------

Use an environment containing compatible NumPy, SciPy, Astropy, Numba and
Matplotlib versions. A current Python environment is recommended for new installations.

.. code-block:: bash

    git clone https://github.com/JUST-MOS/just_etc.git
    cd just_etc
    python -m pip install .
    just-etc --help

For development, use ``python -m pip install -e '.[test]'``. Invoke pip via the
same Python interpreter you will use to run the calculator. Do not upgrade an
existing research environment unnecessarily.

Quick start
-----------
For Python:

.. code-block:: python

    import numpy as np
    from just_etc import JUSTExposureTimeCalculator, load_template, normalize_to_mag

    wave, flux = load_template("galaxy/elliptical_001.fits")
    flux, scale = normalize_to_mag(wave, flux, target_mag=21.0, band="r")
    etc = JUSTExposureTimeCalculator(calc_mode="fast")
    etc.set_obs_conditions(seeing_fwhm_800=0.8, r_eff=0.0)
    arms = etc.compute_snr(wave, flux, t_exp=900.0, n_exp=4)
    for arm in arms:
        print(arm["arm"], np.median(arm["snr"]))

``wave`` is in Angstroms and ``flux`` in erg/s/cm²/Å. ``t_exp`` is the time of
each exposure in seconds; the example totals 3600 s. ``snr`` is the combined
per-pixel SNR, not an integrated line or resolution-element SNR. Magnitude
normalization uses approximate band windows, not full filter transmission curves.

For bash: 

Calculate SNR of a point source:

.. code-block:: bash

    just-etc --mag 20.5 --band r --texp 900 --nexp 4 --target point

Calculate exposure time required for a target SNR of a extended source:

.. code-block:: bash

    just-etc --mag 21 --target extended --reff 0.6 --target-snr 5 --ref-wave 600

The first invocation may take longer while Numba compiles numerical kernels.
The CLI uses a starburst template by default; ``--target point`` changes spatial
extent only. Supply ``--template /path/to/stellar.fits`` for a stellar SED.

For an in-memory spectral library whose flux is already scaled to
``10^-17 erg s^-1 cm^-2 Angstrom^-1``, simulate and write a multi-target
Redrock FITS file with the Python API:

.. code-block:: python

    from just_etc import convert_to_redrock_format

    output = convert_to_redrock_format(
        wave, flux, "output/just_redrock.fits",
        t_exp=900, n_exp=4, nproc=8,
    )

``wave`` is a one-dimensional observed-frame wavelength array in Angstroms;
``flux`` has shape ``(n_spectra, n_wave)``. A one-dimensional flux array is
also accepted for one target. The function creates the parent output directory
and returns the output ``Path``. See ``doc/api.rst`` and
``examples/archive/process_bgs_10k_redrock.py`` for additional options and the
legacy FITS-input wrapper.

Generate a galaxy spectrum with ``just_specsim``, simulate its observation with
JUST ETC, and save both Redrock-compatible FITS and a three-panel spectrum/SNR
plot (run from the repository root):

.. code-block:: bash

    python examples/simulate_justspecsim_spectrum.py \
        --just-specsim-root /path/to/just_specsim \
        --redshift 0.2 --absolute-magnitude-r -21 --color-gr 0.7 \
        --apparent-magnitude 20.0 --exposure-time 900 --exposures 4 \
        --output output/mock_z02_r20.fits \
        --plot-output output/mock_z02_r20.png

Use ``--help`` to see all available options. For this bridge, ``M_r`` and
``g-r`` select the closest intrinsic template, while ``--apparent-magnitude``
sets its final DECam r brightness. Output paths are relative to the current
working directory. The bridge requires a Python >=3.10 environment with both
packages' dependencies and a ``just_specsim`` checkout with its BGS basis
templates; see ``examples/README.md`` for parameter details and a Python API
example.

Repository layout
-----------------

.. code-block:: text

    py/just_etc/          Python API, engine, CLI, sky/LSF/realtime/calibration modules and tests
      data/spec.dat      Installed default instrument configuration
      data/sky/          Installed Lenghu 4300 m reference and dynamic sky FITS tables
      data/templates/    Installed FITS template library
      test/              Resource, numerical, forward-model, sky and CLI regression tests
    bin/                 CLI launcher and configurable PBS example
    doc/                 User guides, API reference, validation summary and historical notes
    etc/                 Editable spec.dat example and optional modulefile
    examples/            Research, plotting, realtime, batch and Redrock workflows
    tools/lenghu_sky/    Reproducible scripts and checksums for building Lenghu sky FITS
    CHANGELOG.md         Version history and release notes
    pyproject.toml       PEP 517 build-system configuration
    setup.cfg            Package metadata, dependencies and entry points
    setup.py             Compatibility shim for the original Python 3.6 environment
    MANIFEST.in          Source-distribution file selection

Runtime data lives inside the package so it is included in wheels and works
outside the checkout. The ``etc/spec.dat`` example matches the packaged default;
pass ``spec_file=...`` to use a custom instrument configuration.

Documentation and validation
----------------------------

* `中文入门 <doc/quickstart_zh.md>`_
* `API and scientific conventions <doc/usage.md>`_
* `Lenghu 4300 m sky & dynamic sky model <doc/lenghu_sky.md>`_
* `Real-time observing exposure guide (中文) <doc/realtime_observing_zh.md>`_
* `Cross-night response transfer <doc/response_transfer.rst>`_
* `Validation summary (2026-12-13) <doc/validation_summary_20261213.md>`_
* `Changelog <CHANGELOG.md>`_
* `Migration and file inventory <doc/migration.md>`_
* `Git maintenance guide <doc/development.md>`_
* `Research workflows <examples/README.md>`_

Run ``python -m pytest py/just_etc/test`` after installation. Build documentation
with ``python -m pip install '.[doc]'`` followed by
``python -m sphinx -b html doc doc/_build/html``.

Research outputs, caches, screenshots and the large external SAGA catalog are
not required for the package and are not included. Historical manuals and
comparison reports are retained under ``doc/legacy`` and ``doc/validation``;
their historical results are not new validation of the model. Optional
DESI/Redrock workflows require their own dependencies and input datasets. The
``examples/simulate_justspecsim_spectrum.py`` bridge additionally requires a
``just_specsim`` checkout containing its BGS basis templates; see
``examples/README.md`` for the unit convention and command-line example.

JUST sky background
-------------------

The bundled JUST instrument uses the Lenghu 4300 m dark-sky reference at
airmass 1.2. Use ``just-etc --sky-model lenghu-half-moon`` for the half-Moon
reference or ``--sky-model legacy`` for the earlier background.
Select ``--sky-model lenghu-dynamic`` to vary lunar geometry, airglow
and water vapor, with optional sky monitor photometry. See the
`sky model and observing conditions <doc/lenghu_sky.md>`_.
