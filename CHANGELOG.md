# Changelog

All notable changes to `just_etc` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package adheres to Semantic Versioning.

## [1.2.1] - 2026-12-16

### Release Maintenance

- Bumps package version to `1.2.1` to publish a clean, version-matched GitHub Release and distribution artifacts (`sdist` and `wheel`) containing the full feature set merged in PR #2 (`2861a55`).
- The earlier `v1.2.0` tag accidentally pointed to pre-merge commit `e78c650` (`1.1.0`) and was blocked by the release version check without publishing packages; per release policy, the existing `v1.2.0` tag is left untouched and superseded by `v1.2.1`.

## [1.2.0] - 2026-12-14

This release delivers the real-time single-exposure observing advisor, the P0 zero-flux background noise fix, the opt-in 1D forward spectral model (`just_lsf`), the offline Lenghu 4300 m dynamic ground-sky model with multi-band monitor photometry, and five standalone empirical calibration/extraction diagnostic modules.

**Compatibility note:** All existing default JUST physical parameters, instrument settings (`spec.dat`), `center` spectral sampling, and Lenghu 4300 m reference sky behavior remain unchanged unless explicitly requested.

### Fixed

- **Zero-flux background noise & Redrock IVAR weights (P0)**
  - Fixed the bug where zero-flux source pixels lost sky/detector noise and received `IVAR = 0` in `compute_snr`, `simulate_mock_observation`, `redrock.py`, and `spectral_library.py`.
  - Added explicit `response_e_per_flam` and `valid_mask` arrays; noise is drawn in electron space and converted back to physical flux density so valid zero-flux spectra retain sky/detector noise, signed noisy realizations, and positive Redrock `IVAR`.
  - Strictly separated valid zero-flux pixels from invalid samples (out-of-coverage, NaN/Inf, negative input models, or masked inputs), which continue to receive `IVAR = 0`.
  - Hardened `solve_exposure_time` and `just-etc` CLI to reject non-positive/non-finite target S/N inputs and exit with an error on non-convergence.
  - Preserved `py/just_etc/data/DESI.spec.dat` in `setup.cfg` package data and fixed repository URLs to `JUST-MOS/just_etc`.

### Added

- **Real-time single-exposure advisor**
  - Added `just_etc.realtime` (`ExposureAdvisor`), `just_etc.realtime_adapter` (`build_reference`), `just_etc.realtime_depth` (`ReferenceDepth`), and `just_etc.realtime_photometry` for tracking cumulative S/N and equivalent JUST reference seconds from streaming guiding and sky-monitor measurements.
  - Added CLI example `examples/advise_exposure.py` with sample inputs (`examples/realtime_conditions.jsonl`, `examples/realtime_dark_reference.json`) and Chinese observing guide `doc/realtime_observing_zh.md` (with PDF, offline HTML, and example bundle under `doc/validation/realtime_etc_20261210/`).
- **Opt-in 1D forward spectral model (`spectral_model="just_lsf"`)**
  - Added `just_etc.forward` (`project_source`) implementing 16-subinterval piecewise-linear pixel integration, theoretical `gsSpectroDist` optical LSF convolution (33-pixel kernel width, 17 × 17 wavelength/phase nodes), and DESI DIA-layout native `RESOLUTION` matrices.
  - Exposed `--spectral-model just_lsf` in `just-etc` CLI, mock examples, `compute_snr`, `solve_exposure_time`, `simulate_mock_observation`, and `convert_to_redrock_format`.
  - Added `variance_components` (splitting `source`, `sky`, `dark`, `stray`, `read`, and `sky_systematic` variances in e⁻²) and `flux_model` / `source_e_before_lsf` diagnostics.
- **Offline Lenghu 4300 m dynamic sky & multi-band sky monitor (`sky_model="lenghu-dynamic"`)**
  - Added `just_etc.dynamic_sky` (`ground_spectrum`, `sky_ab`, `match_photometry`), bundled component table `py/just_etc/data/sky/lenghu_dynamic.fits`, and reproducible build script `tools/lenghu_sky/build_dynamic.py` with checksums (`tools/lenghu_sky/dynamic.sha256`).
  - Supports dynamic target zenith distance (0–60°), lunar zenith distance/separation/phase, PWV (0.5–3.5 mm), airglow scaling, shape-preserving angular lunar-scattering correction, and optional real-time multi-band monitor photometry (`sky_bands` / `--sky-bands`).
- **Standalone empirical calibration & extraction diagnostics**
  - `just_etc.extracted_noise` (`profile_variance`): local optimal 2D continuum extraction variance with joint photon + read-noise weights.
  - `just_etc.response_transfer` (`transfer_response`) & `doc/response_transfer.rst`: cross-night continuum response transfer relative to a physical prior.
  - `just_etc.response_drift` (`split_log_response`, `paired_extinction`, `differential_history`): common-mode vs. camera-differential response decomposition and transparency/drift modeling.
  - `just_etc.standard_coupling` (`coupling_terms`, `log_response_scale`): standard-star positioning, plate-scale, and point-source coupling diagnostics.
  - `just_etc.repeat_calibration` (`fit_repeats`, `point_acceptance`): cross-fiber/cross-spectrograph repeated-star relative self-calibration and chromatic aperture acceptance.
- **Documentation & verification**
  - Added consolidated validation summary `doc/validation_summary_20261213.md`, updated `README.rst`, `doc/quickstart_zh.md`, `doc/usage.md`, `doc/lenghu_sky.md`, `doc/api.rst`, and `examples/README.md`.
  - Expanded automated regression test suite to 214 passing tests across core ETC, forward LSF, dynamic sky, real-time advisor, Redrock FITS I/O, and all calibration diagnostic modules.

### Changed

- Updated `examples/simulate_justspecsim_spectrum.py` to support `--spectral-model`, explicit template provenance/hash tracking, and clean compatibility with the `just_specsim` template reproducibility updates.
- Updated `.gitignore` and `MANIFEST.in` to keep offline multi-gigabyte DESI/Lenghu validation archives and local `.planning/` directories out of Git and source distributions.

## [1.1.0 + Lenghu 4300 m Sky Branch] - 2026-10 to 2026-12-10

- **Lenghu 4300 m reference sky (`codex/lenghu-4300-sky`)**: Bundled `py/just_etc/data/sky/lenghu_4300.fits`, `just_etc.lenghu_sky`, `tools/lenghu_sky/build.py`, and `doc/lenghu_sky.md`, switching bundled JUST default background to Lenghu 4300 m dark/half-Moon references (with `legacy` fallback).
- **Galaxy fiber coupling & atmosphere hook (PR #1)**: Added optional elliptical Sérsic coupling (`just_etc.fiber_coupling`), catalog-consistent Gaussian-mixture coupling (`just_etc.mixture_fiber_coupling`), atmospheric transmission hook, `py/just_etc/data/DESI.spec.dat`, and `py/just_etc/data/JUST_manual.txt`.

## [1.1.0] - 2026-09-13

- Packaged `just_etc` with PEP 517 build metadata, bundled `spec.dat` and 40 FITS templates, CLI `just-etc`, array-based Redrock export (`convert_to_redrock_format`), `just_specsim` bridge example, and automated GitHub Actions test/release workflows.

## [1.0.0] - 2026-09-12

- Initial Python refactor (`ETC_py_optimized.py`, `just_etc_api.py`) of the original JUST exposure time calculator.
