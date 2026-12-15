Python API
==========

.. autoclass:: just_etc.JUSTExposureTimeCalculator
   :members:

.. autofunction:: just_etc.load_template

.. autofunction:: just_etc.list_templates

.. autofunction:: just_etc.normalize_to_mag

.. autofunction:: just_etc.convert_to_redrock_format

Ground sky and monitor photometry
---------------------------------

See :doc:`lenghu_sky` for the model assumptions and observing limits.

.. autofunction:: just_etc.dynamic_sky.ground_spectrum

.. autofunction:: just_etc.dynamic_sky.sky_ab

.. autofunction:: just_etc.dynamic_sky.match_photometry

Single-exposure extraction noise
--------------------------------

.. autofunction:: just_etc.extracted_noise.profile_variance

Optional calibration and diagnostics
------------------------------------

These standalone modules support empirical response, transparency, fiber
coupling and cross-fiber self-calibration studies without modifying default
ETC behavior.

.. autofunction:: just_etc.response_transfer.transfer_response

.. autofunction:: just_etc.response_drift.split_log_response

.. autofunction:: just_etc.response_drift.paired_extinction

.. autofunction:: just_etc.response_drift.differential_history

.. autofunction:: just_etc.standard_coupling.coupling_terms

.. autofunction:: just_etc.standard_coupling.log_response_scale

.. autofunction:: just_etc.repeat_calibration.fit_repeats

.. autofunction:: just_etc.repeat_calibration.point_acceptance

Single-exposure observing advice
--------------------------------

Use :doc:`realtime_observing_zh` for the sensor inputs, observing example,
science metric and limits of the model. The following interfaces are
available from their named modules.

.. autofunction:: just_etc.realtime_adapter.build_reference

.. autoclass:: just_etc.realtime.ExposureAdvisor
   :members: start, update, advise

.. autoclass:: just_etc.realtime_depth.ReferenceDepth
   :members: snr_at, seconds_for_snr

.. autofunction:: just_etc.realtime_photometry.fiber_signal_scale

.. autofunction:: just_etc.realtime_photometry.sky_rate_scale_from_magnitudes
