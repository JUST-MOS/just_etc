Predicting a camera response from earlier nights
================================================

Use this optional estimator to transfer a measured continuum response to a
new observation with a physical prior. The default ETC calculation is unchanged.
Calibrate one camera at a time. Keep the same response convention and
wavelength grid for the historical measurements and their priors. Include
the exposure time, atmospheric transmission and point-source coupling once.
Uniform sky has a separate conversion.

The following synthetic example uses response in electrons per Angstrom
per flux unit, sampled at 1 Angstrom intervals. A constant 10 percent loss
in all earlier observations should have no effect on the spectral shape.

.. code-block:: python

    import numpy as np
    from just_etc.response_transfer import transfer_response

    wave = np.arange(4000., 5501.)
    history = np.ones((3, wave.size)) * 20.
    prediction = transfer_response(
        wave, prior=np.full(wave.size, 30.),
        measured=0.90 * history, expected=history,
        nights=[20220102, 20220104, 20220106], fields=[15, 16, 17],
        night=20220107, field=18, anchor=(4000., 5500.), bin_width=50.
    )
    np.testing.assert_allclose(prediction["response"], 27.)
    np.testing.assert_allclose(prediction["color"], 1.)

The estimator gives one vote to each earlier night, excludes the target
field, and separates a common scale from a smoothed color correction. The
scale scatter describes the calibration sample. Evaluate predictive errors
on later nights, especially when seeing, transparency or instrument state
changes. Temporal changes in a narrow feature can leave a local bias even
when the broad-band response agrees. Check residuals in the windows used by
the science measurement before applying the correction.

.. autofunction:: just_etc.response_transfer.transfer_response
