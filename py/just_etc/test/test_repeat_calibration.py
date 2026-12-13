"""Repeated stars separate exposure changes from camera differences."""
import numpy as np
import pytest

from just_etc.repeat_calibration import fit_repeats


def test_exchange_recovers_camera_with_arbitrary_stellar_colors():
    # The same two stars exchange cameras. Distinct IDs collide in float64.
    ids = np.array([2**60, 2**60+1]*2, dtype=np.int64)
    design = [[0, 0], [0, 1], [1, 1], [1, 0]]
    flux = [[3, 4], [11.1, 7.8], [2.8, 3.7], [10.7, 7.9]]
    fit = fit_repeats(ids, flux, design)
    np.testing.assert_allclose(fit.coefficients, [[-.3, -.1], [.1, -.2]], atol=1e-13)
    np.testing.assert_allclose(fit.residual, 0, atol=1e-13)
    assert fit.dof == 0
    np.testing.assert_allclose(fit.stellar, [[3., 4.], [11., 8.]])
    np.testing.assert_array_equal(fit.target_id, ids[:2])

def test_aliases_and_precision_are_rejected():
    ids = np.array([4, 4, 4, 7, 7, 7])
    rate = np.arange(6.)[:, None]
    for bad in [ids.astype(float), ids[:-1], [1, 2, 2, 3, 3, 3]]:
        with pytest.raises(ValueError):
            fit_repeats(bad, rate, rate)
    with pytest.raises(ValueError, match='identifiable'):
        fit_repeats(ids, rate, np.full((6, 1), .1))
    with pytest.raises(ValueError, match='identifiable'):
        fit_repeats(ids, rate, np.column_stack([rate, rate]))
    with pytest.raises(ValueError):
        fit_repeats(ids, np.ma.masked_less(rate, 1.), rate)

def test_vector_cancellation_and_subpixel_interpolation():
    from just_etc.repeat_calibration import point_acceptance

    table = dict(sigma_grid_um=[10, 30], radius_grid_um=[0, 5, 10],
                 fractions=[[1., .8, .4], [.6, .5, .3]])
    shifts = np.array([[[-3, -4], [0, 0], [3, 4]]], dtype=float)
    p = point_acceptance([[20., 20., 20.]], [[3., 4.]], shifts, **table)
    np.testing.assert_allclose(p, [[.8, .65, .35]])
    # Invariance under a common rotation, including a change of offset sign.
    np.testing.assert_allclose(point_acceptance([[20.]*3], [[-4., 3.]],
                               shifts[..., ::-1]*[-1, 1], **table), p)
    for bad in [shifts * 2., shifts[:, :1], shifts + np.nan]:
        with pytest.raises(ValueError):
            point_acceptance([[20.]*3], [[3., 4.]], bad, **table)
    with pytest.raises(ValueError):
        point_acceptance([[9.]*3], [[3., 4.]], shifts, **table)

