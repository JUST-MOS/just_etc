"""Physical and public interface regressions for optional dynamic ground radiance."""
import numpy as np
import pytest
from astropy.io import fits

from just_etc import JUSTExposureTimeCalculator, lenghu_sky
from just_etc.resources import DATA_DIR

Z = lenghu_sky.ZENITH_DEG
HALF = dict(zenith_angle=Z, lunar_za=45., lunar_angle=60., lunar_phase=.25)


def test_dynamic_basis():
    with fits.open(DATA_DIR/'sky'/'lenghu_dynamic.fits', checksum=True) as hdus:
        assert all(h.verify_checksum()==1 and h.verify_datasum()==1 for h in hdus)
        assert hdus[0].header['PWVGRID']=='0.5,1.5,3.5'
        assert hdus[0].header['ALT_TGT']==4300.
        data=hdus[1].data
        assert len(data)==56001
        for col in data.names:
            assert np.isfinite(data[col]).all() and data[col].min()>=0.


@pytest.mark.parametrize('phase,za,key',[(.25,135.,'lenghu-dark'),(.25,45.,'lenghu-half-moon'),
                                         (.75,45.,'lenghu-half-moon')])
def test_original_anchors_and_units(phase,za,key):
    from just_etc.dynamic_sky import ground_spectrum
    w, f = ground_spectrum(zenith_angle=Z,lunar_za=za,lunar_angle=60.,lunar_phase=phase)
    x, expected = lenghu_sky.reference_spectrum(key)
    np.testing.assert_array_equal(w,x)
    np.testing.assert_allclose(f,expected,rtol=2.e-12,atol=1.e-11)
    assert not w.flags.writeable and not f.flags.writeable


def test_non_grey_changes_positive_and_continuous():
    from just_etc.dynamic_sky import ground_spectrum
    def sky(**kwargs):
        return ground_spectrum(**dict(HALF,**kwargs))[1]
    dark=sky(lunar_za=135.)
    np.testing.assert_array_equal(dark,sky(lunar_za=135.,lunar_phase=.5,lunar_angle=150.))
    assert sky(lunar_za=135.,zenith_angle=55.).sum()>dark.sum()
    assert sky(lunar_phase=.375).sum()>sky().sum()>sky(lunar_phase=.125).sum()
    with pytest.warns(UserWarning, match='uncertain'):
        near=sky(lunar_angle=25.)
    assert near.sum()>sky(lunar_angle=75.).sum()
    assert np.std(near/sky())>.005
    assert np.std(sky(lunar_za=70.)/sky())>.005
    for kw in ['zenith_angle','lunar_angle','lunar_za','lunar_phase']:
        np.testing.assert_allclose(sky(**{kw:HALF[kw]+1.e-8}),sky(),rtol=2.e-6)


def test_pwv_and_airglow_separate_from_moon():
    from just_etc.dynamic_sky import ground_spectrum
    w, a=ground_spectrum(**HALF,pwv_mm=.5)
    b=ground_spectrum(**HALF,pwv_mm=3.5)[1]
    assert np.max(abs(a/b-1)[(w>810)&(w<840)])>.02
    for water in [.5,1.,1.5,2.5,3.5]:
        c=ground_spectrum(**HALF,pwv_mm=water)[1]
        assert np.isfinite(c).all() and np.all(c>0)
    base=ground_spectrum()[1]
    no_ag=ground_spectrum(airglow_scale=0.)[1]
    np.testing.assert_allclose(ground_spectrum(airglow_scale=2.)[1],2.*base-no_ag)
    np.testing.assert_allclose(ground_spectrum(**HALF,airglow_scale=0.)[1]-no_ag,
                               ground_spectrum(**HALF)[1]-base,atol=1.e-10)


@pytest.mark.parametrize('kwargs', [
    dict(zenith_angle=61.),dict(zenith_angle=-.2),dict(zenith_angle=np.nan),
    dict(lunar_za=85.),dict(lunar_za=-1.),dict(lunar_za=181.),dict(lunar_angle=14.),
    dict(lunar_angle=100.),dict(lunar_phase=1.1),dict(lunar_phase=-.1),
    dict(airglow_scale=-.1),dict(pwv_mm=.49),dict(pwv_mm=3.6),dict(pwv_mm=np.nan)])
def test_out_of_domain_does_not_fall_back(kwargs):
    from just_etc.dynamic_sky import ground_spectrum
    with pytest.raises(ValueError):
        ground_spectrum(**dict(HALF,**kwargs))


def test_photometry_applied_after_geometry():
    from just_etc.dynamic_sky import ground_spectrum, sky_ab
    b={'g':([385.,470.,555.],[0.,1.,0.],20.),'r':([550.,620.,700.],[0.,1.,0.],19.9)}
    w,f=ground_spectrum(**HALF,pwv_mm=2.,sky_bands=b)
    for x,t,m in b.values():
        assert sky_ab(w,f,x,t)==pytest.approx(m,abs=1.e-7)


def test_scattering_grid_reproduces_nodes_and_continues_outside():
    from just_etc.dynamic_sky import ground_spectrum
    with fits.open(DATA_DIR/'sky'/'lenghu_dynamic.fits') as hdus:
        d=hdus['COMPONENTS'].data
        dark=ground_spectrum()[1]
        for sep in [15.,22.5,45.,75.]:
            if sep < 30.:
                with pytest.warns(UserWarning):
                    value=ground_spectrum(**dict(HALF,lunar_angle=sep),angular_model='grid')[1]
            else:
                value=ground_spectrum(**dict(HALF,lunar_angle=sep),angular_model='grid')[1]
            np.testing.assert_allclose(value,dark+d['sep'+str(int(sep*10))],rtol=1.e-11)
        for sep in [45.,60.,75.]:
            a,b=[ground_spectrum(**dict(HALF,lunar_angle=sep+dz))[1] for dz in [-1.e-6,1.e-6]]
            np.testing.assert_allclose(a,b,rtol=1.e-6)
        near=dict(HALF,lunar_angle=30.)
        assert not np.allclose(ground_spectrum(**near,angular_model='analytic')[1],
                               ground_spectrum(**near)[1])
        with pytest.raises(ValueError,match='angular_model'):
            ground_spectrum(angular_model='invalid')
