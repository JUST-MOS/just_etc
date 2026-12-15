"""Acceptance and harmonic calibration identity tests."""
import numpy as np
import pytest

from just_etc.standard_coupling import coupling_terms, log_response_scale


def sample():
    ref=np.array([.8,.8])
    return dict(center=np.array([[.75,.8],[.8,.8]]),offset=np.array([[.6,.7],[.76,.7]]),
                reference=ref,plate_scale=[69.,71.],reference_scale=70.,
                fixed_center=[.72,.76],fixed_offset=[.68,.73],fixed_reference=.74,
                correction=[1.05,1.],camera_median=1.02)


def test_decomposition_is_exact():
    data=sample()
    terms=coupling_terms(**data)
    direct=np.log(data['offset']/data['reference']*(np.array([69.,71.])[:,None]/70.)**2
                  *np.asarray(data['correction'])[:,None]/1.02)
    np.testing.assert_allclose(terms.total,direct,atol=2e-15)
    np.testing.assert_allclose(terms.total,terms.normalization+terms.plate+terms.position)
    np.testing.assert_allclose(terms.raw_position,np.log(data['offset']/data['center']))


def test_fixed_geometry_cancels_offset_and_plate_but_not_the_camera_zero_point():
    d=sample()
    d.update(center=np.repeat(np.array(d['fixed_center'])[:,None],2,axis=1),
             offset=np.repeat(np.array(d['fixed_offset'])[:,None],2,axis=1),
             reference=np.full(2,d['fixed_reference']))
    d['correction']=2/(np.array(d['fixed_offset'])*(np.array(d['plate_scale'])/70)**2)
    z=coupling_terms(**d)
    np.testing.assert_allclose(z.position,0.,atol=1.e-15)
    np.testing.assert_allclose(z.plate,0.,atol=1.e-15)
    np.testing.assert_allclose(z.total,np.log(2/.74/1.02))
    d['correction']*=17
    d['camera_median']*=17
    np.testing.assert_allclose(coupling_terms(**d).total,z.total)


def test_harmonic_mean_and_loo():
    r=np.array([[1.,2.],[3.,4.],[5.,6.]])
    s=log_response_scale(np.log(r))
    np.testing.assert_allclose(np.exp(s.log_scale),3/np.sum(1/r,axis=0))
    for i in range(3):
        np.testing.assert_allclose(np.exp(s.leave_one_out[i]),2/np.sum(1/np.delete(r,i,axis=0),axis=0))
    np.testing.assert_allclose(log_response_scale(np.log(r)+900).log_scale,s.log_scale+900)
    extreme=log_response_scale([[0.],[0.],[-900.]])
    np.testing.assert_allclose(extreme.leave_one_out[-1],0.)
    assert np.isnan(log_response_scale([[.5]]).leave_one_out[0,0])


@pytest.mark.parametrize('key,value',[
    ('offset',[[.1,.2],[-1.,.3]]),('center',[[.6,np.nan],[.1,.2]]),
    ('reference',[.7,1.1]),('fixed_offset',[0.,.7]),('fixed_center',[.7]),
    ('correction',[np.inf,1.]),('plate_scale',[1.,-1.]),('reference_scale',0.),
    ('camera_median',np.ma.masked),('fixed_reference',[.8]),('center',[.1,.2])])
def test_bad_geometry(key,value):
    d=sample()
    d[key]=value
    with pytest.raises(ValueError):
        coupling_terms(**d)


@pytest.mark.parametrize('x',[np.zeros((0,2)),np.ones(3),np.array([[np.nan]]),np.ma.masked_all((2,2))])
def test_bad_scales(x):
    with pytest.raises(ValueError):
        log_response_scale(x)
