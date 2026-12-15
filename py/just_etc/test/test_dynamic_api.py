"""Exercise the sky through the calculator, CLI and Redrock formats."""
import json
import sys

import numpy as np
import pytest
from astropy.io import fits

from just_etc import (JUSTExposureTimeCalculator, convert_to_redrock_format,
                      write_redrock_mock_spectrum, cli)
from just_etc.dynamic_sky import sky_ab, ground_spectrum
from just_etc.lenghu_sky import ZENITH_DEG

BAND=([410.,480.,560.],[0.,1.,0.])
SRC=([3500.,9400.],[1.e-17,1.e-17])
MODE='lenghu-dynamic'


def calculator():
    calc=JUSTExposureTimeCalculator(calc_mode='fast')
    calc._spectro.npix[:3]=96
    return calc


@pytest.mark.parametrize('spectral_model', ['center','just_lsf'])
def test_recover_reference_and_signal_independent_of_sky(spectral_model):
    calc=calculator()
    calc.set_obs_conditions(sky_model='lenghu-half-moon')
    def run():
        return calc.compute_snr(*SRC,650.,n_exp=2,spectral_model=spectral_model)
    original=run()
    calc.set_obs_conditions(sky_model=MODE)
    reference=run()
    calc.set_obs_conditions(pwv_mm=3.,lunar_phase=.36,airglow_scale=1.4)
    bright=run()
    for a,b,c in zip(original,reference,bright):
        assert c['sky_model']==MODE
        assert c['sky_metadata']['SKYPWV']==3.
        np.testing.assert_allclose(a['noise_var'],b['noise_var'],rtol=2.e-12)
        np.testing.assert_array_equal(a['signal'],c['signal'])
        np.testing.assert_array_equal(a['response_e_per_flam'],c['response_e_per_flam'])
        assert c['noise_var'].sum()>b['noise_var'].sum()


def test_one_monitor_band_and_switching():
    calc=calculator()
    calc.set_obs_conditions(sky_model=MODE)
    w,f=ground_spectrum()
    mags={'g':(*BAND,sky_ab(w,f,*BAND)-2.5*np.log10(2.))}
    def sky():
        return calc.compute_snr(*SRC,650.,spectral_model='just_lsf')[0]['variance_components']
    original=sky()
    calc.set_obs_conditions(sky_bands=mags)
    new=sky()
    for k in original:
        factor={'sky':2.,'stray':2.,'sky_systematic':4.}.get(k,1.)
        np.testing.assert_allclose(new[k],factor*original[k],rtol=1.e-9,err_msg=k)
    calc.set_obs_conditions(sky_model='auto')
    assert calc._make_obs().sky_model=='lenghu-dark'
    calc.set_obs_conditions(sky_model=MODE)
    np.testing.assert_array_equal(sky()['sky'],original['sky'])
    with pytest.raises(ValueError,match='dynamic'):
        calc.set_obs_conditions(sky_model='legacy',pwv_mm=2.)


def test_fits_provenance_and_mismatched_arms(tmp_path,monkeypatch):
    from just_etc import spectral_library
    calc=calculator()
    settings=dict(lunar_za=45.,lunar_angle=60.,lunar_phase=.25,airglow_scale=1.2,
                  pwv_mm=2.5,sky_bands={'g':(*BAND,21.)})
    calc.set_obs_conditions(sky_model=MODE,**settings)
    arms=calc.simulate_mock_observation(*SRC,t_exp=50.,seed=42)
    out=write_redrock_mock_spectrum(tmp_path/'single.fits',arms)
    monkeypatch.setattr(spectral_library,'JUSTExposureTimeCalculator',lambda **kw: calculator())
    batch=convert_to_redrock_format(SRC[0],[1.,1.],tmp_path/'batch.fits',nproc=1,
                                     sky_model=MODE,**settings)
    for f in (out,batch):
        with fits.open(f,checksum=True) as hdus:
            h=hdus[0].header
            assert h['SKYMODEL']==MODE and h['SKYPWV']==2.5
            assert h['MOONSEP']==60. and h['MOONZA']==45.
            assert h['NSKYBND']==1 and h['SKYM00']==21.
            assert h['SKYHASH']==arms[0]['sky_metadata']['SKYHASH']
            assert h['SKYZD']==pytest.approx(ZENITH_DEG)
    arms[1]['sky_metadata']['SKYPWV']=.5
    with pytest.raises(ValueError,match='sky_metadata'):
        write_redrock_mock_spectrum(tmp_path/'bad.fits',arms)


def test_cli_conditions(tmp_path,monkeypatch,capsys):
    calc=calculator()
    path=tmp_path/'monitor.json'
    path.write_text(json.dumps({'g':[*BAND,21.]}))
    monkeypatch.setattr(cli,'JUSTExposureTimeCalculator',lambda **kwargs: calc)
    monkeypatch.setattr(sys,'argv',['just-etc','--texp','50','--sky-model',MODE,
        '--zenith-angle','35','--lunar-za','45','--lunar-angle','60','--lunar-phase','.25',
        '--pwv-mm','2.5','--airglow-scale','1.05','--sky-bands',str(path)])
    cli.main()
    assert 'Ground sky: '+MODE in capsys.readouterr().out
    obs=calc._make_obs()
    assert obs.sky_metadata['SKYPWV']==2.5 and obs.sky_metadata['AG_SCALE']==1.05
    assert sky_ab(*obs.ground_sky,*BAND)==pytest.approx(21.,abs=1.e-7)


def test_dynamic_realtime_adapter_uses_updated_spectrum_without_gray_rescaling():
    from just_etc.realtime_adapter import build_reference
    calc=calculator()
    calc.set_obs_conditions(sky_model=MODE,zenith_angle=ZENITH_DEG)
    def sample(t):
        return build_reference(calc,*SRC,arm=1,window_A=(3500.,9400.)).sample(t)
    old=sample(0.)
    calc.set_obs_conditions(lunar_za=45.,lunar_angle=45.)
    new=sample(170.)
    np.testing.assert_array_equal(old.source_rate,new.source_rate)
    np.testing.assert_array_equal(old.read_variance,new.read_variance)
    assert np.mean(new.background_variance_rate)>np.mean(old.background_variance_rate)
    var=(123.*(new.source_variance_rate+new.background_variance_rate)+new.read_variance+
         (123.*new.sky_systematic_rate)**2)
    native=calc.compute_snr(*SRC,t_exp=123.)[1]
    np.testing.assert_allclose(var[native['valid_mask']],native['noise_var'][native['valid_mask']])
