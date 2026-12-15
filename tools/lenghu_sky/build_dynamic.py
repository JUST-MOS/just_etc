"""Build the optional airglow, scattered light and optical depth grid."""
import argparse
import hashlib
from pathlib import Path

from astropy.io import fits
import numpy as np

from build import extrapolate, HERE, HEIGHTS, SITES, UNIT, v_ab


def _verify(path, manifest):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if f"{actual}  {path.name}" not in (HERE / manifest).read_text().splitlines():
        raise ValueError(f"Unexpected reference file {path}")


def build_dynamic(eso, water, output):
    for line in (HERE/'inputs.sha256').read_text().splitlines():
        _verify(eso/line.split()[1], 'inputs.sha256')
    scale = 10**(-.4*(22.-v_ab(*extrapolate(eso, 'zenith_dark', 4300)[:2])))
    primary = fits.PrimaryHDU()
    primary.header.update(ALT_TGT=4300., SCALE=scale, PWVGRID='0.5,1.5,3.5', AIRMASS=1.2,
                          F107_SFU=130., WAVETYPE='vacuum', ORIGIN='JUST ETC / ESO SkyCalc')
    cols = []
    for index, pwv in enumerate((.5, 1.5, 3.5)):
        if pwv == 1.5:
            paths = {site: eso/f'{site}_bright.fits' for site in SITES}
        else:
            paths = {site: water/f'{h:.0f}_pwv{int(pwv*10):02d}.fits'
                     for site,h in zip(SITES,HEIGHTS)}
            for p in paths.values():
                _verify(p, 'dynamic.sha256')
        w, f, _ = extrapolate(eso,'bright',4300,pwv_mm=pwv,paths=paths,split=True)
        if not cols:
            grid = w
            cols.append(fits.Column(name='lam',array=grid,format='D',unit='nm'))
        np.testing.assert_array_equal(grid,w)
        # The only difference between the two original skies is scattered moonlight.
        if pwv == 1.5:
            _, dark, _ = extrapolate(eso,'dark',4300,split=True)
            np.testing.assert_array_equal(dark[1:],f[1:])
            assert not dark[0].any()
        for name, flux in [('moon',f[0]), ('air',f[4]+f[5]), ('other',f[1:4].sum(axis=0)+f[6])]:
            if not np.all(flux > 0):
                raise ValueError(f'Non-positive {name} component')
            cols.append(fits.Column(name=f'{name}{index}',array=flux*scale,format='D',unit=UNIT))
        # Vertical molecular depth proxy from the nearest ESO height.
        with fits.open(paths['3060m']) as h:
            for key in (('ma','ms','o3') if index==1 else ('ma',)):
                tau = -np.log(h[1].data['trans_'+key].astype(float))/1.2
                name = 'ma'+str(index) if key=='ma' else key
                cols.append(fits.Column(name=name,array=tau,format='D',unit='1'))
        if index==1:
            # Rayleigh depth scales with pressure. Estimate its log-height slope
            # from all three ESO sites using the same anchored construction.
            depths = []
            for path in paths.values():
                with fits.open(path) as h:
                    depths.append(-np.log(h[1].data['trans_rs'].astype(float))/1.2)
            dh = HEIGHTS[:2]-3060.
            slope = dh @ np.log(np.array(depths[:2])/depths[-1]) / np.dot(dh,dh)
            tau = depths[-1]*np.exp((4300.-3060.)*slope)
            cols.append(fits.Column(name='rs',array=tau,format='D',unit='1'))
    for sep in (15., 22.5, 45., 75.):
        label = f'sep{int(10*sep)}'
        paths = {site: water/f'{h:.0f}_{label}.fits' for site,h in zip(SITES,HEIGHTS)}
        for p in paths.values():
            _verify(p, 'dynamic.sha256')
        w, f, _ = extrapolate(eso,'bright',4300,split=True,paths=paths,separation=sep)
        np.testing.assert_array_equal(grid,w)
        if not np.all(f[0] > 0):
            raise ValueError('Missing angular calibration')
        cols.append(fits.Column(name=label,array=f[0]*scale,format='D',unit=UNIT))
    table = fits.BinTableHDU.from_columns(cols,name='COMPONENTS')
    fits.HDUList([primary,table]).writeto(output,checksum=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['eso','water','output']:
        parser.add_argument(name,type=Path)
    build_dynamic(**vars(parser.parse_args()))
