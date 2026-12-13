"""Build the Lenghu ground-radiance reference from nine ESO SkyCalc tables."""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits, votable

HERE = Path(__file__).resolve().parent
COMPONENTS = ('flux_sml', 'flux_ssl', 'flux_zl', 'flux_tme', 'flux_ael', 'flux_arc', 'flux_tie')
UNIT = 'ph/s/m2/micron/arcsec2'
SITES = ('lasilla', 'paranal', '3060m')
HEIGHTS = np.array([2400., 2640., 3060.])


def extrapolate(directory, case, height, *, split=False, pwv_mm=1.5, paths=None, separation=None):
    """Return the original sum, or the seven radiance components for a new grid."""
    template = {'dark': 'skycalc_dark_001nm_input', 'bright': 'skycalc_bright_001nm_input',
                'zenith_dark': 'skycalc_zenith_dark_input'}[case]
    expected = json.loads((HERE / (template + '.json')).read_text())
    expected['pwv'] = pwv_mm
    if separation is not None:
        expected['moon_target_sep'] = separation
    arrays = []
    for site in SITES:
        path = paths[site] if paths is not None else directory / f'{site}_{case}.fits'
        with fits.open(path) as hdus:
            expected['observatory'] = {'lasilla': '2400', 'paranal': '2640', '3060m': '3060'}[site]
            comments = '\n'.join(hdus[0].header['COMMENT'])
            params = json.loads(comments.split('Input parameters:')[-1])
            if any(params.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Input parameters differ from {site} {case} reference')
            h = hdus[1]
            if h.columns['lam'].unit != 'nm' or h.columns['flux'].unit != UNIT:
                raise ValueError('Unexpected SkyCalc units')
            wave = h.data['lam'].astype(float)
            if arrays:
                np.testing.assert_array_equal(wave, grid)
            grid = wave
            components = np.stack([h.data[name] for name in COMPONENTS])
            np.testing.assert_allclose(components.sum(axis=0), h.data['flux'], rtol=1e-10, atol=1e-9)
            arrays.append((components, h.data['trans'].astype(float)))
    spectra = np.stack([item[0] for item in arrays])
    trans = np.stack([item[1] for item in arrays])
    if (not np.isfinite(spectra).all() or np.any(spectra < 0) or
            not np.isfinite(trans).all() or np.any((trans < 0) | (trans > 1))):
        raise ValueError('Invalid SkyCalc spectrum')
    guard = np.min(trans, axis=0) < 0.01
    usable = (~guard) & (spectra > 0).all(axis=0)
    if np.any((~guard) & ~usable & (spectra != 0).any(axis=0)):
        raise ValueError('Mixed zero and positive component outside the transmission guard')
    result = spectra[-1].copy()
    logs = np.log(spectra[:, usable])
    dh = HEIGHTS[:2] - HEIGHTS[2]
    slope = dh @ (logs[:2] - logs[2]) / np.dot(dh, dh)
    result[usable] = np.exp(logs[2] + (height - HEIGHTS[2]) * slope)
    return grid, result if split else result.sum(axis=0), guard


def v_ab(wave, flux):
    """Energy-weighted Bessell V proxy used for the original 4200 m normalization."""
    filt = votable.parse_single_table(str(HERE / 'SVO_Generic_Bessell_V_AB.xml')).to_table()
    r = np.interp(wave, np.asarray(filt['Wavelength']) / 10, filt['Transmission'], left=0, right=0)
    integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    return -2.5 * np.log10(integrate(flux * 6.62607015e-34 / (wave * 1e-9) * r, wave) /
                            integrate(3631e-23 * 1e9 / wave**2 * r, wave))


def build(directory, height, destination):
    cases = {case: extrapolate(directory, case, height) for case in ('dark', 'bright', 'zenith_dark')}
    raw_v = v_ab(*cases['zenith_dark'][:2])
    scale = 10**(-0.4 * (22.0 - raw_v))
    primary = fits.PrimaryHDU()
    for key, value in dict(ALT_TGT=height, METHOD='anchored log', SCALE=scale, RAWVAB=raw_v,
                           VABZEN=22., SQMVAB=True, GUARDT=0.01, PWV_MM=1.5, F107_SFU=130.,
                           WAVETYPE='vacuum', ORIGIN='JUST ETC / ESO SkyCalc').items():
        primary.header[key] = value
    hdus = [primary]
    for case, (wave, flux, guard) in cases.items():
        h = fits.BinTableHDU.from_columns([
            fits.Column(name='lam', array=wave, format='D', unit='nm'),
            fits.Column(name='flux', array=scale*flux, format='D', unit=UNIT),
            fits.Column(name='guard', array=guard, format='L'),
        ], name={'bright': 'HALF_MOON'}.get(case, case.upper()))
        h.header['AIRMASS'] = 1.0 if case == 'zenith_dark' else 1.2
        h.header['MOONALT'] = 45. if case == 'bright' else -45.
        if case == 'bright':
            h.header['MOONSEP'] = 60.
            h.header['SUNMSEP'] = 90.
        hdus.append(h)
        print(case, 'V_AB =', round(v_ab(wave, scale*flux), 6), 'guard bins =', guard.sum())
    fits.HDUList(hdus).writeto(destination, checksum=True)
    print('raw zenith V_AB =', raw_v, 'grey scale =', scale)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--height', default=4300, type=int)
    args = p.parse_args()
    build(args.inputs, args.height, args.output)
