"""Red-leak bandpasses: light through a color filter at its out-of-band, near-IR wavelengths.

A ``*_leak`` bandpass (e.g. ``1c_leak``) samples only the leak wavelengths
(1.05-1.2 um), where roman_preflight_proper v3.0's tables end:

- the HLC FPM is computed by ``make_hlc_fpm``, whose PMGI / Ni / fused-silica
  n, k tables stop at 0.91-1.04 um and return -1e123 beyond (no error);
- the glass index tables (SILICA, S-BSL7R, PBM2R) stop at 0.95 um and are
  interpolated with a cubic spline that raises beyond;
- the polarization maps stop at 0.95 um (``polaxis`` is forced to 0).

``prop_run_multi`` runs the prescription with ``make_hlc_fpm`` and
``glass_index`` replaced by versions whose tables are extended to 1.3 um
(``make_hlc_fpm_extended``, ``glass_index_extended``). The replacements are
installed in each worker process (and restored afterwards in this one); the
installed package and the prescription file are not modified. In-band runs
go to ``proper.prop_run_multi`` unchanged.
"""

import multiprocessing as mp
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import astropy.io.fits as pyfits
import numpy as np
import proper
from scipy.interpolate import interp1d

GLASS_DIR = Path(__file__).parent / 'data' / 'glass_extended'
PASSVALUE_KEY = 'red_leak'      # PASSVALUE flag set by CorgiOptics for *_leak bandpasses (ignored by the prescription)

# roman_preflight_proper v3.0 make_hlc_fpm tables (wavelength m, n or k), extended beyond their last point:
#   pmgi: Cauchy n = 1.524 + 5.176e-3/lam^2 + 2.105e-4/lam^4 (lam um),
#         offset by -5.6e-4 to join the table at 0.91 um; k = 0
#   ni: Palik, Handbook of Optical Constants of Solids (the source of the v3.0 table)
#   fused_silica: Malitson (1965) Sellmeier (equal to the v3.0 table at 1.04 um to 1e-5); k = 0
#   ti: Johnson & Christy, which ends at 1.216 um as the v3.0 table does; held constant to 1.3 um
_UM = 1e-6
_TABLES = {
    'pmgi_xs_n': [.450, .550, .650, .750, .880, .910],
    'pmgi_ys_n': [1.5547, 1.5434, 1.5374, 1.5339, 1.5316, 1.5300],
    'pmgi_xs_k': [.450, .550, .650, .750, .880, .910],
    'pmgi_ys_k': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'ti_xs_n': [.397, .413, .431, .451, .471, .496, .521, .549, .582, .617, .659, .704, .756, .821, .892, .984,
                1.088, 1.216],
    'ti_ys_n': [2.08, 2.14, 2.21, 2.27, 2.3, 2.36, 2.44, 2.54, 2.6, 2.67, 2.76, 2.86, 3.0, 3.21, 3.29, 3.35, 3.5, 3.62],
    'ti_xs_k': [.397, .413, .431, .451, .471, .496, .521, .549, .582, .617, .659, .704, .756, .821, .892, .984,
                1.088, 1.216],
    'ti_ys_k': [2.95, 2.98, 3.01, 3.04, 3.1, 3.19, 3.2, 3.43, 3.58, 3.74, 3.84, 3.96, 4.01, 4.01, 3.96, 3.97, 4.02,
                4.15],
    'ni_xs_n': [.4, .44, .48, .5, .51, .52, .53, .54, .55, .56, .57, .58, .59, .6, .64, .68, .72, .76, .8, .88, .90,
                .92, .96, 1.0, 1.04],
    'ni_ys_n': [1.61, 1.62, 1.66163, 1.678, 1.697, 1.716, 1.735, 1.754, 1.773, 1.792, 1.811, 1.830, 1.849, 1.869,
                1.98941, 2.11158, 2.25, 2.38625, 2.48, 2.63839, 2.6675, 2.69278, 2.74947, 2.80976, 2.85933],
    'ni_xs_k': [.4, .44, .48, .5, .51, .52, .53, .54, .55, .56, .57, .58, .59, .6, .64, .68, .709, .729, .751, .775,
                .8, .88, .90, .92, .96, 1.0, 1.04],
    'ni_ys_k': [2.36, 2.59353, 2.82958, 2.966, 3.023, 3.080, 3.137, 3.194, 3.251, 3.308, 3.365, 3.423, 3.480, 3.537,
                3.75882, 3.95737, 4.09, 4.18, 4.25, 4.31, 4.38, 4.61452, 4.67375, 4.73667, 4.86895, 4.99537, 5.12178],
    'fused_silica_xs_n': [.4, .5, .51, .52, .53, .54, .55, .56, .57, .58, .59, .6, .72, .76, .8, .88, .90, 1.04],
    'fused_silica_ys_n': [1.47012, 1.462, 1.462, 1.461, 1.461, 1.460, 1.460, 1.460, 1.459, 1.459, 1.458, 1.458,
                          1.45485, 1.45404, 1.45332, 1.45204, 1.45175, 1.44992],
    'fused_silica_xs_k': [.4, .6, .72, .76, .8, .88, .90, 1.04],
    'fused_silica_ys_k': [0, 0, 0, 0, 0, 0, 0, 0],
}
_LAM_EXT = 1.30                 # um: end of the extended tables
_NI_PALIK = np.array([[1.078, 2.91, 5.24], [1.127, 2.97, 5.38], [1.181, 3.01, 5.55], [1.240, 3.06, 5.74],
                      [1.305, 3.11, 5.98]])


def _pmgi_cauchy(lam_um):
    return 1.524 + 5.176e-3 / lam_um**2 + 2.105e-4 / lam_um**4


def _silica_malitson(lam_um):
    l2 = lam_um**2
    b, c = (0.6961663, 0.4079426, 0.8974794), (0.0684043**2, 0.1162414**2, 9.896161**2)
    return np.sqrt(1 + sum(bi * l2 / (l2 - ci) for bi, ci in zip(b, c)))


def extended_thinfilm_tables():
    """make_hlc_fpm's material tables (wavelengths in m), the v3.0 points kept and points beyond them added."""
    t = {k: np.array(v, dtype=float) for k, v in _TABLES.items()}
    x = np.arange(0.95, _LAM_EXT + 1e-9, 0.05)
    offset = t['pmgi_ys_n'][-1] - _pmgi_cauchy(t['pmgi_xs_n'][-1])
    for kind, ys in (('n', _pmgi_cauchy(x) + offset), ('k', np.zeros_like(x))):
        t[f'pmgi_xs_{kind}'] = np.r_[t[f'pmgi_xs_{kind}'], x]
        t[f'pmgi_ys_{kind}'] = np.r_[t[f'pmgi_ys_{kind}'], ys]
    for col, kind in ((1, 'n'), (2, 'k')):
        t[f'ni_xs_{kind}'] = np.r_[t[f'ni_xs_{kind}'], _NI_PALIK[:, 0]]
        t[f'ni_ys_{kind}'] = np.r_[t[f'ni_ys_{kind}'], _NI_PALIK[:, col]]
    x = np.arange(1.06, _LAM_EXT + 1e-9, 0.02)
    for kind, ys in (('n', _silica_malitson(x)), ('k', np.zeros_like(x))):
        t[f'fused_silica_xs_{kind}'] = np.r_[t[f'fused_silica_xs_{kind}'], x]
        t[f'fused_silica_ys_{kind}'] = np.r_[t[f'fused_silica_ys_{kind}'], ys]
    for kind in ('n', 'k'):
        t[f'ti_xs_{kind}'] = np.r_[t[f'ti_xs_{kind}'], _LAM_EXT]
        t[f'ti_ys_{kind}'] = np.r_[t[f'ti_ys_{kind}'], t[f'ti_ys_{kind}'][-1]]
    return {k: (v * _UM if '_xs_' in k else v) for k, v in t.items()}


_THINFILM = extended_thinfilm_tables()


def make_hlc_fpm_extended(thickness_map_files, materials, lambda_m, incident_angle_deg=5.5):
    """roman_preflight_proper v3.0 ``make_hlc_fpm`` with its material tables extended to 1.3 um.

    Same thickness maps, layer stack, thin-film solver and normalization; only
    the n, k lookup differs, and only beyond the v3.0 tables. Raises outside
    the extended tables instead of returning a -1e123 index.
    """
    from roman_preflight_proper.make_hlc_fpm import thin_film

    incident_angle_radians = incident_angle_deg / 180.0 * np.pi
    nmaterials = len(materials)
    nlayers = 2 + nmaterials
    if len(thickness_map_files) != nlayers - 3:
        raise Exception('Number of layers and number of thickness files not compatible')

    t, hdr = pyfits.getdata(thickness_map_files[0], header=True)
    ny, nx = t.shape
    sampling_m = hdr['PIXSIZE']
    thick = np.zeros((nlayers, ny, nx), dtype=np.float64)
    for ilayer in range(2, nlayers - 1):
        thick[ilayer, :, :] = pyfits.getdata(thickness_map_files[ilayer - 2])
    thick[1, :, :] = 1500e-9 - np.sum(thick, axis=0)

    n_material = np.zeros(nlayers, dtype=np.complex128)
    n_material[0:2] = 1.0 + 0.0j
    for ilayer in range(2, nlayers):
        m = materials[ilayer - 2]
        if m + '_xs_n' not in _THINFILM:
            raise ValueError(f'make_hlc_fpm_extended: no extended table for material {m}')
        for kind in ('n', 'k'):
            xs = _THINFILM[f'{m}_xs_{kind}']
            if not xs[0] <= lambda_m <= xs[-1]:
                raise ValueError(f'make_hlc_fpm_extended: {lambda_m:.4g} m outside the {m} table ({xs[0]:.3g}-{xs[-1]:.3g} m)')
        nval = np.interp(lambda_m, _THINFILM[m + '_xs_n'], _THINFILM[m + '_ys_n'])
        kval = np.interp(lambda_m, _THINFILM[m + '_xs_k'], _THINFILM[m + '_ys_k'])
        n_material[ilayer] = nval - 1.0j * kval

    R, T, rr, tt = thin_film(n_material, thick[1:nlayers - 1, :, :], incident_angle_radians, lambda_m, output_opd=True)
    tt = tt * np.exp(-1j * np.angle(tt[0, 0]))
    tt = tt / np.abs(tt[0, 0])
    return tt, sampling_m


def glass_index_extended(glass, lambda_m, data_dir):
    """The prescription's ``glass_index`` reading the tables extended to 1.25 um (data/glass_extended)."""
    a = np.loadtxt(GLASS_DIR / f'{glass}_index.txt')
    return interp1d(a[:, 0], a[:, 1], kind='cubic')(lambda_m * 1e6)


def _prescription_module(routine_name='roman_preflight'):
    """The prescription module prop_run will execute (it imports it by name, with the cwd on sys.path)."""
    if os.getcwd() not in sys.path:
        sys.path.insert(1, os.getcwd())
    import importlib
    return importlib.import_module(routine_name)


def install(routine_name='roman_preflight'):
    """Swap in the extended FPM and glass functions; returns what is needed to restore the originals."""
    import roman_preflight_proper as rp
    presc = _prescription_module(routine_name)
    saved = (rp, rp.make_hlc_fpm, presc, presc.glass_index)
    rp.make_hlc_fpm = make_hlc_fpm_extended
    presc.glass_index = glass_index_extended
    return saved


def restore(saved):
    rp, fpm, presc, glass = saved
    rp.make_hlc_fpm = fpm
    presc.glass_index = glass


@contextmanager
def extended_tables(routine_name='roman_preflight'):
    """Context manager: run the prescription in this process with the extended FPM and glass tables."""
    saved = install(routine_name)
    try:
        yield
    finally:
        restore(saved)


def _worker_init(routine_name, cwd):
    os.chdir(cwd)
    install(routine_name)


def prop_run_multi(routine_name, lam_um, gridsize, PASSVALUE=None, QUIET=True, **kwargs):
    """``proper.prop_run_multi``, but red-leak runs (``PASSVALUE['red_leak']``) use the extended tables.

    The red-leak path runs one wavelength per worker of a multiprocessing pool
    whose initializer installs the extended functions, as ``proper.prop_run_multi``
    would run them; the return values are the same.
    """
    if not (isinstance(PASSVALUE, dict) and PASSVALUE.get(PASSVALUE_KEY)):
        if PASSVALUE is None:
            return proper.prop_run_multi(routine_name, lam_um, gridsize, QUIET=QUIET, **kwargs)
        return proper.prop_run_multi(routine_name, lam_um, gridsize, PASSVALUE=PASSVALUE, QUIET=QUIET, **kwargs)

    lam = np.atleast_1d(np.asarray(lam_um, dtype=float))
    phase_offset = proper.switch_set('PHASE_OFFSET', **kwargs)
    params = [(routine_name, float(x), gridsize, PASSVALUE, QUIET, phase_offset) for x in lam]
    ncpus = min(kwargs.get('NCPUS', mp.cpu_count()), len(params))
    with mp.Pool(ncpus, initializer=_worker_init, initargs=(routine_name, os.getcwd())) as pool:
        res = pool.map(proper.prop_execute_multi, params)
    return np.stack([r[0] for r in res]), np.array([r[1] for r in res], dtype=float)
