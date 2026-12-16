"""Incoherent background (corgisim.background): presets, shapes, the NI reference, the detector and the headers."""

import numpy as np
import pytest
from astropy.io import fits

from corgisim import background, instrument, outputs, scene

NDIM = 51
KW = {'cor_type': 'hlc_band1', 'polaxis': 0, 'output_dim': NDIM, 'use_errors': 0}


def star(vmag=5):
    return scene.Scene({'Vmag': vmag, 'spectral_type': 'A1V', 'magtype': 'vegamag', 'ref_flag': False,
                        'target_name': 'bg', 'RA': 0, 'DEC': 0})


def optics(bandpass='1b', bg=None, oversampling_factor=3, **kw):
    k = dict(KW)
    k.update(kw)
    return instrument.CorgiOptics('excam', bandpass, optics_keywords=k, incoherent_background_keywords=bg,
                                  oversampling_factor=oversampling_factor, if_quiet=True)


def radius(n=NDIM):
    yy, xx = np.indices((n, n))
    return np.hypot(yy - n // 2, xx - n // 2)


# ---- presets and keywords (no propagation)

def test_presets():
    p = background.read_presets()['flight']
    for b in ('1', '1_all', '1a', '1b', '1c'):
        assert p[b][1] == 'flight' and 1.5e-8 < p[b][0] < 5e-8
    assert p['1c'][0] > p['1b'][0]
    for b in ('2', '2a', '2b', '2c', '3', '3a', '3b', '3c', '3d', '3e', '3g', '4', '4a', '4b', '4c'):
        assert p[b] == (1e-8, 'estimate')
    assert not any(b.endswith('_leak') for b in p)


@pytest.mark.parametrize('bandpass,cor_type', [('1b', 'hlc_band1'), ('1F', 'hlc'), ('2c', 'hlc_band2'),
                                               ('3d', 'hlc_band3'), ('4', 'hlc_band4')])
def test_default_keywords(bandpass, cor_type):
    o = optics(bandpass, bg={}, cor_type=cor_type)
    kw = o.incoherent_background_keywords
    assert kw['shape'] == 'field_stop' and kw['source'] == 'flight'
    assert kw['ni'] == background.read_presets()['flight'][o.bandpass][0]


@pytest.mark.parametrize('cor_type,lam0', [('hlc_band1', 0.575), ('hlc_band2', 0.660), ('hlc_band3', 0.730),
                                           ('hlc_band4', 0.825)])
def test_field_stop_radius(cor_type, lam0):
    o = optics({'hlc_band1': '1', 'hlc_band2': '2', 'hlc_band3': '3', 'hlc_band4': '4'}[cor_type], cor_type=cor_type)
    assert background.field_stop_radius_px(o) == pytest.approx(9.7 * lam0 / 0.25)


def test_no_keywords():
    o = optics()
    assert o.incoherent_background_keywords is None
    assert scene.SimulatedImage(star()).background_image is None


@pytest.mark.parametrize('bg,error,match', [
    ({'ni': -1e-9}, ValueError, 'nonnegative'),
    ({'ni': np.nan}, ValueError, 'nonnegative'),
    ({'ni': 'nopreset'}, ValueError, 'Unknown incoherent background preset'),
    ({'shape': 'ring'}, ValueError, 'shape must be one of'),
    ({'shape': 'radial'}, KeyError, 'profile'),
    ({'shape': 'radial', 'profile': ([0, 10], [1e-8, 1e-8]), 'ni': 1e-8}, ValueError, 'do not also give'),
    ({'shape': 'radial', 'profile': ([5, 1], [1e-8, 1e-8])}, ValueError, 'increasing'),
    ({'shape': 'map', 'map': np.zeros((5, 5))}, ValueError, 'must have shape'),
    ({'shape': 'map', 'map': -np.ones((NDIM, NDIM))}, ValueError, 'nonnegative'),
    ({'reference_peak': 0}, ValueError, 'positive'),
    ({'nl': 1e-8}, KeyError, 'Unknown'),
])
def test_keyword_errors(bg, error, match):
    with pytest.raises(error, match=match):
        optics(bg=bg)


def test_mode_errors(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='red-leak'):
        optics('1c_leak', bg={})
    table = tmp_path / 'presets.txt'
    table.write_text('# preset bandpass ni basis\nflight 1a 2e-8 flight\n', encoding='utf-8')
    monkeypatch.setattr(background, 'PRESET_FILE', table)
    with pytest.raises(ValueError, match='no value for bandpass'):
        optics('1b', bg={})
    monkeypatch.undo()
    with pytest.raises(ValueError, match='presets are for the HLC'):
        optics('1', bg={'shape': 'uniform'}, cor_type='spc-wide_band1')
    with pytest.raises(ValueError, match='has no field stop'):
        optics('1', bg={'ni': 1e-8}, cor_type='spc-wide_band1')
    with pytest.raises(ValueError, match='use_field_stop'):
        optics(bg={}, use_field_stop=0)
    with pytest.raises(NotImplementedError, match='offset'):
        optics(bg={}, field_stop_x_offset=0.5)
    with pytest.raises(NotImplementedError, match='polarimetry'):
        optics('1', bg={}, prism='POL0')
    with pytest.raises(NotImplementedError, match='excam'):
        instrument.CorgiOptics('spec', '3', optics_keywords={'cor_type': 'spc-spec_band3', 'polaxis': 0, 'output_dim': NDIM},
                               incoherent_background_keywords={'ni': 1e-8, 'shape': 'uniform'}, if_quiet=True)
    o = optics('1', bg={'ni': 1e-8, 'shape': 'uniform'}, cor_type='spc-wide_band1')    # explicit values are fine
    assert o.incoherent_background_keywords['source'] == 'user'


# ---- shapes, with a given reference peak (no propagation)

@pytest.mark.parametrize('oversample', [False, True])
def test_shapes(oversample):
    peak = 1e6
    sc = star()
    o = instrument.CorgiOptics('excam', '1b', optics_keywords=dict(KW), oversampling_factor=3, return_oversample=oversample,
                               incoherent_background_keywords={'ni': 2e-8, 'reference_peak': peak}, if_quiet=True)
    im, p = background.make_background(o, sc)
    assert p == peak
    if oversample:
        assert im.shape == (3 * NDIM, 3 * NDIM)
        im = im.reshape(NDIM, 3, NDIM, 3).sum(axis=(1, 3))          # back to e-/s per pixel
    r, rs = radius(), background.field_stop_radius_px(o)
    np.testing.assert_allclose(im[r < rs - 1], 2e-8 * peak)
    assert np.all(im[r > rs + 1] == 0)
    total = 2e-8 * peak * np.pi * rs ** 2
    assert im.sum() == pytest.approx(total, rel=0.02)

    o.incoherent_background_keywords = background.setup_background(o, {'ni': 3e-8, 'shape': 'uniform', 'reference_peak': peak})
    im, _ = background.make_background(o, sc)
    assert im.shape == ((3 * NDIM,) * 2 if oversample else (NDIM, NDIM))
    np.testing.assert_allclose(im.sum(), 3e-8 * peak * NDIM ** 2)

    if not oversample:
        rp, vp = np.array([0, 10, 20]), np.array([4e-8, 2e-8, 1e-8])
        o.incoherent_background_keywords = background.setup_background(
            o, {'shape': 'radial', 'profile': (rp, vp), 'reference_peak': peak})
        im, _ = background.make_background(o, sc)
        c = NDIM // 2
        sub = np.hypot(*np.meshgrid([-1 / 3, 0, 1 / 3], [-1 / 3, 0, 1 / 3]))
        assert im[c, c] / peak == pytest.approx(np.interp(sub, rp, vp).mean(), rel=1e-9)       # center pixel
        for x in (5, 10, 15):
            assert im[c, c + x] / peak == pytest.approx(np.interp(x, rp, vp), rel=0.02)
        assert np.all(im[radius() > 21] == 0)

        m = np.random.default_rng(1).uniform(0, 5e-8, (NDIM, NDIM))
        o.incoherent_background_keywords = background.setup_background(o, {'shape': 'map', 'map': m, 'reference_peak': peak})
        im, _ = background.make_background(o, sc)
        np.testing.assert_allclose(im, m * peak, rtol=1e-12)


# ---- with propagation: the NI reference, the image, the detector and the headers

@pytest.fixture(scope='module')
def runs():
    import proper
    import roman_preflight_proper as rp
    root = rp.lib_dir + '/examples/dm_solutions/hlc_nfov_band1_ni_3e-8'
    dm = {'use_dm1': 1, 'dm1_v': proper.prop_fits_read(root + '_dm1_v.fits'),
          'use_dm2': 1, 'dm2_v': proper.prop_fits_read(root + '_dm2_v.fits')}
    sc = star()
    o = optics('1B', bg={}, **dm)          # uppercase, as the L1 header (CFAMNAME) needs
    calls = []
    real = background.redleak.prop_run_multi

    def counting(*a, **k):
        calls.append(k['PASSVALUE'].get('use_fpm'))
        return real(*a, **k)

    background.redleak.prop_run_multi = counting
    try:
        sim = o.get_host_star_psf(sc)
        peak2 = background.reference_peak(o, star(6))                  # the cache: no new propagation
        sim_again = o.get_host_star_psf(sc)
    finally:
        background.redleak.prop_run_multi = real
    plain = optics('1B', **dm).get_host_star_psf(sc)
    direct = optics('1B', use_fpm=0, **dm).get_host_star_psf(sc).host_star_image.data
    return dict(optics=o, scene=sc, sim=sim, sim_again=sim_again, plain=plain, direct=direct, calls=calls, peak2=peak2)


def test_reference_peak(runs):
    peak = float(runs['sim'].background_image.header['INCBGREF'])
    assert peak == pytest.approx(runs['direct'].max(), rel=1e-6)
    assert runs['peak2'] == pytest.approx(peak * 10 ** -0.4, rel=1e-6)          # follows the star's brightness
    assert runs['calls'] == [1, 0, 1]                                            # the unocculted run once per DM setting


def test_background_image(runs):
    o, sim = runs['optics'], runs['sim']
    peak = sim.background_image.header['INCBGREF']
    ni = o.incoherent_background_keywords['ni']
    bg = sim.background_image.data
    r, rs = radius(), background.field_stop_radius_px(o)
    np.testing.assert_allclose(bg[r < rs - 1], ni * peak)
    assert np.all(bg[r > rs + 1] == 0)
    np.testing.assert_array_equal(sim.background_image.data, runs['sim_again'].background_image.data)


def test_host_star_unchanged(runs):
    np.testing.assert_array_equal(runs['sim'].host_star_image.data, runs['plain'].host_star_image.data)
    assert runs['plain'].background_image is None
    assert 'INCBGNI' not in runs['plain'].host_star_image.header


def test_headers(runs):
    h = runs['sim'].background_image.header
    assert h['INCBGNI'] == runs['optics'].incoherent_background_keywords['ni']
    assert h['INCBGSHP'] == 'field_stop' and h['INCBGSRC'] == 'flight' and h['INCBGREF'] > 0


def test_detector(runs):
    # the host star is replaced by zeros: a Vmag 5 star with use_errors 0 saturates the dark hole
    sim, plain = runs['sim'], runs['plain']
    dark = scene.SimulatedImage(runs['scene'])
    dark.host_star_image = fits.PrimaryHDU(np.zeros_like(plain.host_star_image.data), header=plain.host_star_image.header)
    lit = scene.SimulatedImage(runs['scene'])
    lit.host_star_image = dark.host_star_image
    lit.background_image = sim.background_image
    exptime, gain, eperdn = 1000.0, 100.0, 8.7
    det = instrument.CorgiDetector({'em_gain': gain, 'cr_rate': 0, 'read_noise': 0, 'cic_noise': 0, 'dark_rate': 0,
                                    'fast_gain_mode': True, 'e_per_dn': eperdn})
    with_bg = det.generate_detector_image(lit, exptime).image_on_detector
    without = det.generate_detector_image(dark, exptime).image_on_detector
    r, rs = radius(), background.field_stop_radius_px(runs['optics'])
    inside = r < rs - 1
    expected = sim.background_image.data[inside].mean() * exptime * gain / eperdn
    assert 10 < expected < 5000                                                 # DN: well above 0, below saturation
    diff = with_bg.data.astype(float)[inside].mean() - without.data.astype(float)[inside].mean()
    assert diff == pytest.approx(expected, rel=0.05)
    outside = with_bg.data.astype(float)[r > rs + 1].mean() - without.data.astype(float)[r > rs + 1].mean()
    assert abs(outside) < 0.01 * expected
    assert with_bg.header['INCBGSHP'] == 'field_stop' and with_bg.header['INCBGNI'] > 0
    assert 'INCBGSHP' not in without.header
    full = det.generate_detector_image(sim, exptime, full_frame=True, loc_x=300, loc_y=300).image_on_detector
    assert full[0].header['INCBGSHP'] == 'field_stop' and full[0].header['INCBGREF'] > 0
