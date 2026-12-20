"""Red-leak (*_leak) bandpasses: data files, throughput, extended FPM and glass tables, headers."""

import numpy as np
import pytest

import roman_preflight_proper as rp
from corgisim import outputs, redleak, throughput

LEAK_BANDS = {  # name, parent filter, cor_type, lam0, nlam, min, max (um)
    '1c_leak': ('1c', 'hlc_band1', 0.575, 11, 1.05, 1.15),
    '2c_leak': ('2c', 'hlc_band2', 0.660, 11, 1.10, 1.20),
    '3a_leak': ('3a', 'hlc_band3', 0.730, 11, 1.10, 1.20),
    '3d_leak': ('3d', 'hlc_band3', 0.730, 7, 1.14, 1.20),
    '3e_leak': ('3e', 'hlc_band3', 0.730, 10, 1.11, 1.20),
    '4a_leak': ('4a', 'hlc_band4', 0.825, 10, 1.11, 1.20),
}

# EXCAM QE points of excam_emccd_redleak.dat (theoretical), nm and %
QE_POINTS = [(850, 44.5), (875, 36.2), (880, 34.5), (900, 28.0), (910, 25.0), (925, 21.0), (940, 17.5), (950, 15.2),
             (960, 12.0), (975, 9.5), (990, 6.8), (1000, 5.2), (1015, 3.2), (1025, 2.2), (1040, 1.1), (1050, 0.6)]


@pytest.mark.parametrize('name', LEAK_BANDS)
def test_leak_filter_inband_equals_parent(name):
    parent = LEAK_BANDS[name][0]
    lam_p, t_p = throughput.read_throughput('filters/' + parent)
    lam, t = throughput.read_throughput('filters/' + name)
    inband = (lam >= lam_p.min()) & (lam <= lam_p.max())
    np.testing.assert_array_equal(np.interp(lam[inband], lam_p, t_p), t[inband])
    assert np.all(np.isin(lam_p, lam))
    assert np.all(t >= 0) and np.all(t <= 1)
    assert lam.max() >= 12000 and np.all(np.diff(lam) == 5.0)


def test_1c_leak_transmission():
    lam, t = throughput.read_throughput('filters/1c_leak')
    peak = lam[lam > 10000][np.argmax(t[lam > 10000])]
    assert 10800 <= peak <= 10900 and 0.05 < t[lam > 10000].max() < 0.08     # vendor scan: 6.6% at 1084 nm
    hold = (lam > 11000) & (lam <= 11500)
    np.testing.assert_allclose(t[hold], t[lam == 11000][0])     # held at the 1100 nm value
    assert 0.011 < t[lam == 11000][0] < 0.013
    assert np.all(t[lam > 11500] == 0)


@pytest.mark.parametrize('name', [n for n in LEAK_BANDS if n != '1c_leak'])
def test_leak_filters_end_at_scan(name):
    lam, t = throughput.read_throughput('filters/' + name)
    assert np.all(t[lam > 12000] == 0)
    assert t[(lam > 11000) & (lam <= 12000)].max() > 1e-3        # each leaks beyond 1.1 um


def test_redleak_qe():
    lam, qe = throughput.read_throughput('excam_emccd_redleak')
    lam0, qe0 = throughput.read_throughput('excam_emccd')
    keep = lam0 <= 8300
    np.testing.assert_array_equal(lam[:keep.sum()], lam0[keep])
    np.testing.assert_array_equal(qe[:keep.sum()], qe0[keep])
    for x, q in QE_POINTS:
        assert qe[lam == x * 10][0] == pytest.approx(q / 100, rel=1e-6)
    slope = np.log(0.6 / 1.1) / 100                              # 1040 -> 1050 nm, per angstrom
    far = lam > 10500
    np.testing.assert_allclose(qe[far], 0.006 * np.exp(slope * (lam[far] - 10500)), rtol=1e-6)
    assert lam.max() >= 12000


def test_redleak_worstcase_qe():
    lam, qe = throughput.read_throughput('excam_emccd_redleak_worstcase')
    assert lam[0] == 8500 and qe[0] == pytest.approx(0.57411) and qe[lam == 11400][0] == pytest.approx(3.6543e-5)
    far = lam > 11400
    slope = np.log(0.0036543 / 0.014041) / 100                   # 1130 -> 1140 nm, per angstrom
    np.testing.assert_allclose(qe[far], 3.6543e-5 * np.exp(slope * (lam[far] - 11400)), rtol=1e-6)
    assert lam.max() >= 12500
    lam_t, qe_t = throughput.read_throughput('excam_emccd_redleak')
    inside = (lam >= 8500) & (lam <= 10500)
    assert np.all(qe[inside] > np.interp(lam[inside], lam_t, qe_t))      # worst case exceeds theoretical


def test_leak_throughput_uses_redleak_qe():
    lam, thpt = throughput.roman_throughput('1c_leak', 'lam1040lam1160', 0, 'excam')
    lam_f, t_f = throughput.read_throughput('filters/1c_leak')
    lam_q, qe = throughput.read_throughput('excam_emccd_redleak_worstcase')
    i = np.argmin(np.abs(lam - 10850))
    optics = thpt[i] / (np.interp(lam[i], lam_f, t_f) * np.interp(lam[i], lam_q, qe))
    assert 0.3 < optics < 0.9                                    # mirrors and lenses only
    # an in-band bandpass is unchanged by the leak files: same curve as before
    lam1, thpt1 = throughput.roman_throughput('1c', 'lam580lam610', 0, 'excam')
    lam_q0, qe0 = throughput.read_throughput('excam_emccd')
    t1 = np.interp(lam1, *throughput.read_throughput('filters/1c'))
    assert np.all(thpt1 <= np.interp(lam1, lam_q0, qe0) * t1 + 1e-15)


@pytest.mark.parametrize('name', LEAK_BANDS)
def test_leak_mode_and_bandpass(name):
    parent, cor_type, lam0, nlam, lower, upper = LEAK_BANDS[name]
    mode, bp = throughput.read_mode('excam', cor_type, name)
    assert bp == dict(lam0_um=lam0, nlam=nlam, minlam_um=lower, maxlam_um=upper)
    lam_f, t_f = throughput.read_throughput('filters/' + name)
    lam = np.linspace(lower, upper, nlam) * 1e4
    assert np.interp(lam, lam_f, t_f).max() > 1e-3               # the window samples the leak
    if name == '1c_leak':
        throughput.read_mode('excam', 'hlc', name)


# each leak bandpass is allowed only in its own band's modes (spc-wide / spc-mswc accept every bandpass)
LEAK_MODES = {
    '1c_leak': {'hlc', 'hlc_band1'},
    '2c_leak': {'hlc_band2', 'spc-spec_band2', 'spc-spec_band2_rotated'},
    '3a_leak': {'hlc_band3', 'spc-spec', 'spc-spec_rotated', 'spc-spec_band3', 'spc-spec_band3_rotated'},
    '3d_leak': {'hlc_band3', 'spc-spec', 'spc-spec_rotated', 'spc-spec_band3', 'spc-spec_band3_rotated'},
    '3e_leak': {'hlc_band3', 'spc-spec', 'spc-spec_rotated', 'spc-spec_band3', 'spc-spec_band3_rotated'},
    '4a_leak': {'hlc_band4'},
}
MODE_FILES = ['hlc', 'hlc_band1', 'hlc_band2', 'hlc_band3', 'hlc_band4', 'spc-spec', 'spc-spec_rotated',
              'spc-spec_band2', 'spc-spec_band2_rotated', 'spc-spec_band3', 'spc-spec_band3_rotated']


@pytest.mark.parametrize('name', LEAK_BANDS)
def test_leak_bandpass_mode_lists(name):
    allowed = set()
    for cor_type in MODE_FILES:
        try:
            throughput.read_mode('excam', cor_type, name)
            allowed.add(cor_type)
        except ValueError:
            pass
    assert allowed == LEAK_MODES[name]


@pytest.mark.parametrize('name,cfam', [('1c_leak', '1C'), ('1C_LEAK', '1C'), ('2c_leak', '2C'), ('3a_leak', '3A'),
                                       ('3d_leak', '3D'), ('3e_leak', '3E'), ('4a_leak', '4A')])
def test_cfam_header(name, cfam):
    assert outputs.write_headers_CFAM(name) == outputs.write_headers_CFAM(cfam)


def test_cfam_header_unknown():
    with pytest.raises(ValueError, match='No CFAM'):
        outputs.write_headers_CFAM('5x')


HLC_THICKNESS = {
    'hlc_20190210b': 'hlc_band1_dx_5e-7m', 'hlc_band2_simple_dimple': 'hlc_band2_dx_6e-7m',
    'hlc_20200614b_band3': 'hlc_band3_dx_6e-7m', 'hlc_band4_simple_dimple': 'hlc_band4_dx_6e-7m'}


def _thickness_files(directory):
    d = rp.data_dir + '/' + directory + '/'
    return [d + f'{HLC_THICKNESS[directory]}_{m}_thickness_map.fits' for m in ('pmgi', 'ni', 'ti')]


@pytest.mark.parametrize('lam_m', [0.546e-6, 0.594e-6, 0.9e-6])
def test_extended_fpm_equals_original_in_band(lam_m):
    files = _thickness_files('hlc_20190210b')
    materials = ['pmgi', 'ni', 'ti', 'fused_silica']
    a, sa = rp.make_hlc_fpm(files, materials, lam_m)
    b, sb = redleak.make_hlc_fpm_extended(files, materials, lam_m)
    assert sa == sb
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-14)


@pytest.mark.parametrize('directory', HLC_THICKNESS)
def test_extended_fpm_at_leak_wavelengths(directory):
    files = _thickness_files(directory)
    for lam_m in (1.05e-6, 1.15e-6, 1.2e-6):
        fpm, _ = redleak.make_hlc_fpm_extended(files, ['pmgi', 'ni', 'ti', 'fused_silica'], lam_m)
        assert np.all(np.isfinite(fpm))
        assert np.abs(fpm).max() <= 1 + 1e-12
        assert 0 < np.abs(fpm).min() < 0.1                       # the Ni spot is still opaque-ish at 1.1 um
    with pytest.raises(ValueError, match='outside'):
        redleak.make_hlc_fpm_extended(files, ['pmgi', 'ni', 'ti', 'fused_silica'], 1.4e-6)


def test_extended_thinfilm_tables_keep_v3_points():
    t = redleak.extended_thinfilm_tables()
    for k, v in redleak._TABLES.items():
        n = len(v)
        scale = 1e-6 if '_xs_' in k else 1.0
        np.testing.assert_allclose(t[k][:n], np.array(v) * scale, rtol=1e-15)
        if '_xs_' in k:
            assert np.all(np.diff(t[k]) > 0) and t[k][-1] >= 1.25e-6


@pytest.mark.parametrize('glass', ['SILICA', 'S-BSL7R', 'PBM2R'])
def test_extended_glass_tables(glass):
    orig = np.loadtxt(rp.data_dir + f'/glass/{glass}_index.txt')
    ext = np.loadtxt(redleak.GLASS_DIR / f'{glass}_index.txt')
    np.testing.assert_array_equal(ext[:len(orig)], orig)
    assert ext[-1, 0] >= 1.25
    n = redleak.glass_index_extended(glass, np.array([0.5e-6, 0.9e-6, 1.1e-6]), None)
    assert np.all(np.diff(n) < 0)                                # normal dispersion
    from scipy.interpolate import interp1d
    np.testing.assert_allclose(n[:2], interp1d(orig[:, 0], orig[:, 1], kind='cubic')([0.5, 0.9]), atol=1e-12)


def test_optics_setup_for_leak_bandpass():
    import warnings
    from corgisim import instrument
    keywords = {'cor_type': 'hlc', 'polaxis': 10, 'output_dim': 51}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        optics = instrument.CorgiOptics('excam', '1c_leak', optics_keywords=keywords, if_quiet=True)
    assert any('polaxis' in str(x.message) for x in w)
    assert optics.optics_keywords['polaxis'] == 0
    assert optics.optics_keywords[redleak.PASSVALUE_KEY] is True
    np.testing.assert_allclose(optics.lam_um, np.linspace(1.05, 1.15, 11))
    assert optics.bandpass_header == '1c_leak' and optics.leak_scale == 2.3
    base = optics.bp(10850).value

    keywords = {'cor_type': 'hlc', 'polaxis': 0, 'output_dim': 51, 'leak_scale': 4.8}
    scaled = instrument.CorgiOptics('excam', '1c_leak', optics_keywords=keywords, if_quiet=True)
    assert scaled.bp(10850).value == pytest.approx(4.8 / 2.3 * base, rel=1e-12)
    assert scaled.optics_keywords['leak_scale'] == 4.8

    with pytest.raises(ValueError, match='only to red-leak'):
        instrument.CorgiOptics('excam', '1c', optics_keywords={'cor_type': 'hlc', 'polaxis': 0, 'output_dim': 51,
                                                               'leak_scale': 2}, if_quiet=True)
    with pytest.raises(ValueError, match='nonnegative'):
        instrument.CorgiOptics('excam', '1c_leak', optics_keywords={'cor_type': 'hlc', 'polaxis': 0, 'output_dim': 51,
                                                                    'leak_scale': -1}, if_quiet=True)
    inband = instrument.CorgiOptics('excam', '1c', optics_keywords={'cor_type': 'hlc', 'polaxis': 10, 'output_dim': 51},
                                    if_quiet=True)
    assert redleak.PASSVALUE_KEY not in inband.optics_keywords and inband.optics_keywords['polaxis'] == 10
