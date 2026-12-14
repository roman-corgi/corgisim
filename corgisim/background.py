"""Incoherent background: unmodulated starlight in the dark hole, in normalized intensity (NI).

Flight HLC dark holes hold light that the probes do not modulate, which the
prescription does not produce. ``CorgiOptics(..., incoherent_background_keywords=...)``
adds it as a level in NI: a fraction of the host star's unocculted peak pixel
(same star, bandpass, coronagraph, DMs and ND, without the FPM), which is how
flight NI is defined. It follows the star (brightness, spectral type, ND) and
is added before the detector, so it gets photon noise and EM gain.

Keywords (``incoherent_background_keywords``, all optional; ``{}`` gives the defaults):

- ``ni``: the level, a float or a preset name from ``data/incoherent_background.txt``
  (default ``'flight'``: HLC band 1 from flight, bands 2-4 an estimate of 1e-8).
- ``shape``:
  - ``'field_stop'`` (default for HLC): uniform inside the HLC field stop opening
    (``field_stop_radius_lam0``, 9.7 lambda0/D, about the star), zero outside;
  - ``'uniform'``: the whole output frame;
  - ``'radial'``: ``profile = (r_px, ni)``, NI against radius from the star in
    EXCAM pixels, linear between points, zero beyond the last;
  - ``'map'``: ``map``, a 2D NI array at the output size (``output_dim``), with
    the star at its center pixel.
  ``'radial'`` and ``'map'`` give NI directly; ``ni`` is not used with them.
- ``reference_peak``: the unocculted peak pixel in e-/s for this star, to skip
  its computation (one extra propagation, cached on the optics object).
"""

import hashlib
from pathlib import Path

import numpy as np
from synphot import Observation

from corgisim import redleak, throughput

PRESET_FILE = Path(__file__).parent / 'data' / 'incoherent_background.txt'
DEFAULT_PRESET = 'flight'
SHAPES = ('field_stop', 'uniform', 'radial', 'map')
HLC_TYPES = ('hlc', 'hlc_band1', 'hlc_band2', 'hlc_band3', 'hlc_band4')
# the prescription's HLC lambda0 (um) per cor_type: the field stop radius is in these units
HLC_LAM0_UM = {'hlc': 0.575, 'hlc_band1': 0.575, 'hlc_band2': 0.660, 'hlc_band3': 0.730, 'hlc_band4': 0.825}
FIELD_STOP_RADIUS_LAM0 = 9.7
_PEAK_HALF_WIDTH = 5         # px: the reference peak is searched within this many pixels of the star
_OFFSET_KEYS = ('field_stop_x_offset', 'field_stop_y_offset', 'field_stop_x_offset_m', 'field_stop_y_offset_m')


def read_presets(path=None):
    """{preset: {bandpass: (ni, basis)}} from the preset table (default data/incoherent_background.txt)."""
    out = {}
    for line in Path(path or PRESET_FILE).read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        preset, bandpass, ni, basis = line.split()
        out.setdefault(preset, {})[bandpass.lower()] = (float(ni), basis)
    return out


def setup_background(optics, keywords):
    """Check the incoherent_background_keywords against the optics; return the completed keywords."""
    kw = dict(keywords)
    unknown = set(kw) - {'ni', 'shape', 'profile', 'map', 'reference_peak'}
    if unknown:
        raise KeyError(f'Unknown incoherent_background_keywords: {sorted(unknown)}')
    if optics.cgi_mode != 'excam':
        raise NotImplementedError('The incoherent background is available only in excam mode')
    if optics.red_leak:
        raise ValueError('The incoherent background belongs to the in-band run, not to a red-leak bandpass '
                         f'({optics.bandpass_header})')
    if optics.prism in ('POL0', 'POL45'):
        raise NotImplementedError('The incoherent background is not available with the polarimetry prisms')
    is_hlc = optics.cor_type in HLC_TYPES
    shape = kw.setdefault('shape', 'field_stop' if is_hlc else None)
    if shape is None:
        raise ValueError(f"cor_type {optics.cor_type} has no field stop: give shape 'uniform', 'radial' or 'map'")
    if shape not in SHAPES:
        raise ValueError(f'shape must be one of {SHAPES}, not {shape!r}')

    if shape in ('radial', 'map'):
        if 'ni' in kw:
            raise ValueError(f"shape {shape!r} gives the NI itself: do not also give 'ni'")
        kw['source'] = 'user'
        if shape == 'radial':
            if 'profile' not in kw:
                raise KeyError("shape 'radial' needs profile = (r_px, ni)")
            r, v = (np.asarray(x, float) for x in kw['profile'])
            if r.ndim != 1 or r.shape != v.shape or np.any(np.diff(r) <= 0) or r[0] < 0:
                raise ValueError('profile must be (r_px, ni), 1D, with r_px >= 0 and increasing')
            kw['profile'] = (r, v)
        else:
            if 'map' not in kw:
                raise KeyError("shape 'map' needs map, a 2D NI array of shape (output_dim, output_dim)")
            v = np.asarray(kw['map'], float)
            if v.shape != (optics.grid_dim_out, optics.grid_dim_out):
                raise ValueError(f'map must have shape ({optics.grid_dim_out}, {optics.grid_dim_out}), not {v.shape}')
            kw['map'] = v
        if not np.all(np.isfinite(v)) or np.any(v < 0):
            raise ValueError('The incoherent background must be finite and nonnegative')
        kw['ni'] = None
    else:
        ni = kw.setdefault('ni', DEFAULT_PRESET)
        if isinstance(ni, str):
            presets = read_presets()
            if ni not in presets:
                raise ValueError(f'Unknown incoherent background preset {ni!r}; available: {sorted(presets)}')
            if not is_hlc:
                raise ValueError(f'The incoherent background presets are for the HLC; give ni explicitly for {optics.cor_type}')
            if optics.bandpass not in presets[ni]:
                raise ValueError(f'Preset {ni!r} has no value for bandpass {optics.bandpass_header}')
            kw['source'] = ni
            kw['ni'] = presets[ni][optics.bandpass][0]
        else:
            kw['source'] = 'user'
            kw['ni'] = float(ni)
        if not np.isfinite(kw['ni']) or kw['ni'] < 0:
            raise ValueError(f"The incoherent background must be a nonnegative number, not {kw['ni']}")

    if shape == 'field_stop':
        if not is_hlc:
            raise ValueError(f"shape 'field_stop' needs an HLC cor_type (cor_type {optics.cor_type} has no field stop)")
        if optics.optics_keywords.get('use_field_stop', 1) == 0:
            raise ValueError("shape 'field_stop' needs use_field_stop = 1")
        if any(optics.optics_keywords.get(k, 0) != 0 for k in _OFFSET_KEYS):
            raise NotImplementedError("shape 'field_stop' with a field stop offset is not implemented")

    if kw.get('reference_peak') is not None:
        kw['reference_peak'] = float(kw['reference_peak'])
        if not np.isfinite(kw['reference_peak']) or kw['reference_peak'] <= 0:
            raise ValueError('reference_peak must be a positive number (e-/s)')
    return kw


def field_stop_radius_px(optics):
    """The HLC field stop radius in EXCAM pixels (the stop's image size does not depend on wavelength)."""
    r_lam0 = optics.optics_keywords.get('field_stop_radius_lam0', FIELD_STOP_RADIUS_LAM0) or FIELD_STOP_RADIUS_LAM0
    return r_lam0 * HLC_LAM0_UM[optics.cor_type] / (optics.sampling_lamref_div_D * optics.lamref_um)


def _cache_key(optics):
    k = optics.optics_keywords
    h = hashlib.sha1()
    for name in ('dm1_v', 'dm2_v'):
        h.update(np.ascontiguousarray(np.asarray(k.get(name, 0), float)).tobytes())
    return (h.hexdigest(), k['polaxis'], optics.nd, optics.oversampling_factor, optics.grid_dim_out,
            k.get('use_lyot_stop'), k.get('use_field_stop'), k.get('use_pupil_lens'), k.get('use_errors'))


def _unocculted_images(optics):
    """The unocculted images per wavelength (no FPM), binned to EXCAM pixels, central (2h+1)^2 pixels: (nlam, n, n),
    each per photon entering the bandpass slice. Cached on the optics object per DM setting."""
    key = _cache_key(optics)
    cache = getattr(optics, '_incoherent_background_cache', None)
    if cache is not None and cache[0] == key:
        return cache[1]
    kw = dict(optics.optics_keywords)
    os_ = optics.oversampling_factor
    n_out = optics.grid_dim_out
    kw.update(use_fpm=0, output_dim=n_out * os_, final_sampling_m=optics.sampling_um / os_ * 1e-6)
    if kw['polaxis'] == -10:
        kw['polaxis'] = 10      # the mean aberration, for the peak
    fields, _ = redleak.prop_run_multi('roman_preflight', optics.lam_um, 1024, PASSVALUE=kw, QUIET=getattr(optics, 'quiet', False))
    h = min(_PEAK_HALF_WIDTH, n_out // 2)
    c = n_out // 2
    sl = slice((c - h) * os_, (c + h + 1) * os_)
    im = np.abs(np.asarray(fields)[:, sl, sl]) ** 2
    m = 2 * h + 1
    im = im.reshape(len(optics.lam_um), m, os_, m, os_).sum(axis=(2, 4))
    optics._incoherent_background_cache = (key, im)
    return im


def reference_peak(optics, input_scene):
    """The host star's unocculted peak pixel (e-/s): same star, bandpass, DMs and ND, without the FPM."""
    given = optics.incoherent_background_keywords.get('reference_peak')
    if given is not None:
        return given
    im = _unocculted_images(optics)
    obs = Observation(input_scene.stellar_spectrum, optics.bp)
    dlam = optics.lam_um[1] - optics.lam_um[0] if len(optics.lam_um) > 1 else 0
    counts = np.array([optics.polarizer_transmission *
                       obs.countrate(area=optics.area, waverange=[(l - 0.5 * dlam) * 1e4, (l + 0.5 * dlam) * 1e4]).value
                       for l in optics.lam_um])
    return float(np.max(np.tensordot(counts, im, axes=1)))


def ni_map(optics):
    """The background in NI per EXCAM pixel at the output size, or per pixel area at the oversampled size."""
    kw = optics.incoherent_background_keywords
    os_ = optics.oversampling_factor
    n = optics.grid_dim_out * os_
    if kw['shape'] == 'map':
        sub = np.repeat(np.repeat(kw['map'], os_, axis=0), os_, axis=1)
    else:
        yy, xx = np.indices((n, n))
        r = np.hypot(yy - n // 2, xx - n // 2) / os_           # px from the star (the center sub-pixel)
        if kw['shape'] == 'uniform':
            sub = np.full((n, n), kw['ni'])
        elif kw['shape'] == 'field_stop':
            sub = np.where(r <= field_stop_radius_px(optics), kw['ni'], 0.0)
        else:
            rp, vp = kw['profile']
            sub = np.interp(r, rp, vp, right=0.0)
            sub[r > rp[-1]] = 0.0
    if optics.return_oversample:
        return sub
    m = optics.grid_dim_out
    return sub.reshape(m, os_, m, os_).mean(axis=(1, 3))


def make_background(optics, input_scene):
    """The background image in e-/s: per pixel at output_dim, or per sub-pixel at the oversampled size
    (the per-pixel value / oversampling_factor^2), and the reference peak (e-/s)."""
    peak = reference_peak(optics, input_scene)
    im = ni_map(optics) * peak
    if optics.return_oversample:
        im = im / optics.oversampling_factor ** 2
    return im, peak
