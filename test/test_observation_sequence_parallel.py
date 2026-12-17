"""
Full test of the observation sequence generation, including satellite spots
and companion point sources, with parallel execution. The serial reference is
test_observation_sequence.py.

This file runs the same optics and scene through worker processes
(frame_runner) and checks what only a parallel run can break:
the frames equal the serial ones for the same seed, they come back in order,
and saved frames get their own files and times.
"""
from corgisim import scene, instrument, inputs, observation
from corgisim.parallel_executor import run_parallel
from astropy.io import fits
from datetime import datetime
from functools import partial
import itertools
import proper
import roman_preflight_proper
import pytest
import numpy as np
import glob
import os

N_JOBS = 2
# allow_nesting=True: every worker runs PROPER, which opens its own
# multiprocessing pool inside the worker.
frame_runner = partial(run_parallel, n_jobs=N_JOBS, allow_nesting=True)

SEED = 11
EXP_TIME = 20
N_FRAMES = 3
SATSPOT_EXP_TIME = 10
SATSPOT_N_FRAMES = 2
N_TOTAL = N_FRAMES + 3 * SATSPOT_N_FRAMES

# Header keywords taken from the wall clock or the file name, so they differ between two runs
TIME_KEYWORDS = {'FTIMEUTC', 'DATETIME', 'FILETIME', 'FILENAME', 'MJDSRT', 'MJDEND', 'SCTSRT', 'SCTEND'}
COMMENTARY_KEYWORDS = {'', 'COMMENT', 'HISTORY'}

# Turns off the clock-induced charge in the gain register for the test detectors. Only full frames can be saved as
# L1, and with the default ('roman' above em_gain 200) each full frame draws 1200 x 2200 x 604 random numbers, about
# 13 GB in each worker. Nothing tested here depends on that noise term.
NO_GAIN_CIC = {'fast_gain_mode': True, 'gain_CIC_Q': 0}


@pytest.fixture(scope='module')
def setup():
    """Same scene, optics and detector as test_generate_observation_sequence, but at output_dim=51 and without the
    gain register's clock-induced charge (NO_GAIN_CIC), to keep the run short and small."""
    Vmag = 8
    sptype = 'G0V'
    cgi_mode = 'excam'
    bandpass_corgisim = '1F'
    cor_type = 'hlc_band1'
    rootname = 'hlc_nfov_band1_ni_3e-8'
    host_star_properties = {'Vmag': Vmag, 'spectral_type': sptype, 'magtype': 'vegamag'}
    dm1 = proper.prop_fits_read(roman_preflight_proper.lib_dir + '/examples/dm_solutions/' + rootname + '_dm1_v.fits')
    dm2 = proper.prop_fits_read(roman_preflight_proper.lib_dir + '/examples/dm_solutions/' + rootname + '_dm2_v.fits')

    optics_keywords = {'cor_type': cor_type, 'use_errors': 2, 'polaxis': 10, 'output_dim': 51,
                       'use_dm1': 1, 'dm1_v': dm1, 'use_dm2': 1, 'dm2_v': dm2, 'use_fpm': 1, 'use_lyot_stop': 1, 'use_field_stop': 1}
    emccd_keywords = {'em_gain': 1000, **NO_GAIN_CIC}

    base_scene = scene.Scene(host_star_properties)
    optics = instrument.CorgiOptics(cgi_mode, bandpass_corgisim, optics_keywords=optics_keywords, if_quiet=True)
    detector = instrument.CorgiDetector(emccd_keywords, photon_counting=True)
    return base_scene, optics, detector


def generate(setup, **kwargs):
    """The seeded test sequence: satellite spot background, positive and
    negative frames, then science frames."""
    base_scene, optics, detector = setup
    detector_satspots = instrument.CorgiDetector({'em_gain': 500, **NO_GAIN_CIC})
    satspot_keywords = {'num_pairs': 2, 'sep_lamD': 7, 'angle_deg': [0, 90], 'contrast': 1e-5}
    return observation.generate_observation_sequence(base_scene, optics, detector, EXP_TIME, N_FRAMES,
                                                     satspots_are_present=True, satspots_detector=detector_satspots,
                                                     satspots_exptime=SATSPOT_EXP_TIME, satspots_number_of_frames=SATSPOT_N_FRAMES,
                                                     satspot_keywords=satspot_keywords,
                                                     full_frame=True, loc_x=300, loc_y=300, seed=SEED, **kwargs)


@pytest.fixture(scope='module')
def serial_and_parallel(setup, tmp_path_factory):
    """The same seeded sequence generated in this process and by N_JOBS
    workers. Only the parallel frames are saved."""
    output_dir = tmp_path_factory.mktemp('parallel')
    serial = generate(setup, frame_runner=None)
    parallel = generate(setup, frame_runner=frame_runner, save_as_fits=True, output_dir=str(output_dir))
    return serial, parallel, output_dir


def header_without_times(header):
    """The header as a dict, without the keywords that change from run to run (TIME_KEYWORDS) or repeat (COMMENT)."""
    return {key: header[key] for key in header if key not in TIME_KEYWORDS | COMMENTARY_KEYWORDS}


def test_parallel_frames_match_serial(serial_and_parallel):
    """With the same seed, workers give the same frames as a serial run, in
    the order the frames are taken.
    Here we check the images and the headers, except for the time stamps and
    file names, which differ between runs."""
    serial, parallel, _ = serial_and_parallel
    assert len(serial) == len(parallel) == N_TOTAL

    for i, (serial_frame, parallel_frame) in enumerate(zip(serial, parallel)):
        # The pixels must be identical: same seed per frame, whichever process made it.
        np.testing.assert_array_equal(parallel_frame.image_on_detector[1].data, serial_frame.image_on_detector[1].data,
                                      err_msg=f'frame {i}')
        for ext in (0, 1):
            # check if the headers are equal except for the time stamps and
            # file names, which differ between runs.
            assert header_without_times(parallel_frame.image_on_detector[ext].header) == \
                   header_without_times(serial_frame.image_on_detector[ext].header), f'frame {i}, extension {ext}'

    # Segment order: satellite spot background, positive and negative frames (SATSPOTS=1), then science (SATSPOTS=0)
    assert [frame.image_on_detector[1].header['SATSPOTS'] for frame in parallel] == [1] * (3 * SATSPOT_N_FRAMES) + [0] * N_FRAMES
    assert [frame.image_on_detector[1].header['EXPTIME'] for frame in parallel] == \
           [SATSPOT_EXP_TIME] * (3 * SATSPOT_N_FRAMES) + [EXP_TIME] * N_FRAMES


def test_every_frame_has_its_own_noise(serial_and_parallel):
    """Frames of one segment share the PSF but get different detector noise, also when run by different workers."""
    _, parallel, _ = serial_and_parallel
    # The three satellite spot segments (SATSPOT_N_FRAMES each), then the science segment (the last N_FRAMES)
    segments = [parallel[i:i + SATSPOT_N_FRAMES] for i in range(0, 3 * SATSPOT_N_FRAMES, SATSPOT_N_FRAMES)] + [parallel[-N_FRAMES:]]
    for segment in segments:
        for frame_a, frame_b in itertools.combinations(segment, 2):
            assert not np.array_equal(frame_a.image_on_detector[1].data, frame_b.image_on_detector[1].data)


def test_saved_parallel_frames_have_their_own_files_and_times(serial_and_parallel):
    """Frames generated at the same time get the same wall-clock FTIMEUTC.
    When saved, each frame gets the start time of its exposure instead, so
    every frame has its own L1 file."""
    _, parallel, output_dir = serial_and_parallel
    assert len(glob.glob(os.path.join(str(output_dir), '*.fits'))) == N_TOTAL

    filenames = [frame.image_on_detector[0].header['FILENAME'] for frame in parallel]
    assert len(set(filenames)) == N_TOTAL

    # FTIMEUTC steps by the exposure time of the frame before: satellite spot frames, then science frames
    ftimes = [datetime.fromisoformat(frame.image_on_detector[1].header['FTIMEUTC']) for frame in parallel]
    steps = [(t1 - t0).total_seconds() for t0, t1 in zip(ftimes[:-1], ftimes[1:])]
    expected_steps = [SATSPOT_EXP_TIME] * (3 * SATSPOT_N_FRAMES) + [EXP_TIME] * (N_FRAMES - 1)
    assert steps == pytest.approx(expected_steps)


def test_generate_observation_scenario_from_cpgs_parallel():
    """A CPGS scenario with satellite spots, run by workers: every visit's
    frames come back, each with the companion.

    cpgs_short_sequence.xml has 2 target visits with satellite spots, so 8 PSFs. Reference visits are covered by the
    serial test_generate_observation_scenario_from_cpgs. (A CPGS file with a reference star and no satellite spots
    fails on main too: detector_satspots_reference is never defined.)

    The frames are sub-frames: generate_observation_scenario_from_cpgs builds the satellite spot detectors itself,
    with the default clock-induced charge, which is only small for sub-frames. gain_CIC_Q below only reaches the
    target and reference detectors."""
    filepath = os.path.join(os.path.dirname(__file__), 'test_data', 'cpgs_short_sequence.xml')
    cpgs_keywords = {'output_dim': 51, 'fast_gain_mode': True, 'gain_CIC_Q': 0.0}
    _, _, _, visit_list, satellite_dict = inputs.load_cpgs_data(filepath, **cpgs_keywords)

    mag_companion = [10]
    dx = [3 * 49.3]
    dy = [3 * 49.3]
    point_source_info = [{'Vmag': mag_companion[0], 'magtype': 'vegamag', 'position_x': dx[0], 'position_y': dy[0]}]
    simulatedImage_list = observation.generate_observation_scenario_from_cpgs(filepath, point_source_info=point_source_info,
                                                                              frame_runner=frame_runner, seed=SEED, **cpgs_keywords)

    n_satspot_frames = 3 * satellite_dict['satellite_spots_number_of_frames']
    assert len(simulatedImage_list) == sum(visit['number_of_frames'] + n_satspot_frames for visit in visit_list)
    for simulatedImage in simulatedImage_list:
        assert simulatedImage.input_scene._point_source_Vmag == mag_companion
        assert simulatedImage.input_scene.point_source_dra == dx
        assert simulatedImage.input_scene.point_source_ddec == dy
        assert isinstance(simulatedImage.point_source_image, fits.hdu.image.PrimaryHDU)


if __name__ == '__main__':
    pytest.main([__file__, '-vv'])
