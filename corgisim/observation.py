### Functions that will be run to simulate an observation. 
## This will likely contain functions simmilar to the functionality in Jorge's corgisims_obs 
import corgisim
import os
from corgisim import scene, instrument, inputs, outputs
import corgisim.convolution as conv
from corgisim.parallel_executor import run_parallel
from corgidrp import mocks
import copy
import warnings
import numpy as np
from datetime import datetime, timedelta


def apply_detector(sim_scene, detector, exp_time, full_frame=True, loc_x=512, loc_y=512, seed=None):
    """
    Generate emccd frame on already defined simulated scene. 

    Args:
        sim_scene: corgisim.scene.SimulatedImage: the simulated scene, before the detector.
        detector (corgisim.instrument.CorgiDetector): detector model to apply.
        exp_time (float): exposure time in seconds.
        full_frame (bool): if True, place the result in a full detector frame.
        loc_x, loc_y (int or None): sub-array/full-frame placement, see
            `generate_observation_sequence`.
        seed (int or tuple, optional): this frame's detector noise. 
            An int seeds numpy's global RNG; a tuple is a full RNG state from np.random.get_state() 
            (e.g. recorded before the same frame in a reference run, to reproduce it exactly). 
            Default None leaves numpy's global RNG as it is: the frame draws from the process's current stream.
            Setting a seed ensures reproducibility of the same frame across different runs on the same machine, so the user can compare the frames and debug later on.

    Returns:
        corgisim.scene.SimulatedImage: the generated frame.
    """
    # if there is no seed, the current state of numpy's global RNG is used, as before.
    if seed is not None:
        rng_state = np.random.get_state() # remember the full current RNG state to restore it later
        if isinstance(seed, tuple):
            np.random.set_state(seed) # jump to the given RNG state to reproduce the same frame as before
        else:
            np.random.seed(seed) # start a fresh stream from this int: the frame's noise depends only on the seed

    if full_frame:
        sim_image = detector.generate_detector_image(sim_scene, exp_time, full_frame=True, loc_x=loc_x, loc_y=loc_y)
    else:
        sim_image = detector.generate_detector_image(sim_scene, exp_time)
    
    if seed is not None: # put the caller's RNG state back, so random numbers drawn after this frame continue from where they were
        np.random.set_state(rng_state)

    return copy.deepcopy(sim_image)

def frame_seeds(seed, n_frames):
    """
    Generate one detector-noise seed per frame, derived from one base seed.

    The seeds depend only on `seed` and the frame's position in the sequence, not on which
    worker runs the frame, so serial, multiprocessing and MPI runs give the same frames 
    (assuming the same base seed is used).

    Every frame gets its own seed rather than every worker sharing one seed, which would repeat 
    the same noise in different frames. 

    The same `seed` (int or SeedSequence) always gives the same list, so give each visit its own seed. 

    Args:
        seed (int, numpy.random.SeedSequence or None): base seed. None gives no seeds.
        n_frames (int): number of frames.

    Returns:
        list: n_frames ints (or n_frames None if `seed` is None).
    """
    if seed is None:
        return [None] * n_frames # no seeds: frames draw from the process's current RNG stream (reproducible only in a serial run with np.random.seed set by the caller)

    if isinstance(seed, np.random.SeedSequence):
        seed_sequence = seed # already a SeedSequence, so use it directly
    else:
        seed_sequence = np.random.SeedSequence(seed) # create a SeedSequence from the int seed, so the frames' seeds depend only on this base seed and their position in the sequence

    return [int(s) for s in seed_sequence.generate_state(n_frames)]


def optics_with_updates(optics, keyword_updates=None, attr_updates=None):
    """
    Return a copy of `optics` in another optics state, without modifying `optics`.

    Only runtime state can be changed this way: `optics_keywords` passed to PROPER
    (e.g. dm1_v, zindex, zval_m) and plain attributes (e.g. SATSPOTS). Settings that
    __init__ derives other attributes from (cgi_mode, bandpass, cor_type, prism, ...)
    need a new CorgiOptics instead.

    Args:
        optics (corgisim.instrument.CorgiOptics): base optics. Not modified.
        keyword_updates (dict, optional): entries to set in the copy's optics_keywords.
        attr_updates (dict, optional): attributes to set on the copy.

    Returns:
        corgisim.instrument.CorgiOptics: the copy.
    """
    optics = copy.copy(optics)
    optics.optics_keywords = {**optics.optics_keywords, **(keyword_updates or {})}
    for name, value in (attr_updates or {}).items():
        setattr(optics, name, value)
    return optics


def compute_psf(scene, optics):
    """
    Compute the PSF for a given scene and optics.
    
    Host star PSF plus any point sources for one optics state (the PROPER runs).

    A unit dispatched to `frame_runner` when every frame of a segment shares this
    optics state, see `prepare_frame_tasks`. 
    
    With `zindex`, `_generate_one_frame` also calls this function for each frame.

    Args:
        scene (corgisim.scene.Scene): input astrophysical scene.
        optics (corgisim.instrument.CorgiOptics): optics in the segment's state.

    Returns:
        corgisim.scene.SimulatedImage: the simulated scene, before the detector.
    """
    sim_scene = optics.get_host_star_psf(scene)
    if hasattr(scene, 'point_source_dra') or hasattr(scene, 'point_source_ddec'):
        sim_scene = optics.inject_point_sources(scene, sim_scene)
    return sim_scene



def simulate_disk(scene, optics):
    """
    Convolve the scene's 2D disk once, for all the frames of one visit.

    The disk only depends on the disk model, the PRF cube, the roll angle and the bandpass, which
    are the same for every segment of a visit. The satellite spot DM pattern and per-frame zernike
    values only change the PROPER runs (`_compute_psf`), not the precomputed PRF cube. So the disk
    is convolved once here, in the calling process, and `_add_disk` attaches it to every frame.

    Args:
        scene (corgisim.scene.Scene): input scene. If `scene.twoD_scene_info` is set, it needs
            'disk_model_path', 'prf_path' and 'surface_brightness_unit'; 'interpolate_prfs' is
            optional (default True).
        optics (corgisim.instrument.CorgiOptics): optics of the visit (roll angle, bandpass).

    Returns:
        numpy.ndarray or None: the convolved disk in count/s, or None if the scene has no disk.
    """
    disk_info = getattr(scene, 'twoD_scene_info', None) 
    if disk_info is None:
        return None
    if not disk_info.get('prf_path'):
        raise ValueError("twoD_scene_info requires 'prf_path' for disk injection")
    
    disk_scene = optics.simulate_2d_scene(input_scene=scene, prf_cube_path=disk_info['prf_path'], interpolate_prfs=disk_info.get('interpolate_prfs', True))
    return disk_scene.twoD_image.data


def _add_disk(sim_scene, disk, optics):
    """
    Attach the disk from `_simulate_disk` to one segment's (or frame's) simulated scene.

    The header is built from this segment's optics, so SATSPOTS and the optics keywords match the
    star's. The detector then adds the disk to the star and point sources like any other component.

    Args:
        sim_scene (corgisim.scene.SimulatedImage): output of `_compute_psf`.
        disk (numpy.ndarray): output of `_simulate_disk`. Callers skip this function when the
            scene has no disk (`_simulate_disk` returned None).
        optics (corgisim.instrument.CorgiOptics): optics in the segment's (or frame's) state.

    Returns:
        corgisim.scene.SimulatedImage: sim_scene, with `twoD_image` set.
    """
    if disk is None:
        raise ValueError("disk is None: the scene has no twoD_scene_info, so there is no disk to add. "
                         "Only call _add_disk when _simulate_disk returned a disk.")
                         
    for name in ('host_star_image', 'point_source_image'):
        component = getattr(sim_scene, name)
        if component is not None and component.data.shape != disk.shape:
            raise ValueError(f"2D scene shape {disk.shape} does not match {name} shape {component.data.shape}. "
                             "Match the disk output dimensions to the stellar output_dim.")
    sim_scene.twoD_image = outputs.create_hdu(disk, sim_info=conv._set_2D_image_sim_info(optics, sim_scene.input_scene))
    return sim_scene


def _generate_one_frame(scene, optics, detector, exp_time, full_frame=True, loc_x=512, loc_y=512, keyword_updates=None, seed=None, disk=None):
    """
    Generate a frame that needs its own optics state (e.g. a distinct zernike/drift value for this frame): PSF for that state, then the detector.
    
    This is a unit dispatched to `frame_runner` when frames don't share the same optics state.
    See `_apply_detector` for the shared optics state case.

    Args:
        scene (corgisim.scene.Scene): input astrophysical scene.
        optics (corgisim.instrument.CorgiOptics): the segment's optics, before this frame's updates. 
        detector (corgisim.instrument.CorgiDetector): detector instance.
        exp_time (float): exposure time in seconds.
        full_frame (bool): see `generate_observation_sequence`.
        loc_x, loc_y (int or None): see `generate_observation_sequence`.
        keyword_updates (dict, optional): optics_keywords for this frame only,
            e.g. {'zindex': zindex, 'zval_m': zval_m_i[i]} - speckle variation for time-series. 
        seed (int, optional): seed for this frame's detector noise, see `_apply_detector`.
        disk (numpy.ndarray, optional): the visit's convolved disk, see `_simulate_disk`.

    Returns:
        corgisim.scene.SimulatedImage: the generated frame.
    """
    frame_optics = _optics_with_updates(optics, keyword_updates)
    
    if disk is None:
        sim_scene = _compute_psf(scene, frame_optics)
    else:
        sim_scene = _add_disk(_compute_psf(scene, frame_optics), disk, frame_optics)

    return _apply_detector(sim_scene, detector, exp_time, full_frame, loc_x, loc_y, seed)


def sequence_segments(optics, detector, exp_time, n_frames, satspots_are_present=False, satspots_detector=None,
                      satspots_exptime=None, satspots_number_of_frames=None, satspot_keywords=None):
    """
    Split an observation sequence into segments, in the order the frames are taken.

    A segment is a consecutive block of frames in one visit that share the same optics
    state (DM setting, satellite spots: +,0,-, and the SATSPOTS flag) and the same detector
    setup (detector, exposure time). Within a segment, only the detector noise differs from frame to frame
    (and, with `zindex`, each frame's zernike values on top of the segment's optics).

    A visit has up to four segments: 
        - satellite spot background, positive and negative (only if `satspots_are_present`), 
        - science. 
    
    Each segment gets its own copy of the optics, so `optics` itself is not modified and the segments do not depend on each
    other: they can be computed at the same time.

    Args:
        See `generate_observation_sequence`.

    Returns:
        list of dict: one dict per segment with keys 'name', 'optics', 'detector',
        'exp_time' and 'n_frames'.
    """
    segments = []

    if satspots_are_present:
        satspot_detector_kwargs = {'detector': satspots_detector, 'exp_time': satspots_exptime, 'n_frames': satspots_number_of_frames}
        
        # Background: no spots on the DM, but flagged as part of the satellite spot sequence
        segments.append({'name': 'satspot_background', 'optics': optics_with_updates(optics, attr_updates={'SATSPOTS': 1}),
                         **satspot_detector_kwargs})

        for sign in ['positive', 'negative']:
            satspot_optics = optics_with_updates(optics)
            # add_satspot changes the copy's dm1_v and sets its SATSPOTS to 1. The keywords
            # are copied because add_satspot also adds a default 'wavelength_m' to them.
            satspot_optics.add_satspot(satspot_keywords={**satspot_keywords, 'sign': sign})
            segments.append({'name': f'satspot_{sign}', 'optics': satspot_optics, **satspot_detector_kwargs})

    segments.append({'name': 'science', 'optics': optics_with_updates(optics, attr_updates={'SATSPOTS': 0}),
                     'detector': detector, 'exp_time': exp_time, 'n_frames': n_frames})
    return segments

def prepare_frame_tasks(scene, segments, full_frame=False, loc_x=None, loc_y=None, zindex=None, zval_m_i=None, frame_runner=None, seed=None):
    """Build the per-frame work for the segments of one observation sequence.

    - `zindex is None`: the frames of a segment share its optics state. The PSFs are
      computed first, one `_compute_psf` task per segment through `frame_runner` (so the
      segments' PSFs run in parallel). Every frame task is then only the detector step
      (`_apply_detector`).
    - `zindex is not None`: every frame has its own optics state, so every frame task is
      one PROPER run plus the detector step (`_generate_one_frame`). The rows of `zval_m_i`
      follow the frames in sequence order, across all segments.

    Args:
        scene (corgisim.scene.Scene): input astrophysical scene.
        segments (list of dict): output of `sequence_segments`.
        frame_runner (callable, optional): runs the PSF tasks, see `generate_observation_sequence`.
            Default None runs them one after another in this process.
        seed (int or numpy.random.SeedSequence, optional): base seed for the detector noise, see `frame_seeds`. Default None.
        Others: see `generate_observation_sequence`.

    Returns:
        tuple: (frame_func, args_list), where frame_func(*args_list[i]) returns frame i of the
        sequence as a corgisim.scene.SimulatedImage. frame_func is a module-level function, so the
        tasks can be sent to worker processes or MPI ranks.
    """
    if frame_runner is None:
        frame_runner = run_frames_local
    seeds = frame_seeds(seed, sum(segment['n_frames'] for segment in segments))

    # The disk (if any) is the same in every segment, so it is convolved once here, before the PSFs.
    # segments[-1] is the science segment; all segments share its roll angle and bandpass.
    disk = _simulate_disk(scene, segments[-1]['optics'])

    if zindex is None:
        # One PSF per segment, all at the same time; only the detector noise changes per frame
        sim_scenes = frame_runner(compute_psf, [(scene, segment['optics']) for segment in segments])
        if disk is not None:
            sim_scenes = [_add_disk(sim_scene, disk, segment['optics'])
                          for segment, sim_scene in zip(segments, sim_scenes)]
        args_list = [(sim_scene, segment['detector'], segment['exp_time'], full_frame, loc_x, loc_y)
                     for segment, sim_scene in zip(segments, sim_scenes)
                     for i in range(segment['n_frames'])]
        return apply_detector, [args + (frame_seed,) for args, frame_seed in zip(args_list, seeds)]

    n_frames_total = sum(segment['n_frames'] for segment in segments)
    if zval_m_i is None or len(zval_m_i) != n_frames_total: 
        # CHECK - the caller must supply the time series of Zernike values (one row per frame); corgisim does not generate it yet, and generate_observation_scenario_from_cpgs does not take `zindex`.
        raise ValueError(f'zindex is given, so zval_m_i needs one row per frame of the sequence ({n_frames_total} rows, '
                         'in the order the frames are taken: satellite spot frames, if any, then science frames)')

    # Each frame has its own optics state (zval_m_i[i]), so each frame is its own PROPER run
    args_list = []
    for segment in segments:
        for i in range(segment['n_frames']):
            keyword_updates = {'zindex': zindex, 'zval_m': zval_m_i[len(args_list)]}
            args_list.append((scene, segment['optics'], segment['detector'], segment['exp_time'], full_frame, loc_x, loc_y, keyword_updates, seeds[len(args_list)], disk))

    return generate_one_frame, args_list

def run_frames_local(frame_func, args_list):
    """Default frame runner: frames run one after another in this process, no parallel processing. Used if frame_runner is None."""
    return run_parallel(frame_func, args_list, n_jobs=1)

def generate_observation_sequence(scene, optics, detector, exp_time, n_frames,
                                  satspots_are_present=False, satspots_detector=None, satspots_exptime=None, satspots_number_of_frames=None, satspot_keywords=None,
                                  vistype = 'CGIVST_TDD_OBS', visit_id= '0200001001001001001', save_as_fits= False, output_dir=None, full_frame= False, loc_x=None, loc_y=None, zindex=None, zval_m_i=None, frame_runner=None, seed=None):
    """
    Generates a sequence of simulated observations and places them on a detector.

    This function set ups the simulation of a given astrophysical scene through
    the instrument optics and then onto the detector. It first generates the host star's PSF, then injects any defined off-axis point sources and 2D disk into the simulated scene.
    
    Finally, it uses the detector model to create a detector image, optionally
    generating either a sub-array or a full-frame image for each exposure. Each observation sequence corresponds to a single visit at a specific roll angle. 

    When frame_runner is None, the frames are generated in series in this process. 

    When frame_runner is not None, here is how the parallelisation works:
    
        Parallelisation: the sequence is split into segments. A segment is a consecutive block
        of frames that share one optics state and one detector setup (see `sequence_segments`).
        In the order the frames are taken:
            1. satspot background (no spots on the DM, SATSPOTS=1)
            2. satspot positive (DM + positive spots)
            3. satspot negative (DM + negative spots)
            -- 1 to 3 only if `satspots_are_present`, satspots_number_of_frames each
            4. science, n_frames (same DM as the background, SATSPOTS=0)
        
        Each segment works on its own copy of `optics` and the segments do not depend on each other. 
        `frame_runner` is then called:
            - `zindex is None` (no speckle variation): first the PSFs, one task per segment (`_compute_psf`), so the
            segments' PSFs run in parallel. Then every frame of every segment is one
            detector task (`_apply_detector`).
            - `zindex is not None` (with speckle variation): every frame is one task, a PROPER run plus the detector
            step (`_generate_one_frame`), with its own row of `zval_m_i`. 
            NOTE - the caller must supply the time series of Zernike values (one row per frame); corgisim does not
            generate it yet, and generate_observation_scenario_from_cpgs does not take `zindex`.
        
        The PROPER runs inside one PSF (wavelengths, and polarization states for a POL prism)
        stay inside `get_host_star_psf`.

        A disk in scene.twoD_scene_info is convolved once per visit, in this process, before
        the PSFs (`_simulate_disk`). It does not depend on the satellite spot DM pattern or the
        zernike values, because it uses the precomputed PRF cube rather than PROPER. The same disk
        is then added to every satellite spot and science frame before the detector, with a header
        from that segment's optics (`_add_disk`).

        The frames of all segments are collected in order (satspots first, then
        science) and, if `save_as_fits`, written to disk before this function
        returns, so a caller looping over visits only holds one visit's frames at a time.

    Args:
        scene (corgisim.scene.Scene): The scene object containing information about
            the host star and any specified point sources.
        optics (corgisim.instrument.CorgiOptics): The optics object defining the
            instrument configuration, including the telescope and coronagraph.
        detector (corgisim.instrument.CorgiDetector): The detector object defining
            the detector characteristics and noise properties.
        exp_time (float): The exposure time for each individual frame in seconds.
        n_frames (int): The number of frames to generate in this observation sequence, satellite spots frames not included.
        satspots_are_present (bool): If True, the sequence also has 3*satspots_number_of_frames satellite spot frames.
        satspots_detector(corgisim.instrument.CorgiDetector): The detector object defining
            the detector characteristics and noise properties used for satellite spots
        satspots_exptime (float): The exposure time for each individual satspots frame in seconds.
        satspots_number_of_frames (int): The number of satellite spots frames OF EACH TYPE (backgroup, positive, negative) to generate; The sequence will contain 3*satspots_number_of_frames
        satspot_keywords:  A dictionary with the keywords that are used to add satellite spots. See instruments.py add_satspot for the keywords.
        save_as_fits (bool): whether or not to save the generated images as fits file
        vistype (str): A string indicating the type of visit  for populating header VISTYPE.
        visit_id (str): A string indicating the visit ID for populating header VISITID.
        output_dir: if saving as fits file, where to save them 
        full_frame (bool, optional): If True, a full-frame detector image will be generated.
            If False (default), a sub-array image is generated.
        loc_x (int, optional): The x-coordinate for the center of the sub-array in pixels
            if `full_frame` is False. If `full_frame` is True, this specifies the
            x-coordinate of the full frame's origin (top-left pixel). Required if `full_frame` is True.
        loc_y (int, optional): The y-coordinate for the center of the sub-array in pixels
            if `full_frame` is False. If `full_frame` is True, this specifies the
            y-coordinate of the full frame's origin (top-left pixel). Required if `full_frame` is True.
        zindex (list of int, optional): Zernike Noll indices as `zindex` in the
            optics keywords. Default None (all frames share the input optics keywords).
        zval_m_i (array, optional): Zernike values in meters, one row per frame, passed as `zval_m`.
            Required if `zindex` is given. Rows follow the order the frames are taken: if
            `satspots_are_present`, background, positive and negative satspot frames first
            (satspots_number_of_frames rows each), then the science frames, so the shape is
            (3*satspots_number_of_frames + n_frames) x len(zindex); otherwise n_frames x len(zindex).
        frame_runner (callable, optional): frame_runner(frame_func, args_list) runs the frame
            tasks and returns the frames in order. Default None runs them one after another
            in this process (serial). For n local worker processes pass
            functools.partial(corgisim.parallel_executor.run_parallel, n_jobs=n);
            for MPI pass functools.partial(corgisim.mpi_runtime.run_tasks_mpi, comm).
        seed (int or numpy.random.SeedSequence, optional): base seed for the detector noise. Every frame gets its own seed,
            derived from this one and the frame's position in the sequence (`frame_seeds`), so the
            frames are the same with any frame_runner (serial, n_jobs, MPI) and on every rerun.
            Default None: each frame draws from numpy's global RNG as it is (in the main process
            for serial runs, in each worker otherwise), so parallel runs are not reproducible.

    Returns:
        list[corgisim.scene.SimulatedImage]: A list of :py:class:`corgisim.scene.SimulatedImage` objects,
        where each object represents a single generated observation frame with its image data
        and associated FITS header information.
    """
    if save_as_fits == False: 
        warnings.warn(
                    "save_as_fits is set to False, so files are not automatically written to the disk. "
                    "If you want to re-use these files later, save them using outputs.save_hdu_to_fits ",
                    UserWarning,
                )
    if satspots_are_present and (satspots_detector is None or satspots_exptime is None or satspots_number_of_frames is None or satspot_keywords is None):
        raise ValueError('Satellite spots are presents but arguments are missing. Please specify satspot keywords, detector, exposure time and number of frames' )

    if frame_runner is None:
        # Serial frame generation in this process, no parallel processing.
        frame_runner = run_frames_local

    optics.visit_id = visit_id
    optics.visit_type = vistype

    # One segment per optics state (satellite spot background/positive/negative, science), each with its own optics copy
    segments = sequence_segments(optics, detector, exp_time, n_frames, satspots_are_present=satspots_are_present,
                                 satspots_detector=satspots_detector, satspots_exptime=satspots_exptime,
                                 satspots_number_of_frames=satspots_number_of_frames, satspot_keywords=satspot_keywords)

    # frame_runner calls: the segments' PSFs (inside prepare_frame_takss, only if zindex is None - no speckle variation), then every frame
    frame_func, args_list = prepare_frame_tasks(scene, segments, full_frame=full_frame, loc_x=loc_x, loc_y=loc_y,
                                                zindex=zindex, zval_m_i=zval_m_i, frame_runner=frame_runner, seed=seed)
    simulatedImage_list = frame_runner(frame_func, args_list)

    # satspot and science frames can have different exposure times
    frame_exp_times = [segment['exp_time'] for segment in segments for i in range(segment['n_frames'])]

    if save_as_fits:
        outdir = output_dir

        if outdir is None:
            local_path = corgisim.lib_dir
            outdir = os.path.join(local_path.split('corgisim')[0], 'corgisim/test/testdata')
            print("No output directory specified. FITS files saved in ", outdir)

        # Frames generated in parallel are stamped with the same wall-clock FTIMEUTC, which would give them the same L1 filename. 
        # Give frame i the start time of the i-th exposure of the sequence instead: t0 plus the sum of the exposure times of the frames before it (save_hdu_to_fits also updates FILENAME and the frame's own header).
        # The L1 filename holds FTIMEUTC to 0.1 s, so frames shorter than that (e.g. 0 s satellite spot frames in some CPGS files) are spaced by at least 0.1 s, and moved on by 0.1 s more if their filename time still equals the previous frame's.
        min_step = timedelta(seconds=0.1)
        frame_start = datetime.fromisoformat(simulatedImage_list[0].image_on_detector[1].header['FTIMEUTC'])
        previous_name_time = None
        for sim_image, frame_exp_time in zip(simulatedImage_list, frame_exp_times):
            while outputs.isotime_to_yyyymmddThhmmsss(frame_start.isoformat()) == previous_name_time:
                frame_start += min_step
            previous_name_time = outputs.isotime_to_yyyymmddThhmmsss(frame_start.isoformat())
            outputs.save_hdu_to_fits(sim_image.image_on_detector, outdir=outdir, write_as_L1=True,overwrite_ext_keywords={'FTIMEUTC': frame_start.isoformat()}, overwrite_pri_keywords={'VISITID': visit_id})
            frame_start += max(timedelta(seconds=frame_exp_time), min_step)

    return simulatedImage_list

def generate_observation_scenario_from_cpgs(filepath, save_as_fits= False, save_as_list=False, output_dir=None, full_frame=False, loc_x=None, loc_y=None, point_source_info=None, output_dim=201, polaxis=0, fast_gain_mode='auto', gain_CIC_Q='roman', frame_runner=None, seed=None, twoD_scene_info=None):
    """Generates an observation scenario by loading instrument, scene, and visit
    information from a CPGS file.

    This function attempts to load both target and reference star information.
    If only target information is available, it proceeds with that.

    Args:
        - filepath (str): The path to the CPGS XML file.
        - save_as_fits (bool): whether or not to save the generated images as fits file
        - save_as_list (bool): whether or not to save the generated images as list of file. In order to save memory, default behaviour is not to save as a list if we're saving as fits
        - output_dir: if saving as fits file, where to save them 
        - full_frame (bool, optional): If True, a full-frame detector image will be generated.
        - loc_x (int): The horizontal coordinate (in pixels) of the center where the sub_frame will be inserted, needed when full_frame=True, and image from CorgiOptics has size is smaller than 1024×1024
        - loc_y (int): The vertical coordinate (in pixels) of the center where the sub_frame will be inserted, needed when full_frame=True, and image from CorgiOptics has size is smaller than 1024×1024
        - point_source_info (list): A list of dictionaries, each representing an off-axis point source in the scene.
        - twoD_scene_info (dict, optional): disk of the target star, see `corgisim.scene.Scene`. Default None: no disk.
          The reference star never has a disk (CHECK - is that true?).
        - frame_runner (callable, optional): runs each visit's frames in parallel, see
          `generate_observation_sequence`. Visits are still run one after another, and each
          visit's frames are saved (if save_as_fits) before the next visit starts.
        - seed (int, optional): base seed for the detector noise. Each visit gets its own
          sub-seed (numpy.random.SeedSequence.spawn), so visits don't repeat each other's noise and the whole scenario is reproducible with any frame_runner (serial, n_jobs, MPI). Default None: no seeds are set and each frame draws from numpy's global RNG. The noise statistics are still correct, but the noise pattern changes from run to run. 
    Returns:
        - list[corgisim.scene.SimulatedImage]: A list of SimulatedImage objects, representing the complete observation scenario across all visits defined in the CPGS file.
    """
    # Get the detector, scene and optics used in generate obeservation sequence from CPGS file
    simulatedImage_list = []
    # Try to get target and reference
    try:
        scene_target, scene_reference, optics, detector_target, detector_reference, visit_list,satellite_dict_target, satellite_dict_reference = inputs.load_cpgs_data(filepath,output_dim=output_dim, polaxis=polaxis, fast_gain_mode=fast_gain_mode, gain_CIC_Q=gain_CIC_Q)
    # If error, only get the target        
    except ValueError:
        scene_target, optics, detector_target, visit_list, satellite_dict_target = inputs.load_cpgs_data(filepath,output_dim=output_dim, polaxis=polaxis, fast_gain_mode=fast_gain_mode, gain_CIC_Q=gain_CIC_Q)

    if point_source_info is not None:
        host_star_properties = {'Vmag': scene_target._host_star_Vmag, 'spectral_type': scene_target._host_star_sptype, 'magtype': scene_target._host_star_magtype, 'ref_flag': False}
        scene_target = scene.Scene(host_star_properties, point_source_info)

    # The disk is not in the CPGS file, so it is added to the loaded target scene
    scene_target.twoD_scene_info = twoD_scene_info

    # Satellite spot configuration
    satspots_are_present = (satellite_dict_target is not None) 
    if satspots_are_present:
        contrast1 = 1e-7
        contrast2 = 1e-5
        sep1 = 6.25
        sep2 = 13
        match satellite_dict_target['satellite_spot_conf']:
            case 0:
                sep_lamD = sep1
                angle_deg = [0,90]
                contrast = contrast1
            case 1:
                sep_lamD = sep2
                angle_deg = [0,90]
                contrast = contrast1
            case 2:
                sep_lamD = sep1
                angle_deg = [45,135]
                contrast = contrast1
            case 3:
                sep_lamD = sep2
                angle_deg = [45,135]
                contrast = contrast1
            case 4:
                sep_lamD = sep1
                angle_deg = [0,90]
                contrast = contrast2
            case 5:
                sep_lamD = sep2
                angle_deg = [0,90]
                contrast = contrast2
            case 6:
                sep_lamD = sep1
                angle_deg = [45,135]
                contrast = contrast2
            case 7:
                sep_lamD = sep2
                angle_deg = [45,135]
                contrast = contrast2
            case _:
                raise KeyError('Unknown satellite spots configuration')

        satspot_keywords = {'num_pairs':2, 'sep_lamD': sep_lamD, 'angle_deg': angle_deg, 'contrast': contrast}

        detector_satspots_target = instrument.CorgiDetector(emccd_keywords={'em_gain':satellite_dict_target['satellite_spots_gain']}, photon_counting=False) 
        if 'satellite_dict_reference' in locals():
            detector_satspots_reference = instrument.CorgiDetector(emccd_keywords={'em_gain':satellite_dict_reference['satellite_spots_gain']}, photon_counting=False) 

    prihdr, exthdr = mocks.create_default_L1_headers()
    visit_id_root = prihdr['PROGNUM']+ prihdr['EXECNUM']+prihdr['CAMPAIGN']+prihdr['SEGMENT']+prihdr['OBSNUM']
    visit_seeds = np.random.SeedSequence(seed).spawn(len(visit_list)) if seed is not None else [None] * len(visit_list)
    for visit, visit_seed in zip(visit_list, visit_seeds):
        visit_id = visit_id_root + visit['visit_num']
        # make a new subfolder for each visit 
        subfolder_name = 'V' + visit_id
        subfolder_path =  os.path.join(str(output_dir or ''), subfolder_name)
        if save_as_fits:
            os.makedirs(subfolder_path, exist_ok=True)

        optics.roll_angle = visit['roll_angle']
        simulatedImage_visit = []
        if visit['isReference']:
            simulatedImage_visit = generate_observation_sequence(scene_reference, optics, detector_reference,  visit['exp_time'], visit['number_of_frames'], 
                                                                satspots_are_present = satspots_are_present, satspots_detector = detector_satspots_reference, satspots_exptime = satellite_dict_reference['satellite_spots_frame_time'], satspots_number_of_frames = satellite_dict_reference['satellite_spots_number_of_frames'], satspot_keywords = satspot_keywords,
                                                                visit_id= visit_id, vistype= visit['vistype'], save_as_fits= save_as_fits, output_dir=subfolder_path, full_frame= full_frame,loc_x=loc_x, loc_y=loc_y, frame_runner=frame_runner, seed=visit_seed)

        else:
            simulatedImage_visit = generate_observation_sequence(scene_target, optics, detector_target,  visit['exp_time'], visit['number_of_frames'], 
                                                                satspots_are_present = satspots_are_present, satspots_detector = detector_satspots_target, satspots_exptime = satellite_dict_target['satellite_spots_frame_time'], satspots_number_of_frames = satellite_dict_target['satellite_spots_number_of_frames'], satspot_keywords = satspot_keywords,
                                                                visit_id= visit_id, vistype= visit['vistype'], save_as_fits= save_as_fits, output_dir=subfolder_path, full_frame= full_frame,loc_x=loc_x, loc_y=loc_y, frame_runner=frame_runner, seed=visit_seed)


        if not save_as_fits or (save_as_fits and save_as_list): # If we are writing the files, we are not storing the images unless explicitly told to do so
            simulatedImage_list.extend(simulatedImage_visit)

    return simulatedImage_list

    