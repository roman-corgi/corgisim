### Functions that will be run to simulate an observation. 
## This will likely contain functions simmilar to the functionality in Jorge's corgisims_obs 
import corgisim
import os
from corgisim import scene, instrument, inputs, observation, outputs
from corgidrp import mocks
import warnings
import copy 
import xml.etree.ElementTree as ET

def _cpgs_visit_prisms(filepath):
    """Read the EXCAM Wollaston setting for each CPGS visit number."""
    visit_list = ET.parse(filepath).getroot().find('visit_list')
    if visit_list is None:
        raise ValueError('CPGS XML has no visit_list.')
    prisms = {}
    for visit in visit_list.iter('cgi_visit'):
        visit_num = visit.attrib['number'].zfill(3)
        if visit.findtext('cgi_visit_type') == 'CGIVST_TDD_POL_OBS':
            prism = (visit.findtext('cgi_mechanisms/dpampos') or '').strip().upper()
            if prism not in ('POL0', 'POL45'):
                raise ValueError(f'Visit {visit_num}: invalid polarimetric DPAM position {prism!r}.')
        else:
            prism = 'None'
        prisms[visit_num] = prism
    return prisms


def generate_observation_sequence ( scene, optics, detector, exp_time, n_frames, 
                                    satspots_are_present = False, satspots_detector = None, satspots_exptime = None, satspots_number_of_frames = None, satspot_keywords = None,
                                    vistype = 'CGIVST_TDD_OBS', visit_id= '0200001001001001001', save_as_fits= False, output_dir=None, full_frame= False, loc_x=None, loc_y=None,
                                    prf_cube_path=None, interpolate_prfs=False, satspot_prf_cube_paths=None, satspot_disk_mode='strict'):
    """
    Generates a sequence of simulated observations and places them on a detector.

    This function orchestrates the simulation of a given astrophysical scene through
    the instrument optics and then onto the detector. It first generates the host star's
    PSF, then injects any defined off-axis point sources and convolves any
    extended 2D scene with the supplied PRF cube.
    Finally, it uses the detector model to create a detector image, optionally
    generating either a sub-array or a full-frame image for each exposure.
    Each observation sequence corresponds to one prism configuration within a visit
    at a specific roll angle.

    Args:
        scene (corgisim.scene.Scene): The scene object containing information about
            the host star, point sources, and optional ``twoD_scene_info``.
        optics (corgisim.instrument.CorgiOptics): The optics object defining the
            instrument configuration, including the telescope and coronagraph.
        detector (corgisim.instrument.CorgiDetector): The detector object defining
            the detector characteristics and noise properties.
        exp_time (float): The exposure time for each individual frame in seconds.
        n_frames (int): The number of frames to generate in this observation sequence, satellite spots frames not included.
        satspots_present (bool): If yes, the sequence will generate 3xsatspots_number_of_frames satellite spots frames 
        satspots_detector(corgisim.instrument.CorgiDetector): The detector object defining
            the detector characteristics and noise properties used for satellite spots
        satspots_exptime (float): The exposure time for each individual satspots frame in seconds.
        satspots_number_of_frames (int): The number of satellite spots frames OF EACH TYPE (backgroup, positive, negative) to generate; The sequence will contain 3*satspots_number_of_frames
        satspot_keywords:  A dictionary with the keywords that are used to add satellite spots. See instruments. py add_satspot for the keywords.
        save_as_fits (bool): wether or not to save the generated images as fits file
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
        prf_cube_path (str or path-like, optional): Nominal PRF cube. Required
            when ``scene.twoD_scene_info`` is provided. It must match the optics
            bandpass, coronagraph, DM solution, polarization setting, and sampling.
        interpolate_prfs (bool): Interpolate between PRFs during disk convolution.
        satspot_prf_cube_paths (dict, optional): PRF paths with ``positive`` and
            ``negative`` keys, generated with the corresponding satellite-spot
            DM patterns. Can also be supplied in ``scene.twoD_scene_info``.
        satspot_disk_mode (str): How to handle disk emission in satellite-spot
            frames when matched PRFs are unavailable: 'strict' requires matched
            positive/negative PRFs, 'nominal' reuses the nominal disk PRF
            approximately, and 'omit' excludes the disk from those frames.
            Default is 'strict'.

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
    disk_present = getattr(scene, 'twoD_scene_info', None) is not None
    if disk_present:
        if not isinstance(scene.twoD_scene_info, dict):
            raise TypeError('twoD_scene_info must be a dictionary.')
        for key in ('disk_model_path', 'surface_brightness_unit'):
            if not scene.twoD_scene_info.get(key):
                raise ValueError(f'twoD_scene_info requires {key!r}.')
        if prf_cube_path is None:
            prf_cube_path = scene.twoD_scene_info.get('prf_path')
        if prf_cube_path is None:
            raise ValueError(
                'A 2D scene requires a PRF cube path. Provide prf_cube_path '
                "directly or set twoD_scene_info['prf_path']."
            )
        if (getattr(optics, 'cgi_mode', 'excam') != 'excam' or
                getattr(optics, 'prism', 'None') not in (None, 'None', 'POL0', 'POL45')):
            raise NotImplementedError(
                '2D observation sequences support EXCAM imaging with no prism, '
                'POL0 or POL45. Spectroscopic disk propagation is not supported.'
            )
        if satspot_disk_mode not in ('strict', 'nominal', 'omit'):
            raise ValueError(
                "satspot_disk_mode must be 'strict', 'nominal', or 'omit'."
            )
        if satspot_prf_cube_paths is None:
            satspot_prf_cube_paths = scene.twoD_scene_info.get('satspot_prf_cube_paths')
        if satspots_are_present:
            missing_spot_prfs = [sign for sign in ('positive', 'negative')
                                 if not isinstance(satspot_prf_cube_paths, dict)
                                 or not satspot_prf_cube_paths.get(sign)]
            if missing_spot_prfs and satspot_disk_mode == 'strict':
                raise ValueError(
                    'Disk satellite-spot exposures need PRF cubes matching the positive '
                    'and negative DM patterns. Alternatively set '
                    "satspot_disk_mode='nominal' for an approximate "
                    "simulation or 'omit' to exclude the disk from spot-on frames."
                )
            if missing_spot_prfs:
                warnings.warn(
                    f'Satellite-spot disk simulation mode {satspot_disk_mode!r}: '
                    f'no matched PRF cube for {missing_spot_prfs}. '
                    + ('Using the nominal PRF for the disk while keeping the '
                       'satellite-spot DM pattern for the stellar PSF; results '
                       'are approximate.' if satspot_disk_mode == 'nominal' else
                       'Omitting disk flux from these spot-on frames; spot-on/off '
                       'differences will not be physically accurate.'),
                    UserWarning,
                )

    # The detector needs a valid center for both full-frame polarization beams.
    if full_frame:
        loc_x = 512 if loc_x is None else loc_x
        loc_y = 512 if loc_y is None else loc_y

    if satspots_are_present and any(value is None for value in (
            satspots_detector, satspots_exptime, satspots_number_of_frames,
            satspot_keywords)):
        raise ValueError('Satellite spots require keywords, a detector, exposure time, and number of frames.')

    def render_scene(cube_path, include_disk=True):
        rendered = optics.get_host_star_psf(scene)
        if hasattr(scene, 'point_source_dra') or hasattr(scene, 'point_source_ddec'):
            rendered = optics.inject_point_sources(scene, rendered)
        if disk_present and include_disk:
            rendered = optics.simulate_2d_scene(
                scene, prf_cube_path=cube_path, sim_scene=rendered,
                interpolate_prfs=interpolate_prfs,
            )
            # Polarimetry returns two analyzer images, not four Stokes images.
            star_shape = rendered.host_star_image.data.shape
            if getattr(optics, 'prism', 'None') in ('POL0', 'POL45') and (
                    len(star_shape) != 3 or star_shape[0] != 2):
                raise ValueError(f'Expected two stellar polarization channels; got {star_shape}.')
            if rendered.twoD_image.data.shape != star_shape:
                raise ValueError(
                    'The convolved disk and host-star images must have the same '
                    f'shape: disk {rendered.twoD_image.data.shape}, star {star_shape}. '
                    'Match the disk model, PRF cube, output_dim and polarization mode.'
                )
        return rendered

    optics.visit_id = visit_id
    optics.visit_type = vistype
    optics.SATSPOTS = 0
    sim_scene = render_scene(prf_cube_path)
    simulatedImage_list = []

    if full_frame == False : # if full_frame is false, we can't save as L1
        if satspots_are_present:
            # For each frame, we take background (no satellite spots), positive and negative
            # Background 
            for i in range(0, satspots_number_of_frames):
                sim_image = satspots_detector.generate_detector_image(sim_scene,satspots_exptime)
                simulatedImage_list.append(copy.deepcopy(sim_image))

            for sign in ["positive", "negative"]:
                signed_keywords = copy.deepcopy(satspot_keywords)
                signed_keywords["sign"] = sign
                optics.add_satspot(satspot_keywords=signed_keywords)
                try:
                    cube_path = (satspot_prf_cube_paths or {}).get(sign)
                    include_disk = not (disk_present and cube_path is None
                                        and satspot_disk_mode == 'omit')
                    if disk_present and include_disk and cube_path is None:
                        cube_path = prf_cube_path  # Explicit nominal-PRF approximation.
                    sim_scene = render_scene(cube_path, include_disk=include_disk)
                    for i in range(0, satspots_number_of_frames):
                        sim_image = satspots_detector.generate_detector_image(sim_scene,satspots_exptime)
                        simulatedImage_list.append(copy.deepcopy(sim_image))
                finally:
                    optics.remove_satspot(satspot_keywords=signed_keywords)
            sim_scene = render_scene(prf_cube_path)

        for i in range(0, n_frames):
            sim_image = detector.generate_detector_image(sim_scene,exp_time)
            simulatedImage_list.append(copy.deepcopy(sim_image))
    else:
        if save_as_fits:
            # Save the images as fits in output_dir if specified, in corgisim/test/testdata if not
            # Simulation needs to be full frame to be written as L1
            if output_dir == None:
                local_path = corgisim.lib_dir
                outdir = os.path.join(local_path.split('corgisim')[0], 'corgisim/test/testdata')
                print("No output directory specified. FITS files saved in ", outdir)
            else:
                outdir = output_dir

        if satspots_are_present:
            # For each frame, we take background (no satellite spots), positive and negative
            # Background 
            for i in range(0, satspots_number_of_frames):
                sim_image = satspots_detector.generate_detector_image(sim_scene,satspots_exptime,full_frame=True,loc_x=loc_x, loc_y=loc_y)
                simulatedImage_list.append(copy.deepcopy(sim_image))
                if save_as_fits:
                    outputs.save_hdu_to_fits(sim_image.image_on_detector,outdir=outdir, write_as_L1=True, overwrite=False)

            for sign in ["positive", "negative"]:
                signed_keywords = copy.deepcopy(satspot_keywords)
                signed_keywords["sign"] = sign
                optics.add_satspot(satspot_keywords=signed_keywords)
                try:
                    cube_path = (satspot_prf_cube_paths or {}).get(sign)
                    include_disk = not (disk_present and cube_path is None
                                        and satspot_disk_mode == 'omit')
                    if disk_present and include_disk and cube_path is None:
                        cube_path = prf_cube_path  # Explicit nominal-PRF approximation.
                    sim_scene = render_scene(cube_path, include_disk=include_disk)
                    for i in range(0, satspots_number_of_frames):
                        sim_image = satspots_detector.generate_detector_image(sim_scene,satspots_exptime, full_frame=True,loc_x=loc_x, loc_y=loc_y)
                        simulatedImage_list.append(copy.deepcopy(sim_image))
                        if save_as_fits:
                            outputs.save_hdu_to_fits(sim_image.image_on_detector,outdir=outdir, write_as_L1=True, overwrite=False)
                finally:
                    optics.remove_satspot(satspot_keywords=signed_keywords)
            sim_scene = render_scene(prf_cube_path)
        for i in range(0, n_frames):
            sim_image = detector.generate_detector_image(sim_scene,exp_time,full_frame=True,loc_x=loc_x, loc_y=loc_y)
            simulatedImage_list.append(copy.deepcopy(sim_image))

            if save_as_fits:
                outputs.save_hdu_to_fits(sim_image.image_on_detector,outdir=outdir, write_as_L1=True, overwrite=False)

    return simulatedImage_list

def generate_observation_scenario_from_cpgs(filepath, save_as_fits= False, save_as_list=False, output_dir=None, full_frame=False, loc_x=None, loc_y=None, point_source_info=None, output_dim=201, polaxis=0, fast_gain_mode='auto', gain_CIC_Q='roman',
                                            twoD_scene_info=None, prf_cube_path=None, interpolate_prfs=False, satspot_prf_cube_paths=None, satspot_disk_mode='strict'):
    """Generates an observation scenario by loading instrument, scene, and visit
    information from a CPGS file.

    This function attempts to load both target and reference star information.
    If only target information is available, it proceeds with that.

    Args:
        - filepath (str): The path to the CPGS XML file.
        - save_as_fits (bool): wether or not to save the generated images as fits file
        - save_as_list (bool): wether or not to save the generated images as list of file. In order to save memory, default behaviour is not to save as a list if we're saving as fits
        - output_dir: if saving as fits file, where to save them 
        - full_frame (bool, optional): If True, a full-frame detector image will be generated.
        - loc_x (int): The horizontal coordinate (in pixels) of the center where the sub_frame will be inserted, needed when full_frame=True, and image from CorgiOptics has size is smaller than 1024×1024
        - loc_y (int): The vertical coordinate (in pixels) of the center where the sub_frame will be inserted, needed when full_frame=True, and image from CorgiOptics has size is smaller than 1024×1024
        - point_source_info (list): A list of dictionaries, each representing an off-axis point source in the target scene.
        - twoD_scene_info (dict, optional): Target disk or extended scene, passed
          to ``scene.Scene`` alongside ``point_source_info``. Required keys are
          ``disk_model_path`` and ``surface_brightness_unit``. ``prf_path`` may
          also be provided here so all disk-related inputs live in one place.
          Use a disk-only, centred square (N, N) FITS image for total intensity
          or a (4, N, N) Stokes IQUV cube for polarimetry at the convolution
          pixel scale (currently
          0.0218 arcsec/pixel), matching the PRF cube and output image dimensions.
          Supported units include ``mJy/arcsec^2``, ``W.m^-2.pixel^-1``
          (MCFOST lambda * F_lambda), and ``contrast/pixel``.
          The disk is added only to target visits, and each visit's roll angle
          is passed to ``optics.simulate_2d_scene`` through the optics object.
        - prf_cube_path (str or path-like, optional): Nominal PRF cube matching
          the CPGS optics. Optional if ``twoD_scene_info['prf_path']`` is set;
          when both are provided, this explicit argument takes precedence.
        - interpolate_prfs (bool): Interpolate PRFs during disk convolution.
        - satspot_prf_cube_paths (dict, optional): ``positive`` and ``negative``
          PRF paths matching the satellite-spot DM patterns. May instead be
          supplied in ``twoD_scene_info``.
        - satspot_disk_mode (str): ``'strict'`` requires matched positive/negative
          PRFs when disk satellite-spot exposures are present (default);
          ``'nominal'`` reuses the nominal disk PRF as an approximation;
          ``'omit'`` excludes the disk from spot-on exposures if no matched cube
          is supplied.

    Notes:
        Disk observations support total-intensity and polarimetric EXCAM imaging.
        POL0/POL45 require the polarization-capable ``simulate_2d_scene`` from
        the 2d_pol_mode branch. The XML specifies the initial prism; both POL0
        and POL45 are simulated within each polarimetric visit, in XML order,
        using the full frame count for each configuration. The optical simulation
        handles Stokes rotation and convolution.
                             
    Returns:
        - list[corgisim.scene.SimulatedImage]: A list of SimulatedImage objects, representing the complete observation scenario across all visits defined in the CPGS file.
    """
    # Get the detector, scene and optics used in generate obeservation sequence from CPGS file
    simulatedImage_list = []
    loaded = inputs.load_cpgs_data(filepath,output_dim=output_dim, polaxis=polaxis, fast_gain_mode=fast_gain_mode, gain_CIC_Q=gain_CIC_Q)
    satellite_dict_reference = None
    if len(loaded) == 8:
        scene_target, scene_reference, optics, detector_target, detector_reference, visit_list, satellite_dict_target, satellite_dict_reference = loaded
    elif len(loaded) == 5:
        scene_target, optics, detector_target, visit_list, satellite_dict_target = loaded
    else:
        raise ValueError('load_cpgs_data must return 5 target-only or 8 target/reference values.')

    # Older CPGS loaders read DPAM but discard it from each visit dictionary.
    # Recover it from the XML instead of reusing the last visit's prism.
    visit_prisms = _cpgs_visit_prisms(filepath) if optics.cgi_mode == 'excam' else None

    if twoD_scene_info is not None:
        if not isinstance(twoD_scene_info, dict):
            raise TypeError('twoD_scene_info must be a dictionary.')
        if prf_cube_path is None:
            prf_cube_path = twoD_scene_info.get('prf_path')
        if satspot_prf_cube_paths is None:
            satspot_prf_cube_paths = twoD_scene_info.get('satspot_prf_cube_paths')

    if point_source_info is not None or twoD_scene_info is not None:
        host_star_properties = {
            'Vmag': scene_target._host_star_Vmag,
            'spectral_type': scene_target._host_star_sptype,
            'magtype': scene_target._host_star_magtype,
            'ref_flag': False,
            'target_name': getattr(scene_target, 'target_name', 'UNKNOWN'),
            'RA': getattr(scene_target, 'RA', 0.0),
            'DEC': getattr(scene_target, 'DEC', 0.0),
            'stellar_diam_mas': getattr(scene_target, '_stellar_diam_mas', None),
            'stokes_vector': copy.deepcopy(getattr(scene_target, '_host_star_stokes_vector', [1, 0, 0, 0])),
        }
        scene_target = scene.Scene(
            host_star_properties=host_star_properties,
            point_source_info=point_source_info,
            twoD_scene_info=copy.deepcopy(twoD_scene_info),
        )

    #Satellit spot configuration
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
                # contrast = contrast1
                contrast = 1e-5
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
                # contrast = contrast2
                contrast = 1e-6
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
        if satellite_dict_reference is not None:
            detector_satspots_reference = instrument.CorgiDetector(emccd_keywords={'em_gain':satellite_dict_reference['satellite_spots_gain']}, photon_counting=False) 

    target_satspot_kwargs = {}
    reference_satspot_kwargs = {}
    if satspots_are_present:
        target_satspot_kwargs = dict(
            satspots_are_present=True, satspots_detector=detector_satspots_target,
            satspots_exptime=satellite_dict_target['satellite_spots_frame_time'],
            satspots_number_of_frames=satellite_dict_target['satellite_spots_number_of_frames'],
            satspot_keywords=satspot_keywords,
        )
        if satellite_dict_reference is not None:
            reference_satspot_kwargs = dict(
                satspots_are_present=True, satspots_detector=detector_satspots_reference,
                satspots_exptime=satellite_dict_reference['satellite_spots_frame_time'],
                satspots_number_of_frames=satellite_dict_reference['satellite_spots_number_of_frames'],
                satspot_keywords=satspot_keywords,
            )

    prihdr, exthdr = mocks.create_default_L1_headers()
    visit_id_root = prihdr['PROGNUM']+ prihdr['EXECNUM']+prihdr['CAMPAIGN']+prihdr['SEGMENT']+prihdr['OBSNUM']
    for visit in visit_list:
        visit_id = visit_id_root + visit['visit_num']
        # make a new subfolder for each visit 
        subfolder_name = 'V' + visit_id
        subfolder_path =  os.path.join(str(output_dir or ''), subfolder_name)
        if save_as_fits:
            os.makedirs(subfolder_path, exist_ok=True)

        optics.roll_angle = visit['roll_angle']
        if visit_prisms is not None:
            first_prism = visit_prisms[str(visit['visit_num']).zfill(3)]
            if first_prism == 'POL0':
                prisms = ('POL0', 'POL45')
            elif first_prism == 'POL45':
                prisms = ('POL45', 'POL0')
            else:
                prisms = (first_prism,)
        else:
            # Keep the spectroscopy configuration selected by the loader.
            prisms = (None,)

        for prism in prisms:
            if visit_prisms is not None:
                optics.prism = prism
                optics.optics_keywords['prism'] = prism
            # Both prism configurations share the visit ID and roll angle.
            # The CPGS frame count is per configuration, not per visit.
            simulatedImage_visit = []
            if visit['isReference']:
                simulatedImage_visit = generate_observation_sequence(scene_reference, optics, detector_reference,  visit['exp_time'], visit['number_of_frames'], 
                                                                    visit_id= visit_id, vistype= visit['vistype'], save_as_fits= save_as_fits, output_dir=subfolder_path, full_frame= full_frame,loc_x=loc_x, loc_y=loc_y,
                                                                    **reference_satspot_kwargs)

            else:
                visit_scene = scene_target
                if (twoD_scene_info is not None and getattr(optics, 'prism', 'None') in (None, 'None')
                        and twoD_scene_info.get('total_intensity_disk_model_path')):
                    visit_scene = copy.copy(scene_target)
                    visit_scene.twoD_scene_info = copy.deepcopy(scene_target.twoD_scene_info)
                    visit_scene.twoD_scene_info['disk_model_path'] = twoD_scene_info['total_intensity_disk_model_path']
                simulatedImage_visit = generate_observation_sequence(visit_scene, optics, detector_target,  visit['exp_time'], visit['number_of_frames'], 
                                                                    visit_id= visit_id, vistype= visit['vistype'], save_as_fits= save_as_fits, output_dir=subfolder_path, full_frame= full_frame,loc_x=loc_x, loc_y=loc_y,
                                                                    prf_cube_path=prf_cube_path, interpolate_prfs=interpolate_prfs,
                                                                    satspot_prf_cube_paths=satspot_prf_cube_paths,
                                                                    satspot_disk_mode=satspot_disk_mode,
                                                                    **target_satspot_kwargs)


            if not save_as_fits or (save_as_fits and save_as_list): # If we are writing the files, we are not storing the images unless explicitly told to do so
                simulatedImage_list.extend(simulatedImage_visit)

    return simulatedImage_list
