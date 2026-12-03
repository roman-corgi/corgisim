### Functions that will be run to simulate an observation. 
## This will likely contain functions simmilar to the functionality in Jorge's corgisims_obs 
import corgisim
import os
from corgisim import scene, instrument, inputs, observation, outputs
from corgidrp import mocks
import warnings
import copy
import numpy as np

def autogain_scales(scene, optics, peak_rate):
    """Simulate one noiseless image and return the EETC flux scale factors for autogain.

    Both factors are fractions of the unocculted stellar peak-pixel rate (`peak_rate`, photoelectrons/s):
        - scale_bright: brightest pixel of the whole image (star + point sources + 2D scene).
        - scale: brightest pixel of the point sources and 2D scene alone; equal to scale_bright
          when the scene has neither.

    Args:
        scene (corgisim.scene.Scene): scene to simulate.
        optics (corgisim.instrument.CorgiOptics): optics, already set to the roll angle and prism wanted.
        peak_rate (float): unocculted stellar peak-pixel rate from EETC (inputs.eetc_unocculted_peak_rate).

    Returns:
        tuple: (scale, scale_bright)
    """
    sim_scene = optics.get_host_star_psf(scene)
    image = sim_scene.host_star_image.data.copy()
    others = np.zeros_like(image)
    if hasattr(scene, 'point_source_dra') or hasattr(scene, 'point_source_ddec'):
        sim_scene = optics.inject_point_sources(scene, sim_scene)
        others += sim_scene.point_source_image.data
    if scene.twoD_scene_info is not None:
        sim_scene = optics.simulate_2d_scene(scene, sim_scene=sim_scene, interpolate_prfs=True)
        others += sim_scene.twoD_image.data
    image += others

    scale_bright = image.max() / peak_rate
    scale = others.max() / peak_rate if others.max() > 0 else scale_bright
    return min(scale, scale_bright), scale_bright

def _run_autogain(visit, scene, optics, autogain_state, fast_gain_mode, gain_CIC_Q):
    """Fill in an autogain visit's frame time and number of frames with EETC, and return the star's detector.

    The first autogain visit of each star simulates one image to get the flux scale factors; the other
    visits of that star reuse them. All autogain visits of a star share one detector, so they must get
    the same EM gain and photon-counting mode from EETC.
    """
    vmag, sptype = scene._host_star_Vmag, scene._host_star_sptype
    cor_type, bandpass = optics.cor_type, optics.bandpass_header
    state = autogain_state.get(visit['isReference'])
    if state is None:
        peak_rate = inputs.eetc_unocculted_peak_rate(vmag, sptype, cor_type, bandpass)
        scale, scale_bright = autogain_scales(scene, optics, peak_rate)
        print(f"Autogain {'reference' if visit['isReference'] else 'target'}: scale={scale:.3e}, scale_bright={scale_bright:.3e}")
        state = {'scales': (scale, scale_bright), 'settings': None, 'detector': None}
        autogain_state[visit['isReference']] = state

    result = inputs.eetc_autogain(vmag, sptype, cor_type, bandpass, visit['exposure_duration'], *state['scales'])
    visit['number_of_frames'] = result['number_of_frames']
    visit['exp_time'] = result['exp_time']
    settings = (result['em_gain'], result['photon_counting'])
    if state['settings'] is None:
        state['settings'] = settings
        state['detector'] = instrument.CorgiDetector(emccd_keywords={'em_gain': result['em_gain'], 'fast_gain_mode': fast_gain_mode, 'gain_CIC_Q': gain_CIC_Q},
                                                     photon_counting=result['photon_counting'])
    elif state['settings'] != settings:
        raise ValueError("Autogain visits of the same star have different exposure_duration values, "
                         "so EETC gives them different detector settings; this is not supported.")
    return state['detector']

def generate_observation_sequence ( scene, optics, detector, exp_time, n_frames, 
                                    satspots_are_present = False, satspots_detector = None, satspots_exptime = None, satspots_number_of_frames = None, satspot_keywords = None,
                                    vistype = 'CGIVST_TDD_OBS', visit_id= '0200001001001001001', save_as_fits= False, output_dir=None, full_frame= False, loc_x=None, loc_y=None):
    """
    Generates a sequence of simulated observations and places them on a detector.

    This function orchestrates the simulation of a given astrophysical scene through
    the instrument optics and then onto the detector. It first generates the host star's
    PSF, then injects any defined off-axis point sources into the simulated scene.
    Finally, it uses the detector model to create a detector image, optionally
    generating either a sub-array or a full-frame image for each exposure.
    Each observation sequence corresponds to a single visit at a specific roll angle.

    Args:
        scene (corgisim.scene.Scene): The scene object containing information about
            the host star and any specified point sources.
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
    optics.visit_id = visit_id
    optics.visit_type = vistype
    if satspots_are_present:
        optics.SATSPOTS = 1
    sim_scene = optics.get_host_star_psf(scene)
    point_source_present = False

    if hasattr(scene, 'point_source_dra') or hasattr(scene, 'point_source_ddec'):
        point_source_present = True
        sim_scene = optics.inject_point_sources(scene,sim_scene)

    if scene.twoD_scene_info is not None:
        sim_scene = optics.simulate_2d_scene(scene, sim_scene=sim_scene, interpolate_prfs=True)
    # The 2D scene (disk) does not depend on the satellite spots. The satellite-spot blocks below
    # rebuild sim_scene from the star PSF, so keep the convolved 2D image to put it back each time.
    twoD_image = sim_scene.twoD_image

    simulatedImage_list = []
    if satspots_are_present and (satspots_detector is None or satspots_exptime is None or satspots_number_of_frames is None): 
            raise ValueError('Satellite spots are presents but arguments are missing. Please specify satspot keywords, detector, exposure time and number of frames' )

    if full_frame == False : # if full_frame is false, we can't save as L1
        if satspots_are_present:
            # For each frame, we take background (no satellite spots), positive and negative
            # Background 
            for i in range(0, satspots_number_of_frames):
                sim_image = satspots_detector.generate_detector_image(sim_scene,satspots_exptime)
                simulatedImage_list.append(copy.deepcopy(sim_image))

            for sign in ["positive", "negative"]:
                satspot_keywords["sign"] = sign
                optics.add_satspot(satspot_keywords=satspot_keywords)
                #Get the new PSF with point source if present
                sim_scene = optics.get_host_star_psf(scene)
                if point_source_present:
                    sim_scene = optics.inject_point_sources(scene,sim_scene)
                sim_scene.twoD_image = twoD_image

                for i in range(0, satspots_number_of_frames):
                    sim_image = satspots_detector.generate_detector_image(sim_scene,satspots_exptime)
                    simulatedImage_list.append(copy.deepcopy(sim_image))

                optics.remove_satspot(satspot_keywords=satspot_keywords)
            sim_scene = optics.get_host_star_psf(scene)
            if point_source_present:
                sim_scene = optics.inject_point_sources(scene, sim_scene)
            sim_scene.twoD_image = twoD_image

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
                    outputs.save_hdu_to_fits(sim_image.image_on_detector,outdir=outdir ,write_as_L1=True)

            for sign in ["positive", "negative"]:
                satspot_keywords["sign"] = sign
                optics.add_satspot(satspot_keywords=satspot_keywords)
                #Get the new PSF with point source if present
                sim_scene = optics.get_host_star_psf(scene)
                if point_source_present:
                    sim_scene = optics.inject_point_sources(scene,sim_scene)
                sim_scene.twoD_image = twoD_image

                for i in range(0, satspots_number_of_frames):
                    sim_image = satspots_detector.generate_detector_image(sim_scene,satspots_exptime, full_frame=True,loc_x=loc_x, loc_y=loc_y)
                    simulatedImage_list.append(copy.deepcopy(sim_image))
                    if save_as_fits:
                        outputs.save_hdu_to_fits(sim_image.image_on_detector,outdir=outdir ,write_as_L1=True)
                          
                optics.remove_satspot(satspot_keywords=satspot_keywords)
            sim_scene = optics.get_host_star_psf(scene)  
            if point_source_present:
                sim_scene = optics.inject_point_sources(scene, sim_scene)
            sim_scene.twoD_image = twoD_image
        for i in range(0, n_frames):
            sim_image = detector.generate_detector_image(sim_scene,exp_time,full_frame=True,loc_x=loc_x, loc_y=loc_y)
            simulatedImage_list.append(copy.deepcopy(sim_image))

            if save_as_fits:
                outputs.save_hdu_to_fits(sim_image.image_on_detector,outdir=outdir ,write_as_L1=True)

    return simulatedImage_list

def generate_observation_scenario_from_cpgs(filepath, save_as_fits= False, save_as_list=False, output_dir=None, 
                                            full_frame=False, loc_x=None, loc_y=None, point_source_info=None, 
                                            output_dim=201, polaxis=0, fast_gain_mode='auto', gain_CIC_Q='roman',
                                            twoD_scene_info=None):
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
        - twoD_scene_info (dict): A dictionary containing 2D scene information.
        - point_sources_info (list): A list of dictionaries, each representing an off-axis point source in the scene.
                             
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

    if point_source_info is not None or twoD_scene_info is not None:
        host_star_properties = {'Vmag': scene_target._host_star_Vmag, 'spectral_type': scene_target._host_star_sptype, 'magtype': scene_target._host_star_magtype, 'ref_flag': False}
        scene_target = scene.Scene(host_star_properties, point_source_info,twoD_scene_info=twoD_scene_info)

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
        num_pairs = 2
        # The CPGS command info gives the actual separation, angle and contrast of each spot pair;
        # use it in preference to the pair-ID table above, which is only a fallback.
        geometry = satellite_dict_target.get('satellite_spots_geometry')
        if geometry is not None:
            sep_lamD, angle_deg, contrast = geometry['sep_lamD'], geometry['angle_deg'], geometry['contrast']
            num_pairs = len(angle_deg)

        satspot_keywords = {'num_pairs':num_pairs, 'sep_lamD': sep_lamD, 'angle_deg': angle_deg, 'contrast': contrast}

        detector_satspots_target = instrument.CorgiDetector(emccd_keywords={'em_gain':satellite_dict_target['satellite_spots_gain']}, photon_counting=False) 
        if 'satellite_dict_reference' in locals():
            detector_satspots_reference = instrument.CorgiDetector(emccd_keywords={'em_gain':satellite_dict_reference['satellite_spots_gain']}, photon_counting=False) 

    autogain_state = {}  # isReference -> EETC scale factors, detector settings and detector
    prihdr, exthdr = mocks.create_default_L1_headers()
    visit_id_root =prihdr['PROGNUM']+ prihdr['EXECNUM']+prihdr['CAMPAIGN']+prihdr['SEGMENT']+prihdr['OBSNUM']
    for visit in visit_list:
        visit_id = visit_id_root + visit['visit_num']
        # make a new subfolder for each visit 
        subfolder_name = 'V' + visit_id
        subfolder_path =  os.path.join(str(output_dir or ''), subfolder_name)
        if save_as_fits:
            os.makedirs(subfolder_path, exist_ok=True)

        optics.roll_angle = visit['roll_angle']
        # Polarimetry: each visit sets its own Wollaston prism (POL0 or POL45); the optics
        # are built once, so update the prism here. (Spectroscopy prisms are fixed at setup.)
        if optics.cgi_mode == 'excam' and visit['prism'] != optics.prism:
            optics.prism = visit['prism']
            optics.optics_keywords['prism'] = visit['prism']
        # Autogain: EETC sets the frame time, number of frames and detector gain for this visit
        if visit['autogain']:
            star_detector = _run_autogain(visit, scene_reference if visit['isReference'] else scene_target, optics,
                                          autogain_state, fast_gain_mode, gain_CIC_Q)
            if visit['isReference']:
                detector_reference = star_detector
            else:
                detector_target = star_detector
        simulatedImage_visit = []
        if visit['isReference']:
            simulatedImage_visit = generate_observation_sequence(scene_reference, optics, detector_reference,  visit['exp_time'], visit['number_of_frames'], 
                                                                satspots_are_present = satspots_are_present, satspots_detector = detector_satspots_reference, satspots_exptime = satellite_dict_reference['satellite_spots_frame_time'], satspots_number_of_frames = satellite_dict_reference['satellite_spots_number_of_frames'], satspot_keywords = satspot_keywords,
                                                                visit_id= visit_id, vistype= visit['vistype'], save_as_fits= save_as_fits, output_dir=subfolder_path, full_frame= full_frame,loc_x=loc_x, loc_y=loc_y )

        else:
            simulatedImage_visit = generate_observation_sequence(scene_target, optics, detector_target,  visit['exp_time'], visit['number_of_frames'], 
                                                                satspots_are_present = satspots_are_present, satspots_detector = detector_satspots_target, satspots_exptime = satellite_dict_target['satellite_spots_frame_time'], satspots_number_of_frames = satellite_dict_target['satellite_spots_number_of_frames'], satspot_keywords = satspot_keywords,
                                                                visit_id= visit_id, vistype= visit['vistype'], save_as_fits= save_as_fits, output_dir=subfolder_path, full_frame= full_frame,loc_x=loc_x, loc_y=loc_y )


        if not save_as_fits or (save_as_fits and save_as_list): # If we are writing the files, we are not storing the images unless explicitly told to do so
            simulatedImage_list.extend(simulatedImage_visit)

    return simulatedImage_list

    