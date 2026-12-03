from corgisim import scene, instrument
import xml.etree.ElementTree as ET
from  xml.etree.ElementTree import ParseError
from astropy.io import fits
from corgidrp import mocks
import numpy as np
import proper
import roman_preflight_proper
import types
import os
import re
import warnings
import eetc
from eetc.cgi_eetc import CGIEETC

MAS_PIX = 500E-9 * 360.0 * 3600.0 / (2 * np.pi * 2.363) * 1000 / 2

# Above this analog EM gain, autogain also tries photon counting and keeps whichever mode gives the higher SNR
EETC_PC_GAIN_THRESHOLD = 1000
# EETC pointer for continuous-frame EXCAM observations (CPGS exposure_duration is a continuous-frame duration)
EETC_POINTER_PATH = os.path.join(eetc.lib_dir, 'pointer_cont_frames.yaml')

def _eetc_sequence_name(cgi_eetc, cor_type, bandpass):
    """Find the EETC observing sequence matching a corgisim coronagraph mode and CFAM filter.

    EETC has no occulted sequences, so this returns the unocculted, flattened-DM sequence with the
    same pupil/Lyot (SPAM/LSAM) configuration and CFAM filter; the coronagraph attenuation is applied
    through EETC's scale factors.

    Args:
        cgi_eetc (eetc.cgi_eetc.CGIEETC): EETC instance (provides the sequence definitions).
        cor_type (str): corgisim coronagraph type, e.g. 'hlc_band1', 'spc-wide_band1', 'spc-spec_band3'.
        bandpass (str): CFAM filter, e.g. '1F'.

    Returns:
        str: EETC sequence name.
    """
    if cor_type.startswith('hlc'):
        spam_lsam = 'open_spam_nfov_lsam'
    elif cor_type.startswith('spc-wide'):
        spam_lsam = 'wfov_spam_wfov_lsam'
    elif cor_type.startswith('spc-spec'):
        spam_lsam = 'spec_spam_spec_lsam'
    else:
        raise NotImplementedError(f"No EETC sequence mapping for cor_type {cor_type}")

    for name, seq in cgi_eetc.sequences.items():
        if (seq['mode'] == 'excam_imaging' and seq['spam_lsam'] == spam_lsam and seq['cfam'] == bandpass
                and seq['fpam'].startswith('open') and seq['fsam'] == 'open' and seq['dpam'] == 'imaging_lens'
                and 'flattened' in seq['dms'] and 'pattern' not in seq['dms']):
            return name
    raise ValueError(f"No EETC sequence found for cor_type {cor_type} and bandpass {bandpass}")

def _eetc_grid_spectral_types():
    """Spectral types available in EETC's stellar flux grid."""
    return tuple(CGIEETC(mag=5.0, phot='v', spt='G0V', pointer_path=EETC_POINTER_PATH).flux_grid_spts)

def _eetc_spectral_type(sptype):
    """Convert a CPGS spectral type (e.g. 'K2') to one in EETC's stellar flux grid (e.g. 'K2V').

    CPGS files give no luminosity class, so main sequence (V) is assumed when none is present.
    If the type is not in the grid, the nearest subtype of the same class and luminosity class is used.
    """
    spt = sptype.upper() if re.search(r'[IV]', sptype[1:].upper()) else sptype.upper() + 'V'
    grid = _eetc_grid_spectral_types()
    if spt in grid:
        return spt
    match = re.match(r'([OBAFGKM])(\d+(?:\.\d+)?)(.*)', spt)
    if match is None:
        raise ValueError(f"Cannot interpret spectral type {sptype} for EETC")
    letter, subtype, lum = match.group(1), float(match.group(2)), match.group(3)
    candidates = []
    for grid_spt in grid:
        grid_match = re.match(r'([OBAFGKM])(\d+(?:\.\d+)?)(.*)', grid_spt)
        if grid_match and grid_match.group(1) == letter and grid_match.group(3) == lum:
            candidates.append((abs(float(grid_match.group(2)) - subtype), float(grid_match.group(2)), grid_spt))
    if not candidates:
        raise ValueError(f"No spectral type close to {sptype} in the EETC flux grid")
    nearest = min(candidates)[2]
    warnings.warn(f"Spectral type {spt} is not in the EETC flux grid; using {nearest}.")
    return nearest

def eetc_autogain(vmag, sptype, cor_type, bandpass, t_tot, scale, scale_bright):
    """Compute EXCAM settings (EM gain, frame time, number of frames) with EETC for a fixed total exposure time.

    Runs the analog optimization first. If the analog EM gain is above EETC_PC_GAIN_THRESHOLD, the photon-counting
    optimization is also run, and whichever gives the higher SNR per pixel is kept.

    Args:
        vmag (float): host star V magnitude.
        sptype (str): host star spectral type, e.g. 'K2' or 'K2V'.
        cor_type (str): corgisim coronagraph type.
        bandpass (str): CFAM filter, e.g. '1F'.
        t_tot (float): total exposure time in seconds (CPGS exposure_duration).
        scale (float): flux of the pixel of interest relative to the unocculted stellar peak (e.g. planet contrast).
        scale_bright (float): flux of the brightest pixel relative to the unocculted stellar peak; sets the saturation limit.

    Returns:
        dict: 'em_gain', 'exp_time', 'number_of_frames', 'photon_counting', 'snr'.
    """
    cgi_eetc = CGIEETC(mag=vmag, phot='v', spt=_eetc_spectral_type(sptype), pointer_path=EETC_POINTER_PATH)
    sequence_name = _eetc_sequence_name(cgi_eetc, cor_type, bandpass)

    n_frames, exp_time, gain, snr, _ = cgi_eetc.calc_const_int_time(sequence_name, t_tot, scale=scale, scale_bright=scale_bright)
    photon_counting = False
    if gain > EETC_PC_GAIN_THRESHOLD:
        try:
            n_frames_pc, exp_time_pc, gain_pc, snr_pc, _ = cgi_eetc.calc_pc_const_int_time(sequence_name, t_tot, scale=scale, scale_bright=scale_bright)
            if snr_pc > snr:
                n_frames, exp_time, gain, snr, photon_counting = n_frames_pc, exp_time_pc, gain_pc, snr_pc, True
        except Exception as err:
            warnings.warn(f"EETC photon-counting optimization failed ({err}); using analog settings.")

    return {'em_gain': float(gain), 'exp_time': float(exp_time), 'number_of_frames': int(np.round(n_frames)),
            'photon_counting': photon_counting, 'snr': float(snr)}

def eetc_unocculted_peak_rate(vmag, sptype, cor_type, bandpass):
    """Peak-pixel count rate (photoelectrons/s) of the unocculted star, from EETC.

    EETC's `scale` and `scale_bright` are fractions of this rate, so dividing a simulated image by it
    gives the scale factors EETC expects.
    """
    cgi_eetc = CGIEETC(mag=vmag, phot='v', spt=_eetc_spectral_type(sptype), pointer_path=EETC_POINTER_PATH)
    _, peak_rate = cgi_eetc.calc_flux_rate(_eetc_sequence_name(cgi_eetc, cor_type, bandpass))
    return float(peak_rate)
class Input():
    """
    A class that holds all the information necessary for a simulation.

    Input can be created without arguments (default values will be used), with individual arguments or with dictionnaries for host star, 
    proper keywords and emccd keywords 

    Attribute Access:
        - All attributes are made read-only after initialization.
        - Accessing an attribute (e.g., `input.source_x_offset`) will retrieve the corresponding 
          internal value (e.g., `_source_x_offset`).

    Raises:
        AttributeError: If an attempt is made to modify any attribute after initialization.
    
    """

    def __init__(self, **kwargs ):
        #Defaults dictionnaries

        # All possible proper keywords, as defined in roman_proper_preflight
        optics_keywords_default = { 'use_cvs' : 0,                 # use CVS instead of telescope? (1=yes, 0=no)
                                    'cvs_stop_x_shift_m' : 0,      # shift of CVS entrance pupil mask in meters
                                    'cvs_stop_y_shift_m' : 0,
                                    'cvs_stop_z_shift_m' : 0,     # shift of CVS entrance pupil mask along optical axis (+ is downstream)
                                    'cvs_stop_rotation_deg' : 0,   # rotation of CVS entrance pupil mask in degrees
                                    'small_spc_grid' : 0,          # set to 1 to use 500 pix across pupil, else 1000 (baseline SPCs only)
                                    'pupil_array' : 0,             # 2D array containing pupil pattern (overrides default)
                                    'pupil_mask_array' : 0,        # 2D array containing SPC pupil mask pattern (overrides default)
                                    #'fpm_array' : 0,              # 2D array containing FPM mask pattern (overrides default)
                                                                   # Not populated by default because it necessissates another default value in roman_preflight
                                    'fpm_mask' : 0,                # 2D array where 1=FPM pattern defined, 0=substrate
                                    'lyot_stop_array' : 0,         # 2D array containing Lyot stop mask pattern (overrides default)
                                    #'field_stop_array' : 0,        # 2D array containing field stop mask pattern (overrides default)
                                                                   # Not populated by default because it necessissates another default value in roman_preflight
                                    'cor_type' : 'hlc',            # coronagraph type ('hlc', 'spc-spec_band2', 'spc-spec_band3', 'spc-wide', 'none')
                                    'source_x_offset_mas' : 0,     # source offset in mas (tilt applied at primary)
                                    'source_y_offset_mas' : 0,                
                                    #'source_x_offset' : 0,   # source offset in lambda0_m/D radians (tilt applied at primary)
                                    #'source_y_offset' : 0,          
                                    'cvs_source_z_offset_m' : 0,             # additional distance between CVS source and next optic, in meters
                              
      'cvs_jitter_mirror_x_offset_mas' : 0,      # source offset in milliarcsec (tilt applied at CVS jitter mirror)
                                    'cvs_jitter_mirror_y_offset_mas' : 0,      # 
                                    #'cvs_jitter_mirror_x_offset' : 0,          # source offset in lambda0_m/D radians (tilt applied at CVS jitter mirror) 
                                    #'cvs_jitter_mirror_y_offset' : 0,
                                    'polaxis' : 0,                 # polarization axis aberrations: 
                                                                #    -2 : -45d in, Y out 
                                                                #    -1 : -45d in, X out 
                                                                #     1 : +45d in, X out 
                                                                #     2 : +45d in, Y out 
                                                                #     5 : mean of modes -1 & +1 (X channel polarizer)
                                                                #     6 : mean of modes -2 & +2 (Y channel polarizer)
                                                                #    10 : mean of all modes (no polarization filtering)
                                    'use_errors' : 1,              # use optical surface phase errors? 1 or 0 
                                    'zindex' : np.array([0,0]),    # array of Zernike polynomial indices
                                    'zval_m' : np.array([0,0]),    # array of Zernike coefficients (meters RMS WFE)
                                    'sm_despace_m' : 0,            # secondary mirror despace (meters) 
                                    'use_pupil_defocus' : 1,       # include pupil defocus
                                    'use_aperture' : 0,            # use apertures on all optics? 1 or 0
                                    #'cgi_x_shift_pupdiam' : 0,     # X,Y shear of wavefront at FSM (bulk displacement of CGI); normalized relative to pupil diameter
                                    #'cgi_y_shift_pupdiam' : 0,          
                                    'cgi_x_shift_m' : 0,           # X,Y shear of wavefront at FSM (bulk displacement of CGI) in meters
                                    'cgi_y_shift_m' : 0,          
                                #    'end_at_fsm' : 0,              # end propagation after propagating to FSM (no FSM errors)
                                    'fsm_x_offset_mas' : 0,       # offset in focal plane caused by tilt of FSM in mas
                                    'fsm_y_offset_mas' : 0,         
                                    #'fsm_x_offset' : 0,            # offset in focal plane caused by tilt of FSM in lambda0/D
                                    #'fsm_y_offset' : 0,            
                                    'fcm_z_shift_m' : 0,          # offset (meters) of focus correction mirror (+ increases path length)
                                    'use_dm1' : 0,                 # use DM1? 1 or 0
                                    'use_dm2' : 0,                 # use DM2? 1 or 0
                                #   'dm_version' : rp.dm_version  # string, DM version
                                    'dm_v_quant' : 110.0 / 2.**16, # DM DAC voltage quantization resolution 
                                    'dm_sampling_m' : 0.9906e-3,   # actuator spacing in meters
                                    'dm_temp_c' : 26.0,
                                    'dm1_v' : np.zeros((48,48)),
                                    'dm1_xc_act' : 23.5,           # for 48x48 DM, wavefront centered at actuator intersections: (0,0) : 1st actuator center
                                    'dm1_yc_act' : 23.5,              
                                    'dm1_xtilt_deg' : 9.65,        # effective DM tilt in deg including 9.65 deg actual tilt and pupil ellipticity
                                    'dm1_ytilt_deg' : 0, 
                                    'dm1_ztilt_deg' : 0, 
                                    'dm2_v' : np.zeros((48,48)),
                                    'dm2_xc_act' : 23.5 - 0.1,     # for 48x48 DM, wavefront centered at actuator intersections: (0,0) : 1st actuator center
                                    'dm2_yc_act' : 23.5,               
                                    'dm2_xtilt_deg' : 9.65, 
                                    'dm2_ytilt_deg' : 0,
                                    'dm2_ztilt_deg' : 0,
                                    #'spam_x_shift_pupdiam' : 0,    # X,Y shift of wavefront at SPAM; normalized relative to pupil diameter
                                    #'spam_y_shift_pupdiam' : 0,
                                    'spam_x_shift_m' : 0,          # X,Y shift of wavefront at SPAM in meters
                                    'spam_y_shift_m' : 0,
                                    'use_pupil_mask' : 1,          # SPC only: use SPC pupil mask (0 or 1)
                                    #'mask_x_shift_pupdiam' : 0,    # X,Y shear of shaped pupil mask; normalized relative to pupil diameter
                                    #'mask_y_shift_pupdiam' : 0,          
                                    'mask_x_shift_m' : 0,          # X,Y shear of shaped pupil mask in meters
                                    'mask_y_shift_m' : 0,          
                                    'mask_rotation_deg' : 0,
                                    'use_fpm' : 1,                 # use occulter? 1 or 0
                                    #'fpm_x_offset' : 0,            # FPM x,y offset in lambda0/D
                                    #'fpm_y_offset' : 0,
                                    'fpm_x_offset_m' : 0,          # FPM x,y offset in meters
                                    'fpm_y_offset_m' : 0,
                                    'fpm_z_shift_m' : 0,           # occulter offset in meters along optical axis (+ : away from prior optics)
                                    'pinhole_diam_m' : 0,          # FPM pinhole diameter in meters
                                #    'end_at_fpm_exit_pupil' : 0,   # return field at FPM exit pupil?
                                    'use_lyot_stop' : 1,           # use Lyot stop? 1 or 0
                                    #'lyot_x_shift_pupdiam' : 0,    # X,Y shear of Lyot stop mask; normalized relative to pupil diameter
                                    #'lyot_y_shift_pupdiam' : 0,  
                                    'lyot_x_shift_m' : 0,          # X,Y shear of Lyot stop mask in meters
                                    'lyot_y_shift_m' : 0,  
                                    'lyot_rotation_deg' : 0,
                                    'use_field_stop' : 1,          # use field stop (HLC)? 1 or 0
                                    'field_stop_radius_lam0' : 9.7,  # field stop radius in lambda0/D, default value with hlc
                                    #'field_stop_x_offset' : 0,     # field stop offset in lambda0/D
                                    #'field_stop_y_offset' : 0,
                                    'field_stop_x_offset_m' : 0,   # field stop offset in meters
                                    'field_stop_y_offset_m' : 0,
                                    'use_pupil_lens' : 0,          # use pupil imaging lens? 0 or 1
                                    'use_defocus_lens' : 0,        # use defocusing lens? Options are 1, 2, 3, 4
                                    'end_at_exit_pupil' : 0,       # return exit pupil corresponding to final image plane
                                    'excam_despace_m' : 0,         # increase in spacing between final optic and detector
                                #    'final_sampling_m' : 0,        # final sampling in meters (overrides final_sampling_lam0)
                                #    'final_sampling_lam0' : 0,     # final sampling in lambda0/D
                                    'output_dim' : 201,    # dimension of output in pixels (overrides output_dim0)
                                    'image_x_offset_m' : 0,        # shift of image at detector plane in meters
                                    'image_y_offset_m' : 0}

        emccd_keywords_default = {'full_well_serial': 100000.0,         # full well for serial register; 90K is requirement, 100K is CBE
                                  'full_well_image': 60000.0,                 # image full well; 50K is requirement, 60K is CBE
                                  'dark_rate': 0.00056,                  # e-/pix/s; 1.0 is requirement, 0.00042/0.00056 is CBE for 0/5 years
                                  'cic_noise': 0.01,                    # e-/pix/frame; 0.1 is requirement, 0.01 is CBE
                                  'read_noise': 100.0,                  # e-/pix/frame; 125 is requirement, 100 is CBE
                                  'cr_rate': 0,                         # hits/cm^2/s (0 for none, 5 for L2) 
                                  'em_gain': 1000.0 ,                      # EM gain
                                  'bias': 0,
                                  'pixel_pitch': 13e-6 ,                # detector pixel size in meters
                                  'apply_smear': True ,                 # (LOWFS only) Apply fast readout smear?  
                                  'e_per_dn':1.0  ,                    # post-multiplied electrons per data unit
                                  'nbits': 14  ,                        # ADC bits
                                  'numel_gain_register': 604,           # Number of gain register elements 
                                  'use_traps': False,                    # include CTI impact of traps
                                  'date4traps': 2028.0,                  # decimal year of observation     
                                  'row_read_time': 223.5e-6,              # in seconds; needed to simulate smearing
                                  'nonlin_path': None,                  # path to file containing non-linearity map; if None, no input nonlinearity used
                                  'flat_path': None}                    # path to file containing flat field map; if None, no flat field correction used
        

        host_star_properties_default = {'spectral_type' : 'G0V',
                                        'Vmag' :  5  , 
                                        'magtype' : 'vegamag',
                                        'ref_flag' : False}


        # To make attributes 'read-only'
        for key in list(optics_keywords_default):
            optics_keywords_default['_'+key] = optics_keywords_default.pop(key)       
        vars(self).update(optics_keywords_default)

        for key in list(emccd_keywords_default):
            emccd_keywords_default['_'+key] = emccd_keywords_default.pop(key) 
        vars(self).update(emccd_keywords_default)

        for key in list(host_star_properties_default):
            host_star_properties_default['_'+key] = host_star_properties_default.pop(key) 
        vars(self).update(host_star_properties_default)

        for key in list(optics_keywords_default):
            optics_keywords_default[key[1:]] = optics_keywords_default.pop(key)    

        for key in list(emccd_keywords_default):
            emccd_keywords_default[key[1:]] = emccd_keywords_default.pop(key) 

        for key in list(host_star_properties_default):
            host_star_properties_default[key[1:]] = host_star_properties_default.pop(key)

        # Create mutable copies for internal use during initialization
        __mutable_optics_keywords = optics_keywords_default.copy()
        __mutable_emccd_keywords = emccd_keywords_default.copy()
        __mutable_host_star_properties = host_star_properties_default.copy()

        # Remaining Inputs for scene 
        self._point_source_info = None
        self._twoD_scene_hdu = None

        # Remaining inputs for Optics
        self._cgi_mode = 'excam'
        self._bandpass = '1B'
        self._diam =  236.3114
        
        self._oversampling_factor = 7
        self._return_oversample = False
        self._nd = 0

        # If Input if made based on cpgs_file, file path to the file
        self._cpgs_file = None


        # Update the default input with kwargs

        # Update dictionaries

        if 'optics_keywords' in kwargs : 
            new_optics_keywords = kwargs['optics_keywords'].copy()
            __mutable_optics_keywords.update(new_optics_keywords)
            # Put dictionary value into attributes
            for key in list(kwargs['optics_keywords']):
                new_optics_keywords['_'+key] = new_optics_keywords.pop(key)    
            vars(self).update(new_optics_keywords)
                    
            del kwargs['optics_keywords']

        if 'emccd_keywords' in kwargs : 
            new_emccd_keywords = kwargs['emccd_keywords'].copy()
            __mutable_emccd_keywords.update(kwargs['emccd_keywords'])
            # Put dictionary value into attributes
            for key in list(kwargs['emccd_keywords']):
                new_emccd_keywords['_'+key] = new_emccd_keywords.pop(key)    
            vars(self).update(new_emccd_keywords)

            del kwargs['emccd_keywords']

        if 'host_star_properties' in kwargs : 
            new_host_star_properties = kwargs['host_star_properties'].copy()
            __mutable_host_star_properties.update(kwargs['host_star_properties'])
            # Put dictionary value into attributes
            for key in list(kwargs['host_star_properties']):
                new_host_star_properties['_'+key] = new_host_star_properties.pop(key)    
            vars(self).update(new_host_star_properties)
            del kwargs['host_star_properties']

        # Update the rest of the values
        for key in list(kwargs):
            kwargs['_'+key] = kwargs.pop(key) 
        vars(self).update(kwargs)
        
        # Make sure there are no discrepancies between dictionnaries and individual values
        for key, val in kwargs.items():
            if key[1:] in __mutable_optics_keywords:
                __mutable_optics_keywords[key[1:]] = val
            elif key[1:] in __mutable_emccd_keywords:
                __mutable_emccd_keywords[key[1:]] = val
            elif key[1:] in __mutable_host_star_properties:
                __mutable_host_star_properties[key[1:]] = val

        # Now, create the immutable views of the dictionaries
        self._optics_keywords = types.MappingProxyType(__mutable_optics_keywords)
        self._emccd_keywords = types.MappingProxyType(__mutable_emccd_keywords)
        self._host_star_properties = types.MappingProxyType(__mutable_host_star_properties)

        self._initialized = True
        
    #Make all attributes read-only
    def __setattr__(self, attr, value):
        if '_initialized' not in self.__dict__: #If not initialized, 
            super().__setattr__(attr, value)
        else :
            raise AttributeError(f'Cannot set attribute {attr}')

    def __getattr__(self, attr):
        name ='_'+attr
        if name in  self.__dict__ :
            return self.__dict__[name]

def create_variation_input(old_input, **kwargs):
    """
    This function creates a new input which is identical to the old input except for the specified keywords. 
    This allows for easily creating variations of a simulation input without modifying the original object.

    Args:
        **kwargs: Keyword arguments representing the attributes to be
                    overwritten in the new Input object.

    Returns:
        corgisim.inputs.Input: A new Input object with the specified
                                variations.

    Raises:
        NameError: If an unknown keyword argument is provided that is not a
                    valid attribute of the Input class.
    """
    old_input_dict_intern = {k[1:]: v for k, v in old_input.__dict__.items() if 'Input' not in k}
    old_input_dict_intern.pop('initialized', None)
    for key, value in kwargs.items():
        if key in old_input_dict_intern.keys():
            if key in ['optics_keywords', 'emccd_keywords', 'host_star_properties']:
                for k,v in kwargs[key].items():
                    if k in old_input_dict_intern[key].keys():
                         old_input_dict_intern[k]=v
                    else:
                        raise NameError(k + ' is not an ' + key)
            else:
                old_input_dict_intern[key] = value

        else:
            raise NameError(key + ' is not an input parameter')
    new_input = Input(**old_input_dict_intern) 
    return new_input

def load_cpgs_data(filepath, output_dim=201, polaxis=0, fast_gain_mode='auto', gain_CIC_Q = 'roman', return_input=False):
    """Creates a scene and optics based on the content of a CPGS file.

    This function parses the CPGS file to extract simulation parameters for
    target and, if present, reference stars, along with visit-specific details.
    output_dim: dimension of the simulation output in pixels (before being placed on the detector)

    Args:
        filepath (str): Path to the input CPGS XML file.
        return_input (bool, optional): If True, an :py:class:`Input` object populated with CPGS data
            will be returned instead of the scene, optics, and detector objects.
            Defaults to False.
        output_dim
        polaxis
        fast_gain_mode
        gain_CIC_Q
    Returns:
        tuple or corgisim.inputs.Input:
            If "return_input" is False (default):
                A tuple containing:
                    - "scene_target" (:py:class:`corgisim.scene.Scene`): The scene object for the target star.
                    - "scene_reference" (:py:class:`corgisim.scene.Scene`, optional): The scene object for the reference star, if present.
                    - "optics" (:py:class:`corgisim.instrument.CorgiOptics`): The optics object configured from the CPGS file.
                    - "detector_target" (:py:class:`corgisim.instrument.CorgiDetector`): The detector object for target observations.
                    - "detector_reference" (:py:class:`corgisim.instrument.CorgiDetector`, optional): The detector object for reference observations, if present.
                    - "visit_list" (list): A list of dictionaries, where each dictionary describes a single observation visit.
            If "return_input" is True:
                - "input" (:py:class:`corgisim.inputs.Input`): An Input object containing all parsed simulation parameters.

    Raises:
        - FileNotFoundError: If the specified `filepath` does not exist.
        - xml.etree.ElementTree.ParseError: If the file at `filepath` is not a valid XML file.
        - Exception: For unsupported target IDs or other parsing issues within the CPGS structure.
        - NotImplementedError: If a specific configuration (e.g., polarization, filter, coronagraph mask) from the CPGS file is not yet implemented in the simulation.
    """
    # Parse the file 
    try: 
        tree = ET.parse(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(f"{filepath} does not exists.")
    except ParseError: 
        raise TypeError(f"{filepath} is not an xml file.") 


    root = tree.getroot()
    cpgs_input = root.find('cpgs_input')

    # # Create a host star and scene for each target
    target_v_mag = float(cpgs_input.find('target_v_mag').text)
    target_sptype =  cpgs_input.find('target_spec_type').text + cpgs_input.find('target_sub_type').text[:1] 
    target_name = cpgs_input.find('target_name').text
    host_star_properties_target = {'Vmag': target_v_mag, 'spectral_type': target_sptype, 'magtype':"vegamag", 'ref_flag': False, 'target_name': target_name}
    scene_target = scene.Scene(host_star_properties_target)
    reference_star_present = (cpgs_input.find('reference_name') != None)

    if reference_star_present:
        reference_v_mag = float(cpgs_input.find('reference_v_mag').text)
        reference_sptype =  cpgs_input.find('reference_spec_type').text + cpgs_input.find('reference_sub_type').text[:1] 
        reference_name = cpgs_input.find('reference_name').text
        host_star_properties_reference = {'Vmag': reference_v_mag, 'spectral_type': reference_sptype, 'magtype':"vegamag", 'ref_flag': True, 'target_name': reference_name}
        scene_reference = scene.Scene(host_star_properties_reference)

    if (cpgs_input.find('target_autogain').text == '0'):
        photon_counting = (cpgs_input.find('target_pcounting').text=='1')
        em_gain = float(cpgs_input.find('target_gain').text)
        detector_target = instrument.CorgiDetector(emccd_keywords={'em_gain':em_gain, 'fast_gain_mode': fast_gain_mode, 'gain_CIC_Q': gain_CIC_Q}, photon_counting=photon_counting) 
    elif (cpgs_input.find('target_autogain').text == '1'):
        # Placeholder detector; replaced by the EETC detector after the visit loop
        detector_target = instrument.CorgiDetector(emccd_keywords={'em_gain':1000, 'fast_gain_mode': fast_gain_mode, 'gain_CIC_Q': gain_CIC_Q}, photon_counting=True)
    if reference_star_present :
        if (cpgs_input.find('reference_autogain').text == '0'):
            photon_counting = (cpgs_input.find('reference_pcounting').text=='1')
            em_gain = float(cpgs_input.find('reference_gain').text)   
            detector_reference = instrument.CorgiDetector(emccd_keywords={'em_gain':em_gain, 'fast_gain_mode': fast_gain_mode, 'gain_CIC_Q': gain_CIC_Q}, photon_counting=photon_counting) 
        elif (cpgs_input.find('reference_autogain').text == '1'):
            # Placeholder detector; replaced by the EETC detector after the visit loop
            detector_reference = instrument.CorgiDetector(emccd_keywords={'em_gain':1000, 'fast_gain_mode': fast_gain_mode, 'gain_CIC_Q': gain_CIC_Q}, photon_counting=True)

    #Color filter
    bandpass = cpgs_input.find('howfsc_cfam_pos').text
    if bandpass == 'NONE':
        bandpass = cpgs_input.find('filter').text + 'F'

    coronograph_mask = cpgs_input.find('coronagraph_mask').text
    required_contrast = cpgs_input.find('initial_target_planet_star_flux_ratio').text

    # CGI mode, cor_type and dm 
    is_spectroscopy = (cpgs_input.find('is_spectroscopy').text == '1')
    if is_spectroscopy :
        cgi_mode = 'spec'
        cor_type = 'spc-spec_band' +bandpass[0]
        cases = [1E-7,1E-8,1E-9,3E-8,5E-9]
        contrast = str(min(cases, key=lambda x: abs(x - float(required_contrast))))
        # The operation inserts a 0 we need to get rid of
        rootname = 'spc_spec_band'+bandpass[0]+'_ni_' + contrast[:-2] + contrast[-1]

        # Untested but available
        if cpgs_input.find('howfsc_spam_pos').text == 'SPECROT' :
            cor_type = cor_type + '_rotated'
            cases = [1E-7,1E-8,3E-8,5E-9]
            if bandpass[0] =="2":
                cases.append(2E-9)
            if bandpass[0] =="3":
                cases.append(1E-9)
            contrast = str(min(cases, key=lambda x: abs(x - float(required_contrast))))
            rootname = 'spc_spec_rot_band'+ bandpass[0] +'_ni_' + contrast[:-2] + contrast[-1]

        slit = cpgs_input.find('fsam_pos_spec').text
        slit_x_offset_mas_orientation_a = float(cpgs_input.find('fsam_dx_pix_a').text)*MAS_PIX
        slit_y_offset_mas_orientation_a = float(cpgs_input.find('fsam_dy_pix_a').text)*MAS_PIX
        slit_x_offset_mas_orientation_b = float(cpgs_input.find('fsam_dx_pix_b').text)*MAS_PIX
        slit_y_offset_mas_orientation_b = float(cpgs_input.find('fsam_dy_pix_b').text)*MAS_PIX

    else:
        cgi_mode = 'excam'
        if coronograph_mask == '1':
            cor_type = 'hlc_band'+ bandpass[0]
            cases = [1E-7,1E-8,3E-8,5E-9,8E-9]
            contrast = str(min(cases, key=lambda x: abs(x - float(required_contrast))))
            # The operation inserts a 0 we need to get rid of
            rootname = 'hlc_nfov_band1_ni_' + contrast[:-2] + contrast[-1]

        elif coronograph_mask == '2':
            cor_type = 'spc-wide_band'+ bandpass[0]
            cases = [1E-7,1E-8,3E-8]
            if bandpass[0] =="1":
                cases.append(6E-9)
            if bandpass[0] =="4":
                cases.append(4E-9)                
            contrast = str(min(cases, key=lambda x: abs(x - float(required_contrast))))
            # The operation inserts a 0 we need to get rid of
            rootname = 'spc_wfov_band'+ bandpass[0] +'_ni_' + contrast[:-2] + contrast[-1]

    dm1 = proper.prop_fits_read( roman_preflight_proper.lib_dir + '/examples/dm_solutions/'+rootname+'_dm1_v.fits' )
    dm2 = proper.prop_fits_read( roman_preflight_proper.lib_dir + '/examples/dm_solutions/'+rootname+'_dm2_v.fits' )

    # Satellite spots    
    obtain_satspots = (cpgs_input.find('obtain_satspot_image_every_visit').text == '1')
    satellite_dict_target = None
    satellite_dict_reference = None
    if obtain_satspots:
        satellite_spot_conf = int(cpgs_input.find('satellite_spots_pair_id').text)
        # Spot geometry requested by the CPGS, e.g. "(sep1=13, angle1=0, fr1=1E-6, filt1=1F) (sep2=13, angle2=90, ...)":
        # separation (lambda/D), angle (deg) and contrast of each spot pair. None when absent
        # (the pair-ID table in observation.py is then used).
        satellite_spots_geometry = None
        command_info = cpgs_input.find('satellite_spots_command_info')
        if command_info is not None and command_info.text:
            number = r'([0-9.eE+-]+)'
            pairs = re.findall(rf'sep\d+\s*=\s*{number}\s*,\s*angle\d+\s*=\s*{number}\s*,\s*fr\d+\s*=\s*{number}', command_info.text)
            if pairs:
                satellite_spots_geometry = {'sep_lamD': [float(p[0]) for p in pairs],
                                            'angle_deg': [float(p[1]) for p in pairs],
                                            'contrast': [float(p[2]) for p in pairs]}
        satellite_spots_gain_targ =  float(cpgs_input.find('satellite_spots_gain_targ').text)
        satellite_spots_frame_time_targ =  float(cpgs_input.find('satellite_spots_exptime_targ').text)
        satellite_spots_nframes_targ =  int(cpgs_input.find('satellite_spots_nframes_targ').text)
        satellite_dict_target = {'satellite_spot_conf':satellite_spot_conf,
                    'satellite_spots_gain':satellite_spots_gain_targ,
                    'satellite_spots_frame_time':satellite_spots_frame_time_targ,
                    'satellite_spots_number_of_frames':satellite_spots_nframes_targ,
                    'satellite_spots_geometry':satellite_spots_geometry}
        if reference_star_present: 
            satellite_spots_gain_ref =  float(cpgs_input.find('satellite_spots_gain').text)
            satellite_spots_frame_time_ref =  float(cpgs_input.find('satellite_spots_exptime').text)
            satellite_spots_nframe_ref =  int(cpgs_input.find('satellite_spots_nframes').text)
            satellite_dict_reference = {'satellite_spot_conf':satellite_spot_conf,
                                  'satellite_spots_gain':satellite_spots_gain_ref,
                                  'satellite_spots_frame_time':satellite_spots_frame_time_ref,
                                  'satellite_spots_number_of_frames':satellite_spots_nframe_ref,
                                  'satellite_spots_geometry':satellite_spots_geometry}
    else:
        satellite_dict = None    
    # Create visits
    visits = root.find('visit_list')
    visit_list = []

    for visit in visits.iter('cgi_visit'):
        visit_type = visit.find('cgi_visit_type').text
        if (visit_type in ['CGIVST_TDD_OBS','CGIVST_TDD_POL_OBS','CGIVST_TDD_OBS_HOWFSC', 'CGIVST_TDD_SETUP_HOWFSC' ]) :
            if reference_star_present :
                isReference = (visit.find('fixed_target').find('reference_target').text == 'Y')
            else:
                isReference = False
            excam = visit.find('cgi_excam')
            # Some CPGS files (e.g. RefSnap) give no position_angle for science visits: use 0
            position_angle = visit.find('position_angle')
            roll_angle = float(position_angle.text) if position_angle is not None and position_angle.text else 0.0

            visit_num = visit.attrib['number']
            for i in range(0,3-len(visit_num)):
                visit_num = '0'+visit_num
            # Polarimetry
            if (visit_type == 'CGIVST_TDD_POL_OBS'):
                prism = visit.find('cgi_mechanisms').find('dpampos').text

            elif is_spectroscopy:
                prism = visit.find('cgi_mechanisms').find('dpampos_spec').text
 
            else:
                prism = 'None'
            autogain = (excam.find('auto_gain').text == 'Y')
            if autogain:
                # EETC chooses EM gain, frame time, number of frames and photon counting for the fixed total
                # exposure time (exposure_duration, in seconds). It needs the simulated scene (see
                # observation.autogain_scales), so it is run later, in generate_observation_scenario_from_cpgs.
                number_of_frames = None
                exp_time = None
                exposure_duration = float(excam.find('exposure_duration').text)
            else:
                number_of_frames = int(excam.find('number_of_frames').text)
                exp_time =  float(excam.find('frame_time').text)
                exposure_duration = None

            visit_dict = {'number_of_frames': number_of_frames,
            'exp_time': exp_time,
            'autogain': autogain,
            'exposure_duration': exposure_duration,
            'roll_angle':roll_angle,
            'visit_num':visit_num,
            'isReference':isReference,
            'vistype': visit_type,
            'prism': prism}


            visit_list.append(visit_dict)

              

    if is_spectroscopy: 
        optics_keywords ={'cor_type':cor_type, 'polaxis':polaxis, 'output_dim':output_dim, 'slit':slit, 'slit_x_offset_mas':slit_x_offset_mas_orientation_a, 'slit_y_offset_mas':slit_y_offset_mas_orientation_a, 'prism':prism, 'use_dm1':1, 'dm1_v':dm1, 'use_dm2':1, 'dm2_v':dm2,}
    else:
        optics_keywords ={'cor_type':cor_type, 'polaxis':polaxis, 'output_dim':output_dim, 'prism':prism, 'use_dm1':1, 'dm1_v':dm1, 'use_dm2':1, 'dm2_v':dm2,}
      
    optics = instrument.CorgiOptics(cgi_mode, bandpass, optics_keywords=optics_keywords, if_quiet=True)
    if return_input == True :
        input = Input(cgi_mode=cgi_mode, bandpass=bandpass, optics_keywords=optics_keywords,host_star_properties=host_star_properties_target, cpgs_file = filepath) 
        return input
    else:
        if reference_star_present :
            return scene_target, scene_reference, optics, detector_target, detector_reference, visit_list, satellite_dict_target, satellite_dict_reference
        else:
            return scene_target, optics, detector_target, visit_list, satellite_dict_target



