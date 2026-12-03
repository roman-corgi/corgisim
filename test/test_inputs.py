from corgisim import scene, instrument, inputs
import pytest
import os
from astropy.io import fits

def test_cpgs_loading():
    script_dir = os.path.dirname(__file__) 
    # script_dir = os.getcwd()

    # Test error handling 
    filepath = 'wrong/file/path'
    with pytest.raises(FileNotFoundError) as excinfo:  
        scene_target, scene_reference, optics, detector_target, detector_reference, visit_list, satellite_dict_target, satellite_dict_reference = inputs.load_cpgs_data(filepath)  
    assert str(excinfo.value) == filepath +" does not exists." 
    
    filepath = 'test/test_data/cpgs_incorrect_type.txt'
    abs_path =  os.path.join(script_dir, '..', filepath)

    with pytest.raises(TypeError) as excinfo:  
        scene_target, scene_reference, optics, detector_target, detector_reference, visit_list, satellite_dict_target, satellite_dict_reference = inputs.load_cpgs_data(abs_path)  
    assert str(excinfo.value) == abs_path +" is not an xml file." 

    # Autogain: the detector here is a placeholder; observation.generate_observation_scenario_from_cpgs
    # replaces it with the EETC settings (see test_cpgs_autogain_visits_target)
    filepath = 'test/test_data/cpgs_autogain.xml'
    abs_path =  os.path.join(script_dir, '..', filepath)

    scene_target, optics, detector_target, visit_list, satellite_dict_target = inputs.load_cpgs_data(abs_path)
    assert isinstance(detector_target, instrument.CorgiDetector)

    
    # Test object creation 
    filepath = 'test/test_data/cpgs_ref_pol_satspots.xml'
    abs_path =  os.path.join(script_dir, '..', filepath)

    scene_target, scene_reference, optics, detector_target, detector_reference, visit_list, satellite_dict_target, satellite_dict_reference = inputs.load_cpgs_data(abs_path, output_dim=51, fast_gain_mode = True, gain_CIC_Q=0.0)
    assert isinstance(scene_target, scene.Scene)
    assert isinstance(scene_reference, scene.Scene)
    assert isinstance(detector_target, instrument.CorgiDetector)
    assert isinstance(detector_reference, instrument.CorgiDetector)
    assert isinstance(optics, instrument.CorgiOptics)
    assert isinstance(visit_list, list)
    assert isinstance(satellite_dict_reference, dict)
    assert isinstance(satellite_dict_target, dict)

    assert len(visit_list) > 0
    assert detector_target.photon_counting == True
    assert detector_reference.photon_counting == False

    assert satellite_dict_target['satellite_spot_conf'] ==  0 
    assert satellite_dict_target['satellite_spots_gain'] == 500.0
    assert satellite_dict_target['satellite_spots_frame_time']== 5.0
    assert satellite_dict_target['satellite_spots_number_of_frames']== 4
    assert satellite_dict_reference['satellite_spot_conf'] ==  0 
    assert satellite_dict_reference['satellite_spots_gain'] == 200.0
    assert satellite_dict_reference['satellite_spots_frame_time']== 0.5
    assert satellite_dict_reference['satellite_spots_number_of_frames']== 1
    
    sim_scene_target  = optics.get_host_star_psf(scene_target)
    sim_scene_reference  = optics.get_host_star_psf(scene_reference)

    assert isinstance(sim_scene_target.host_star_image, fits.hdu.image.PrimaryHDU)
    assert isinstance(sim_scene_reference.host_star_image, fits.hdu.image.PrimaryHDU)

    exp_time_target = visit_list[1]['exp_time']
    exp_time_reference = visit_list[0]['exp_time']

    sim_image_target = detector_target.generate_detector_image(sim_scene_target,exp_time_target)
    sim_image_reference = detector_reference.generate_detector_image(sim_scene_reference,exp_time_reference)

    assert isinstance(sim_image_target.image_on_detector, fits.hdu.image.PrimaryHDU)
    assert isinstance(sim_image_reference.image_on_detector, fits.hdu.image.PrimaryHDU)
    # Test correctness of information ?


def test_input():
    #test creation
    #For brevity's sake, not all values are tested
    
    input1 = inputs.Input()
    assert isinstance(input1, inputs.Input)
    assert input1.cgi_mode == 'excam'
    assert input1.cor_type == 'hlc'
    assert input1.em_gain == 1000.0
    assert input1.spectral_type == 'G0V'
    assert input1.polaxis == 0

    #Arguments override default
    optics_keywords ={'cor_type':'hlc_band1', 'polaxis':10 }
    emccd_keywords = {'em_gain': 100.0}
    host_star_properties = {'spectral_type':'G1V'}
    
    input2 = inputs.Input(optics_keywords=optics_keywords, emccd_keywords=emccd_keywords, host_star_properties=host_star_properties, cgi_mode = 'excam_efield')
    assert input2.cor_type == 'hlc_band1'
    assert input2.cgi_mode == 'excam_efield'
    assert input2.polaxis == 10
    assert input2.em_gain == 100.0
    assert input2.spectral_type == 'G1V'

    #test dictionnary and individual values are coherents
    assert input2.optics_keywords['cor_type'] == 'hlc_band1'
    assert input2.optics_keywords['polaxis'] == 10
    assert input2.emccd_keywords['em_gain'] == 100.0
    assert input2.host_star_properties['spectral_type'] == 'G1V'

    #Test individual arguments override dictionnary arguments in case of contradiction
    input3 = inputs.Input(optics_keywords=optics_keywords, emccd_keywords=emccd_keywords, host_star_properties=host_star_properties, cor_type='hlc_band4', em_gain =10.0 , spectral_type='A0V')

    assert input3.cor_type == 'hlc_band4'
    assert input3.cgi_mode == 'excam'
    assert input3.polaxis == 10
    assert input3.em_gain == 10.0
    assert input3.spectral_type == 'A0V'

    #test dictionnary and individual values are coherents
    assert input3.optics_keywords['cor_type'] == 'hlc_band4'
    assert input3.optics_keywords['polaxis'] == 10
    assert input3.emccd_keywords['em_gain'] == 10.0
    assert input3.host_star_properties['spectral_type'] == 'A0V'
    
    #test read_only
    with pytest.raises(AttributeError) as excinfo: 
        input3.cor_type = 'hlc'
    assert str(excinfo.value) == "Cannot set attribute cor_type" 
    with pytest.raises(AttributeError) as excinfo: 
        input3._cor_type = 'hlc'
    assert str(excinfo.value) == "Cannot set attribute _cor_type" 
    assert input3.cor_type == 'hlc_band4'

    # Test create variation from default
    input4 = inputs.create_variation_input(input1, cor_type='hlc_band4',cgi_mode= 'spec', emccd_keywords=emccd_keywords)
    # Check that the two inputs are identical except for the specified keywords
    assert input4.cor_type == 'hlc_band4'
    assert input4.optics_keywords['cor_type'] == 'hlc_band4'

    assert input4.cgi_mode == 'spec'
    assert input4.em_gain == 100.0
    assert input4.emccd_keywords['em_gain'] == 100.0

    for key, val in input4.__dict__.items():
        if key[1:] in ['cor_type', 'cgi_mode', 'em_gain']:
            pass
        #Comparing arrays
        elif type(val).__module__ == 'numpy':
            assert (input1.__dict__[key] == val).all()

        elif key[1:] in ['optics_keywords', 'emccd_keywords']:
            for keyword, value in input4.__dict__[key].items():
                if keyword[1:] in ['cor_type', 'em_gain'] or keyword in ['cor_type', 'em_gain']:
                    pass
                #Comparing arrays
                elif type(value).__module__ == 'numpy':
                    assert (input1.__dict__[key][keyword] == value).all()
                else:
                    assert input1.__dict__[key][keyword] ==  input4.__dict__[key][keyword]

        else:
            assert input1.__dict__[key] == val


    # Test error handling
    wrong_keyword = 'wrong'
    with pytest.raises(NameError) as excinfo:  
       input5 = inputs.create_variation_input(input1, cor_type='hlc_band4', cgi_mode= 'spec', wrong_keyword = 'wrong', emccd_keywords=emccd_keywords)
    assert str(excinfo.value) =='wrong_keyword is not an input parameter' 

    emccd_keywords = {'wrong_emccd_keyword': 100.0}
    with pytest.raises(NameError) as excinfo:  
       input5 = inputs.create_variation_input(input1, cor_type='hlc_band4', cgi_mode= 'spec', emccd_keywords=emccd_keywords)
    assert str(excinfo.value) =='wrong_emccd_keyword is not an emccd_keywords' 


def test_input_from_cpgs():
    script_dir = os.getcwd()
    filepath = 'test/test_data/cpgs_without_polarization.xml'
    abs_path =  os.path.join(script_dir, filepath)

    input = inputs.load_cpgs_data(abs_path, return_input=True)
    # Test create variation from cpgs
    emccd_keywords = {'em_gain': 100.0}
    input2 = inputs.create_variation_input(input, bandpass = '4', cor_type='spec_band4',cgi_mode= 'spec', emccd_keywords=emccd_keywords)
    assert input2.cor_type == 'spec_band4'
    assert input2.optics_keywords['cor_type'] == 'spec_band4'
    assert input2.cgi_mode == 'spec'
    assert input2.em_gain == 100.0
    assert input2.emccd_keywords['em_gain'] == 100.0

    # Test that the correct file is used
    assert input.cpgs_file == abs_path

    scene_target, scene_reference, optics, detector_target, detector_reference, visit_list, satellite_dict_target, satellite_dict_reference = inputs.load_cpgs_data(abs_path)

    scene_input = scene.Scene(input.host_star_properties)
    optics_input =  instrument.CorgiOptics(input.cgi_mode, input.bandpass, optics_keywords=input.optics_keywords, if_quiet=True)
    detector_input = instrument.CorgiDetector( input.emccd_keywords)

    # Check that the two methods return the same objects       
    for key, val in optics.__dict__.items():
        # No equality operator for synphot objects 
        if type(val).__module__ == 'synphot.spectrum':
            pass
        #Comparing arrays
        elif type(val).__module__ == 'numpy':
            assert (optics_input.__dict__[key] == val).all()
        else:
            # For dictionnaries, we only check that the key that are presents have the same values 
            if key in ['optics_keywords', 'emccd_keywords', 'host_star_properties']:
                for keyword in (optics.__dict__['optics_keywords'].keys() & optics_input.__dict__['optics_keywords'].keys()):
                    #DM solutions are arrays
                    if type(optics.__dict__[key][keyword]).__module__ == 'numpy':
                        assert (optics.__dict__[key][keyword] == optics_input.__dict__[key][keyword]).all()                                   
                    else:
                        assert optics.__dict__[key][keyword] == optics_input.__dict__[key][keyword]                                   
            else:
                assert optics_input.__dict__[key] == val


    for key, val in scene_target.__dict__.items():
        # No equality operator for synphot objects 
        if type(val).__module__ == 'synphot.spectrum':
            pass
        #Comparing arrays
        elif type(val).__module__ == 'numpy':
            assert (scene_input.__dict__[key] == val).all()
        else:
            # For dictionnaries, we only check that the key that are presents have the same values 
            if key in ['optics_keywords', 'emccd_keywords', 'host_star_properties']:
                for keyword in (scene_target.__dict__['optics_keywords'].keys() & scene_input.__dict__['optics_keywords'].keys()):
                    assert scene_target.__dict__[key][keyword] == scene_input.__dict__[key][keyword]

            else:
                assert scene_input.__dict__[key] == val
 

if __name__ == '__main__':
    test_cpgs_loading()
    test_input()
    test_input_from_cpgs()


def _autogain_cpgs_variant(tmp_path):
    """Copy of cpgs_ref_wfov_satspots.xml with target and reference autogain turned on and a
    satellite_spots_command_info entry, as in a real autogain CPGS."""
    script_dir = os.path.dirname(__file__)
    with open(os.path.join(script_dir, 'test_data', 'cpgs_ref_wfov_satspots.xml')) as f:
        text = f.read()
    text = text.replace('<target_autogain>0</target_autogain>', '<target_autogain>1</target_autogain>')
    text = text.replace('<reference_autogain>0</reference_autogain>', '<reference_autogain>1</reference_autogain>')
    text = text.replace('<auto_gain>N</auto_gain>', '<auto_gain>Y</auto_gain>')
    text = text.replace('<satellite_spots_pair_id>1</satellite_spots_pair_id>\n      <satellite_spots_redefine>',
                        '<satellite_spots_pair_id>1</satellite_spots_pair_id>\n      <satellite_spots_command_info>(sep1=13, angle1=0, fr1=1E-6, filt1=1F) (sep2=13, angle2=90, fr2=1E-6, filt2=1F)</satellite_spots_command_info>\n      <satellite_spots_redefine>')
    assert 'satellite_spots_command_info' in text and '<reference_autogain>1</reference_autogain>' in text
    path = tmp_path / 'cpgs_autogain_ref.xml'
    path.write_text(text)
    return str(path)


def _assert_autogain_visits_deferred(visit_list, durations):
    # EETC needs the simulated scene (observation.autogain_scales), so load_cpgs_data only flags
    # autogain visits and keeps their fixed total time; frame time and frame count are filled in later
    assert len(visit_list) == len(durations)
    for visit, duration in zip(visit_list, durations):
        assert visit['autogain'] is True
        assert visit['exposure_duration'] == duration
        assert visit['exp_time'] is None and visit['number_of_frames'] is None


def test_cpgs_autogain_visits_target():
    import xml.etree.ElementTree as ET
    script_dir = os.path.dirname(__file__)
    abs_path = os.path.join(script_dir, '..', 'test/test_data/cpgs_autogain.xml')
    durations = [float(e.text) for e in ET.parse(abs_path).getroot().iter('exposure_duration')]

    scene_target, optics, detector_target, visit_list, satellite_dict_target = inputs.load_cpgs_data(abs_path)
    _assert_autogain_visits_deferred(visit_list, durations)
    # No command info in this CPGS: sat-spot geometry falls back to the pair-ID table
    assert satellite_dict_target['satellite_spots_geometry'] is None


def test_cpgs_autogain_visits_reference(tmp_path):
    import xml.etree.ElementTree as ET
    abs_path = _autogain_cpgs_variant(tmp_path)
    durations = [float(e.text) for e in ET.parse(abs_path).getroot().iter('exposure_duration')]

    scene_target, scene_reference, optics, detector_target, detector_reference, visit_list, satellite_dict_target, satellite_dict_reference = inputs.load_cpgs_data(abs_path, output_dim=51)
    assert isinstance(detector_reference, instrument.CorgiDetector)
    _assert_autogain_visits_deferred(visit_list, durations)

    # Sat-spot exposure settings still come from the CPGS; geometry from the command info
    expected = {'sep_lamD': [13.0, 13.0], 'angle_deg': [0.0, 90.0], 'contrast': [1e-6, 1e-6]}
    assert satellite_dict_target['satellite_spots_geometry'] == expected
    assert satellite_dict_reference['satellite_spots_geometry'] == expected


def test_eetc_sequence_and_spectral_type():
    from eetc.cgi_eetc import CGIEETC
    cgi_eetc = CGIEETC(mag=5.0, phot='v', spt='G0V', pointer_path=inputs.EETC_POINTER_PATH)
    assert inputs._eetc_sequence_name(cgi_eetc, 'spc-wide_band1', '1F') == 'WFOV_WFOV_1F_FLATDMS'
    for cor_type, bandpass in [('hlc_band1', '1F'), ('spc-wide_band4', '4F'), ('spc-spec_band3', '3F')]:
        seq = cgi_eetc.sequences[inputs._eetc_sequence_name(cgi_eetc, cor_type, bandpass)]
        assert seq['cfam'] == bandpass and seq['fsam'] == 'open' and 'flattened' in seq['dms']
    with pytest.raises(ValueError):
        inputs._eetc_sequence_name(cgi_eetc, 'spc-wide_band1', '2F')

    assert inputs._eetc_spectral_type('K2') == 'K2V'
    assert inputs._eetc_spectral_type('K2V') == 'K2V'
    assert inputs._eetc_spectral_type('B9IV') == 'B9IV'
    # Not in the grid: nearest subtype of the same class (G1 -> G0V, ties go to the earlier subtype)
    with pytest.warns(UserWarning):
        assert inputs._eetc_spectral_type('G1') == 'G0V'
    with pytest.warns(UserWarning):
        assert inputs._eetc_spectral_type('K5') == 'K4V'


def test_eetc_photon_counting_switch(monkeypatch):
    """Photon counting is only tried above EETC_PC_GAIN_THRESHOLD, and kept only if its SNR is higher."""
    class FakeEETC:
        sequences = {'SEQ': {'mode': 'excam_imaging', 'spam_lsam': 'wfov_spam_wfov_lsam', 'cfam': '1F', 'fpam': 'open_12',
                             'fsam': 'open', 'dpam': 'imaging_lens', 'dms': 'spc_wide_flattened'}}
        flux_grid_spts = ['G0V']
        analog = None
        pc = None
        def __init__(self, **kwargs):
            pass
        def calc_const_int_time(self, *args, **kwargs):
            return FakeEETC.analog
        def calc_pc_const_int_time(self, *args, **kwargs):
            return FakeEETC.pc

    monkeypatch.setattr(inputs, 'CGIEETC', FakeEETC)
    args = (5.0, 'G0', 'spc-wide_band1', '1F', 100.0, 1e-8, 3e-8)

    # Low analog gain: photon counting not tried
    FakeEETC.analog, FakeEETC.pc = (10, 10.0, 500.0, 5.0, 100.0), (50, 2.0, 5000.0, 50.0, 100.0)
    assert inputs.eetc_autogain(*args)['photon_counting'] is False

    # High analog gain, better photon-counting SNR: photon counting kept
    FakeEETC.analog = (10, 10.0, 3000.0, 5.0, 100.0)
    result = inputs.eetc_autogain(*args)
    assert result['photon_counting'] is True and result['em_gain'] == 5000.0 and result['number_of_frames'] == 50

    # High analog gain, worse photon-counting SNR: analog kept
    FakeEETC.pc = (50, 2.0, 5000.0, 1.0, 100.0)
    assert inputs.eetc_autogain(*args)['photon_counting'] is False
