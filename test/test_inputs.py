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

    # Test autogain default values
    # # TO DO: give automatic gain through eetc
    filepath = 'test/test_data/cpgs_autogain.xml'
    abs_path =  os.path.join(script_dir, '..', filepath)

    scene_target, optics, detector_target, visit_list, satellite_dict_target = inputs.load_cpgs_data(abs_path)  
    assert detector_target.emccd_keywords['em_gain'] == 1000

    # Test autogain with  reference
    filepath = 'test/test_data/cpgs_autogain_with_reference.xml'
    abs_path =  os.path.join(script_dir, '..', filepath)

    scene_target, scene_reference, optics, detector_target, detector_reference, visit_list, satellite_dict_target, satellite_dict_reference = inputs.load_cpgs_data(abs_path)  
    assert detector_reference.emccd_keywords['em_gain'] == 1000
    for visit in visit_list :
        if visit['isReference']: 
            assert visit['exp_time'] == 38
        else: 
            assert visit['exp_time'] == 290.2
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
