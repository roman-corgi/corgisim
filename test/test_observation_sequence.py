from corgisim import scene, instrument, inputs, observation
from corgisim.scene import SimulatedImage
from astropy.io import fits
import proper
import roman_preflight_proper
import pytest
import numpy as np
import os
from pyklip.fakes import gaussfit2d

def test_generate_observation_sequence():

    Vmag = 8
    sptype = 'G0V'
    cgi_mode = 'excam'
    bandpass_corgisim = '1F'
    cor_type = 'hlc_band1'
    cases = ['3e-8']       
    rootname = 'hlc_nfov_band1_ni_' + cases[0]
    host_star_properties = {'Vmag': Vmag, 'spectral_type': sptype, 'magtype': 'vegamag'}
    dm1 = proper.prop_fits_read( roman_preflight_proper.lib_dir + '/examples/dm_solutions/'+rootname+'_dm1_v.fits' )
    dm2 = proper.prop_fits_read( roman_preflight_proper.lib_dir + '/examples/dm_solutions/'+rootname+'_dm2_v.fits' )

    optics_keywords ={'cor_type':cor_type, 'use_errors':2, 'polaxis':10, 'output_dim':201,\
                    'use_dm1':1, 'dm1_v':dm1, 'use_dm2':1, 'dm2_v':dm2,'use_fpm':1, 'use_lyot_stop':1,  'use_field_stop':1 }
    gain =1000
    emccd_keywords ={'em_gain':gain, }

    base_scene = scene.Scene(host_star_properties)
    optics =  instrument.CorgiOptics(cgi_mode, bandpass_corgisim, optics_keywords=optics_keywords, if_quiet=True)
    detector = instrument.CorgiDetector( emccd_keywords, photon_counting=True)
    
    exp_time = 20
    n_frames = 1
    
    # Test a single frame
    with pytest.warns(UserWarning): 
        simulatedImage_list = observation.generate_observation_sequence(base_scene, optics, detector, exp_time, n_frames)
    
    assert isinstance(simulatedImage_list, list)
    assert len(simulatedImage_list) == n_frames
    assert isinstance(simulatedImage_list[n_frames-1], SimulatedImage)
    assert isinstance(simulatedImage_list[n_frames-1].image_on_detector, fits.hdu.image.PrimaryHDU)

    # Test a single full frame 
    simulatedImage_list_fullframe = observation.generate_observation_sequence(base_scene, optics, detector, exp_time, n_frames,full_frame=True, loc_x=300, loc_y=300)

    assert isinstance(simulatedImage_list_fullframe, list)
    assert len(simulatedImage_list_fullframe) == n_frames
    assert isinstance(simulatedImage_list_fullframe[n_frames-1], SimulatedImage)
    assert isinstance(simulatedImage_list_fullframe[n_frames-1].image_on_detector, fits.hdu.hdulist.HDUList)

    assert len(simulatedImage_list_fullframe[n_frames-1].image_on_detector) == 2 # Primary and Image HDU
    assert isinstance(simulatedImage_list_fullframe[n_frames-1].image_on_detector[1].data, np.ndarray)

    assert simulatedImage_list_fullframe[n_frames-1].image_on_detector[1].header['EXPTIME'] == exp_time
    assert simulatedImage_list_fullframe[n_frames-1].image_on_detector[1].header['EMGAIN_C'] == gain

    assert simulatedImage_list_fullframe[n_frames-1].image_on_detector[0].header['PHTCNT'] == detector.photon_counting
    assert simulatedImage_list_fullframe[n_frames-1].image_on_detector[0].header['OPGAIN'] == gain
    assert simulatedImage_list_fullframe[n_frames-1].image_on_detector[0].header['FRAMET'] == exp_time

    # Test satellite spots generation 
    satellite_spots_frame_time = 10
    satellite_spots_number_of_frames = 3
    satellite_spots_gain = 500
    detector_satspots = instrument.CorgiDetector( {'em_gain':satellite_spots_gain})

    satspot_keywords = {'num_pairs':2, 'sep_lamD': 7, 'angle_deg': [0,90], 'contrast': 1e-5}

    simulatedImage_list_fullframe = observation.generate_observation_sequence(base_scene, optics, detector, exp_time, n_frames,
                                                                              satspots_are_present = True, satspots_detector = detector_satspots, satspots_exptime = satellite_spots_frame_time, satspots_number_of_frames = satellite_spots_number_of_frames, satspot_keywords = satspot_keywords,
                                                                              full_frame= True,loc_x=300, loc_y=300 )


    assert isinstance(simulatedImage_list_fullframe, list)
    assert len(simulatedImage_list_fullframe) == n_frames + 3*satellite_spots_number_of_frames
    assert isinstance(simulatedImage_list_fullframe[n_frames-1], SimulatedImage)
    assert isinstance(simulatedImage_list_fullframe[n_frames-1].image_on_detector, fits.hdu.hdulist.HDUList)

    assert len(simulatedImage_list_fullframe[n_frames-1].image_on_detector) == 2 # Primary and Image HDU
    assert isinstance(simulatedImage_list_fullframe[n_frames-1].image_on_detector[1].data, np.ndarray)
    
    wavelength = 0.575e-6 # meter, assuming band 1
    image_star = simulatedImage_list_fullframe[0].host_star_image.data
    lam_D = np.degrees(wavelength/2.3)*3600*1000 # in mas
    fov_shape = image_star.shape
    xcen = (fov_shape[1]-1)/2
    ycen = (fov_shape[0]-1)/2
    pix_scale = 0.0218*1000 #mas/pix
    peak_sat = []
    for i in range(0,3*satellite_spots_number_of_frames):
        prihdr = simulatedImage_list_fullframe[i].image_on_detector[0]
        exthdr = simulatedImage_list_fullframe[i].image_on_detector[1]

        assert exthdr.header['EMGAIN_C'] == satellite_spots_gain
        assert exthdr.header['EXPTIME'] == satellite_spots_frame_time
        assert exthdr.header['SATSPOTS'] == 1
        assert exthdr.header['ISPC'] == False

        assert prihdr.header['PHTCNT'] == False
        assert prihdr.header['OPGAIN'] == satellite_spots_gain
        assert prihdr.header['FRAMET'] == satellite_spots_frame_time

        # If within satspots, test that all satspots flux are within 10%
        if i in range(satellite_spots_number_of_frames, 3*satellite_spots_number_of_frames ):
            satellite_spot_image_positive = simulatedImage_list_fullframe[i].host_star_image.data
            fitresult=[]
            for angle in satspot_keywords['angle_deg']: # note: this line does not work if angle_deg is not list
                sep = satspot_keywords['sep_lamD']*lam_D # mas

                guess_x1 = xcen+sep*np.cos(np.radians(angle))/pix_scale
                guess_x2 = xcen-sep*np.cos(np.radians(angle))/pix_scale

                guess_y1 = ycen+sep*np.sin(np.radians(angle))/pix_scale
                guess_y2 = ycen-sep*np.sin(np.radians(angle))/pix_scale

                for guess_x,guess_y in zip([guess_x1,guess_x2],[guess_y1,guess_y2]):
                    peak,fwhm,x,y=gaussfit2d(satellite_spot_image_positive,guess_x,guess_y)
                    fitresult.append([peak,fwhm,x,y])
            peak_satspots_ave = np.mean(np.array(fitresult)[:,0])
            peak_sat.append(peak_satspots_ave)
        if i == (3*satellite_spots_number_of_frames -1):
            assert np.all(np.isclose(peak_sat, peak_sat[0], rtol=0.2))        
    
    assert simulatedImage_list_fullframe[-1].image_on_detector[1].header['EXPTIME'] == exp_time
    assert simulatedImage_list_fullframe[-1].image_on_detector[1].header['EMGAIN_C'] == gain
    assert simulatedImage_list_fullframe[-1].image_on_detector[1].header['SATSPOTS'] == 0

    assert simulatedImage_list_fullframe[-1].image_on_detector[0].header['PHTCNT'] == detector.photon_counting
    assert simulatedImage_list_fullframe[-1].image_on_detector[0].header['OPGAIN'] == gain
    assert simulatedImage_list_fullframe[-1].image_on_detector[0].header['FRAMET'] == exp_time

    
    # Test several frames
    n_frames = 10
    simulatedImage_list = observation.generate_observation_sequence(base_scene, optics, detector, exp_time, n_frames)
    assert isinstance(simulatedImage_list, list)
    assert len(simulatedImage_list) == n_frames 
    assert isinstance(simulatedImage_list[n_frames-1], SimulatedImage)
    assert isinstance(simulatedImage_list[n_frames-1].image_on_detector, fits.hdu.image.PrimaryHDU)

def test_generate_observation_scenario_from_cpgs():
    script_dir = os.getcwd()

    #Test with target and reference
    filepath = 'test/test_data/cpgs_ref_pol_satspots.xml'
    abs_path =  os.path.join(script_dir, filepath)
   
    scene_target, scene_reference, optics, detector_target, detector_reference, visit_list, satellite_dict_target, satellite_dict_reference = inputs.load_cpgs_data(abs_path, output_dim=51, fast_gain_mode = True, gain_CIC_Q=0.0)
    len_list = 0 
    for visit in visit_list:
        len_list += visit['number_of_frames']
        if visit['isReference']:
            len_list+=(satellite_dict_reference['satellite_spots_number_of_frames']*3)
        else:
            len_list+=(satellite_dict_target['satellite_spots_number_of_frames']*3)
            
    simulatedImage_list = observation.generate_observation_scenario_from_cpgs(abs_path, output_dim=51, fast_gain_mode = True, gain_CIC_Q=0.0)
    assert isinstance(simulatedImage_list, list)
    assert len(simulatedImage_list) == len_list
    assert isinstance(simulatedImage_list[0], SimulatedImage)

    #Test with an off-axis light source
    mag_companion = [10] 
    dx= [3*49.3]
    dy= [3*49.3]
    point_source_info = [{'Vmag': mag_companion[0], 'magtype': 'vegamag','position_x':dx[0] , 'position_y':dy[0]}]
    simulatedImage_list = observation.generate_observation_scenario_from_cpgs(abs_path, point_source_info=point_source_info, output_dim=51, fast_gain_mode = True, gain_CIC_Q=0.0)

    for simulatedImage in simulatedImage_list:
        #Check that the target has a point source and the target doesn't  
        if simulatedImage.input_scene.ref_flag :
            assert '_point_source_Vmag' not in simulatedImage.input_scene.__dict__
            assert simulatedImage.point_source_image == None  
        else:
            assert simulatedImage.input_scene._point_source_Vmag == mag_companion
            assert simulatedImage.input_scene._point_source_magtype == ['vegamag']
            assert simulatedImage.input_scene.point_source_dra == dx
            assert simulatedImage.input_scene.point_source_ddec == dy
            assert isinstance(simulatedImage.point_source_image, fits.hdu.image.PrimaryHDU)  


    #Test with only target
    filepath = 'test/test_data/cpgs_without_reference.xml'
    abs_path =  os.path.join(script_dir, filepath)
    scene_target, optics, detector_target, visit_list, satellite_dict_target = inputs.load_cpgs_data(abs_path, output_dim=51, fast_gain_mode = True, gain_CIC_Q=0.0)
    len_list = 0 
    for visit in visit_list:
        len_list += visit['number_of_frames']
        len_list+=(satellite_dict_target['satellite_spots_number_of_frames']*3)

    simulatedImage_list = observation.generate_observation_scenario_from_cpgs(abs_path, output_dim=51, fast_gain_mode = True, gain_CIC_Q=0.0)
    assert isinstance(simulatedImage_list, list)
    assert len(simulatedImage_list) == len_list
    assert isinstance(simulatedImage_list[0], SimulatedImage)




if __name__ == '__main__':
    test_generate_observation_sequence()
    test_generate_observation_scenario_from_cpgs()

def test_generate_observation_scenario_from_cpgs_autogain(monkeypatch):
    """Autogain visits are simulated with the EETC detector settings (EETC mocked to keep this fast)."""
    script_dir = os.getcwd()
    abs_path = os.path.join(script_dir, 'test/test_data/cpgs_autogain.xml')

    eetc_settings = {'em_gain': 1500.0, 'exp_time': 2.0, 'number_of_frames': 3, 'photon_counting': True, 'snr': 1.0}
    eetc_calls = []
    def fake_eetc_autogain(*args):
        eetc_calls.append(args)
        return dict(eetc_settings)
    monkeypatch.setattr(inputs, 'eetc_autogain', fake_eetc_autogain)
    monkeypatch.setattr(inputs, 'eetc_unocculted_peak_rate', lambda *args: 1000.0)
    scale_calls = []
    def fake_autogain_scales(scene, optics, peak_rate):
        scale_calls.append(peak_rate)
        return 2e-6, 3e-5
    monkeypatch.setattr(observation, 'autogain_scales', fake_autogain_scales)

    calls = []
    def fake_sequence(scene, optics, detector, exp_time, n_frames, **kwargs):
        calls.append((detector.emccd_keywords_default['em_gain'], detector.photon_counting, exp_time, n_frames,
                      kwargs['satspots_detector'].emccd_keywords_default['em_gain']))
        return []
    monkeypatch.setattr(observation, 'generate_observation_sequence', fake_sequence)

    observation.generate_observation_scenario_from_cpgs(abs_path, output_dim=51, fast_gain_mode=True, gain_CIC_Q=0.0)
    assert len(calls) > 0
    for em_gain, photon_counting, exp_time, n_frames, satspot_gain in calls:
        assert (em_gain, photon_counting, exp_time, n_frames) == (1500.0, True, 2.0, 3)
        # Sat-spot frames keep the CPGS settings
        assert satspot_gain == 1.0
    # One image per star (this CPGS has a target only), and EETC gets its scale factors
    assert scale_calls == [1000.0]
    assert len(eetc_calls) == len(calls)
    for args in eetc_calls:
        assert args[-2:] == (2e-6, 3e-5)

def test_autogain_scales():
    """scale_bright is the brightest pixel of the whole image, scale the brightest of planets + disk."""
    from types import SimpleNamespace

    star = np.zeros((5, 5)); star[0, 0] = 100.0
    planet = np.zeros((5, 5)); planet[1, 1] = 5.0
    disk = np.zeros((5, 5)); disk[1, 1] = 3.0; disk[2, 2] = 8.0

    class FakeOptics:
        def get_host_star_psf(self, scene):
            return SimpleNamespace(host_star_image=SimpleNamespace(data=star.copy()))
        def inject_point_sources(self, scene, sim_scene):
            sim_scene.point_source_image = SimpleNamespace(data=planet.copy())
            return sim_scene
        def simulate_2d_scene(self, scene, sim_scene=None, interpolate_prfs=False):
            sim_scene.twoD_image = SimpleNamespace(data=disk.copy())
            return sim_scene

    peak_rate = 1000.0
    star_only = SimpleNamespace(twoD_scene_info=None)
    with_planet_and_disk = SimpleNamespace(point_source_dra=[1.0], twoD_scene_info={})

    # No planets or disk: scale = scale_bright
    scale, scale_bright = observation.autogain_scales(star_only, FakeOptics(), peak_rate)
    assert scale_bright == pytest.approx(0.1) and scale == scale_bright

    # Planet + disk: the planet and disk overlap at (1,1) (5+3=8) and the disk peaks at (2,2) (8)
    scale, scale_bright = observation.autogain_scales(with_planet_and_disk, FakeOptics(), peak_rate)
    assert scale == pytest.approx(0.008)
    assert scale_bright == pytest.approx(0.1)

    # A disk brighter than the star everywhere else: scale_bright comes from the summed image
    star[0, 0] = 1.0
    scale, scale_bright = observation.autogain_scales(with_planet_and_disk, FakeOptics(), peak_rate)
    assert scale_bright == pytest.approx(0.008) and scale == pytest.approx(0.008)

def test_generate_observation_scenario_from_cpgs_prism_per_visit(monkeypatch):
    """Each polarimetry visit is simulated with its own Wollaston prism (sequence mocked to keep this fast)."""
    script_dir = os.getcwd()
    abs_path = os.path.join(script_dir, 'test/test_data/cpgs_ref_pol_satspots.xml')

    prisms = []
    def fake_sequence(scene, optics, detector, exp_time, n_frames, **kwargs):
        prisms.append((optics.prism, optics.optics_keywords['prism']))
        return []
    monkeypatch.setattr(observation, 'generate_observation_sequence', fake_sequence)

    observation.generate_observation_scenario_from_cpgs(abs_path, output_dim=51, fast_gain_mode=True, gain_CIC_Q=0.0)
    # Setup visit (no Wollaston) followed by alternating POL0 / POL45 visits
    assert [p[0] for p in prisms] == ['None', 'POL0', 'POL45', 'POL0', 'POL45', 'POL0', 'POL45']
    assert all(a == b for a, b in prisms)

def test_generate_observation_sequence_keeps_twoD_image_with_satspots():
    """The 2D scene (disk) must be in the satellite-spot frames and in the science frames that follow them."""
    import types

    disk = object()
    class FakeOptics:
        def get_host_star_psf(self, scene):
            return types.SimpleNamespace(twoD_image=None)   # a fresh image each time, as in CorgiOptics
        def simulate_2d_scene(self, scene, sim_scene=None, interpolate_prfs=False):
            sim_scene.twoD_image = disk
            return sim_scene
        def add_satspot(self, satspot_keywords): pass
        def remove_satspot(self, satspot_keywords): pass
    class FakeDetector:
        def __init__(self): self.seen = []
        def generate_detector_image(self, sim_scene, exp_time, **kwargs):
            self.seen.append(sim_scene.twoD_image)
            return types.SimpleNamespace()
    scene_with_disk = types.SimpleNamespace(twoD_scene_info={'disk_model_path': 'unused'})

    for full_frame in (False, True):
        detector, satspots_detector = FakeDetector(), FakeDetector()
        observation.generate_observation_sequence(
            scene_with_disk, FakeOptics(), detector, 1.0, 2,
            satspots_are_present=True, satspots_detector=satspots_detector, satspots_exptime=1.0,
            satspots_number_of_frames=2, satspot_keywords={}, full_frame=full_frame, loc_x=0, loc_y=0)
        assert len(satspots_detector.seen) == 6 and len(detector.seen) == 2
        assert all(d is disk for d in satspots_detector.seen + detector.seen)
