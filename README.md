# Corgisim
A simulation suite for the Nancy Grace Roman Space Telescope Coronagraphic Instrument

### Documentation
The automatic documentation is available at https://corgisim.readthedocs.io/en/latest/

## Installation Instruction
### Python version
**This repository requires Python version 3.12 or higher.**

### Environnment
We strongly recommend that you use a virtual environment for your installation. You can use conda or venv, but be aware that conda is a package manager as well as an virtual environment manager. This means that you _may_ have conflicts between packages installed with pip and packages installed with conda.

#### venv
First, make sure you are not already in a environment (no environment name in parenthesis at the beginning of your command line) with `deactivate`. 

Then, do 
```
python3.12 -m venv environment_name
```
This will createn a folder called environment_name which will contain your environment. To activate it, do 

```
source environment_name/bin/activate
```
The name of your environment appears at the beginning of your command line.

#### conda
To make sure that you are not already in a environment, do `conda deactivate`. 
Then, do 
```
conda create --name environment_name
```
To activate your environment, do 
```
conda activate environment_name
```
### Install Proper
Proper is an optical propagation library that is needed for CGISim to function
Go to the [Proper website](https://sourceforge.net/projects/proper-library/) and download proper_v3.3.7_python.zip
Unzip it in your working directory
Enter the directory that contains setup.py and run the following: 
```
python -m pip install .
```
### Install roman_preflight_proper, cgi-eetc and CGISIm
Go to the [roman_preflight_proper](https://sourceforge.net/projects/cgisim/files/roman_preflight_proper_public_v3.0_python.zip) website. Unzip it in your working directory
Enter the directory that contains setup.py and run the following: 
```
python -m pip install .
```
Then return to your working directory. 

Clone cgi-eetc : 
```
git clone https://github.com/nasa-jpl/cgi-eetc.git
```
Enter the directory that contains setup.py and run the following: 
```
python -m pip install .
```
CGISim itself is not required by the CorgiSim runtime: mode parameters and
throughput reference data are bundled with CorgiSim. The throughput comparison
test requires CGISim v4.1; some legacy tests and examples also import CGISim.
To run those, go to the [CGISim website](https://sourceforge.net/projects/cgisim/) and download cgisim 
Unzip it in your working directory. Enter the directory that contains setup.py and run the following: 
```
python -m pip install .
```

### Install corgisim

Clone this directory:  

```
git clone https://github.com/roman-corgi/corgisim.git
```

Enter the directory that contains setup.py and run the following:
```
pip install -r requirements.txt 
```
``` 
pip install -e .
```
### Check you installation

Go to corgisim/test/ and run 
```
python test_installation.py
```

### Troubleshooting
If you get the following error:
```
ImportError: Unable to run roman_preflight prescription. Stopping.
```
it means that the program cannot locate roman_preflight_compact.py and/or roman_preflight.py. The error is described in page two of roman_preflight_proper_public_v2.0.pdf.
roman_preflight_compact.py and roman_preflight.py need to be copied in the same directory as the script you are trying to run (i.e. /corgisim/test/ if you are trying to run a test, corgisim/examples/if you are trying to run an example)

### Mode and throughput reference data
Mode parameters and system throughput are read by `corgisim.throughput`
using the bundled `corgisim/data/cgisim_info_dir/` data, originally from CGISim
v4.1. The throughput includes detector quantum efficiency and preserves the
CGISim v4.1 wavelength sampling and interpolation for EXCAM, spectroscopy,
and LOWFS. Spectroscopy's EXCAM baseline detector sampling also uses the
bundled data. The `excam_efield` mode uses EXCAM throughput; image generation
for LOWFS and `excam_efield` remains unimplemented.

### Red-leak bandpasses (`*_leak`)
Some color filters transmit starlight in the near IR, outside their band. The
1C filter's leak (1.06-1.15 um) is seen in flight as a core and Airy rings in
1C frames that 1B frames don't have. A `*_leak` bandpass simulates only that
out-of-band light. Simulate the in-band image with the parent bandpass (`1c`)
and add the two images:

```python
optics = instrument.CorgiOptics('excam', '1c_leak', optics_keywords={'cor_type': 'hlc', 'polaxis': 0,
                                'output_dim': 51, ...})      # leak_scale defaults to 2.3
```

| bandpass | parent | wavelengths (um) | modes |
|---|---|---|---|
| `1c_leak` | 1C | 1.05-1.15, 11 | hlc, hlc_band1 |
| `2c_leak` | 2C | 1.10-1.20, 11 | hlc_band2, spc-spec_band2 |
| `3a_leak` | 3A | 1.10-1.20, 11 | hlc_band3, spc-spec(_band3) |
| `3d_leak` | 3D | 1.14-1.20, 7 | hlc_band3, spc-spec(_band3) |
| `3e_leak` | 3E | 1.11-1.20, 10 | hlc_band3, spc-spec(_band3) |
| `4a_leak` | 4A | 1.11-1.20, 10 | hlc_band4 |

The `spc-wide` and `spc-mswc` modes accept every bandpass.

- **Filters.** `filters/<f>_leak.dat` holds the parent's in-band curve, unchanged.
  Outside it holds the vendor's blocking scan (Materion data packs: median over
  wafer positions, 0 deg incidence; the flight AOI is 7.5 deg).
  - The 1C scan ends at 1100 nm. Its 1100 nm value (1.2%) is held to 1150 nm,
    with zero beyond.
  - The other scans end at 1200 nm.
  - Each file's header gives its source.
- **QE.** The `*_leak` bandpasses use `excam_emccd_redleak_worstcase.dat`.
  Every other bandpass keeps `excam_emccd.dat`.
  - From 850 to 1140 nm it uses worst-case (highest) QE points.
  - Beyond 1140 nm the last log slope is continued.
  - The EXCAM QE beyond ~1 um has not been measured.
  - The theoretical (lower) QE is in `excam_emccd_redleak.dat`. To use it, set
    `ccd_name = 'excam_emccd_redleak'` in `throughput.roman_throughput` and
    pass `leak_scale` = 4.5.
- **`leak_scale`** (optics keyword, default 2.3 for `*_leak`) multiplies the leak throughput
  and is written to the `LEAKSCL` header keyword. It absorbs the unknown
  product of filter OD and QE beyond 1 um.
  - Fitted to the azimuthal profiles of flight 1C - 1B dark-hole frames (HLC
    band-1 HOWFSC iterations), with this repo's tutorial DMs
    (`hlc_nfov_band1_ni_3e-8`), `1c_leak` needs `leak_scale` = 2.3 with the
    worst-case QE (4.5, range 4.2-5.6, with the theoretical QE).
  - Use corgisim's own DM solution, not flight DM voltages: those correct the
    flight aberrations, not corgisim's.
- **Optics beyond the prescription's tables.** roman_preflight_proper v3.0's
  tables end before the leak, so `corgisim.redleak` runs the `*_leak`
  wavelengths with extended tables. The installed package is not modified.
  - **HLC FPM:** `make_hlc_fpm`'s PMGI / Ni / fused-silica n, k tables (end at
    0.91-1.04 um) are extended to 1.3 um, using PMGI Cauchy, Ni Palik and
    fused-silica Malitson.
  - **Glass:** the SILICA, S-BSL7R and PBM2R index tables (end at 0.95 um) are
    extended to 1.25 um from the Zemax catalogs, in `data/glass_extended/`.
  - Within the v3.0 tables both give the same results as v3.0.
- **Polarization.** The polarization maps end at 0.95 um, so `polaxis` is
  forced to 0 (with a warning). The polarimetry prisms are not available.

### Incoherent background
Flight HLC dark holes hold unmodulated light that the probes can't modulate
and the prescription doesn't produce. `incoherent_background_keywords` adds
it to the host-star simulation as a level in normalized intensity (NI). The
level is relative to the star's unocculted peak pixel: same star, bandpass,
DMs and ND, without the FPM.

```python
optics = instrument.CorgiOptics('excam', '1B', optics_keywords={'cor_type': 'hlc_band1', ...},
                                incoherent_background_keywords={})      # the 'flight' preset
sim = optics.get_host_star_psf(scene)      # sim.background_image: e-/s
```

- **Level (`ni`).** A number, or a preset name from
  `data/incoherent_background.txt` (default `'flight'`):

  | bandpass | NI | basis |
  |---|---|---|
  | 1A | 2.6e-8 | flight |
  | 1B | 2.3e-8 | flight |
  | 1C | 3.5e-8 | flight, with the red leak removed |
  | 1 (1F), 1_all | 2.8e-8 | mean of 1A-1C |
  | bands 2-4 | 1e-8 | estimate (no flight data yet) |

  The band-1 values come from flight HOWFSC unmodulated estimates (measured
  intensity minus the estimated |E|^2). Each is the mean over the dark-hole
  pixels inside the field stop opening, from two HLC band-1 visits.
  - Add `1c_leak` (default `leak_scale` 2.3) to a 1C simulation: 1C + `1c_leak`
    reproduces the flight 1C level.
  - The estimates include the estimator's noise bias, about 5e-9.
  - Flight's level is flat to within about 25% from 8 to 18 px. It rises
    toward the inner edge of the dark hole, and in 1A also toward the outer
    edge.
- **Shape (`shape`):**
  - `'field_stop'` (HLC default): uniform inside the field stop opening, which
    is 9.7 lambda0/D about the star (22.3 px in band 1), and zero outside.
  - `'uniform'`: the whole frame.
  - `'radial'`: `profile=(r_px, ni)`, linear in r, zero beyond the last point.
  - `'map'`: `map`, a 2D NI array at `output_dim`, with the star at the center
    pixel.

  SPC modes need an explicit `ni` with `'uniform'`, `'radial'` or `'map'`.
- **NI reference.** It costs one extra propagation without the FPM, cached on
  the optics object per DM setting. Pass `reference_peak` (e-/s) to skip it.
- **Output.** `sim.background_image` is in e-/s. `CorgiDetector.generate_detector_image`
  adds it to the other components, so it gets photon noise and EM gain. The
  headers record `INCBGNI`, `INCBGSHP`, `INCBGSRC` (preset or user) and
  `INCBGREF` (the reference peak, e-/s).
- **Not available** for `*_leak` bandpasses (the background belongs to the
  in-band run), spectroscopy, polarimetry, or a field stop offset. Off-axis
  sources and 2D scenes get no background.

### Stale branches
A branch is marked as stale after 90 days. At that point, a comment is made on the last commit and the author is notified. If nothing is done, the branch is removed after 7 more days.

### Test
test_minimal.py runs on every pull request and push to main. Make sure that this test passes before you request a review. 

Put your 'nominal' case here. The goal is to ensure that developers don't break any existing functionality by mistake. If possible, insert your test in an existing test and only simulate images if necessary. 

Longer tests and unit tests should be in another file. All other tests run on push to main (which includes when a branch is merged) and once a week. Make sure that these tests pass on your branch. 

If your PR contains only documentation (i.e. notebooks, changes to README.md, etc.), there's no need to run the tests.

