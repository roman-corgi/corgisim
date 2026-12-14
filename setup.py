import os
import sys
import platform

from setuptools import find_packages, setup, Extension

copy_args = sys.argv[1:]
#copy_args.append('--user')
 
ext_modules = []

setup(
      name="corgisim",
      version = "0.0.1",
      packages=find_packages(),

      package_data = {
        '': ['*.*'],
        'corgisim': ['data/*.npz', 'data/*.json',
                     'data/cgisim_info_dir/*.txt',
                     'data/cgisim_info_dir/*.dat',
                     'data/cgisim_info_dir/filters/*.dat',
                     'data/glass_extended/*.txt',
                     'data/incoherent_background.txt']
      },

      script_args = copy_args,

      zip_safe = False, 

      # Metadata for upload to PyPI
      author="Jingwen Zhang, Max Millar-Blanchaer,...",
      #author_email = "",
      description="xxxx",
      license = "xxxx",
      platforms=["any"],
      url="",
      ext_modules = ext_modules
)

