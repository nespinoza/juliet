import re
import sys
from setuptools import Extension, setup

VERSIONFILE='juliet/_version.py'
verstrline = open(VERSIONFILE, "rt").read()
VSRE = r"^__version__ = ['\"]([^'\"]*)['\"]"
mo = re.search(VSRE, verstrline, re.M)
if mo:
    verstr = mo.group(1)
else:
    raise RuntimeError("Unable to find version string in %s." % (VERSIONFILE,))

# The orbits in C. It is optional: if it can't be compiled, juliet installs anyway and uses juliet/engine/_numpy.py.
# -O3 lets the compiler use vector instructions, and it can if sqrt sets no error codes and comparisons raise no signals.
# Without contractions, all processors do the same operations.
options = [] if sys.platform == 'win32' else ['-std=c11', '-O3', '-fno-math-errno', '-fno-trapping-math', '-ffp-contract=off']
orbit = Extension('juliet.engine._orbit', sources=['juliet/engine/_orbit.c'], optional=True, extra_compile_args=options,
                  define_macros=[('ORBIT_OPTIONS', '"{}"'.format(' '.join(options)))] if options else [])

setup(name='juliet',
      version=verstr,
      description='juliet: a versatile modelling tool for transiting exoplanets, radial-velocity systems or both',
      url='http://github.com/nespinoza/juliet',
      author='Nestor Espinoza',
      author_email='nespinoza@stsci.edu',
      license='MIT',
      packages=['juliet', 'juliet.engine', 'juliet.models'],
      ext_modules=[orbit],
      install_requires=['batman-package','radvel','dynesty>=1.2.2','george','celerite','astropy','numpy','scipy', 'emcee', 'ultranest', 'h5py',
                        # batman imports distutils, which Python 3.12 removed and setuptools still provides:
                        'setuptools'],
      python_requires='>=3.10',
      extras_require={
            'seaborn':['seaborn'],
            'pymultinest':['pymultinest'],
            'matplotlib':['matplotlib'],},
      entry_points={
            'console_scripts': [
                 'juliet=juliet.__main__:main'
            ]},
      zip_safe=False)
