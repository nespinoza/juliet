import numpy as np
from astropy.io import fits
import astropy.constants as const
import pickle
import batman
import radvel
# Try to import catwoman:
try:
    import catwoman
    have_catwoman = True
except:
    have_catwoman = False

# Try to import jax and kelp
try:
    # jax
    import jax
    jax.config.update(
        "jax_enable_x64", True
    )  #
    # Kelp
    from kelp.jax import reflected_phase_curve, thermal_phase_curve, reflected_phase_curve_inhomogeneous
    jitted_homo_refl_pc = jax.jit(reflected_phase_curve)
    jitted_inhomo_refl_pc = reflected_phase_curve_inhomogeneous       # There may be some issue with kelp, which is causing error when I use jax.jit with this function
    jitted_thermal_pc = jax.jit(thermal_phase_curve)

    # scipy interpolate
    from scipy.interpolate import interp1d

except:
    print(
        'Warning: no jax and/or kelp installation found. No kelp phase curves will be able to be used.'
    )

from .KeplerOrbit import KeplerOrbit
from . import orbits


def init_batman(t, ld_law, nresampling=None, etresampling=None):
     """
     This function initializes the batman code.
     """

     params = batman.TransitParams()
     params.t0 = 0. 
     params.per = 1. 
     params.rp = 0.1
     params.a = 15.
     params.inc = 87.
     params.ecc = 0. 
     params.w = 90.

     if ld_law == 'linear':

         params.u = [0.5]

     elif ld_law == 'nonlinear':

         params.u = [0.1, 0.1, 0.1, 0.1]

     else:

         params.u = [0.1,0.3]

     if ld_law == 'none':

         params.limb_dark = 'quadratic'

     else:

         params.limb_dark = ld_law

     params.fp = 0.001
     
     params.t_secondary = params.t0 + (params.per/2)

     if nresampling is None or etresampling is None:

         m = [batman.TransitModel(params, t), batman.TransitModel(params, t, transittype='secondary')]

     else:

         m = [batman.TransitModel(params, t, supersample_factor=nresampling, exp_time=etresampling),\
             batman.TransitModel(params, t, transittype='secondary', supersample_factor=nresampling, exp_time=etresampling)]

     return params,m

def full_disk_rp(params):
    """
    Radius of the planet as a full disk: rp or, for the two semi-circles (rp and rp2) of an asymmetric transit, the radius
    of the disk with their same area.
    """
    rp2 = getattr(params, 'rp2', None)
    return params.rp if rp2 is None else np.sqrt((params.rp**2 + rp2**2) / 2.)

def batman_light_curve(m, params):
    """
    m.light_curve(params), for a transit or an eclipse model. For an eclipse, batman finds the time of conjunction
    from params.t_secondary only when t_secondary differs from its previous call; otherwise it keeps the t0 that juliet
    has just set, which ignores t_secondary. So evaluating the same sample twice in a row gave two different eclipses
    (and the stored log-likelihoods of the repeated posterior samples were wrong). Setting the time of conjunction here
    gives the same model whatever was evaluated before.

    The planet of an eclipse is a full disk (see full_disk_rp).
    """
    if getattr(m, 'transittype', 1) != 2:
        return m.light_curve(params)

    params.t0 = m.get_t_conjunction(params)
    rp = params.rp
    params.rp = full_disk_rp(params)
    light_curve = m.light_curve(params)
    params.rp = rp
    return light_curve

def lambertian_phase_curve(t, params, geometric_albedo):
    """
    Light reflected by a Lambertian sphere at the times t, relative to the star's flux (Deline et al. 2022, Section 4.4.3).

    The params are the ones of batman, after computing the eclipse with them (see batman_light_curve), which sets params.t0
    to the time of conjunction.
    """
    true_anomaly = batman._rsky._getf(t, params.t0, params.per, params.a, np.radians(params.inc), params.ecc,
                                      np.radians(params.w), 2, 1)
    phase_angle = np.arccos(-np.sin(np.radians(params.w) + true_anomaly) * np.sin(np.radians(params.inc)))
    ecc_factor = (1 + params.ecc * np.cos(true_anomaly)) / (1 - params.ecc**2)
    return geometric_albedo * (full_disk_rp(params) * ecc_factor / params.a)**2 * \
        (np.sin(phase_angle) + (np.pi - phase_angle) * np.cos(phase_angle)) / np.pi


def init_catwoman(t, ld_law, nresampling = None, etresampling = None, eclipse = False):
    """  
    This function initializes the catwoman code. If eclipse is True, the model returned is a list, as in init_batman: the
    catwoman model of the transit and the batman model of the eclipse (see batman_light_curve).
    """

    params = catwoman.TransitParams()
    params.t0 = 0.
    params.per = 1.
    params.rp = 0.1
    params.rp2 = 0.1
    params.a = 15.
    params.inc = 87.
    params.ecc = 0.
    params.w = 90.
    params.phi = 90.
    if ld_law == 'linear':
        params.u = [0.5]
    elif ld_law == 'nonlinear':
        params.u = [0.1, 0.1, 0.1, 0.1]
    else:
        params.u = [0.1, 0.3]
    params.limb_dark = ld_law
    if nresampling is None or etresampling is None:
        m = catwoman.TransitModel(params, t)
    else:
        m = catwoman.TransitModel(params,
                                  t,
                                  supersample_factor=nresampling,
                                  exp_time=etresampling)
    if eclipse:
        m = [m, init_batman(t, ld_law, nresampling=nresampling, etresampling=etresampling)[1][1]]
    return params, m

def correct_light_travel_time(times, params):
    '''Correct for the finite light travel speed.

    This function uses the KeplerOrbit.py file from the Bell_EBM package
    as that code includes a newer, faster method of solving Kepler's equation
    based on Tommasini+2018.

    :param times: (ndarray)
    The times at which observations were collected

    :param params: (batman.TransitParams)
    The batman TransitParams object that contains information on the orbit.
    
    :return: (ndarray)
        Updated times that can be put into batman transit and eclipse functions
        that will give the expected results assuming a finite light travel
        speed.

    Notes
    -----
    History:

    - 2024-02-21 Taylor J Bell
        Code based on the Bell_EMB KeplerOrbit.py file by
        Taylor J Bell and the light travel time calculations of SPIDERMAN's
        web.c file by Tom Louden, and as implemented in Eureka!.
    '''
    # Need to convert from a/Rs to a in meters
    a = params.a * (params.Rs*const.R_sun.value)

    if params.ecc > 0:
        # Need to solve Kepler's equation, so use the KeplerOrbit class
        # for rapid computation. In the SPIDERMAN notation z is the radial
        # coordinate, while for Bell_EBM the radial coordinate is x
        orbit = KeplerOrbit(a=a, Porb=params.per, inc=params.inc,
                            t0=params.t0, e=params.ecc, argp=params.w)
        old_x, _, _ = orbit.xyz(times)
        transit_x, _, _ = orbit.xyz(params.t0)
    else:
        # No need to solve Kepler's equation for circular orbits, so save
        # some computation time
        transit_x = a*np.sin(params.inc*np.pi/180)
        old_x = transit_x*np.cos(2*np.pi*(times-params.t0)/params.per)

    # Get the radial distance variations of the planet
    delta_x = transit_x - old_x

    # Compute for light travel time (and convert to days)
    delta_t = (delta_x/const.c.value)/(3600.*24.)

    # Subtract light travel time as a first-order correction
    # Batman will then calculate the model at a slightly earlier time
    return times-delta_t.flatten()

def init_radvel(nplanets=1):
    return radvel.model.Parameters(nplanets, basis='per tc e w k')


def kelp_homogeneous_refl_pc_model(times, t0, per, ar, rprs, g, single_scat_albedo, nknots):
    """
    This helper function computes the reflected light phase curve for homogeneously reflected planet 
    using kelp package following Heng et al. (2021)

    :param times: (xarray)
    The times at which phase curve to be computed

    :param t0: (float)
    Time of transit centre

    :param per: (float)
    Orbital period of the planet

    :param ar: (float)
    Scaled semi-major axis

    :param rprs: (float)
    Planet-to-star radius ratio

    :param g: (float)
    Phase asymmetry factor

    :param single_scat_albedo: (float)
    Single scattering albedo

    :param nknots: (int)
    Number of uniformally spaced knots along orbital phase if interpolation is to be performed
    If None, then no interpolation will be performed

    ------
    Return
    ------

    :param phase_curve: (xarray)
    Reflected light phase curve for a homogeneous sphere
    """

    # Converting times to phases:
    phases_unsorted = ((times- t0) % per) / per                       ## Un-sorted phases
    idx_phase_sort = np.argsort(phases_unsorted)                      ## This would sort any array acc to phase
    phases_sorted = phases_unsorted[idx_phase_sort]                   ## Sorted phase array
    times_sorted_acc_phs = times[idx_phase_sort]                      ## Time array sorted acc to phase
    idx_that_sort_arr_acc_times = np.argsort(times_sorted_acc_phs)    ## This array would sort array acc to time

    # Reflective phase curve (homogeneous)
    if nknots is None:
        refl_fl_ppm, _, _ = jitted_homo_refl_pc(phases=phases_sorted, omega=single_scat_albedo, g=g, a_rp=ar/rprs)
    else:
        # `kelp` functions are slow -- so what we can do is use kelp function to generate
        # phase curves on finite, uniformaly spaced grid of orbital phases and then we can
        # interpolate on this grid to find Fp/F* for any given phase curves

        # Generating uniformally spaced orbital phases
        uniformally_spaced_phases = np.linspace(phases_sorted[0], phases_sorted[-1], nknots)

        # Using kelp to find Fp/F* for these phases
        refl_fl_ppm_for_uni_phases, _, _ = jitted_homo_refl_pc(phases=uniformally_spaced_phases, omega=single_scat_albedo, g=g, a_rp=ar/rprs)
        
        # Performing interpolation
        interp1d_refl_pc = interp1d(x=uniformally_spaced_phases, y=refl_fl_ppm_for_uni_phases)
        
        # Generating Fp/F* for given orbital phases
        refl_fl_ppm = interp1d_refl_pc(x=phases_sorted)

    refl_pc_sorted_acc_time = refl_fl_ppm[idx_that_sort_arr_acc_times]/1e6

    return refl_pc_sorted_acc_time

def kelp_inhomogeneous_refl_pc_model(times, t0, per, ar, rprs, w0, wp, Ag, x1, x2, nknots):
    """
    This helper function computes the reflected light phase curve for inhomogeneously reflected planet
    using kelp package following Heng et al. (2021)
    
    :param times: (xarray)
    The times at which phase curve to be computed
    
    :param t0: (float)
    Time of transit centre
    
    :param per: (float)
    Orbital period of the planet
    
    :param ar: (float)
    Scaled semi-major axis
    
    :param rprs: (float)
    Planet-to-star radius ratio
    
    :param w0: (float)
    Single scattering albedo of the less reflective region (defined on (0,1))
    
    :param wp: (float)
    Additional single scattering albedo of the more reflective region
    (single scattering albedo of the more reflective region = w0 + wp; defined on (0,1-w0))
    
    :param Ag: (float)
    Geometric albedo
    
    :param x1: (float)
    Start longitude of the darker region (in degrees b/w -90, 90)
    
    :param x2: (float)
    Stop longitude of the darker region (in degrees b/w -90, 90)

    :param nknots: (int)
    Number of uniformally spaced knots along orbital phase if interpolation is to be performed
    If None, then no interpolation will be performed
    ------
    Return
    ------
    
    :param phase_curve: (xarray)
    Reflected light phase curve for a homogeneous sphere
    """
    # Converting x1, x2 deg to radians
    x1, x2 = x1 * np.pi / 180, x2 * np.pi / 180

    # Converting times to phases:
    phases_unsorted = ((times- t0) % per) / per                       ## Un-sorted phases
    idx_phase_sort = np.argsort(phases_unsorted)                     ## This would sort any array acc to phase
    phases_sorted = phases_unsorted[idx_phase_sort]                   ## Sorted phase array
    times_sorted_acc_phs = times[idx_phase_sort]                      ## Time array sorted acc to phase
    idx_that_sort_arr_acc_times = np.argsort(times_sorted_acc_phs)   ## This array would sort array acc to time
    
    # Reflective phase curve (inhomogeneous)
    if nknots is None:
        refl_fl_ppm, _, _ = jitted_inhomo_refl_pc(phases=phases_sorted, omega_0=w0, omega_prime=wp, x1=x1, x2=x2, A_g=Ag, a_rp=ar/rprs)
    else:
        # `kelp` functions are slow -- so what we can do is use kelp function to generate
        # phase curves on finite, uniformaly spaced grid of orbital phases and then we can
        # interpolate on this grid to find Fp/F* for any given phase curves

        # Generating uniformally spaced orbital phases
        uniformally_spaced_phases = np.linspace(phases_sorted[0], phases_sorted[-1], nknots)

        # Using kelp to find Fp/F* for these phases
        refl_fl_ppm_for_uni_phases, _, _ = jitted_inhomo_refl_pc(phases=uniformally_spaced_phases, omega_0=w0, omega_prime=wp, x1=x1, x2=x2, A_g=Ag, a_rp=ar/rprs)
        
        # Performing interpolation
        interp1d_refl_pc = interp1d(x=uniformally_spaced_phases, y=refl_fl_ppm_for_uni_phases)
        
        # Generating Fp/F* for given orbital phases
        refl_fl_ppm = interp1d_refl_pc(x=phases_sorted)

    refl_pc_sorted_acc_time = refl_fl_ppm[idx_that_sort_arr_acc_times]/1e6
    
    return refl_pc_sorted_acc_time


def kelp_thermal_pc_model(times, t0, per, ar, rprs, filter_wavelength, filter_transmittance, \
                          hotspot_offset, c11, fprime, alpha, omega_drag, Teff, ntheta, nphi, nknots):
    """
    This helper function computes the thermal phase curve using kelp package following Heng et al. (2021)
    
    :param times: (xarray)
    The times at which phase curve to be computed
    
    :param t0: (float)
    Time of transit centre
    
    :param per: (float)
    Orbital period of the planet
    
    :param ar: (float)
    Scaled semi-major axis
    
    :param rprs: (float)
    Planet-to-star radius ratio
    
    :param filter_wavelength: (xarray)
    Wavelength (in m) at which the filter transmittance is given
    
    :param filter_transmittence: (xarray)
    Filter transmittance
    
    :param hotspot_offset: (float)
    Angle of hot-spot offset (in deg)
    
    :param c11: (float)
    Spherical harmonic power in m=1, l=1 mode
    
    :param fprime: (float)
    Greenhouse parameter
    
    :param alpha: (float)
    Dimensionless fluid number
    
    :param omega_drag: (float)
    Dimensionless drag frequency
    
    :param Teff: (float)
    Effective temperature of the star
    
    :param ntheta: (int)
    Number of total grid points along lattitude
    
    :param nphi: (int)
    Number of total grid point along longitude

    :param nknots: (int)
    Number of uniformally spaced knots along orbital phase if interpolation is to be performed
    If None, then no interpolation will be performed
    ------
    Return
    ------
    
    :param phase_curve: (xarray)
    Thermal phase curve
    """
    
    # Filters
    filter_wavelength = np.asarray(filter_wavelength)
    filter_transmittance = np.asarray(filter_transmittance)
    
    # Converting times to phases:
    phases_unsorted = ((times- t0) % per) / per                       ## Un-sorted phases
    idx_phase_sort = np.argsort(phases_unsorted)                     ## This would sort any array acc to phase
    phases_sorted = phases_unsorted[idx_phase_sort]                   ## Sorted phase array
    times_sorted_acc_phs = times[idx_phase_sort]                      ## Time array sorted acc to phase
    idx_that_sort_arr_acc_times = np.argsort(times_sorted_acc_phs)   ## This array would sort array acc to time

    ## Parameters for creating meshgrid
    phi_ang = np.linspace(-2 * np.pi, 2 * np.pi, nphi)
    theta_ang = np.linspace(0, np.pi, ntheta)
    theta2d, phi2d = np.meshgrid(theta_ang, phi_ang)

    ## xi-Phases
    xi = 2 * np.pi * (phases_sorted - 0.5)

    ### Thermal phase curve
    if nknots is None:
        thermal_pc, _ = jitted_thermal_pc(
            xi=xi, hotspot_offset=np.radians(hotspot_offset), omega_drag=omega_drag, alpha=alpha, C_11=c11, T_s=Teff, a_rs=ar, rp_a=rprs/ar,\
            A_B=0., theta2d=theta2d, phi2d=phi2d, filt_wavelength=filter_wavelength, filt_transmittance=filter_transmittance, f=fprime
        )
    else:
        # `kelp` functions are slow -- so what we can do is use kelp function to generate
        # phase curves on finite, uniformaly spaced grid of orbital phases and then we can
        # interpolate on this grid to find Fp/F* for any given phase curves

        # Generating uniformally spaced orbital phases
        uniformally_spaced_phases = np.linspace(phases_sorted[0], phases_sorted[-1], nknots)
        uniformally_spaced_xi = 2 * np.pi * (uniformally_spaced_phases - 0.5)

        # Using kelp to find Fp/F* for these phases
        thm_fl_for_uni_phases, _ = jitted_thermal_pc(
            xi=uniformally_spaced_xi, hotspot_offset=np.radians(hotspot_offset), omega_drag=omega_drag, alpha=alpha, C_11=c11,\
            T_s=Teff, a_rs=ar, rp_a=rprs/ar, A_B=0., theta2d=theta2d, phi2d=phi2d,\
            filt_wavelength=filter_wavelength, filt_transmittance=filter_transmittance, f=fprime
        )
        
        # Performing interpolation
        interp1d_thm_pc = interp1d(x=uniformally_spaced_xi, y=thm_fl_for_uni_phases)
        
        # Generating Fp/F* for given orbital phases
        thermal_pc = interp1d_thm_pc(x=xi)

    thm_pc_sorted_acc_time = thermal_pc[idx_that_sort_arr_acc_times]
    
    return thm_pc_sorted_acc_time


def mag_to_flux(m, merr):
    """
    Convert magnitude to relative fluxes.
    """
    fluxes = np.zeros(len(m))
    fluxes_err = np.zeros(len(m))
    for i in range(len(m)):
        dist = 10**(-np.random.normal(m[i], merr[i], 1000) / 2.5)
        fluxes[i] = np.mean(dist)
        fluxes_err[i] = np.sqrt(np.var(dist))
    return fluxes, fluxes_err


def get_TESS_data(filename, fluxtype='PDCSAP_FLUX'):
    """
    Given a filename, this function returns an array of times,
    fluxes and errors on those fluxes.
    """
    # Manipulate the fits file:
    data = fits.getdata(filename)

    # Identify zero-flux values to take them out of the data arrays:
    idx = np.where((data[fluxtype] != 0.) & (~np.isnan(data[fluxtype])))[0]

    # Return median-normalized flux:
    return data['TIME'][idx],data[fluxtype][idx]/np.median(data[fluxtype][idx]), \
           data[fluxtype+'_ERR'][idx]/np.median(data[fluxtype][idx])


import os
import shutil
try:
    has_astroquery = True
    from astroquery.mast import Observations
except:
    has_astroquery = False

def get_all_TESS_data(object_name, radius = ".02 deg", get_PDC = True, get_all = False, get_lightcurves_only = True, save_data = False):
    """
    Given a planet name, this function returns a dictionary of times, fluxes and
    errors on fluxes in a juliet-friendly format for usage. The function does an
    astroquery to MAST using a default radius of .02 deg around the target name. If get_PDC is True,
    this function returns PDC fluxes. False returns SAP fluxes. If get_all is true, this function
    returns a dictionary that in addition to the times, fluxes and errors, returns other
    metadata. If save_data is True, it will keep the downloaded lightcurves.
    """
    if not has_astroquery:
        print(
            "Error on using juliet function `get_all_TESS_data`: astroquery.mast not found."
        )
    obs_table = Observations.query_object(object_name, radius=radius)
    out_dict = {}
    times = {}
    fluxes = {}
    fluxes_errors = {}
    for i in range(len(obs_table['dataURL'])):
        if 's_lc.fits' in obs_table['dataURL'][i]:
            fname = obs_table['dataURL'][i].split('/')[-1]
            metadata = fname.split('-')
            if len(metadata) == 5:
                # Extract metadata:
                sector = int(metadata[1].split('s')[-1])
                ticid = int(metadata[2])
                # Download files:
                data_products = Observations.get_product_list(obs_table[i])
                if get_lightcurves_only:
                    want = data_products['description'] == "Light curves"
                else:
                    want = (data_products['description'] == "Light curves") or (data_products['description'] == "Target pixel files")
                manifest = Observations.download_products(data_products[want])
                # Read lightcurve file:
                d, h = fits.getdata('mastDownload/TESS/' + fname[:-8] + '/' +
                                    fname,
                                    header=True)
                t,fs,fserr,f,ferr = d['TIME']+h['BJDREFI'],d['SAP_FLUX'],d['SAP_FLUX_ERR'],\
                                    d['PDCSAP_FLUX'],d['PDCSAP_FLUX_ERR']
                idx_goodpdc = np.where((f != 0.) & (~np.isnan(f)))[0]
                idx_goodsap = np.where((fs != 0.) & (~np.isnan(fs)))[0]
                # Save to output dictionary:
                if 'TIC' not in out_dict.keys():
                    out_dict['TIC'] = ticid
                out_dict[sector] = {}
                out_dict[sector]['TIME_PDCSAP_FLUX'] = t[idx_goodpdc]
                out_dict[sector]['PDCSAP_FLUX'] = f[idx_goodpdc]
                out_dict[sector]['PDCSAP_FLUX_ERR'] = ferr[idx_goodpdc]
                out_dict[sector]['TIME_SAP_FLUX'] = t[idx_goodsap]
                out_dict[sector]['SAP_FLUX'] = fs[idx_goodsap]
                out_dict[sector]['SAP_FLUX_ERR'] = fserr[idx_goodsap]
                if get_PDC:
                    times['TESS' + str(sector)] = t[idx_goodpdc]
                    med = np.median(f[idx_goodpdc])
                    fluxes['TESS' + str(sector)] = f[idx_goodpdc] / med
                    fluxes_errors['TESS' +
                                  str(sector)] = ferr[idx_goodpdc] / med
                else:
                    times['TESS' + str(sector)] = t[idx_goodsap]
                    med = np.median(fs[idx_goodsap])
                    fluxes['TESS' + str(sector)] = fs[idx_goodsap] / med
                    fluxes_errors['TESS' +
                                  str(sector)] = fserr[idx_goodsap] / med
                # Remove downloaded folder if not required to save it:
                if not save_data:
                    lc_folder = os.path.split(manifest[0][0])[0]
                    shutil.rmtree(lc_folder, ignore_errors=True)
    if get_all:
        return out_dict, times, fluxes, fluxes_errors
    else:
        return times, fluxes, fluxes_errors


# J2010.0 (TCB), the origin of the times of the Gaia epoch astrometry, as a Julian date:
_GAIA_TIME_ORIGIN = 2455197.5


def _query_Gaia(query):
    """The result of an ADQL query to the Gaia archive (an astropy table)."""
    from astroquery.gaia import Gaia
    try:
        return Gaia.launch_job(query).get_results()
    except Exception:
        # The archive rejects the quick (synchronous) queries when it is busy. The asynchronous ones wait for their turn:
        return Gaia.launch_job_async(query).get_results()


def _find_Gaia_source(object_name, radius):
    """The Gaia DR4 source_id of a star, from its name, its DR3 source_id (``'Gaia DR3 123'``) or its DR4 one (a number)."""
    name = str(object_name).strip()
    if name.isdigit():
        return int(name)
    release, _, number = name.rpartition(' ')
    if ''.join(release.split()).lower() == 'gaiadr4' and number.isdigit():
        return int(number)
    if ''.join(release.split()).lower() in ('gaiadr3', 'gaiaedr3') and number.isdigit():
        matches = _query_Gaia('SELECT source_id, angular_distance, probable_match FROM gaiadr4.dr3_neighbourhood '
                              'WHERE dr3_source_id = {} ORDER BY angular_distance'.format(number))
        probable = [int(row['source_id']) for row in matches if row['probable_match']]
        if len(probable) != 1:
            raise ValueError('INPUT ERROR: {} has {} probable matches in Gaia DR4 ({} sources in its neighbourhood). Give the DR4 '
                             'source_id of the star.'.format(name, len(probable), len(matches)))
        return probable[0]

    # A name: find where it is, as get_all_TESS_data does, and look for the stars of Gaia DR4 around that position.
    import warnings
    from astropy.coordinates import Angle
    from astroquery.mast import Mast
    target = Mast.resolve_object(name)
    # Names are resolved to positions in J2000, and those of Gaia DR4 are in J2017.5. Barnard's star moved 0.05 degrees in between, so
    # look also for stars with large proper motions up to 0.06 degrees further away:
    degrees = Angle(radius).deg
    position = 'POINT(\'ICRS\', ra, dec), POINT(\'ICRS\', {}, {})'.format(target.ra.deg, target.dec.deg)
    stars = _query_Gaia('SELECT source_id, ra, dec, pmra, pmdec, ref_epoch, phot_g_mean_mag FROM gaiadr4.gaia_source WHERE 1 = '
                        'CONTAINS(POINT(\'ICRS\', ra, dec), CIRCLE(\'ICRS\', {}, {}, {})) AND (DISTANCE({}) < {} OR pm > 500)'.format(
                            target.ra.deg, target.dec.deg, degrees + 0.06, position, degrees))
    # Move the stars back to J2000 with their proper motions:
    ra, dec, pmra, pmdec = [np.ma.filled(np.ma.array(stars[column], dtype=float), 0.) for column in ('ra', 'dec', 'pmra', 'pmdec')]
    years = 2000. - np.array(stars['ref_epoch'], dtype=float)
    # (The first operation takes care of the right ascensions that go from 360 to 0.)
    east = ((ra - target.ra.deg + 180.) % 360. - 180.) * np.cos(np.radians(target.dec.deg)) * 3600. + pmra * years / 1000.
    north = (dec - target.dec.deg) * 3600. + pmdec * years / 1000.
    separation = np.hypot(east, north)
    if not np.any(separation < degrees * 3600.):
        raise ValueError('INPUT ERROR: Gaia DR4 has no stars within {} of {}. Try with a larger radius, or with the DR4 source_id of '
                         'the star.'.format(radius, name))
    closest = np.argmin(separation)
    print('{} is source {} of Gaia DR4 (G = {:.1f}), found {:.2f} arcseconds from the position of that name.'.format(
        name, stars['source_id'][closest], float(stars['phot_g_mean_mag'][closest]), separation[closest]))
    if separation[closest] > 2. or np.sum(separation < separation[closest] + 2.) > 1:
        warnings.warn('The star of Gaia DR4 closest to {} may not be the one you want: it is at {:.2f} arcseconds, and there are {} '
                      'stars within 2 arcseconds more. Check that it is source {}, or give the DR4 source_id of the star.'.format(
                          name, separation[closest], np.sum(separation < separation[closest] + 2.) - 1, stars['source_id'][closest]))
    return int(stars['source_id'][closest])


def _reduce_Gaia_epoch_astrometry(crossings, get_ccds=False):
    """
    Times, abscissas, errors, scan angles and parallax factors from the epoch astrometry of Gaia DR4, which has a row for each
    crossing of the star through the focal plane, with the measurements of each of its (up to nine) CCDs.
    """
    from astropy.time import Time
    rows = []
    for crossing in crossings:
        # Position along the scan measured by each CCD (only the ones that Gaia used in its own solution). Some columns are 32-bit
        # numbers, which don't have enough digits for a BJD, so everything is converted to 64 bits first.
        w, werr, angle, nanoseconds = [np.ma.filled(np.ma.array(crossing[column], dtype=float), np.nan) for column in (
            'centroid_pos_al', 'centroid_pos_error_al', 'scan_pos_angle', 'obs_time_tcb')]
        good = np.ma.filled(np.ma.array(crossing['used_by_agis_al']), False).astype(bool) & np.isfinite(w) & (werr > 0.)
        if not np.any(good):
            continue
        # Times are in nanoseconds since J2010, at the spacecraft; the correction takes them to the barycenter of the solar system:
        t = _GAIA_TIME_ORIGIN + (nanoseconds[good] + float(crossing['obs_time_bary_corr'])) / 1e9 / 86400.
        # Take care of angles that go from 180 to -180:
        angle = np.unwrap(angle[good], period=360.)
        factor = np.full(np.sum(good), float(crossing['parallax_factor_al']))
        if get_ccds:
            rows += list(zip(t, w[good], werr[good], angle, factor))
        else:
            # Weighted means of the time, the position (with its error) and the angle:
            weights = 1. / werr[good]**2
            rows.append([np.average(t, weights=weights), np.average(w[good], weights=weights), 1. / np.sqrt(np.sum(weights)),
                         np.average(angle, weights=weights), factor[0]])
    if len(rows) == 0:
        raise ValueError('The epoch astrometry has no measurements used by Gaia.')
    t, abscissa, err, scan_angle, parallax_factor = np.array(rows)[np.argsort([row[0] for row in rows])].T
    # The times of Gaia are in TCB, which runs faster than the TDB of, e.g., the times of TESS (the difference was 20 seconds in 2017):
    return Time(t, format='jd', scale='tcb').tdb.jd, abscissa, err, scan_angle, parallax_factor


def get_all_Gaia_data(object_name, radius=".02 deg", get_all=False, get_ccds=False, save_data=False):
    """
    Given the name of a star, this function returns its *Gaia* DR4 epoch astrometry in a juliet-friendly format: arrays with the times
    (in BJD TDB), the positions of the star along the scans (in mas), their errors (in mas), the position angles of the scans (in
    degrees) and the parallax factors --- i.e., what :class:`juliet.astrometry_likelihood` needs. Example usage:

               >>> t, abscissa, err, scan_angle, parallax_factor = juliet.get_all_Gaia_data('Gaia-4')
               >>> astrometry = juliet.astrometry_likelihood(t, abscissa, err, scan_angle, parallax_factor)

    The function needs ``astroquery``. It finds the position of the star as ``get_all_TESS_data`` does (with an astroquery to MAST) and
    takes the *Gaia* DR4 source closest to it within ``radius`` (by default, .02 deg), once the proper motions are taken into account; it
    prints which one it is. If that is not your star, give its DR4 ``source_id`` (a number) as the ``object_name``. A DR3 one works too, as
    ``'Gaia DR3 1457486023639239296'``.

    Each time a star crosses the focal plane of *Gaia*, up to nine CCDs measure its position. By default, this function returns one
    measurement per crossing: the weighted mean of those of the CCDs that *Gaia* used. If ``get_ccds`` is True, it returns the measurements
    of the individual CCDs instead. The likelihood takes these as independent, so an error common to the CCDs of a crossing would make
    the errorbars of a fit too small: we recommend the default (see the astrometry tutorial).

    If ``get_all`` is True, this function returns a dictionary that, in addition to the arrays above,
    has the DR4 ``source_id`` of the star (``'source_id'``), its row in the *Gaia* catalogue (``'catalogue'``: position, parallax, proper
    motion, etc., handy to define priors) and the table with the epoch astrometry as downloaded (``'epoch_astrometry'``). If
    ``save_data`` is True, it will keep the downloaded file (in the current directory).

    If you use these data, follow the credit and citation instructions of *Gaia* DR4.

    .. versionadded:: 2.3.0
    """
    try:
        from astroquery.gaia import Gaia
    except ImportError:
        raise ImportError('Error on using juliet function `get_all_Gaia_data`: astroquery not found. Install it with '
                          '`pip install astroquery`.') from None
    source_id = _find_Gaia_source(object_name, radius)
    # (The data structure is the one in which each crossing is a row, with the measurements of its CCDs.)
    data = Gaia.load_data(ids=[source_id], data_release='Gaia DR4', retrieval_type='EPOCH_ASTROMETRY',
                          data_structure='DATAMODEL_STANDARD', dump_to_file=save_data)
    tables = [table for tables in data.values() for table in tables]
    if len(tables) == 0:
        raise ValueError('Gaia DR4 has no epoch astrometry for source {}.'.format(source_id))
    crossings = tables[0].to_table() if hasattr(tables[0], 'to_table') else tables[0]
    out = _reduce_Gaia_epoch_astrometry(crossings, get_ccds)
    if get_all:
        catalogue = _query_Gaia('SELECT * FROM gaiadr4.gaia_source WHERE source_id = {}'.format(source_id))
        out_dict = {'source_id': source_id, 'catalogue': {name: catalogue[name][0] for name in catalogue.colnames},
                    'epoch_astrometry': crossings}
        return (out_dict,) + out
    return out


# Laws that can be sampled with q1 and q2 (Kipping 2013), or with q1 alone for the linear one:
kipping2013_ld_laws = ['linear', 'quadratic', 'squareroot', 'logarithmic']


def no_kipping2013_message(ld_law):
    return ('The ' + str(ld_law) + ' limb-darkening law has no q1 and q2 parametrization (only the ' +
            ', '.join(kipping2013_ld_laws) + ' ones do). Use ' +
            ('c1, c2, c3 and c4' if ld_law == 'nonlinear' else 'u1 and u2') + ' instead.')


def reverse_ld_coeffs(ld_law, q1, q2):
    if ld_law == 'quadratic':
        coeff1 = 2. * np.sqrt(q1) * q2
        coeff2 = np.sqrt(q1) * (1. - 2. * q2)
    elif ld_law == 'squareroot':
        coeff1 = np.sqrt(q1) * (1. - 2. * q2)
        coeff2 = 2. * np.sqrt(q1) * q2
    elif ld_law == 'logarithmic':
        coeff1 = 1. - np.sqrt(q1) * q2
        coeff2 = 1. - np.sqrt(q1)
    elif ld_law == 'linear':
        return q1, q2
    else:
        raise ValueError(no_kipping2013_message(ld_law))
    return coeff1, coeff2


def reverse_q_coeffs(ld_law, u1, u2):
    if ld_law == 'quadratic':
        q1 = (u1 + u2)**2
        q2 = (u1 / 2.) / (u1 + u2)
    elif ld_law == 'squareroot':
        q1 = (u1 + u2)**2
        q2 = (u2 / 2.) / (u1 + u2)
    elif ld_law == 'logarithmic':
        q1 = (1. - u2)**2
        q2 = (1. - u1) / (1. - u2)
    else:
        raise ValueError(no_kipping2013_message(ld_law))
    return q1, q2


def convert_ld_coeffs(ld_law, coeff1, coeff2):
    if ld_law == 'quadratic':
        q1 = (coeff1 + coeff2)**2
        q2 = coeff1 / (2. * (coeff1 + coeff2))
    elif ld_law == 'squareroot':
        q1 = (coeff1 + coeff2)**2
        q2 = coeff2 / (2. * (coeff1 + coeff2))
    elif ld_law == 'logarithmic':
        q1 = (1 - coeff2)**2
        q2 = (1. - coeff1) / (1. - coeff2)
    else:
        raise ValueError(no_kipping2013_message(ld_law))
    return q1, q2


def reverse_bp(r1, r2, pl, pu):
    return orbits.bp_from_r1r2(np.asarray(r1), np.asarray(r2), pl, pu)


from scipy.stats import gamma, norm, beta, truncnorm, lognorm
import numpy as np

# Prior transforms for nested samplers:
def transform_uniform(x, hyperparameters):
    a, b = hyperparameters
    return a + (b-a)*x

def transform_loguniform(x, hyperparameters):
    a, b = hyperparameters
    la = np.log(a)
    lb = np.log(b)
    return np.exp(la + x * (lb - la))

def transform_normal(x, hyperparameters):
    mu, sigma = hyperparameters
    return norm.ppf(x, loc=mu, scale=sigma)

def transform_beta(x, hyperparameters):
    a, b = hyperparameters
    return beta.ppf(x, a, b)

def transform_exponential(x, hyperparameters):
    """
    The 'exponential' prior is a Gamma distribution of shape hyperparameters (a number, or a list with one number, as from a
    prior file) and scale 1. It is an exponential distribution only for a shape of 1.
    """
    a = np.ravel(hyperparameters)[0]
    return gamma.ppf(x, a)

def transform_truncated_normal(x, hyperparameters):
    mu, sigma, a, b = hyperparameters
    ar, br = (a - mu) / sigma, (b - mu) / sigma
    return truncnorm.ppf(x, ar, br, loc=mu, scale=sigma)

def transform_modifiedjeffreys(x, hyperparameters):
    turn, hi = hyperparameters
    return turn * (np.exp((x + 1e-10) * np.log(hi / turn + 1)) - 1)


# Log-prior evaluations for MCMCs:
def evaluate_uniform(x, hyperparameters):
    a, b = hyperparameters
    if x > a and x < b:
        return np.log(1./(b - a))
    else:
        return -np.inf

def evaluate_loguniform(x, hyperparameters):
    a, b = hyperparameters
    if x > a and x < b:
        la = np.log(a)
        lb = np.log(b)
        return np.log(1./(x * (lb - la)))
    else:
        return -np.inf

def evaluate_normal(x, hyperparameters):
    mu, sigma = hyperparameters
    return norm.logpdf(x, loc=mu, scale=sigma)

def evaluate_beta(x, hyperparameters):
    a, b = hyperparameters
    if x > 0 and x < 1:
        return beta.logpdf(x, a, b)
    else:
        return -np.inf

def evaluate_exponential(x, hyperparameters):
    """The log-density of a Gamma distribution of shape hyperparameters and scale 1 (see transform_exponential)."""

    a = np.ravel(hyperparameters)[0]

    if x > 0:

        return gamma.logpdf(x, a)

    else:

        return -np.inf

def evaluate_truncated_normal(x, hyperparameters):
    mu, sigma, a, b = hyperparameters
    if x > a and x < b:
        ar, br = (a - mu) / sigma, (b - mu) / sigma
        return truncnorm.logpdf(x, ar, br, loc=mu, scale=sigma)
    else:
        return -np.inf

def evaluate_modifiedjeffreys(x, hyperparameters):
    turn, hi = hyperparameters
    if x > 0 and x < hi:
        return np.log(1.) - np.log(x + turn) + np.log(1.) - np.log( np.log( (turn + hi) / turn ) )
    else:
        return -np.inf

def input_error_catcher(t,y,yerr,datatype):
    if datatype == 'lightcurve':
        dname = 'lc'
    else:
        dname = 'rv'
    if (y is None):
        raise Exception('INPUT ERROR: No '+datatype+' data was fed to juliet. \n'+\
                        ' Make sure to pass data (y_'+dname+') and errors (yerr_'+dname+').')
    if (yerr is None):
        raise Exception('INPUT ERROR: No ERRORS (yerr_'+dname+') on the '+datatype+' data were fed to juliet. \n'+\
                        ' Make sure to pass data (y_'+dname+') and errors (yerr_'+dname+')..')


def read_data(fname):
    fin = open(fname, 'r')
    ts = np.array([])
    fs = np.array([])
    ferrs = np.array([])
    instruments = np.array([])
    # Arguments of an optional linear model. This will save the regression matrix "X" in a model of the form X*theta = y, where theta
    # are the coefficients:
    lm_arguments = {}
    # This will save a True or False for each instrument --- True if there are
    # inputs and therefore we want a linear model, False if not:
    lm_boolean = {}
    instrument_names = []
    while True:
        line = fin.readline()
        if line != '':
            all_vals = line.split()
            t, f, ferr, instrument = all_vals[0:4]
            lm_variables = all_vals[4:]
            ts = np.append(ts, np.double(t))
            fs = np.append(fs, np.double(f))
            ferrs = np.append(ferrs, np.double(ferr))
            instruments = np.append(instruments, instrument.split()[0])
            if instrument.split()[0] not in instrument_names:
                instrument_names.append(instrument.split()[0])
                if len(lm_variables) > 0:
                    lm_arguments[instrument.split()[0]] = np.array([])
                    lm_boolean[instrument.split()[0]] = True
                else:
                    lm_boolean[instrument.split()[0]] = False
            if lm_boolean[instrument.split()[0]]:
                if len(lm_arguments[instrument.split()[0]]) == 0:
                    lm_arguments[instrument.split()[0]] = np.array(
                        lm_variables).astype(np.double)
                else:
                    lm_arguments[instrument.split()[0]] = np.vstack((lm_arguments[instrument.split()[0]],\
                                                               np.array(lm_variables).astype(np.double)))
        else:
            break
    # Identify instrument indeces:
    indexes = {}
    for instrument in instrument_names:
        indexes[instrument] = np.where(instruments == instrument)[0]
    return ts, fs, ferrs, instruments, indexes, len(
        instrument_names), instrument_names, lm_boolean, lm_arguments


def readGPeparams(fname):
    fin = open(fname, 'r')
    GPDictionary = {}
    ftime = True
    global_model = False
    while True:
        line = fin.readline()
        if line != '':
            if line[0] != '#':
                vector = line.split()
                variables, instrument = vector[:-1], vector[-1].split()[0]
                if ftime:
                    if instrument == 'rv' or instrument == 'lc':
                        global_model = True
                    else:
                        global_model = False
                    appended_vector = np.double(np.array(variables))
                else:
                    appended_vector = np.double(np.array(variables))

                if ftime:
                    ftime = False
                if instrument in GPDictionary.keys():
                    GPDictionary[instrument] = np.vstack(
                        (GPDictionary[instrument], appended_vector))
                else:
                    GPDictionary[instrument] = {}
                    GPDictionary[instrument] = appended_vector
        else:
            break
    return GPDictionary, global_model


def readpriors(priorname):
    """
    This function takes either a string or a dict and spits out information about the prior. If a string, it
    reads a prior file. If a dict, it assumes the input dictionary has already defined all the variables and
    distributions and simply spits out information about the system (e.g., number of transiting planets, RV
    planets, etc.)
    """
    input_dict = False

    if type(priorname) == str:

        fin = open(priorname)
        priors = {}
        starting_point = {}

    else:

        counter = -1
        priors = priorname
        input_dict = True
        all_parameters = list(priors.keys())
        n_allkeys = len(all_parameters)

    n_transit = 0
    n_rv = 0
    n_params = 0
    numbering_transit = np.array([])
    numbering_rv = np.array([])

    while True:

        if not input_dict:

            line = fin.readline()

        else:

            # Dummy variable so we enter the while:
            line = 'nc'
            counter += 1

        if line != '':

            # Skip comments and blank lines:
            if line.strip() != '' and line[0] != '#':

                if not input_dict:

                    prior_vector = line.split()

                    if len(prior_vector) == 3:

                        parameter, prior_name, vals = prior_vector
                        has_sp = False

                    else:

                        parameter, prior_name, vals, sp = prior_vector
                        has_sp = True

                    parameter = parameter.split()[0]

                    # For retro-compatibility, if parameter is of the form sigma_w_rv_instrument change to
                    # sigma_w_instrument:
                    if parameter[:10] == 'sigma_w_rv':

                        instrument = parameter.split('_')[-1]
                        parameter = 'sigma_w_' + instrument

                    prior_name = prior_name.split()[0]
                    vals = vals.split()[0]
                    priors[parameter] = {}

                    if has_sp:

                        starting_point[parameter] = np.double(sp)

                else:

                    param = all_parameters[counter]
                    parameter, prior_name = param, priors[param]['distribution']

                pvector = parameter.split('_')

                # Check if parameter/planet is from a transiting planet:
                if pvector[0] == 'r1' or pvector[0] == 'b':#'p' or pvector[
                        #0] == 'phi':

                    pnumber = int(pvector[1][1:])
                    numbering_transit = np.append(numbering_transit, pnumber)
                    n_transit += 1

                # Check if parameter/planet is from a RV planet:
                if pvector[0] == 'K':

                    pnumber = int(pvector[1][1:])
                    numbering_rv = np.append(numbering_rv, pnumber)
                    n_rv += 1

                #if parameter == 'r1_p'+str(n_transit+1) or parameter == 'p_p'+str(n_transit+1):
                #    numbering_transit = np.append(numbering_transit,n_transit+1)
                #    n_transit += 1
                #if parameter == 'K_p'+str(n_rv+1):
                #    numbering_rv = np.append(numbering_rv,n_rv+1)
                #    n_rv += 1

                if prior_name.lower() == 'fixed':

                    if not input_dict:

                        priors[parameter]['distribution'] = prior_name.lower()
                        priors[parameter]['hyperparameters'] = np.double(vals)
                        priors[parameter]['cvalue'] = np.double(vals)

                else:

                    n_params += 1

                    if not input_dict:

                        priors[parameter]['distribution'] = prior_name.lower()

                        if priors[parameter]['distribution'] != 'truncatednormal':

                            if priors[parameter]['distribution'] == 'exponential':

                                priors[parameter]['hyperparameters'] = [ np.double(vals) ]

                            else:

                                v1, v2 = vals.split(',')

                                priors[parameter]['hyperparameters'] = [
                                    np.double(v1), np.double(v2)
                                ]

                        else:

                            v1, v2, v3, v4 = vals.split(',')
                            priors[parameter]['hyperparameters'] = [
                                np.double(v1),
                                np.double(v2),
                                np.double(v3),
                                np.double(v4)

                            ]
                        priors[parameter]['cvalue'] = 0.

        else:

            break

        if input_dict:

            if counter == n_allkeys - 1:

                break

    if not input_dict:

        if len(starting_point.keys()) == 0:

            starting_point = None

        return priors, n_transit, n_rv, numbering_transit.astype('int'), numbering_rv.astype('int'), n_params, starting_point

    else:

        return n_transit, n_rv, numbering_transit.astype('int'), numbering_rv.astype('int'), n_params

def get_phases(t, P, t0, phmin=0.5):
    """
    Given input times, a period (or posterior dist of periods)
    and time of transit center (or posterior), returns the
    phase at each time t.
    """
    if type(t) is not float:

        phase = ( (t - np.median(t0)) / np.median(P) ) % 1
        ii = np.where(phase >= phmin)[0]
        phase[ii] = phase[ii] - 1.0
      
    else:
      
        phase = ((t - np.median(t0)) / np.median(P)) % 1
        
        if phase >= 0.5:
            phase = phase - 1.0
            
    return phase


def get_quantiles(dist, alpha=0.68, method='median'):
    """
    get_quantiles function
    DESCRIPTION
        This function returns, in the default case, the parameter median and the error%
        credibility around it. This assumes you give a non-ordered
        distribution of parameters.

        With an even number of samples, the median is the mean of the two central ones. The bounds are the samples
        int(nsamples * alpha / 2 + 1) places above and below the central sample (or samples).

        In juliet < 2.2.11, the median and both bounds were one place too high in the ordered samples when the number
        of samples was even. From 2.2.11, the median is the one numpy.median gives.
    OUTPUTS
        Median of the parameter,upper credibility bound, lower credibility bound
    """
    ordered_dist = dist[np.argsort(dist)]
    param = 0.0
    # Define the number of samples from posterior
    nsamples = len(dist)
    nsamples_at_each_side = int(nsamples * (alpha / 2.) + 1)
    if (method == 'median'):
        med_idx = 0
        if (nsamples % 2 == 0.0):  # Number of points is even
            med_idx_up = int(nsamples / 2.)
            med_idx_down = med_idx_up - 1
            param = (ordered_dist[med_idx_up] + ordered_dist[med_idx_down]) / 2.
            return param,ordered_dist[med_idx_up+nsamples_at_each_side],\
                   ordered_dist[med_idx_down-nsamples_at_each_side]
        else:
            med_idx = int(nsamples / 2.)
            param = ordered_dist[med_idx]
            return param,ordered_dist[med_idx+nsamples_at_each_side],\
                   ordered_dist[med_idx-nsamples_at_each_side]


def bin_data(x, y, n_bin, yerr = None, method = 'median'):
    """
    Bin data in groups of ``n_bin`` consecutive points (sort them by ``x`` first if needed).

    :param x: (array)
        Times or phases.
    :param y: (array)
        Data.
    :param n_bin: (int)
        Number of points in each bin. The last bin has the points that are left, which can be fewer.
    :param yerr: (optional, array)
        Errors on ``y``. If given, the error of a bin is ``sqrt(sum(yerr**2)) / n``, with ``n`` its number of points. If not,
        it is the standard deviation of its points over ``sqrt(n)`` (which is zero for a bin with only one point).
    :param method: (optional, string)
        ``'median'`` (default) or ``'mean'``.

    Returns the binned ``x``, the binned ``y`` and the errors on the binned ``y``.

    .. versionchanged:: 2.2.11
        In juliet < 2.2.11, the last point of every full bin was left out. From 2.2.11, every point is used.
    """
    if method not in ('median', 'mean'):

        raise Exception('Error: method "'+method+'" not recognized --- needs to be "mean" or "median".')

    average = np.median if method == 'median' else np.mean

    x_bins = []
    y_bins = []
    y_err_bins = []

    for i in range(0, len(x), n_bin):

        y_bin = y[i:i + n_bin]

        x_bins.append(average(x[i:i + n_bin]))
        y_bins.append(average(y_bin))

        if yerr is None:

            y_err_bins.append(np.sqrt(np.var(y_bin)) / np.sqrt(len(y_bin)))

        else:

            y_err_bins.append(np.sqrt(np.sum(yerr[i:i + n_bin]**2)) / float(len(y_bin)))

    return np.array(x_bins), np.array(y_bins), np.array(y_err_bins)


def writepp(fout, posteriors, priors):
    """
    Write the table of medians and 68% credibility bands (``posteriors.dat``) to the open file ``fout``, with the quantities
    derived from the parameters: ``p`` and ``b`` from ``r1`` and ``r2`` (with the inclination, ``inc``), ``a`` from ``rho``, and
    ``ecc`` and ``omega`` from their parametrizations.
    """
    samples = posteriors['posterior_samples']

    def value(name):
        """The samples of a free parameter, the value of a fixed one, or None if the fit doesn't have it."""
        if name in samples:
            return samples[name]
        if name in priors:
            return priors[name]['hyperparameters']
        return None

    if 'pu' in posteriors:
        pu = posteriors['pu']
        pl = posteriors['pl']

    fout.write('# {0:18} \t \t {1:12} \t \t {2:12} \t \t {3:12}\n'.format(
        'Parameter Name', 'Median', 'Upper 68 CI', 'Lower 68 CI'))
    for pname in posteriors['posterior_samples'].keys():
        if pname != 'unnamed' and pname != 'loglike':
            val, valup, valdown = get_quantiles(
                posteriors['posterior_samples'][pname])
            usigma = valup - val
            dsigma = val - valdown
            fout.write(
                '{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}\n'.format(
                    pname, val, usigma, dsigma))
            if pname.split('_')[0] == 'r2':
                par, planet = pname.split('_')
                r1 = posteriors['posterior_samples']['r1_' + planet]
                r2 = posteriors['posterior_samples']['r2_' + planet]
                b, p = orbits.bp_from_r1r2(r1, r2, pl, pu)
                val, valup, valdown = get_quantiles(p)
                usigma = valup - val
                dsigma = val - valdown
                fout.write(
                    '{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}\n'.
                    format('p_' + planet, val, usigma, dsigma))
                val, valup, valdown = get_quantiles(b)
                usigma = valup - val
                dsigma = val - valdown
                fout.write(
                    '{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}\n'.
                    format('b_' + planet, val, usigma, dsigma))
                # Calculate inclination (omega in radians here). Any of these parameters can be fixed:
                if value('ecosomega_' + planet) is not None:
                    ecc, omega = orbits.ecc_omega_from_ecosomega(value('ecosomega_' + planet), value('esinomega_' + planet))
                elif value('secosomega_' + planet) is not None:
                    ecc, omega = orbits.ecc_omega_from_secosomega(value('secosomega_' + planet), value('sesinomega_' + planet))
                elif value('ecc_' + planet) is not None and value('omega_' + planet) is not None:
                    ecc = value('ecc_' + planet)
                    omega = value('omega_' + planet) * np.pi / 180.
                else:
                    ecc = 0.
                    omega = np.pi / 2.
                if value('rho') is not None:
                    a = orbits.a_from_rho(value('rho'), value('P_' + planet))
                else:
                    a = value('a_' + planet)
                inc = np.arccos(orbits.cos_inclination(a, b, ecc, omega)) * 180. / np.pi
                val, valup, valdown = get_quantiles(inc)
                usigma = valup - val
                dsigma = val - valdown
                fout.write(
                    '{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}\n'.
                    format('inc_' + planet, val, usigma, dsigma))

            if pname.split('_')[0] == 'P':
                if 'rho' in posteriors['posterior_samples']:
                    par, planet = pname.split('_')
                    a = orbits.a_from_rho(samples['rho'], samples[pname])
                    val, valup, valdown = get_quantiles(a)
                    usigma = valup - val
                    dsigma = val - valdown
                    fout.write(
                        '{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}\n'.
                        format('a_' + planet, val, usigma, dsigma))
            # Eccentricity and omega (in degrees here) from their parametrizations, of which one parameter can be fixed:
            par, planet = pname.split('_')[0], pname.split('_')[-1]
            if par in ('ecosomega', 'secosomega') or \
               (par in ('esinomega', 'sesinomega') and par.replace('sinomega', 'cosomega') + '_' + planet not in samples):
                if par in ('ecosomega', 'esinomega'):
                    ecc, omega = orbits.ecc_omega_from_ecosomega(value('ecosomega_' + planet), value('esinomega_' + planet))
                else:
                    ecc, omega = orbits.ecc_omega_from_secosomega(value('secosomega_' + planet), value('sesinomega_' + planet))
                omega = omega * (180 / np.pi)

                for name, derived in (('ecc_', ecc), ('omega_', omega)):
                    val, valup, valdown = get_quantiles(derived)
                    usigma = valup - val
                    dsigma = val - valdown
                    fout.write(
                        '{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}\n'.
                        format(name + planet, val, usigma, dsigma))
    fout.close()


from astropy.time import Time as APYTime


def convert_time(conv_string, t):
    """
    Convert Julian dates ``t`` between two time scales, given as ``'input->output'`` with astropy's names
    (for example ``'utc->tdb'``).
    """
    input_t, output_t = conv_string.split('->')
    if input_t != output_t:
        tobj = APYTime(t, format='jd', scale=input_t)
        return getattr(tobj, output_t).jd
    else:
        return t


def generate_priors(params, dists, hyperps):
    priors = {}
    for param, dist, hyperp in zip(params, dists, hyperps):
        priors[param] = {}
        priors[param]['distribution'], priors[param][
            'hyperparameters'] = dist, hyperp
    return priors


def read_AIJ_tbl(fname):
    """
    This function reads in an AstroAIJ table and returns a dictionary with all the parameters in numpy arrays.
    """
    fin = open(fname, 'r')
    firstime = True
    out_dict = {}
    while True:
        line = fin.readline()
        if line != '':
            vec = line.split()
            if firstime:
                out_dict['index'] = np.array([])
                for i in range(len(vec)):
                    out_dict[vec[i]] = np.array([])
                firstime = False
                parameter_vector = ['index'] + vec
            else:
                for i in range(len(vec)):
                    try:
                        out_dict[parameter_vector[i]] = np.append(
                            out_dict[parameter_vector[i]], np.double(vec[i]))
                    except:
                        out_dict[parameter_vector[i]] = np.append(
                            out_dict[parameter_vector[i]], np.nan)
        else:
            break
    return out_dict
