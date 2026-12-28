"""
One engine for the orbits of the transits, the eclipses, the phase curves, the radial velocities and the astrometry.

juliet's models don't use it yet: see docs/dev/refactoring/orbit_engine.md. It imports nothing from the rest of juliet.

There are two versions, which take and give the same: one in C, and one in NumPy for the computers where the first one
couldn't be compiled when juliet was installed. juliet.engine.compiled is True if the one in use is the one in C.
"""
try:
    from . import _c as _version
    compiled = True
except ImportError:
    from . import _numpy as _version
    compiled = False

__all__ = ['direction_of_motion', 'in_plane', 'kepler', 'light_travel_delay', 'phase_angle', 'positions',
           'radial_velocity', 'separations', 'time_to_eclipse']

direction_of_motion = _version.direction_of_motion
in_plane = _version.in_plane
kepler = _version.kepler
light_travel_delay = _version.light_travel_delay
phase_angle = _version.phase_angle
positions = _version.positions
radial_velocity = _version.radial_velocity
separations = _version.separations
time_to_eclipse = _version.time_to_eclipse
