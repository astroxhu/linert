"""Small spherical-grid helpers used by the line-of-sight sampler.

Only the routines required by ``edgeoncolumn`` and ``pygetgassig`` are kept
here, so the repository does not need to vendor the full legacy ``tools``
module.
"""

import numpy as np
from numba import njit


@njit
def find_left_njit(array0, value):
    """Return the index of the cell that contains ``value``.

    Parameters
    ----------
    array0 : ndarray
        Monotonic cell-face array. It may be increasing or decreasing.
    value : float
        Coordinate to locate.

    Returns
    -------
    flag : str
        ``"in"`` if ``value`` lies inside the array, otherwise ``"out"``.
    index : int
        Index of the cell whose left face precedes ``value``. For points
        outside the grid the nearest valid cell index is returned.
    """
    flag = "in"

    # Work with an increasing copy so that ``searchsorted`` can be used.
    if array0[0] > array0[1]:
        array = np.flip(array0)
    else:
        array = array0

    if value <= array[0]:
        flag = "out"
        return flag, 0
    elif value > array[-2]:
        flag = "out"
        return flag, len(array) - 3

    ind = np.searchsorted(array, value, side="left")

    # Convert the index back to the original (possibly decreasing) ordering.
    if array0[0] > array0[1]:
        ind = np.searchsorted(array, value, side="right")
        ind = len(array) - ind - 1

    return flag, ind - 1


def find_left(array0, value):
    """Python wrapper around :func:`find_left_njit` for non-compiled callers."""
    return find_left_njit(np.asarray(array0), value)


@njit
def cartesian_to_spherical(x, y, z, center=(0.0, 0.0, 0.0)):
    """Convert Cartesian coordinates to spherical coordinates.

    The polar angle ``theta`` is measured from the +z axis and the azimuth
    ``phi`` is returned in the range [0, 2*pi).
    """
    x_rel = x - center[0]
    y_rel = y - center[1]
    z_rel = z - center[2]

    r = np.sqrt(x_rel**2 + y_rel**2 + z_rel**2)
    theta = np.arccos(z_rel / r)
    phi = np.arctan2(y_rel, x_rel)

    if phi < 0.0:
        phi += 2.0 * np.pi

    return r, theta, phi


@njit
def vector_spherical_to_cartesian(vr, vtheta, vphi, r, theta, phi):
    """Rotate a vector from spherical to Cartesian components.

    ``r`` is accepted for API symmetry but is not needed by the rotation.
    All other arguments may be scalars or arrays with broadcastable shapes.
    """
    vx = (
        np.sin(theta) * np.cos(phi) * vr
        + np.cos(theta) * np.cos(phi) * vtheta
        - np.sin(phi) * vphi
    )
    vy = (
        np.sin(theta) * np.sin(phi) * vr
        + np.cos(theta) * np.sin(phi) * vtheta
        + np.cos(phi) * vphi
    )
    vz = np.cos(theta) * vr - np.sin(theta) * vtheta

    return vx, vy, vz


def thetaintegR(data, r, rf, theta, thetaf, theta1, theta2):
    """Integrate a meridional field along cylinders of constant radius.

    This is used by ``pygetgassig.py`` to build surface-density profiles.
    ``data`` is indexed as ``data[theta_index, r_index]`` and is interpolated
    onto cylindrical radius ``R = r / sin(theta)`` before the vertical
    integral is accumulated.
    """
    temp = np.zeros(len(r))

    for i in range(len(r)):
        for j in range(len(theta)):
            cylindrical_radius = r[i] / np.sin(theta[j])
            flag, ind = find_left(rf, cylindrical_radius)

            if flag == "in" and (theta[j] > theta1 and theta[j] < theta2):
                # Vertical path element in the spherical grid.
                dz = np.fabs(
                    r[ind] / np.tan(thetaf[j] + 1.0e-5)
                    - r[ind] / np.tan(thetaf[j + 1] + 1.0e-5)
                )
                temp[i] += data[j, ind] * dz

    return temp
