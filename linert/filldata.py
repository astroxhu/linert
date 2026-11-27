"""Fill invalid cells in an N-dimensional array by linear interpolation.

This helper is useful for chemistry or temperature arrays that contain zeros
or negative sentinel values outside the region where a species is defined.
"""

import numpy as np
from scipy.interpolate import griddata


def fill_nd_linear(arr, invalid_mask_func=None, method="linear"):
    """Replace invalid values with an interpolant from valid neighbours.

    Parameters
    ----------
    arr : ndarray
        Input array with arbitrary dimensionality.
    invalid_mask_func : callable, optional
        Function that returns a boolean mask of invalid cells.  By default,
        cells with values ``<= 0`` are treated as invalid.
    method : str, optional
        Interpolation method passed to :func:`scipy.interpolate.griddata`.

    Returns
    -------
    ndarray
        Array with the same shape as ``arr`` and invalid cells filled where
        interpolation is possible.  Unfilled edge NaNs are replaced by their
        nearest valid neighbour.
    """
    original_shape = arr.shape

    # Work with a squeezed array so that singleton dimensions (for example a
    # single azimuthal slice) do not create a degenerate interpolation problem.
    data = arr.squeeze().copy()
    if data.ndim == 0:
        return arr

    if invalid_mask_func is None:
        mask = data <= 0
    else:
        mask = invalid_mask_func(data)

    if not np.any(mask):
        return arr

    # Convert array indices into interpolation coordinates.
    coords = np.indices(data.shape)
    points_all = coords.reshape(data.ndim, -1).T

    flat_mask = mask.ravel()
    known_points = points_all[~flat_mask]
    known_values = data.ravel()[~flat_mask]
    target_points = points_all[flat_mask]

    # Linear interpolation needs at least ndim + 1 valid points.
    if len(known_points) < (data.ndim + 1):
        print(
            f"Warning: not enough valid points for "
            f"{data.ndim}D linear interpolation."
        )
        return arr

    try:
        interpolated = griddata(
            known_points,
            known_values,
            target_points,
            method=method,
        )
    except Exception as exc:
        print(f"Interpolation failed: {exc}")
        return arr

    data[mask] = interpolated

    # Edge cells can remain NaN after linear interpolation; fill them with the
    # nearest valid value instead.
    if np.any(np.isnan(data)):
        nan_mask = np.isnan(data)
        target_points_nan = points_all[nan_mask.ravel()]
        fixed_nans = griddata(
            known_points,
            known_values,
            target_points_nan,
            method="nearest",
        )
        data[nan_mask] = fixed_nans

    return data.reshape(original_shape)


if __name__ == "__main__":
    # Small demonstration on a three-dimensional linear field.
    x, y, z = np.indices((5, 5, 5))
    truth = x + y + z

    corrupted = truth.astype(float).copy()
    corrupted[2, 2, 2] = -99
    corrupted[0, 0, 0] = -5
    corrupted[1:3, 4, 4] = 0

    cleaned = fill_nd_linear(corrupted, lambda a: a <= 0)
    print("Original value at [2, 2, 2]:", truth[2, 2, 2])
    print("Corrupted value at [2, 2, 2]:", corrupted[2, 2, 2])
    print("Restored value at [2, 2, 2]:", cleaned[2, 2, 2])
