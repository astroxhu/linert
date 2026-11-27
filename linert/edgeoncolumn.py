"""Line-of-sight sampling of spherical simulation grids.

The routines in this module project scalar and vector fields from the
simulation frame onto an observer-oriented image grid. Coordinates follow
the RADMC-3D viewing convention:

* ``incl`` tilts the disk relative to the line of sight
  (0 deg = face-on, 90 deg = edge-on),
* ``phi`` rotates the observer about the disk axis,
* ``posang`` rotates the resulting image plane.

Cells along each ray are distributed on a geometrically refined grid so that
the dense disk interior and the tenuous envelope are both sampled efficiently.
All routines are compiled with Numba; ``prange`` parallelises over image
pixels. Simulation units are converted by the caller before or after sampling.
"""

import numpy as np
from numba import njit, prange

from .grid import (
    cartesian_to_spherical,
    find_left_njit,
    vector_spherical_to_cartesian,
)

@njit
def getlogidx(rf,r0):
  """Return the logarithmic radial cell index containing ``r0``.

  The radial grid is assumed to be logarithmically spaced. Points outside
  the grid are clamped to the nearest boundary and flagged as ``"out"``.
  """
  flag='in'
  nr=len(rf)-1
  dlogr = (np.log(rf[-1]) - np.log(rf[0]))/nr
  i = (np.log(r0)-np.log(rf[0]))/dlogr
  if r0>rf[-1]:
    flag = 'out'
    i=nr
  elif r0<rf[0]:
    flag = 'out'
    i=0
  #print(flag,i,r0,rf[-1])
  return flag,int(np.floor(i))


@njit(parallel=True)
def sph_edge_column(data,rf,thetaf,phif,Ny=100):
  """Integrate a scalar field along constant-theta/phi rays.

  Parameters
  ----------
  data : ndarray
      Scalar field with shape ``(n_phi, n_theta, n_r)``.
  rf, thetaf, phif : ndarray
      Simulation face coordinates.
  Ny : int
      Number of samples along each ray.

  Returns
  -------
  data2d : ndarray
      Integrated quantity per ``(theta, r)`` cell.
  data3d : ndarray
      Sampled values with shape ``(Ny, n_theta, n_r)``.
  ygridf : ndarray
      Ray cell boundaries with shape ``(Ny + 1, n_theta, n_r)``.
  """
  symmetric=False
  r=np.sqrt(rf[1:]*rf[:-1])
  theta=(thetaf[1:]+thetaf[:-1])/2
  phi=(phif[1:]+phif[:-1])/2
  
  nx1=len(r)
  nx2=len(theta)
  nx3=len(phi)
  if nx3 == 1:
    symmetric=True
  data2d = np.zeros((nx2, nx1))
  data3d = np.zeros((Ny,nx2, nx1))
  ygridf = np.zeros((Ny+1,nx2, nx1))
  for j in prange(nx2):
    th0=theta[j]
    sinth0=np.sin(th0)
    costh0=np.cos(th0)
    for i in prange(nx1):
      r0=r[i]
      x0=r0*sinth0
      z0=r0*costh0
      ymin=0
      ymax=np.sqrt(max(r[-1]**2-x0**2-z0**2,0))
      dy = (ymax-ymin)/Ny
      col=0.
      ygridf[0,j,i]=ymin
      for l in range(Ny):
        y0=ymin+dy*(l+0.5)
        ygridf[l+1,j,i]=y0+0.5*dy
        r1,th1,ph1=cartesian_to_spherical(x0,y0,z0) 
        
        flag,i1 = getlogidx(rf,r1)
        flag,j1 = find_left_njit(thetaf,th1)
        #print('sph coord',r1,th1,ph1)
        if symmetric:
          value = data[0,j1,i1]
        else:
          flag,k1 = find_left_njit(phif,ph1)
          value = data[k1,j1,i1]
        col +=  value*dy
        data3d[l,j,i] = value
      #print('col',col,value,dy)
      data2d[j,i] = col
  return data2d, data3d, ygridf


def sph_los(vr,vtheta,vphi,rf,thetaf,phif,Ny=100):
  """Project a spherical velocity field onto constant-theta/phi rays.

  This is a legacy serial helper kept for comparison with
  :func:`sph_los_vector`; the production path uses the Numba-parallel
  samplers below.

  Returns
  -------
  data3d : ndarray
      Line-of-sight velocity component with shape ``(Ny, n_theta, n_r)``.
  """
  symmetric=False
  r=np.sqrt(rf[1:]*rf[:-1])
  theta=(thetaf[1:]+thetaf[:-1])/2
  phi=(phif[1:]+phif[:-1])/2
 
  r_arr=r[None,None,:] 
  theta_arr=theta[None,:,None] 
  phi_arr=phi[:,None,None] 
  nx1=len(r)
  nx2=len(theta)
  nx3=len(phi)

  vx,vy,vz = vector_spherical_to_cartesian(vr,vtheta,vphi,r_arr,theta_arr,phi_arr)
  if nx3 == 1:
    symmetric=True
  data3d = np.zeros((Ny,nx2, nx1))
  ygridf = np.zeros((Ny+1,nx2, nx1))
  for j in range(nx2):
    th0=theta[j]
    sinth0=np.sin(th0)
    costh0=np.cos(th0)
    for i in range(nx1):
      r0=r[i]
      x0=r0*sinth0
      z0=r0*costh0
      ymin=0
      ymax=np.sqrt(max(r[-1]**2-x0**2-z0**2,0))
      dy = (ymax-ymin)/Ny
      ygridf[0,j,i]=ymin
      for l in range(Ny):
        y0=ymin+dy*(l+0.5)
        ygridf[l+1,j,i]=y0+0.5*dy
        r1,th1,ph1=cartesian_to_spherical(x0,y0,z0) 
        
        flag,i1 = getlogidx(rf,r1)
        flag,j1 = find_left_njit(thetaf,th1)
        #print('sph coord',r1,th1,ph1)
        if symmetric:
          vx0 = vx[0,j1,i1]
          vy0 = vy[0,j1,i1]
          vz0 = vz[0,j1,i1]
        else:
          flag,k1 = find_left_njit(phif,ph1)
          vx0 = vx[k1,j1,i1]
          vy0 = vy[k1,j1,i1]
          vz0 = vz[k1,j1,i1]
        
        data3d[l,j,i] = vy0
  return data3d

@njit
def rotate_to_observer(x, y, z, incl, phi, theta):
    """Rotate model coordinates into the observer frame.

    Parameters
    ----------
    x, y, z : array-like
        Cartesian model coordinates.
    incl, phi, theta : float
        Inclination, azimuth, and image position angle in degrees.

    Returns
    -------
    rx, ry, rz : ndarray
        Coordinates in the observer frame.
    """
    # Convert degrees to radians
    i = np.radians(incl)
    p = np.radians(phi)
    t = np.radians(theta)

    # 1. Rotation around z-axis by phi
    # RADMC-3D: phi is a clockwise rotation of the observer around the +z axis.
    # This corresponds to a counter-clockwise rotation of the object.
    R_phi = np.array([
        [ np.cos(p), -np.sin(p), 0.],
        [ np.sin(p),  np.cos(p), 0.],
        [ 0.,         0.,        1.]
    ], dtype=np.float64)

    # 2. Rotation around x-axis by incl (NOT y-axis)
    # RADMC-3D: incl=90, phi=0 puts observer at the negative y-axis.
    # A rotation around the x-axis achieves this mapping.
    R_incl = np.array([
        [ 1.,         0.,        0.],
        [ 0.,  np.cos(i), np.sin(i)],
        [ 0., -np.sin(i), np.cos(i)]
    ], dtype=np.float64)

    # 3. Rotation around z'-axis by theta (posang)
    # RADMC-3D: Positive posang rotates the camera clockwise, 
    # meaning the object rotates counter-clockwise in the image plane.
    R_theta = np.array([
        [ np.cos(t), -np.sin(t), 0.],
        [ np.sin(t),  np.cos(t), 0.],
        [ 0.,         0.,        1.]
    ], dtype=np.float64)
 
    # Forward model -> observer rotation.  The position-angle rotation is
    # applied last because it acts in the image plane.
    R = R_theta @ R_incl @ R_phi
    # Use explicit math instead of @ to avoid list/array conversion issues
    rx = x * R[0,0] + y * R[0,1] + z * R[0,2]
    ry = x * R[1,0] + y * R[1,1] + z * R[1,2]
    rz = x * R[2,0] + y * R[2,1] + z * R[2,2]
    
    return rx,ry,rz 

@njit
def rotate_from_observer(incl, phi, posang):
    """Build the observer -> model rotation matrix.

    The returned matrix is the inverse of the forward rotation implemented in
    :func:`rotate_to_observer`.  It is used to map every point on the
    observer-oriented image grid back to simulation coordinates.

    Parameters
    ----------
    incl, phi, posang : float
        Inclination, azimuth, and image position angle in degrees.

    Returns
    -------
    R_inv : ndarray
        3x3 observer-to-model rotation matrix.
    """
    # Convert degrees to radians
    i = np.radians(incl)
    p = np.radians(phi)
    t = np.radians(posang)

    # 1. Inverse of posang rotation (Transpose of R_theta)
    # Undo the image plane rotation first
    R_posang_inv = np.array([
        [ np.cos(t),  np.sin(t), 0.],
        [-np.sin(t),  np.cos(t), 0.],
        [ 0.,         0.,        1.]
    ], dtype=np.float64)

    # 2. Inverse of inclination rotation (Transpose of R_incl)
    # Undo the tilt around the x-axis
    R_incl_inv = np.array([
        [ 1.,         0.,         0.],
        [ 0.,  np.cos(i), -np.sin(i)],
        [ 0.,  np.sin(i),  np.cos(i)]
    ], dtype=np.float64)

    # 3. Inverse of phi rotation (Transpose of R_phi)
    # Undo the azimuthal rotation around the z-axis
    R_phi_inv = np.array([
        [ np.cos(p),  np.sin(p), 0.],
        [-np.sin(p),  np.cos(p), 0.],
        [ 0.,         0.,        1.]
    ], dtype=np.float64)
   
    # Inverse of R_theta @ R_incl @ R_phi.  Because each factor is a
    # rotation, the inverse is the product of the transposes in reverse order.
    R_inv = R_phi_inv @ R_incl_inv @ R_posang_inv

    return R_inv

@njit
def create_geometric_grid(zmin, zmax, Nz, zfac):
    """Create a symmetric grid with geometric spacing away from z = 0.

    The grid contains ``Nz`` cells and ``Nz + 1`` faces.  ``zfac`` is the
    ratio between the largest and smallest positive cell width.  This resolves
    the dense disk midplane while keeping the number of envelope cells small.
    """
    if Nz % 2 != 0:
        raise ValueError("Nz must be even for a symmetric grid around 0.")

    N = Nz // 2
    r = zfac**(1.0 / (N - 1))

    d = zmax * (r - 1) / (r**N - 1)

    dz_steps = d * (r**np.arange(N))
    z_positive = np.cumsum(dz_steps)
    #z_positive = np.insert(z_positive, 0, 0.0)
    zero_arr = np.array([0.0]) 
    z_positive = np.concatenate((zero_arr, z_positive))
    z_negative = -z_positive[::-1]
    
    zgridf = np.concatenate((z_negative[:-1], z_positive))
    
    return zgridf




@njit(parallel=True)
def sph_los_scalar(data,rf,thetaf,phif,Nz=200,zfac=5.,npix=200,halfwidth=200,incl=0.,phi=0.,posang=0.):
  """Project a scalar field onto an observer-oriented image grid.

  Each image pixel is sampled along a ray that passes through the simulation
  domain, and the local value is stored in a 3D cube for the radiative
  transfer step.

  Parameters
  ----------
  data : ndarray
      Scalar field with shape ``(n_phi, n_theta, n_r)``.
  rf, thetaf, phif : ndarray
      Simulation face coordinates.
  Nz : int
      Number of cells along each ray.
  zfac : float
      Ratio of the largest to smallest ray-cell width.
  npix : int
      Number of image pixels per side.
  halfwidth : float
      Half-width of the image in simulation length units.
  incl, phi, posang : float
      Viewing angles in degrees (RADMC-3D convention).

  Returns
  -------
  data2d : ndarray
      Column-integrated values with shape ``(npix, npix)``.
  data3d : ndarray
      Sampled values with shape ``(Nz, npix, npix)``.
  zgridf : ndarray
      Ray cell faces with shape ``(Nz + 1, npix, npix)``.
  xpix, ypix : ndarray
      Image-plane coordinates in simulation length units.
  """
  symmetric=False
  halfdisk = False
  r1d=np.sqrt(rf[1:]*rf[:-1])
  theta1d=(thetaf[1:]+thetaf[:-1])/2
  phi1d=(phif[1:]+phif[:-1])/2
  
  R = rotate_from_observer(incl, phi, posang)

  nx1=len(r1d)
  nx2=len(theta1d)
  nx3=len(phi1d)
  if nx3 == 1:
    symmetric=True
  if thetaf[-1]<np.pi/2+1e-4:
    halfdisk = True
  data2d = np.zeros((npix, npix))
  data3d = np.zeros((Nz,npix, npix))
  zgridf = np.zeros((Nz+1,npix, npix))
  dx=2*halfwidth/npix
  xpix=np.linspace(-halfwidth+dx/2,halfwidth-dx/2,npix)
  ypix=xpix
  
  zmin=-r1d[-1]
  zmax=r1d[-1]
  zgridf1d = create_geometric_grid(zmin, zmax, Nz, zfac)
  
  for j in prange(npix):
    y0=-halfwidth+dx*(j+0.5)
    for i in prange(npix):
      x0=-halfwidth+dx*(i+0.5)
      
      col=0.
      zgridf[:,j,i]=zgridf1d
      for l in range(Nz):
        z0=(zgridf1d[l]+zgridf1d[l+1])*0.5
        dz=zgridf1d[l+1]-zgridf1d[l]

        # Map the observer-frame sample point back to the model frame.
        x1 = x0 * R[0,0] + y0 * R[0,1] + z0 * R[0,2]
        y1 = x0 * R[1,0] + y0 * R[1,1] + z0 * R[1,2]
        z1 = x0 * R[2,0] + y0 * R[2,1] + z0 * R[2,2]

        if halfdisk:
          z1=abs(z1) 
        
        r1,th1,ph1=cartesian_to_spherical(x1,y1,z1)

        flag1,i1 = getlogidx(rf,r1)
        flag2,j1 = find_left_njit(thetaf,th1)

        # Rays that leave the simulation domain contribute zero emission.
        if flag1 == 'out' or flag2 == 'out':
          value = 1e-30
        elif symmetric:
          value = data[0,j1,i1]
        else:
          flag,k1 = find_left_njit(phif,ph1)
          value = data[k1,j1,i1]

        col += value*dz
        data3d[l,j,i] = value
      data2d[j,i] = col
  return data2d, data3d, zgridf,xpix,ypix




@njit(parallel=True)
def sph_los_vector(data,rf,thetaf,phif,Nz=200,zfac=5.,npix=200,halfwidth=200,incl=0.,phi=0.,posang=0.):
  """Project a spherical velocity field onto the line of sight.

  ``data[0]``, ``data[1]``, and ``data[2]`` must contain the radial, polar,
  and azimuthal velocity components.  The returned cube has shape
  ``(Nz, npix, npix)`` and contains the line-of-sight velocity in the same
  units as the input velocities.
  """
  symmetric=False
  halfdisk=False
  flip=1
  r1d=np.sqrt(rf[1:]*rf[:-1])
  theta1d=(thetaf[1:]+thetaf[:-1])/2
  phi1d=(phif[1:]+phif[:-1])/2
  i_obs = np.radians(incl)
  p_obs = np.radians(phi)
  
  R = rotate_from_observer(incl, phi, posang)


  nx1=len(r1d)
  nx2=len(theta1d)
  nx3=len(phi1d)
  if nx3 == 1:
    symmetric=True
    phi1d[0]=0.
  if thetaf[-1]<np.pi/2+1e-4:
    halfdisk = True
  r3d=r1d[None,None,:]
  theta3d=theta1d[None,:,None]
  phi3d=phi1d[:,None,None]

  vr,vtheta,vphi = data[0],data[1],data[2]
  vx,vy,vz = vector_spherical_to_cartesian(vr,vtheta,vphi,r3d,theta3d,phi3d)
  data2d = np.zeros((npix, npix))
  data3d = np.zeros((Nz,npix, npix))
  zgridf = np.zeros((Nz+1,npix, npix))
  dx=2*halfwidth/npix
  xpix=np.linspace(-halfwidth+dx/2,halfwidth-dx/2,npix)
  ypix=xpix
  
  zmin=-r1d[-1]
  zmax=r1d[-1]
  zgridf1d = create_geometric_grid(zmin, zmax, Nz, zfac)

  for j in prange(npix):
    y0=-halfwidth+dx*(j+0.5)
    for i in prange(npix):
      x0=-halfwidth+dx*(i+0.5)
      
      col=0.
      zgridf[:,j,i]=zgridf1d

      for l in range(Nz):
        z0=(zgridf1d[l]+zgridf1d[l+1])*0.5

        # Map the observer-frame sample point back to the model frame.
        x1 = x0 * R[0,0] + y0 * R[0,1] + z0 * R[0,2]
        y1 = x0 * R[1,0] + y0 * R[1,1] + z0 * R[1,2]
        z1 = x0 * R[2,0] + y0 * R[2,1] + z0 * R[2,2]
        
        if halfdisk:
          if z1<0.:
            flip=-1.
            z1*=-1 
          else:
            flip=1
        
        r1,th1,ph1=cartesian_to_spherical(x1,y1,z1)

        flag1,i1 = getlogidx(rf,r1)
        flag2,j1 = find_left_njit(thetaf,th1)

        if flag1 == 'out' or flag2 == 'out':
          value = 1e-30
        elif symmetric:
          # Cartesian components sampled on the axisymmetric grid.
          v_R = vx[0, j1, i1]
          v_phi = vy[0, j1, i1]
          v_Z = flip * vz[0, j1, i1]

          # Project the local velocity onto the observer line of sight.
          value = (
             v_R * np.sin(i_obs) * np.sin(ph1 + p_obs)
            + v_phi * np.sin(i_obs) * np.cos(ph1 + p_obs)
            - v_Z * np.cos(i_obs)
            )
        else:
          flag,k1 = find_left_njit(phif,ph1)
          value = vy[k1,j1,i1]

        data3d[l,j,i] = value
      data2d[j,i] = col
  return data3d




