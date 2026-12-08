"""Export Athena++ snapshots to NumPy arrays for radiative transfer.

The script reads the hydrodynamics snapshot (``out1``) and the matching
chemistry/temperature snapshot (``out2``), converts them to CGS units, and
writes the arrays consumed by ``linert.py`` and ``linert_flux.py`` into
``<dir>/radmc_input/``.

The ``name`` argument is the snapshot prefix *without* the ``.out1`` suffix.
Which files and datasets are read, and which chemical species are exported,
is defined by :mod:`linert.athena_outputs` and can be overridden with
``--config``.
"""

import argparse
import os
import sys

import matplotlib

if "--show" in sys.argv:
    matplotlib.use("macosx" if sys.platform == "darwin" else "TkAgg")
else:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from linert import my_athena_read
from linert.snapshot import Snapshot

parser = argparse.ArgumentParser(
    description="Export Athena++ snapshots and chemistry for line RT."
)
parser.add_argument("dir", type=str, help="Directory containing the snapshots.")
parser.add_argument("name", type=str, help="Snapshot prefix without '.out1'.")
parser.add_argument("step", type=str, help="Snapshot step number.")
parser.add_argument("level", type=int, help="AMR level to read.")
parser.add_argument(
    "--config",
    type=str,
    default=None,
    help="Athena++ output description (default: linert/athena_outputs.py).",
)

parser.add_argument(
    "--verbose",
    action="store_true",
    help="Print the HDF5 reader's diagnostic output (dataset lists, "
         "block ranges).",
)
parser.add_argument(
    "--show",
    action="store_true",
    help="Display the diagnostic figure (otherwise use the Agg backend).",
)
args = parser.parse_args()
my_athena_read.VERBOSE = args.verbose


def _log(*msg, **kwargs):
    """Diagnostics, shown only with --verbose."""
    if args.verbose:
        print(*msg, **kwargs)

directory = args.dir
name = args.name
step = args.step
level = args.level

snap = Snapshot(directory, name, step, config=args.config)
namehdf5 = snap.filename("hydro")
namehdf5b = snap.filename("chemistry")

mag=False
addrot=False
SCALING=1.

c=2.997e10
e=4.80321e-10 # CGS electron charge
G=6.674e-8
k_B=1.38064852e-16 #cgs
MSUN=1.98e33
TUNIT=5022635.6
TUNIT=31556926.#/2/np.pi*SCALING**1.5
LUNIT=1.49597871e13*SCALING
mu=2.4
M_P=1.6726219e-24
dslope=-2.2218
tslope=-0.57
rho0=M_P #4.8e12*(10.**(-dslope))*M_P*SCALING**(dslope)
PUNIT=rho0*(LUNIT/TUNIT)**2
magunit=(4.*np.pi*PUNIT)**0.5
TempUNIT = (LUNIT/TUNIT)**2*mu*M_P/k_B*SCALING**(1+tslope)

vol_func = lambda rm,rp,thetam,thetap,phim,phip: \
            1.0/3.0*(rp**3-rm**3) * abs(np.cos(thetam)-np.cos(thetap)) * (phip-phim)

RHOUNIT=rho0

sigmaunit=RHOUNIT*LUNIT
omega0=10**-1.5
rH = 10.*(0.001/3)**(1./3.)
pl_coor=(-10.,0.)

# Spatial box requested from the AMR snapshot: full radial, polar, azimuthal
# domain.  Adjust the radial range if the simulation is larger than 1000 AU.
box = [[0, 1000], [0.0, np.pi], [0.0, 2.0 * np.pi]]

data0 = my_athena_read.readhdf5refbox(
    namehdf5, box, level=level, save=False, subsample=True
)
data1 = data0
output_dir = f"{directory}/radmc_input"

if mag:
  Bcc1=data1[snap.dataset("bfield1")]
  Bcc2=data1[snap.dataset("bfield2")]
  Bcc3=data1[snap.dataset("bfield3")]

  np.save(output_dir+'/Bcc1'+step+'.npy',Bcc1)
  np.save(output_dir+'/Bcc2'+step+'.npy',Bcc2)
  np.save(output_dir+'/Bcc3'+step+'.npy',Bcc3)

x1f = data1[snap.dataset("x1")][:]*SCALING
x2f = data1[snap.dataset("x2")][:]
x3f = data1[snap.dataset("x3")][:]
_log("x2f step",x2f[1]-x2f[0])
_log("x3f",x3f)
x1c = np.sqrt(x1f[1:]*x1f[:-1])
x2c = 0.5*(x2f[1:]+x2f[:-1])
x3c = 0.5*(x3f[1:]+x3f[:-1])
nx1=len(x1c)
nx2=len(x2c)
nx3=len(x3c)

if nx3==1:
  phii = np.array([0.,np.pi*2]) # axis symmetry
else:
  phii = x3f

r_gridf,theta_gridf = np.meshgrid(x1f, x2f)

x_gridf = r_gridf * np.sin(theta_gridf)
y_gridf = r_gridf * np.cos(theta_gridf)

idxmid=np.argmin(abs(x2c-np.pi/2))

if addrot:
  for k in range(nx3):
    for j in range(nx2):
      for i in range(nx1):
        R=x1c[i]*np.sin(x2c[j])/SCALING
        data1[snap.dataset("velocity3")][k,j,i]+=omega0*R

# Ensure the output directory exists.
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

rho=data1[snap.dataset("density")]*RHOUNIT

mass_tot=0.
for i in range(nx1):
  x1m=x1f[i]*LUNIT
  x1p=x1f[i+1]*LUNIT
  for j in range(nx2):
    x2m=x2f[j]
    x2p=x2f[j+1]
    for k in range(nx3):
      x3m=phii[k]
      x3p=phii[k+1]
      vol = vol_func(x1m, x1p, x2m, x2p, x3m, x3p)
      mass_tot+=vol*rho[k,j,i]

if abs(x2f[-1]-np.pi/2)<0.01:
  mass_tot *=2
print('mass_tot',mass_tot, " mass in msun", mass_tot/MSUN)




vel1=data1[snap.dataset("velocity1")]*LUNIT/TUNIT
vel2=data1[snap.dataset("velocity2")]*LUNIT/TUNIT
vel3=data1[snap.dataset("velocity3")]*LUNIT/TUNIT

#T=data1['press']/data1[snap.dataset("density")]*TempUNIT
data2 = my_athena_read.readhdf5refbox(namehdf5b,box,level=level,save=False,subsample=True)
T=data2[snap.dataset("temperature")]
np.save(output_dir+'/x1f.npy',x1f)
np.save(output_dir+'/x2f.npy',x2f)
np.save(output_dir+'/x3f.npy',x3f)
np.save(output_dir+'/T'+step+'.npy',T)
np.save(output_dir+'/rho'+step+'.npy',rho)
np.save(output_dir+'/vel1'+step+'.npy',vel1)
np.save(output_dir+'/vel2'+step+'.npy',vel2)
np.save(output_dir+'/vel3'+step+'.npy',vel3)
for out_name, dataset in snap.species().items():
    np.save(output_dir + '/' + out_name + step + '.npy', data2[dataset])


rhomid1d=np.mean(rho[:,idxmid,:],axis=0)
Tmid1d=np.mean(T[:,idxmid,:],axis=0)
vel3mid1d=np.mean(vel3[:,idxmid,:],axis=0)


fig=plt.figure(figsize=(9,7))
ax=plt.subplot(321)
ax.plot(x1c,rhomid1d)
ax=plt.subplot(323)
ax.plot(x1c,vel3mid1d)
ax=plt.subplot(325)
ax.plot(x1c,Tmid1d)
ax=plt.subplot(326)
im=ax.pcolormesh(x_gridf,y_gridf,np.mean(T,axis=0))
plt.colorbar(im)
if mag:
  bcc1=vel3
  ax=plt.subplot(322)
  im=ax.pcolormesh(x_gridf,y_gridf,np.mean(bcc1,axis=0),cmap='turbo')
  plt.colorbar(im)


plt.show()

r0=10
mu=2.3
T1=305*r0**-0.57
hr0=np.sqrt(T1*k_B/mu/M_P)/np.sqrt(G*MSUN/r0/LUNIT)
_log('quick hr0 calc',hr0,T1)
