#!/usr/bin/env python3
"""Extract and fit the gas surface-density profile of a simulation.

The script integrates a chosen Athena++ variable over the disk vertical
extent, converts the result to a surface density, and fits simple power-law
and tapered profiles.  It is an auxiliary diagnostic; the radiative-transfer
drivers do not depend on it.
"""

import argparse
import sys

import matplotlib

if "--show" in sys.argv:
    matplotlib.use("macosx" if sys.platform == "darwin" else "TkAgg")
else:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from linert import my_athena_read
from linert.snapshot import Snapshot
from linert.grid import thetaintegR

parser = argparse.ArgumentParser(
    description="Extract and fit a simulation surface-density profile."
)
parser.add_argument("dir", type=str, help="Directory containing the snapshot.")
parser.add_argument("name", type=str,
                    help="Snapshot prefix, without '.out1' (e.g. 'tq').")
parser.add_argument("step", type=str, help="Snapshot step number.")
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
parser.add_argument("var", type=str, help="Variable to integrate, e.g. 'rho'.")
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
var = args.var

mag_on=False

loaddir=False
#loaddir='CR1e-17LRGr-6COPHd10eV300'

G=6.6743e-8
LUNIT=1.49597871e13
Msun=1.989e33 #cgs
M_P=1.6726219e-24
k_B=1.38064852e-16 #cgs
mu=2.4
hr=0.03
RHOUNIT=500./(1.0*hr)/np.sqrt(2.*np.pi)/LUNIT
RHOUNIT=M_P
T0=28.5
q=-0.59
p=-2.21
n=1
R0=80

def T_f(R,T0=28.5,Rc=80,q=-0.59):
  return T0*(R/Rc)**q

def rho_f(R,rho0=2.09e10*M_P,Rc=80,p=-2.21,n=1):
  return rho0*(R/Rc)**p*np.exp(-(R/Rc)**n)

def sig_f(R,sigmac=1.,Rc=80.,gam=1.):
  return sigmac*(R/Rc)**(-gam)*np.exp(-(R/Rc)**(2-gam))

snap = Snapshot(directory, name, step, config=args.config)
data1 = snap.data("hydro")
if loaddir:
  data10 = Snapshot(loaddir, name, step, config=args.config).data("hydro")

# Native float64: the njit helpers do not accept big-endian HDF5 arrays.
x1f, x2f, x3f = (np.asarray(a, dtype=np.float64) for a in snap.grid())
_log('x2f-pi/2',x2f-np.pi/2)
x1c = np.sqrt(x1f[:-1]*x1f[1:])
x2c = 0.5*(x2f[:-1]+x2f[1:])
x3c = 0.5*(x3f[:-1]+x3f[1:])

#np.save('x1f.npy',x1f)
#np.save('x2f.npy',x2f)
#np.save('x3f.npy',x3f)

#np.save('x1c.npy',x1c)

r = x1c
_log('r', r)
_log('sigunit',RHOUNIT*LUNIT)
theta = x2c
phi = x3c
nx1 = len(r)
nx2 = len(theta)
nx3 = len(phi)

vkep=np.sqrt(G*Msun/r/LUNIT)

idxmid=np.argmin(abs(x2c-np.pi/2))
halfd=1
wb1=np.pi/2.-2
wb2=np.pi/2.

#sigma = thetaintegR(np.mean(data1['rho'],axis=0),x1c,x1f,x2c,x2f,wb1,wb2)
ncol = thetaintegR(np.mean(np.asarray(data1[var], dtype=np.float64),axis=0),
                   x1c,x1f,x2c,x2f,wb1,wb2)
sigma=2*ncol #half disk
if loaddir:
  sigma0 = thetaintegR(np.mean(np.asarray(data10['rho'], dtype=np.float64),axis=0),
                       x1c,x1f,x2c,x2f,wb1,wb2)
  sigma0*=2 #half disk


z=np.polyfit(np.log(x1c[10:-10]),np.log(sigma[10:-10]*RHOUNIT*LUNIT),1)
#z=np.polyfit(np.log(x1c[1:10]),np.log(sigma[1:10]*RHOUNIT*LUNIT),1)
print('sig poly fit params',z)

sig0=np.exp(6.72683085)*x1c**-1.24999991
sig0=np.exp(5.51628088)*x1c**-0.96501483
sig0=np.exp(6.39777681)*x1c**(-1.0092753)
sig0=np.exp(6.98637202)*x1c**(-1.17639759)

fig=plt.figure(figsize=(10,5))
ax1 = fig.add_subplot(131)
#ax1.plot(x1c,sigma*RHOUNIT*LUNIT,label='simulation')
#ax1.plot(x1c,sig0,label='power law fit')
ax1.plot(x1c,ncol*LUNIT)
ax1.set_yscale('log')
#ax1.set_xscale('log')
ax1.set_ylim(bottom=max(ncol*LUNIT)/1e4)
ax1.set_ylim(bottom=1e13)
if loaddir:
  ax1.plot(x1c,sigma0*RHOUNIT*LUNIT)
#ax1.plot(x1c,sig_f(x1c))
ax1.legend()

ax2 = fig.add_subplot(132)
ax2.plot(x1c,sigma*RHOUNIT*LUNIT/sig_f(x1c))
ax2.set_yscale('log')
#ax2.set_xlim(2,40)
#ax2.set_ylim(10**-2.5,10**0.2)
ax3=fig.add_subplot(133)

hr=np.sqrt(T_f(x1c)*k_B/mu/M_P)/vkep
sig1=hr*rho_f(x1c)*x1c*LUNIT*np.sqrt(2*np.pi)
p0=[8,80,-1,1]
popt, pcov = curve_fit(rho_f, x1c, sig1,p0=p0)
print(popt)
r0=100
idxr0=np.argmin(abs(x1c-r0))
print('hr',x1c[idxr0],hr[idxr0])
ax3.plot(x1c,sigma*RHOUNIT*LUNIT,label='simulation')
ax3.plot(x1c,hr*rho_f(x1c)*x1c*LUNIT*np.sqrt(2*np.pi),label='func')
ax3.plot(x1c,rho_f(x1c,rho0=9.8581728,p=-1,n=1),label='fit')
ax3.set_xscale('log')
ax3.set_yscale('log')
ax3.legend()
plt.show()

