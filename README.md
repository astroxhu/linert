# linert

`linert` is a compact Python toolkit for synthetic line observations of
Athena++ protoplanetary-disk simulations. It combines a Numba-accelerated
line-of-sight sampler with an LTE radiative-transfer solver and is optimized
for the H$_2$ pure rotational $S(1)$–$S(9)$ lines (4.7–17 $\mu$m), while
supporting any line list in RADMC-3D format 1.

Given a 3D snapshot, `linert` produces:

- spectral channel maps at arbitrary inclination and position angle;
- velocity-integrated (moment-0) maps;
- integrated line fluxes in erg s$^{-1}$ cm$^{-2}$ and Jy km s$^{-1}$;
- emitting-area contours, enclosed gas masses, and mean column densities;
- optional 3×3 multi-line figures for the H$_2$ $S(1)$–$S(9)$ series.

The toolkit was developed for spatially resolved studies of warm molecular gas
in disk surfaces, inner disks, and magnetized disk winds.

## Scientific Method

`linert` solves the formal solution of radiative transfer along each line of
sight. Level populations come from an **optically thin non-LTE** statistical
equilibrium solver by default (:mod:`linert.populations`); the previous LTE
treatment is used when ``--lte`` is given. For a transition with rest
frequency $\nu_0$, the lower-level population in the LTE case is

$$
\frac{n_l}{n_{\rm tot}} = \frac{g_l}{Q(T)}\exp\left(-\frac{E_l}{k_{\rm B}T}\right),
$$

and in the non-LTE case $n_l/n_{\rm H_2}$ and $n_u/n_{\rm H_2}$ are the
solutions of

$$
\sum_j \left(n_j R_{j\to i} - n_i R_{i\to j}\right) = 0,
\qquad \sum_i n_i = n_{\rm H_2},
$$

with radiative rates $R_{ul} = A_{ul} + B_{ul} J_\nu$,
$R_{lu} = B_{lu} J_\nu$ and collisional rates
$R_{ul} = n_{\rm H_2}\gamma_{ul}(T)$,
$R_{lu} = n_{\rm H_2}(g_u/g_l)e^{-h\nu/kT}\gamma_{ul}(T)$. The background
field is the CMB (2.73 K) and the medium is assumed optically thin in the
lines, so there is no line trapping. The numerical solution is tabulated on a
(log T, log n) grid and interpolated along the ray, so the cost is independent
of the cube size. Collisional rates use a hard-sphere model
($\gamma = \sigma v$, $\sigma = 10^{-16}$ cm$^2$) unless a proper rate table
is supplied to `PopulationTable`.

where $Q(T)$ is the partition function interpolated from the RADMC-3D line
list. The integrated absorption coefficient is

$$
\alpha_{\rm int} =
\frac{c^2}{8\pi\nu_0^2}\,
A_{ul}\,
\frac{g_u}{Q(T)}\,
n_{\rm H_2}\,
\exp\left(-\frac{E_l}{k_{\rm B}T}\right)
\left[1-\exp\left(-\frac{h\nu_0}{k_{\rm B}T}\right)\right].
$$

Each cell contributes a Doppler-shifted Gaussian profile,

$$
\phi(\nu)=\frac{1}{\sqrt{\pi}\Delta\nu_D}
\exp\left[-\frac{(\nu-\nu_c)^2}{\Delta\nu_D^2}\right],
\qquad
\Delta\nu_D=\frac{\nu_0}{c}\sqrt{\frac{2k_{\rm B}T}{m_{\rm H_2}}},
\qquad
\nu_c=\nu_0\left(1-\frac{v_{\rm LOS}}{c}\right),
$$

where $v_{\rm LOS}$ is the local velocity projected onto the line of sight.
The optical depth and emergent intensity are advanced cell by cell:

$$
\Delta\tau_k = \alpha_{{\rm int},k}\,\phi_k(\nu)\,\Delta s_k,
$$

$$
I_\nu^{k+1}=I_\nu^{k}e^{-\Delta\tau_k}
+B_\nu(T_k)\left(1-e^{-\Delta\tau_k}\right),
$$

with $B_\nu(T)$ the Planck function. The default background intensity is zero.
The resulting cube $I_\nu(x,y,v)$ is integrated over frequency to form
moment-0 maps,

$$
W(x,y)=\int I_\nu(x,y)\,d\nu,
$$

and summed over pixels to obtain the integrated line flux
$F=\sum_{\rm pix} W(x,y)\,\Omega_{\rm pix}$.

## Installation

The repository is an installable Python package with command-line scripts.

```bash
git clone git@github.com:astroxhu/linert.git
cd linert
python -m pip install -e .
```

Alternatively, install the dependencies directly:

```bash
python -m pip install -r requirements.txt
```

Requirements: Python 3.8+, `numpy`, `scipy`, `matplotlib`, `h5py`, `numba`,
`cmasher`, and `shapely`. The optional `molmass` dependency is used only by
`linert.nonideal`.

## Quick Start

### Single-line channel maps or moment 0

```bash
python scripts/render_line.py <dir> <sim> <step> \
    --target_id 49 \
    --moment0 \
    --save_npy \
    --incl 45 \
    --log_scale
```

`<sim>` is the snapshot prefix **without** the `.out1` suffix (`tq` for
`tq.out1.00100.athdf`). Without `--moment0`, an interactive channel-map viewer
opens with a slider over 21 spectral channels spanning $\pm10$ km s$^{-1}$.

### H$_2$ fluxes, emitting areas, and masses

```bash
python scripts/linert_flux.py <dir> <sim> <step> \
    --incl 90 \
    --dist_pc 100 \
    --contour \
    --save_npy \
    --plot \
    --saveplot \
    --output momentspec_3x3_grid.png
```

The `--contour` option requires the `radmc_input/` arrays written by
`scripts/radmc_genchem.py`:

```bash
python scripts/radmc_genchem.py <dir> <sim> <step> <level> [--config ...]
```

### Auxiliary utilities

```bash
python scripts/calc_h2_tex.py --fraction 0.1
python scripts/getdiskprofvphi.py
python scripts/pygetgassig.py <dir> <sim> <step> rho
```

## Input Data

All scripts are called as `... <dir> <sim> <step>`, where `<sim>` is the
snapshot prefix **without** the `.out1` suffix (`tq` for
`tq.out1.00100.athdf`).

Which files are read, and which HDF5 dataset carries each quantity, is not
hard-coded in the scripts: it is described by
[`linert/athena_outputs.py`](linert/athena_outputs.py), which maps logical
names (`h2`, `temperature`, `density`, `velocity1..3`, `x1`, `x2`, `x3`,
`bfield1..3`, ...) onto file templates and dataset names:

```python
PRODUCTS = {
    "hydro":     {"file": "{sim}.out1.{step}.athdf",
                  "variables": {"x1": "x1f", ..., "density": "rho",
                                "velocity1": "vel1", ...}},
    "chemistry": {"file": "{sim}.out2.{step}.athdf",
                  "variables": {"temperature": "T", "h2": "H2"}},
    "mhd":       {"file": "{sim}.out1.{step}.athdf",
                  "variables": {"bfield1": "Bcc1", ...}},
    "radiation": {"file": "{sim}.out4.{step}.athdf", "variables": {}},
}
```

`{sim}` and `{step}` are substituted from the command line, so a different
Athena++ output naming scheme is a one-line edit. The file rarely needs to
change; when it does, either edit it or pass `--config my_outputs.py` (a module
with the same `PRODUCTS` dictionary). `linert/snapshot.py` does the actual
reading and caching.

The same file also lists the chemical species that `scripts/radmc_genchem.py`
writes to `radmc_input/`:

```python
EXPORT_SPECIES = {"H2": "H2", "CO": "CO", "C": "C", "HCO+": "HCO+", "N2H+": "N2H+"}
```

so exporting another species is one extra row, without touching the script.

All four scripts accept `--verbose`, which turns on the HDF5 reader's
diagnostics (dataset lists, block ranges, subsampling indices); without it the
readers are silent.

The default convention is:

- `<dir>/<sim>.out1.<step>.athdf` — hydrodynamics: `x1f`, `x2f`, `x3f`,
  `rho`, `vel1`, `vel2`, `vel3` (and `Bcc1..3` for the magnetized runs)
- `<dir>/<sim>.out2.<step>.athdf` — chemistry and temperature: `H2`, `T`

The bundled line list is `linert/data/linelist_h2.inp`. The H$_2$
$S(1)$–$S(9)$ IDs used by `linert_flux.py` are

| Line | ID | $\lambda$ ($\mu$m) |
| --- | ---: | ---: |
| $S(1)$ | 49 | 17.0346 |
| $S(2)$ | 74 | 12.2786 |
| $S(3)$ | 97 | 9.6649 |
| $S(4)$ | 120 | 8.0251 |
| $S(5)$ | 140 | 6.9095 |
| $S(6)$ | 164 | 6.1086 |
| $S(7)$ | 187 | 5.5112 |
| $S(8)$ | 209 | 5.0531 |
| $S(9)$ | 234 | 4.6947 |

### Contour inputs

The `--contour` option in `linert_flux.py` additionally reads

```
<dir>/radmc_input/x1f.npy      # radial face grid in AU
<dir>/radmc_input/x2f.npy      # polar face grid in radians
<dir>/radmc_input/H2<step>.npy # H2 density grid, first phi slice used
```

These files are produced by `scripts/radmc_genchem.py`.

## Repository Layout

```
linert/
├── linert/
│   ├── __init__.py
│   ├── contour_analyzer.py
│   ├── edgeoncolumn.py
│   ├── emission_lte.py
│   ├── populations.py      # optically thin non-LTE level populations
│   ├── filldata.py
│   ├── grid.py
│   ├── athena_outputs.py   # file/dataset names of the Athena++ outputs
│   ├── snapshot.py         # lazy Snapshot reader driven by athena_outputs
│   ├── my_athena_read.py
│   ├── nonideal.py
│   └── data/
│       ├── linelist_h2.inp
│       └── h2linenumber.txt
├── scripts/
│   ├── render_line.py
│   ├── linert_flux.py
│   ├── calc_h2_tex.py
│   ├── getdiskprofvphi.py
│   ├── pygetgassig.py
│   └── radmc_genchem.py
├── mc/                     # Monte-Carlo dust tools (installable sub-package)
│   ├── __init__.py
│   ├── rt_common.py        # constants, opacity, Planck/stellar spectra, dust helpers
│   ├── radmc_io.py         # RADMC-3D file readers, observer basis
│   ├── mc_geom.py          # Numba geometry kernels and RNG
│   ├── camera_rt.py        # source-function Monte Carlo + camera ray tracer
│   ├── mctherm.py          # CLI: dust temperature
│   ├── scatter_camera.py   # CLI: dust continuum image
│   └── dustkappa.dat       # default opacity table for the snapshot mode
├── docs/
│   └── apj_methods.tex
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Monte-Carlo Dust Tools (`mc/`)

**Dependencies.** Python 3.8+, `numpy` and `numba` (both required — the Monte
Carlo inner loops are `@njit(parallel=True)`); `matplotlib` only for the
interactive image display of `scatter_camera.py`; `h5py` plus the bundled
`linert.my_athena_read` (or a `my_athena_read` module on `PYTHONPATH`) only
for the optional Athena++ snapshot mode of `mctherm.py` and
`scatter_camera.py`. Both scripts can read an existing RADMC-3D model directory
(`amr_grid.inp`, `dust_density.inp`, `dustopac.inp`, `dustkappa_*.inp`,
`stars.inp`, `wavelength_micron.inp`, plus `radmc3d.inp`; a regular spherical
grid and a single dust species are required) and do **not** need RADMC-3D
itself to be installed.

The tools are an installable sub-package: every command below works as
`python mc/mctherm.py ...` or `python -m mc.mctherm ...`, and `pip install -e .`
also installs the `mctherm` and `scatter-camera` console scripts.

| Module | Role |
| --- | --- |
| `mc/rt_common.py` | Constants, `read_dust_opacity`, `planck_bnu`, `stellar_lnu_blackbody`, `gas_temperature`, `make_dust_density`, `dust_mass`. |
| `mc/radmc_io.py` | `read_radmc_grid/field/dustopac/stars/scattering_mode`, `star_lnu`, `observer_basis`. |
| `mc/mc_geom.py` | Numba RNG, spherical-grid lookup and boundary-distance kernels. |
| `mc/camera_rt.py` | Scattering/thermal source-function Monte Carlo and the camera ray tracer. |
| `mc/mctherm.py` | Command line driver for the dust temperature. |
| `mc/scatter_camera.py` | Command line driver for the dust continuum image. |

### `mc/mctherm.py` — dust temperature

Thermal dust Monte Carlo in the Bjorkman & Wood (2001) / Lucy (1999)
continuous-absorption scheme: photon packages are emitted by the star, deposit
energy along every cell segment, are re-emitted isotropically at a frequency
drawn from the local dust emissivity, and the temperature follows from the
accumulated energy via the Planck-mean energy–temperature relation. The
re-emission spectrum uses the current temperature, so the script iterates a few
times until the temperature converges.

```bash
python mc/mctherm.py --radmc-dir path/to/model \
    --nphot 1000000 --niter 12 --threads 8 \
    --output dust_temperature_mc.dat --save-npy
```

- Output `dust_temperature_mc.dat` is in RADMC-3D `dust_temperature.dat`
  format; rename it to `dust_temperature.dat` to feed `radmc3d image` or
  `radmc3d sed`.
An Athena++ snapshot can be heated directly:

```bash
python mc/mctherm.py <dir> <sim> <step> \
    --dust-to-gas 0.01 --opacity dustkappa_silicate.inp \
    --write-model radmc_model/
```

- In the snapshot mode the star is a blackbody chosen with `--star`
  (`solar` = 5780 K, 1 R☉ — the default — or `ttauri` = 4250 K, 2.3 R☉).
  `--star-temp` / `--star-radius` override the preset; giving either of them
  makes `--star` inert (a warning is printed). The effective parameters are
  echoed at start-up, together with a reminder of the T Tauri preset.
- In the snapshot mode the dust density is built from the gas density
  (`--rho-field`, `--rho-is-mass`, `--dust-to-gas`, optional settling with
  `--dust-scale-height-ratio`, masks `--dust-temp-max` and
  `--dust-z-over-r-max`) and written to `<dir>/dust_density.inp`. On later runs
  that file is read as is and the dust parameters are ignored (a message says
  so), so the dust model can be inspected or edited once and reused.
- `--write-model DIR` writes the whole model in RADMC-3D format
  (`amr_grid.inp`, `dust_density.inp`, `dustopac.inp`, `dustkappa_*.inp`,
  `stars.inp`, `wavelength_micron.inp`, `radmc3d.inp`), so `radmc3d mctherm`
  or `radmc3d image` can be run on exactly the same input.
- `--nphot` is the number of photon packages per iteration; 1e6 on the
  240×192×1 d10b4 model runs in about one minute on 8 threads.
- `--niter` / `--tol` control the lambda iteration, `--temp-floor` the
  lower temperature bound. The run can be repeated cheaply: use `--nphot`
  with `--niter 1` for a quick look.
- Verified against `radmc3d mctherm` on the same inputs (`nphot = 1e6`,
  `tgas_eq_tdust = 0`): cell-by-cell temperature ratio has median 0.996,
  16–84% range 0.938–1.015, mean |ΔT| ≈ 1 K.

### `mc/scatter_camera.py` — dust scattering image

Two-stage RADMC-3D-style image: a scattering Monte Carlo builds the
angle-averaged scattering emissivity `j_scat = alpha_sca * J` on the grid
(continuous absorption, isotropic scattering), then a camera ray tracer
integrates the formal solution along every pixel line of sight,
`I <- I exp(-dtau) + (j_scat + j_therm)/alpha_ext * (1 - exp(-dtau))`.

```bash
# from a RADMC-3D model directory
python mc/scatter_camera.py --radmc-dir path/to/model --wavelength 1.6 \
    --incl 0 --posang 0 --npix 300 --halfwidth 550 --nphot 1000000 \
    --threads 8 --output camera_1p6.npy

# from an Athena++ snapshot (needs pypackage)
python mc/scatter_camera.py <dir> <sim> <step> --wavelength 1.6 \
    --dust-to-gas 0.01 --incl 60 --npix 300 --halfwidth 500 \
    --output scattered.npy
```

- Output units are erg s⁻¹ cm⁻² Hz⁻¹ sr⁻¹; add `--mjy` to store MJy sr⁻¹.
- `--include-thermal` adds `rho * kappa_abs * B_nu(T)` to the source
  function (needs `dust_temperature.dat` / the `T` field);
  `--thermal-source` emits thermal photons in the Monte Carlo as well
  (multiple scattering of the re-emitted radiation).
- In the snapshot mode the dust density is built from the gas density and
  cached as `<dir>/dust_density.inp`; if that file exists it is used instead
  (same rule as `mctherm.py`). `--dust-file` points at another file and
  `--no-save-dust` disables writing it.
- The star is the same `--star solar|ttauri` blackbody as in `mctherm.py`
  (default `solar`); `--star-temp` / `--star-radius` override it. With
  `--radmc-dir` the star is taken from `stars.inp` and these options are
  ignored with a note.
- `--include-direct` adds the attenuated central point source. It is off by
  default, so a RADMC-3D reference image that contains the unresolved star
  will have a much larger total flux than the camera output.
- Only isotropic scattering (`scattering_mode = 1`) is implemented; the
  Henyey–Greenstein `g` of the opacity table is ignored with a warning.
- `--posang` is not applied by the shared projector (a warning is printed).
- Known limitation: for very optically thick inner regions the scattering
  source is under-estimated (1.6 µm: agreement with RADMC-3D is ~10% beyond
  40 AU but the inner ≲ 40 AU is too faint), so treat the innermost few
  hundred AU with care.

## Components

| File | Purpose |
| --- | --- |
| `linert/edgeoncolumn.py` | Observer-oriented line-of-sight sampling, RADMC-3D viewing rotations, geometric ray grid. |
| `linert/emission_lte.py` | RADMC-3D line-list parser, partition-function interpolation, LTE/non-LTE absorption coefficient and source function, 1D and 2D ray tracing. |
| `linert/populations.py` | Optically thin non-LTE statistical-equilibrium populations (collisions + CMB), tabulated and interpolated. |
| `linert/grid.py` | Minimal spherical-grid helpers (`find_left_njit`, coordinate rotations, cylindrical integrals). |
| `linert/contour_analyzer.py` | Shapely-based contour, emitting-area, and enclosed-mass calculations. |
| `linert/my_athena_read.py` | HDF5 reader for Athena++ `.athdf` snapshots. |
| `linert/filldata.py` | N-dimensional interpolation helper for invalid cells. |
| `linert/athena_outputs.py` | Declarative mapping of logical names to Athena++ output files and datasets. |
| `linert/snapshot.py` | Lazy, cached `Snapshot` reader built on `athena_outputs`. |
| `linert/nonideal.py` | Ohmic, Hall, and ambipolar diffusivities from simulation chemistry. |
| `scripts/render_line.py` | Single-line channel maps and moment-0 images. |
| `scripts/linert_flux.py` | Multi-line fluxes, areas, masses, and 3×3 figures. |
| `scripts/calc_h2_tex.py` | Temperature needed to populate a line's upper level. |
| `scripts/getdiskprofvphi.py` | Analytic disk structure and rotation-curve checks. |
| `scripts/pygetgassig.py` | Surface-density extraction and fitting. |
| `scripts/radmc_genchem.py` | Export snapshots and chemistry to `radmc_input/`. |
| `mc/mctherm.py` | Bjorkman–Wood dust-temperature Monte Carlo for RADMC-3D-format models. |
| `mc/scatter_camera.py` | Scattering source-function Monte Carlo plus camera ray tracer (dust continuum images). |

## Outputs

| Output | Produced by | Description |
| --- | --- | --- |
| `M0H2_<step>.npy` | `render_line.py --save_npy` | Moment-0 map in erg s$^{-1}$ cm$^{-2}$ arcsec$^{-2}$. |
| `M0H2s1_<step>.npy` … | `linert_flux.py --save_npy` | Per-line moment-0 maps. |
| `h2_flux_s1_s9.npy` | `linert_flux.py` | Integrated fluxes in erg s$^{-1}$ cm$^{-2}$. |
| `h2_contours.npy` | `linert_flux.py --contour` | Contour vertices keyed by line name. |
| `momentspec_3x3_grid.png` | `linert_flux.py --plot --saveplot` | 3×3 multi-line moment-0 figure. |

The printed table reports fluxes in erg s$^{-1}$ cm$^{-2}$ and Jy km s$^{-1}$,
projected emitting areas in arcsec$^2$ and sr, enclosed mass, and mean column
density $N_{\rm H_2}=2M_{\rm contour}/A_{\rm contour}$.

## Physical Assumptions and Limitations

- **Level populations.** By default an optically thin non-LTE statistical
  equilibrium is solved (collisions + CMB, no line trapping); use `--lte` for
  the previous LTE treatment. Radiative pumping by the central star or the
  dust continuum, line trapping (escape probability / $\Lambda$-iteration) and
  fluorescence are not included. Collisional rates use a hard-sphere
  approximation unless a table is supplied; the ortho/para ratio is taken at
  its thermal value.
- **No dust continuum or scattering.** The calculation is pure line emission
  with a zero background; dust attenuation and dust emission are neglected.
- **No line overlap.** Each transition is rendered independently.
- **Thermal and bulk Doppler broadening only.** No microturbulence, pressure
  broadening, or instrumental response is added.
- **Constant H$_2$ mass.** The molecular mass is fixed at
  $2.01588\,m_{\rm H}$.
- **Geometry.** The sampler assumes a spherical simulation grid, axisymmetry
  when $n_\phi=1$, and optional mirror symmetry for half-disk domains.
- **Contour mass.** The enclosed mass uses the radial–polar H$_2$ density grid
  with spherical volume elements and a full $2\pi$ azimuth, so it is
  appropriate for axisymmetric models.

## Performance

The line-of-sight sampling and RT are the dominant costs. Memory scales as

$$
\mathcal{O}(N_z\,N_{\rm pix}^2),
$$

about 1.7 GB per 3D cube at $N_z=N_{\rm pix}=600$ (float64). For exploratory
runs, reduce `Nz`, `npix`, or `nlam`, or use `--test` in `linert_flux.py` to
render only $S(1)$. The Numba `prange` parallelization uses all available
cores.

## Methods Text

`docs/apj_methods.tex` contains an ApJ/AASTeX-ready Methods subsection
describing the LTE opacity, Doppler profile, formal solution, moment-0 maps,
fluxes, and emitting-area calculations.

## Citation

If `linert` contributes to a publication, please describe the method (LTE line
radiative transfer with Doppler-shifted Gaussian profiles and a formal
solution along ray-traced lines of sight) and cite the relevant Athena++,
the HITRAN2024 H$_2$ line data, and the RADMC-3D line-list format used in your study.

## License

No license has been specified yet. Contact the author before redistributing or
reusing the code outside this repository.
