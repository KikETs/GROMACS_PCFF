# GROMACS_PCFF: PCFF/Class2 force field support for GROMACS

GROMACS_PCFF is a fork of GROMACS that runs polymer models parameterized with the
polymer consistent force field (PCFF) and other LAMMPS Class2 force fields. It adds

- the Class2 bond, angle, dihedral, and improper terms with all of their cross terms
  (bond–bond, bond–angle, middle/end bond–torsion, angle–torsion, angle–angle–torsion,
  bond–bond 1-3, angle–angle);
- Lennard-Jones 9-6 nonbonded interactions with sixth-power mixing in the CPU SIMD and
  CUDA pair kernels;
- an optional LAMMPS-style long-range dispersion correction for the 9-6 potential;
- a velocity Verlet r-RESPA integrator (`exact-respa`) that reproduces the force-level
  assignment and operation order of LAMMPS `run_style respa`;
- a Python converter that turns a LAMMPS data file with inline Class2 coefficients
  (for example, one written by LUNAR) into a GROMACS topology and coordinate file,
  keeping a link from every exported parameter to its source line.

A model prepared and checked in LAMMPS can then use GROMACS CPU and GPU execution,
PME, and the GROMACS analysis tools without reparameterization.

> **Version used in the paper.** The manuscript *GROMACS_PCFF: Implementation,
> Numerical Evaluation, and GPU Performance of PCFF in GROMACS* evaluates Git revision
> `1481bc65340ffa2c9ef722cef288fc37f9718b1b`, tagged `paper-20260907`.
> The `main` branch adds documentation and the command-line wrapper
> `tools/convert_lammps_pcff.py` to this tag; the GROMACS source code is the same.
> You can check this with `git diff --stat paper-20260907 main`. The changes since the
> tag and the plan for the next release are listed in
> [`docs/releases/paper-20260907.md`](docs/releases/paper-20260907.md).
> Archives: [10.5281/zenodo.22655318](https://doi.org/10.5281/zenodo.22655318)
> (code and initial validation data) and
> [10.5281/zenodo.24914473](https://doi.org/10.5281/zenodo.24914473)
> (additional calculations, NPT comparison, timing data, and a worked example).

---

## Contents

1. [Requirements](#1-requirements)
2. [Build](#2-build)
3. [Check the build](#3-check-the-build)
4. [Convert a LAMMPS model](#4-convert-a-lammps-model)
5. [Prepare and run a simulation](#5-prepare-and-run-a-simulation)
6. [Worked example: six-atom comparison with LAMMPS](#6-worked-example-six-atom-comparison-with-lammps)
7. [Supported inputs and limitations](#7-supported-inputs-and-limitations)
8. [Choosing an execution path](#8-choosing-an-execution-path)
9. [Troubleshooting](#9-troubleshooting)
10. [Citation, support, and license](#10-citation-support-and-license)

---

## 1. Requirements

Tested configuration (the one used for all results in the paper):

| Component | Tested version |
|---|---|
| OS | Ubuntu 24.04 LTS, x86_64 |
| Compiler | GCC 13.3 |
| CUDA (GPU build only) | CUDA 12.8, compute capability 12.0 (RTX 5070 Ti) |
| FFT | FFTW 3.3.10 (CPU), cuFFT (GPU) |
| Python | Python 3 (converter); NumPy and pytest for the tests and worked example |
| LAMMPS (optional, for comparisons) | build with the `CLASS2`, `KSPACE`, `MOLECULE`, and `OPENMP` packages |

CMake and other build prerequisites are those of upstream GROMACS; see
`docs/install-guide/index.rst`. Other Linux distributions, compilers, and CUDA versions
supported by GROMACS are expected to work but have not been tested with the PCFF code.

## 2. Build

Clone the repository. To build exactly the revision evaluated in the paper, also check
out its tag (the GROMACS source is the same as on `main`, but the tag does not contain
`tools/convert_lammps_pcff.py`):

```sh
git clone https://github.com/KikETs/GROMACS_PCFF.git
cd GROMACS_PCFF
git checkout paper-20260907   # optional
```

We recommend two installations: a CPU double-precision build, used as the reference
path, and a CUDA mixed-precision build for GPU production.

**CPU, double precision** (installs `gmx_d`):

```sh
cmake -S . -B build_double \
  -DCMAKE_BUILD_TYPE=Release \
  -DGMX_DOUBLE=ON -DGMX_GPU=OFF -DGMX_OPENMP=ON -DGMX_MPI=OFF \
  -DGMX_BUILD_OWN_FFTW=ON \
  -DGMX_BUILD_UNITTESTS=ON \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/gromacs_pcff_double
cmake --build build_double -j 8
cmake --install build_double
```

**CUDA, mixed precision** (installs `gmx`):

```sh
cmake -S . -B build_cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DGMX_DOUBLE=OFF -DGMX_GPU=CUDA -DGMX_OPENMP=ON -DGMX_MPI=OFF \
  -DGMX_BUILD_OWN_FFTW=ON \
  -DGMX_BUILD_UNITTESTS=ON \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/gromacs_pcff_cuda
cmake --build build_cuda -j 8
cmake --install build_cuda
```

Add `-DCMAKE_CUDA_ARCHITECTURES=<sm>` if CMake does not detect your GPU architecture.
Set up the environment of the build you want to use:

```sh
source $HOME/opt/gromacs_pcff_double/bin/GMXRC   # or gromacs_pcff_cuda
```

## 3. Check the build

Build and run the Class2 unit tests from the repository root (28 tests per build):

```sh
cmake --build build_double --target listed_forces-test -j 8
build_double/bin/listed_forces-test --gtest_filter='*Pcff*'

cmake --build build_cuda --target listed_forces-test -j 8
build_cuda/bin/listed_forces-test --gtest_filter='*Pcff*'
```

The default build target does not compile the unit tests, so the first command of each
pair builds the test program (this requires `-DGMX_BUILD_UNITTESTS=ON`, as above).

They compare each Class2 energy and force with analytic expressions, finite
differences, and LAMMPS reference values. Run the converter tests (8 tests) from the
repository root:

```sh
python -m pip install numpy pytest
python -m pytest tests/reference_schema/test_pcff_fixture_bridge.py -q
```

## 4. Convert a LAMMPS model

The converter reads a LAMMPS data file that contains the coefficient sections inline
(`Pair Coeffs`, `Bond Coeffs`, `Angle Coeffs`, `BondBond Coeffs`, `BondAngle Coeffs`,
`Dihedral Coeffs`, `MiddleBondTorsion Coeffs`, `EndBondTorsion Coeffs`,
`AngleTorsion Coeffs`, `AngleAngleTorsion Coeffs`, `BondBond13 Coeffs`,
`Improper Coeffs`, `AngleAngle Coeffs`). This is the format written by LUNAR and by
LAMMPS `write_data` for a Class2 model.

Run the converter from the repository root (Python 3, no extra packages):

```sh
python tools/convert_lammps_pcff.py system.data -o converted
```

```text
Converted system.data: 7060 atoms, 110 molecule types, box 4.3617 x 4.3617 x 4.3617 nm
Wrote converted/topol.top, converted/conf.gro, converted/typed_system.json
```

Options: `--name` sets the system name in the topology (default: the data file name),
and `--force` overwrites existing output files.

Outputs:

| File | Content |
|---|---|
| `topol.top` | GROMACS topology. `[ defaults ]` uses combination rule 4 (sixth-power) and `rep-pow 9.0`; 1-4 pairs are generated from the bond graph and kept unscaled. Class2 terms use function types added by this fork (bond and angle type 11, dihedral type 13, improper type 12). |
| `conf.gro` | Coordinates in the periodic box of the data file, converted from Å to nm and translated so that the lower box corner is at the origin. Image flags are not applied; mdrun makes molecules whole at the start. |
| `typed_system.json` | Typed intermediate representation. Every entry keeps the line of the data file it came from, so each exported parameter can be traced to the input. |

The conversion itself is the function `convert_lunar_data_text` in
`tools/lunar_gromacs_pcff_converter/lunar_data_converter.py`, which you can also call
from your own Python scripts.

Units are converted from kcal mol⁻¹ to kJ mol⁻¹ (× 4.184) and from Å to nm (× 0.1).
For a 7,060-atom polymer electrolyte model the conversion takes about 3 s.

A data file does not record the pair mixing rule or `special_bonds`. The converter
assumes sixth-power mixing and `special_bonds lj/coul 0.0 0.0 1.0`; make sure your
LAMMPS model uses the same settings.

The converter **stops** if a type used in the structure has no coefficient line in any
required section, if the box has tilt factors (triclinic), or if a section count does
not match the header. It **does not** decide whether a coefficient is physically meaningful:
coefficient records that the source tool annotated as unassigned but that contain zeros
are kept as zeros. Review these entries in your source model before production runs
(see [Limitations](#7-supported-inputs-and-limitations)).

## 5. Prepare and run a simulation

### 5.1 MDP settings

The PCFF terms are selected by the topology. The settings below are the ones used for
the paper's NVE, NVT, and NPT runs: a two-level r-RESPA schedule with a 0.5 fs inner
step for bonded terms and a 2 fs outer step for pair and reciprocal-space terms,
equivalent to LAMMPS `run_style respa 2 4` with bonded terms on level 1 and pair and
kspace terms on level 2.

```ini
integrator                 = md-vv
dt                         = 0.0005      ; inner step (ps)
constraints                = none
cutoff-scheme              = Verlet
nstlist                    = 80          ; inner steps (40 fs)
rlist                      = 1.25
rvdw                       = 0.95
rcoulomb                   = 0.95
vdwtype                    = Cut-off
vdw-modifier               = none
coulombtype                = PME
coulomb-modifier           = none
pme-order                  = 4
verlet-buffer-tolerance    = -1
DispCorr                   = AllEnerPres ; see GMX_PCFF_LAMMPS_DISPERSION_CORRECTION

; r-RESPA, two levels, outer step = 4 x dt = 2 fs
exact-respa                = yes
exact-respa-levels         = 2
exact-respa-level2-factor  = 4
exact-respa-bond-level     = 1
exact-respa-angle-level    = 1
exact-respa-dihedral-level = 1
exact-respa-improper-level = 1
exact-respa-pair14-level   = 2
exact-respa-pair-level     = 2
exact-respa-kspace-level   = 2

; Output intervals should be multiples of exact-respa-level2-factor
nstcalcenergy              = 200
nstenergy                  = 200

; NVT: Nose-Hoover chain at 353 K
tcoupl                     = nose-hoover
tc-grps                    = System
tau-t                      = 0.2
ref-t                      = 353
nsttcouple                 = 4
nh-chain-length            = 3

; NPT: add MTTK isotropic pressure coupling
pcoupl                     = MTTK
pcoupltype                 = isotropic
tau-p                      = 2.0
ref-p                      = 1.01325
compressibility            = 4.5e-5
nstpcouple                 = 4
```

For NVE, set `tcoupl = no` and `pcoupl = no`. The older input form
`mts = yes` with `mts-mode = lammps-respa` and `mts-respa-*` keys is still accepted
and is converted to the same r-RESPA settings. `exact-respa` cannot be combined with the
native GROMACS `mts-mode = legacy`.

### 5.2 Environment variables for LAMMPS conventions

Several LAMMPS conventions that have no MDP keyword are selected through environment
variables. The values below were used for the paper's NPT comparison with LAMMPS
`fix npt ... tchain 3 pchain 3 mtk yes`. Set the system-specific values for your model.

```sh
# Set in all NVE, NVT, and NPT runs reported in the paper
export GMX_DISABLE_MODULAR_SIMULATOR=1
export GMX_PCFF_EXACT_RESPA_FUSED_INITIAL_DRIFT=0
export GMX_PCFF_EXACT_RESPA_ALLOW_LINEAR_COM_REMOVAL=1
export GMX_PCFF_ALLOW_LONG_EXCLUDED=1            # see Troubleshooting before relying on it

# Match LAMMPS electrostatics and dispersion
export GMX_PCFF_EWALD_BETA_INV_A=0.23429994      # LAMMPS kspace_modify gewald (1/Å); model-specific
export GMX_PCFF_LAMMPS_DISPERSION_CORRECTION=1   # LAMMPS pair_modify tail yes for LJ 9-6

# Additionally set for the NPT comparison: LAMMPS Nose-Hoover / MTTK conventions
export GMX_PCFF_NHC_INTEGRATOR=lammps
export GMX_PCFF_MTTK_MASS_MODE=lammps
export GMX_PCFF_MTTK_BOXV_INTEGRATOR=lammps
export GMX_PCFF_MTTK_LAMMPS_NATOMS=7060          # number of atoms in your system
export GMX_PCFF_MTTK_LAMMPS_PDAMP_PS=2           # LAMMPS Pdamp in ps
export GMX_PCFF_EXACT_RESPA_MTTK_EXTENDED_UPDATE=velocity-lammps-remap
export GMX_PCFF_EXACT_RESPA_MTTK_INLINE_BOX_REMAP=1
export GMX_PCFF_EXACT_RESPA_MTTK_INLINE_BOX_REMAP_PME=1
export GMX_PCFF_MTTK_NRESET_STEPS=80000          # MTTK reference-cell reset interval (inner steps)
```

The complete set of recorded values and their definitions is in
`environment_options.json` of `reproducibility_supplement_20260909.zip`
(Zenodo 10.5281/zenodo.24914473) and in Table S1 of the paper's Supporting Information.

> **Planned change.** These environment variables are a stopgap of the evaluated
> revision. The next release is planned to replace them with MDP options so that a run
> input (TPR) file records every convention it uses. Until then, set the variables
> above explicitly in every run, and record them with your results. Runs without them
> use the GROMACS defaults, which differ from the LAMMPS conventions.

### 5.3 Run

CPU double (reference path):

```sh
gmx_d grompp -f run.mdp -c conf.gro -p topol.top -o run.tpr
gmx_d mdrun -deffnm run -ntmpi 1 -ntomp 12 \
  -nb cpu -pme cpu -bonded cpu -update cpu
```

GPU mixed precision (nonbonded, PME, and bonded work on the GPU; update on the CPU):

```sh
gmx grompp -f run.mdp -c conf.gro -p topol.top -o run.tpr
gmx mdrun -deffnm run -ntmpi 1 -ntomp 12 \
  -nb gpu -pme gpu -bonded gpu -update cpu
```

Continue from a checkpoint in the usual way with `-cpi run.cpt`.

### 5.4 Recommended checks for a new model

Before production, compare against LAMMPS on your own model:

1. **Parameters:** check `typed_system.json` against the source data file, including
   any coefficients annotated as unassigned.
2. **Forces at fixed coordinates:** run a zero-step evaluation (`nsteps = 0`) in both
   engines with the same cutoff, Ewald splitting, and mesh, and compare energies and
   per-atom forces. Section 6 shows a complete example.
3. **Propagation:** run a short NVE trajectory and check the energy drift.
4. **Continuation:** compare an uninterrupted run with a run restarted from a checkpoint.
5. **Ensemble:** before NPT or long GPU production, compare density and structure with
   LAMMPS for the pressure, thermostat, and barostat settings you plan to use.

Transport observables (diffusion, conductivity) need their own comparison; the paper
does not validate them.

## 6. Worked example: six-atom comparison with LAMMPS

A synthetic six-atom Class2 oligomer (`testdata/lammps_golden/systems/small_oligomer`)
is included to check conversion and forces end to end. It is a test model, not a
published material force field.

Convert it with the fixture tool (no LAMMPS needed):

```sh
python tools/pcff_fixture_bridge/generate.py --out converted \
  --system small_oligomer export-gromacs
```

This writes `converted/small_oligomer/topol.top`, `typed_system.json`, and
`bridge_manifest.json` (6 atoms, 5 bonds, 4 angles, 3 dihedrals, 0 impropers).

The full comparison script `run_worked_example.py` is in
`si_readers_guide_20260910.zip` (Zenodo 10.5281/zenodo.24914473). With a CPU double
build and a LAMMPS executable:

```sh
python run_worked_example.py --source-root /path/to/GROMACS_PCFF \
  --gmx $HOME/opt/gromacs_pcff_double/bin/gmx_d \
  --lammps /path/to/lmp --output reproduced_example
```

It converts the model, runs a zero-step evaluation in both engines (0.9 nm cutoff,
32³ PME/PPPM mesh, order 4, Ewald β = 0.35 Å⁻¹), and writes `comparison.json` and a
per-atom force table. Reference result on the tested workstation:

| Quantity | Value |
|---|---|
| GROMACS CPU double potential | 105.931454 kJ mol⁻¹ |
| LAMMPS potential | 105.933090 kJ mol⁻¹ |
| Force relative RMS difference | 5.3 × 10⁻⁴ % |

These are observed values, not pass/fail tolerances; other builds and hardware give
slightly different numbers.

## 7. Supported inputs and limitations

**Supported input**

- LAMMPS `atom_style full` data files with inline Class2 coefficients.
- Orthorhombic boxes.
- `pair_style lj/class2/coul/long` with `pair_modify mix sixthpower`.
- `special_bonds lj/coul 0.0 0.0 1.0` (1-2 and 1-3 excluded, 1-4 unscaled).
- `bond_style`, `angle_style`, `dihedral_style`, and `improper_style class2`.

**Not supported**

- Triclinic boxes.
- Explicit `pair_coeff` overrides between different atom types; cross interactions use
  sixth-power mixing.
- Other mixing rules, exclusion conventions, or pair styles. Because a data file does
  not record these settings, the converter cannot detect them; check them in your
  LAMMPS input.
- New parameterization or automatic atom typing. The converter uses the coefficients
  in the data file as given.

**Validation status (see the paper for details)**

- Static forces for 139 configurations from 17 polymer electrolyte systems agree with
  LAMMPS CPU double to within a maximum relative RMS difference of 1.3 × 10⁻⁶
  (GROMACS CPU double) and 4.6 × 10⁻⁵ (GPU mixed precision).
- In 1.2 ns NPT runs at 353 K and 1 atm from three velocity seeds, CPU double densities
  matched LAMMPS within 0.007 g cm⁻³. This comparison covers one 7,060-atom model, one
  initial structure, and CPU double only; no equivalence margin was set in advance, and
  GPU NPT runs were not compared.
- GPU trajectories, like those of unmodified GROMACS, are not bitwise reproducible
  between runs or across restarts.
- Mixed-precision NVE runs show larger energy drift than CPU double; validate the
  ensemble for your system before long GPU production runs.
- Transport properties (diffusion, conductivity) have not been validated against LAMMPS
  with this version.
- Source models may contain coefficients annotated as unassigned with zero values.
  They are preserved, not corrected.

## 8. Choosing an execution path

| Path | Use it for | Throughput relative to LAMMPS CPU double (12 cores)* |
|---|---|---|
| CPU double (`gmx_d`) | Reference calculations, checking a new model against LAMMPS | 1.52–1.71× |
| CPU mixed (`gmx`, `-nb cpu`) | CPU production when double precision is not required | 2.31–2.49× |
| GPU mixed (`gmx`, `-nb gpu`) | Screening and long production runs after ensemble checks | 8.85–9.55× |

\* Two 7,400–7,700-atom polymer electrolyte models, Ryzen 9 9900X with RTX 5070 Ti,
r-RESPA 0.5/2 fs, NVT at 353 K, `nstlist = 80` (40 fs), GPU runs with
`-nb gpu -pme gpu -bonded gpu -update cpu`. With `nstlist = 4` (2 fs), the ratios were
0.63–0.70× (CPU double), 0.96–1.05× (CPU mixed), and 3.70–4.02× (GPU mixed), so the
neighbor list interval matters as much as the execution path. Timing depends on
hardware, system, and settings.

## 9. Troubleshooting

| Message or symptom | Cause and action |
|---|---|
| `Missing pair_coeffs for used types [...]` from the converter | The data file has no inline coefficient sections. Write the model with LAMMPS `write_data` after `read_data` and the coefficient commands, or use LUNAR output. |
| `Missing dihedral bb13 coefficient ...` | A Class2 cross-term section is missing in the data file. All cross-term sections are required. |
| `Unexpected LUNAR data-file line outside a section ... xy xz yz` | The box is triclinic. Only orthorhombic boxes are supported. |
| `exact-respa can not be combined with generic mts-mode = legacy` | Remove `mts = yes` or set `mts-mode = lammps-respa`. |
| `With exact r-RESPA, nstpcouple should be a multiple of ...` | Set `nstpcouple` (and output intervals) to multiples of `exact-respa-level2-factor`. |
| grompp error on an excluded pair distance longer than the cutoff | Check the structure first (stretched bonds can indicate a bad configuration or a zero-parameter bond type). If the geometry is correct, `GMX_PCFF_ALLOW_LONG_EXCLUDED=1` turns the error into a warning; it was set for all runs in the paper. |
| Small differences between repeated GPU runs | Expected for GPU mixed precision, as in unmodified GROMACS. Use CPU double for bitwise-reproducible reference runs. |

## 10. Citation, support, and license

If you use GROMACS_PCFF, please cite the paper (citation will be added on publication)
and the archived software:

- Code and initial validation data: <https://doi.org/10.5281/zenodo.22655318>
- Additional validation data: <https://doi.org/10.5281/zenodo.24914473>

Please also cite GROMACS and, where applicable, LAMMPS and LUNAR.

Bug reports and questions: [GitHub issues](https://github.com/KikETs/GROMACS_PCFF/issues).
The authors maintain this repository and plan to port the extension to future GROMACS
releases, archiving each release on Zenodo.

GROMACS_PCFF is distributed under the GNU Lesser General Public License, version 2.1,
like GROMACS. See `COPYING`. For upstream GROMACS documentation and support, see
<https://www.gromacs.org>.
