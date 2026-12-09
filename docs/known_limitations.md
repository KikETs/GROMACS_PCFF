# Known Limitations

This document lists the technical and physical limitations of revision
`1481bc65340ffa2c9ef722cef288fc37f9718b1b` (tag `paper-20260907`). The user-facing
summary is in [README.md](../README.md), section 7.

Sources of truth:

- [Current Status Note](current_status_note.md)
- [Current Active Issues](current_active_issues.md)

## 1. Input Scope

**Issue:** The converter accepts LAMMPS data files with inline Class2 coefficients,
orthorhombic boxes, `lj/class2/coul/long` with sixth-power mixing, and
`special_bonds lj/coul 0.0 0.0 1.0`. Triclinic boxes and explicit cross-type `pair_coeff`
overrides are not supported.

**Boundary:** A data file does not record the mixing rule, exclusions, or reciprocal-space
settings, so the converter cannot detect a model that uses other settings.

## 2. Parameters

**Issue:** The bridge uses the supplied coefficients as given. It does not type atoms or
assign parameters, and coefficients annotated as unassigned keep their values.

**Current evidence:** All 17 source systems of the paper contain unassigned coefficients,
including bond stretching terms in two systems (SI Table S6).

## 3. Transport Properties

**Issue:** Diffusion, conductivity, transference, and cNE0 have not been compared with
LAMMPS for the evaluated revision.

**Current evidence:** Earlier-build comparisons differ from LAMMPS by -28.45% to +4.63%
(seven systems) and depend on the analysis window (SI Table S38). They are historical
observations, not validation.

## 4. GPU Reproducibility And Mixed-Precision Drift

**Issue:** GPU trajectories exceed strict run-to-run and restart criteria, as do those of
unmodified GROMACS. Mixed-precision NVE runs drift more than CPU double.

**Boundary:** Check the ensemble for your system before long GPU production runs.

## 5. Ensemble Evidence

**Issue:** The NPT comparison with LAMMPS covers one 7,060-atom model at 353 K and 1 atm,
three velocity seeds from one initial structure, 1.2 ns, and CPU double only, without a
predefined equivalence margin.

## 6. Throughput

**Issue:** The throughput ratios were measured on one workstation for two models. They
depend strongly on the neighbor list interval: with `nstlist = 4` instead of 80, CPU
double fell from 1.52-1.71x to 0.63-0.70x of LAMMPS CPU double, and GPU mixed from
8.85-9.55x to 3.70-4.02x (SI Table S27). LAMMPS accelerator packages were not
benchmarked.

## 7. Configuration Through Environment Variables

**Issue:** Several LAMMPS conventions are set through `GMX_PCFF_*` environment variables
that the TPR file does not record (`README.md`, section 5.2). The next release is planned
to replace them with MDP options.

## 8. Historical Limitations

The `v1.0.0-rc1` wording and the May 2026 milestone limitations (10 ns transport
screening, 147.315 ns/day strict GPU speed with PME on the CPU) are superseded. Historical
reports are retained as evidence, but they are not active issue definitions unless listed
in [Current Active Issues](current_active_issues.md).
