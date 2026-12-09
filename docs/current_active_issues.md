# Current Active Issues

This file lists unresolved issues for revision `1481bc65340ffa2c9ef722cef288fc37f9718b1b`
(tag `paper-20260907`). Numbers come from the paper *GROMACS_PCFF: Implementation,
Numerical Evaluation, and GPU Performance of PCFF in GROMACS* and its Supporting
Information (SI). The current claim boundary is in
[Current Status Note](current_status_note.md).

## Superseded Since The May 2026 Issue List

- **Transport duration of 10 ns.** The paper's source cohort contains 20 ns production
  runs for 47 system/replica combinations from 17 systems (SI Tables S5 to S9), and the
  retained transport analyses cover 2 to 20 ns, with 50 ns extensions for system 14741.
  The duration is no longer the blocker; validation with the evaluated revision is
  (issue 1).
- **GPU production below 200 ns/day.** The May 2026 value, 147.315 ns/day, was measured in
  strict mode with PME on the CPU (`-nb gpu -pme cpu -bonded gpu -update cpu`). With PME
  on the GPU (`-pme gpu`) and `nstlist = 80`, the paper measured 394.573 and 390.838
  ns/day for models 14764 and 26854 (SI Table S27). With `nstlist = 4`, the same setup
  gave 169.069 and 167.115 ns/day.
- **TP1 `dense_salt_polymer` thermal runaway** and **Gate I CPU conditioning** remain
  resolved as recorded in the development milestones.

## Active Issues

### 1. Transport Properties Are Not Validated For The Evaluated Revision

Current evidence:

- No transport comparison with LAMMPS was run with revision `1481bc6`.
- Earlier builds gave CPU double Nernst-Einstein conductivities differing from LAMMPS by
  -28.45% to +4.63% for seven systems over 2 to 20 ns (build `f848baf342-dirty`, three
  trajectories per path), and by -22.79% to +18.68% for system 14741 depending on the
  analysis window (build `538b2ba1d7`). A May 2026 report with unspecified CPU precision
  gave +30.6% (SI Table S38).
- The 10 ns HTP-MD-style cNE0 screening of May 2026 differed by 182.67% between GROMACS
  CPU (0.00215901 S/cm) and GPU (0.00610284 S/cm). It remains a diagnostic only.

Required next action:

- Repeat the LAMMPS, GROMACS CPU double, and GROMACS GPU transport comparison with a
  current revision, with more trajectories per path and block analysis.

### 2. GPU Trajectories Exceed Strict Reproducibility Criteria

Current evidence:

- GPU mixed continuations exceeded the 2e-4 nm/ps velocity criterion in NVE and NVT
  (0.003628 and 0.007750 nm/ps; SI Table S22). Six of 43 GPU mechanics cases failed
  their continuation criteria (SI Table S31).
- All 40 GPU endpoint comparisons exceeded the criterion for both the PCFF model and an
  unmodified GROMACS water control, also without checkpoint restoration (SI Table S24).

Required next action:

- Test ensemble distributions of GPU continuations, and check for a PCFF-specific
  contribution with a closer control.

### 3. Mixed-Precision Energy Drift

Current evidence:

- In 1 ns NVE runs of one state, GPU mixed slopes were 0.054842 to 0.091921
  kJ mol-1 ps-1 (mixed precision at most 1.302e-5 per atom), compared with -0.000801 to
  0.001911 for CPU double and 0.014546 for LAMMPS (SI Tables S14 and S15).

Required next action:

- Run longer and replicated NVE tests, and an NPT comparison on the GPU path.

### 4. Environment-Variable Configuration

Current evidence:

- The evaluated revision selects several LAMMPS conventions through `GMX_PCFF_*`
  environment variables (SI Table S1; `README.md`, section 5.2). The TPR file does not
  record them.

Required next action:

- Replace them with MDP options in the next release (see
  [releases/paper-20260907.md](releases/paper-20260907.md)).

### 5. Unassigned Source Coefficients

Current evidence:

- All 17 source systems contain coefficients annotated as unassigned, including bond
  stretching terms in two systems; the two detailed models contain 250 such records
  (SI Tables S6 and S30). The converter preserves them, mostly as zeros.
- The two diagnostic configurations of replica 1416701 involve a bond type with zero
  equilibrium distance and zero energetic coefficients (SI Table S34).

Required next action:

- Assess the effect of these parameters with the source parameterization before
  production use of the affected systems.

### 6. Broad PCFF Chemistry Remains Out Of Scope

The bridge converts supplied parameters and does not type atoms or assign parameters.
A new chemistry needs its own parameter, force, propagation, and ensemble checks
(`README.md`, section 5.4).

## Not An Issue By Itself

- CPU double and GPU mixed trajectories are not expected to be bitwise identical.
- CPU/GPU pressure mean differences in NVT production are diagnostics, because
  instantaneous pressure fluctuations are large.
