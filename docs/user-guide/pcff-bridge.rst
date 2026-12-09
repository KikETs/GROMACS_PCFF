.. _gmx-pcff-bridge:

GROMACS-PCFF bridge
===================

This page summarizes the PCFF/Class2 bridge in this derived fork. It is not a
claim about upstream |Gromacs|. The repository ``README.md`` is the user guide:
it gives the build, conversion, and run commands, and this page follows it.

Current source of truth
-----------------------

* ``README.md``: installation, conversion, MDP settings, environment variables,
  supported inputs, validation status, and execution paths.
* ``docs/current_status_note.md``: the current claim boundary, based on the
  evaluation of revision ``1481bc65340ffa2c9ef722cef288fc37f9718b1b``
  (tag ``paper-20260907``) reported in the paper *GROMACS_PCFF: Implementation,
  Numerical Evaluation, and GPU Performance of PCFF in GROMACS*.
* ``docs/current_active_issues.md`` and ``docs/known_limitations.md``: open
  issues and limitations.
* ``docs/releases/paper-20260907.md``: changes after the evaluated tag and the
  plan for the next release.
* ``docs/history/README_development_20260908.md``: the development record,
  including the earlier PT8/M11 milestone scope.

Supported inputs
----------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Item
     - Supported
   * - Input file
     - LAMMPS ``atom_style full`` data file with inline Class2 coefficient
       sections, as written by LUNAR or by LAMMPS ``write_data``.
   * - Box
     - Orthorhombic only. Triclinic boxes are rejected.
   * - Pair style
     - ``lj/class2/coul/long`` with ``pair_modify mix sixthpower``. Explicit
       ``pair_coeff`` overrides between different atom types are not supported.
   * - Special bonds
     - ``special_bonds lj/coul 0.0 0.0 1.0``: 1-2 and 1-3 pairs excluded,
       1-4 pairs unscaled.
   * - Bonded styles
     - ``class2`` bond, angle, dihedral, and improper styles with all of their
       cross terms.
   * - Parameters
     - Used as given. The converter does not assign atom types or parameters,
       and coefficients annotated as unassigned keep their values (often zero).

A data file does not record the mixing rule, the exclusions, or the
reciprocal-space settings. The converter cannot detect a model that uses other
settings; check them in the LAMMPS input.

Validation status
-----------------

The paper evaluates revision ``1481bc6`` against LAMMPS CPU double:

* Static forces for 139 configurations from 17 polymer electrolyte systems
  agree to a maximum relative RMS difference of 1.3e-6 (CPU double) and
  4.6e-5 (GPU mixed). Two further configurations need a larger LAMMPS ghost
  communication cutoff and remain diagnostic.
* In 1 ns NVE runs of one 7,060-atom state, CPU double showed less energy drift
  than LAMMPS; mixed-precision runs drifted more.
* In 1.2 ns NPT runs at 353 K and 1.01325 bar (1 atm) from three velocity seeds,
  CPU double densities matched LAMMPS within 0.007 g cm\ :sup:`-3`. The
  comparison covers one model, one initial structure, and CPU double only, and
  no equivalence margin was set in advance.
* GPU trajectories, like those of unmodified |Gromacs|, exceed strict
  run-to-run and restart reproducibility criteria.
* Transport properties have not been compared with LAMMPS for this revision.

Execution paths
---------------

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Path
     - Use
     - Throughput relative to LAMMPS CPU double
   * - CPU double (``gmx_d``)
     - Reference calculations and checks of a new model
     - 1.52-1.71x
   * - CPU mixed (``gmx``)
     - CPU production when double precision is not required
     - 2.31-2.49x
   * - GPU mixed (``gmx``)
     - Screening and production after ensemble checks
     - 8.85-9.55x

The ratios were measured for two 7,400-7,700-atom models on one workstation
(Ryzen 9 9900X, RTX 5070 Ti) with ``nstlist = 80`` (40 fs). With
``nstlist = 4`` (2 fs), CPU double reached 0.63-0.70x and GPU mixed
3.70-4.02x.

Required checks for a new model
-------------------------------

A successful conversion does not establish that a new chemistry or ensemble is
supported. Before production, follow the checks in section 5.4 of
``README.md``: compare parameters and static forces with LAMMPS, run a short
NVE test, compare the ensemble for the pressure and thermostat settings you
plan to use, and test restarts on the chosen execution path. Validate transport
observables separately.

LAMMPS conventions that have no MDP option are currently selected with
environment variables (``README.md``, section 5.2). The next release is planned
to replace them with MDP options.

Non-claims
----------

Do not make these claims from the current repository state:

* Support for PCFF chemistry, typing, or parameter assignment beyond the
  supplied coefficients.
* Ensemble agreement beyond the tested model and protocol, or for GPU NPT runs.
* LAMMPS-vs-GROMACS transport agreement.
* Bitwise reproducibility of GPU trajectories.
* That coefficients annotated as unassigned in a source model are physically
  appropriate.
