# PCFF GPU validation

`run_tests.py --build /absolute/cuda-build --output /new/evidence` runs 43 selected cases individually: 29 GPU counterparts of the 33 CPU mechanics instances (four CPU SIMD specialization instances have no GPU counterpart), the six existing GPU mechanics cases, and eight existing hybrid per-level force cases omitted from the earlier closeout filter. Existing numerical tolerances are preserved; failures are reported, not converted into skips.

CUDA, Nsight Systems and a compatible device are needed for profiles. `--no-profile` retains XML and simulation artifacts but does not establish kernel execution from a CUDA trace. A test must execute exactly one case and must not skip to count as passing. Default GPU affinity probes request 2 and 12 OpenMP threads; the affinity test explicitly disables the production cap for that request and checks the log.

The force-only diagnostic harness keeps environment output paths stable within an oracle/candidate test and copies each run's diagnostics before reuse. It does not repair the engine's broader same-process environment-cache limitation. Run each case in a fresh process as the script does.

The numerical kernel, thermostat, checkpoint code, and tolerances are unchanged. See the generated evidence report for retained strict failures. Do not interpret a CUDA build of `listed_forces-test --gtest_filter=*Pcff*` as GPU kernel coverage: its 28 original cases execute CPU formulas/SIMD or host admission logic.

## Shared-prefix checkpoint regression

`check_shared_prefix.py` (Python + NumPy) preserves a checkpoint from the
uninterrupted run and resumes it twice in fresh CLI processes. Use a short TPR
with position and velocity output at the split/final steps. The default strict
maximum-component tolerance is 2e-4 nm / nm ps^-1. CPU runs use `-reprod`;
GPU runs retain the existing non-reproducible GPU force path. This diagnostic
complements, and does not replace, the independent full/first/resumed test.

```sh
GMX_PCFF_EXACT_RESPA_ALLOW_LINEAR_COM_REMOVAL=1 python check_shared_prefix.py \
  --gmx /path/to/gmx --tpr /path/to/full.tpr --backend cpu \
  --split-step 200 --output /new/output/directory
```

The September 2026 corrections evaluate the SIMD Class2 bond length with a
residual correction and the GPU bond length with a direct square root before
subtracting the equilibrium length. Exact r-RESPA now removes scheduled COM
motion before forming the kinetic state consumed by the thermostat. Reference
force and restart tolerances are unchanged.
