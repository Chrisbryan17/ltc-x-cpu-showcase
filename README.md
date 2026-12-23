# LTC-X CPU evaluation subset

Runnable C++ research code for a factorized liquid time-constant model, with
synthetic correctness checks. **Source available for local noncommercial
evaluation, not OSI open source.**

## Build and test
Requires an x86-64 CPU supporting AVX2 and FMA, a C++17 compiler, and a POSIX shell.
The provided build intentionally does not enable OpenMP or the optional rational
activation approximation.

    sh run_tests.sh

No network access, model downloads, or datasets are used. Binaries and generated
test logs stay in the local build directory and are not release inputs.

## Included
- Semi-implicit LTC-X update and an explicit-Euler reference baseline.
- Aligned storage, numerical guards, and three source test programs.
- Small portability/logging/test-isolation patches, recorded in RELEASE-PATCHES.diff.

The baseline and LTC-X use **different integration dynamics**. Their timings must
not be represented as an equivalent-output algorithm speedup. This source release
makes no new throughput or model-accuracy claim. Historical CPU results are not
freshly reproduced by these tests.

## Important limitations
This is a single-thread research prototype, not a production library. No
thread-safety, arbitrary-shape/input validation, ARM portability, full stability
proof, INT8 parity, training result, or classification accuracy is established.
Callers must supply valid indices, buffers, dimensions, positive timestep, and
appropriate parameters. Guard counters/logger are global; enabling OpenMP or
concurrent model calls is outside this release's tested scope. Optional rational
activation code is present historically but not enabled or validated here.
Finite synthetic test trajectories do not prove general dynamical stability.

## Rights
See LICENSE and NOTICE.md. Hosting-platform agreements can independently grant
rights that this license does not revoke.

## Additional INT8 experiment
The independent [INT8 experiment](int8_experiment/README.md) exports an original row-wise quantization branch with small synthetic error tests. It has its own build and boundaries; this does not turn the base release into a verified ARM port or establish general INT8 parity.
