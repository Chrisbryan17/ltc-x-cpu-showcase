# Verification
On 2026-12-23, the three source test executables completed successfully after the
documented release patches: baseline arithmetic, LTC-X parameter/alignment/100-step
finite-trajectory checks, and numerical-guard checks. Build used C++17, -O2,
-mavx2, -mfma, without OpenMP or RATIONAL_TANH. Assertions were enabled.
These are synthetic functional checks, not a general stability proof, performance
benchmark, or model-accuracy validation. The original Windows allocator and
open-log deletion behavior were patched explicitly; this is not an unchanged
Linux reproduction of the historical snapshot.
