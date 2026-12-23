# Verification
A new synthetic x86-64 check passed 12 trajectory fixtures, each 50 steps, comparing original row-wise INT8 and float state updates. Worst observed absolute state difference: 0.00010663, below the fixed 0.005 fixture gate. Zero state, saturation and constructor-bound checks passed. GCC 14.2.0, C++17, -O2 -mavx2 -mfma, USE_INT8_QUANT, no OpenMP.
No ARM compile/run, timing comparison, trained-weight accuracy, arbitrary-input guarantee or full stability proof. The INT8 scalar fallback runs on this hardware; AVX2/FMA is still required by the float path.
