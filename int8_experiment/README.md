# LTC-X row-wise INT8 experiment
Recovered source from the original quantization branch, reduced to an in-memory synthetic evaluation. Recurrent/input weights are row-wise INT8; activations are rounded and saturated to [-127,127]; accumulation uses int32. States and time constants remain floating-point.

## Run on x86-64 with AVX2/FMA
From this directory:
    mkdir -p build
    g++ -std=c++17 -O2 -mavx2 -mfma -DUSE_INT8_QUANT -I. test_int8.cpp ltc_x/core/ltc_x.cpp ltc_x/core/guards.cpp -o build/test_int8
    ./build/test_int8

These flags require supported hardware. The scalar INT8 fallback is exercised on x86; the float path uses AVX2/FMA. Original NEON code is retained inside the source conditional but has NOT been compiled or run on ARM. This is not a verified ARM port.

## Boundaries
12 small deterministic trajectory fixtures compare quantized and float paths over 50 steps each, with a fixed 0.005 maximum absolute-error gate. The gate is a fixture criterion, not a general error guarantee. Additional tests cover zero state, input saturation and constructor bounds. No model training, dataset accuracy or performance result is reproduced. In particular, the historical 2.11x timing is not a result of this release.

Use trusted finite weights/states and valid indexed setters. Inputs outside [-1,1] saturate; no arbitrary-input equivalence is claimed. Dimensions are bounded to 1..4096, dt positive finite, and default standard tanh is tested. This is a research API, not a hardened model-serving boundary.

## Source changes
The binary weight-file loader was omitted; no model/data files are shipped. Constructor bounds were added. Allocator and logging fixes reuse the already published CPU showcase. The numerical INT8 quantization/step bodies remain original. See PROVENANCE.md. Evaluation license at repository root applies.
