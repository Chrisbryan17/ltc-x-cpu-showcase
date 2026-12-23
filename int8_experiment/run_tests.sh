#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
g++ -std=c++17 -O2 -mavx2 -mfma -DUSE_INT8_QUANT -I. test_int8.cpp ltc_x/core/ltc_x.cpp ltc_x/core/guards.cpp -o build/test_int8
./build/test_int8
