#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
CXX=g++
for test in test_baseline test_ltc_x test_guards; do
  "$CXX" -std=c++17 -O2 -mavx2 -mfma -I. \
    ltc_x/core/ltc_x.cpp ltc_x/core/ltc_baseline.cpp ltc_x/core/guards.cpp \
    "ltc_x/core/$test.cpp" -o "build/$test"
  (cd build && "./$test")
done
