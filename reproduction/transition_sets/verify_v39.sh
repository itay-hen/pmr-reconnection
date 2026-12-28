#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python3 models.py
python3 control.py
for prog in timed check check_bridge control check_control replay
do
    "${CXX:-c++}" -std=c++20 -O3 -Wall -Wextra "$prog.cpp" -o "$prog"
done
./check
./check_bridge
./check_control
