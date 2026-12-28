# Chain of alternating spins 1/2 and 1

- `src/`: the direct sampler. It differs from `../direct/words` only in updating the classical energy from the diagonal terms that a hop touches. Output was identical on two test inputs. `src/timed.cpp` with `sets.hpp` and `bridge.hpp` was used for the short trials.
- `ed/`: N=8. `prod/`: N=16 and 32. `rep/`: second series for N=16, order three, beta=1 and 2. `all.sh` in each lists the parameters and seeds. Inputs are `.txt`, biases `.json`, and block means `.csv`. Files with `_t0` to `_t4` belong to the preliminary runs that set the biases.
- `mpo.py N beta steps bond`: tensor network reference, written to `ref_*.json`.
- `calib/`: short trials, including the comparison of update schemes.

Recompute all entropies and errors from the saved blocks:

    python3 summary.py

This rewrites `first.csv` (first series only) and `final.csv` (second series where available). To repeat a run, build the sampler and place it in the folder of the series:

    c++ -std=c++20 -O3 -o prod/fast src/fast.cpp
    cd prod && ./fast mix_N16_b0.5_a2.txt 250000 10 200000 211000
