# Rényi entropies from sequences with cuts

`cuts.cpp` calculates ln G_A, where G_A = Tr_A (Tr_B e^{-beta H})^alpha, for one subsystem A at all temperatures of a ladder. The alpha replicas form one sequence of permutations. It closes as a whole on A and is divided by alpha-1 cuts into segments, each of which closes on B. The ladder begins at infinite temperature, where G_A is a count of states, and is set by the Hamiltonian, the order and the temperature:

    beta_j = beta (j/K)^2,  K = ceil(2 sqrt(Lambda))

Lambda is the mean length of the sequence in the reference distribution, with half the spread of every diagonal term added. The entropy is S = (ln G_A - ln G_0)/(1 - alpha), where G_0 = Z^alpha belongs to the empty subsystem. Every subsystem requires a run of its own. The number of sweeps is the only choice.

## Use

Requirements: a C++20 compiler and Python 3.10+ with NumPy and SciPy. All commands are run in this folder.

    python3 test.py                                   # compiles build/cuts and checks it, a few minutes
    build/cuts data/ring_a2.txt 2 1 40000             # input, subsystem number, seed, sweeps

The output is one JSON line with `beta`, `lnG`, the mean phase (`re`, `im`) and diagnostics of the sampling (`accept`, `swap`, `trips`, `length`, and the two halves `lnG_first`, `lnG_second`). For weights that are not all positive, add the logarithm of `re` to `lnG`. Subsystem 0 is the empty one.

The input format is the one described in the main README. The biases in front of the subsystems are read and not used. `models.py` writes the inputs of the paper and can serve as an example.

## Reproducing the results

    python3 analysis.py                               # tables in build/ from the saved runs
    python3 run.py NEW_FOLDER PROCESSES CASE ...      # new simulations, cases and seeds in cases_paper.py

`run.py` skips runs which are already in the folder. Random number distributions differ between standard libraries, so that other platforms give statistically equivalent rather than identical runs.

| File | Contents |
| --- | --- |
| `data/*.txt`, `*.jsonl` | Inputs, and one line per run |
| `data/square_exact.json` | Exact entropies of the 4 x 4 lattice: `square_exact.py 0 1 ... 8`, then `square_exact.py merge` (about 300 MB of intermediate files) |
| `data/tn_N_BOND.json` | Tensor network entropies of the alternating chain: `path.py N BETA STEPS BOND` with a step of 0.1 |
| `data/tnlnz_N.json` | ln Z of the same chains: `tnlnz.py` |
| `data/*_noswap.jsonl` | Runs without exchanges between temperatures |
| `data/square_a2_long_cycles.jsonl` | Runs with cycles which were not shortened. They are not equilibrated: ln G_0 is 73.54(8) at beta = 1, the exact value being 74.33 |
| `enumerate.py` | Sum over all sequences through order seven, compared with exact traces |

For half of the 4 x 4 lattice at alpha = 2 and beta = 0.5 there are 224 runs. The first 32 deviated by 3.6 errors. Two further independent series of 32 and 160 runs agree with the exact value, and all runs are combined.

## Limitations

The sampler does not remove the sign problem and does not guarantee equilibration. Errors of ln G_A and ln G_0 can cancel in the entropy, so ln G_0 should be compared with a known ln Z where possible. The exponents of a segment are limited to 650.
