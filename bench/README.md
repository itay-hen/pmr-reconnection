# Time-matched validation

Each comparison targets one second Rényi entropy in nats on an open Heisenberg lattice with unit XX, YY and ZZ couplings in Pauli units. The sites are numbered from zero in row-major order. The cuts are {0,1} for 2 by 2, {0,1,3} for 2 by 3, and {0,1,3,4} for 3 by 3. The last case uses H32. The direct methods calculate all prefixes of each listed cut in the same time budget. Only the last prefix is scored.

## External baseline

[build.py](build.py) reads the upstream commit from a separate local clone with git show. It uses the original H32 header or regenerates smaller cases with the upstream preparation program. The script patches a disposable copy for reproducible seeds, the listed parameters, a warm-up round-trip counter and elapsed time. The full driver, local moves, one-draw segment exchange, geometric ladder over a factor of 100, swap interval 5, qmax 500, high-temperature correction, and all-sample MBAR point estimator are preserved.

The CPU time printed by the original program under the name Wall time is ignored. The BENCH_RESULT line uses MPI_Wtime. A cold job measures both the alpha 1 and 2 phases, including warm-up, swaps, saved samples and point solves. No partition function is reused. For point estimation we exclude MPI initialization, compilation, optional diagnostics after sampling and the final bootstrap interval calculation. The two internal resamples are incidental and their printed errors must be ignored. Uncertainty here is across independently seeded jobs.

| Series | Rungs | Updates before recording per rung and phase | Records per rung | Updates between records | Jobs per cell |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 8 | 1600 | 192 | 10 | 12 |
| control and long | 32 | 32000 | 40 | 640 | 8 |

The short series at beta 0.3, 0.5 and 1.0 tests limited budgets. Its ladder often fails the production warm-up criterion. Out-of-range estimates are included in RMSE and counted. The 32-rung series tests all three sizes at beta 0.5 and nine spins at beta 0.3. It restores the production ladder and stride but has fewer samples than a production campaign. Both are single-rank runs on a shared workstation. Several independent jobs ran concurrently. They give no estimate for 32 dedicated ranks.

## Direct solvers

[timed.cpp](timed.cpp) uses a steady clock for setup, warm-up and sampling. The time limit is the measured point-estimator time of the corresponding external job. The stopping rule is checked after every 64 steps. Keep all repetitions after rejections. The word and cycle methods discard 8192 initial proposals and the graph method discards 1024 sweeps. All use log bias 0.35 times prefix length. The general method groups one bond per family. The graph sampler includes the divided-difference correction in both the transition and the measurement. The additional cycle series was introduced after inspecting the basic trajectories.

For a time overrun larger than 1 percent, the driver repeats the affected direct timing with its original seed, with up to eight attempts. If the baseline timer disagrees with the independent enclosing clock because of a system suspension, rerun that baseline first. No sample is selected by the size of its statistical error. The supplied data use this rule. For fresh runs the validation script stops if the clocks are inconsistent. A saved direct trial may be replayed with its recorded step count as the final positional argument of the timed executable. Use a zero final argument to stop by wall time.

## Reading the results

The RMSE is the square root of the mean squared difference of individual finite-time estimates from the exact entropy. Each random draw in the paired bootstrap resamples complete budget identifiers with replacement. A ratio above one favors direct PMR. The intervals are pointwise percentile intervals based on 20000 resamples. With 8 or 12 jobs per cell they are descriptive. Plot labels show median paired durations. The budget changes between cells. Neither the largest ratio nor a line through the three lattice sizes establishes a scaling exponent.

[validate.py](validate.py) compares the PMR tables with the physical spin Hamiltonian after local conjugations and checks the exact partial traces through two independent indexing conventions. [summarize.py](summarize.py) checks the matched run manifests and timing tolerance before writing the combined comparison table. The folder contains no vendored PT or MBAR implementation.

## Collective updates at fixed sweep count

The within-solver study uses [tables_v34.py](tables_v34.py). From the repository root run the following commands.

    python3 verify.py
    python3 bench/tables_v34.py results/tables --exe build/collective --figures results/figures

Use a new results folder for fresh trials. Omit the --exe argument to reanalyze the saved blocks. The two modes differ only in the choice of local transitions. Both run the table reader, with identical PMR inputs, initial configurations, biases and seeds within each pair. The seed fixes the start, and the random streams subsequently diverge. Automatic mode uses an entire table wherever the equality test succeeds. Pairs-only mode draws a partner for each transition.

There are 24 runs per mode per case. Each run discards 4096 sweeps and measures 32768. The fraction changing both quantities records accepted changes of both the replica connection and the physical sequence of replica and operator indices. The script calculates the RMSE of a single finite run against diagonalization and resamples the matched seeds. Elapsed seconds in the manifest include process launch and output. These measurements use a fixed number of sweeps. The single-rank wall-clock comparison above uses separate programs and budgets.
