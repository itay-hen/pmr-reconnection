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

[validate.py](validate.py) compares the PMR tables with the physical spin Hamiltonian after local conjugations and checks the exact partial traces through two independent indexing conventions. [summarize.py](summarize.py) checks the matched run manifests and timing tolerance before writing the combined comparison table. The timed `graph` solver uses the spin implementation. These timings give no estimate of the speed of random pairing.

## Offline checks

After extracting the [v34 data](../README.md#reproduce-v34), run the following from the repository root to reanalyze just the time-matched comparison. Keep the two binary files in each run directory. No MPI installation or external checkout is needed.

```sh
python3 reproduce_v32.py plots results
python3 refit.py
python3 contrasts.py
```

All paths below are relative to `results/comparison/`.

* [refit.py](../refit.py) reads each `pt.json` and the reduced potentials in `renyi_samples_a1_r0.bin` and `renyi_samples_a2_r0.bin` (little-endian doubles, one column per temperature). It independently solves the two MBAR systems. Expect 108 rows in `short_audit.csv`, 8 in `control_audit.csv` and 24 in `long_audit.csv`. The column `difference` is the independent entropy minus the recorded result. The column `anchor_bias` compares the high-temperature approximation with an exact trace. A small solver residual does not establish equilibration.
* [contrasts.py](../contrasts.py) reads `control/estimates.csv` and `long/estimates.csv` regenerated by the first command. Define the gain as PT RMSE divided by direct RMSE. The four rows in `contrasts_v32.csv` give the target gain divided by the reference gain for cycles and spin graphs, first from 4 to 9 spins at beta 0.5, then from beta 0.3 to 0.5 at 9 spins. The 20,000 bootstrap draws preserve the matched methods within each point and resample distinct points independently. An interval containing one leaves the direction of change unresolved.

## Collective updates at fixed sweep count

The within-solver study uses [tables_v34.py](tables_v34.py). From the repository root run the following commands.

    python3 verify.py
    python3 bench/tables_v34.py results/tables --exe build/collective --figures results/figures

Use a new results folder for fresh trials. Omit the --exe argument to reanalyze the saved blocks. The two modes differ only in the choice of local transitions. Both run the table reader, with identical PMR inputs, initial configurations, biases and seeds within each pair. The seed fixes the start, and the random streams subsequently diverge. Automatic mode uses an entire table wherever the equality test succeeds. Pairs-only mode draws a partner for each transition.

There are 24 runs per mode per case. Each run discards 4096 sweeps and measures 32768. The fraction changing both quantities records accepted changes of both the replica connection and the physical sequence of replica and operator indices. The script calculates the RMSE of a single finite run against diagonalization and resamples the matched seeds. Elapsed seconds in the manifest include process launch and output. These measurements use a fixed number of sweeps. The single-rank wall-clock comparison above uses separate programs and budgets.

In `results/tables/summary.csv`, read `pair_over_mode` on the `auto` rows as the RMSE with pairs divided by the RMSE with automatic table selection. The ratios are 12.8 and 10.8 for the Ising and Heisenberg examples, where all tables qualify. For the mixed example only one of nine qualifies and the ratio is 0.632. The advantage of retaining whole tables on these spin examples cannot be attributed to pairing.

## Checking the mixed system

After [reproducing v34](../README.md#reproduce-v34), compare the word and pairing estimates at equal step count. Then inspect individual blocks of 1,024 pairing sweeps. The column `seam` measures accepted changes of replica connection per sweep. A proposal can be accepted while leaving the connection unchanged.

```sh
python3 - <<'PY'
import csv
from pathlib import Path
import numpy as np

def errors(folder):
    with Path('results', folder, 'summary.csv').open() as f:
        return {(r['case'], r['k']): float(r['SE']) for r in csv.DictReader(f)}

word, pairs = errors('words'), errors('pairs')
print('Median pairing/word SE', np.median([se / word[k] for k, se in pairs.items()]))
for case in ('mixed2', 'mixed3', 'mixed4', 'flux'):
    blocks = np.stack([np.genfromtxt(f'results/pairs/{case}_{i:02}.csv',
                                     delimiter=',', names=True) for i in range(24)])
    slow = blocks['seam'] < 0.05
    print(case, 'affected runs', slow.any(axis=1).sum(), 'slow blocks', slow.sum(),
          'acceptance in slow blocks', blocks['accept'][slow].mean() if slow.any() else None)
PY
```

In the archive the median standard error ratio across 20 estimates is 1.99. The numbers of affected runs out of 24 are 2, 10, 18 and 11 in the order above. Acceptance within slow blocks ranges from 98.8% to 99.4%. The 5% threshold was chosen after inspecting these data. Use it as a diagnostic and retain all runs in the estimates. This check uses the primary series only. Keep the independent repeat separate. The later study mixing word and pairing updates falls outside the v34 archive.
