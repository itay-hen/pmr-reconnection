# Direct replica reconnection in PMR-QMC

The direct solver computes reduced-state Rényi moments from one ensemble at a fixed temperature. It has no MPI, parallel-tempering or free-energy solver dependency. The implementation is derived from the direct modules in [itay-hen/pmr-renyi at e66cfc4](https://github.com/itay-hen/pmr-renyi/tree/e66cfc4b0cad8f08220b331779df6570c0c35db8/direct). The optional comparison builds an external baseline from a separate checkout.

## Direct replica reconnection

[words/pmr.hpp](direct/words/pmr.hpp) works at a single inverse temperature. On each ordered sequence of replica-tagged PMR shifts it reconstructs the roots for every requested subsystem. Sites outside the subsystem close within each copy. Sites inside close around the cycle of copies. Unused root labels contribute an inverse multiplicity. The code evaluates the hopping amplitudes and a single exponential divided difference anew for each admissible connection.

For a family of subsystems containing the empty set, the chain samples the sum of the absolute path weights multiplied by fixed positive biases. The output columns `pK`, `reK` and `imK` are block means of the conditional probability of connection K and its product with the real and imaginary parts of the phase. For integer order `a` the moment is the ratio of the pooled `reK` to `re0` multiplied by `eta0 / etaK`. Divide its negative natural logarithm by `a-1` for entropy in nats. Compare independent runs and retain their pairing across cuts. Nonpositive sample means, unresolved phases and poor mixing require investigation.

[graphs/thermal.cpp](direct/graphs/thermal.cpp) adds optional collective moves for Ising and bipartite Heisenberg models. Its `weighted` mode uses the PMR divided difference in both acceptance and the pre-acceptance graph observable. See [graph notes](direct/graphs/README.md). The graph decompositions are model specific. The general code accepts finite local dimensions, arbitrary subsystems, state-dependent hops, diagonal controls, zeros and complex phases. Neither sampler guarantees efficient equilibration.

## Quick check and one run

Use C++20 and Python 3.10+ with NumPy, SciPy and Matplotlib. Set `CXX` to select a compiler executable. Run from the repository root.

```sh
python3 verify.py
python3 direct/words/examples.py build/models
build/direct build/models/mixed3.txt 8192 128 1024 129000 > build/example.csv
```

The four required arguments following the model are warm-up steps, blocks, steps per block and seed. The checks include explicit enumeration through order eight, exact partial traces, independent small-system and free-fermion checks, and a regression test for the divided-difference weight.

### Choosing an update

Start with the word sampler. It needs the Hamiltonian tables and a family of connections. When translations of order two have linear dependencies, the `--cycles` flag enables [cycle replacements](direct/words/cycles.hpp). A basis of products giving the identity is obtained by binary elimination. With probability 0.30 the sampler proposes replacing a consecutive part of one replica by the unused members of such a product. A random reordering and interleaving is included in its proposal probability. The move changes bond parities that a single-family refresh can leave fixed. Without dependencies the code uses the original sampler.

```sh
build/direct build/n9_b0.5.txt 8192 128 1024 7390300 --cycles > build/word.csv
build/thermal h32 9 2 4 0 0.5 0.35 weighted 1024 128 1024 11830300 > build/graph.csv
```

These examples estimate the same four-site subsystem of the nine-spin Heisenberg model. The graph calculation uses a local change of basis and the `weighted` pre-acceptance measurement. Each job is a single stochastic run. Use multiple starts to assess equilibration. The supplied single-run examples are for the interface only.

### Timed block heat bath

The `--timed` flag adds the update of [timed.hpp](direct/words/timed.hpp) after every N steps, N being the number of sites. It first draws one connection with its conditional probability and lifts the word to event times drawn from their exact conditional law. Under a fixed connection the history of a site is a closed loop inside one copy, or one loop that passes through the copies of a replica cycle in order. The update redraws one such loop of a block of sites given the rest of the configuration. It adds virtual events, then resamples the block states on the resulting grid from the product of transfer matrices. Connection and times are then discarded. No acceptance test is involved, since the chain samples absolute weights and the phases enter the estimators only. Blocks are single sites, and pairs of sites that one hop moves together when the product of their dimensions is at most `PMR_TIMED_CAP` (a compile-time constant, 4 by default). The construction follows `trajectory.hpp` of [itay-hen/upmr-qmc](https://github.com/itay-hen/upmr-qmc).

```sh
build/direct build/models/mixed3.txt 8192 128 1024 129000 --timed > build/timed.csv
```

Without the flag the output is unchanged. The flag combines with `--cycles`. `--timed-only` replaces the ordinary steps and is meant for tests. It is not ergodic when a hop moves more sites than a block holds, or when hops that no block contains can only be created together. `python3 tests/check_timed.py` compares all three modes with exact traces on small models. On the four-site and three-site examples the update about halved the scatter between runs at about six times the CPU time, so it gave no gain at equal cost there; larger models were not measured.

## User-supplied Hamiltonians

The plain text format is white-space delimited. See [examples.py](direct/words/examples.py) for complete examples.

1. Give `N alpha beta number_of_terms number_of_connections`, followed by the N local dimensions.
2. For each term give `support_size group`, the zero-based site indices, the shifts modulo the local dimensions and the table of real-imaginary pairs. Each pair is an amplitude of **K = −H at the departure state**, indexed by the support in the given order, last site fastest. A site with shift zero can control a hop. For diagonal terms use group −1, zero shifts and real entries. Group nonzero shifts into consecutive proposal families starting at zero. Omit identically vanishing hopping terms. Supply Hermitian matrix elements including their reverse transitions.
3. For each connection give `log_eta size sites...`. Put the empty connection first. Subsystems can overlap or be disconnected. The example bias is `(alpha-1) log(dim A)`.

For a custom connection use `log_eta -1` followed by a replica permutation per site in site order. List the target replica of each outgoing leg in order from 0 through `alpha-1`. For example, `0 -1 1 2 0 2 0 1` on two sites and three replicas connects the first site forward and the second backward. The resulting ratio is the third moment of the partial transpose. Retain the imaginary part for general complex contractions. The entropy formula applies to ordinary cyclic subsystem connections. [test.py](direct/words/test.py) checks partial transposition and a two-cycle with a spectator replica by exact enumeration.

This reference evaluator guards the range of the scaled diagonal nodes at 650 and also has size limits on arrays and Poisson draws. These are implementation bounds. Large supports may require exponentially large amplitude tables. Dense matrix calculations appear only in small-system tests and analysis.

## Tests and reproduction

`python3 verify.py` compiles the executables in `build/`, enumerates short words, checks a partial transpose, tests the graph weights and compares all nine rotated benchmark matrices and cuts with independent calculations. It also checks the cycle acceptance factors for 1,188 choices of block length and multiplicities. The hosted workflow is configured to run the same tests on Linux. For the local benchmark we used Apple Clang 21, Python 3.13 and MPICH 5.0.3 on arm64. Seeds specify the sampling design. Floating-point arithmetic and C++ random distributions may give different trajectories on other platforms.

Run these commands from the repository root. Use the separate archive to reanalyze saved blocks. A fresh simulation requires an unused results directory.

```sh
python3 reproduce_v32.py analyze results
python3 reproduce_v32.py direct fresh
python3 reproduce_v32.py compare fresh --base /path/to/pmr-renyi --jobs 8
```

The last command is optional and computationally expensive. It requires MPICH or a compatible local MPI compiler. Set `MPICXX` to an absolute compiler path if it is outside PATH. The external checkout must contain commit `73f924bd8168cad082e899b975bef3a932e1a931`. No checkout or remote is modified. [Benchmark notes](bench/README.md) describe the timing boundaries and statistical limitations. Use `python3 reproduce_v32.py plots results` to reanalyze the benchmark only.

| Results subdirectory | Contents |
| --- | --- |
| words | 144 general runs, mixed dimensions and phase checks |
| pmrgraph | 60 collective runs including two square-lattice estimators |
| long | 48 long open-chain runs |
| repeat3 | 24 further third-order runs after a start dependence check |
| data, followup | 216 exploratory and 120 follow-up runs, kept separate |
| comparison | 108 short and 32 longer time budgets, with paired direct measurements |
| figures | Regenerated vector plots and schematics |

Only source code, tests and program documentation belong in the repository. The original divided-difference evaluator used for the collective update is retained with its [license](direct/graphs/LICENSE.overlapPT).

## Optional native v37 spin updates

Set UPMR_GENERAL to the absolute path of [upmr-qmc/general at 6d869d9](https://github.com/itay-hen/upmr-qmc/tree/6d869d9e96a62937ef8e0679addfbe8b5e99cd71/general) from [upmr-qmc PR 1](https://github.com/itay-hen/upmr-qmc/pull/1). The default build is independent of this checkout. The [shared spin-½ API](https://github.com/itay-hen/upmr-qmc/blob/6d869d9e96a62937ef8e0679addfbe8b5e99cd71/general/SPIN_HALF.md) evaluates the physical PMR modulus at the requested β with packed XOR flips and parity masks. It supports local and subcycle moves, both re-rooting laws, reversal, exchange, relation refresh, worm and rotation, both block samplers, clusters, bridges, split/join, composite edits and Euler tours.

Compile closed_proposal.cpp as a separate C++17 translation unit. Add -DPMR_V37 and the include path to the host, then link v37.o. No network access is needed at run time.

    c++ -O3 -std=c++17 -c "$UPMR_GENERAL/closed_proposal.cpp" -o v37.o

The default host draw uses the mixture. To choose a particular kernel compile the host C++ code with e.g. -DPMR_SPIN_MOVE=timed, -DPMR_SPIN_MOVE=confluent or -DPMR_SPIN_MOVE=supported_worm. Missing supports and open endpoints give self-loops. Keep the ordinary updates for connectivity. A different host measure requires the full target ratio and the reverse proposal correction from the engine. The tests below exercise small models. Measure the slow observable separately before choosing a production schedule.

Build direct/words/direct.cpp as C++20. One in eight step calls selects a root copy and the aggregate word. For binary dimensions the proposal uses the physical diagonal (local tables of up to 20 sites) and aggregate Poisson rates summed over copies and terms of the same displacement. The outer check includes all interactions, the cut score, the tagged Poisson density and the reverse probabilities for uniform term and copy assignments. Individual copies can be open. Mixed dimensions use the general auxiliary kernel. The independent --timed option remains available.

    python3 direct/words/v37_ed.py "$UPMR_GENERAL"

Twelve independent seeds check replica moments on a qubit, a ring and a mixed-dimension fixture, including a ring run with --timed.
