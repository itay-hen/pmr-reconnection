# Direct replica reconnection in PMR-QMC

The direct solver computes reduced-state Rényi moments from one ensemble at a fixed temperature. It has no MPI, parallel-tempering or free-energy solver dependency. The implementation is derived from the direct modules in [itay-hen/pmr-renyi at e66cfc4](https://github.com/itay-hen/pmr-renyi/tree/e66cfc4b0cad8f08220b331779df6570c0c35db8/direct). The optional comparison builds an external baseline from a separate checkout.

For the saved runs, start with [Reproduce v34](#reproduce-v34). For a new Hamiltonian, start with [the word sampler](#quick-check-and-one-run).

## Direct replica reconnection

[words/pmr.hpp](direct/words/pmr.hpp) works at a single inverse temperature. On each ordered sequence of replica-tagged PMR shifts it reconstructs the roots for every requested subsystem. Sites outside the subsystem close within each copy. Sites inside close around the cycle of copies. Unused root labels contribute an inverse multiplicity. The code evaluates the hopping amplitudes and a single exponential divided difference anew for each admissible connection.

For a family of subsystems containing the empty set, the chain samples the sum of the absolute path weights multiplied by fixed positive biases. The output columns `pK`, `reK` and `imK` are block means of the conditional probability of connection K and its product with the real and imaginary parts of the phase. For integer order `a` the moment is the ratio of the pooled `reK` to `re0` multiplied by `eta0 / etaK`. Divide its negative natural logarithm by `a-1` for entropy in nats. Compare independent runs and retain their pairing across cuts. Nonpositive sample means, unresolved phases and poor mixing require investigation.

[graphs/thermal.cpp](direct/graphs/thermal.cpp) adds optional collective moves for Ising and bipartite Heisenberg models. Its `weighted` mode uses the PMR divided difference in both acceptance and the pre-acceptance graph observable. See [graph notes](direct/graphs/README.md). The fast spin paths use equality constraints detected automatically by the general implementation on the same shifted tables. The general code accepts finite local dimensions, arbitrary subsystems, state-dependent hops, diagonal controls, zeros and complex phases. Neither sampler guarantees efficient equilibration.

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

## Collective updates from PMR tables

[collective.cpp](direct/words/collective.cpp) reads the same finite PMR tables as the word sampler, including arbitrary replica permutations. No graph data are required. In pairing mode each local transition is paired with an independent alternative drawn from its support with probability proportional to its magnitude. The two entries have the same joint weight in either order. The code enforces all shared labels, counts independent choices, samples a new connection and redraws its compatible labels. A single choice can change many permutations. It recomputes the PMR divided difference for the new physical sequence.

The supports are grouped by ordered site list. Each diagonal is shifted by its minimum and, when the zero input would have zero diagonal weight, padded by the maximum hop magnitude on the support or by one if it has no hops. Thus the completely zero diagonal is always available. These scalar shifts cancel in the entropy. Equal nonzero positive binary entries whose allowed tuples are exactly the solutions of leg equalities are automatically represented by independent bits. Use --pairs-only to force independent alternative draws everywhere.

    python3 verify.py
    python3 direct/words/examples.py build/models
    build/collective build/models/flux.txt 8192 128 1024 2718000 --pairs-only > build/check.csv
    build/collective build/n9_b0.5.txt 8192 128 1024 7390300 > build/h32.csv

Columns pK, reK and imK are the conditional connection probability and the real and imaginary parts of its phase-weighted value, all multiplied by the pre-test importance weight omega. Pool each column across blocks before forming ratios. The pK sum equals the block mean of omega. Columns seam, word and both report fractions of all sweeps with accepted changes to the connection, the physical permutation sequence, or both. The mean phase may be small. A large acceptance rate alone gives no assurance of mixing. Dense support tables may be exponentially large. The reference implementation scans rows to find the current transition.

The tests compare counts and complex phase sums with exhaustive enumeration. They also compare the table implementation and the earlier fast spin paths on the same decorations. The archived v32 wall times belong to the fast spin code. They measure neither the general table reader nor the forced pairing scheme.

**Check how often the connection changes.** Pairing applies to general finite tables, but constraints on neighboring labels can leave few compatible alternatives. On the four-site mixed system, the median ratio of pairing to word standard errors was 1.99 at equal step count. In some pairing runs the connection seldom changed even though nearly every proposal was accepted. Inspect `seam` by block and compare independent starts. See [the archived mixing check](bench/README.md#checking-the-mixed-system) for a reproducible example.

## User-supplied Hamiltonians

The plain text format is white-space delimited. See [examples.py](direct/words/examples.py) for complete examples.

1. Give `N alpha beta number_of_terms number_of_connections`, followed by the N local dimensions.
2. For each term give `support_size group`, the zero-based site indices, the shifts modulo the local dimensions and the table of real-imaginary pairs. Each pair is an amplitude of **K = −H at the departure state**, indexed by the support in the given order, last site fastest. A site with shift zero can control a hop. For diagonal terms use group −1, zero shifts and real entries. Group nonzero shifts into consecutive proposal families starting at zero. Omit identically vanishing hopping terms. Supply Hermitian matrix elements including their reverse transitions.
3. For each connection give `log_eta size sites...`. Put the empty connection first. Subsystems can overlap or be disconnected. The example bias is `(alpha-1) log(dim A)`.

For a custom connection use `log_eta -1` followed by a replica permutation per site in site order. List the target replica of each outgoing leg in order from 0 through `alpha-1`. For example, `0 -1 1 2 0 2 0 1` on two sites and three replicas connects the first site forward and the second backward. The resulting ratio is the third moment of the partial transpose. Retain the imaginary part for general complex contractions. The entropy formula applies to ordinary cyclic subsystem connections. [test.py](direct/words/test.py) checks partial transposition and a two-cycle with a spectator replica by exact enumeration.

This reference evaluator guards the range of the scaled diagonal nodes at 650 and also has size limits on arrays and Poisson draws. These are implementation bounds. Large supports may require exponentially large amplitude tables. Dense matrix calculations appear only in small-system tests and analysis.

## Tests and reproduction

`python3 verify.py` compiles the executables in `build/`, enumerates short words, checks a partial transpose, tests the graph weights and compares all nine rotated benchmark matrices and cuts with independent calculations. It also checks the cycle acceptance factors for 1,188 choices of block length and multiplicities. The hosted workflow is configured to run the same tests on Linux. For the local benchmark we used Apple Clang 21, Python 3.13 and MPICH 5.0.3 on arm64. Seeds specify the sampling design. Floating-point arithmetic and C++ random distributions may give different trajectories on other platforms.

### Reproduce v34

Use a clean checkout with no existing `results/` directory. Run all commands from the repository root. The separate `renyi_reproduction_v34.zip` archive contains the saved measurements and a [v34 code snapshot](https://github.com/itay-hen/pmr-reconnection/tree/1424b65a2860ab2d1afae9c8f8a0d929a940fe2f). Extract only the data so the analysis uses the scripts in this checkout. The commands regenerate summaries and figures in place. The analysis requires Python 3.10+ with NumPy, SciPy and Matplotlib.

```sh
unzip /path/to/renyi_reproduction_v34.zip 'results/*' -x 'results/figures/*'
python3 reproduce_v32.py analyze results
python3 direct/words/pair_runs.py results/pairs
python3 direct/words/pair_runs.py results/pair_repeat --repeat
python3 direct/pairs_v33.py results/pairs results/figures
python3 bench/tables_v34.py results/tables --figures results/figures
python3 refit.py
python3 contrasts.py
```

Expect 12 PDFs under `results/figures/`. Nine retain the suffix `_v32`, two use `_v33` and one uses `_v34`. The manuscript uses `_v34` for all twelve. The fixed-sweep comparison is in `results/tables/summary.csv`. The equal-time comparison is in `results/comparison/benchmark_v32.csv`.

[refit.py](refit.py) independently solves the free-energy equations for 140 saved jobs. [contrasts.py](contrasts.py) uses the regenerated per-run estimates to compare error ratios across sizes and temperatures. Both scripts expect `results/comparison/` at the repository root. See [benchmark outputs](bench/README.md#offline-checks) for the inputs and interpretation.

### Run fresh simulations

Use a separate checkout with no `results/` directory. The first command builds and checks the executables. The repeat uses independent seeds for the two higher orders at zero phase.

```sh
python3 reproduce_v32.py direct results
python3 direct/words/pair_runs.py results/pairs build/collective 8
python3 direct/words/pair_runs.py results/pair_repeat build/collective 8 --repeat
python3 direct/pairs_v33.py results/pairs results/figures
python3 bench/tables_v34.py results/tables --exe build/collective --figures results/figures
```

To generate new time-matched measurements, run the optional commands below. They require MPICH or a compatible MPI compiler and a separate checkout of [itay-hen/pmr-renyi at 73f924b](https://github.com/itay-hen/pmr-renyi/tree/73f924bd8168cad082e899b975bef3a932e1a931). The build reads the pinned commit with `git show` and instruments a temporary copy. Set `MPICXX` if the compiler is outside PATH. Elapsed times and the number of direct steps depend on the machine and its load.

```sh
python3 reproduce_v32.py compare results --base /path/to/pmr-renyi --jobs 8
python3 refit.py
python3 contrasts.py
```

### Results layout

| Results subdirectory | Contents |
| --- | --- |
| words | 144 general runs, mixed dimensions and phase checks |
| pmrgraph | 60 collective runs including two square-lattice estimators |
| long | 48 long open-chain runs |
| repeat3 | 24 further third-order runs after a start dependence check |
| data, followup | 216 exploratory and 120 follow-up runs, kept separate |
| pairs, pair_repeat | 96 mixed-system runs and 48 independent repeats |
| tables | 144 runs comparing paired and automatic table choices at fixed sweep count |
| comparison | 108 short and 32 longer time budgets, with paired direct measurements |
| figures | Regenerated vector plots and schematics |

Only source code, tests and program documentation belong in the repository. The original divided-difference evaluator used for the collective update is retained with its [license](direct/graphs/LICENSE.overlapPT).
