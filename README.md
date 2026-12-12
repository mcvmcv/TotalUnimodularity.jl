# TotalUnimodularity.jl

[![CI](https://github.com/mcvmcv/TotalUnimodularity.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/mcvmcv/TotalUnimodularity.jl/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://mcvmcv.github.io/TotalUnimodularity.jl/dev/)

A pure Julia implementation of total unimodularity testing for integer
matrices, following the recognition algorithm based on Seymour's
decomposition theorem.
See [total unimodularity](https://en.wikipedia.org/wiki/Unimodular_matrix#Total_unimodularity).

> **Note:** every step on the default route is polynomial, but with a higher
> degree than the best known algorithms, and an exact exponential-time test
> is kept for very small blocks and as a fallback. The
> [CMR](https://github.com/discopt/cmr) C library implements a faster
> algorithm in the worst case and can also return the decomposition; this
> package answers yes or no and, for a matrix that is not TU, returns a
> violating submatrix. See [Performance](#performance) for measured limits
> and the comparison.

## What is Total Unimodularity?

A matrix M with integer entries is **totally unimodular (TU)** if every square
submatrix has determinant in {-1, 0, 1}. Total unimodularity is important in
integer programming: if the constraint matrix of a linear program is TU, then
the LP relaxation always has an integer optimal solution.

Well-known examples of TU matrices include incidence matrices of bipartite
graphs and network matrices.

## Installation

> **Note:** This package is not yet registered in the Julia General Registry.
> To install directly from GitHub:
```julia
] add https://github.com/mcvmcv/TotalUnimodularity.jl
```

Once registered:
```julia
] add TotalUnimodularity
```

The only dependencies are PrecompileTools and the LinearAlgebra standard
library; `using TotalUnimodularity` takes about 0.1 s.

Documentation of the public functions, with examples:
<https://mcvmcv.github.io/TotalUnimodularity.jl/dev/>.

## Usage

### Testing for total unimodularity
```julia
using TotalUnimodularity

M = [1  0  1  0
     0  1  1  0
     0  0  1  1]

is_totally_unimodular(M)   # true
```

### A certificate when the answer is no

`find_violation` returns `nothing` for a TU matrix and otherwise the rows
and columns of a square submatrix whose determinant is not -1, 0 or 1, so
the answer can be checked with one determinant:

```julia
M = [1 1 0 1; 1 0 1 0; 0 1 1 0]
rows, cols = find_violation(M)     # ([1, 2, 3], [1, 2, 3])
det(M[rows, cols])                 # -2.0  (using LinearAlgebra)
```

The submatrix is a smallest one: dropping any of its rows or columns leaves
a TU matrix. It costs between one and a few times a plain test: 0.2 s on a
378×376 matrix whose violation is a 4×4 submatrix that the quick checks
miss, where the test alone takes 0.12 s.

### Other algorithms (for verification)

The `algorithm` keyword selects one of four independent checks. All give the
same answer as the default; all but the default take exponential time.

```julia
is_totally_unimodular(M; algorithm = :decomposition)  # default, polynomial
is_totally_unimodular(M; algorithm = :exhaustive)     # same decomposition, exhaustive separation search (blocks ≤ 12×12)
is_totally_unimodular(M; algorithm = :eulerian)       # Camion's Eulerian criterion
is_totally_unimodular(M; algorithm = :partition)      # Ghouila-Houri criterion
is_totally_unimodular(M; algorithm = :naive)          # every square submatrix determinant
```

`:eulerian` and `:partition` are the two exponential criteria of the CMR C
library's `CMRtuTest`.

### Seymour decomposition operations

If A and B are both TU, so are their 1-sum, 2-sum, and 3-sum:
```julia
A = [1 0 1; -1 1 0; 0 -1 -1]
B = [1 0; 0 1]

one_sum(A, B)    # block diagonal [A 0; 0 B]
two_sum(A, B)    # 2-sum (requires compatible border structure)
three_sum(A, B)  # 3-sum (requires compatible border structure)
```

### Special matrices
```julia
F_1    # first Seymour special matrix (5×5 TU, non-network)
F_2    # second Seymour special matrix (5×5 TU, non-network)
```

## Algorithm

The implementation follows Schrijver's *Theory of Linear and Integer
Programming* (Chapters 19–20), implementing Theorem 20.3:

1. **Preprocessing:** Remove rows/columns with ≤1 nonzero and linearly
   dependent rows/columns (equal or opposite pairs).
2. **Network matrix test:** Test whether M or its transpose is a network
   matrix (Theorem 20.1).
3. **Special matrix test:** Test whether M is equivalent to F_1 or F_2
   under row/column permutations and ±1 scalings.
4. **Seymour decomposition:** Find a partition M = [A B; C D] with
   rank(B) + rank(C) ≤ 2 (Theorem 20.2), then recurse on the six cases
   of Theorem 20.3.

The partition in step 4 is not found with the general search of Theorem
20.2, which is far too slow in practice. 2-separations
(rank(B) + rank(C) ≤ 1) and 3-separations (rank(B) + rank(C) = 2) are each
found by fixing a few entries of B and C, after which the side of every
other row and column follows from single-premise rules, and a split is a
closed set in a digraph; see [THEORY.md](THEORY.md). Blocks whose smaller
dimension is at most 8 are decided by an exact Ghouila-Houri partition test
instead, which is faster at that size.

See [THEORY.md](THEORY.md) for full mathematical details and
[IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md) for implementation
decisions and known issues.

## Performance

`is_totally_unimodular` reduces the matrix, splits it into connected
components (1-sums), tests each block for being a network matrix, the
transpose of one, or F_1/F_2, and otherwise splits it along a 2-separation
(2-sum) or, failing that, a 3-separation (3-sum), applying the same steps to
the pieces. A block with no 2-separation and no 3-separation that is none of
the basic types is not TU, by Seymour's theorem. All of these steps are
polynomial; the most expensive is the 3-separation search, O((m+n)² · m · n)
when no separation exists.

The exact Ghouila-Houri partition test, exponential in the smaller
dimension, remains in two places: for blocks whose smaller dimension is at
most 8, where it is the faster option, and as a fallback when the sign of
a 3-sum cannot be determined, which needs a 2-separation and so cannot
happen on the default route. The package warns about and counts such
fallbacks, and the test suite checks that none occurs.

In practice: matrices that split into small pieces and network matrices
are decided in milliseconds to tens of milliseconds at sizes of several
hundred rows. Blocks that need 3-separations cost more: about a millisecond
at 66×64, a tenth of a second at 276×274. Three cheap checks look for a
proof that a block is not TU. Two run before the search: one finds any
violating 2×2 or 3×3 submatrix, and Camion's signing test finds a violating
cycle of any length when the signs are wrong for a support that some
signing would make TU. The third runs during the search: a random walk of
pivots, which proves the block not TU as soon as an entry outside
{-1, 0, 1} appears. The slowest inputs are non-TU matrices that pass all
three, where the 3-separation search has to try every candidate: with the
third check switched off, 55 ms at 66×64, 0.28 s at 120×118 and 3.3 s at
276×274. The pivot walk settled every such matrix in the benchmarks below,
but nothing guarantees that it always will.

`is_totally_unimodular(M; algorithm = :exhaustive)` instead runs the
Seymour decomposition on blocks up to 12×12 with an exhaustive search for
the separation: all row/column bipartitions, with a word-parallel GF(2)
rank prefilter (rank mod 2 never exceeds rational rank). It gives the same
answers and exists as an independent check on the default route; it is
slower, 2.2 s against a few milliseconds on the hardest 12×12 input below.

### Benchmark: naive vs `is_totally_unimodular`

Representative matrices, timed after JIT warmup (Linux x86-64, Julia 1.13).
The "path" column shows which stage of the algorithm decides the answer.

| Matrix | Size | TU | naive | `is_totally_unimodular` | deciding path |
|---|---|---|---|---|---|
| identity | 3×3 | true | 0.23 µs | 0.10 µs | reduced to empty |
| network matrix | 3×3 | true | 0.24 µs | 0.44 µs | network test |
| K₃₃ | 5×4 | true | 2.0 µs | 1.3 µs | network test |
| F₁ | 5×5 | true | 4.6 µs | 1.6 µs | special matrix (F₁/F₂) |
| R10 | 5×5 | true | 4.5 µs | 6.2 µs | special matrix (F₁/F₂) |
| R12 | 6×6 | true | 22 µs | 9.9 µs | Ghouila-Houri |
| Fano | 3×4 | false | 0.36 µs | 2.4 µs | 2×2/3×3 pre-filter |
| one_sum(K₃₃, K₃₃) | 10×8 | true | 2.2 ms | 3.6 µs | 1-sum component split |
| two_sum(K₃₃, K₃₃ᵈ) | 8×8 | true | 0.59 ms | 8.4 µs | 2-sum split |
| CMR Eulerian test | 12×12 | false | 0.22 s | 0.32 ms | no 3-separation |
| CMR partition test | 14×14 | false | 3.1 s | 0.63 ms | no 3-separation |
| 2-sum chain | 15×15 | true | — (infeasible) | 0.033 ms | 2-sum split |
| 2-sum chain | 22×22 | true | — (infeasible) | 0.060 ms | 2-sum split |
| 2-sum chain | 145×144 | true | — (infeasible) | 1.3 ms | 2-sum split |
| 2-sum chain | 705×704 | true | — (infeasible) | 18 ms | 2-sum split |

The naive checker and `is_totally_unimodular` are level on the very
smallest matrices; `is_totally_unimodular` pulls ahead from about 6×6
and remains usable far beyond the naive checker's
exponential wall.

### Benchmark: CMR vs `is_totally_unimodular`

[CMR](https://github.com/discopt/cmr) is a C library with a polynomial-time
implementation of the full Seymour decomposition, a simplified version of
Truemper's algorithm. It can also return the decomposition tree, where this
package only answers yes or no and returns a violating submatrix when the
answer is no. On the TU matrices
below the two are within a small factor of each other in either direction,
apart from the smallest, where CMR's fixed cost per call shows. On the
non-TU matrices this package is faster, by one to two orders of magnitude
at the larger sizes (see [Larger matrices](#larger-matrices)). These are a
few families of test matrices, not a survey: other inputs may favour either
program.

The tables compare CMR's `cmr-tu` tool (commit 0c42a44d of October 2026,
Release build, default decomposition algorithm) with `is_totally_unimodular`
on the same machine. Both gave the same answer on every matrix.
`benchmark/run.sh` reproduces them.

The two columns are not measured the same way, and the difference favours
this package on the smallest rows:

- CMR: the best of five runs, each in a fresh process, using the
  recognition time it reports itself (process start and file reading
  excluded).
- This package: the best of several runs in one warm process (21 runs for
  times under 50 ms, 4 up to 2 s, 1 above), after compilation.

CMR also has a fixed cost of about 0.16 ms per call that does not shrink
with the matrix, which is what the first rows of the table mostly show.

| Matrix | Size | TU | CMR | `is_totally_unimodular` |
|---|---|---|---|---|
| K₃₃ | 5×4 | true | 0.18 ms | 0.0014 ms |
| F₁ | 5×5 | true | 0.16 ms | 0.0016 ms |
| R10 | 5×5 | true | 0.20 ms | 0.0067 ms |
| R12 | 6×6 | true | 0.45 ms | 0.010 ms |
| Fano | 3×4 | false | 0.16 ms | 0.0026 ms |
| CMR Eulerian test | 12×12 | false | 1.1 ms | 0.32 ms |
| CMR partition test | 14×14 | false | 1.5 ms | 0.62 ms |
| 2-sum chain, 6 blocks | 22×22 | true | 0.55 ms | 0.060 ms |
| 2-sum chain, 13 blocks | 47×46 | true | 1.1 ms | 0.22 ms |
| 2-sum chain, 41 blocks | 145×144 | true | 4.2 ms | 1.3 ms |
| 2-sum chain, 201 blocks | 705×704 | true | 76 ms | 18 ms |
| 2-sum chain (13 blocks) + non-TU block | 50×48 | false | 1.2 ms | 0.25 ms |
| 2-sum chain (201 blocks) + non-TU block | 708×706 | false | 76 ms | 19 ms |
| random network | 20×40 | true | 0.28 ms | 0.014 ms |
| random network | 50×100 | true | 0.40 ms | 0.14 ms |
| random network | 100×200 | true | 0.65 ms | 0.54 ms |
| random network | 200×400 | true | 1.3 ms | 1.8 ms |
| network, one entry flipped | 50×100 | false | 45 ms | 0.95 ms |
| random sparse, density 0.1 | 30×30 | false | 0.24 ms | 0.059 ms |
| random sparse, density 0.05 | 100×100 | false | 7.2 ms | 1.3 ms |
| random sparse, density 0.5 | 20×20 | false | 0.26 ms | 0.098 ms |

The next family has no 2-separation and is neither a network matrix nor the
transpose of one: the 3-sum of the network matrix of Kₙ with the transpose
of the network matrix of Kₘ plus one vertex of degree 3 (written Kₘ* below),
with rows and columns permuted and rescaled. These are decided through the
3-separation search; before it existed, the 22×25 member took 7.5 s and the
larger ones did not finish.

| Matrix | Size | TU | CMR | `is_totally_unimodular` |
|---|---|---|---|---|
| K₅ ⊕₃ K₅* | 10×8 | true | 0.36 ms | 0.022 ms |
| K₆ ⊕₃ K₅* | 11×12 | true | 0.39 ms | 0.066 ms |
| K₆ ⊕₃ K₆* | 15×13 | true | 0.62 ms | 0.084 ms |
| K₇ ⊕₃ K₆* | 16×18 | true | 0.53 ms | 0.080 ms |
| K₇ ⊕₃ K₇* | 21×19 | true | 1.3 ms | 0.26 ms |
| K₈ ⊕₃ K₇* | 22×25 | true | 1.6 ms | 0.35 ms |
| K₈ ⊕₃ K₈* | 28×26 | true | 1.4 ms | 0.24 ms |
| K₉ ⊕₃ K₉* | 36×34 | true | 0.75 ms | 0.78 ms |
| K₁₂ ⊕₃ K₁₂* | 66×64 | true | 1.2 ms | 0.84 ms |
| the nine above, one entry flipped | 10×8 – 66×64 | false | 0.20 – 4.7 ms | 0.009 – 0.41 ms |

How to read these numbers:

- **Small matrices** (up to about 30×30): this package is faster, by one
  to two orders of magnitude on the smallest, because of CMR's fixed cost
  per call. If you test many small matrices from Julia, that matters.
- **Non-TU matrices with a small violation**: this package is faster,
  because a cheap pre-filter finds any 2×2 or 3×3 violating submatrix
  before the decomposition starts: 0.95 ms against 45 ms on "network, one
  entry flipped".
- **Larger TU matrices**: within a small factor of each other, in either
  direction: CMR is 1.4× ahead on the 200×400 network matrix, the two are
  level on the 36×34 and 66×64 3-sums, and this package is 4× ahead on the
  705×704 2-sum chain.

#### Larger matrices

The same 3-sum family at larger sizes (`benchmark/scaling.jl`; CMR single
runs, so read the ratios as rough): each member as built, after six random
pivots, and twice with one entry changed so that it is not TU but still
passes the 2×2/3×3 pre-filter.

| Size | TU: CMR | TU: this package | non-TU: CMR | non-TU: this package |
|---|---|---|---|---|
| 36×34 | 1.4 – 2.2 ms | 0.8 – 1.7 ms | 7.1 – 9.6 ms | 2.6 ms |
| 66×64 | 9.1 – 9.7 ms | 2.3 – 3.7 ms | 11 ms | 1.1 ms |
| 120×118 | 18 – 20 ms | 2.1 – 28 ms | 145 – 150 ms | 2.3 ms |
| 190×188 | 50 – 61 ms | 15 – 129 ms | 0.67 – 0.69 s | 5.1 ms |
| 276×274 | 0.10 – 0.39 s | 55 – 102 ms | 2.8 s | 9.1 ms, 53 ms |
| 378×376 | 0.20 – 1.0 s | 0.15 – 0.20 s | 5.8 – 6.7 s | 17 ms, 0.10 s |

On TU matrices the two are level within a factor of about 4 either way
(here between 8× ahead and 2.6× behind), with no trend in size; the search
here stops at the first separation it finds, so its time depends on luck in
the order it tries candidates.

The non-TU matrices are of two kinds, and a different check settles each:

- **Wrong signs on a support that some signing makes TU** (all at 66×64,
  120×118 and 190×188, one each at 276×274 and 378×376): Camion's signing
  test finds a violating cycle in milliseconds, 10× to 340× ahead of CMR.
- **A support that no signing makes TU** (both at 36×34, the slower one at
  276×274 and at 378×376): these pass Camion's test, and the pivot walk
  finds a bad entry, 3× to 65× ahead of CMR. Without it the search has to
  try every candidate and takes 25 ms, 3.3 s and 8.3 s on these, level with
  CMR or a little behind. The walk is a heuristic: a matrix on which it
  finds nothing costs that much.

So: this package is a reasonable choice at these sizes and needs no C
toolchain. Use CMR when you need the decomposition itself, or at
sizes beyond those measured here.

Rank computations avoid floating-point SVD entirely: the hot paths use
Float64 Gaussian elimination (exact for the small {-1,0,1} matrices arising
here) with rank caching, and exact Bareiss integer elimination elsewhere.
`is_totally_unimodular` accepts any `AbstractMatrix` of real numbers,
including `Float64` and sparse matrices as found in optimisation models; an
entry other than -1, 0 or 1 gives `false`.

A `SparseMatrixCSC` is not copied to a dense matrix as a whole: reduction,
the split into connected blocks and the network-matrix test work on its
nonzeros. Only a block that is neither a network matrix nor the transpose of
one is made dense (8 bytes per entry of the block). The incidence matrix of
a connected digraph with 200,000 nodes and 600,000 arcs is tested in 0.3 s;
a large connected block that is not a network matrix still costs its dense
size.

For verification on small matrices, `algorithm = :naive` checks the
definition directly, in exponential time.

## Testing
```julia
] test TotalUnimodularity
```

The test suite verifies `is_totally_unimodular` against
`algorithm = :naive` on 2000 random matrices of size up to 5×6, and
against the exact Ghouila-Houri test on larger random matrices and on 2000
structured inputs (sums of F_1, F_2, K₃,₃ and network matrices with random
pivots and scalings) that exercise the decomposition cases. The 2- and
3-separation searches are checked against brute-force enumeration on small
matrices; 2-sum chains up to 705×704 and 3-sums up to 66×64 are tested end
to end, and 1500 pivoted, trimmed and perturbed 3-sums are compared with the
exact test.

Matrices too large for the exact test can be checked against CMR with
`benchmark/fuzz_cmr.jl`, which needs the `cmr-tu` binary and is therefore
not part of the suite. When the two disagree, the script shrinks the matrix
and lets the exact test decide: in 90,000 inputs that happened once, and
it was CMR's decomposition calling a TU matrix not TU (the shrunk matrix is
in the suite as `cmr_false_negative`).

## Background

Total unimodularity testing is based on Seymour's decomposition theorem
(Seymour 1980): a matrix is TU if and only if it can be constructed from
network matrices, their transposes, F_1, and F_2 via 1-sums, 2-sums, and
3-sums. This characterisation leads to a polynomial-time recognition
algorithm described in Schrijver (1986).

No other Julia implementation of this algorithm is known to the author.

## References

- Schrijver, A. (1986). *Theory of Linear and Integer Programming*. Wiley.
  Chapters 19–20.
- Seymour, P.D. (1980). Decomposition of regular matroids. *Journal of
  Combinatorial Theory, Series B*, 28(3), 305–359.
- Ghouila-Houri, A. (1962). Caractérisation des matrices totalement
  unimodulaires. *Comptes Rendus de l'Académie des Sciences*, 254,
  1192–1194.
- Walter, M. and Truemper, K. (2013). Implementation of a unimodularity
  test. *Mathematical Programming Computation*, 5(1), 57–73. The method
  behind CMR's total unimodularity test.
- CMR — Combinatorial Matrix Recognition, a C library by Matthias Walter:
  <https://github.com/discopt/cmr> (MIT license). The `:eulerian` and
  `:partition` algorithms follow its `CMRtuTest`, part of
  this package's test suite is ported from its `test_tu.cpp`, and the
  benchmarks above compare against it.

## Authors

- Michael McVeagh (mcvmcv)
- Claude (Anthropic) — AI pair programming assistant

## License

MIT