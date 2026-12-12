# is_totally_unimodular and the decomposition recursion (Schrijver, Theorem 20.3).

"""
    _extract_rank1(B)

Extract f and g from a rank-1 matrix B = f⊗g, where f and g are {0,±1}
vectors (f a column, g a row). f is the first nonzero column of B; since
rank(B) = 1 and all entries are in {-1,0,1}, every nonzero column of B is
either f or -f, so g[j] ∈ {+1,-1,0} accordingly and f⊗g == B exactly.

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Theorem 20.3, Case 2.
"""
function _extract_rank1(B::Matrix{Int})
    m, n = size(B)
    col = findfirst(j -> any(!iszero, B[:, j]), 1:n)
    f = B[:, col]  # no normalisation
    negf = -f
    g = zeros(Int, 1, n)
    for j in 1:n
        if @views B[:, j] == f
            g[1, j] = 1
        elseif @views B[:, j] == negf
            g[1, j] = -1
        end
    end
    return reshape(f, m, 1), g
end

"""
    _find_epsilon(A, R_rows, K_cols)

Find ε ∈ {+1,-1} for Case 4 of Theorem 20.3.

Build a bipartite graph G on rows and columns of `A`. `R_rows` and `K_cols`
are the sets of rows and columns intersecting A4. Find a shortest path Π
from R to K in G, compute δ = sum of A entries on edges of Π (which has odd
length, so δ is odd), and return:

    ε = +1 if δ ≡  1 (mod 4)
    ε = -1 if δ ≡ -1 (mod 4)

If A4 = A[R_rows, K_cols] has a nonzero entry, ε equals that entry directly.
Returns `nothing` if there is no path from R to K.

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Theorem 20.3, Case 4.
"""
function _find_epsilon(A::Matrix{Int}, R_rows::Vector{Int}, K_cols::Vector{Int})::Union{Nothing, Int}
    m, n = size(A)

    for j in K_cols, i in R_rows
        A[i, j] != 0 && return A[i, j]
    end

    # Breadth-first search from all of R at once; rows are nodes i, columns
    # nodes m + j. Each node is expanded by scanning its own row or column.
    seen      = falses(m + n)
    pred      = zeros(Int, m + n)        # 0 for the rows of R
    predval   = zeros(Int, m + n)        # entry of A on the edge from pred
    is_target = falses(n)
    is_target[K_cols] .= true
    queue = Vector{Int}(undef, m + n)
    tail = 0
    for r in R_rows
        seen[r] && continue
        seen[r] = true
        queue[tail += 1] = r
    end
    head = 0
    found_target = 0
    @inbounds while head < tail && found_target == 0
        v = queue[head += 1]
        if v <= m
            for j in 1:n
                (A[v, j] == 0 || seen[m + j]) && continue
                seen[m + j] = true
                pred[m + j] = v; predval[m + j] = A[v, j]
                if is_target[j]
                    found_target = m + j
                    break
                end
                queue[tail += 1] = m + j
            end
        else
            j = v - m
            for i in 1:m
                (A[i, j] == 0 || seen[i]) && continue
                seen[i] = true
                pred[i] = v; predval[i] = A[i, j]
                queue[tail += 1] = i
            end
        end
    end

    found_target == 0 && return nothing

    delta = 0
    v = found_target
    while pred[v] != 0
        delta += predval[v]
        v = pred[v]
    end

    mod4 = mod(delta, 4)
    mod4 == 1 && return 1
    mod4 == 3 && return -1
    error("δ = $delta is even — path should have odd length")
end

# Blocks whose smaller dimension is at most this are decided by the exact
# Ghouila-Houri test instead of being searched for a 3-separation. Measured
# on TU blocks with no 2-separation, the search route is level at 8 and
# ahead beyond (4 ms against 6 ms at 15×13, 0.7 ms against 0.6 s at 21×19).
const _PARTITION_MAX_DIM = 8

# How the decomposition is run; passed down the recursion.
#  * exhaustive: blocks up to 12×12 get their separations from `_decompose`,
#    which tries every bipartition (algorithm = :exhaustive).
#  * partition_max_dim: see _PARTITION_MAX_DIM. The tests set it to 0 to
#    compare the search route with the exact test on small matrices.
#  * probe: run the pivot probe during the 3-separation search (see
#    _is_tu_irreducible). The tests turn it off to check that the search on
#    its own reaches the same answers.
Base.@kwdef struct _Options
    exhaustive::Bool = false
    partition_max_dim::Int = _PARTITION_MAX_DIM
    probe::Bool = true
end

"""
    is_totally_unimodular(M; algorithm = :decomposition)

Test whether the matrix `M` is totally unimodular (TU), i.e. whether every
square submatrix of `M` has determinant in {-1, 0, 1}.

Any `AbstractMatrix` of real numbers is accepted: integer types, `Bool`,
`Float64` (as in optimisation models), `Rational`, sparse matrices and views.
An entry other than -1, 0 or 1 (including a non-integer or `NaN`) is itself a
1×1 submatrix with a bad determinant, so `false` is returned.

A `SparseMatrixCSC` (when SparseArrays is loaded) is not made dense as a
whole: it is reduced and split into connected blocks on its nonzeros, and
each block is tested for being a network matrix or the transpose of one
there too. Only a block that is neither is copied to a dense matrix.

`algorithm` selects the method. All give the same answer; only the first is
meant for general use, the others exist as independent checks.

| `algorithm`      | Method                                              | Time               |
|:-----------------|:----------------------------------------------------|:-------------------|
| `:decomposition` | Seymour decomposition with polynomial searches      | polynomial         |
| `:exhaustive`    | the same, with an exhaustive separation search      | exponential (≤12×12 blocks) |
| `:eulerian`      | Camion: every Eulerian square submatrix has sum ≡ 0 (mod 4) | exponential |
| `:partition`     | Ghouila-Houri: every row subset has an equitable ±1 signing | exponential |
| `:naive`         | every square submatrix determinant                  | exponential        |

**`:decomposition`** (default): after reduction and splitting into connected
blocks, each block is tested for being a network matrix, the transpose of
one, or one of the special matrices [`F_1`](@ref), [`F_2`](@ref) (Schrijver,
*Theory of Linear and Integer Programming*, Theorems 20.1 and 20.3). Blocks
that are none of these are split along a 2-separation (2-sum) or, if there is
none, a 3-separation (3-sum), both found in polynomial time, and the pieces
are tested in the same way; a block with neither is not TU. Blocks whose
smaller dimension is at most 8 are decided by an exact branch-and-prune
Ghouila-Houri test instead.

**`:exhaustive`** runs the same decomposition but finds separations of blocks
up to 12×12 by trying every row/column bipartition (larger blocks are handled
as in `:decomposition`): a second implementation of the separation search.

**`:eulerian`**, **`:partition`** are exact criteria, the two exponential
algorithms of the CMR library's `CMRtuTest`. **`:naive`** checks the
definition with exact integer determinants.

# Example
```jldoctest
julia> is_totally_unimodular([1 0 1 0; 0 1 1 0; 0 0 1 1])
true

julia> is_totally_unimodular([1 1 0; 1 0 1; 0 1 1])   # has a 3×3 det = -2
false

julia> is_totally_unimodular([1 1 0; 1 0 1; 0 1 1]; algorithm = :naive)
false
```
"""
function is_totally_unimodular(M::Matrix{Int}; algorithm::Symbol = :decomposition)::Bool
    _check_algorithm(algorithm)
    all(x -> -1 <= x <= 1, M) || return false
    algorithm === :decomposition && return _is_tu_recursive(M, _Options())
    algorithm === :exhaustive && return _is_tu_recursive(M, _Options(exhaustive = true))
    algorithm === :eulerian && return _tu_eulerian(M)
    algorithm === :partition && return _tu_partition(M)
    return _tu_naive(M)
end

# Accept any real matrix (Bool, Int8, Float64, Rational, sparse, views, …).
# Entries outside {-1,0,1} mean non-TU, so reject before converting — this
# also avoids InexactError for non-integers and for values that don't fit in
# Int. NaN fails every comparison and is rejected too. The algorithm is
# checked first, so an unknown one is an error whatever the entries.
function is_totally_unimodular(M::AbstractMatrix{<:Real}; algorithm::Symbol = :decomposition)::Bool
    _check_algorithm(algorithm)
    all(x -> x == -1 || x == 0 || x == 1, M) || return false
    is_totally_unimodular(Matrix{Int}(M); algorithm)
end

const _ALGORITHMS = (:decomposition, :exhaustive, :eulerian, :partition, :naive)
_check_algorithm(a::Symbol) = a in _ALGORITHMS ||
    throw(ArgumentError("Unknown algorithm $(repr(a)). Use one of " *
                        join(repr.(_ALGORITHMS), ", ") * "."))

# How often the decomposition could not proceed and the exact Ghouila-Houri
# test decided instead: a 3-sum whose sign ε could not be determined. That
# needs a 2-separation of the block (see IMPLEMENTATION_NOTES.md), so it
# cannot happen on the default route, where Case 4 only sees blocks without
# one. On the :exhaustive route a ≤12×12 block can have one with a side of 3
# elements, which `_decompose` does not look for, so there it is not ruled
# out. The test is exponential, so a fallback warns with the reason and the
# size: on a large input it explains a stall. The test suite checks that the
# count stays at zero.
const _FALLBACKS = (epsilon = Threads.Atomic{Int}(0),)

function _fallback(M::Matrix{Int}, reason::Symbol)::Bool
    Threads.atomic_add!(getfield(_FALLBACKS, reason), 1)
    @warn "TotalUnimodularity: the decomposition could not continue ($reason) " *
          "on a $(size(M, 1))×$(size(M, 2)) block; falling back to the exact " *
          "Ghouila-Houri test, which is exponential and may take very long. " *
          "Please report this matrix." maxlog = 10
    _tu_partition(M)
end

# The recursion terminates: every recursive call is on a matrix with strictly
# fewer rows plus columns (see "Termination, and the one remaining fallback" in
# IMPLEMENTATION_NOTES.md). A 1-sum component is a proper part of M; a 2-sum
# piece has its side's element count plus 1, and each side has at least 2; a
# 3-sum piece has its side's count plus 3, and each side has at least 4; and
# Cases 5/6 do not recurse on the pivoted matrix but go straight to Case 4 on
# a split with the same side sizes.
function _is_tu_recursive(M::Matrix{Int}, opts::_Options)::Bool
    M = _reduce(M)
    M === nothing && return false
    (size(M, 1) == 0 || size(M, 2) == 0) && return true

    # 1-sum: split into connected components and test each independently.
    # O(m·n) bipartite BFS — far cheaper than any subsequent step.
    let comps = _bipartite_components(M)
        if comps !== nothing
            return all(((rows, cols),) -> _is_tu_recursive(M[rows, cols], opts), comps)
        end
    end

    return _is_tu_irreducible(M, opts)
end

# After how many fruitless fixed entries of the 3-separation search the pivot
# probe runs: 4, 8, 16, …, each time with max(64, (m+n)/4) pivots per entry
# tried so far. A pivot costs in proportion to m+n and one fixed entry of
# the search to (m+n)², so this keeps the probe at a fixed small share of
# the search, while a larger block gets the longer walk it needs. Measured
# on the K_n ⊕₃ K_m* family: TU blocks pay 1 to 2% (their search has usually
# ended before the first probe), and non-TU blocks with no separation are
# settled in 3 to 6 ms at 120×118 and 0.1 s at 378×376, where the search
# alone takes 290 ms and 8.3 s. Probing from the first entry on halves that
# again but costs TU blocks up to 18%.
_probe_due(t::Int)::Bool = t >= 4 && ispow2(t)

# TU test for a matrix that is already reduced and connected.
function _is_tu_irreducible(M::Matrix{Int}, opts::_Options)::Bool
    _is_network_matrix(M) && return true
    _is_network_matrix(Matrix{Int}(M')) && return true
    _is_special_matrix(M) && return true

    # 2-sum splitting: a polynomial search for a 2-separation, so that the
    # exponential test below only ever sees blocks that cannot be split this
    # way — cost is then exponential in the largest such block rather than
    # in the whole matrix. With `opts.exhaustive`, blocks up to 12×12 skip
    # this and take the exhaustive Seymour decomposition search instead
    # (is_totally_unimodular with algorithm = :exhaustive).
    m, n = size(M)
    by_enumeration = opts.exhaustive && m <= 12 && n <= 12
    if !by_enumeration
        sep = _find_two_separation(M)
        if sep !== nothing
            R1, C1 = sep
            R2 = setdiff(1:m, R1)
            C2 = setdiff(1:n, C1)
            return _apply_decomposition(M, M[R1, C1], M[R1, C2], M[R2, C1], M[R2, C2],
                                        1, 0, opts)
        end
    end

    # Quick non-TU detector: any 2×2 or 3×3 violation, found as a short
    # cycle of the support graph, settles most non-TU inputs without a
    # separation search. It runs after the 2-sum split, so that on a
    # splittable matrix only the pieces pay for it, and under a work budget:
    # on a dense matrix there are O(m³n³) 6-cycles, far more than the search
    # it is meant to save. Running out of budget only means the search below
    # decides instead.
    _tu_short_cycles(M; budget = 4 * m * n * (m + n)) || return false

    # Camion's signing test: a chordless cycle of any length whose entries
    # sum to 2 (mod 4), found in O(min(m, n) · nnz) and checked by its
    # determinant. It settles non-TU matrices whose support has a TU signing
    # but whose signs are wrong, such as an odd cycle hidden in a bipartite
    # graph, which would otherwise cost a full 3-separation search. A support
    # with no TU signing (e.g. that of F₇) can have a signing that passes,
    # which is left to the search.
    _camion_violation(M) === nothing || return false

    if !by_enumeration
        # Small blocks: the exact branch-and-prune Ghouila-Houri test is
        # exponential in the smaller dimension but faster than searching
        # for a separation at these sizes.
        min(m, n) <= opts.partition_max_dim && return _tu_partition(M)

        # M is reduced, connected, has no 2-separation and is neither a
        # network matrix, the transpose of one, nor F_1/F_2. By Seymour's
        # theorem it is then TU only if it has a 3-separation, and
        # _find_three_separation is exhaustive. On a TU block it finds one
        # within the first few fixed entries; when it has not after 4, 8,
        # 16, … of them, the block is probably not TU, and a pivot probe
        # (a small fraction of the work done so far) looks for a proof of
        # that, which ends the search.
        sep = _find_three_separation(M; give_up = t -> opts.probe && _probe_due(t) &&
                                                       !_pivot_probe(M, max(64, (m + n) ÷ 4) * t, t))
        sep === nothing && return false
        R1, C1 = sep
        R2 = setdiff(1:m, R1)
        C2 = setdiff(1:n, C1)
        A, B, C, D = M[R1, C1], M[R1, C2], M[R2, C1], M[R2, C2]
        return _apply_decomposition(M, A, B, C, D, _rank_int(B), _rank_int(C), opts)
    end

    # Exhaustive search, ≤12×12 only: no separation means not TU.
    split = _decompose(M)
    split === nothing && return false
    A, B, C, D = split

    rB = _rank_int(B)
    rC = _rank_int(C)
    return _apply_decomposition(M, A, B, C, D, rB, rC, opts)
end

# Continue Cases 5/6 after the pivot: P is the pivoted matrix and (R1, C1),
# (R2, C2) the split carried over from before the pivot, which has
# rank(B) = rank(C) = 1 there.
function _apply_pivoted(P::Matrix{Int}, R1, C1, R2, C2, opts::_Options)::Bool
    A, B, C, D = P[R1, C1], P[R1, C2], P[R2, C1], P[R2, C2]
    rB, rC = _rank_int(B), _rank_int(C)
    (rB == 1 && rC == 1) ||
        error("split of the pivoted matrix has rank(B) = $rB, rank(C) = $rC, expected 1 and 1")
    _apply_decomposition(P, A, B, C, D, 1, 1, opts)
end

# Dispatch on the rank case of a decomposition M = [A B; C D] of a reduced,
# connected matrix M.
function _apply_decomposition(M::Matrix{Int},
                               A::Matrix{Int}, B::Matrix{Int},
                               C::Matrix{Int}, D::Matrix{Int},
                               rB::Int, rC::Int, opts::_Options)::Bool
    if rB == 0 && rC == 0
        return _is_tu_recursive(A, opts) && _is_tu_recursive(D, opts)

    elseif rB == 1 && rC == 0
        f, g = _extract_rank1(B)
        return _is_tu_recursive([A f], opts) &&
               _is_tu_recursive([g; D], opts)

    elseif rB == 0 && rC == 1
        f, g = _extract_rank1(C)
        return _is_tu_recursive([A; g], opts) &&
               _is_tu_recursive([f D], opts)

    elseif rB == 1 && rC == 1
        return _three_sum_pieces(M, A, B, C, D, opts)

    elseif rB == 2 && rC == 0
        return _pivot_rank2(A, B, D, opts)

    elseif rB == 0 && rC == 2
        # Case 6 is Case 5 for the transpose: [A 0; C D]' = [A' C'; 0 D'].
        return _pivot_rank2(Matrix{Int}(A'), Matrix{Int}(C'), Matrix{Int}(D'), opts)

    else
        error("Unexpected rank(B) = $rB, rank(C) = $rC")
    end
end

# Case 4, rank(B) = rank(C) = 1: M is a 3-sum; build its two pieces and test
# each.
function _three_sum_pieces(M::Matrix{Int},
                           A::Matrix{Int}, B::Matrix{Int},
                           C::Matrix{Int}, D::Matrix{Int}, opts::_Options)::Bool
    # Case 4 needs M to be reduced, connected and free of 2-separations,
    # which holds here: the default route runs the 2-separation search
    # first and the exhaustive ≤12×12 search prefers splits of lower
    # rank, and a pivot (Cases 5/6) preserves all three. It does not need
    # A or D to be reduced themselves. An earlier version rejected splits
    # whose A or D had a trivial row or column or a duplicate pair, and
    # searched for another split; on larger matrices there is usually
    # none.
    f_B, g_B = _extract_rank1(B)
    f_C, g_C = _extract_rank1(C)
    B_rows    = findall(!iszero, f_B[:, 1])
    C_cols    = findall(!iszero, g_C[1, :])
    notB_rows = [i for i in 1:size(A, 1) if i ∉ B_rows]
    notC_cols = [j for j in 1:size(A, 2) if j ∉ C_cols]
    C_rows    = findall(!iszero, f_C[:, 1])
    B_cols    = findall(!iszero, g_B[1, :])
    notC_rows = [i for i in 1:size(D, 1) if i ∉ C_rows]
    notB_cols = [j for j in 1:size(D, 2) if j ∉ B_cols]
    # Scale M so that both B and C become all-ones on their supports
    # (Schrijver's standard form (28)): rows i ∈ B_rows by f_B[i], rows
    # i ∈ C_rows by f_C[i], columns j ∈ C_cols by g_C[j], columns
    # j ∈ B_cols by g_B[j]. Row scalings hit A/D rows; column scalings
    # hit A's C_cols and D's B_cols. TU is invariant under ±1 scalings.
    A_norm = copy(A)
    for i in B_rows
        A_norm[i, :] *= f_B[i, 1]
    end
    for j in C_cols
        A_norm[:, j] *= g_C[1, j]
    end
    D_norm = copy(D)
    for i in C_rows
        D_norm[i, :] *= f_C[i, 1]
    end
    for j in B_cols
        D_norm[:, j] *= g_B[1, j]
    end
    A1 = A_norm[notB_rows, notC_cols]
    A2 = A_norm[notB_rows, C_cols   ]
    A3 = A_norm[B_rows,    notC_cols]
    A4 = A_norm[B_rows,    C_cols   ]
    D1 = D_norm[C_rows,    B_cols   ]
    D2 = D_norm[C_rows,    notB_cols]
    D3 = D_norm[notC_rows, B_cols   ]
    D4 = D_norm[notC_rows, notB_cols]
    ε₁ = _find_epsilon(A_norm, B_rows, C_cols)
    ε₂ = _find_epsilon(D_norm, C_rows, B_cols)
    # No R–K path means ε is undetermined, not that M is non-TU. It also
    # means M has a 2-separation (the part of A reachable from R splits
    # off), so it cannot happen when M has none; see _FALLBACKS.
    (ε₁ === nothing || ε₂ === nothing) && return _fallback(M, :epsilon)
    nR     = length(B_rows)
    nK     = length(C_cols)
    nnotR  = length(notB_rows)
    nnotK  = length(notC_cols)
    nCR    = length(C_rows)
    nBK    = length(B_cols)
    nnotCR = length(notC_rows)
    nnotBK = length(notB_cols)
    mat1 = [A1                  A2             zeros(Int,nnotR,1)  zeros(Int,nnotR,1)
            A3                  A4             ones(Int,nR,1)      ones(Int,nR,1)
            zeros(Int,1,nnotK)  ones(Int,1,nK) 0                   ε₂               ]
    # First row of mat2: 1 over the B_cols block (D1/D3), 0 over the rest —
    # block widths must match the rows below (1, 1, nBK, nnotBK).
    mat2 = [ε₁                   0                     ones(Int,1,nBK)       zeros(Int,1,nnotBK)
            ones(Int,nCR,1)      ones(Int,nCR,1)       D1                    D2
            zeros(Int,nnotCR,1)  zeros(Int,nnotCR,1)   D3                    D4   ]
    return _is_tu_recursive(mat1, opts) &&
           _is_tu_recursive(mat2, opts)
end

# Case 5, M = [A B; 0 D] with rank(B) = 2 (and Case 6 through the transpose).
function _pivot_rank2(A::Matrix{Int}, B::Matrix{Int}, D::Matrix{Int}, opts::_Options)::Bool
    # Case 5: pivot on a nonzero of B. A pivot exchanges the roles of its
    # row and its column, so the same split of the matroid's elements —
    # the pivot row now counted with side 2, the pivot column with side
    # 1 — is a split of the pivoted matrix, and there rank(B) =
    # rank(C) = 1: B becomes its own Schur complement, and C a multiple
    # of the pivot column of D times the pivot row of A. Case 4 is
    # applied to that split directly. Searching the pivoted matrix
    # afresh instead can return another rank-2 split and pivot straight
    # back.
    pivot_pos = findfirst(!iszero, B)
    pivot_pos === nothing && error("B has rank 2 but no nonzero entries")
    pi, pj = pivot_pos[1], pivot_pos[2]
    rA, cA = size(A)
    rD = size(D, 1)
    row_order = [pi; deleteat!(collect(1:rA), pi); collect(rA+1:rA+rD)]
    col_order = [cA+pj; collect(1:cA); deleteat!(collect(cA+1:cA+size(B,2)), pj)]
    M_full = [A B; zeros(Int,rD,cA) D]
    P = pivot(M_full[row_order, col_order], 1)
    all(x -> -1 <= x <= 1, P) || return false
    R1 = 2:rA;            C1 = 1:cA+1
    R2 = [1; rA+1:rA+rD]; C2 = cA+2:size(P, 2)
    return _apply_pivoted(P, R1, C1, R2, C2, opts)
end
