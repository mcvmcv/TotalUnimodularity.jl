# Exponential tests, used as independent checks: the exhaustive bipartition
# search, the naive, Ghouila-Houri and Eulerian tests.

"""
    _decompose(M)

Test whether the rows and columns of `M` can be permuted so that

    M = [A  B]
        [C  D]

with rank(B) + rank(C) ≤ 2 and both A and D having r + c ≥ 4, by
enumerating all 2^m × 2^n row/column bipartitions. `M` must be at most
12×12. Most splits fail on a GF(2) rank bound or on rank(B) alone, so the
search exits early almost everywhere.

This is the exhaustive counterpart of `_find_two_separation` and
`_find_three_separation`, used by
`is_totally_unimodular(M; algorithm = :exhaustive)` as an independent
check on them.

Returns `(A, B, C, D)` if such a decomposition exists, or `nothing` if not.

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Theorem 20.2.
"""
function _decompose(M::Matrix{Int})::Union{Nothing, NTuple{4, Matrix{Int}}}
    m, n = size(M)
    (m <= 12 && n <= 12) ||
        throw(ArgumentError("_decompose handles matrices up to 12×12, got $m×$n."))

    # Allocation-free bipartition search.
    # All index buffers and the Float64 scratch buffer are hoisted outside every
    # loop level — zero heap allocation inside the O(4^m) hot path.
    row_top   = Vector{Int}(undef, m)
    row_bot   = Vector{Int}(undef, m)
    col_left  = Vector{Int}(undef, n)
    col_right = Vector{Int}(undef, n)
    buf       = Matrix{Float64}(undef, m, n)   # scratch for rank computation

    # Row support patterns as bitmasks (bit j-1 ⇔ M[i,j] ≠ 0), for the
    # GF(2) rank prefilter: most candidate bipartitions die on a
    # word-parallel GF(2) lower bound without ever touching the Float64
    # rank path or building column index lists.
    srow = Vector{UInt16}(undef, m)
    for i in 1:m
        s = UInt16(0)
        for j in 1:n; iszero(M[i, j]) || (s |= UInt16(1) << (j - 1)); end
        srow[i] = s
    end
    full_rows = (UInt16(1) << m) - UInt16(1)
    full_cols = (UInt16(1) << n) - UInt16(1)

    # Two-pass search: pass 1 only accepts rB+rC ≤ 1 (2-sums), pass 2
    # accepts rB+rC ≤ 2 (3-sums and pivots). Preferring 2-sums keeps Case 4
    # to blocks that have no 2-separation with sides of at least 4.
    for pass in 1:2
        max_sum = pass == 1 ? 1 : 2
        for rt_mask in UInt16(1):(UInt16(1) << m) - UInt16(2)
            nrt = count_ones(rt_mask); nrb = m - nrt
            rb_mask = full_rows & ~rt_mask
            nt = 0; nb = 0
            rows_built = false
            for cl_mask in UInt16(1):(UInt16(1) << n) - UInt16(2)
                ncl = count_ones(cl_mask); ncr = n - ncl
                nrt + ncl >= 4 || continue
                nrb + ncr >= 4 || continue
                cr_mask = full_cols & ~cl_mask
                # GF(2) lower bounds: rank_GF2 ≤ rank_ℚ, so exceeding the
                # budget here rules the candidate out for certain.
                gB = _gf2_rank_capped(srow, rt_mask, cr_mask, max_sum + 1)
                gB > max_sum && continue
                gC = _gf2_rank_capped(srow, rb_mask, cl_mask, max_sum - gB + 1)
                gB + gC > max_sum && continue
                if !rows_built
                    for i in 1:m
                        if (rt_mask >> (i-1)) & 1 == 1; row_top[nt += 1] = i
                        else;                            row_bot[nb += 1] = i; end
                    end
                    rows_built = true
                end
                nl = 0; nr = 0
                for j in 1:n
                    if (cl_mask >> (j-1)) & 1 == 1; col_left[nl += 1] = j
                    else;                            col_right[nr += 1] = j; end
                end
                rB = _rank_submat!(buf, M, row_top, nrt, col_right, ncr)
                rB > max_sum && continue
                rC = _rank_submat!(buf, M, row_bot, nrb, col_left, ncl)
                rB + rC > max_sum && continue
                return (M[row_top[1:nrt], col_left[1:ncl]],
                        M[row_top[1:nrt], col_right[1:ncr]],
                        M[row_bot[1:nrb], col_left[1:ncl]],
                        M[row_bot[1:nrb], col_right[1:ncr]])
            end
        end
    end
    return nothing
end

# TU test by definition: every square submatrix has determinant in
# {-1, 0, 1}, checked with exact integer determinants. Exponential; the
# `algorithm = :naive` of is_totally_unimodular, used as a test oracle.
function _tu_naive(M::Matrix{Int})
    all(m -> m in (-1, 0, 1), M) || return false
    r, c = size(M)
    for s in 1:min(r, c)
        buf = Matrix{Int}(undef, s, s)
        rows = collect(1:s)
        while true
            cols = collect(1:s)
            while true
                for (cj, j) in enumerate(cols), (ri, i) in enumerate(rows)
                    buf[ri, cj] = M[i, j]
                end
                # Exact integer determinant — Float64 det could misreport ±1/0
                # near the rounding threshold, and this is the test oracle.
                _det_int!(buf) in (-1, 0, 1) || return false
                _next_combination!(cols, c) || break
            end
            _next_combination!(rows, r) || break
        end
    end
    return true
end

# Advance the increasing vector `v` to the next k-subset of 1:n in
# lexicographic order; `false` if it was the last.
function _next_combination!(v::Vector{Int}, n::Int)::Bool
    k = length(v)
    i = k
    while i >= 1 && v[i] == n - k + i
        i -= 1
    end
    i == 0 && return false
    v[i] += 1
    for t in i+1:k
        v[t] = v[t-1] + 1
    end
    true
end

# Partition algorithm (Ghouila-Houri criterion)
# Originally a port of tuPartition / tuPartitionSubset / tuPartitionSearch from
# cmr/tu.c. The subset enumeration and the per-subset sign search remain
# separate phases (see comments in _tu_partition for why they must); the sign
# search is branch-and-prune, which is orders of magnitude faster than the
# plain 3^r enumeration on typical inputs.
function _tu_partition(M::Matrix{Int})::Bool
    r, c = size(M)
    r > c && return _tu_partition(Matrix{Int}(M'))  # work over smaller dimension

    # Build CSR sparse row structure (mirrors the C CMR implementation).
    # 3 flat allocations replace the O(r) vector-of-vectors approach, improving
    # cache locality for the hot inner loops.
    row_ptr = zeros(Int, r + 1)
    for i in 1:r, j in 1:c; iszero(M[i, j]) || (row_ptr[i + 1] += 1); end
    for i in 1:r; row_ptr[i + 1] += row_ptr[i]; end   # prefix-sum → row boundaries
    nnz = row_ptr[r + 1]
    row_col = Vector{Int}(undef, nnz)   # column index of each nonzero
    row_val = Vector{Int}(undef, nnz)   # value of each nonzero
    for i in 1:r
        ptr = row_ptr[i]
        for j in 1:c
            v = M[i, j]; iszero(v) && continue
            ptr += 1; row_col[ptr] = j; row_val[ptr] = v
        end
    end

    # Ghouila-Houri: TU ⟺ every row subset R admits a signing with all
    # |column sums| ≤ 1. The subset choice and the sign search must stay
    # SEPARATE phases: each subset picks its own signs, so the ∀R and ∃signs
    # quantifiers cannot be interleaved into one in/out/± tree — subsets
    # sharing a prefix would be forced to share sign choices, giving false
    # negatives. (An interleaved variant passed 20k uniform random tests
    # before a biased fuzz caught it — beware.)
    #
    # Within the sign search for a FIXED R, two sound accelerations apply:
    #  * Branch-and-prune: proc_sum[j] = signed sum over already-signed rows,
    #    rem_nnz[j] = nonzeros of column j among not-yet-signed selected
    #    rows. Once |proc_sum[j]| > 1 + rem_nnz[j], no sign completion can
    #    bring column j back within ≤ 1 — prune the branch. At the leaves
    #    rem_nnz ≡ 0, so the invariant IS the Ghouila-Houri bound: no final
    #    column scan is needed. Only columns touched by the current row can
    #    become hopeless, keeping each node O(nnz(row)).
    #  * Sign symmetry: negating a whole signing preserves |sums|, so the
    #    first selected row takes +1 WLOG (halves the tree).
    st = _PartitionState(row_ptr, row_col, row_val,
                         zeros(Int, c),        # proc_sum
                         zeros(Int, c),        # rem_nnz: over not-yet-signed SELECTED rows
                         Vector{Int}(undef, r), Ref(0), r)
    _partition_subsets(st, 1)
end

# State of _tu_partition's search. The two recursions are top-level functions
# taking it as an argument: as nested closures that call themselves they were
# boxed (Core.Box), and every recursive call was dynamically dispatched.
struct _PartitionState
    row_ptr::Vector{Int}
    row_col::Vector{Int}
    row_val::Vector{Int}
    proc_sum::Vector{Int}
    rem_nnz::Vector{Int}
    sel_rows::Vector{Int}
    ns::Base.RefValue{Int}       # number of rows selected so far
    r::Int
end

# Sign search for sel_rows[k..ns]; proc_sum/rem_nnz reflect rows < k signed.
function _partition_search(st::_PartitionState, k::Int)::Bool
    k > st.ns[] && return true
    row_ptr, row_col, row_val = st.row_ptr, st.row_col, st.row_val
    proc_sum, rem_nnz = st.proc_sum, st.rem_nnz
    row = st.sel_rows[k]
    lo, hi = row_ptr[row] + 1, row_ptr[row + 1]
    @inbounds for kk in lo:hi; rem_nnz[row_col[kk]] -= 1; end

    good = true                                             # sign +1
    @inbounds for kk in lo:hi
        j = row_col[kk]
        proc_sum[j] += row_val[kk]
        abs(proc_sum[j]) > 1 + rem_nnz[j] && (good = false)
    end
    found = good && _partition_search(st, k + 1)
    @inbounds for kk in lo:hi; proc_sum[row_col[kk]] -= row_val[kk]; end

    if !found && k > 1                                      # sign −1 (skip for first: +1 WLOG)
        good = true
        @inbounds for kk in lo:hi
            j = row_col[kk]
            proc_sum[j] -= row_val[kk]
            abs(proc_sum[j]) > 1 + rem_nnz[j] && (good = false)
        end
        found = good && _partition_search(st, k + 1)
        @inbounds for kk in lo:hi; proc_sum[row_col[kk]] += row_val[kk]; end
    end

    @inbounds for kk in lo:hi; rem_nnz[row_col[kk]] += 1; end
    return found
end

# Enumerate all 2^r subsets R (exclude-first: small violators found early);
# rem_nnz is maintained incrementally as rows join the subset.
function _partition_subsets(st::_PartitionState, row::Int)::Bool
    row > st.r && return _partition_search(st, 1)
    _partition_subsets(st, row + 1) || return false         # exclude
    st.ns[] += 1; st.sel_rows[st.ns[]] = row                # include
    lo, hi = st.row_ptr[row] + 1, st.row_ptr[row + 1]
    @inbounds for k in lo:hi; st.rem_nnz[st.row_col[k]] += 1; end
    result = _partition_subsets(st, row + 1)
    @inbounds for k in lo:hi; st.rem_nnz[st.row_col[k]] -= 1; end
    st.ns[] -= 1
    result
end

# CMR Eulerian algorithm
# Ports tuEulerian / tuEulerianRows / tuEulerianColumns from cmr/tu.c.
# M is TU iff every square Eulerian submatrix has sum ≡ 0 (mod 4).
# A k×k submatrix is Eulerian when every row and every column within it has an
# even number of nonzeros.
function _tu_eulerian(M::Matrix{Int}, max_k::Int = typemax(Int);
                      budget::Int = typemax(Int))::Bool
    r, c = size(M)
    r > c && return _tu_eulerian(Matrix{Int}(M'), max_k; budget)
    # With a budget the search gives up — returning true, "no violation
    # found" — after about that many steps (submatrices examined plus columns
    # scanned). Only meaningful for a pre-filter: `false` is always definite.
    work = Ref(budget)

    # Build CSR sparse row structure (column indices only — no values needed here).
    # Iterating only over nonzeros mirrors the CSR format used by C CMR.
    row_ptr2 = zeros(Int, r + 1)
    for i in 1:r, j in 1:c; iszero(M[i, j]) || (row_ptr2[i + 1] += 1); end
    for i in 1:r; row_ptr2[i + 1] += row_ptr2[i]; end
    nnz2 = row_ptr2[r + 1]
    row_col2 = Vector{Int}(undef, nnz2)
    for i in 1:r
        ptr = row_ptr2[i]
        for j in 1:c; iszero(M[i, j]) && continue; ptr += 1; row_col2[ptr] = j; end
    end

    st = _EulerState(M, row_ptr2, row_col2,
                     zeros(Int, c),    # col_nz: nonzeros per column in currently selected rows
                     zeros(Int, r),    # row_nz: nonzeros per row in currently selected columns
                     zeros(Int, r),    # sub_rows[1..k] = selected row indices
                     zeros(Int, c),    # use_cols: usable column indices (even col_nz)
                     zeros(Int, c),    # col_sel[1..k] = index-into-use_cols of chosen col
                     Ref(0),           # sum of entries in selected k×k submatrix
                     work, r, c)
    for k in 2:min(min(r, c), max_k)
        _euler_rows(st, k, 0) || return false
    end
    true
end

# State of _tu_eulerian's search. As in _PartitionState, the recursions are
# top-level functions rather than nested closures, which would be boxed.
struct _EulerState
    M::Matrix{Int}
    row_ptr2::Vector{Int}
    row_col2::Vector{Int}
    col_nz::Vector{Int}
    row_nz::Vector{Int}
    sub_rows::Vector{Int}
    use_cols::Vector{Int}
    col_sel::Vector{Int}
    sum_ent::Base.RefValue{Int}
    work::Base.RefValue{Int}
    r::Int
    c::Int
end

# Pick k−n_sel more columns from use_cols[1..n_use]; n_sel already chosen.
function _euler_cols(st::_EulerState, k::Int, n_sel::Int, n_use::Int)::Bool
    M, sub_rows, row_nz, sum_ent, work = st.M, st.sub_rows, st.row_nz, st.sum_ent, st.work
    if n_sel < k
        first = n_sel == 0 ? 1 : st.col_sel[n_sel] + 1
        last  = n_use - (k - n_sel) + 1
        for u in first:last
            work[] < 0 && return true
            col = st.use_cols[u]
            for s in 1:k                                    # update row_nz / sum
                v = M[sub_rows[s], col]
                if v != 0; sum_ent[] += v; row_nz[sub_rows[s]] += 1; end
            end
            st.col_sel[n_sel + 1] = u
            _euler_cols(st, k, n_sel + 1, n_use) || return false
            for s in 1:k                                    # restore
                v = M[sub_rows[s], col]
                if v != 0; sum_ent[] -= v; row_nz[sub_rows[s]] -= 1; end
            end
        end
        return true
    else
        # Columns are Eulerian by construction (selected from use_cols).
        # Check whether rows are also Eulerian and sum ≢ 0 mod 4.
        work[] -= 1
        sum_ent[] % 4 == 0 && return true
        for s in 1:k
            row_nz[sub_rows[s]] % 2 == 0 || return true    # row not Eulerian → ok
        end
        return false                                        # Eulerian + sum ≢ 0 mod 4
    end
end

# Pick k−n_sel more rows from 1..r; n_sel already chosen.
function _euler_rows(st::_EulerState, k::Int, n_sel::Int)::Bool
    sub_rows, col_nz, row_ptr2, row_col2, work = st.sub_rows, st.col_nz, st.row_ptr2, st.row_col2, st.work
    if n_sel < k
        first = n_sel == 0 ? 1 : sub_rows[n_sel] + 1
        last  = st.r - (k - n_sel) + 1
        for row in first:last
            work[] < 0 && return true
            sub_rows[n_sel + 1] = row
            for k2 in row_ptr2[row]+1:row_ptr2[row+1]       # sparse update
                @inbounds col_nz[row_col2[k2]] += 1; end
            _euler_rows(st, k, n_sel + 1) || return false
            for k2 in row_ptr2[row]+1:row_ptr2[row+1]       # sparse restore
                @inbounds col_nz[row_col2[k2]] -= 1; end
        end
        return true
    else
        # k rows chosen. Usable columns = those with even, nonzero count
        # of nonzeros. A column that is zero on the chosen rows can be
        # skipped: every minimal non-TU submatrix is Eulerian with sum
        # ≡ 2 (mod 4) and is nonsingular, so it has no zero column — the
        # criterion stays exact, and sparse matrices lose most candidates.
        n_use = 0
        work[] -= st.c
        for j in 1:st.c
            if col_nz[j] > 0 && col_nz[j] % 2 == 0; n_use += 1; st.use_cols[n_use] = j; end
        end
        n_use < k && return true                            # too few usable cols
        _euler_cols(st, k, 0, n_use)
    end
end
