module TotalUnimodularity

using PrecompileTools: @setup_workload, @compile_workload
# Matrix products, adjoints (M') and inv are methods of Base functions that
# LinearAlgebra defines; it must be loaded for them to exist.
import LinearAlgebra

# Public API
export is_totally_unimodular
export one_sum, two_sum, three_sum
export pivot
export F_1, F_2

# ──────────────────────────────────────────────────────────────────────────────
# Special matrices (Seymour's theorem)
# ──────────────────────────────────────────────────────────────────────────────

"""
    F_1

The first special totally unimodular matrix in Seymour's decomposition theorem.
This 5×5 matrix is TU but cannot be decomposed via 1-, 2-, or 3-sums from
smaller TU matrices.
"""
const F_1 = [ 1 -1  0  0 -1
             -1  1 -1  0  0
              0 -1  1 -1  0
              0  0 -1  1 -1
             -1  0  0 -1  1]

"""
    F_2

The second special totally unimodular matrix in Seymour's decomposition theorem.
This 5×5 matrix is TU but cannot be decomposed via 1-, 2-, or 3-sums from
smaller TU matrices.
"""
const F_2 = [1 1 1 1 1
             1 1 1 0 0
             1 0 1 1 0
             1 0 0 1 1
             1 1 0 0 1]

# Private copies for _is_special_matrix. The exported F_1 and F_2 are plain
# arrays, which a user can write to; the test must not depend on them.
const _F_1 = copy(F_1)
const _F_2 = copy(F_2)

# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

# Check that a matrix has r + c ≥ 4. Returns (r, c) if valid.
function _check_size(A::Matrix{Int})
    r, c = size(A)
    r + c < 4 && throw(ArgumentError("The number of rows plus columns of each matrix must be at least four."))
    return r, c
end

# Return true if v is a standard basis vector or the zero vector.
_is_trivial_vector(v::AbstractVector) = count(!iszero, v) <= 1

# Drop all slices along `dim` that are trivial (zero or standard basis vectors).
# dim=1 drops trivial rows; dim=2 drops trivial columns.
function _drop_trivial_vectors(M::Matrix{Int}, dim::Int)
    mask = [!_is_trivial_vector(s) for s in eachslice(M, dims=dim)]
    all(mask) && return M
    return dim == 1 ? M[mask, :] : M[:, mask]
end

# All permutations of 1:n, as vectors.
function _permutations(n::Int)::Vector{Vector{Int}}
    n == 0 && return [Int[]]
    out = Vector{Int}[]
    for p in _permutations(n - 1), k in n:-1:1
        push!(out, [p[1:k-1]; n; p[k:end]])
    end
    out
end
const _PERMS5 = _permutations(5)

# Check if matrix M is equivalent to target under ±1 row/column scalings
# and row/column permutations. Assumes M and target are both 5×5 {-1,0,1}
# matrices. For each row permutation, column j of M can only go to a column
# of target with the same support, so the column permutation is built from
# supports (backtracking over columns with equal support) rather than
# enumerated; each complete match then gets the sign check.
function _is_sign_and_permutation_equivalent(M::Matrix{Int}, target::Matrix{Int})
    n = 5
    @assert size(M) == size(target) == (n, n)
    row_signs = zeros(Int, n)
    col_signs = zeros(Int, n)
    queue = Vector{Tuple{Int,Int}}(undef, 2n)
    col_perm = zeros(Int, n)
    used = falses(n)
    mmask = [sum((M[i, j] != 0) << (i - 1) for i in 1:n) for j in 1:n]
    tmask = zeros(Int, n)

    # Signs: with the permutations fixed, propagate a sign for every row and
    # column from row 1 over the nonzeros and check consistency.
    function signs_ok(row_perm)
        fill!(row_signs, 0)
        fill!(col_signs, 0)
        row_signs[1] = 1
        queue[1] = (0, 1)  # 0 = row, 1 = col
        head = tail = 1
        while head <= tail
            (dim, idx) = queue[head]
            head += 1
            if dim == 0  # row
                for j in 1:n
                    M[idx, j] == 0 && continue
                    required = target[row_perm[idx], col_perm[j]] * row_signs[idx] * M[idx, j]
                    if col_signs[j] == 0
                        col_signs[j] = required
                        queue[tail += 1] = (1, j)
                    elseif col_signs[j] != required
                        return false
                    end
                end
            else  # col
                for i in 1:n
                    M[i, idx] == 0 && continue
                    required = target[row_perm[i], col_perm[idx]] * col_signs[idx] * M[i, idx]
                    if row_signs[i] == 0
                        row_signs[i] = required
                        queue[tail += 1] = (0, i)
                    elseif row_signs[i] != required
                        return false
                    end
                end
            end
        end
        true
    end

    # Assign columns j, j+1, … of M to unused columns of target with the
    # same support under row_perm.
    function assign(row_perm, j)
        j > n && return signs_ok(row_perm)
        for t in 1:n
            (used[t] || tmask[t] != mmask[j]) && continue
            used[t] = true
            col_perm[j] = t
            assign(row_perm, j + 1) && return true
            used[t] = false
        end
        false
    end

    for row_perm in _PERMS5
        for t in 1:n
            tmask[t] = sum((target[row_perm[i], t] != 0) << (i - 1) for i in 1:n)
        end
        sort(tmask) == sort(mmask) || continue
        fill!(used, false)
        assign(row_perm, 1) && return true
    end
    return false
end

"""
    _is_special_matrix(M)

Test whether `M` is equivalent to [`F_1`](@ref) or [`F_2`](@ref) under
row/column permutations and ±1 row/column scalings.
"""
function _is_special_matrix(M::Matrix{Int})
    size(M) == (5, 5) || return false
    # The multiset of absolute row sums is invariant under sign/permutation equivalence.
    # F_1 has profile [3,3,3,3,3]; F_2 has profile [3,3,3,3,5].
    # This O(n) check rejects most non-equivalent matrices before the search.
    # (sort on a Vector: sort(::NTuple) needs Julia ≥ 1.12.)
    row_abs_sums = sort!([sum(abs, @view M[i,:]) for i in 1:5])
    if row_abs_sums == [3,3,3,3,3]
        _is_sign_and_permutation_equivalent(M, _F_1) && return true
    end
    if row_abs_sums == [3,3,3,3,5]
        _is_sign_and_permutation_equivalent(M, _F_2) && return true
    end
    return false
end

# Mark the first vector of each class of equal-or-opposite vectors of M along
# `dim` (1: rows, 2: columns). Each vector is hashed with the sign that makes
# its first nonzero positive, so a class shares one hash; vectors with the
# same hash are chained and compared entry by entry. The cost is linear in
# the size of M, where comparing all pairs is quadratic in the vector count.
function _independent_mask(M::Matrix{Int}, dim::Int)::BitVector
    n = size(M, dim)
    len = size(M, 3 - dim)
    keep = trues(n)
    n < 2 && return keep
    entry(i, k) = dim == 1 ? M[i, k] : M[k, i]
    sign = ones(Int, n)
    first_with = Dict{UInt, Int}()       # hash => first kept vector with it
    next_with = zeros(Int, n)            # chain of kept vectors sharing a hash
    sizehint!(first_with, n)
    @inbounds for i in 1:n
        h = zero(UInt)
        s = 0
        for k in 1:len
            x = entry(i, k)
            s == 0 && x != 0 && (s = x)
            h = hash(s * x, h)
        end
        s != 0 && (sign[i] = s)
        j = get(first_with, h, 0)
        if j == 0
            first_with[h] = i
            continue
        end
        last = j
        while j != 0
            # A loop, not all(k -> …): a closure capturing j, which this
            # loop reassigns, would box it.
            same = true
            for k in 1:len
                if sign[i] * entry(i, k) != sign[j] * entry(j, k)
                    same = false
                    break
                end
            end
            if same
                keep[i] = false
                break
            end
            last = j
            j = next_with[j]
        end
        keep[i] && (next_with[last] = i)
    end
    keep
end

# Remove all but the first row of each class of equal-or-opposite rows.
function _drop_dependent_rows(M::Matrix{Int})
    keep = _independent_mask(M, 1)
    all(keep) ? M : M[keep, :]
end

# Remove all but the first column of each class of equal-or-opposite columns.
function _drop_dependent_cols(M::Matrix{Int})
    keep = _independent_mask(M, 2)
    all(keep) ? M : M[:, keep]
end

# Remove dependent rows and columns.
_drop_dependent_vectors(M::Matrix{Int}) =
    _drop_dependent_cols(_drop_dependent_rows(M))

# Integer rank via Bareiss elimination — in-place, destroys B.
function _rank_int!(B::Matrix{Int})::Int
    m, n = size(B)
    (m == 0 || n == 0) && return 0
    prev = 1
    r = 0
    for col in 1:n
        prow = 0
        for row in r+1:m
            iszero(B[row, col]) || (prow = row; break)
        end
        prow == 0 && continue
        r += 1
        if prow != r
            for c in 1:n; B[r,c], B[prow,c] = B[prow,c], B[r,c]; end
        end
        for row in r+1:m
            factor = B[row, col]
            for c in col+1:n
                B[row, c] = (B[r, col] * B[row, c] - factor * B[r, c]) ÷ prev
            end
            B[row, col] = 0
        end
        prev = B[r, col]
        r == m && break
    end
    r
end

# Integer rank via Bareiss elimination — exact, no BLAS, no Float64 conversion.
# Significantly faster than LinearAlgebra.rank for small {-1,0,1} matrices.
_rank_int(A::AbstractMatrix{Int})::Int = (size(A,1)==0 || size(A,2)==0) ? 0 : _rank_int!(Matrix{Int}(A))

# Exact integer determinant via Bareiss elimination — in-place, destroys B.
# The final pivot equals det(B); row swaps flip the sign. Intermediate values
# are minors of B (Hadamard bound n^(n/2)), so no Int64 overflow for the
# {-1,0,1} matrices up to ~15×15 that the naive test (_tu_naive) can handle.
function _det_int!(B::Matrix{Int})::Int
    n = size(B, 1)
    n == 0 && return 1
    sign = 1
    prev = 1
    for k in 1:n-1
        if iszero(B[k, k])
            prow = 0
            for row in k+1:n
                iszero(B[row, k]) || (prow = row; break)
            end
            prow == 0 && return 0
            for c in 1:n; B[k,c], B[prow,c] = B[prow,c], B[k,c]; end
            sign = -sign
        end
        for row in k+1:n
            for c in k+1:n
                B[row, c] = (B[k, k] * B[row, c] - B[row, k] * B[k, c]) ÷ prev
            end
            B[row, k] = 0
        end
        prev = B[k, k]
    end
    sign * B[n, n]
end

# Float64 Gaussian elimination with partial pivoting, in-place, destroys B.
# Correct for {-1,0,1} matrices with n ≤ ~20 rows/cols: with partial pivoting,
# entries stay ≤ 2^(n-1) in magnitude and legitimate nonzeros are rationals no
# smaller than 2^-(n-1) ≈ 2e-6, while accumulated rounding noise on should-be-
# zero entries stays below ~n·2^n·eps ≈ 5e-9. The 1e-7 pivot threshold sits
# safely between the two. Integer division (the slow step in Bareiss) is
# replaced by FP multiply-subtract, giving a 3-5x speedup in practice.
#
# Works on the leading m×n block of a pre-allocated scratch buffer, so no heap
# allocation.
function _rank_float_view!(B::Matrix{Float64}, m::Int, n::Int)::Int
    r = 0
    @inbounds for col in 1:n
        prow = 0; best = 1e-7  # see threshold note above
        for row in r+1:m
            v = abs(B[row, col])
            if v > best; best = v; prow = row; end
        end
        prow == 0 && continue
        r += 1
        if prow != r
            for c in 1:n; B[r,c], B[prow,c] = B[prow,c], B[r,c]; end
        end
        piv = B[r, col]
        for row in r+1:m
            fac = B[row, col] / piv
            for c in col+1:n; B[row,c] -= fac * B[r,c]; end
            B[row, col] = 0.0
        end
        r == m && break
    end
    r
end

# GF(2) rank of the support-pattern rows {srow[i] & colmask : bit i-1 set in
# row_bits}, capped at `cap` (early exit once reached). For {-1,0,1} matrices
# the support pattern is M mod 2, and GF(2) rank never exceeds rational rank
# (a k×k submatrix nonsingular mod 2 has odd — hence nonzero — determinant),
# so this is a sound, word-parallel lower bound used to prune rank checks.
@inline function _gf2_rank_capped(srow::Vector{UInt16}, row_bits::UInt16,
                                   colmask::UInt16, cap::Int)::Int
    cap <= 0 && return 0
    rank = 0
    # XOR basis, kept in decreasing value order; with unique leading bits,
    # value order equals leading-bit order, so one reduction pass suffices.
    b1 = UInt16(0); b2 = UInt16(0); b3 = UInt16(0)
    bits = row_bits
    @inbounds while !iszero(bits)
        i = trailing_zeros(bits) + 1
        bits &= bits - UInt16(1)
        w = srow[i] & colmask
        (b1 != 0 && xor(w, b1) < w) && (w ⊻= b1)
        (b2 != 0 && xor(w, b2) < w) && (w ⊻= b2)
        (b3 != 0 && xor(w, b3) < w) && (w ⊻= b3)
        iszero(w) && continue
        rank += 1
        rank >= cap && return rank
        if w > b1
            b3 = b2; b2 = b1; b1 = w
        elseif w > b2
            b3 = b2; b2 = w
        else
            b3 = w
        end
    end
    rank
end

# Fill buf[1..nr, 1..nc] with M[rows[1..nr], cols[1..nc]] and return rank.
# No heap allocation — buf is a caller-owned scratch buffer.
@inline function _rank_submat!(buf::Matrix{Float64}, M::Matrix{Int},
                                rows::Vector{Int}, nr::Int,
                                cols::Vector{Int}, nc::Int)::Int
    (nr == 0 || nc == 0) && return 0
    @inbounds for ci in 1:nc, ri in 1:nr
        buf[ri, ci] = M[rows[ri], cols[ci]]
    end
    _rank_float_view!(buf, nr, nc)
end

"""
    _reduce(M)

Reduce matrix `M` by repeatedly:
1. Checking all entries are in {-1, 0, 1} — returns `(false, M)` if not
2. Dropping trivial rows and columns (zero or standard basis vectors)
3. Dropping linearly dependent rows and columns (equal or opposite pairs)

Returns `(true, reduced_matrix)` if successful, `(false, M)` if entries
are outside {-1, 0, 1}.
"""
function _reduce(M::Matrix{Int})::Tuple{Bool, Matrix{Int}}
    all(m -> m in (-1, 0, 1), M) || return (false, M)
    while true
        rows, cols = _peel_trivial(M)
        N = all(rows) && all(cols) ? M : M[rows, cols]
        R = _drop_dependent_vectors(N)
        size(R) == size(N) && return (true, N)     # no duplicates: N is reduced
        M = R                                      # dropping one can make another trivial
    end
end

# Masks of the rows and columns of M that are left after removing trivial
# rows and columns (at most one nonzero) until none remains. Removing one can
# make another trivial — a long chain peels one end at a time — so this keeps
# the nonzero count of every live row and column and a worklist of those that
# have dropped to at most one, instead of rescanning M after each removal.
# The result does not depend on the order of removal.
function _peel_trivial(M::Matrix{Int})::Tuple{BitVector, BitVector}
    m, n = size(M)
    rows = trues(m); cols = trues(n)
    rcount = zeros(Int, m); ccount = zeros(Int, n)
    @inbounds for j in 1:n, i in 1:m
        if M[i, j] != 0
            rcount[i] += 1; ccount[j] += 1
        end
    end
    work = Int[]                         # rows as i, columns as -j
    for i in 1:m; rcount[i] <= 1 && push!(work, i); end
    for j in 1:n; ccount[j] <= 1 && push!(work, -j); end
    @inbounds while !isempty(work)
        v = pop!(work)
        if v > 0
            rows[v] || continue
            rows[v] = false
            rcount[v] == 0 && continue
            for j in 1:n                 # its one live nonzero
                (cols[j] && M[v, j] != 0) || continue
                (ccount[j] -= 1) == 1 && push!(work, -j)
                break
            end
        else
            j = -v
            cols[j] || continue
            cols[j] = false
            ccount[j] == 0 && continue
            for i in 1:m
                (rows[i] && M[i, j] != 0) || continue
                (rcount[i] -= 1) == 1 && push!(work, i)
                break
            end
        end
    end
    rows, cols
end

# Find connected components of the support bipartite graph of M
# (vertices = rows ∪ columns, edges = nonzero entries).
# Returns nothing when the graph is connected (fast path for 2-connected matrices).
# Otherwise returns a vector of (row_indices, col_indices) pairs — one per component.
# This detects 1-sum structure in O(m·n) without any expensive rank computation.
function _bipartite_components(M::Matrix{Int})
    m, n = size(M)
    row_comp = zeros(Int, m)
    col_comp = zeros(Int, n)
    n_comps  = 0
    queue    = Int[]         # positive = row vertex, negative = –(col index)

    for r0 in 1:m
        row_comp[r0] != 0 && continue
        n_comps += 1
        k = n_comps
        row_comp[r0] = k
        push!(queue, r0)
        qi = 1
        while qi <= length(queue)
            v = queue[qi]; qi += 1
            if v > 0                          # row vertex
                for j in 1:n
                    M[v, j] != 0 || continue
                    col_comp[j] != 0 && continue
                    col_comp[j] = k
                    push!(queue, -j)
                end
            else                              # column vertex (stored as –j)
                j = -v
                for i in 1:m
                    M[i, j] != 0 || continue
                    row_comp[i] != 0 && continue
                    row_comp[i] = k
                    push!(queue, i)
                end
            end
        end
        empty!(queue)
    end

    n_comps == 1 && return nothing            # already 2-connected

    comp_rows = [Int[] for _ in 1:n_comps]
    comp_cols = [Int[] for _ in 1:n_comps]
    for i in 1:m; push!(comp_rows[row_comp[i]], i); end
    for j in 1:n; col_comp[j] > 0 && push!(comp_cols[col_comp[j]], j); end
    [(comp_rows[k], comp_cols[k]) for k in 1:n_comps]
end

# Workspace of _is_network_matrix. The test works on blocks of M: a set of
# rows, with the columns that are nonzero on them. The supports of the rows
# never change, so they are computed once; what depends on the block — the
# number of nonzeros of each column on its rows and the rows of each column —
# is rebuilt for each block by _block_columns!, in time proportional to the
# nonzeros of the block. The arrays indexed by row or column have the size
# of M and are shared by all blocks; each block resets the entries it used.
struct _NetWork
    M::Matrix{Int}
    row_sup::Vector{Vector{Int}}         # support of each row of M
    cols::Vector{Int}                    # columns of the block
    cnt::Vector{Int}                     # column => nonzeros on the block's rows
    ptr::Vector{Int}                     # column => start of its rows in col_rows
    col_rows::Vector{Int}                # rows of each column, one list after another
    seen_row::Vector{Bool}
    seen_col::Vector{Bool}
    queue::Vector{Int}                   # rows reached, component by component
    ends::Vector{Int}                    # end of each component in queue
    parent::Vector{Int}                  # union-find over the rows (Case 1)
    parity::Vector{Int}                  # colour relative to parent
    pos::Vector{Int}                     # column => position in W, 0 if not in W
end
function _NetWork(M::Matrix{Int})
    m, n = size(M)
    _NetWork(M, [findall(!iszero, @view M[r, :]) for r in 1:m], Int[], zeros(Int, n),
             zeros(Int, n), Int[], zeros(Bool, m), zeros(Bool, n), Vector{Int}(undef, m),
             Int[], zeros(Int, m), zeros(Int, m), zeros(Int, n))
end

# Set up the columns of the block with rows `rows`: w.cols, w.cnt and the
# rows of each column c, w.col_rows[w.ptr[c] : w.ptr[c] + w.cnt[c] - 1].
# Returns the largest number of nonzeros of a column. _clear_block! undoes it.
function _block_columns!(w::_NetWork, rows::Vector{Int})::Int
    cols, cnt, ptr, col_rows, row_sup = w.cols, w.cnt, w.ptr, w.col_rows, w.row_sup
    empty!(cols)
    @inbounds for r in rows, c in row_sup[r]
        (cnt[c] += 1) == 1 && push!(cols, c)
    end
    total = 0; most = 0
    @inbounds for c in cols
        ptr[c] = total + 1
        total += cnt[c]
        most = max(most, cnt[c])
        cnt[c] = 0                       # counts up again as the rows are filled in
    end
    resize!(col_rows, total)
    @inbounds for r in rows, c in row_sup[r]
        col_rows[ptr[c] + cnt[c]] = r
        cnt[c] += 1
    end
    most
end

function _clear_block!(w::_NetWork)
    @inbounds for c in w.cols
        w.cnt[c] = 0
    end
end

# Root of row x in the union-find structure, with path compression; after
# the call parity[x] is the colour of x relative to the root.
function _colour_root!(parent::Vector{Int}, parity::Vector{Int}, x::Int)::Int
    root = x; p = 0
    @inbounds while parent[root] != root
        p ⊻= parity[root]; root = parent[root]
    end
    @inbounds while parent[x] != root && x != root
        nxt = parent[x]; q = parity[x]
        parent[x] = root; parity[x] = p
        p ⊻= q; x = nxt
    end
    root
end

# Case 1: the block set up in `w` has at most two nonzeros in every column.
# Let G be the graph on the rows in which a column with two nonzeros of the
# same sign is an edge between its two rows, and one with opposite signs a
# path of length 2 through a new vertex. The block is a network matrix iff G
# is bipartite, i.e. iff the rows can be 2-coloured so that same-sign columns
# join different colours and opposite-sign columns equal ones. That is
# checked with a union-find structure carrying each row's colour relative to
# its root, without building G.
function _network_few_nonzeros(w::_NetWork, rows::Vector{Int})::Bool
    M, parent, parity = w.M, w.parent, w.parity
    @inbounds for r in rows
        parent[r] = r; parity[r] = 0
    end
    @inbounds for c in w.cols
        w.cnt[c] == 2 || continue
        i = w.col_rows[w.ptr[c]]; k = w.col_rows[w.ptr[c] + 1]
        differ = M[i, c] == M[k, c] ? 1 : 0
        ri = _colour_root!(parent, parity, i); rk = _colour_root!(parent, parity, k)
        ci = parent[i] == i ? 0 : parity[i]      # relative to root, after compression
        ck = parent[k] == k ? 0 : parity[k]
        if ri == rk
            ci ⊻ ck == differ || return false
        else
            parent[ri] = rk
            parity[ri] = ci ⊻ ck ⊻ differ
        end
    end
    true
end

# Components of G_i for row i of the block set up in `w`: the graph on the
# other rows of the block in which two rows are adjacent when they share a
# column that is zero in row i. On return w.queue holds the rows component
# by component and w.ends where each component ends. Returns the number of
# components and the size of the largest.
#
# G_i is never built: the search alternates between rows and the columns
# that are zero in row i. Each column is expanded once, so one i costs time
# proportional to the nonzeros of the block.
function _gi_components!(w::_NetWork, rows::Vector{Int}, i::Int)::Tuple{Int, Int}
    M, row_sup, cnt, ptr, col_rows = w.M, w.row_sup, w.cnt, w.ptr, w.col_rows
    seen_row, seen_col, queue, ends = w.seen_row, w.seen_col, w.queue, w.ends
    @inbounds for r in rows
        seen_row[r] = false
    end
    @inbounds for c in w.cols
        seen_col[c] = M[i, c] != 0       # columns of row i are never crossed
    end
    seen_row[i] = true
    empty!(ends)
    tail = 0; largest = 0
    @inbounds for start in rows
        seen_row[start] && continue
        head = from = tail
        seen_row[start] = true
        queue[tail += 1] = start
        while head < tail
            r = queue[head += 1]
            for c in row_sup[r]
                seen_col[c] && continue
                seen_col[c] = true
                for q in ptr[c]:ptr[c]+cnt[c]-1
                    r2 = col_rows[q]
                    seen_row[r2] && continue
                    seen_row[r2] = true
                    queue[tail += 1] = r2
                end
            end
        end
        push!(ends, tail)
        largest = max(largest, tail - from)
    end
    length(ends), largest
end

# The components left in `w` by _gi_components!, as vectors of rows.
_gi_component_lists(w::_NetWork) =
    [w.queue[(k == 1 ? 1 : w.ends[k-1] + 1):w.ends[k]] for k in eachindex(w.ends)]

# A row i of the block set up in `w` for which G_i is disconnected, with the
# components of G_i, or `nothing` if G_i is connected for every row.
#
# Any such row will do for the test, but the recursion goes on with one
# block per component, each with row i added, so a row that leaves one large
# component and little else leads to a recursion as deep as the block has
# rows (a banded matrix, taking the first row found, loses one row per
# level). So a few rows spread over the block are tried first and the one
# with the smallest largest component kept, stopping early at one that
# leaves no component with more than three quarters of the rows. Only if
# none of them disconnects the block are all rows tried in turn.
function _find_disconnected_gi(w::_NetWork, rows::Vector{Int}
                               )::Union{Nothing, Tuple{Int, Vector{Vector{Int}}}}
    L = length(rows)
    L < 3 && return nothing                  # G_i has at most one vertex
    best = nothing
    best_largest = L
    tried = falses(L)
    for f in (4, 2, 6, 1, 5, 3, 7)
        k = clamp((f * L) ÷ 8, 1, L)
        tried[k] && continue
        tried[k] = true
        p, largest = _gi_components!(w, rows, rows[k])
        (p > 1 && largest < best_largest) || continue
        best = (rows[k], _gi_component_lists(w))
        best_largest = largest
        4 * largest <= 3 * (L - 1) && break
    end
    best === nothing || return best
    for k in 1:L
        tried[k] && continue
        p, _ = _gi_components!(w, rows, rows[k])
        p > 1 && return (rows[k], _gi_component_lists(w))
    end
    nothing
end

"""
    _compute_w_sets(w, i, components)

The sets of the network matrix recognition algorithm (Case 2) for a row `i`
whose G_i is disconnected, with `components` the components of G_i as
vectors of rows. With W the support of row `i`:

- W_j = W ∩ support of row j, for each row j ≠ i;
- U_k = ∪{W_j | j ∈ components[k]}.

Returns `(Ws, U)`, where `Ws[k]` holds the nonempty W_j of the rows of
component k and `U[k]` is U_k, all as `BitSet`s of positions in the support
of row `i` (so that their size goes with that row, not with the matrix).
An empty W_j takes no part in the conditions that define H, see `_build_h`.

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Chapter 20.
"""
function _compute_w_sets(w::_NetWork, i::Int, components::Vector{Vector{Int}})
    pos, row_sup = w.pos, w.row_sup
    for (p, c) in enumerate(row_sup[i])
        pos[c] = p
    end
    Ws = [BitSet[] for _ in components]
    U = [BitSet() for _ in components]
    for (k, component) in enumerate(components), j in component
        W_j = nothing
        for c in row_sup[j]
            pos[c] == 0 && continue
            W_j === nothing && (W_j = BitSet())
            push!(W_j, pos[c])
        end
        W_j === nothing && continue
        push!(Ws[k], W_j)
        union!(U[k], W_j)
    end
    for c in row_sup[i]
        pos[c] = 0
    end
    Ws, U
end

"""
    _build_h(Ws, U)

Build the graph H on the components C_1,...,C_p of G_i, as adjacency lists,
from the sets of `_compute_w_sets`.

Two components C_k and C_l are adjacent in H iff:
- ∃ j ∈ C_k : U_l ⊄ W_j and U_l ∩ W_j ≠ ∅, and
- ∃ j ∈ C_l : U_k ⊄ W_j and U_k ∩ W_j ≠ ∅

A row with W_j = ∅ satisfies neither condition, and a component all of whose
W_j are empty is adjacent to nothing, so only the others are compared.

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Chapter 20.
"""
function _build_h(Ws::Vector{Vector{BitSet}}, U::Vector{BitSet})
    h = [Int[] for _ in Ws]
    active = [k for k in eachindex(Ws) if !isempty(Ws[k])]
    crosses(k, l) = any(W_j -> !issubset(U[l], W_j) && !isdisjoint(U[l], W_j), Ws[k])
    for (a, k) in enumerate(active), l in @view active[a+1:end]
        (crosses(k, l) && crosses(l, k)) || continue
        push!(h[k], l)
        push!(h[l], k)
    end
    return h
end

# Whether the graph with adjacency lists h is bipartite (two-colouring by
# breadth-first search).
function _is_bipartite(h::Vector{Vector{Int}})::Bool
    colour = zeros(Int, length(h))
    queue = Int[]
    for s in eachindex(h)
        colour[s] == 0 || continue
        colour[s] = 1
        push!(queue, s)
        while !isempty(queue)
            v = popfirst!(queue)
            for u in h[v]
                if colour[u] == 0
                    colour[u] = -colour[v]
                    push!(queue, u)
                elseif colour[u] == colour[v]
                    return false
                end
            end
        end
    end
    true
end

"""
    _is_network_matrix(M)

Test whether integer matrix `M` is a network matrix using the recursive
algorithm of Theorem 20.1.

A matrix is a network matrix if it can be represented by a directed tree `T`
and digraph `D`, where entry M[a', a] encodes how the unique path in `T`
between the endpoints of arc `a ∈ D` traverses arc `a' ∈ T`: +1 forwardly,
-1 backwardly, 0 not at all.

The algorithm proceeds in two cases:

**Case 1:** If all columns of `M` have at most two nonzeros, `M` is a network
matrix if and only if the row graph G is bipartite.

**Case 2:** If some column has three or more nonzeros, find a row index `i`
for which G_i is disconnected. If no such `i` exists, `M` is not a network
matrix. Otherwise, build the graph H on the connected components of G_i —
`M` is a network matrix if and only if H is bipartite and each submatrix
M_k, made of row `i` and the rows of component k, is a network matrix.

The submatrices are not copied out. A block is a list of rows of `M`, the
blocks still to be tested wait on a stack instead of in a recursion (which
could be as deep as `M` has rows), and each is examined through the row
supports of `M` in time proportional to its nonzeros; see `_NetWork`.
Columns that are zero on a block play no part in any step.

# Arguments
- `M::Matrix{Int}`: An integer matrix with entries in {-1, 0, 1}.

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Theorem 20.1.
"""
function _is_network_matrix(M::Matrix{Int})::Bool
    w = _NetWork(M)
    blocks = [collect(1:size(M, 1))]
    while !isempty(blocks)
        rows = pop!(blocks)
        if _block_columns!(w, rows) <= 2
            # Case 1: all columns have ≤2 nonzeros
            ok = _network_few_nonzeros(w, rows)
            _clear_block!(w)
            ok || return false
            continue
        end

        # Case 2: some column has ≥3 nonzeros
        found = _find_disconnected_gi(w, rows)
        _clear_block!(w)

        # All G_i connected → not a network matrix
        found === nothing && return false

        i, components = found
        Ws, U = _compute_w_sets(w, i, components)

        # H must be bipartite
        _is_bipartite(_build_h(Ws, U)) || return false

        # Each M_k remains to be tested.
        for component in components
            push!(blocks, push!(component, i))
        end
    end
    true
end

# ──────────────────────────────────────────────────────────────────────────────
# Pivot operation
# ──────────────────────────────────────────────────────────────────────────────

"""
    pivot(M, k)

Perform the pivot operation on matrix `M` with respect to its leading k×k
submatrix E, which must be invertible with determinant ±1 (as holds for
submatrices of TU matrices).

Given the partition M = [E C; B D], returns:

    [-E⁻¹    E⁻¹C  ]
    [ BE⁻¹   D-BE⁻¹C]

This operation preserves total unimodularity and is central to Seymour
decomposition.

# Arguments
- `M`: An integer matrix. The entries are not checked: any integer matrix
  whose leading k×k submatrix has determinant ±1 is accepted, though the
  operation is only of interest here for entries in {-1, 0, 1}, and the
  result of pivoting a matrix that is not TU can have other entries.
- `k::Int`: Size of the leading square submatrix to pivot on. An
  `ArgumentError` is thrown if `k` is out of range or the leading k×k
  submatrix does not have determinant ±1.

# Example
```jldoctest
julia> pivot([1 1 0; 1 0 1; 0 1 1], 1)
3×3 Matrix{Int64}:
 -1   1  0
  1  -1  1
  0   1  1
```

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Chapter 20.
"""
function pivot(M::Matrix{Int}, k::Int)
    0 <= k <= min(size(M)...) ||
        throw(ArgumentError("k = $k must be between 0 and min(size(M)) = $(min(size(M)...))."))
    abs(_det_int!(M[1:k, 1:k])) == 1 ||
        throw(ArgumentError("The leading $k×$k submatrix must have determinant ±1."))
    @views E = M[1:k,     1:k    ]
    @views B = M[k+1:end, 1:k    ]
    @views C = M[1:k,     k+1:end]
    @views D = M[k+1:end, k+1:end]
    Einv = Matrix{Int}(round.(inv(Matrix{Rational{Int}}(E))))
    [-Einv        Einv*C
      B*Einv  D - B*Einv*C]
end

pivot(M::AbstractMatrix{<:Integer}, k::Integer) = pivot(Matrix{Int}(M), Int(k))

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

Returns `(true, (A, B, C, D))` if such a decomposition exists,
or `(false, (M, M, M, M))` if not.

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Theorem 20.2.
"""
function _decompose(M::Matrix{Int})::Tuple{Bool, NTuple{4, Matrix{Int}}}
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
                return (true, (M[row_top[1:nrt], col_left[1:ncl]],
                               M[row_top[1:nrt], col_right[1:ncr]],
                               M[row_bot[1:nrb], col_left[1:ncl]],
                               M[row_bot[1:nrb], col_right[1:ncr]]))
            end
        end
    end
    return (false, (M, M, M, M))
end

# A digraph on the rows (as i) and columns (as m + j) of an m×n matrix in
# which every edge joins a row to a column or a column to a row, as adjacency
# lists: row r points to the columns rowadj[rowlo[r]:rowhi[r]], column c to
# the rows coladj[collo[c]:colhi[c]]. Repeated entries are allowed. Lists
# are written one after another, and a list can be replaced for a while by
# appending a new one and pointing the node at it (see _override!).
struct _RuleGraph
    rowlo::Vector{Int}
    rowhi::Vector{Int}
    rowadj::Vector{Int}
    collo::Vector{Int}
    colhi::Vector{Int}
    coladj::Vector{Int}
end
_RuleGraph(m::Int, n::Int) = _RuleGraph(zeros(Int, m), zeros(Int, m), Int[],
                                        zeros(Int, n), zeros(Int, n), Int[])

# Write the lists of all nodes on one side (lo, hi, adj of the rows or of
# the columns) afresh: list(k, out) appends the list of node k to out.
function _set_lists!(lo::Vector{Int}, hi::Vector{Int}, adj::Vector{Int}, list::F) where {F}
    empty!(adj)
    for k in eachindex(lo)
        lo[k] = length(adj) + 1
        list(k, adj)
        hi[k] = length(adj)
    end
end

# Replace the lists of the nodes `ks` on one side, appending them after the
# `base` entries of adj; the old lists stay in place, so _restore! undoes
# this by resetting the ranges of `ks` from `saved`.
function _override!(lo::Vector{Int}, hi::Vector{Int}, adj::Vector{Int}, base::Int,
                    saved::Vector{Int}, ks, list::F) where {F}
    resize!(adj, base)
    empty!(saved)
    for k in ks
        push!(saved, lo[k], hi[k])
        lo[k] = length(adj) + 1
        list(k, adj)
        hi[k] = length(adj)
    end
end
function _restore!(lo::Vector{Int}, hi::Vector{Int}, saved::Vector{Int}, ks)
    for (t, k) in enumerate(ks)
        lo[k] = saved[2t - 1]
        hi[k] = saved[2t]
    end
end

# Workspace for _rule_sccs!.
struct _SccWork
    order::Vector{Int}
    ends::Vector{Int}
    index::Vector{Int}
    low::Vector{Int}
    pos::Vector{Int}
    onstack::Vector{Bool}
    stack::Vector{Int}
    calls::Vector{Int}
end
_SccWork(N::Int) = _SccWork(Int[], Int[], Vector{Int}(undef, N), Vector{Int}(undef, N),
                            Vector{Int}(undef, N), zeros(Bool, N), Int[], Int[])

# Strongly connected components (Tarjan's algorithm, iterative) of `g`, with
# the nodes that have `skip[v]` set left out. On return `w.order` holds the
# nodes component by component, successors first, and `w.ends` the position
# in `w.order` at which each component ends — so every prefix of `w.order`
# that stops at a component boundary is closed under the edges.
function _rule_sccs!(w::_SccWork, g::_RuleGraph, m::Int, n::Int, skip::Vector{Bool})
    index, low, pos, onstack, stack, calls = w.index, w.low, w.pos, w.onstack, w.stack, w.calls
    rowlo, rowhi, rowadj, collo, colhi, coladj = g.rowlo, g.rowhi, g.rowadj, g.collo, g.colhi, g.coladj
    fill!(index, 0)
    empty!(w.order); empty!(w.ends); empty!(stack); empty!(calls)
    counter = 0
    @inbounds for root in 1:m+n
        (skip[root] || index[root] != 0) && continue
        index[root] = low[root] = (counter += 1)
        pos[root] = root <= m ? rowlo[root] : collo[root - m]
        push!(stack, root); onstack[root] = true
        push!(calls, root)
        while !isempty(calls)
            v = calls[end]
            descended = false
            lim = v <= m ? rowhi[v] : colhi[v - m]
            while pos[v] <= lim
                k = pos[v]
                pos[v] = k + 1
                u = v <= m ? m + rowadj[k] : coladj[k]
                skip[u] && continue
                if index[u] == 0
                    index[u] = low[u] = (counter += 1)
                    pos[u] = u <= m ? rowlo[u] : collo[u - m]
                    push!(stack, u); onstack[u] = true
                    push!(calls, u)
                    descended = true
                    break
                elseif onstack[u]
                    low[v] = min(low[v], index[u])
                end
            end
            descended && continue
            pop!(calls)
            if low[v] == index[v]
                while true
                    u = pop!(stack)
                    onstack[u] = false
                    push!(w.order, u)
                    u == v && break
                end
                push!(w.ends, length(w.order))
            end
            isempty(calls) || (low[calls[end]] = min(low[calls[end]], low[v]))
        end
    end
    nothing
end

# Candidate pivots for _find_two_separation: the edges of a spanning tree of
# the support graph of M (rows and columns as vertices, nonzeros as edges).
# For a connected M, the two sides of any 2-separation are joined by a tree
# edge, and that edge is a nonzero of the rank-1 block because the other
# cross block is zero. If M is not connected, every nonzero is returned.
function _two_separation_pivots(M::Matrix{Int})::Vector{Tuple{Int,Int}}
    m, n = size(M)
    pivots = Tuple{Int,Int}[]
    seenR = falses(m)
    seenC = falses(n)
    queue = [1]                          # rows as i, columns as m + j
    seenR[1] = true
    head = 0
    @inbounds while head < length(queue)
        v = queue[head += 1]
        if v <= m
            for c in 1:n
                (seenC[c] || iszero(M[v, c])) && continue
                seenC[c] = true; push!(queue, m + c); push!(pivots, (v, c))
            end
        else
            c = v - m
            for r in 1:m
                (seenR[r] || iszero(M[r, c])) && continue
                seenR[r] = true; push!(queue, r); push!(pivots, (r, c))
            end
        end
    end
    length(queue) == m + n && return pivots
    [(i, j) for j in 1:n for i in 1:m if !iszero(M[i, j])]
end

"""
    _find_two_separation(M)

Search for a 2-separation of `M`: a split of the rows into R1 ∪ R2 and the
columns into C1 ∪ C2, each side holding at least two rows-plus-columns, with

    M[R2, C1] = 0   and   rank M[R1, C2] = 1.

Returns `(R1, C1)` as sorted index vectors, or `nothing` if `M` has no
2-separation. `M` must have entries in {-1, 0, 1}. Every 2-separation of a
connected matrix has exactly one nonzero cross block, so naming the sides so
that it is `M[R1, C2]` loses no generality.

Polynomial, O((m + n) · m · n) for a connected matrix. Fix a nonzero entry
(i0, j0) of the rank-1 block: row i0 is on side 1, column j0 on side 2.
Membership of side 1 is then closed under two single-premise rules:

  * a column on side 1 pulls in every row where it is nonzero (keeps
    M[R2, C1] = 0);
  * a row r on side 1 pulls in every column c for which the 2×2 minor on
    rows {i0, r}, columns {j0, c} is nonzero (a block with M[i0, j0] ≠ 0 has
    rank 1 iff all 2×2 minors through that entry vanish).

So the rules form a digraph on the other m+n-2 rows and columns, and the
valid choices of side 1 are exactly {i0} ∪ S for S a nonempty proper subset
closed under its edges. Such an S exists iff the digraph has more than one
strongly connected component. Only the edges of a spanning tree of the
support graph need to be tried as (i0, j0), see `_two_separation_pivots`.

Balanced splits are preferred, because they keep the recursion on the two
pieces shallow, where always peeling off a small piece would re-examine the
large remainder once per piece: for each pivot, the closed set chosen is the
union of components, in the order Tarjan's algorithm emits them, that is
nearest to half of the rows and columns, and a few pivots are compared
before settling on one.
"""
function _find_two_separation(M::Matrix{Int})::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
    m, n = size(M)
    (m + n < 4 || m < 1 || n < 1) && return nothing
    n_nodes = m + n - 2
    row_sup = [findall(!iszero, @view M[r, :]) for r in 1:m]
    col_sup = [findall(!iszero, @view M[:, c]) for c in 1:n]
    w = _SccWork(m + n)
    skip = zeros(Bool, m + n)
    # Support rule: a column points to the rows of its support. Minor rule:
    # row r points to column c when p·M[r,c] ≠ M[r,j0]·M[i0,c], which needs
    # M[r,c] ≠ 0 or M[r,j0]·M[i0,c] ≠ 0.
    g = _RuleGraph(m, n)
    _set_lists!(g.collo, g.colhi, g.coladj, (c, out) -> append!(out, col_sup[c]))

    # Most balanced closed set for one pivot: (size, R1, C1), size 0 if none.
    function split(i0, j0)
        p = M[i0, j0]
        _set_lists!(g.rowlo, g.rowhi, g.rowadj, function (r, out)
            q = M[r, j0]
            for c in row_sup[r]
                p * M[r, c] != M[i0, c] * q && push!(out, c)
            end
            if q != 0
                for c in row_sup[i0]
                    M[r, c] == 0 && push!(out, c)
                end
            end
        end)
        skip[i0] = skip[m + j0] = true
        _rule_sccs!(w, g, m, n, skip)
        skip[i0] = skip[m + j0] = false
        order, ends = w.order, w.ends
        length(ends) == 1 && return (0, Int[], Int[])       # strongly connected
        best = ends[1]
        for e in @view ends[1:end-1]
            abs(2e - n_nodes) < abs(2best - n_nodes) && (best = e)
        end
        R1 = [i0]; C1 = Int[]
        for v in @view order[1:best]
            v <= m ? push!(R1, v) : push!(C1, v - m)
        end
        (min(best, n_nodes - best), sort!(R1), sort!(C1))
    end

    # How balanced the split can be depends on the pivot: one inside a small
    # piece at the end of a long chain can only cut that piece off. So a few
    # pivots spread over the spanning tree are tried first and the best split
    # kept, stopping early at one with a quarter of the matrix on each side.
    pivots = _two_separation_pivots(M)
    L = length(pivots)
    L == 0 && return nothing                    # zero matrix
    tried = falses(L)
    found = (0, Int[], Int[])
    for f in (4, 2, 6, 1, 5, 3, 7)
        k = clamp((f * L) ÷ 8, 1, L)
        tried[k] && continue
        tried[k] = true
        cand = split(pivots[k]...)
        cand[1] > found[1] && (found = cand)
        4 * found[1] >= n_nodes && break
    end
    found[1] > 0 && return (found[2], found[3])
    for k in 1:L
        tried[k] && continue
        cand = split(pivots[k]...)
        cand[1] > 0 && return (cand[2], cand[3])
    end
    return nothing
end

# After _rule_sccs!: a set of nodes that is closed under the edges, has at
# least `lo` and at most `hi` nodes and satisfies `accept`, as a vector, or
# `nothing` if none is found. Prefixes of `w.order` are tried first, nearest
# to the middle of the range first. If no prefix fits, all unions of
# components are checked, provided there are at most 12 components: with
# lo = 2 and hi two less than the number of nodes, as _find_three_separation
# calls it, a miss means every prefix has 1 node or all but 1, so there are
# at most three.
function _closed_set(w::_SccWork, g::_RuleGraph, m::Int, n::Int, skip::Vector{Bool},
                     lo::Int, hi::Int, accept::H) where {H}
    order, ends = w.order, w.ends
    lo > hi && return nothing
    k = length(ends)
    k < 2 && return nothing                  # strongly connected
    if any(e -> lo <= e <= hi, ends)
        fits = [e for e in ends if lo <= e <= hi]
        for e in sort!(fits; by = e -> abs(2e - lo - hi))
            set = order[1:e]
            accept(set) && return set
        end
        return nothing
    end

    # No prefix fits. Unions of components that are not prefixes can still be
    # closed (two components with no edge between them, say).
    k > 12 && return nothing
    comp = zeros(Int, m + n)
    let c = 1
        for (pos, v) in enumerate(order)
            pos > ends[c] && (c += 1)
            comp[v] = c
        end
    end
    sizes = [ends[c] - (c == 1 ? 0 : ends[c-1]) for c in 1:k]
    succ = zeros(UInt, k)                # components each component points into
    @inbounds for v in order
        if v <= m
            for q in g.rowlo[v]:g.rowhi[v]
                u = m + g.rowadj[q]
                skip[u] || (succ[comp[v]] |= UInt(1) << (comp[u] - 1))
            end
        else
            for q in g.collo[v-m]:g.colhi[v-m]
                u = g.coladj[q]
                skip[u] || (succ[comp[v]] |= UInt(1) << (comp[u] - 1))
            end
        end
    end
    for mask in UInt(1):(UInt(1) << k) - UInt(2)
        total = 0; closed = true
        for c in 1:k
            (mask >> (c - 1)) & 1 == 1 || continue
            total += sizes[c]
            succ[c] & ~mask == 0 || (closed = false; break)
        end
        (closed && lo <= total <= hi) || continue
        set = [v for v in order if (mask >> (comp[v] - 1)) & 1 == 1]
        accept(set) && return set
    end
    nothing
end

# Spanning forest of the bipartite graph on the rows other than `i0` and the
# columns other than `j0` of an m×n matrix whose edges are the pairs (r, c)
# with `edge(r, c)`. Edges listed in `preferred` are taken first. Returns the
# forest edges and the component of every row and of every column, as the
# representative node of a union-find structure (rows as i, columns as
# m + j).
function _rule_forest(m::Int, n::Int, i0::Int, j0::Int, edge::F,
                      preferred::Vector{Tuple{Int,Int}}) where {F}
    parent = collect(1:m+n)
    function find(x)
        @inbounds while parent[x] != x
            parent[x] = parent[parent[x]]
            x = parent[x]
        end
        x
    end
    forest = Tuple{Int,Int}[]
    function join!(r, c)
        (r == i0 || c == j0 || !edge(r, c)) && return
        a = find(r); b = find(m + c)
        a == b && return
        @inbounds parent[a] = b
        push!(forest, (r, c))
    end
    for (r, c) in preferred
        join!(r, c)
    end
    for c in 1:n, r in 1:m
        join!(r, c)
    end
    forest, [find(r) for r in 1:m], [find(m + c) for c in 1:n]
end

# The elements of v in the order 1, 1 + s, 1 + 2s, … (mod length(v)) for a
# stride s near length(v)/φ coprime to it, so that every stretch of the order
# is spread evenly over v. Used for the pivots of _find_three_separation: any
# tree edge that crosses the separation will do, but in breadth-first order
# the crossing edges come in runs (the neighbours of one row or column,
# mostly on the far side), and taken in that order a TU matrix could spend
# most of the search on the edges before the first run.
function _spread(v::Vector{T}) where {T}
    L = length(v)
    s = max(1, round(Int, L * 0.6180339887))
    while gcd(s, L) != 1
        s += 1
    end
    T[v[mod1(1 + (k - 1) * s, L)] for k in 1:L]
end

"""
    _find_three_separation(M; accept = (R1, C1) -> true)

Search for a 3-separation of `M`: a split of the rows into R1 ∪ R2 and the
columns into C1 ∪ C2, each side holding at least four rows-plus-columns, with

    rank M[R1, C2] + rank M[R2, C1] = 2.

Returns `(R1, C1)` as sorted index vectors, or `nothing` if there is none.
`M` must have entries in {-1, 0, 1}, be connected and have no 2-separation
(so the rank sum of a split with four elements on each side is never less
than 2).

With `accept`, only splits for which `accept(R1, C1)` holds are returned.
The search then stays sound but is no longer exhaustive: for each choice of
fixed elements only some of the closed sets are offered to `accept`.

Write B = M[R1, C2] and C = M[R2, C1]. The sides can be named so that B
contains an edge (i1, j1) of a spanning tree of the support graph, because
some tree edge joins the two sides. Two kinds of split remain.

**rank B = rank C = 1.** Fix also a nonzero (i2, j2) of C. A block with a
nonzero entry has rank 1 iff every 2×2 minor through that entry vanishes, so

  * a row r on side 1 pulls in every column c whose minor with (i1, j1) is
    nonzero (keeps rank B = 1);
  * a column c on side 1 pulls in every row r whose minor with (i2, j2) is
    nonzero (keeps rank C = 1).

**rank B = 2, C = 0.** Fix also (i2, j2) with rows i1, i2 and columns j1, j2
forming a nonsingular 2×2 block of B; one exists for every nonzero (i1, j1)
of a rank-2 block. A block containing a nonsingular 2×2 block has rank 2 iff
every 3×3 minor containing it vanishes, so

  * a row r on side 1 pulls in every column c whose 3×3 minor with the block
    is nonzero (keeps rank B = 2);
  * a column c on side 1 pulls in every row where it is nonzero (keeps C = 0).

Either way the rules have a single premise each and form a digraph on the
rows and columns other than the four fixed ones; the rules never involve a
fixed row or column. The admissible sides are the two fixed elements of side
1 together with a set that is closed under the edges, holding at least 2 and
at most m + n - 6 nodes.

Not every (i2, j2) has to be tried. Take the graph on the rows other than i1
and the columns other than j1 whose edges are the nonzeros of M that cannot
lie in B (first kind: B is rank 1 through (i1, j1), so its nonzeros (r, c)
have M[r, j1] ≠ 0, M[i1, c] ≠ 0 and a vanishing minor), or the nonzeros of M
that stay nonzero in the Schur complement of (i1, j1) (second kind: these
cannot lie in C, which is zero). An edge of this graph that joins the two
sides is then a valid (i2, j2), and if one does, so does an edge of any
spanning forest. Otherwise every component lies on one side, and (i2, j2)
is one of the remaining candidates that join two components — few, as they
all sit in rows that are nonzero in column j1 and columns that are nonzero
in row i1. That leaves about m + n candidates per (i1, j1) and
O((m + n)² · m · n) work in all, where trying every candidate
(`exhaustive = true`, kept for cross-checking) is O((m + n) · (m·n)²).

The forest is built from the spanning tree's own edges where possible, and a
candidate (i2, j2) that is a tree edge tried before (i1, j1) is skipped: with
the two exchanged it describes the same pair of fixed entries, which the
earlier pass then covers, or defers in turn to a still earlier one. That
halves the work when there is no separation.
"""
function _find_three_separation(M::Matrix{Int}; accept::A = (R1, C1) -> true,
                                exhaustive::Bool = false
                                )::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}} where {A}
    m, n = size(M)
    (m + n < 8 || m < 2 || n < 2) && return nothing
    N = m + n
    w = _SccWork(N)
    skip = zeros(Bool, N)
    row_sup = [findall(!iszero, @view M[r, :]) for r in 1:m]
    col_sup = [findall(!iszero, @view M[:, c]) for c in 1:n]
    hi = N - 6                               # nodes: N - 4; at least 2 stay out
    rows_of(set) = [v for v in set if v <= m]
    cols_of(set) = [v - m for v in set if v > m]

    # The rules are written out as adjacency lists. A rule between row r and
    # column c can only fire where an entry is nonzero in row r or in the
    # fixed row, and in column c or in the fixed column, so a list is built
    # from the supports of the two, in time proportional to their sizes. The
    # lists that depend on (i2, j2) are mostly plain supports, which do not:
    # only those of the few rows or columns that meet the support of the
    # fixed column or row differ, and each search overrides just those.
    g1 = _RuleGraph(m, n)                    # rank B = rank C = 1
    g2 = _RuleGraph(m, n)                    # rank B = 2, C = 0
    S = Matrix{Int}(undef, m, n)             # Schur complement of (i1, j1), times p
    S_sup = [Int[] for _ in 1:m]             # supports of its rows
    saved = Int[]
    S_col = Int[]                            # support of column j2 of S

    # Column rules of both kinds start from the column supports: in the
    # second kind that is the whole rule, in the first kind it is the rule
    # for the columns that are zero in row i2.
    for g in (g1, g2)
        _set_lists!(g.collo, g.colhi, g.coladj, (c, out) -> append!(out, col_sup[c]))
    end
    col_base = length(g1.coladj)

    pivots = _spread(_two_separation_pivots(M))
    turn = zeros(Int, m, n)                  # position of each pivot in the order tried
    for (t, (i, j)) in enumerate(pivots)
        turn[i, j] = t
    end
    # A candidate that had its own turn as (i1, j1) before t1 is skipped.
    done_before(i2, j2, t1) = !exhaustive && 0 < turn[i2, j2] < t1

    @inbounds for (t1, (i1, j1)) in enumerate(pivots)
        p = M[i1, j1]

        # ── rank B = rank C = 1: (i2, j2) a nonzero of C, i2 on side 2, j2 on
        # side 1.
        # Row rule, which depends on (i1, j1) only: row r points to column c
        # when p·M[r,c] ≠ M[r,j1]·M[i1,c].
        _set_lists!(g1.rowlo, g1.rowhi, g1.rowadj, function (r, out)
            a = M[r, j1]
            for c in row_sup[r]
                p * M[r, c] != a * M[i1, c] && push!(out, c)
            end
            if a != 0
                for c in row_sup[i1]
                    M[r, c] == 0 && push!(out, c)
                end
            end
        end)

        seeds = if exhaustive
            [(i, j) for j in 1:n for i in 1:m if i != i1 && j != j1 && M[i, j] != 0]
        else
            in_B = (r, c) -> M[r, j1] != 0 && M[i1, c] != 0 && p * M[r, c] == M[r, j1] * M[i1, c]
            forest, rcomp, ccomp = _rule_forest(m, n, i1, j1,
                                                (r, c) -> M[r, c] != 0 && !in_B(r, c), pivots)
            for c in 1:n, r in 1:m
                (r == i1 || c == j1 || M[r, c] == 0 || rcomp[r] == ccomp[c]) && continue
                in_B(r, c) && push!(forest, (r, c))
            end
            forest
        end
        for (i2, j2) in seeds
            done_before(i2, j2, t1) && continue
            q = M[i2, j2]
            # Column rule: column c points to row r when
            # q·M[r,c] ≠ M[r,j2]·M[i2,c] — the support of column c unless
            # M[i2,c] ≠ 0.
            _override!(g1.collo, g1.colhi, g1.coladj, col_base, saved, row_sup[i2],
                       function (c, out)
                b = M[i2, c]
                for r in col_sup[c]
                    q * M[r, c] != M[r, j2] * b && push!(out, r)
                end
                for r in col_sup[j2]
                    M[r, c] == 0 && push!(out, r)
                end
            end)

            skip[i1] = skip[i2] = skip[m + j1] = skip[m + j2] = true
            _rule_sccs!(w, g1, m, n, skip)
            set = nothing
            if length(w.ends) >= 2               # not strongly connected
                side = set -> (sort!([i1; rows_of(set)]), sort!([j2; cols_of(set)]))
                set = _closed_set(w, g1, m, n, skip, 2, hi, set -> accept(side(set)...))
                set !== nothing && return side(set)
            end
            skip[i1] = skip[i2] = skip[m + j1] = skip[m + j2] = false
            _restore!(g1.collo, g1.colhi, saved, row_sup[i2])
        end

        # ── rank B = 2, C = 0: rows i1, i2 on side 1, columns j1, j2 on side 2.
        # The 3×3 minor on rows i1, i2, r and columns j1, j2, c is, up to the
        # factor p, the 2×2 minor on rows i2, r and columns j2, c of the
        # Schur complement S of (i1, j1). Row i1 and column j1 of S are zero.
        for r in 1:m
            empty!(S_sup[r])
        end
        for c in 1:n
            t = M[i1, c]
            for r in 1:m
                x = p * M[r, c] - M[r, j1] * t
                S[r, c] = x
                x != 0 && push!(S_sup[r], c)
            end
        end
        # Row rule for the rows that are zero in column j2 of S.
        _set_lists!(g2.rowlo, g2.rowhi, g2.rowadj, (r, out) -> append!(out, S_sup[r]))
        row_base = length(g2.rowadj)

        seeds = if exhaustive
            [(i, j) for j in 1:n for i in 1:m if i != i1 && j != j1 && S[i, j] != 0]
        else
            forest, rcomp, ccomp = _rule_forest(m, n, i1, j1,
                                                (r, c) -> M[r, c] != 0 && S[r, c] != 0, pivots)
            for c in 1:n, r in 1:m
                (r == i1 || c == j1 || M[r, c] != 0 || rcomp[r] == ccomp[c]) && continue
                S[r, c] != 0 && push!(forest, (r, c))
            end
            forest
        end
        for (i2, j2) in seeds
            done_before(i2, j2, t1) && continue
            x = S[i2, j2]
            # Row rule: row r points to column c when
            # x·S[r,c] ≠ S[r,j2]·S[i2,c] — the support of row r of S unless
            # S[r,j2] ≠ 0.
            empty!(S_col)
            for r in 1:m
                S[r, j2] != 0 && push!(S_col, r)
            end
            _override!(g2.rowlo, g2.rowhi, g2.rowadj, row_base, saved, S_col,
                       function (r, out)
                a = S[r, j2]
                for c in S_sup[r]
                    x * S[r, c] != a * S[i2, c] && push!(out, c)
                end
                for c in S_sup[i2]
                    S[r, c] == 0 && push!(out, c)
                end
            end)

            skip[i1] = skip[i2] = skip[m + j1] = skip[m + j2] = true
            _rule_sccs!(w, g2, m, n, skip)
            set = nothing
            if length(w.ends) >= 2               # not strongly connected
                side = set -> (sort!([i1; i2; rows_of(set)]), sort!(cols_of(set)))
                set = _closed_set(w, g2, m, n, skip, 2, hi, set -> accept(side(set)...))
                set !== nothing && return side(set)
            end
            skip[i1] = skip[i2] = skip[m + j1] = skip[m + j2] = false
            _restore!(g2.rowlo, g2.rowhi, saved, S_col)
        end
    end
    return nothing
end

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

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Theorem 20.3, Case 4.
"""
function _find_epsilon(A::Matrix{Int}, R_rows::Vector{Int}, K_cols::Vector{Int})::Tuple{Bool, Int}
    m, n = size(A)

    for j in K_cols, i in R_rows
        A[i, j] != 0 && return (true, A[i, j])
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

    found_target == 0 && return (false, 0)

    delta = 0
    v = found_target
    while pred[v] != 0
        delta += predval[v]
        v = pred[v]
    end

    mod4 = mod(delta, 4)
    mod4 == 1 && return (true, 1)
    mod4 == 3 && return (true, -1)
    error("δ = $delta is even — path should have odd length")
end


# ──────────────────────────────────────────────────────────────────────────────
# Seymour decomposition operations
# ──────────────────────────────────────────────────────────────────────────────

"""
    one_sum(A, B)

Compute the 1-sum of integer matrices `A` and `B`.

The 1-sum is the block diagonal matrix:

    [A  0]
    [0  B]

If `A` and `B` are both totally unimodular, so is their 1-sum.

# Arguments
- `A`, `B`: Integer matrices, each with r + c ≥ 4.

# Example
```jldoctest
julia> one_sum([1 1; 0 1], [1 0; 1 1])
4×4 Matrix{Int64}:
 1  1  0  0
 0  1  0  0
 0  0  1  0
 0  0  1  1
```

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Chapter 20.
"""
function one_sum(A::Matrix{Int}, B::Matrix{Int})
    rA, cA = _check_size(A)
    rB, cB = _check_size(B)
    C = zeros(Int, rA + rB, cA + cB)
    C[1:rA,       1:cA      ] = A
    C[rA+1:rA+rB, cA+1:cA+cB] = B
    return C
end

"""
    two_sum(A, B)

Compute the 2-sum of integer matrices `A` and `B`.

`A` must have a distinguished last column `a`, and `B` a distinguished first
row `bᵀ`. The 2-sum is:

    [Am   a⊗b]
    [0    Bm ]

where Am is A with its last column removed, and Bm is B with its first row
removed.

If `A` and `B` are both totally unimodular, so is their 2-sum.

# Arguments
- `A`, `B`: Integer matrices, each with r + c ≥ 4; `A` with at least one
  column and `B` with at least one row. An `ArgumentError` is thrown otherwise.

# Example
```jldoctest
julia> two_sum([1 0 1; 0 1 1], [1 1; 1 0; 0 1])   # a = [1, 1], b = [1, 1]
4×4 Matrix{Int64}:
 1  0  1  1
 0  1  1  1
 0  0  1  0
 0  0  0  1
```

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Chapter 20.
"""
function two_sum(A::Matrix{Int}, B::Matrix{Int})
    _check_size(A)
    _check_size(B)
    size(A, 2) >= 1 ||
        throw(ArgumentError("Matrix A needs at least one column (its last column is a)."))
    size(B, 1) >= 1 ||
        throw(ArgumentError("Matrix B needs at least one row (its first row is bᵀ)."))
    @views Am, a = A[:, 1:end-1], A[:, end]
    @views b,  Bm = B[1, :],      B[2:end, :]
    rA, cA = size(Am)
    rB, cB = size(Bm)
    C = zeros(Int, rA + rB, cA + cB)
    @views C[1:rA,       1:cA      ] = Am
    @views C[rA+1:rA+rB, cA+1:cA+cB] = Bm
    @views C[1:rA,       cA+1:cA+cB] = a * b'
    return C
end

"""
    three_sum(A, B)

Compute the 3-sum of integer matrices `A` and `B`.

`A` must have the form:

    [Am   a  a]
    [cᵀ   0  1]

and `B` must have the form:

    [1  0  bᵀ]
    [d  d  Bm]

where `a`, `c`, `b`, `d` are vectors. The 3-sum combines these matrices
by eliminating the shared structure:

    [Am    a⊗bᵀ]
    [d⊗cᵀ  Bm  ]

If `A` and `B` are both totally unimodular, so is their 3-sum.

The corner entries are fixed at `0 1` in the last row of `A` and `1 0` in the
first row of `B`. Taking a 3-sum apart again can need a -1 in place of one of
those 1s (the ε of Schrijver's Theorem 20.3, Case 4, which
`is_totally_unimodular` works out for each piece), so not every pair of
pieces of a decomposition is of this form.

# Arguments
- `A`, `B`: Integer matrices in the required form; an `ArgumentError` is
  thrown otherwise.

# Example
```jldoctest
julia> three_sum([1 0 1 1; 0 1 1 1; 1 1 0 1], [1 0 1 0; 1 1 0 1; 1 1 1 1])
4×4 Matrix{Int64}:
 1  0  1  0
 0  1  1  0
 1  1  0  1
 1  1  1  1
```

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Chapter 20.
"""
function three_sum(A::Matrix{Int}, B::Matrix{Int})
    _check_size(A)
    _check_size(B)
    @views begin
        # Am and Bm need at least one row and one column each.
        (size(A, 1) < 2 || size(A, 2) < 3) &&
            throw(ArgumentError("Matrix A does not have the required form for a 3-sum."))
        (size(B, 1) < 2 || size(B, 2) < 3) &&
            throw(ArgumentError("Matrix B does not have the required form for a 3-sum."))
        (A[1:end-1, end-1] != A[1:end-1, end] ||
         A[end, end-1] != 0 || A[end, end] != 1) &&
            throw(ArgumentError("Matrix A does not have the required form for a 3-sum."))
        (B[2:end, 1] != B[2:end, 2] ||
         B[1, 1] != 1 || B[1, 2] != 0) &&
            throw(ArgumentError("Matrix B does not have the required form for a 3-sum."))
    end
    @views Am, a, c = A[1:end-1, 1:end-2], A[1:end-1, end], A[end, 1:end-2]
    @views Bm, b, d = B[2:end,   3:end  ], B[1,       3:end], B[2:end, 1]
    rA, cA = size(Am)
    rB, cB = size(Bm)
    C = zeros(Int, rA + rB, cA + cB)
    @views C[1:rA,       1:cA      ] = Am
    @views C[1:rA,       cA+1:cA+cB] = a * b'
    @views C[rA+1:rA+rB, 1:cA      ] = d * c'
    @views C[rA+1:rA+rB, cA+1:cA+cB] = Bm
    return C
end

# Convenience methods: accept any integer matrices (Int8, adjoints, views, …).
for f in (:one_sum, :two_sum, :three_sum)
    @eval $f(A::AbstractMatrix{<:Integer}, B::AbstractMatrix{<:Integer}) =
        $f(Matrix{Int}(A), Matrix{Int}(B))
end

# ──────────────────────────────────────────────────────────────────────────────
# Total unimodularity tests
# ──────────────────────────────────────────────────────────────────────────────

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

"""
    is_totally_unimodular(M; algorithm = :decomposition)

Test whether the matrix `M` is totally unimodular (TU), i.e. whether every
square submatrix of `M` has determinant in {-1, 0, 1}.

Any `AbstractMatrix` of real numbers is accepted: integer types, `Bool`,
`Float64` (as in optimisation models), `Rational`, sparse matrices and views.
An entry other than -1, 0 or 1 (including a non-integer or `NaN`) is itself a
1×1 submatrix with a bad determinant, so `false` is returned.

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
    algorithm === :decomposition && return _is_tu_recursive(M, true)
    algorithm === :exhaustive && return _is_tu_recursive(M, false)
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
function _is_tu_recursive(M::Matrix{Int}, fast::Bool)::Bool
    ok, M = _reduce(M)
    ok || return false
    (size(M, 1) == 0 || size(M, 2) == 0) && return true

    # 1-sum: split into connected components and test each independently.
    # O(m·n) bipartite BFS — far cheaper than any subsequent step.
    let comps = _bipartite_components(M)
        if comps !== nothing
            return all(((rows, cols),) -> _is_tu_recursive(M[rows, cols], fast), comps)
        end
    end

    return _is_tu_irreducible(M, fast)
end

# Blocks whose smaller dimension is at most this are decided by the exact
# Ghouila-Houri test instead of being searched for a 3-separation. Measured
# on TU blocks with no 2-separation, the search route is level at 8 and
# ahead beyond (4 ms against 6 ms at 15×13, 0.7 ms against 0.6 s at 21×19).
# A Ref so that tests can set it to 0 and compare the search route with the
# exact test on small matrices.
const _PARTITION_MAX_DIM = Ref(8)

# TU test for a matrix that is already reduced and connected.
function _is_tu_irreducible(M::Matrix{Int}, fast::Bool)::Bool
    _is_network_matrix(M) && return true
    _is_network_matrix(Matrix{Int}(M')) && return true
    _is_special_matrix(M) && return true

    # 2-sum splitting: a polynomial search for a 2-separation, so that the
    # exponential test below only ever sees blocks that cannot be split this
    # way — cost is then exponential in the largest such block rather than
    # in the whole matrix. With `fast = false`, blocks up to 12×12 skip this
    # and take the exhaustive Seymour decomposition search instead
    # (is_totally_unimodular with algorithm = :exhaustive).
    m, n = size(M)
    legacy = !fast && m <= 12 && n <= 12
    if !legacy
        sep = _find_two_separation(M)
        if sep !== nothing
            R1, C1 = sep
            R2 = setdiff(1:m, R1)
            C2 = setdiff(1:n, C1)
            return _apply_decomposition(M, M[R1, C1], M[R1, C2], M[R2, C1], M[R2, C2],
                                        1, 0, fast)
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

    if !legacy
        # Small blocks: the exact branch-and-prune Ghouila-Houri test is
        # exponential in the smaller dimension but faster than searching
        # for a separation at these sizes.
        min(m, n) <= _PARTITION_MAX_DIM[] && return _tu_partition(M)

        # M is reduced, connected, has no 2-separation and is neither a
        # network matrix, the transpose of one, nor F_1/F_2. By Seymour's
        # theorem it is then TU only if it has a 3-separation, and
        # _find_three_separation is exhaustive.
        sep = _find_three_separation(M)
        sep === nothing && return false
        R1, C1 = sep
        R2 = setdiff(1:m, R1)
        C2 = setdiff(1:n, C1)
        A, B, C, D = M[R1, C1], M[R1, C2], M[R2, C1], M[R2, C2]
        return _apply_decomposition(M, A, B, C, D, _rank_int(B), _rank_int(C), fast)
    end

    # Exhaustive search, ≤12×12 only: no separation means not TU.
    found, (A, B, C, D) = _decompose(M)
    found || return false

    rB = _rank_int(B)
    rC = _rank_int(C)
    return _apply_decomposition(M, A, B, C, D, rB, rC, fast)
end

# Continue Cases 5/6 after the pivot: P is the pivoted matrix and (R1, C1),
# (R2, C2) the split carried over from before the pivot, which has
# rank(B) = rank(C) = 1 there.
function _apply_pivoted(P::Matrix{Int}, R1, C1, R2, C2, fast::Bool)::Bool
    A, B, C, D = P[R1, C1], P[R1, C2], P[R2, C1], P[R2, C2]
    rB, rC = _rank_int(B), _rank_int(C)
    (rB == 1 && rC == 1) ||
        error("split of the pivoted matrix has rank(B) = $rB, rank(C) = $rC, expected 1 and 1")
    _apply_decomposition(P, A, B, C, D, 1, 1, fast)
end

# Dispatch on the rank case of a decomposition M = [A B; C D] of a reduced,
# connected matrix M.
function _apply_decomposition(M::Matrix{Int},
                               A::Matrix{Int}, B::Matrix{Int},
                               C::Matrix{Int}, D::Matrix{Int},
                               rB::Int, rC::Int, fast::Bool)::Bool
    if rB == 0 && rC == 0
        return _is_tu_recursive(A, fast) && _is_tu_recursive(D, fast)

    elseif rB == 1 && rC == 0
        f, g = _extract_rank1(B)
        return _is_tu_recursive([A f], fast) &&
               _is_tu_recursive([g; D], fast)

    elseif rB == 0 && rC == 1
        f, g = _extract_rank1(C)
        return _is_tu_recursive([A; g], fast) &&
               _is_tu_recursive([f D], fast)

    elseif rB == 1 && rC == 1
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
        ok1, ε₁ = _find_epsilon(A_norm, B_rows, C_cols)
        ok2, ε₂ = _find_epsilon(D_norm, C_rows, B_cols)
        # No R–K path means ε is undetermined, not that M is non-TU. It also
        # means M has a 2-separation (the part of A reachable from R splits
        # off), so it cannot happen when M has none; see _FALLBACKS.
        (ok1 && ok2) || return _fallback(M, :epsilon)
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
        return _is_tu_recursive(mat1, fast) &&
               _is_tu_recursive(mat2, fast)

    elseif rB == 2 && rC == 0
        # Case 5: pivot on a nonzero of B. A pivot exchanges the roles of its
        # row and its column, so the same split of the matroid's elements —
        # the pivot row now counted with side 2, the pivot column with side
        # 1 — is a split of the pivoted matrix, and there rank(B) =
        # rank(C) = 1: B becomes its own Schur complement, and C a multiple
        # of the pivot column of D times the pivot row of A. Case 4 is
        # applied to that split directly. Searching the pivoted matrix
        # afresh instead can return another rank-2 split and pivot straight
        # back.
        # (No comprehensions over pi, pj, rA, cA below: Case 6 assigns them
        # too, and a closure capturing them would box them.)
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
        return _apply_pivoted(P, R1, C1, R2, C2, fast)

    elseif rB == 0 && rC == 2
        # Case 6: as Case 5, pivoting on a nonzero of C. The pivot row now
        # counts with side 1 and the pivot column with side 2.
        pivot_pos = findfirst(!iszero, C)
        pivot_pos === nothing && error("C has rank 2 but no nonzero entries")
        pi, pj = pivot_pos[1], pivot_pos[2]
        rA, cA = size(A)
        rC_size = size(C, 1)
        cD = size(D, 2)
        row_order = [rA+pi; collect(1:rA); deleteat!(collect(rA+1:rA+rC_size), pi)]
        col_order = [pj; deleteat!(collect(1:cA), pj); collect(cA+1:cA+cD)]
        M_full = [A zeros(Int,rA,cD); C D]
        P = pivot(M_full[row_order, col_order], 1)
        all(x -> -1 <= x <= 1, P) || return false
        R1 = 1:rA+1;                 C1 = 2:cA
        R2 = rA+2:size(P, 1);        C2 = [1; cA+1:cA+cD]
        return _apply_pivoted(P, R1, C1, R2, C2, fast)

    else
        error("Unexpected rank(B) + rank(C) = $(rB + rC)")
    end
end


# ──────────────────────────────────────────────────────────────────────────────
# Partition algorithm (Ghouila-Houri criterion)
# Originally a port of tuPartition / tuPartitionSubset / tuPartitionSearch from
# cmr/tu.c. The subset enumeration and the per-subset sign search remain
# separate phases (see comments in _tu_partition for why they must); the sign
# search is branch-and-prune, which is orders of magnitude faster than the
# plain 3^r enumeration on typical inputs.
# ──────────────────────────────────────────────────────────────────────────────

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

"""
    _camion_violation(M)

A square submatrix of `M` (entries in {-1, 0, 1}) with determinant ±2, as
`(rows, cols)`, or `nothing` if none is found. Not finding one does not mean
`M` is TU.

Camion's signing test, ported from CMR's
`CMRcamionComputeSignSequentiallyConnected` (in test mode, without changing
signs): the rows are added one at a time, and a breadth-first search from
the first column of the new row, through the earlier rows only, reaches the
columns of the new row in turn. Each time it reaches one, the search path
back to the previous one closes a cycle through the new row that is
chordless in the support graph. A cycle submatrix has determinant ±2 exactly
when its entries sum to 2 (mod 4), and then it is returned. If no row closes
such a cycle, `M` is Camion-signed: every TU matrix is, and a matrix that is
not TU but is Camion-signed has a support that no signing makes TU, which is
left to the decomposition.

Every submatrix returned has its determinant checked exactly first, so a
`false` built on this never depends on the cycle argument. Works over the
smaller dimension; O(min(m, n) · nnz).
"""
function _camion_violation(M::Matrix{Int})::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
    m, n = size(M)
    if m > n
        v = _camion_violation(Matrix{Int}(M'))
        return v === nothing ? nothing : (v[2], v[1])
    end
    # Number rows and columns in breadth-first order of the support graph,
    # as CMR's block decomposition does: then every row after the first of
    # its component meets a column of an earlier row, which the cycle
    # argument needs. Run on the renumbered matrix and map the answer back.
    ro, co = _bfs_order(M)
    v = _camion_violation_ordered(M[ro, co])
    return v === nothing ? nothing : (sort!(ro[v[1]]), sort!(co[v[2]]))
end

# Rows and columns of M in order of discovery by a breadth-first search of
# its support graph, one component after another.
function _bfs_order(M::Matrix{Int})::Tuple{Vector{Int}, Vector{Int}}
    m, n = size(M)
    row_seen = falses(m); col_seen = falses(n)
    ro = Int[]; co = Int[]
    queue = Int[]                          # rows as r, columns as m + c
    for start in 1:m
        row_seen[start] && continue
        row_seen[start] = true; push!(ro, start); push!(queue, start)
        head = 0
        while head < length(queue)
            v = queue[head += 1]
            if v <= m
                for c in 1:n
                    (col_seen[c] || M[v, c] == 0) && continue
                    col_seen[c] = true; push!(co, c); push!(queue, m + c)
                end
            else
                c = v - m
                for r in 1:m
                    (row_seen[r] || M[r, c] == 0) && continue
                    row_seen[r] = true; push!(ro, r); push!(queue, r)
                end
            end
        end
        empty!(queue)
    end
    append!(co, findall(!, col_seen))      # zero columns
    ro, co
end

# _camion_violation on a matrix whose rows and columns are in BFS order.
function _camion_violation_ordered(M::Matrix{Int})::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
    m, n = size(M)
    row_sup = [findall(!iszero, @view M[r, :]) for r in 1:m]
    col_sup = [findall(!iszero, @view M[:, c]) for c in 1:n]    # ascending rows
    # Nodes: column c is c, row r is n + r.
    status  = zeros(Bool, n + m)          # reached by the search
    pred    = zeros(Int, n + m)           # predecessor on the search tree
    predval = zeros(Int, n + m)           # entry of M on the edge to it
    target  = zeros(Int, n)               # entry of the new row in column c
    queue   = Vector{Int}(undef, n + m)
    for row in 2:m
        sup = row_sup[row]
        isempty(sup) && continue
        fill!(status, false)
        fill!(target, 0)
        for c in sup; target[c] = M[row, c]; end
        start = sup[1]
        status[start] = true
        queue[1] = start
        head, tail = 0, 1
        while head < tail
            v = queue[head += 1]
            if v > n                              # a row: go to its columns
                r = v - n
                for c in row_sup[r]
                    status[c] && continue
                    status[c] = true
                    pred[c] = v; predval[c] = M[r, c]
                    queue[tail += 1] = c
                    target[c] == 0 && continue
                    # Reached a column of the new row: walk back to the
                    # previous one, closing a cycle through the new row.
                    s = target[c]
                    rows = [row]; cols = [c]
                    p = c
                    while true
                        s += predval[p]
                        p = pred[p]
                        p > n ? push!(rows, p - n) : push!(cols, p)
                        (p <= n && target[p] != 0) && break
                    end
                    s += target[p]
                    if mod(s, 4) != 0 && length(rows) == length(cols)
                        sort!(rows); sort!(cols)
                        abs(_det_int!(M[rows, cols])) > 1 && return (rows, cols)
                    end
                end
            else                                  # a column: go to earlier rows
                for r in col_sup[v]
                    r >= row && break
                    status[n + r] && continue
                    status[n + r] = true
                    pred[n + r] = v; predval[n + r] = M[r, v]
                    queue[tail += 1] = n + r
                end
            end
        end
    end
    return nothing
end

"""
    _tu_short_cycles(M; budget = typemax(Int))

Pre-filter: `false` if `M` (entries in {-1, 0, 1}) has a 2×2 or 3×3
submatrix that is not TU, `true` if it has none or the budget ran out first.

The same answer as `_tu_eulerian(M, 3)`, found on the support graph instead
of by enumerating submatrices. A smallest non-TU submatrix is Eulerian with
entry sum ≡ 2 (mod 4) and has no zero row (Camion), so at size 2 or 3 every
row and column of it has exactly two nonzeros: its support is a 4-cycle or a
6-cycle without chords. Walking those cycles costs time in proportion to the
short paths of the support graph, which on a sparse matrix is far less than
the O(m³n) of the triple-row enumeration. With a budget the walk gives up
after about that many steps.
"""
function _tu_short_cycles(M::Matrix{Int}; budget::Int = typemax(Int))::Bool
    m, n = size(M)
    row_sup = [findall(!iszero, @view M[r, :]) for r in 1:m]
    col_sup = [findall(!iszero, @view M[:, c]) for c in 1:n]
    work = budget
    # 4-cycles r1 c1 r2 c2, r1 < r2 and c1 < c2.
    @inbounds for r1 in 1:m, c1 in row_sup[r1], r2 in col_sup[c1]
        r2 > r1 || continue
        for c2 in row_sup[r2]
            work -= 1
            (c2 > c1 && M[r1, c2] != 0) || continue
            mod(M[r1, c1] + M[r2, c1] + M[r2, c2] + M[r1, c2], 4) == 2 && return false
        end
        work < 0 && return true
    end
    # Chordless 6-cycles r1 c1 r2 c2 r3 c3, r1 the smallest row and c1 < c3.
    @inbounds for r1 in 1:m, c1 in row_sup[r1], r2 in col_sup[c1]
        r2 > r1 || continue
        for c2 in row_sup[r2]
            (c2 == c1 || M[r1, c2] != 0) && continue
            for r3 in col_sup[c2]
                (r3 > r1 && r3 != r2 && M[r3, c1] == 0) || continue
                for c3 in row_sup[r3]
                    work -= 1
                    (c3 > c1 && M[r1, c3] != 0 && M[r2, c3] == 0) || continue
                    s = M[r1, c1] + M[r2, c1] + M[r2, c2] + M[r3, c2] + M[r3, c3] + M[r1, c3]
                    mod(s, 4) == 2 && return false
                end
            end
            work < 0 && return true
        end
    end
    true
end

# ──────────────────────────────────────────────────────────────────────────────
# CMR Eulerian algorithm
# Ports tuEulerian / tuEulerianRows / tuEulerianColumns from cmr/tu.c.
# M is TU iff every square Eulerian submatrix has sum ≡ 0 (mod 4).
# A k×k submatrix is Eulerian when every row and every column within it has an
# even number of nonzeros.
# ──────────────────────────────────────────────────────────────────────────────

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

# ──────────────────────────────────────────────────────────────────────────────
# Precompilation workload
# ──────────────────────────────────────────────────────────────────────────────

# Without this the first call of a session compiles the whole decision
# procedure, about 14 s. The workload sends one small matrix down each route:
# network and special-matrix tests, 1-, 2- and 3-sum splits, the pivot cases,
# the Ghouila-Houri test, non-TU exits, and the other public entry points.
@setup_workload begin
    K33 = [1 1 0 0; 1 1 1 0; 1 0 0 -1; 0 1 1 1; 0 0 1 1]
    K33d = [1 1 1 0 0; 1 1 0 1 0; 0 1 0 1 1; 0 0 -1 1 1]
    odd_cycle = [1 1 0; 1 0 1; 0 1 1]
    # 3-sum of the network matrix of K_6 with the transpose of the network
    # matrix of K_6 plus a vertex of degree 3 (15×13): no 2-separation, and
    # neither a network matrix nor the transpose of one.
    A = let cols = Vector{Int}[]
        for u in 2:6, v in u+1:6
            (u, v) == (2, 6) && continue
            x = zeros(Int, 5); x[u-1] = 1; x[v-1] = -1; push!(cols, x)
        end
        x = zeros(Int, 5); x[1] = -1; push!(cols, x)
        y = copy(x); y[5] = 1; push!(cols, y)
        reduce(hcat, cols)
    end
    B = let cols = Vector{Int}[]
        x = zeros(Int, 6); x[1] = 1; x[3] = -1; push!(cols, x)
        x = zeros(Int, 6); x[1] = 1; x[2] = 1; push!(cols, x)
        for v in 3:6; x = zeros(Int, 6); x[1] = 1; x[2] = 1; x[v] = -1; push!(cols, x); end
        for u in 3:6, v in u+1:6; x = zeros(Int, 6); x[u] = -1; x[v] = 1; push!(cols, x); end
        Matrix{Int}(reduce(hcat, cols)')
    end
    @compile_workload begin
        S3 = three_sum(A, B)
        Bbad = copy(B); Bbad[2:4, 3:5] = odd_cycle
        for M in (K33, F_1, F_2, odd_cycle, one_sum(K33, K33d), two_sum(K33, K33d),
                  two_sum(two_sum(K33, K33d), K33), S3, Matrix{Int}(S3'), pivot(S3, 1),
                  three_sum(A, Bbad))
            is_totally_unimodular(M)
        end
        is_totally_unimodular(Int8.(K33))
        is_totally_unimodular(odd_cycle .!= 0)
        for alg in (:exhaustive, :eulerian, :partition, :naive)
            is_totally_unimodular(two_sum(K33, K33d); algorithm = alg)
            is_totally_unimodular(odd_cycle; algorithm = alg)
        end
        is_totally_unimodular(F_2; algorithm = :exhaustive)
    end
end


end # module TotalUnimodularity
