# Quick non-TU detectors run before the 3-separation search.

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
_tu_short_cycles(M::Matrix{Int}; budget::Int = typemax(Int))::Bool =
    _short_cycle_violation(M; budget) === nothing

# The search behind `_tu_short_cycles`: the rows and columns of a 2×2 or 3×3
# submatrix with determinant ±2, or `nothing` if there is none or the budget
# ran out first.
function _short_cycle_violation(M::Matrix{Int}; budget::Int = typemax(Int)
                                )::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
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
            mod(M[r1, c1] + M[r2, c1] + M[r2, c2] + M[r1, c2], 4) == 2 &&
                return ([r1, r2], [c1, c2])
        end
        work < 0 && return nothing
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
                    mod(s, 4) == 2 && return (sort!([r1, r2, r3]), sort!([c1, c2, c3]))
                end
            end
            work < 0 && return nothing
        end
    end
    nothing
end

# A small deterministic generator (xorshift64) for the pivot probe, so that
# the package needs no Random and gives the same answer in the same time on
# every run.
@inline function _xorshift(s::UInt64)::UInt64
    s ⊻= s >> 12; s ⊻= s << 25; s ⊻= s >> 27
    s
end
@inline _draw(s::UInt64, n::Int)::Int = Int(((s * 0x2545f4914f6cdd1d) >> 33) % UInt64(n)) + 1

# Pivot M in place on its nonzero entry (i, j): with M = [ε c; b D] in that
# position the result is [ε εc; -εb D - εbc], Schrijver's pivot with column
# j negated, which changes no subdeterminant's absolute value. Returns
# `false`, leaving M half-updated, as soon as an entry outside {-1, 0, 1}
# appears. `R` and `C` are buffers.
function _pivot_in_place!(M::Matrix{Int}, i::Int, j::Int, R::Vector{Int}, C::Vector{Int})::Bool
    m, n = size(M)
    p = M[i, j]
    empty!(R); empty!(C)
    @inbounds for r in 1:m; (r != i && M[r, j] != 0) && push!(R, r); end
    @inbounds for c in 1:n; (c != j && M[i, c] != 0) && push!(C, c); end
    @inbounds for c in C
        t = p * M[i, c]
        for r in R
            x = M[r, c] - M[r, j] * t
            M[r, c] = x
            -1 <= x <= 1 || return false
        end
    end
    @inbounds for c in C; M[i, c] *= p; end
    @inbounds for r in R; M[r, j] *= -p; end
    true
end

"""
    _pivot_probe(M, K, seed)

Look for a proof that `M` (entries in {-1, 0, 1}) is not TU by pivoting:
`false` if one is found within `K` pivots, `true` otherwise, which says
nothing.

Pivoting keeps a TU matrix TU, so an entry outside {-1, 0, 1} in any matrix
reached by pivots proves that `M` is not TU. Conversely a matrix that is not
TU has a square submatrix with determinant ±2; pivots inside it shrink it,
and the last one turns a 2×2 submatrix with determinant ±2 into an entry
±2. The pivots here are a random walk, each on a nonzero entry of a row
drawn at random. Nothing guarantees that the walk meets a violation, but on
non-TU blocks with no 3-separation, where the separation search has to try
every pair of fixed entries, it typically does within a few hundred pivots,
each costing about as much as one row operation.

`seed` selects the walk; the result is the same on every run.
"""
function _pivot_probe(M::Matrix{Int}, K::Int, seed::Int)::Bool
    m, n = size(M)
    (m < 2 || n < 2) && return true
    P = copy(M)
    R = Int[]; C = Int[]
    s = _xorshift(0x9e3779b97f4a7c15 ⊻ (UInt64(seed) * 0xbf58476d1ce4e5b9))
    @inbounds for _ in 1:K
        s = _xorshift(s)
        i = _draw(s, m)
        s = _xorshift(s)
        j0 = _draw(s, n)
        j = 0
        for k in 0:n-1                       # first nonzero of row i from column j0 on
            c = j0 + k
            c > n && (c -= n)
            P[i, c] != 0 && (j = c; break)
        end
        j == 0 && continue
        _pivot_in_place!(P, i, j, R, C) || return false
    end
    true
end
