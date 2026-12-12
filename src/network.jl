# Network matrix recognition (Schrijver, Theorem 20.1).

# Workspace of the network test. The matrix M is held as the nonzeros of its
# rows only, so the test needs no dense copy and can be run on sparse input
# as it is. It works on blocks of M: a set of rows, with the columns that
# are nonzero on them. The supports of the rows never change; what depends
# on the block — the number of nonzeros of each column on its rows and the
# rows of each column — is rebuilt for each block by _block_columns!, in
# time proportional to the nonzeros of the block. The arrays indexed by row
# or column have the size of M and are shared by all blocks; each block
# resets the entries it used.
struct _NetWork
    row_sup::Vector{Vector{Int}}         # support of each row of M, increasing
    row_val::Vector{Vector{Int8}}        # the entries there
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
# For a matrix with n columns given by the supports of its rows and the
# entries there.
function _NetWork(n::Int, row_sup::Vector{Vector{Int}}, row_val::Vector{Vector{Int8}})
    m = length(row_sup)
    _NetWork(row_sup, row_val, Int[], zeros(Int, n),
             zeros(Int, n), Int[], zeros(Bool, m), zeros(Bool, n), Vector{Int}(undef, m),
             Int[], zeros(Int, m), zeros(Int, m), zeros(Int, n))
end
function _NetWork(M::Matrix{Int})
    m, n = size(M)
    row_sup = [findall(!iszero, @view M[r, :]) for r in 1:m]
    _NetWork(n, row_sup, [Int8[M[r, c] for c in row_sup[r]] for r in 1:m])
end

# The nonzero entry of M in row r and column c.
@inline function _entry(w::_NetWork, r::Int, c::Int)::Int8
    @inbounds w.row_val[r][searchsortedfirst(w.row_sup[r], c)]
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
    parent, parity = w.parent, w.parity
    @inbounds for r in rows
        parent[r] = r; parity[r] = 0
    end
    @inbounds for c in w.cols
        w.cnt[c] == 2 || continue
        i = w.col_rows[w.ptr[c]]; k = w.col_rows[w.ptr[c] + 1]
        differ = _entry(w, i, c) == _entry(w, k, c) ? 1 : 0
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
    row_sup, cnt, ptr, col_rows = w.row_sup, w.cnt, w.ptr, w.col_rows
    seen_row, seen_col, queue, ends = w.seen_row, w.seen_col, w.queue, w.ends
    @inbounds for r in rows
        seen_row[r] = false
    end
    @inbounds for c in w.cols
        seen_col[c] = false
    end
    @inbounds for c in row_sup[i]
        seen_col[c] = true               # columns of row i are never crossed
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

`M` can also be given as a `_NetWork`, which holds the nonzeros of its rows.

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
_is_network_matrix(M::Matrix{Int})::Bool = _is_network_matrix(_NetWork(M))

function _is_network_matrix(w::_NetWork)::Bool
    blocks = [collect(1:length(w.row_sup))]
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
