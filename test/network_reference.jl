# The network matrix test (Schrijver, Theorem 20.1) as first written: it
# recurses on dense copies of the submatrices and takes the first row i whose
# G_i is disconnected. The package now works on row lists and chooses i for
# balance (see _NetWork in src); this version is kept as an independent
# oracle for it, since the two take different routes to the same answer.
module NetworkReference

# Return true if all columns of M have at most 2 nonzeros.
_all_columns_few_nonzeros(M::Matrix{Int}) =
    all(j -> count(!iszero, @view M[:, j]) <= 2, 1:size(M, 2))

# Case 1: test if M is a network matrix when all columns have ≤2 nonzeros.
# Let G be the graph on the rows in which a column with two nonzeros of the
# same sign is an edge between its two rows, and one with opposite signs a
# path of length 2 through a new vertex. M is a network matrix iff G is
# bipartite, i.e. iff the rows can be 2-coloured so that same-sign columns
# join different colours and opposite-sign columns equal ones. That is
# checked with a union-find structure carrying each row's colour relative to
# its root, without building G.
function _is_network_matrix_few_nonzeros(M::Matrix{Int})
    m, n = size(M)
    parent = collect(1:m)
    parity = zeros(Int, m)               # colour relative to parent
    function find(x)
        root = x; p = 0
        @inbounds while parent[root] != root
            p ⊻= parity[root]; root = parent[root]
        end
        @inbounds while parent[x] != root && x != root   # path compression
            nxt = parent[x]; q = parity[x]
            parent[x] = root; parity[x] = p
            p ⊻= q; x = nxt
        end
        root
    end
    @inbounds for j in 1:n
        i = 0; k = 0; cnt = 0
        for r in 1:m
            M[r, j] == 0 && continue
            cnt += 1
            cnt == 1 ? (i = r) : (k = r)
        end
        cnt == 2 || continue
        differ = M[i, j] == M[k, j] ? 1 : 0
        ri = find(i); rk = find(k)
        ci = parent[i] == i ? 0 : parity[i]      # relative to root, after compression
        ck = parent[k] == k ? 0 : parity[k]
        if ri == rk
            ci ⊻ ck == differ || return false
        else
            parent[ri] = rk
            parity[ri] = ci ⊻ ck ⊻ differ
        end
    end
    return true
end

# Find the first row index i for which G_i is disconnected, where G_i is the
# graph on the rows other than i in which two rows are adjacent when they
# share a column that is zero in row i.
# Returns (i, components, orig) or nothing if all G_i are connected. The
# vertices of G_i are numbered 1..m-1 in row order, orig[v] is the row of
# vertex v, and each component is a vector of vertices.
#
# G_i is never built: its components are found by a search that alternates
# between rows and the columns that are zero in row i, on the supports of M.
# Each column is expanded once, so one i costs O(nnz).
function _find_disconnected_gi(M::Matrix{Int})
    m, n = size(M)
    m < 3 && return nothing                  # G_i has at most one vertex
    row_cols = [findall(!iszero, @view M[r, :]) for r in 1:m]
    col_rows = [findall(!iszero, @view M[:, c]) for c in 1:n]
    seen_row = falses(m)
    seen_col = falses(n)
    queue = Vector{Int}(undef, m)

    # Search from row `start`, appending the rows reached to queue[tail+1:end];
    # returns the new tail.
    function component!(i, start, tail)
        head = tail
        seen_row[start] = true
        queue[tail += 1] = start
        @inbounds while head < tail
            r = queue[head += 1]
            for c in row_cols[r]
                (seen_col[c] || M[i, c] != 0) && continue
                seen_col[c] = true
                for r2 in col_rows[c]
                    seen_row[r2] && continue
                    seen_row[r2] = true
                    queue[tail += 1] = r2
                end
            end
        end
        tail
    end

    for i in 1:m
        fill!(seen_row, false)
        fill!(seen_col, false)
        seen_row[i] = true
        tail = component!(i, i == 1 ? 2 : 1, 0)
        tail == m - 1 && continue            # G_i is connected
        vertex(r) = r < i ? r : r - 1
        components = [[vertex(queue[k]) for k in 1:tail]]
        for r in 1:m
            seen_row[r] && continue
            from = tail
            tail = component!(i, r, tail)
            push!(components, [vertex(queue[k]) for k in from+1:tail])
        end
        return (i, components, [r for r in 1:m if r != i])
    end
    return nothing
end

"""
    _compute_w_sets(M, i, components, orig)

Compute the sets W, W_rows and U used in the network matrix recognition
algorithm (Case 2), given that G_i is disconnected.

- W = column indices where row `i` of `M` is nonzero
- W_rows[j] = W ∩ support of row `j` (for j ≠ i)
- U[k] = ∪{W_rows[j] | j ∈ components[k]}

# Arguments
- `M`: The matrix being tested
- `i`: The pivot row index (the row for which G_i is disconnected)
- `components`: Connected components of G_i as vectors of vertex indices
- `orig`: Mapping from vertex index to original row index in M

# Returns
`(W, W_rows, U)`, all as `BitSet`s: W, W_rows[j] for each row j (W_rows[i]
is left empty) and U[k] for each component.

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Chapter 20.
"""
function _compute_w_sets(M::Matrix{Int}, i::Int,
                          components::Vector{Vector{Int}},
                          orig::Vector{Int})
    m, n = size(M)

    # W = support of row i
    W = BitSet(c for c in 1:n if M[i, c] != 0)

    # W_j = W ∩ support of row j, for each j ≠ i
    W_rows = [j == i ? BitSet() : BitSet(c for c in W if M[j, c] != 0) for j in 1:m]

    # U_k = union of W_j for all j in component k
    U = Vector{BitSet}(undef, length(components))
    for (k, component) in enumerate(components)
        U_k = BitSet()
        for v in component
            union!(U_k, W_rows[orig[v]])
        end
        U[k] = U_k
    end

    return W, W_rows, U
end

"""
    _build_h(components, orig, W_rows, U)

Build the graph H on components C_1,...,C_p of G_i, as adjacency lists.

Two components C_k and C_l are adjacent in H iff:
- ∃ i ∈ C_k : U_k ⊄ W_i and U_k ∩ W_i ≠ ∅, and
- ∃ j ∈ C_l : U_l ⊄ W_j and U_l ∩ W_j ≠ ∅

# Arguments
- `components`: Connected components of G_i
- `orig`: Mapping from vertex index to original row index
- `W_rows`: W_rows[j] = W ∩ support(row j)
- `U`: Vector of sets, U[k] = ∪{W_rows[j] | j ∈ components[k]}

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Chapter 20.
"""
function _build_h(components::Vector{Vector{Int}},
                  orig::Vector{Int},
                  W_rows::Vector{BitSet},
                  U::Vector{BitSet})
    p = length(components)
    h = [Int[] for _ in 1:p]

    for k in 1:p, l in k+1:p
        # Check: ∃ i ∈ C_k such that U_l ⊄ W_i and U_l ∩ W_i ≠ ∅
        k_ok = any(components[k]) do v
            j = orig[v]
            !issubset(U[l], W_rows[j]) && !isdisjoint(U[l], W_rows[j])
        end
        k_ok || continue

        # Check: ∃ j ∈ C_l such that U_k ⊄ W_j and U_k ∩ W_j ≠ ∅
        l_ok = any(components[l]) do v
            j = orig[v]
            !issubset(U[k], W_rows[j]) && !isdisjoint(U[k], W_rows[j])
        end
        l_ok || continue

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
    _split_submatrices(M, i, components, orig)

Extract submatrices M_1,...,M_p from `M`, where each M_k consists of:
- Row `i` (the pivot row, i.e. the row for which G_i is disconnected)
- All rows of `M` with index in component `k`

# Arguments
- `M`: The matrix being tested
- `i`: The pivot row index
- `components`: Connected components of G_i as vectors of vertex indices
- `orig`: Mapping from vertex index to original row index in M

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Chapter 20.
"""
function _split_submatrices(M::Matrix{Int}, i::Int,
                             components::Vector{Vector{Int}},
                             orig::Vector{Int}; drop_zero_columns::Bool = false)
    [_component_submatrix(M, i, component, orig; drop_zero_columns) for component in components]
end

# The submatrix M_k of _split_submatrices for one component.
function _component_submatrix(M::Matrix{Int}, i::Int, component::Vector{Int},
                              orig::Vector{Int}; drop_zero_columns::Bool = false)
    rows = [i; [orig[v] for v in component]]
    drop_zero_columns || return M[rows, :]
    cols = [j for j in 1:size(M, 2) if any(r -> M[r, j] != 0, rows)]
    M[rows, cols]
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
M_k is a network matrix (recursively).

# Arguments
- `M::Matrix{Int}`: An integer matrix with entries in {-1, 0, 1}.

# Reference
Schrijver, *Theory of Linear and Integer Programming*, Theorem 20.1.
"""
function _is_network_matrix(M::Matrix{Int})
    # Case 1: all columns have ≤2 nonzeros
    if _all_columns_few_nonzeros(M)
        return _is_network_matrix_few_nonzeros(M)
    end

    # Case 2: some column has ≥3 nonzeros
    result = _find_disconnected_gi(M)

    # All G_i connected → not a network matrix
    result === nothing && return false

    i, components, orig = result
    W, W_rows, U = _compute_w_sets(M, i, components, orig)
    h = _build_h(components, orig, W_rows, U)

    # H must be bipartite
    _is_bipartite(h) || return false

    # Recursively test each submatrix. Columns that are zero on the rows of
    # a submatrix play no part in any step of the test, and dropping them
    # keeps the recursion from carrying the full width of M all the way down.
    # Each submatrix is built only when its turn comes, so that a failure
    # skips copying the rest.
    return all(components) do component
        _is_network_matrix(_component_submatrix(M, i, component, orig;
                                                drop_zero_columns = true))
    end
end

end # module
