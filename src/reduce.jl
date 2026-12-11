# Reduction (trivial and duplicate rows and columns) and connected components.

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

"""
    _reduce(M)

Reduce matrix `M` by repeatedly:
1. Checking all entries are in {-1, 0, 1} — returns `nothing` if not
2. Dropping trivial rows and columns (zero or standard basis vectors)
3. Dropping linearly dependent rows and columns (equal or opposite pairs)

Returns the reduced matrix, or `nothing` if entries are outside {-1, 0, 1}.
"""
function _reduce(M::Matrix{Int})::Union{Nothing, Matrix{Int}}
    all(m -> m in (-1, 0, 1), M) || return nothing
    while true
        rows, cols = _peel_trivial(M)
        N = all(rows) && all(cols) ? M : M[rows, cols]
        R = _drop_dependent_vectors(N)
        size(R) == size(N) && return N             # no duplicates: N is reduced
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
# Returns nothing when the graph is connected.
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

    n_comps == 1 && return nothing            # connected

    comp_rows = [Int[] for _ in 1:n_comps]
    comp_cols = [Int[] for _ in 1:n_comps]
    for i in 1:m; push!(comp_rows[row_comp[i]], i); end
    for j in 1:n; col_comp[j] > 0 && push!(comp_cols[col_comp[j]], j); end
    [(comp_rows[k], comp_cols[k]) for k in 1:n_comps]
end
