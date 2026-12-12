# A certificate for "not totally unimodular": a square submatrix whose
# determinant is not -1, 0 or 1.

"""
    find_violation(M)

A square submatrix of `M` that shows `M` is not totally unimodular, as
`(rows, cols)`: `M[rows, cols]` has a determinant other than -1, 0 and 1.
Returns `nothing` if `M` is totally unimodular.

The result can be checked without trusting this package, with one
determinant. An entry of `M` other than -1, 0 or 1 is returned as a 1×1
submatrix. Otherwise the submatrix returned is a smallest one in the sense
that removing any of its rows or columns leaves a totally unimodular
matrix; its determinant is then 2 or -2.

`M` can be any `AbstractMatrix` of real numbers, as for
[`is_totally_unimodular`](@ref).

A violation with two or three rows, or one that is a cycle with the wrong
signs, is found directly. Otherwise rows and columns are removed for as long
as what is left is still not totally unimodular, which costs a few hundred
calls of `is_totally_unimodular` on matrices that shrink as it goes.

# Example
```jldoctest
julia> M = [1 1 0 1; 1 0 1 0; 0 1 1 0];

julia> find_violation(M)
([1, 2, 3], [1, 2, 3])

julia> M[[1, 2, 3], [1, 2, 3]]
3×3 Matrix{Int64}:
 1  1  0
 1  0  1
 0  1  1

julia> find_violation([1 0 1 0; 0 1 1 0; 0 0 1 1]) === nothing
true
```
"""
function find_violation(M::AbstractMatrix{<:Real})::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
    isempty(M) && return nothing
    k = findfirst(x -> !(x == -1 || x == 0 || x == 1), M)
    k === nothing || return ([k[1]], [k[2]])
    _find_violation(M)
end

# find_violation for a matrix whose entries are all -1, 0 or 1. `M` is only
# indexed with vectors of rows and columns and passed to
# `is_totally_unimodular`, so that a sparse matrix stays sparse until what
# is left of it is small.
function _find_violation(M::AbstractMatrix{<:Real})::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
    m, n = size(M)
    dense = m * n <= _DIRECT_MAX
    if dense
        v = _direct_violation(Matrix{Int}(M))
        v === nothing || return v
    end
    is_totally_unimodular(M) && return nothing

    # Remove rows and columns while what is left is not TU (delta debugging:
    # large chunks first, then smaller ones, then single rows and columns).
    elems = collect(1:m+n)                   # rows as i, columns as m + j
    sides(e) = ([x for x in e if x <= m], [x - m for x in e if x > m])
    parts = 2
    last_direct = dense ? length(elems) : typemax(Int)
    while length(elems) >= 2
        L = length(elems)
        parts = min(parts, L)
        removed = false
        for k in 1:parts
            lo = (k - 1) * L ÷ parts + 1
            hi = k * L ÷ parts
            cand = [elems[1:lo-1]; elems[hi+1:end]]
            rows, cols = sides(cand)
            (isempty(rows) || isempty(cols)) && continue
            is_totally_unimodular(M[rows, cols]) && continue
            elems = cand
            parts = max(parts - 1, 2)
            removed = true
            break
        end
        if removed
            # Once much smaller than at the last attempt, look again for a
            # violation that can be read off directly.
            rows, cols = sides(elems)
            if length(rows) * length(cols) <= _DIRECT_MAX && 4 * length(elems) <= 3 * last_direct
                last_direct = length(elems)
                v = _direct_violation(Matrix{Int}(M[rows, cols]))
                v === nothing || return (rows[v[1]], cols[v[2]])
            end
            continue
        end
        parts == L && break                  # no single row or column can go
        parts = min(2 * parts, L)
    end

    # What is left is not TU and every proper submatrix of it is, so it is
    # itself the violating square submatrix. Checked, not assumed.
    rows, cols = sides(elems)
    length(rows) == length(cols) && abs(_det_int!(Matrix{Int}(M[rows, cols]))) > 1 ||
        error("find_violation: the reduced $(length(rows))×$(length(cols)) matrix is not a " *
              "violating submatrix. Please report this matrix.")
    (rows, cols)
end

# Up to this many entries a matrix is copied to a dense one for the direct
# searches below.
const _DIRECT_MAX = 4_000_000

# A violation that can be read off without a TU test: a 2×2 or 3×3
# submatrix, or a cycle whose signs are wrong (Camion's test). Both return
# submatrices with determinant ±2.
function _direct_violation(M::Matrix{Int})::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
    m, n = size(M)
    v = _short_cycle_violation(M; budget = 4 * m * n * (m + n))
    v === nothing || return v
    _camion_violation(M)
end
