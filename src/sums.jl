# The public constructions: 1-, 2- and 3-sums and the pivot.

# Check that a matrix has r + c ≥ 4. Returns (r, c) if valid.
function _check_size(A::Matrix{Int})
    r, c = size(A)
    r + c < 4 && throw(ArgumentError("The number of rows plus columns of each matrix must be at least four."))
    return r, c
end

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
