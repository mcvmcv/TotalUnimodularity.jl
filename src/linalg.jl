# Exact rank and determinant of small integer matrices, and the rank bounds
# used by the exhaustive bipartition search.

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
