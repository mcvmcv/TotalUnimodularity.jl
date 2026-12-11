# The special matrices F_1 and F_2 of Seymour's theorem, and their recognition.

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
