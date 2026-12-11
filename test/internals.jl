using Random

import TotalUnimodularity: _tu_partition, _gf2_rank_capped, _find_two_separation,
                            _find_three_separation,
                            _rank_int, _bipartite_components,
                            _is_trivial_vector,
                            _is_special_matrix, _drop_trivial_vectors,
                            _drop_dependent_rows, _drop_dependent_cols,
                            _drop_dependent_vectors, _reduce,
                            _all_columns_few_nonzeros,
                            _is_network_matrix_few_nonzeros,
                            _find_disconnected_gi,
                            _compute_w_sets, _build_h, _is_bipartite, _is_network_matrix,
                            _split_submatrices, _decompose, _extract_rank1,
                            _find_epsilon, _det_int!, _camion_violation

# Known network matrix with ≥3 nonzeros per column
const network_matrix = [1 0 1; -1 1 0; 0 -1 -1]
const M3 = [1  1  1  1  1  1  0  0  0  0  0  0  0  0  0  0  0  0  0  0
           -1  0  0  0  0  0  1  1  1  1  1  0  0  0  0  0  0  0  0  0
            0  1  1  1  1  1  1  1  1  1  1  1  1  1  1  0  0  0  0  0
            0  0  1  0  0  0  0  1  0  0  0  1  0  0  0 -1 -1 -1  0  0
            0  0  0  1  1  1  0  0  1  1  1  0  1  1  1  1  1  1  1  1
            0  0  0  0  1  0  0  0  0  1  0  0  0  1  0  0  1  0  1  0
            0  0  0  0  0  1  0  0  0  0  1  0  0  0  1  0  0  1  0  1]
const non_network_tu = [1 1 0 0 1; 0 0 1 1 1; 1 0 1 0 1; 0 1 0 1 1]


@testset "Internals" begin

    @testset "_is_trivial_vector" begin
        @test _is_trivial_vector([0, 0, 0])
        @test _is_trivial_vector([1, 0, 0])
        @test !_is_trivial_vector([1, 1, 0])
        @test _is_trivial_vector([0, -1, 0])        
    end

    @testset "_is_special_matrix" begin
        # Recognise F_1 and F_2
        @test _is_special_matrix(F_1)
        @test _is_special_matrix(F_2)

        # Row/column permutations
        @test _is_special_matrix(F_1[[2,1,3,4,5], :])
        @test _is_special_matrix(F_1[:, [2,1,3,4,5]])
        @test _is_special_matrix(F_2[[2,1,3,4,5], :])
        @test _is_special_matrix(F_2[:, [2,1,3,4,5]])

        # ±1 row/column scalings
        @test _is_special_matrix([-F_1[1:1,:]; F_1[2:end,:]])
        @test _is_special_matrix([-F_2[1:1,:]; F_2[2:end,:]])

        # Non-special matrices
        @test !_is_special_matrix(Matrix{Int}(I, 5, 5))
        @test !_is_special_matrix(Matrix{Int}(I, 3, 3))
        @test !_is_special_matrix(F_1[1:4, 1:4])

    end

    @testset "_is_special_matrix random" begin
        rng = MersenneTwister(42)
        n = 5
        for _ in 1:100
            for target in (F_1, F_2)
                row_perm = randperm(rng, n)
                col_perm = randperm(rng, n)
                row_signs = rand(rng, (-1, 1), n)
                col_signs = rand(rng, (-1, 1), n)
                M = Diagonal(row_signs) * target[row_perm, col_perm] * Diagonal(col_signs)
                @test _is_special_matrix(M)
            end
        end
    end

    @testset "_is_special_matrix rejects non-special" begin
        rng = MersenneTwister(42)
        n = 5
        rejections = 0
        for _ in 1:1000
            M = rand(rng, (-1, 0, 1), n, n)
            # If not TU, definitely not F_1 or F_2
            if !is_totally_unimodular(M; algorithm = :naive)
                @test !_is_special_matrix(M)
                rejections += 1
            end
        end
        # Make sure we actually tested some cases
        @test rejections > 100
    end

    @testset "_drop_dependent_rows" begin
        M = [1 0 1; 1 0 1; 0 1 0]
        @test _drop_dependent_rows(M) == [1 0 1; 0 1 0]
        M = [1 0 1; -1 0 -1; 0 1 0]
        @test _drop_dependent_rows(M) == [1 0 1; 0 1 0]
        @test _drop_dependent_rows(F_1) == F_1
        @test _drop_dependent_rows(F_2) == F_2
        # the first row of each class is the one kept, zero rows included
        M = [0 0; 1 -1; 0 0; -1 1; 1 1; 1 -1]
        @test _drop_dependent_rows(M) == [0 0; 1 -1; 1 1]
        @test _drop_dependent_cols(Matrix{Int}(M')) == [0 0; 1 -1; 1 1]'
    end

    @testset "_drop_dependent_cols" begin
        M = [1 1 0; 0 0 1; 1 1 0]
        @test _drop_dependent_cols(M) == [1 0; 0 1; 1 0]
        M = [1 -1 0; 0 0 1; 1 -1 0]
        @test _drop_dependent_cols(M) == [1 0; 0 1; 1 0]
        @test _drop_dependent_cols(F_1) == F_1
        @test _drop_dependent_cols(F_2) == F_2
    end

    @testset "_reduce" begin
        # Valid {-1,0,1} matrix reduces correctly
        ok, N = _reduce(F_1)
        @test ok
        @test N == F_1  # F_1 is already fully reduced

        # Matrix with entry outside {-1,0,1} returns false
        ok, _ = _reduce([2 0; 0 1])
        @test !ok

        # Matrix with trivial rows gets reduced
        ok, N = _reduce([1 0 1; 1 0 0; 0 1 1])  # second row is standard basis
        @test ok
        @test !any(i -> count(!iszero, N[i,:]) <= 1, 1:size(N,1))

        # Matrix with dependent rows gets reduced
        ok, N = _reduce([1 0 1; 1 0 1; 0 1 1])
        @test ok
        @test size(N, 1) < 3

        # A chain peels from its ends all the way down.
        bidiag = [(j == i || j == i + 1) ? 1 : 0 for i in 1:40, j in 1:40]
        ok, N = _reduce(bidiag)
        @test ok && isempty(N)

        # The result is reduced, and is what removing trivial and duplicate
        # rows and columns one round at a time arrives at.
        function reduce_by_rounds(M)
            while true
                N = _drop_trivial_vectors(_drop_trivial_vectors(M, 1), 2)
                N = _drop_dependent_cols(_drop_dependent_rows(N))
                size(N) == size(M) && return M
                M = N
            end
        end
        rng = MersenneTwister(15)
        for _ in 1:500
            p = 0.1 + 0.5rand(rng)
            M = [rand(rng) < p ? rand(rng, (-1, 1)) : 0
                 for _ in 1:rand(rng, 1:9), _ in 1:rand(rng, 1:9)]
            ok, N = _reduce(M)
            @test ok
            @test size(N) == size(reduce_by_rounds(M))
            @test all(r -> count(!iszero, r) >= 2, eachrow(N))
            @test all(c -> count(!iszero, c) >= 2, eachcol(N))
            @test _drop_dependent_cols(_drop_dependent_rows(N)) === N
            @test is_totally_unimodular(N; algorithm = :naive) ==
                  is_totally_unimodular(M; algorithm = :naive)
        end
    end

    @testset "_all_columns_few_nonzeros" begin
        @test _all_columns_few_nonzeros([1 0; 0 1; 1 0])
        @test !_all_columns_few_nonzeros(F_1)
        @test !_all_columns_few_nonzeros(F_2)
        @test _all_columns_few_nonzeros(network_matrix)
        @test _all_columns_few_nonzeros([1 1 0 0; -1 0 1 0; 0 -1 0 1; 0 0 -1 -1])
    end

    @testset "_is_network_matrix_few_nonzeros" begin
        # Network matrices
        @test _is_network_matrix_few_nonzeros(network_matrix)
        @test _is_network_matrix_few_nonzeros([1 1 0 0; -1 0 1 0; 0 -1 0 1; 0 0 -1 -1])
        # Identity matrix — each column has one nonzero, trivially network
        @test _is_network_matrix_few_nonzeros(Matrix{Int}(I, 3, 3))
        # Non-network: rows 1 and 2 must get different colours (same-sign
        # column) and equal ones (opposite-sign column); det = -2.
        @test !_is_network_matrix_few_nonzeros([1 1; 1 -1])
        # Odd cycle of same-sign columns
        @test !_is_network_matrix_few_nonzeros([1 1 0; 1 0 1; 0 1 1])
    end

    @testset "_find_disconnected_gi" begin
        # F_1: all G_i connected → not a network matrix
        @test _find_disconnected_gi(F_1) === nothing

        # Row 1 is [1,1,0,0]. The columns that are zero in row 1 are column 3
        # (rows 2 and 4) and column 4 (rows 3 and 5), so G_1 has the
        # components {2,4} and {3,5}.
        M = [1 1 0 0; 1 0 1 0; 1 0 0 1; 0 1 1 0; 0 1 0 1]
        i, components, orig = _find_disconnected_gi(M)
        @test i == 1
        @test orig == [2, 3, 4, 5]
        @test sort([sort(orig[c]) for c in components]) == [[2, 4], [3, 5]]

        # F_2: G_1 disconnected with 4 singleton components
        result = _find_disconnected_gi(F_2)
        @test result !== nothing
        i, components, orig = result
        @test i == 1
        @test length(components) == 4

        result = _find_disconnected_gi(M3)
        @test result !== nothing
        i, components, orig = result
        @test i == 3
        @test length(components) == 2
    end

    @testset "_compute_w_sets" begin
        # Use F_2 where G_1 is disconnected
        result = _find_disconnected_gi(F_2)
        i, components, orig = result

        W, W_rows, U = _compute_w_sets(F_2, i, components, orig)

        # W = support of row 1 of F_2 = [1,1,1,1,1] → all columns
        @test W == Set(1:5)

        # Each W_j should be W ∩ support of row j
        # Row 2 of F_2 = [1,1,1,0,0] → support = {1,2,3} → W_2 = {1,2,3}
        @test W_rows[2] == Set([1,2,3])
        # Row 3 of F_2 = [1,0,1,1,0] → support = {1,3,4} → W_3 = {1,3,4}
        @test W_rows[3] == Set([1,3,4])

        # U_k = W_j for singleton components
        # Component 1 = [1] → orig[1] = 2 → U[1] = W_rows[2] = {1,2,3}
        @test U[1] == Set([1,2,3])
    end    

    @testset "_build_h" begin
        result = _find_disconnected_gi(F_2)
        i, components, orig = result
        W, W_rows, U = _compute_w_sets(F_2, i, components, orig)
        h = _build_h(components, orig, W_rows, U)

        # H should be bipartite for F_2 to pass the network matrix test
        # (F_2 IS a network matrix so H must be bipartite)
        @test !_is_bipartite(h)
        @test length(h) == 4  # 4 components
        @test sum(length, h) == 2 * 6  # 6 edges

        # H for M3 should be bipartite (M3 is a network matrix)
        result = _find_disconnected_gi(M3)
        i, components, orig = result
        W, W_rows, U = _compute_w_sets(M3, i, components, orig)
        h = _build_h(components, orig, W_rows, U)
        @test _is_bipartite(h)
    end

    @testset "_split_submatrices" begin
        result = _find_disconnected_gi(F_2)
        i, components, orig = result
        submatrices = _split_submatrices(F_2, i, components, orig)

        # Should have one submatrix per component
        @test length(submatrices) == length(components)

        # Each submatrix should contain row i plus one row per component member
        for (k, component) in enumerate(components)
            @test size(submatrices[k], 1) == 1 + length(component)
        end

        # First row of each submatrix should be row i of F_2
        for Mk in submatrices
            @test Mk[1, :] == F_2[i, :]
        end

        # Test with M3
        result = _find_disconnected_gi(M3)
        i, components, orig = result
        submatrices = _split_submatrices(M3, i, components, orig)
        @test length(submatrices) == length(components)
        for (k, component) in enumerate(components)
            @test size(submatrices[k], 1) == 1 + length(component)
        end
        for Mk in submatrices
            @test Mk[1, :] == M3[i, :]
        end
        # dropping zero columns keeps the rows and every nonzero
        for (Mk, Dk) in zip(submatrices, _split_submatrices(M3, i, components, orig;
                                                              drop_zero_columns = true))
            @test size(Dk, 1) == size(Mk, 1)
            @test all(j -> any(!iszero, Dk[:, j]), 1:size(Dk, 2))
            @test Dk == Mk[:, [any(!iszero, Mk[:, j]) for j in 1:size(Mk, 2)]]
        end
    end    

    @testset "_is_network_matrix" begin
        # Known network matrices
        @test _is_network_matrix(network_matrix)
        @test _is_network_matrix(M3)
        @test _is_network_matrix(Matrix{Int}(network_matrix'))

        # F_1 and F_2 are not network matrices
        @test !_is_network_matrix(F_1)
        @test !_is_network_matrix(F_2)

        # Transpose of a network matrix may or may not be a network matrix
        @test !_is_network_matrix(non_network_tu)

        # 1-sum of network matrices is a network matrix
        @test _is_network_matrix(one_sum(network_matrix, M3))

        # 1-sum involving F_1 or F_2 is not a network matrix
        @test !_is_network_matrix(one_sum(F_1, network_matrix))
        @test !_is_network_matrix(one_sum(F_2, network_matrix))
        @test !_is_network_matrix(one_sum(F_1, M3))
        @test !_is_network_matrix(one_sum(F_2, M3))
    end

    @testset "_decompose" begin
        # F_1 cannot be decomposed
        found, _ = _decompose(F_1)
        @test !found

        # F_2 cannot be decomposed
        found, _ = _decompose(F_2)
        @test !found

        # 1-sum can always be decomposed
        M_test = one_sum(network_matrix, Matrix{Int}(I, 2, 2))
        found, (A, B, C, D) = _decompose(M_test)
        @test found
        @test rank(B) + rank(C) <= 2
        @test size(A, 1) + size(A, 2) >= 4
        @test size(D, 1) + size(D, 2) >= 4
        @test size([A B; C D]) == size(M_test)

        # 2-sum can always be decomposed
        A2 = [1 0 1 1; -1 1 0 1; 0 -1 -1 1]
        B2 = [1 1 0; 1 0 1; 1 -1 1]
        M2 = two_sum(A2, B2)
        found, (DA, DB, DC, DD) = _decompose(M2)
        @test found
        @test rank(DB) + rank(DC) <= 2
        @test size(DA, 1) + size(DA, 2) >= 4
        @test size(DD, 1) + size(DD, 2) >= 4
        # The blocks come back with rows and columns permuted, so only the
        # multiset of entries can be compared with M2.
        @test sort(vec([DA DB; DC DD])) == sort(vec(M2))
    end

    @testset "_extract_rank1" begin
        # B = f⊗g where f is {0,±1} and g is {0,+1}
        B = [1 0 1; -1 0 -1; 0 0 0]
        f, g = _extract_rank1(B)
        @test all(x -> x in (-1, 0, 1), f)
        @test all(x -> x in (0, 1), g)
        @test f * g == B

        # All nonzero columns equal f directly
        B2 = [-1 0 -1; 1 0 1; 0 0 0]
        f2, g2 = _extract_rank1(B2)
        @test all(x -> x in (-1, 0, 1), f2)
        @test all(x -> x in (0, 1), g2)
        @test f2 * g2 == B2

        # Mixed-sign columns: B = f⊗g with g containing -1 entries
        B3 = [1, 0, 1] * [1 -1 0 1]
        f3, g3 = _extract_rank1(B3)
        @test f3 * g3 == B3
        @test g3 == [1 -1 0 1]

        # Random rank-1 products round-trip exactly
        rng = MersenneTwister(99)
        for _ in 1:200
            f = rand(rng, (-1, 0, 1), rand(rng, 2:5))
            g = rand(rng, (-1, 0, 1), rand(rng, 2:5))
            (any(!iszero, f) && any(!iszero, g)) || continue
            B = f * g'
            fx, gx = _extract_rank1(B)
            @test fx * gx == B
        end
    end

    @testset "_tu_partition" begin
        # Regression: these TU matrices were falsely rejected by an interleaved
        # subset/sign search (subsets must each choose their own signing —
        # the ∀R and ∃signs phases cannot share one in/out/± tree).
        M1 = [0 1 0 0 0 1 0; -1 0 0 0 0 0 0; -1 0 -1 0 -1 1 1; 0 1 0 -1 0 0 0;
              0 1 0 0 0 0 -1; 0 0 -1 0 0 0 0; 0 1 0 0 0 1 0]
        M2 = [0 0 0 0 -1 0 0; 1 -1 0 0 1 0 0; -1 0 0 0 0 1 0; 0 0 -1 1 0 0 0;
              1 0 1 0 0 0 0; 0 0 0 1 -1 0 0; 0 1 0 0 0 0 0; -1 0 0 -1 0 0 1;
              0 -1 -1 0 1 0 0]
        @test _tu_partition(M1)
        @test _tu_partition(M2)
        @test _tu_partition(F_1)
        @test !_tu_partition([1 1 0; 1 0 1; 0 1 1])

        # Density-biased random fuzz vs the naive oracle (uniform draws are a
        # weak distribution here — the interleaving bug survived 20k of them).
        rng = MersenneTwister(4242)
        for _ in 1:500
            r, c = rand(rng, 5:8), rand(rng, 5:8)
            p = 0.2 + 0.7 * rand(rng)
            M = [rand(rng) < p ? rand(rng, (-1, 1)) : 0 for i in 1:r, j in 1:c]
            @test _tu_partition(M) == is_totally_unimodular(M; algorithm = :naive)
        end
    end

    @testset "_gf2_rank_capped" begin
        # Reference GF(2) rank: reduce each word against the basis to a
        # fixpoint, count independent insertions.
        function gf2_rank(words::Vector{UInt16})
            basis = UInt16[]
            for w in words
                changed = true
                while changed
                    changed = false
                    for b in basis
                        if xor(w, b) < w
                            w ⊻= b
                            changed = true
                        end
                    end
                end
                w != 0 && push!(basis, w)
            end
            length(basis)
        end
        rng = MersenneTwister(17)
        for _ in 1:1000
            m, n = rand(rng, 1:12), rand(rng, 1:12)
            M = rand(rng, (-1, 0, 1), m, n)
            srow = [UInt16(sum(UInt16(1) << (j-1) for j in 1:n if M[i,j] != 0; init=UInt16(0))) for i in 1:m]
            rows = UInt16((1 << m) - 1)
            cols = UInt16((1 << n) - 1)
            ref = gf2_rank(srow)
            for cap in 1:3
                @test _gf2_rank_capped(srow, rows, cols, cap) == min(ref, cap)
            end
            # soundness: GF(2) rank is a lower bound for the rational rank
            @test min(ref, 3) <= TotalUnimodularity._rank_int(M)
        end
    end

    @testset "_det_int!" begin
        rng = MersenneTwister(7)
        for _ in 1:500
            n = rand(rng, 1:6)
            M = rand(rng, (-1, 0, 1), n, n)
            @test _det_int!(copy(M)) == round(Int, det(Rational{BigInt}.(M)))
        end
        @test _det_int!(zeros(Int, 0, 0)) == 1
    end

    @testset "_find_two_separation" begin
        # Brute force: is there any split of rows ∪ columns into two sides of
        # at least two elements each with rank(B) + rank(C) ≤ 1?
        function has_two_separation(M)
            m, n = size(M)
            for mask in 1:(1 << (m + n)) - 2
                2 <= count_ones(mask) <= m + n - 2 || continue
                R1 = [i for i in 1:m if (mask >> (i - 1)) & 1 == 1]
                C1 = [j for j in 1:n if (mask >> (m + j - 1)) & 1 == 1]
                R2 = setdiff(1:m, R1)
                C2 = setdiff(1:n, C1)
                _rank_int(M[R1, C2]) + _rank_int(M[R2, C1]) <= 1 && return true
            end
            false
        end

        rng = MersenneTwister(31)
        n_found = 0
        n_none = 0
        for trial in 1:1500
            M = if isodd(trial)     # 2-sums of small random blocks: usually separable
                two_sum(rand(rng, (-1, 0, 1), rand(rng, 2:3), rand(rng, 2:4)),
                        rand(rng, (-1, 0, 1), rand(rng, 2:4), rand(rng, 2:3)))
            else                    # dense random: usually not
                p = 0.4 + 0.5rand(rng)
                [rand(rng) < p ? rand(rng, (-1, 1)) : 0
                 for _ in 1:rand(rng, 3:6), _ in 1:rand(rng, 3:6)]
            end
            # The search is specified for reduced, connected matrices.
            _, M = _reduce(M)
            (size(M, 1) < 2 || size(M, 2) < 2) && continue
            _bipartite_components(M) === nothing || continue

            sep = _find_two_separation(M)
            if sep === nothing
                n_none += 1
                @test !has_two_separation(M)
            else
                n_found += 1
                R1, C1 = sep
                R2 = setdiff(1:size(M, 1), R1)
                C2 = setdiff(1:size(M, 2), C1)
                @test all(iszero, M[R2, C1])
                @test _rank_int(M[R1, C2]) == 1
                @test length(R1) + length(C1) >= 2
                @test length(R2) + length(C2) >= 2
            end
        end
        # Both outcomes must be well represented.
        @test n_found > 50
        @test n_none > 50

        @test _find_two_separation(F_1) === nothing
        @test _find_two_separation(F_2) === nothing
        @test _find_two_separation(two_sum(F_1, F_2)) !== nothing
        @test _find_two_separation(zeros(Int, 1, 1)) === nothing
        @test _find_two_separation(zeros(Int, 2, 3)) === nothing

        # A long chain can be cut near the middle; the split should not just
        # peel one block off the end.
        long = F_1
        for i in 1:30
            long = two_sum(long, isodd(i) ? F_2 : F_1)
        end
        R1, C1 = _find_two_separation(long)
        @test sum(size(long)) ÷ 4 <= length(R1) + length(C1) <= 3 * sum(size(long)) ÷ 4
    end

    @testset "_find_three_separation" begin
        # Brute force: is there any split of rows ∪ columns into two sides of
        # at least four elements each with rank(B) + rank(C) ≤ 2?
        function has_three_separation(M)
            m, n = size(M)
            for mask in 1:(1 << (m + n)) - 2
                4 <= count_ones(mask) <= m + n - 4 || continue
                R1 = [i for i in 1:m if (mask >> (i - 1)) & 1 == 1]
                C1 = [j for j in 1:n if (mask >> (m + j - 1)) & 1 == 1]
                R2 = setdiff(1:m, R1)
                C2 = setdiff(1:n, C1)
                _rank_int(M[R1, C2]) + _rank_int(M[R2, C1]) <= 2 && return true
            end
            false
        end

        rng = MersenneTwister(77)
        scramble(M) = M[randperm(rng, size(M, 1)), randperm(rng, size(M, 2))] .*
                      rand(rng, (-1, 1), size(M, 1)) .* rand(rng, (-1, 1), 1, size(M, 2))
        block(r, c) = rand(rng, (-1, -1, 0, 1, 1), r, c)
        n_found = 0
        n_none = 0
        for trial in 1:3000
            a, b, c, d = rand(rng, 2:3, 4)
            kind = trial % 3
            M = if kind == 0        # dense random: usually no 3-separation
                p = 0.3 + 0.6rand(rng)
                [rand(rng) < p ? rand(rng, (-1, 1)) : 0
                 for _ in 1:rand(rng, 3:6), _ in 1:rand(rng, 3:6)]
            elseif kind == 1        # planted rank(B) = rank(C) = 1
                scramble([block(a, b)  rand(rng, -1:1, a) * rand(rng, -1:1, d)'
                          rand(rng, -1:1, c) * rand(rng, -1:1, b)'  block(c, d)])
            else                    # planted rank(B) = 2, C = 0, or its transpose
                B = sign.(rand(rng, -1:1, a, 2) * rand(rng, -1:1, 2, d))
                X = scramble([block(a, b) B; zeros(Int, c, b) block(c, d)])
                isodd(trial) ? X : Matrix{Int}(X')
            end
            # The search is specified for reduced, connected matrices with no
            # 2-separation.
            _, M = _reduce(M)
            (size(M, 1) < 2 || size(M, 2) < 2) && continue
            _bipartite_components(M) === nothing || continue
            _find_two_separation(M) === nothing || continue

            sep = _find_three_separation(M)
            if sep === nothing
                n_none += 1
                @test !has_three_separation(M)
            else
                n_found += 1
                R1, C1 = sep
                R2 = setdiff(1:size(M, 1), R1)
                C2 = setdiff(1:size(M, 2), C1)
                @test _rank_int(M[R1, C2]) + _rank_int(M[R2, C1]) == 2
                @test length(R1) + length(C1) >= 4
                @test length(R2) + length(C2) >= 4
            end
        end
        # Both outcomes must be well represented.
        @test n_found > 200
        @test n_none > 200

        @test _find_three_separation(F_1) === nothing
        @test _find_three_separation(F_2) === nothing
        @test _find_three_separation(zeros(Int, 1, 1)) === nothing
    end

    @testset "_find_epsilon" begin
        A = [1 0; 0 1]
        ok, ε = _find_epsilon(A, [1], [1])
        @test ok && ε == 1

        ok, ε = _find_epsilon(A, [2], [2])
        @test ok && ε == 1

        A2 = [1 0; 0 -1]
        ok, ε = _find_epsilon(A2, [2], [2])
        @test ok && ε == -1

        # A4 = A[R, K] is zero: ε comes from the shortest R–K path, here
        # r1 c1 r2 c2, with δ the sum of its three entries.
        ok, ε = _find_epsilon([1 0; 1 1], [1], [2])     # δ = 3
        @test ok && ε == -1
        ok, ε = _find_epsilon([1 0; -1 1], [1], [2])    # δ = 1
        @test ok && ε == 1
        # A longer path r1 c1 r2 c2 r3 c3: δ = 1 + 1 + 1 - 1 + 1 = 3
        ok, ε = _find_epsilon([1 0 0; 1 1 0; 0 -1 1], [1], [3])
        @test ok && ε == -1

        # No path case
        A3 = [1 0; 0 1]
        ok, _ = _find_epsilon(A3, [1], [2])
        @test !ok

        # Against the search as first written, which scanned the whole
        # matrix for the neighbours of each node. Both take neighbours in
        # index order, so they find the same path.
        function epsilon_reference(A, R, K)
            m, n = size(A)
            nz = findfirst(!iszero, A[R, K])
            nz === nothing || return (true, A[R, K][nz])
            targets = Set(m .+ K)
            visited = Dict{Int, Any}(r => nothing for r in R)
            queue = copy(R)
            found = nothing
            while !isempty(queue) && found === nothing
                v = popfirst!(queue)
                for i in 1:m, j in 1:n
                    A[i, j] == 0 && continue
                    next = v == i ? m + j : (v == m + j ? i : nothing)
                    (next === nothing || haskey(visited, next)) && continue
                    visited[next] = (v, A[i, j])
                    if next in targets
                        found = next
                        break
                    end
                    push!(queue, next)
                end
            end
            found === nothing && return (false, 0)
            delta = 0
            v = found
            while visited[v] !== nothing
                v, w = visited[v][1], visited[v][2]
                delta += w
            end
            (true, mod(delta, 4) == 1 ? 1 : -1)
        end
        rng = MersenneTwister(17)
        checked = 0
        for _ in 1:1000
            p = 0.15 + 0.4rand(rng)
            A = [rand(rng) < p ? rand(rng, (-1, 1)) : 0
                 for _ in 1:rand(rng, 2:8), _ in 1:rand(rng, 2:8)]
            R = sort!(unique(rand(rng, 1:size(A, 1), rand(rng, 1:3))))
            K = sort!(unique(rand(rng, 1:size(A, 2), rand(rng, 1:3))))
            @test _find_epsilon(A, R, K) == epsilon_reference(A, R, K)
            checked += all(iszero, A[R, K])
        end
        @test checked > 50          # the path search itself was exercised
    end

    @testset "_camion_violation" begin
        # An odd cycle longer than the 6-cycles of _tu_short_cycles: the
        # whole matrix is the violation, with determinant 2.
        k = 9
        C = zeros(Int, k, k)
        for i in 1:k; C[i, i] = 1; C[i, mod1(i + 1, k)] = 1; end
        @test _camion_violation(C) == (collect(1:k), collect(1:k))
        # The same cycle signed as a network matrix is TU.
        C[k, 1] = -1
        @test _camion_violation(C) === nothing
        # F₇ as a 0/1 matrix has a 6-cycle with entry sum 6. Its support
        # has no TU signing, so some signing is Camion-signed but not TU,
        # which is left to the decomposition.
        @test _camion_violation([1 1 0 1; 1 0 1 1; 0 1 1 1]) == ([1, 2, 3], [1, 2, 3])
        @test _camion_violation([1 1 0 1; 1 0 -1 1; 0 1 1 1]) === nothing
        @test _camion_violation(zeros(Int, 3, 4)) === nothing
        @test _camion_violation(zeros(Int, 0, 0)) === nothing

        # Directed-graph incidence matrices are TU, so no violation. With a
        # few signs flipped the support still has a TU signing, so the matrix
        # is TU exactly when it is Camion-signed: every non-TU one must be
        # caught, and every submatrix returned must have determinant ±2.
        rng = MersenneTwister(1)
        n_caught = 0
        for _ in 1:1000
            nv, ne = rand(rng, 3:9), rand(rng, 3:12)
            M = zeros(Int, nv, ne)
            for e in 1:ne
                u, v = randperm(rng, nv)[1:2]
                M[u, e] = 1; M[v, e] = -1
            end
            rand(rng, Bool) && (M = Matrix(M'))
            @test _camion_violation(M) === nothing
            for i in rand(rng, findall(!iszero, M), rand(rng, 1:3))
                M[i] = -M[i]
            end
            v = _camion_violation(M)
            if v === nothing
                @test _tu_partition(M)
            else
                rows, cols = v
                @test length(rows) == length(cols)
                @test abs(_det_int!(M[rows, cols])) == 2
                n_caught += 1
            end
        end
        @test n_caught > 300
    end
    
end
