using Random

import TotalUnimodularity: _tu_partition, _gf2_rank_capped, _find_two_separation,
                            _find_three_separation,
                            _rank_int, _bipartite_components,
                            _is_special_matrix,
                            _drop_dependent_rows, _drop_dependent_cols,
                            _drop_dependent_vectors, _reduce,
                            _NetWork, _block_columns!, _find_disconnected_gi,
                            _compute_w_sets, _build_h, _is_bipartite, _is_network_matrix,
                            _decompose, _extract_rank1,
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
include("network_reference.jl")

const non_network_tu = [1 1 0 0 1; 0 0 1 1 1; 1 0 1 0 1; 0 1 0 1 1]


@testset "Internals" begin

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
        @test _reduce(F_1) == F_1  # F_1 is already fully reduced

        # Matrix with entry outside {-1,0,1} returns false
        @test _reduce([2 0; 0 1]) === nothing

        # Matrix with trivial rows gets reduced
        N = _reduce([1 0 1; 1 0 0; 0 1 1])  # second row is standard basis
        @test !any(i -> count(!iszero, N[i,:]) <= 1, 1:size(N,1))

        # Matrix with dependent rows gets reduced
        N = _reduce([1 0 1; 1 0 1; 0 1 1])
        @test size(N, 1) < 3

        # A chain peels from its ends all the way down.
        bidiag = [(j == i || j == i + 1) ? 1 : 0 for i in 1:40, j in 1:40]
        @test isempty(_reduce(bidiag))

        # The result is reduced, and is what removing trivial and duplicate
        # rows and columns one round at a time arrives at.
        drop_trivial_rows(M) = M[[count(!iszero, r) > 1 for r in eachrow(M)], :]
        drop_trivial_cols(M) = M[:, [count(!iszero, c) > 1 for c in eachcol(M)]]
        function reduce_by_rounds(M)
            while true
                N = drop_trivial_cols(drop_trivial_rows(M))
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
            N = _reduce(M)
            @test size(N) == size(reduce_by_rounds(M))
            @test all(r -> count(!iszero, r) >= 2, eachrow(N))
            @test all(c -> count(!iszero, c) >= 2, eachcol(N))
            @test _drop_dependent_cols(_drop_dependent_rows(N)) === N
            @test is_totally_unimodular(N; algorithm = :naive) ==
                  is_totally_unimodular(M; algorithm = :naive)
        end
    end

    @testset "network test: at most two nonzeros per column" begin
        # Network matrices
        @test _is_network_matrix(network_matrix)
        @test _is_network_matrix([1 1 0 0; -1 0 1 0; 0 -1 0 1; 0 0 -1 -1])
        # Identity matrix — each column has one nonzero, trivially network
        @test _is_network_matrix(Matrix{Int}(I, 3, 3))
        # Non-network: rows 1 and 2 must get different colours (same-sign
        # column) and equal ones (opposite-sign column); det = -2.
        @test !_is_network_matrix([1 1; 1 -1])
        # Odd cycle of same-sign columns
        @test !_is_network_matrix([1 1 0; 1 0 1; 0 1 1])
        # Degenerate shapes
        @test _is_network_matrix(zeros(Int, 0, 0))
        @test _is_network_matrix(zeros(Int, 3, 0))
        @test _is_network_matrix(zeros(Int, 0, 3))
        @test _is_network_matrix(zeros(Int, 2, 2))
    end

    # Set up the whole of M as one block and look for a row i with G_i
    # disconnected.
    function disconnected_gi(M)
        w = _NetWork(M)
        rows = collect(1:size(M, 1))
        _block_columns!(w, rows)
        w, _find_disconnected_gi(w, rows)
    end
    # The components of G_i by its definition: rows other than i, adjacent
    # when they share a column that is zero in row i.
    function gi_components(M, i)
        rows = setdiff(1:size(M, 1), i)
        comp = Dict(r => r for r in rows)
        for _ in rows, r in rows, s in rows
            any(c -> M[i, c] == 0 && M[r, c] != 0 && M[s, c] != 0, 1:size(M, 2)) || continue
            comp[r] = comp[s] = min(comp[r], comp[s])
        end
        sort!([sort!([r for r in rows if comp[r] == k]) for k in unique(values(comp))])
    end

    @testset "_find_disconnected_gi" begin
        # F_1: all G_i connected → not a network matrix
        @test disconnected_gi(F_1)[2] === nothing

        # Row 1 is [1,1,0,0]. The columns that are zero in row 1 are column 3
        # (rows 2 and 4) and column 4 (rows 3 and 5), so G_1 has the
        # components {2,4} and {3,5}. No other G_i is disconnected.
        M = [1 1 0 0; 1 0 1 0; 1 0 0 1; 0 1 1 0; 0 1 0 1]
        _, (i, components) = disconnected_gi(M)
        @test i == 1
        @test sort!(sort!.(components)) == [[2, 4], [3, 5]]

        # F_2: only G_1 is disconnected, with 4 singleton components
        _, (i, components) = disconnected_gi(F_2)
        @test i == 1
        @test length(components) == 4

        # Whatever row is chosen, the components are those of its G_i, and
        # `nothing` means no row has a disconnected G_i.
        rng = MersenneTwister(16)
        for _ in 1:500
            p = 0.15 + 0.4rand(rng)
            M = [rand(rng) < p ? rand(rng, (-1, 1)) : 0
                 for _ in 1:rand(rng, 3:9), _ in 1:rand(rng, 2:9)]
            _, found = disconnected_gi(M)
            if found === nothing
                @test all(i -> length(gi_components(M, i)) <= 1, 1:size(M, 1))
            else
                i, components = found
                @test length(components) > 1
                @test sort!(sort!.(components)) == gi_components(M, i)
            end
        end

        # A banded matrix is split near the middle, not one row at a time.
        band = [(j <= i < j + 3) ? 1 : 0 for i in 1:100, j in 1:98]
        _, (i, components) = disconnected_gi(band)
        @test maximum(length, components) <= 75
    end

    @testset "_compute_w_sets" begin
        # F_2, where G_1 is disconnected with the components {2}, …, {5}
        w, (i, components) = disconnected_gi(F_2)
        Ws, U = _compute_w_sets(w, i, components)
        # W = support of row 1 = all columns, so positions in W are columns.
        # Row 2 of F_2 = [1,1,1,0,0] → W_2 = {1,2,3}; row 3 = [1,0,1,1,0] →
        # W_3 = {1,3,4}. U_k = W_j for a singleton component.
        k2 = findfirst(==([2]), components)
        k3 = findfirst(==([3]), components)
        @test Ws[k2] == [BitSet([1, 2, 3])] && U[k2] == BitSet([1, 2, 3])
        @test Ws[k3] == [BitSet([1, 3, 4])] && U[k3] == BitSet([1, 3, 4])
        @test all(iszero, w.pos)             # the workspace is left clean

        # Positions are within the support of row i; rows that miss W are
        # left out, and U_k is the union over the component.
        M = [0 1 0 1 1; 1 1 0 0 0; 1 0 0 1 0; 0 0 1 0 0; 0 0 1 0 1]
        w = _NetWork(M)
        Ws, U = _compute_w_sets(w, 1, [[2, 3], [4, 5]])
        @test Ws[1] == [BitSet([1]), BitSet([2])] && U[1] == BitSet([1, 2])
        @test Ws[2] == [BitSet([3])] && U[2] == BitSet([3])
    end

    @testset "_build_h" begin
        w, (i, components) = disconnected_gi(F_2)
        h = _build_h(_compute_w_sets(w, i, components)...)
        # F_2 is not a network matrix: H is a complete graph on 4 components
        @test !_is_bipartite(h)
        @test length(h) == 4
        @test sum(length, h) == 2 * 6  # 6 edges

        # M3 is a network matrix: H is bipartite for whichever row is chosen
        w, (i, components) = disconnected_gi(M3)
        @test _is_bipartite(_build_h(_compute_w_sets(w, i, components)...))
    end

    @testset "_is_network_matrix against the reference implementation" begin
        ref = NetworkReference._is_network_matrix
        rng = MersenneTwister(18)
        function rand_network(k, n)
            parent = [0; [rand(rng, 1:v-1) for v in 2:k+1]]
            depth = zeros(Int, k + 1)
            for v in 2:k+1; depth[v] = depth[parent[v]] + 1; end
            A = zeros(Int, k, n)
            for j in 1:n
                u, v = rand(rng, 1:k+1), rand(rng, 1:k+1)
                while u != v
                    if depth[u] >= depth[v]; A[u-1, j] += 1; u = parent[u]
                    else; A[v-1, j] -= 1; v = parent[v]; end
                end
            end
            A
        end
        scramble(M) = M[randperm(rng, size(M, 1)), randperm(rng, size(M, 2))] .*
                      rand(rng, (-1, 1), size(M, 1)) .* rand(rng, (-1, 1), 1, size(M, 2))
        yes = no = 0
        for t in 1:3000
            M = if t % 3 == 0
                p = 0.1 + 0.5rand(rng)
                [rand(rng) < p ? rand(rng, (-1, 1)) : 0
                 for _ in 1:rand(rng, 1:10), _ in 1:rand(rng, 1:10)]
            else
                N = scramble(rand_network(rand(rng, 2:14), rand(rng, 2:16)))
                rand(rng) < 0.3 && (N = Matrix{Int}(N'))
                rand(rng) < 0.3 && (N = scramble(one_sum(N, rand_network(3, 4))))
                for _ in 1:rand(rng, (0, 0, 1, 2))
                    k = rand(rng, 1:length(N))
                    N[k] = rand(rng, setdiff(-1:1, N[k]))
                end
                N
            end
            r = _is_network_matrix(M)
            @test r == ref(M)
            r ? (yes += 1) : (no += 1)
        end
        @test yes > 500 && no > 500
        # Larger network matrices, where the choice of row matters
        for _ in 1:30
            M = scramble(rand_network(rand(rng, 30:60), rand(rng, 40:90)))
            @test _is_network_matrix(M)
            @test ref(M)
            k = rand(rng, findall(!iszero, M)); M[k] = -M[k]
            @test _is_network_matrix(M) == ref(M)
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
        @test _decompose(F_1) === nothing

        # F_2 cannot be decomposed
        @test _decompose(F_2) === nothing

        # 1-sum can always be decomposed
        M_test = one_sum(network_matrix, Matrix{Int}(I, 2, 2))
        A, B, C, D = _decompose(M_test)
        @test rank(B) + rank(C) <= 2
        @test size(A, 1) + size(A, 2) >= 4
        @test size(D, 1) + size(D, 2) >= 4
        @test size([A B; C D]) == size(M_test)

        # 2-sum can always be decomposed
        A2 = [1 0 1 1; -1 1 0 1; 0 -1 -1 1]
        B2 = [1 1 0; 1 0 1; 1 -1 1]
        M2 = two_sum(A2, B2)
        DA, DB, DC, DD = _decompose(M2)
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
            M = _reduce(M)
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

    @testset "_pivot_in_place!" begin
        rng = MersenneTwister(77)
        R = Int[]; C = Int[]
        for _ in 1:300
            M = rand(rng, -1:1, rand(rng, 1:6), rand(rng, 1:6))
            nz = findall(!iszero, M)
            isempty(nz) && continue
            i, j = Tuple(rand(rng, nz))
            # The public pivot works on the leading entry; move (i, j) there.
            rows = [i; setdiff(1:size(M, 1), i)]; cols = [j; setdiff(1:size(M, 2), j)]
            want = pivot(M[rows, cols], 1)
            want[:, 1] .*= -1                       # the in-place form negates column j
            P = copy(M)
            ok = TotalUnimodularity._pivot_in_place!(P, i, j, R, C)
            @test ok == all(x -> abs(x) <= 1, want)
            ok && @test P[rows, cols] == want
        end
        # A 2×2 block with determinant ±2 becomes an entry ±2.
        @test !TotalUnimodularity._pivot_in_place!([1 1; -1 1], 1, 1, R, C)
        @test !TotalUnimodularity._pivot_probe([1 1; -1 1], 1, 1)
        # Never on a TU matrix.
        for M in (F_1, F_2, network_matrix, M3, Matrix{Int}(network_matrix'))
            @test all(seed -> TotalUnimodularity._pivot_probe(M, 500, seed), 1:50)
        end
        @test TotalUnimodularity._pivot_probe(zeros(Int, 3, 3), 10, 1)
        @test TotalUnimodularity._pivot_probe(ones(Int, 1, 4), 10, 1)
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
            M = _reduce(M)
            (size(M, 1) < 2 || size(M, 2) < 2) && continue
            _bipartite_components(M) === nothing || continue
            _find_two_separation(M) === nothing || continue

            sep = _find_three_separation(M)
            # Trying every second fixed entry, not only those the spanning
            # forest leaves, must agree on whether there is one.
            @test (_find_three_separation(M; exhaustive = true) === nothing) == (sep === nothing)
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
        @test _find_epsilon(A, [1], [1]) == 1

        @test _find_epsilon(A, [2], [2]) == 1

        A2 = [1 0; 0 -1]
        @test _find_epsilon(A2, [2], [2]) == -1

        # A4 = A[R, K] is zero: ε comes from the shortest R–K path, here
        # r1 c1 r2 c2, with δ the sum of its three entries.
        @test _find_epsilon([1 0; 1 1], [1], [2]) == -1     # δ = 3
        @test _find_epsilon([1 0; -1 1], [1], [2]) == 1    # δ = 1
        # A longer path r1 c1 r2 c2 r3 c3: δ = 1 + 1 + 1 - 1 + 1 = 3
        @test _find_epsilon([1 0 0; 1 1 0; 0 -1 1], [1], [3]) == -1

        # No path case
        A3 = [1 0; 0 1]
        @test _find_epsilon(A3, [1], [2]) === nothing

        # Against the search as first written, which scanned the whole
        # matrix for the neighbours of each node. Both take neighbours in
        # index order, so they find the same path.
        function epsilon_reference(A, R, K)
            m, n = size(A)
            nz = findfirst(!iszero, A[R, K])
            nz === nothing || return A[R, K][nz]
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
            found === nothing && return nothing
            delta = 0
            v = found
            while visited[v] !== nothing
                v, w = visited[v][1], visited[v][2]
                delta += w
            end
            mod(delta, 4) == 1 ? 1 : -1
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
