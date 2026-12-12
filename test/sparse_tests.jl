# Sparse input (SparseArrays extension and src/sparse.jl), included at the
# end of runtests.jl after extra_tests.jl, whose generators it uses.

using TotalUnimodularity
using Test
using Random
using LinearAlgebra
using SparseArrays

const T_ = TotalUnimodularity

@testset "Sparse input" begin
    rng = MersenneTwister(20261213)

    # A block-diagonal matrix of the given blocks, scrambled, with some
    # duplicate and unit rows and columns added.
    function composed(blocks)
        M = zeros(Int, 0, 0)
        for B in blocks
            M = [M zeros(Int, size(M, 1), size(B, 2)); zeros(Int, size(B, 1), size(M, 2)) B]
        end
        for _ in 1:rand(rng, 0:3)
            size(M, 1) == 0 && break
            i = rand(rng, 1:size(M, 1))
            M = [M; rand(rng, (-1, 1)) * M[i:i, :]]
        end
        for _ in 1:rand(rng, 0:3)
            size(M, 2) == 0 && break
            j = rand(rng, 1:size(M, 2))
            M = [M rand(rng, (-1, 1)) * M[:, j:j]]
        end
        for _ in 1:rand(rng, 0:2)
            size(M, 2) == 0 && break
            u = zeros(Int, 1, size(M, 2)); u[rand(rng, 1:size(M, 2))] = rand(rng, (-1, 1))
            M = [M; u]
        end
        scramble(M; rng)
    end
    function rand_block()
        k = rand(rng, 1:8)
        k == 1 && return digraph_incidence(rand(rng, 3:7), rand(rng, 3:10); rng)
        k == 2 && return interval_matrix(rand(rng, 3:7), rand(rng, 3:8); rng)
        k == 3 && return copy(F_1)
        k == 4 && return copy(F_2)
        k == 5 && return cycle_incidence(rand(rng, 3:7))            # TU iff even
        k == 6 && return rand(rng, -1:1, rand(rng, 1:5), rand(rng, 1:5))
        k == 7 && return Matrix{Int}(digraph_incidence(rand(rng, 3:6), rand(rng, 3:8); rng)')
        return rand(rng, (0, 0, 0, 1, -1), rand(rng, 2:9), rand(rng, 2:9))
    end

    @testset "reduction on nonzero lists" begin
        for _ in 1:500
            M = composed([rand_block() for _ in 1:rand(rng, 0:3)])
            S = sparse(M)
            cols = T_._column_lines(size(S, 2), SparseArrays.getcolptr(S), rowvals(S), nonzeros(S))
            rows = T_._transpose_lines(size(S, 1), cols)
            rlive, clive = T_._reduce_lines(rows, cols)
            N = M[rlive, clive]
            want = T_._reduce(M)
            @test size(N) == size(want)
            # N is reduced: reducing again changes nothing.
            @test T_._reduce(N) == N
            # The components partition what is left and are not connected
            # to each other.
            comps = T_._line_components(rows, cols, rlive, clive)
            @test sort(reduce(vcat, first.(comps); init = Int[])) == findall(rlive)
            @test sort(reduce(vcat, last.(comps); init = Int[])) == findall(clive)
            for (R, C) in comps
                @test iszero(M[R, setdiff(findall(clive), C)])
                @test T_._bipartite_components(M[R, C]) === nothing
            end
        end
    end

    @testset "same answer as the dense matrix" begin
        n_tu = 0
        n = 1500
        for _ in 1:n
            M = composed([rand_block() for _ in 1:rand(rng, 0:4)])
            want = is_totally_unimodular(M)
            n_tu += want
            S = sparse(M)
            @test is_totally_unimodular(S) == want
            @test is_totally_unimodular(S; algorithm = :exhaustive) == want
            @test is_totally_unimodular(S') == want
            @test is_totally_unimodular(transpose(S)) == want
        end
        @test n ÷ 10 < n_tu < 9n ÷ 10              # both answers occur
    end

    @testset "input forms" begin
        M = interval_matrix(6, 8; rng)
        bad = cycle_incidence(5)
        for alg in (:decomposition, :exhaustive, :eulerian, :partition, :naive)
            @test is_totally_unimodular(sparse(M); algorithm = alg)
            @test !is_totally_unimodular(sparse(bad); algorithm = alg)
        end
        @test_throws ArgumentError is_totally_unimodular(sparse(M); algorithm = :nope)
        @test_throws ArgumentError is_totally_unimodular(sparse([2 0; 0 1]); algorithm = :nope)
        @test is_totally_unimodular(sparse(float.(M)))
        @test is_totally_unimodular(sparse(Bool.(M)))
        @test is_totally_unimodular(sparse(Int8.(M)))
        @test is_totally_unimodular(sparse(Rational.(M)))
        @test !is_totally_unimodular(sparse([2 0; 0 1]))
        @test !is_totally_unimodular(sparse([0.5 0; 0 1]))
        @test !is_totally_unimodular(sparse([NaN 0; 0 1]))
        @test !is_totally_unimodular(sparse([1.0 1.0; -1.0 1.0]))
        # Stored zeros are zeros: here they hide nothing and break no cycle.
        S = sparse(float.(bad)); Z = copy(S)
        Z[1, 3] = 1.0; nonzeros(Z)[findfirst(==(1.0), Z[:, 3].nzval) + SparseArrays.getcolptr(Z)[3] - 1] = 0.0
        @test nnz(Z) > nnz(S) && Matrix(Z) == Matrix(S)
        @test !is_totally_unimodular(Z)
        E = sparse([1, 2], [1, 2], [0, 0], 3, 3)
        @test nnz(E) == 2 && is_totally_unimodular(E)
        # Views and other wrappers take the generic method.
        @test is_totally_unimodular(view(sparse(M), 2:5, :))
        # Degenerate shapes.
        for (m, n) in ((0, 0), (0, 4), (4, 0), (3, 5))
            @test is_totally_unimodular(spzeros(Int, m, n))
        end
        @test is_totally_unimodular(sparse(fill(1, 1, 1)))
        @test is_totally_unimodular(sparse(I, 50, 50))
        # The input must not be modified.
        S0 = copy(S); is_totally_unimodular(S)
        @test S == S0
    end

    @testset "too large to make dense" begin
        # 400,000 × 400,000 (1.3 TB as a dense Matrix{Int}): a long chain
        # that reduces away, and 20,000 blocks that do not.
        blocks = [F_1, F_2, [1 1 0 0; 1 1 1 0; 1 0 0 -1; 0 1 1 1; 0 0 1 1], cycle_incidence(6)]
        Is = Int[]; Js = Int[]; Vs = Int[]
        r = 0; c = 0
        for k in 1:20_000
            B = blocks[mod1(k, 4)]
            for ci in findall(!iszero, B)
                push!(Is, r + ci[1]); push!(Js, c + ci[2]); push!(Vs, B[ci])
            end
            r += size(B, 1); c += size(B, 2)
        end
        chain = 400_000 - max(r, c)
        for k in 1:chain
            push!(Is, r + k); push!(Js, c + k); push!(Vs, 1)
            k < chain && (push!(Is, r + k); push!(Js, c + k + 1); push!(Vs, -1))
        end
        S = sparse(Is, Js, Vs, 400_000, 400_000)
        p = randperm(rng, 400_000); q = randperm(rng, 400_000)
        S = S[p, q]
        @test is_totally_unimodular(S)
        @test is_totally_unimodular(S')
        # One odd cycle among them.
        bad = cycle_incidence(7)
        i0 = findall(!iszero, bad)
        S2 = [S spzeros(Int, 400_000, 7); spzeros(Int, 7, 400_000) sparse(bad)]
        @test !is_totally_unimodular(S2)
        @test size(S2) == (400_007, 400_007)

        # One connected block: the node-arc incidence matrix of a digraph
        # on 100,000 nodes (240 GB dense). It is a network matrix, which is
        # tested on the nonzero lists; so is its transpose.
        nn = 100_000
        Is = Int[]; Js = Int[]; Vs = Int[]
        a = 0
        for v in 2:nn                                   # a spanning tree, then more arcs
            a += 1; push!(Is, rand(rng, 1:v-1), v); push!(Js, a, a); push!(Vs, 1, -1)
        end
        for _ in 1:2nn
            u, v = rand(rng, 1:nn), rand(rng, 1:nn)
            u == v && continue
            a += 1; push!(Is, u, v); push!(Js, a, a); push!(Vs, 1, -1)
        end
        G = sparse(Is, Js, Vs, nn, a)
        @test is_totally_unimodular(G)
        @test is_totally_unimodular(G')
        # Beside it a block that is not TU, which is examined first.
        G2 = [G spzeros(Int, nn, 7); spzeros(Int, 7, a) sparse(cycle_incidence(7))]
        @test !is_totally_unimodular(G2)
    end
end
