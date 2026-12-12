# find_violation, included at the end of runtests.jl after extra_tests.jl,
# whose generators it uses.

using TotalUnimodularity
using Test
using Random
using LinearAlgebra
using SparseArrays

# Network matrix of K_n less an edge, and the transpose of the network matrix
# of K_m plus a vertex of degree 3, in the form three_sum takes (as in
# runtests.jl and benchmark/generate.jl).
function TEST_A_Kn(n)
    cols = Vector{Int}[]
    for u in 2:n, v in u+1:n
        (u, v) == (2, n) && continue
        x = zeros(Int, n - 1); x[u-1] = 1; x[v-1] = -1; push!(cols, x)
    end
    x = zeros(Int, n - 1); x[1] = -1; push!(cols, x)
    y = copy(x); y[n-1] = 1; push!(cols, y)
    reduce(hcat, cols)
end
function TEST_B_Km(m)
    cols = Vector{Int}[]
    x = zeros(Int, m); x[1] = 1; x[3] = -1; push!(cols, x)
    x = zeros(Int, m); x[1] = 1; x[2] = 1; push!(cols, x)
    for v in 3:m; x = zeros(Int, m); x[1] = 1; x[2] = 1; x[v] = -1; push!(cols, x); end
    for u in 3:m, v in u+1:m; x = zeros(Int, m); x[u] = -1; x[v] = 1; push!(cols, x); end
    Matrix{Int}(reduce(hcat, cols)')
end

@testset "find_violation" begin
    rng = MersenneTwister(20261214)
    det_exact(X) = TotalUnimodularity._det_int!(Matrix{Int}(X))

    # A result is valid when it is `nothing` for a TU matrix and otherwise
    # names a square submatrix with a determinant other than -1, 0, 1.
    function valid(M, v; tu = is_totally_unimodular(M))
        v === nothing && return tu
        rows, cols = v
        !tu && length(rows) == length(cols) && issorted(rows) && issorted(cols) &&
            allunique(rows) && allunique(cols) && abs(det_exact(M[rows, cols])) > 1
    end
    # ... and smallest when no row and column can be dropped from it.
    function minimal(M, v)
        rows, cols = v
        length(rows) == 1 && return true
        X = M[rows, cols]
        abs(det_exact(X)) == 2 &&
            all(is_totally_unimodular(X[setdiff(1:end, i), :]) for i in axes(X, 1)) &&
            all(is_totally_unimodular(X[:, setdiff(1:end, j)]) for j in axes(X, 2))
    end

    @testset "small matrices against the definition" begin
        n_tu = 0
        for _ in 1:2000
            M = rand(rng, (0, 0, 1, -1), rand(rng, 1:5), rand(rng, 1:6))
            tu = is_totally_unimodular(M; algorithm = :naive)
            n_tu += tu
            v = find_violation(M)
            @test valid(M, v; tu)
            v === nothing || @test minimal(M, v)
        end
        @test 200 < n_tu < 1800
    end

    @testset "known matrices" begin
        @test find_violation(F_1) === nothing
        @test find_violation(F_2) === nothing
        @test find_violation(zeros(Int, 3, 4)) === nothing
        @test find_violation(zeros(Int, 0, 4)) === nothing
        @test find_violation(spzeros(Int, 0, 4)) === nothing
        @test find_violation(spzeros(Int, 30, 40)) === nothing
        @test find_violation(fill(1, 1, 1)) === nothing
        @test find_violation([1 1; -1 1]) == ([1, 2], [1, 2])
        @test find_violation([1 1 0; 1 0 1; 0 1 1]) == ([1, 2, 3], [1, 2, 3])
        # An entry that is not -1, 0 or 1 is a 1×1 violation.
        @test find_violation([1 0; 0 2]) == ([2], [2])
        @test find_violation([1 0.5; 0 1]) == ([1], [2])
        @test find_violation([1 0; NaN 1]) == ([2], [1])
        # Odd cycles of every length: the whole matrix is the violation.
        for k in 3:2:15
            C = cycle_incidence(k)
            @test find_violation(C) == (collect(1:k), collect(1:k))
            S = scramble([C zeros(Int, k, 3); rand(rng, -1:1, 2, k) zeros(Int, 2, 3)]; rng)
            @test valid(S, find_violation(S))
        end
    end

    @testset "input types" begin
        M = interval_matrix(6, 8; rng)
        bad = cycle_incidence(5)
        @test find_violation(float.(M)) === nothing
        @test find_violation(Bool.(M)) === nothing
        @test find_violation(sparse(M)) === nothing
        @test find_violation(view(M, 2:5, :)) === nothing
        for X in (float.(bad), Int8.(bad), sparse(bad), sparse(float.(bad)), view(bad, :, :), Matrix{Int}(bad'))
            @test find_violation(X) == (collect(1:5), collect(1:5))
        end
        @test find_violation(sparse([1 0; 0 2])) == ([2], [2])
        @test find_violation(sparse([1.0 0; 0 NaN])) == ([2], [2])
        M0 = copy(bad); find_violation(bad)
        @test bad == M0
    end

    @testset "composed matrices" begin
        n_bad = 0
        n_tu = 0
        for trial in 1:300
            blocks = Matrix{Int}[]
            for _ in 1:rand(rng, 1:3)
                k = rand(rng, 1:5)
                push!(blocks, k == 1 ? digraph_incidence(rand(rng, 3:7), rand(rng, 3:10); rng) :
                              k == 2 ? interval_matrix(rand(rng, 3:7), rand(rng, 3:8); rng) :
                              k == 3 ? copy(F_1) :
                              k == 4 ? cycle_incidence(rand(rng, 3:8)) :
                                       rand(rng, (0, 0, 0, 1, -1), rand(rng, 2:8), rand(rng, 2:8)))
            end
            M = zeros(Int, 0, 0)
            for B in blocks
                M = [M zeros(Int, size(M, 1), size(B, 2)); zeros(Int, size(B, 1), size(M, 2)) B]
            end
            M = scramble(M; rng)
            v = find_violation(M)
            n_tu += v === nothing
            ok = valid(M, v) && (v === nothing || minimal(M, v)) && ((find_violation(sparse(M)) === nothing) == (v === nothing))
            ok || (n_bad += 1; @warn "find_violation" trial M v)
        end
        @test n_bad == 0
        @test 30 < n_tu < 270
    end

    @testset "violations the direct searches miss" begin
        # Members of the 3-sum family with one entry changed, kept when
        # they are not TU but pass the short-cycle filter and Camion's test:
        # the violation has to be found by shrinking.
        T_ = TotalUnimodularity
        P = scramble(three_sum(TEST_A_Kn(8), TEST_B_Km(8)); rng)
        for _ in 1:6; P = rand_pivot(P; rng); end
        n_hard = 0
        for trial in 1:3000
            X = scramble(P; rng)
            k = rand(rng, 1:length(X))
            X[k] = rand(rng, setdiff(-1:1, X[k]))
            (T_._tu_short_cycles(X) && T_._camion_violation(X) === nothing) || continue
            is_totally_unimodular(X) && continue
            n_hard += 1
            v = find_violation(X)
            @test valid(X, v; tu = false)
            @test length(v[1]) >= 4
            @test minimal(X, v)
            @test valid(sparse(X), find_violation(sparse(X)); tu = false)
            n_hard == 8 && break
        end
        @test n_hard == 8
    end
end
