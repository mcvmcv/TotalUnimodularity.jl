module TotalUnimodularity

using PrecompileTools: @setup_workload, @compile_workload
# Matrix products, adjoints (M') and inv are methods of Base functions that
# LinearAlgebra defines; it must be loaded for them to exist.
import LinearAlgebra

# Public API
export is_totally_unimodular, find_violation
export one_sum, two_sum, three_sum
export pivot
export F_1, F_2

include("special.jl")
include("linalg.jl")
include("reduce.jl")
include("network.jl")
include("sums.jl")
include("separations.jl")
include("filters.jl")
include("oracles.jl")
include("decomposition.jl")
include("sparse.jl")
include("certificate.jl")

# Without this the first call of a session compiles the whole decision
# procedure, about 14 s. The workload sends one small matrix down each route:
# network and special-matrix tests, 1-, 2- and 3-sum splits, the pivot cases,
# the Ghouila-Houri test, non-TU exits, and the other public entry points.
@setup_workload begin
    K33 = [1 1 0 0; 1 1 1 0; 1 0 0 -1; 0 1 1 1; 0 0 1 1]
    K33d = [1 1 1 0 0; 1 1 0 1 0; 0 1 0 1 1; 0 0 -1 1 1]
    odd_cycle = [1 1 0; 1 0 1; 0 1 1]
    # 3-sum of the network matrix of K_6 with the transpose of the network
    # matrix of K_6 plus a vertex of degree 3 (15×13): no 2-separation, and
    # neither a network matrix nor the transpose of one.
    A = let cols = Vector{Int}[]
        for u in 2:6, v in u+1:6
            (u, v) == (2, 6) && continue
            x = zeros(Int, 5); x[u-1] = 1; x[v-1] = -1; push!(cols, x)
        end
        x = zeros(Int, 5); x[1] = -1; push!(cols, x)
        y = copy(x); y[5] = 1; push!(cols, y)
        reduce(hcat, cols)
    end
    B = let cols = Vector{Int}[]
        x = zeros(Int, 6); x[1] = 1; x[3] = -1; push!(cols, x)
        x = zeros(Int, 6); x[1] = 1; x[2] = 1; push!(cols, x)
        for v in 3:6; x = zeros(Int, 6); x[1] = 1; x[2] = 1; x[v] = -1; push!(cols, x); end
        for u in 3:6, v in u+1:6; x = zeros(Int, 6); x[u] = -1; x[v] = 1; push!(cols, x); end
        Matrix{Int}(reduce(hcat, cols)')
    end
    @compile_workload begin
        S3 = three_sum(A, B)
        Bbad = copy(B); Bbad[2:4, 3:5] = odd_cycle
        for M in (K33, F_1, F_2, odd_cycle, one_sum(K33, K33d), two_sum(K33, K33d),
                  two_sum(two_sum(K33, K33d), K33), S3, Matrix{Int}(S3'), pivot(S3, 1),
                  three_sum(A, Bbad))
            is_totally_unimodular(M)
        end
        is_totally_unimodular(Int8.(K33))
        is_totally_unimodular(odd_cycle .!= 0)
        for alg in (:exhaustive, :eulerian, :partition, :naive)
            is_totally_unimodular(two_sum(K33, K33d); algorithm = alg)
            is_totally_unimodular(odd_cycle; algorithm = alg)
        end
        is_totally_unimodular(F_2; algorithm = :exhaustive)
        find_violation(K33)
        find_violation(odd_cycle)
        find_violation(three_sum(A, Bbad))
    end
end

end # module TotalUnimodularity
