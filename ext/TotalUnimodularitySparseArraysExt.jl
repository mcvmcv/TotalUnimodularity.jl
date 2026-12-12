module TotalUnimodularitySparseArraysExt

using TotalUnimodularity
using SparseArrays: AbstractSparseMatrixCSC, getcolptr, rowvals, nonzeros
import LinearAlgebra: Adjoint, Transpose
import TotalUnimodularity: is_totally_unimodular, _is_tu_csc, _Options, _check_algorithm

# Sparse input is reduced and split into connected blocks on its nonzero
# lists (src/sparse.jl); only those blocks are made dense. The exponential
# check algorithms work on the dense copy, as before.
function is_totally_unimodular(M::AbstractSparseMatrixCSC{<:Real};
                               algorithm::Symbol = :decomposition)::Bool
    _check_algorithm(algorithm)
    nz = nonzeros(M)
    # Only stored entries can be anything but 0. NaN fails every comparison.
    all(x -> x == -1 || x == 0 || x == 1, nz) || return false
    if algorithm === :decomposition || algorithm === :exhaustive
        opts = _Options(exhaustive = algorithm === :exhaustive)
        return _is_tu_csc(size(M, 1), size(M, 2), getcolptr(M), rowvals(M), nz, opts)
    end
    is_totally_unimodular(Matrix{Int}(M); algorithm)
end

# A matrix is TU exactly when its transpose is.
is_totally_unimodular(M::Union{Adjoint{<:Real, <:AbstractSparseMatrixCSC},
                               Transpose{<:Real, <:AbstractSparseMatrixCSC}};
                      algorithm::Symbol = :decomposition)::Bool =
    is_totally_unimodular(parent(M); algorithm)

end
