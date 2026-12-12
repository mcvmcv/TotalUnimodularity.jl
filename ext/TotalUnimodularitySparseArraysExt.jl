module TotalUnimodularitySparseArraysExt

using TotalUnimodularity
using SparseArrays: AbstractSparseMatrixCSC, getcolptr, rowvals, nonzeros
import LinearAlgebra: Adjoint, Transpose
import TotalUnimodularity: is_totally_unimodular, find_violation, _find_violation,
                           _is_tu_csc, _Options, _check_algorithm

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

# Only stored entries can be anything but 0, so only they are scanned; the
# search itself slices `M`, which keeps it sparse until it is small.
function find_violation(M::AbstractSparseMatrixCSC{<:Real})
    colptr, rv, nz = getcolptr(M), rowvals(M), nonzeros(M)
    for j in 1:size(M, 2), p in colptr[j]:colptr[j+1]-1
        x = nz[p]
        (x == -1 || x == 0 || x == 1) || return ([rv[p]], [j])
    end
    _find_violation(M)
end

# A matrix is TU exactly when its transpose is.
is_totally_unimodular(M::Union{Adjoint{<:Real, <:AbstractSparseMatrixCSC},
                               Transpose{<:Real, <:AbstractSparseMatrixCSC}};
                      algorithm::Symbol = :decomposition)::Bool =
    is_totally_unimodular(parent(M); algorithm)

end
