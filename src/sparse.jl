# Front end for sparse input: reduction and the split into connected blocks
# done on the nonzero lists, in time and memory linear in the number of
# nonzeros. Only the blocks that are left are made dense, one at a time, and
# go through `_is_tu_recursive`. The answer is the same as for the dense
# copy of the whole matrix; that copy is what this avoids.
#
# The SparseArrays extension calls `_is_tu_csc` with the arrays of a
# SparseMatrixCSC; nothing here needs that package.

# The nonzeros of a matrix by line (row or column): line i has the entries
# idx[ptr[i]:ptr[i+1]-1] with values val, idx increasing.
struct _Lines
    ptr::Vector{Int}
    idx::Vector{Int}
    val::Vector{Int8}
end
_nlines(L::_Lines) = length(L.ptr) - 1

# Columns of an m×n matrix from compressed-column arrays, leaving out stored
# zeros. The values must already be known to be -1, 0 or 1.
function _column_lines(n::Int, colptr, rowval, nzval)::_Lines
    ptr = Vector{Int}(undef, n + 1)
    idx = Int[]; val = Int8[]
    sizehint!(idx, length(rowval)); sizehint!(val, length(rowval))
    ptr[1] = 1
    for j in 1:n
        for p in colptr[j]:colptr[j+1]-1
            x = nzval[p]
            x == 0 && continue
            push!(idx, rowval[p]); push!(val, x == 1 ? Int8(1) : Int8(-1))
        end
        ptr[j+1] = length(idx) + 1
    end
    _Lines(ptr, idx, val)
end

# The same nonzeros by the other direction: rows from columns (m = number of
# rows). A counting sort, so each row's entries come out in column order.
function _transpose_lines(m::Int, cols::_Lines)::_Lines
    ptr = zeros(Int, m + 1)
    for i in cols.idx; ptr[i+1] += 1; end
    ptr[1] = 1
    for i in 1:m; ptr[i+1] += ptr[i]; end
    next = ptr[1:m]
    idx = Vector{Int}(undef, length(cols.idx)); val = Vector{Int8}(undef, length(cols.idx))
    for j in 1:_nlines(cols), p in cols.ptr[j]:cols.ptr[j+1]-1
        q = next[cols.idx[p]]
        idx[q] = j; val[q] = cols.val[p]
        next[cols.idx[p]] = q + 1
    end
    _Lines(ptr, idx, val)
end

# Remove line i of L: its live entries each lose a nonzero, and those left
# with at most one go on the worklist (`tag` is 1 if they are rows, -1 if
# columns).
function _remove_line!(L::_Lines, i::Int, live::BitVector, live_other::BitVector,
                       count_other::Vector{Int}, work::Vector{Int}, tag::Int)
    live[i] = false
    @inbounds for p in L.ptr[i]:L.ptr[i+1]-1
        k = L.idx[p]
        live_other[k] || continue
        (count_other[k] -= 1) <= 1 && push!(work, tag * k)
    end
    nothing
end

# Do lines i and j of L agree on the live entries, up to the signs si, sj?
function _same_line(L::_Lines, live_other::BitVector, i::Int, j::Int, si::Int8, sj::Int8)::Bool
    p = L.ptr[i]; pe = L.ptr[i+1]
    q = L.ptr[j]; qe = L.ptr[j+1]
    @inbounds while true
        while p < pe && !live_other[L.idx[p]]; p += 1; end
        while q < qe && !live_other[L.idx[q]]; q += 1; end
        (p == pe || q == qe) && return p == pe && q == qe
        (L.idx[p] == L.idx[q] && si * L.val[p] == sj * L.val[q]) || return false
        p += 1; q += 1
    end
end

# Remove all but the first of each class of equal-or-opposite live lines of
# L (as `_independent_mask` does for a dense matrix). Returns whether any was
# removed.
function _drop_duplicate_lines!(L::_Lines, live::BitVector, live_other::BitVector,
                                count_other::Vector{Int}, work::Vector{Int}, tag::Int)::Bool
    n = _nlines(L)
    sign = ones(Int8, n)
    first_with = Dict{UInt, Int}()
    next_with = zeros(Int, n)
    removed = false
    @inbounds for i in 1:n
        live[i] || continue
        h = zero(UInt)
        s = Int8(0)
        for p in L.ptr[i]:L.ptr[i+1]-1
            live_other[L.idx[p]] || continue
            s == 0 && (s = L.val[p])
            h = hash(L.idx[p], hash(s * L.val[p], h))
        end
        s != 0 && (sign[i] = s)
        j = get(first_with, h, 0)
        if j == 0
            first_with[h] = i
            continue
        end
        last = j
        dup = false
        while j != 0
            if _same_line(L, live_other, i, j, sign[i], sign[j])
                dup = true
                break
            end
            last = j
            j = next_with[j]
        end
        if dup
            _remove_line!(L, i, live, live_other, count_other, work, tag)
            removed = true
        else
            next_with[last] = i
        end
    end
    removed
end

# Reduce (trivial and duplicate rows and columns, as `_reduce`) and return
# the masks of the rows and columns that are left.
function _reduce_lines(rows::_Lines, cols::_Lines)::Tuple{BitVector, BitVector}
    m = _nlines(rows); n = _nlines(cols)
    rlive = trues(m); clive = trues(n)
    rcount = [rows.ptr[i+1] - rows.ptr[i] for i in 1:m]
    ccount = [cols.ptr[j+1] - cols.ptr[j] for j in 1:n]
    work = Int[]                         # rows as i, columns as -j
    for i in 1:m; rcount[i] <= 1 && push!(work, i); end
    for j in 1:n; ccount[j] <= 1 && push!(work, -j); end
    while true
        while !isempty(work)
            v = pop!(work)
            if v > 0
                rlive[v] && _remove_line!(rows, v, rlive, clive, ccount, work, -1)
            else
                clive[-v] && _remove_line!(cols, -v, clive, rlive, rcount, work, 1)
            end
        end
        # Removing a duplicate can make another line trivial, and that in
        # turn can make two lines equal: repeat until nothing changes.
        removed = _drop_duplicate_lines!(rows, rlive, clive, ccount, work, -1)
        removed |= _drop_duplicate_lines!(cols, clive, rlive, rcount, work, 1)
        removed || break
    end
    rlive, clive
end

# Connected components of the live rows and columns, as (rows, cols) pairs.
function _line_components(rows::_Lines, cols::_Lines, rlive::BitVector, clive::BitVector)
    m = _nlines(rows); n = _nlines(cols)
    rseen = falses(m); cseen = falses(n)
    comps = Tuple{Vector{Int}, Vector{Int}}[]
    queue = Int[]
    @inbounds for r0 in 1:m
        (rlive[r0] && !rseen[r0]) || continue
        R = Int[r0]; C = Int[]
        rseen[r0] = true
        push!(queue, r0)
        while !isempty(queue)
            v = pop!(queue)
            if v > 0
                for p in rows.ptr[v]:rows.ptr[v+1]-1
                    j = rows.idx[p]
                    (clive[j] && !cseen[j]) || continue
                    cseen[j] = true; push!(C, j); push!(queue, -j)
                end
            else
                for p in cols.ptr[-v]:cols.ptr[-v+1]-1
                    i = cols.idx[p]
                    (rlive[i] && !rseen[i]) || continue
                    rseen[i] = true; push!(R, i); push!(queue, i)
                end
            end
        end
        push!(comps, (R, C))
    end
    comps
end

# The block of `L` on the lines `own` (increasing) as a `_NetWork`: its lines
# become the rows, and `pos` gives the new index of each live entry of the
# other direction, of which there are `n_other`.
function _block_network(L::_Lines, own::Vector{Int}, live_other::BitVector,
                        pos::Vector{Int}, n_other::Int)::_NetWork
    sup = Vector{Vector{Int}}(undef, length(own))
    val = Vector{Vector{Int8}}(undef, length(own))
    @inbounds for (k, i) in enumerate(own)
        s = Int[]; v = Int8[]
        for p in L.ptr[i]:L.ptr[i+1]-1
            live_other[L.idx[p]] || continue
            push!(s, pos[L.idx[p]]); push!(v, L.val[p])
        end
        sup[k] = s; val[k] = v
    end
    _NetWork(n_other, sup, val)
end

# TU test of the m×n matrix with compressed-column arrays (colptr, rowval,
# nzval), whose stored values are all -1, 0 or 1.
function _is_tu_csc(m::Int, n::Int, colptr, rowval, nzval, opts::_Options)::Bool
    cols = _column_lines(n, colptr, rowval, nzval)
    rows = _transpose_lines(m, cols)
    rlive, clive = _reduce_lines(rows, cols)
    comps = _line_components(rows, cols, rlive, clive)
    # Smallest block first: a small block that is not TU settles the answer
    # before a large one is examined.
    sort!(comps; by = c -> length(c[1]) * length(c[2]))
    rowpos = zeros(Int, m); colpos = zeros(Int, n)
    for (R, C) in comps
        sort!(R); sort!(C)                   # so that positions keep the lists increasing
        for (k, i) in enumerate(R); rowpos[i] = k; end
        for (k, j) in enumerate(C); colpos[j] = k; end
        # A network matrix or the transpose of one is TU, and that test runs
        # on the lists. Most large sparse TU matrices met in practice end
        # here, without ever being made dense.
        _is_network_matrix(_block_network(rows, R, clive, colpos, length(C))) && continue
        _is_network_matrix(_block_network(cols, C, rlive, rowpos, length(R))) && continue
        D = zeros(Int, length(R), length(C))
        @inbounds for (k, j) in enumerate(C), p in cols.ptr[j]:cols.ptr[j+1]-1
            i = cols.idx[p]
            rlive[i] && (D[rowpos[i], k] = cols.val[p])
        end
        _is_tu_recursive(D, opts) || return false
    end
    return true
end
