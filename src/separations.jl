# Polynomial searches for 2- and 3-separations.

# A digraph on the rows (as i) and columns (as m + j) of an m×n matrix in
# which every edge joins a row to a column or a column to a row, as adjacency
# lists: row r points to the columns rowadj[rowlo[r]:rowhi[r]], column c to
# the rows coladj[collo[c]:colhi[c]]. Repeated entries are allowed. Lists
# are written one after another, and a list can be replaced for a while by
# appending a new one and pointing the node at it (see _override!).
struct _RuleGraph
    rowlo::Vector{Int}
    rowhi::Vector{Int}
    rowadj::Vector{Int}
    collo::Vector{Int}
    colhi::Vector{Int}
    coladj::Vector{Int}
end
_RuleGraph(m::Int, n::Int) = _RuleGraph(zeros(Int, m), zeros(Int, m), Int[],
                                        zeros(Int, n), zeros(Int, n), Int[])

# Write the lists of all nodes on one side (lo, hi, adj of the rows or of
# the columns) afresh: list(k, out) appends the list of node k to out.
function _set_lists!(lo::Vector{Int}, hi::Vector{Int}, adj::Vector{Int}, list::F) where {F}
    empty!(adj)
    for k in eachindex(lo)
        lo[k] = length(adj) + 1
        list(k, adj)
        hi[k] = length(adj)
    end
end

# Replace the lists of the nodes `ks` on one side, appending them after the
# `base` entries of adj; the old lists stay in place, so _restore! undoes
# this by resetting the ranges of `ks` from `saved`.
function _override!(lo::Vector{Int}, hi::Vector{Int}, adj::Vector{Int}, base::Int,
                    saved::Vector{Int}, ks, list::F) where {F}
    resize!(adj, base)
    empty!(saved)
    for k in ks
        push!(saved, lo[k], hi[k])
        lo[k] = length(adj) + 1
        list(k, adj)
        hi[k] = length(adj)
    end
end
function _restore!(lo::Vector{Int}, hi::Vector{Int}, saved::Vector{Int}, ks)
    for (t, k) in enumerate(ks)
        lo[k] = saved[2t - 1]
        hi[k] = saved[2t]
    end
end

# Workspace for _rule_sccs!.
struct _SccWork
    order::Vector{Int}
    ends::Vector{Int}
    index::Vector{Int}
    low::Vector{Int}
    pos::Vector{Int}
    onstack::Vector{Bool}
    stack::Vector{Int}
    calls::Vector{Int}
end
_SccWork(N::Int) = _SccWork(Int[], Int[], Vector{Int}(undef, N), Vector{Int}(undef, N),
                            Vector{Int}(undef, N), zeros(Bool, N), Int[], Int[])

# Strongly connected components (Tarjan's algorithm, iterative) of `g`, with
# the nodes that have `skip[v]` set left out. On return `w.order` holds the
# nodes component by component, successors first, and `w.ends` the position
# in `w.order` at which each component ends — so every prefix of `w.order`
# that stops at a component boundary is closed under the edges.
function _rule_sccs!(w::_SccWork, g::_RuleGraph, m::Int, n::Int, skip::Vector{Bool})
    index, low, pos, onstack, stack, calls = w.index, w.low, w.pos, w.onstack, w.stack, w.calls
    rowlo, rowhi, rowadj, collo, colhi, coladj = g.rowlo, g.rowhi, g.rowadj, g.collo, g.colhi, g.coladj
    fill!(index, 0)
    empty!(w.order); empty!(w.ends); empty!(stack); empty!(calls)
    counter = 0
    @inbounds for root in 1:m+n
        (skip[root] || index[root] != 0) && continue
        index[root] = low[root] = (counter += 1)
        pos[root] = root <= m ? rowlo[root] : collo[root - m]
        push!(stack, root); onstack[root] = true
        push!(calls, root)
        while !isempty(calls)
            v = calls[end]
            descended = false
            lim = v <= m ? rowhi[v] : colhi[v - m]
            while pos[v] <= lim
                k = pos[v]
                pos[v] = k + 1
                u = v <= m ? m + rowadj[k] : coladj[k]
                skip[u] && continue
                if index[u] == 0
                    index[u] = low[u] = (counter += 1)
                    pos[u] = u <= m ? rowlo[u] : collo[u - m]
                    push!(stack, u); onstack[u] = true
                    push!(calls, u)
                    descended = true
                    break
                elseif onstack[u]
                    low[v] = min(low[v], index[u])
                end
            end
            descended && continue
            pop!(calls)
            if low[v] == index[v]
                while true
                    u = pop!(stack)
                    onstack[u] = false
                    push!(w.order, u)
                    u == v && break
                end
                push!(w.ends, length(w.order))
            end
            isempty(calls) || (low[calls[end]] = min(low[calls[end]], low[v]))
        end
    end
    nothing
end

# Candidate pivots for _find_two_separation: the edges of a spanning tree of
# the support graph of M (rows and columns as vertices, nonzeros as edges).
# For a connected M, the two sides of any 2-separation are joined by a tree
# edge, and that edge is a nonzero of the rank-1 block because the other
# cross block is zero. If M is not connected, every nonzero is returned.
function _two_separation_pivots(M::Matrix{Int})::Vector{Tuple{Int,Int}}
    m, n = size(M)
    pivots = Tuple{Int,Int}[]
    seenR = falses(m)
    seenC = falses(n)
    queue = [1]                          # rows as i, columns as m + j
    seenR[1] = true
    head = 0
    @inbounds while head < length(queue)
        v = queue[head += 1]
        if v <= m
            for c in 1:n
                (seenC[c] || iszero(M[v, c])) && continue
                seenC[c] = true; push!(queue, m + c); push!(pivots, (v, c))
            end
        else
            c = v - m
            for r in 1:m
                (seenR[r] || iszero(M[r, c])) && continue
                seenR[r] = true; push!(queue, r); push!(pivots, (r, c))
            end
        end
    end
    length(queue) == m + n && return pivots
    [(i, j) for j in 1:n for i in 1:m if !iszero(M[i, j])]
end

"""
    _find_two_separation(M)

Search for a 2-separation of `M`: a split of the rows into R1 ∪ R2 and the
columns into C1 ∪ C2, each side holding at least two rows-plus-columns, with

    M[R2, C1] = 0   and   rank M[R1, C2] = 1.

Returns `(R1, C1)` as sorted index vectors, or `nothing` if `M` has no
2-separation. `M` must have entries in {-1, 0, 1}. Every 2-separation of a
connected matrix has exactly one nonzero cross block, so naming the sides so
that it is `M[R1, C2]` loses no generality.

Polynomial, O((m + n) · m · n) for a connected matrix. Fix a nonzero entry
(i0, j0) of the rank-1 block: row i0 is on side 1, column j0 on side 2.
Membership of side 1 is then closed under two single-premise rules:

  * a column on side 1 pulls in every row where it is nonzero (keeps
    M[R2, C1] = 0);
  * a row r on side 1 pulls in every column c for which the 2×2 minor on
    rows {i0, r}, columns {j0, c} is nonzero (a block with M[i0, j0] ≠ 0 has
    rank 1 iff all 2×2 minors through that entry vanish).

So the rules form a digraph on the other m+n-2 rows and columns, and the
valid choices of side 1 are exactly {i0} ∪ S for S a nonempty proper subset
closed under its edges. Such an S exists iff the digraph has more than one
strongly connected component. Only the edges of a spanning tree of the
support graph need to be tried as (i0, j0), see `_two_separation_pivots`.

Balanced splits are preferred, because they keep the recursion on the two
pieces shallow, where always peeling off a small piece would re-examine the
large remainder once per piece: for each pivot, the closed set chosen is the
union of components, in the order Tarjan's algorithm emits them, that is
nearest to half of the rows and columns, and a few pivots are compared
before settling on one.
"""
function _find_two_separation(M::Matrix{Int})::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
    m, n = size(M)
    (m + n < 4 || m < 1 || n < 1) && return nothing
    n_nodes = m + n - 2
    row_sup = [findall(!iszero, @view M[r, :]) for r in 1:m]
    col_sup = [findall(!iszero, @view M[:, c]) for c in 1:n]
    w = _SccWork(m + n)
    skip = zeros(Bool, m + n)
    # Support rule: a column points to the rows of its support. Minor rule:
    # row r points to column c when p·M[r,c] ≠ M[r,j0]·M[i0,c], which needs
    # M[r,c] ≠ 0 or M[r,j0]·M[i0,c] ≠ 0.
    g = _RuleGraph(m, n)
    _set_lists!(g.collo, g.colhi, g.coladj, (c, out) -> append!(out, col_sup[c]))

    # Most balanced closed set for one pivot: (size, R1, C1), size 0 if none.
    function best_split(i0, j0)
        p = M[i0, j0]
        _set_lists!(g.rowlo, g.rowhi, g.rowadj, function (r, out)
            q = M[r, j0]
            for c in row_sup[r]
                p * M[r, c] != M[i0, c] * q && push!(out, c)
            end
            if q != 0
                for c in row_sup[i0]
                    M[r, c] == 0 && push!(out, c)
                end
            end
        end)
        skip[i0] = skip[m + j0] = true
        _rule_sccs!(w, g, m, n, skip)
        skip[i0] = skip[m + j0] = false
        order, ends = w.order, w.ends
        length(ends) == 1 && return (0, Int[], Int[])       # strongly connected
        best = ends[1]
        for e in @view ends[1:end-1]
            abs(2e - n_nodes) < abs(2best - n_nodes) && (best = e)
        end
        R1 = [i0]; C1 = Int[]
        for v in @view order[1:best]
            v <= m ? push!(R1, v) : push!(C1, v - m)
        end
        (min(best, n_nodes - best), sort!(R1), sort!(C1))
    end

    # How balanced the split can be depends on the pivot: one inside a small
    # piece at the end of a long chain can only cut that piece off. So a few
    # pivots spread over the spanning tree are tried first and the best split
    # kept, stopping early at one with a quarter of the matrix on each side.
    pivots = _two_separation_pivots(M)
    L = length(pivots)
    L == 0 && return nothing                    # zero matrix
    tried = falses(L)
    found = (0, Int[], Int[])
    for f in (4, 2, 6, 1, 5, 3, 7)
        k = clamp((f * L) ÷ 8, 1, L)
        tried[k] && continue
        tried[k] = true
        cand = best_split(pivots[k]...)
        cand[1] > found[1] && (found = cand)
        4 * found[1] >= n_nodes && break
    end
    found[1] > 0 && return (found[2], found[3])
    for k in 1:L
        tried[k] && continue
        cand = best_split(pivots[k]...)
        cand[1] > 0 && return (cand[2], cand[3])
    end
    return nothing
end

# After _rule_sccs!: a set of nodes that is closed under the edges, has at
# least `lo` and at most `hi` nodes and satisfies `accept`, as a vector, or
# `nothing` if none is found. Prefixes of `w.order` are tried first, nearest
# to the middle of the range first. If no prefix fits, all unions of
# components are checked, provided there are at most 12 components: with
# lo = 2 and hi two less than the number of nodes, as _find_three_separation
# calls it, a miss means every prefix has 1 node or all but 1, so there are
# at most three.
function _closed_set(w::_SccWork, g::_RuleGraph, m::Int, n::Int, skip::Vector{Bool},
                     lo::Int, hi::Int, accept::H) where {H}
    order, ends = w.order, w.ends
    lo > hi && return nothing
    k = length(ends)
    k < 2 && return nothing                  # strongly connected
    if any(e -> lo <= e <= hi, ends)
        fits = [e for e in ends if lo <= e <= hi]
        for e in sort!(fits; by = e -> abs(2e - lo - hi))
            set = order[1:e]
            accept(set) && return set
        end
        return nothing
    end

    # No prefix fits. Unions of components that are not prefixes can still be
    # closed (two components with no edge between them, say).
    k > 12 && return nothing
    comp = zeros(Int, m + n)
    let c = 1
        for (pos, v) in enumerate(order)
            pos > ends[c] && (c += 1)
            comp[v] = c
        end
    end
    sizes = [ends[c] - (c == 1 ? 0 : ends[c-1]) for c in 1:k]
    succ = zeros(UInt, k)                # components each component points into
    @inbounds for v in order
        if v <= m
            for q in g.rowlo[v]:g.rowhi[v]
                u = m + g.rowadj[q]
                skip[u] || (succ[comp[v]] |= UInt(1) << (comp[u] - 1))
            end
        else
            for q in g.collo[v-m]:g.colhi[v-m]
                u = g.coladj[q]
                skip[u] || (succ[comp[v]] |= UInt(1) << (comp[u] - 1))
            end
        end
    end
    for mask in UInt(1):(UInt(1) << k) - UInt(2)
        total = 0; closed = true
        for c in 1:k
            (mask >> (c - 1)) & 1 == 1 || continue
            total += sizes[c]
            succ[c] & ~mask == 0 || (closed = false; break)
        end
        (closed && lo <= total <= hi) || continue
        set = [v for v in order if (mask >> (comp[v] - 1)) & 1 == 1]
        accept(set) && return set
    end
    nothing
end

# Spanning forest of the bipartite graph on the rows other than `i0` and the
# columns other than `j0` of an m×n matrix whose edges are the pairs (r, c)
# with `edge(r, c)`. Edges listed in `preferred` are taken first. Returns the
# forest edges and the component of every row and of every column, as the
# representative node of a union-find structure (rows as i, columns as
# m + j).
function _rule_forest(m::Int, n::Int, i0::Int, j0::Int, edge::F,
                      preferred::Vector{Tuple{Int,Int}}) where {F}
    parent = collect(1:m+n)
    function find(x)
        @inbounds while parent[x] != x
            parent[x] = parent[parent[x]]
            x = parent[x]
        end
        x
    end
    forest = Tuple{Int,Int}[]
    function join!(r, c)
        (r == i0 || c == j0 || !edge(r, c)) && return
        a = find(r); b = find(m + c)
        a == b && return
        @inbounds parent[a] = b
        push!(forest, (r, c))
    end
    for (r, c) in preferred
        join!(r, c)
    end
    for c in 1:n, r in 1:m
        join!(r, c)
    end
    forest, [find(r) for r in 1:m], [find(m + c) for c in 1:n]
end

# The elements of v in the order 1, 1 + s, 1 + 2s, … (mod length(v)) for a
# stride s near length(v)/φ coprime to it, so that every stretch of the order
# is spread evenly over v. Used for the pivots of _find_three_separation: any
# tree edge that crosses the separation will do, but in breadth-first order
# the crossing edges come in runs (the neighbours of one row or column,
# mostly on the far side), and taken in that order a TU matrix could spend
# most of the search on the edges before the first run.
function _spread(v::Vector{T}) where {T}
    L = length(v)
    s = max(1, round(Int, L * 0.6180339887))
    while gcd(s, L) != 1
        s += 1
    end
    T[v[mod1(1 + (k - 1) * s, L)] for k in 1:L]
end

"""
    _find_three_separation(M; accept = (R1, C1) -> true)

Search for a 3-separation of `M`: a split of the rows into R1 ∪ R2 and the
columns into C1 ∪ C2, each side holding at least four rows-plus-columns, with

    rank M[R1, C2] + rank M[R2, C1] = 2.

Returns `(R1, C1)` as sorted index vectors, or `nothing` if there is none.
`M` must have entries in {-1, 0, 1}, be connected and have no 2-separation
(so the rank sum of a split with four elements on each side is never less
than 2).

With `accept`, only splits for which `accept(R1, C1)` holds are returned.
The search then stays sound but is no longer exhaustive: for each choice of
fixed elements only some of the closed sets are offered to `accept`.

`give_up(t)` is called when the first `t` choices of (i1, j1) have given no
separation, and the search ends with `nothing` if it returns `true`. The
caller uses it to stop once it has learnt by other means that `M` is not TU
(see `_pivot_probe`); `nothing` then no longer means that there is no
separation.

Write B = M[R1, C2] and C = M[R2, C1]. The sides can be named so that B
contains an edge (i1, j1) of a spanning tree of the support graph, because
some tree edge joins the two sides. Two kinds of split remain.

**rank B = rank C = 1.** Fix also a nonzero (i2, j2) of C. A block with a
nonzero entry has rank 1 iff every 2×2 minor through that entry vanishes, so

  * a row r on side 1 pulls in every column c whose minor with (i1, j1) is
    nonzero (keeps rank B = 1);
  * a column c on side 1 pulls in every row r whose minor with (i2, j2) is
    nonzero (keeps rank C = 1).

**rank B = 2, C = 0.** Fix also (i2, j2) with rows i1, i2 and columns j1, j2
forming a nonsingular 2×2 block of B; one exists for every nonzero (i1, j1)
of a rank-2 block. A block containing a nonsingular 2×2 block has rank 2 iff
every 3×3 minor containing it vanishes, so

  * a row r on side 1 pulls in every column c whose 3×3 minor with the block
    is nonzero (keeps rank B = 2);
  * a column c on side 1 pulls in every row where it is nonzero (keeps C = 0).

Either way the rules have a single premise each and form a digraph on the
rows and columns other than the four fixed ones; the rules never involve a
fixed row or column. The admissible sides are the two fixed elements of side
1 together with a set that is closed under the edges, holding at least 2 and
at most m + n - 6 nodes.

Not every (i2, j2) has to be tried. Take the graph on the rows other than i1
and the columns other than j1 whose edges are the nonzeros of M that cannot
lie in B (first kind: B is rank 1 through (i1, j1), so its nonzeros (r, c)
have M[r, j1] ≠ 0, M[i1, c] ≠ 0 and a vanishing minor), or the nonzeros of M
that stay nonzero in the Schur complement of (i1, j1) (second kind: these
cannot lie in C, which is zero). An edge of this graph that joins the two
sides is then a valid (i2, j2), and if one does, so does an edge of any
spanning forest. Otherwise every component lies on one side, and (i2, j2)
is one of the remaining candidates that join two components — few, as they
all sit in rows that are nonzero in column j1 and columns that are nonzero
in row i1. That leaves about m + n candidates per (i1, j1) and
O((m + n)² · m · n) work in all, where trying every candidate
(`exhaustive = true`, kept for cross-checking) is O((m + n) · (m·n)²).

The forest is built from the spanning tree's own edges where possible, and a
candidate (i2, j2) that is a tree edge tried before (i1, j1) is skipped: with
the two exchanged it describes the same pair of fixed entries, which the
earlier pass then covers, or defers in turn to a still earlier one. That
halves the work when there is no separation.
"""
function _find_three_separation(M::Matrix{Int}; accept::A = (R1, C1) -> true,
                                exhaustive::Bool = false, give_up::G = t -> false
                                )::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}} where {A, G}
    m, n = size(M)
    (m + n < 8 || m < 2 || n < 2) && return nothing
    N = m + n
    w = _SccWork(N)
    skip = zeros(Bool, N)
    row_sup = [findall(!iszero, @view M[r, :]) for r in 1:m]
    col_sup = [findall(!iszero, @view M[:, c]) for c in 1:n]
    hi = N - 6                               # nodes: N - 4; at least 2 stay out
    rows_of(set) = [v for v in set if v <= m]
    cols_of(set) = [v - m for v in set if v > m]

    # The rules are written out as adjacency lists. A rule between row r and
    # column c can only fire where an entry is nonzero in row r or in the
    # fixed row, and in column c or in the fixed column, so a list is built
    # from the supports of the two, in time proportional to their sizes. The
    # lists that depend on (i2, j2) are mostly plain supports, which do not:
    # only those of the few rows or columns that meet the support of the
    # fixed column or row differ, and each search overrides just those.
    g1 = _RuleGraph(m, n)                    # rank B = rank C = 1
    g2 = _RuleGraph(m, n)                    # rank B = 2, C = 0
    S = Matrix{Int}(undef, m, n)             # Schur complement of (i1, j1), times p
    S_sup = [Int[] for _ in 1:m]             # supports of its rows
    saved = Int[]
    S_col = Int[]                            # support of column j2 of S

    # Column rules of both kinds start from the column supports: in the
    # second kind that is the whole rule, in the first kind it is the rule
    # for the columns that are zero in row i2.
    for g in (g1, g2)
        _set_lists!(g.collo, g.colhi, g.coladj, (c, out) -> append!(out, col_sup[c]))
    end
    col_base = length(g1.coladj)

    pivots = _spread(_two_separation_pivots(M))
    turn = zeros(Int, m, n)                  # position of each pivot in the order tried
    for (t, (i, j)) in enumerate(pivots)
        turn[i, j] = t
    end
    # A candidate that had its own turn as (i1, j1) before t1 is skipped.
    done_before(i2, j2, t1) = !exhaustive && 0 < turn[i2, j2] < t1

    @inbounds for (t1, (i1, j1)) in enumerate(pivots)
        give_up(t1 - 1) && return nothing
        p = M[i1, j1]

        # ── rank B = rank C = 1: (i2, j2) a nonzero of C, i2 on side 2, j2 on
        # side 1.
        # Row rule, which depends on (i1, j1) only: row r points to column c
        # when p·M[r,c] ≠ M[r,j1]·M[i1,c].
        _set_lists!(g1.rowlo, g1.rowhi, g1.rowadj, function (r, out)
            a = M[r, j1]
            for c in row_sup[r]
                p * M[r, c] != a * M[i1, c] && push!(out, c)
            end
            if a != 0
                for c in row_sup[i1]
                    M[r, c] == 0 && push!(out, c)
                end
            end
        end)

        seeds = if exhaustive
            [(i, j) for j in 1:n for i in 1:m if i != i1 && j != j1 && M[i, j] != 0]
        else
            in_B = (r, c) -> M[r, j1] != 0 && M[i1, c] != 0 && p * M[r, c] == M[r, j1] * M[i1, c]
            forest, rcomp, ccomp = _rule_forest(m, n, i1, j1,
                                                (r, c) -> M[r, c] != 0 && !in_B(r, c), pivots)
            for c in 1:n, r in 1:m
                (r == i1 || c == j1 || M[r, c] == 0 || rcomp[r] == ccomp[c]) && continue
                in_B(r, c) && push!(forest, (r, c))
            end
            forest
        end
        for (i2, j2) in seeds
            done_before(i2, j2, t1) && continue
            q = M[i2, j2]
            # Column rule: column c points to row r when
            # q·M[r,c] ≠ M[r,j2]·M[i2,c] — the support of column c unless
            # M[i2,c] ≠ 0.
            _override!(g1.collo, g1.colhi, g1.coladj, col_base, saved, row_sup[i2],
                       function (c, out)
                b = M[i2, c]
                for r in col_sup[c]
                    q * M[r, c] != M[r, j2] * b && push!(out, r)
                end
                for r in col_sup[j2]
                    M[r, c] == 0 && push!(out, r)
                end
            end)

            skip[i1] = skip[i2] = skip[m + j1] = skip[m + j2] = true
            _rule_sccs!(w, g1, m, n, skip)
            set = nothing
            if length(w.ends) >= 2               # not strongly connected
                side = set -> (sort!([i1; rows_of(set)]), sort!([j2; cols_of(set)]))
                set = _closed_set(w, g1, m, n, skip, 2, hi, set -> accept(side(set)...))
                set !== nothing && return side(set)
            end
            skip[i1] = skip[i2] = skip[m + j1] = skip[m + j2] = false
            _restore!(g1.collo, g1.colhi, saved, row_sup[i2])
        end

        # ── rank B = 2, C = 0: rows i1, i2 on side 1, columns j1, j2 on side 2.
        # The 3×3 minor on rows i1, i2, r and columns j1, j2, c is, up to the
        # factor p, the 2×2 minor on rows i2, r and columns j2, c of the
        # Schur complement S of (i1, j1). Row i1 and column j1 of S are zero.
        for r in 1:m
            empty!(S_sup[r])
        end
        for c in 1:n
            t = M[i1, c]
            for r in 1:m
                x = p * M[r, c] - M[r, j1] * t
                S[r, c] = x
                x != 0 && push!(S_sup[r], c)
            end
        end
        # Row rule for the rows that are zero in column j2 of S.
        _set_lists!(g2.rowlo, g2.rowhi, g2.rowadj, (r, out) -> append!(out, S_sup[r]))
        row_base = length(g2.rowadj)

        seeds = if exhaustive
            [(i, j) for j in 1:n for i in 1:m if i != i1 && j != j1 && S[i, j] != 0]
        else
            forest, rcomp, ccomp = _rule_forest(m, n, i1, j1,
                                                (r, c) -> M[r, c] != 0 && S[r, c] != 0, pivots)
            for c in 1:n, r in 1:m
                (r == i1 || c == j1 || M[r, c] != 0 || rcomp[r] == ccomp[c]) && continue
                S[r, c] != 0 && push!(forest, (r, c))
            end
            forest
        end
        for (i2, j2) in seeds
            done_before(i2, j2, t1) && continue
            x = S[i2, j2]
            # Row rule: row r points to column c when
            # x·S[r,c] ≠ S[r,j2]·S[i2,c] — the support of row r of S unless
            # S[r,j2] ≠ 0.
            empty!(S_col)
            for r in 1:m
                S[r, j2] != 0 && push!(S_col, r)
            end
            _override!(g2.rowlo, g2.rowhi, g2.rowadj, row_base, saved, S_col,
                       function (r, out)
                a = S[r, j2]
                for c in S_sup[r]
                    x * S[r, c] != a * S[i2, c] && push!(out, c)
                end
                for c in S_sup[i2]
                    S[r, c] == 0 && push!(out, c)
                end
            end)

            skip[i1] = skip[i2] = skip[m + j1] = skip[m + j2] = true
            _rule_sccs!(w, g2, m, n, skip)
            set = nothing
            if length(w.ends) >= 2               # not strongly connected
                side = set -> (sort!([i1; i2; rows_of(set)]), sort!(cols_of(set)))
                set = _closed_set(w, g2, m, n, skip, 2, hi, set -> accept(side(set)...))
                set !== nothing && return side(set)
            end
            skip[i1] = skip[i2] = skip[m + j1] = skip[m + j2] = false
            _restore!(g2.rowlo, g2.rowhi, saved, S_col)
        end
    end
    return nothing
end
