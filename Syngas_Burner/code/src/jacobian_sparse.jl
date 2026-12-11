# Colored sparse forward-mode AD for Stages 2–5 (guide §9.5, decision 3). The structural superset of §9.5: every row depends
# only on the unknowns of the cells in the 5 × 5 block centred on its cell (a u row: the union of the blocks of the two cells
# it separates, 5 × 6; a v row likewise 6 × 5). Two unknowns can then share a row only if their cells are within 5 cells of each
# other in both directions, so the colouring by (i mod 6, j mod 6, slot of the unknown in its cell) is a valid column colouring
# of the superset (36 × 11 = 396 colours) without building it. A probe evaluates the compressed Jacobian at random states
# with that colouring and keeps the nonzero entries (the "tight" pattern, verified against dense AD on T12x16, G2.3); the
# production Jacobian is coloured greedily on the tight pattern (SparseMatrixColorings) and evaluated in chunks of directions,
# threaded over chunks, 12 directions per chunk. The width is a parameter (`nd`); the chunk size changes how many directions
# one dual evaluation carries, not the arithmetic of any one partial (test/runtests.jl: bit-identical Jacobians for 12 and 5).
# Narrower chunks to fill more threads were tried and measured slower (operator, 2026-11-11, run m0x2c: M0×2, 20 threads,
# width 7 in 20 chunks 45–49 s against 40–41 s for width 12 in 12 chunks): every chunk is a full sweep of the mesh, so more
# concurrent sweeps add work and contend for memory bandwidth instead of dividing it.

struct JacTag end

const _NSLOT = 11      # p, u_N, v_E, T, ℓ_k, ℓ_ω, ℓ_Y (5)

"Slot (1…11) of global unknown k of a 2D layout, and its cell."
function unknown_slot(ly::Layout, k::Int)
    c = searchsortedlast(ly.off, k - 1)
    k == p_idx(ly, c) && return 1, c
    k == uN_idx(ly, c) && return 2, c
    k == vE_idx(ly, c) && return 3, c
    k == T_idx(ly, c) && return 4, c
    k == lk_idx(ly, c) && return 5, c
    k == lw_idx(ly, c) && return 6, c
    return 6 + (k - lw_idx(ly, c)), c
end

"The geometric colouring of the superset (guide §9.5): colour = slot + 11 ((i mod 6) + 6 (j mod 6))."
function superset_colors(ly::Layout)
    col = zeros(Int, ly.N)
    for k in 1:ly.N
        s, c = unknown_slot(ly, k)
        col[k] = s + _NSLOT * (mod(ly.cell_i[c], 6) + 6 * mod(ly.cell_j[c], 6))
    end
    return col
end

"Rows whose superset block contains cell (ic, jc) (the candidate rows of a column of that cell)."
function superset_rows(ly::Layout, ic::Int, jc::Int)
    rows = Int[]
    for jj in jc-3:jc+3, ii in ic-3:ic+3
        (1 <= ii <= ly.nr && 1 <= jj <= ly.nz) || continue
        c = ly.cell_id[ii, jj]; c == 0 && continue
        if abs(ii - ic) <= 2 && abs(jj - jc) <= 2
            push!(rows, p_idx(ly, c), lk_idx(ly, c), lw_idx(ly, c))
            ly.has_T && push!(rows, T_idx(ly, c))
            for q in 1:ly.nspec
                push!(rows, lY_idx(ly, c, q))
            end
        end
        k = uN_idx(ly, c)
        (k > 0 && abs(ii - ic) <= 2 && jj - 2 <= jc <= jj + 3) && push!(rows, k)
        k = vE_idx(ly, c)
        (k > 0 && ii - 2 <= ic <= ii + 3 && abs(jj - jc) <= 2) && push!(rows, k)
    end
    return rows
end

"Compressed Jacobian columns for the colours `cs` (≤ ND, default 12): F's partials, one direction per colour."
compressed_eval(f!, u::Vector{Float64}, colors::Vector{Int}, cs::Vector{Int}) = compressed_eval(f!, u, colors, cs, Val(12))

function compressed_eval(f!, u::Vector{Float64}, colors::Vector{Int}, cs::Vector{Int}, ::Val{ND}) where {ND}
    n = length(u)
    pos = Dict(c => k for (k, c) in enumerate(cs))
    x = Vector{ForwardDiff.Dual{JacTag,Float64,ND}}(undef, n)
    for j in 1:n
        k = get(pos, colors[j], 0)
        x[j] = ForwardDiff.Dual{JacTag}(u[j], ntuple(q -> q == k ? 1.0 : 0.0, ND))
    end
    Fd = similar(x)
    f!(Fd, x)
    return Fd
end

"""
    probe_pattern(f!, ly, states) -> SparseMatrixCSC (pattern, values 1)

The union over `states` of the nonzero entries of the Jacobian, from compressed evaluations with the superset colouring.
"""
function probe_pattern(f!, ly::Layout, states::Vector{Vector{Float64}})
    col = superset_colors(ly)
    ncol = maximum(col)
    chunks = [collect(c:min(c + 11, ncol)) for c in 1:12:ncol]
    candcell = [superset_rows(ly, ly.cell_i[c], ly.cell_j[c]) for c in 1:ly.ncell]
    cellof = [unknown_slot(ly, k)[2] for k in 1:ly.N]
    Is = Int[]; Js = Int[]
    lk = ReentrantLock()
    for u in states
        hits = [Int[] for _ in 1:ly.N]
        Threads.@threads for ch in chunks
            Fd = compressed_eval(f!, u, col, ch)
            probe_hits!(hits, Fd, ch, col, candcell, cellof)
        end
        for j in 1:ly.N, i in hits[j]
            push!(Is, i); push!(Js, j)
        end
    end
    S = sparse(Is, Js, ones(length(Is)), ly.N, ly.N, (a, b) -> 1.0)
    return S
end

"The nonzero partials of one chunk (a function barrier, as `scatter_partials!`)."
function probe_hits!(hits::Vector{Vector{Int}}, Fd::Vector{<:ForwardDiff.Dual}, ch::Vector{Int}, col::Vector{Int},
                     candcell::Vector{Vector{Int}}, cellof::Vector{Int})
    pos = Dict(c => k for (k, c) in enumerate(ch))
    for j in eachindex(hits)
        k = get(pos, col[j], 0); k == 0 && continue
        for i in candcell[cellof[j]]
            ForwardDiff.partials(Fd[i])[k] != 0 && push!(hits[j], i)
        end
    end
    return nothing
end

mutable struct SparseADJacobian
    f!::Any
    pattern::SparseMatrixCSC{Float64,Int}
    colors::Vector{Int}
    ncolors::Int
    chunks::Vector{Vector{Int}}
    bycolor::Vector{Vector{Tuple{Int,Int}}}     # per colour: (position in nzval, row)
    t_build::Float64
    nd::Int                                     # directions per chunk (the dual width)
end

make_chunks(ncol::Int, nd::Int) = [collect(c:min(c + nd - 1, ncol)) for c in 1:nd:ncol]

"""
    SparseADJacobian(jp; nprobe = 2, seed = 1, nd = 12)

Probe the tight pattern at `nprobe` random perturbations of the initial state (f_β* forced onto its χ_k > 0 branch so that
its dependencies appear), colour it greedily, and prepare the compressed evaluation.
"""
function SparseADJacobian(jp; nprobe::Int = 2, seed::Int = 1, states = nothing, nd::Int = 12)
    t0 = time()
    ly = jp.ly
    f! = (F, x) -> residual!(jp, F, x)
    probe = (F, x) -> residual!(jp, F, x; pseudo = true, probe = true)
    u0 = jet_initial(jp)
    sts = states === nothing ? [u0 .* (1 .+ 0.05 .* randn(MersenneTwister(seed + s), length(u0))) .+
                                0.01 .* randn(MersenneTwister(100 + seed + s), length(u0)) for s in 1:nprobe] : states
    act = jp.ptc_active
    act || ptc_on!(jp, u0, 1.0)                          # the pseudo-time terms add only diagonal-block entries
    S = probe_pattern(probe, ly, sts)
    act || ptc_off!(jp)
    res = SparseMatrixColorings.coloring(S, SparseMatrixColorings.ColoringProblem(; structure = :nonsymmetric, partition = :column),
                                         SparseMatrixColorings.GreedyColoringAlgorithm())
    colors = SparseMatrixColorings.column_colors(res)
    ncol = maximum(colors)
    bycolor = [Tuple{Int,Int}[] for _ in 1:ncol]
    for j in 1:ly.N, p in nzrange(S, j)
        push!(bycolor[colors[j]], (p, S.rowval[p]))
    end
    return SparseADJacobian(f!, S, colors, ncol, make_chunks(ncol, nd), bycolor, time() - t0, nd)
end

"The Jacobian at u (values on the tight pattern), compressed AD threaded over chunks of J.nd colours."
function (J::SparseADJacobian)(u::Vector{Float64})
    A = copy(J.pattern)
    vnd = Val(J.nd)
    Threads.@threads for ch in J.chunks
        Fd = compressed_eval(J.f!, u, J.colors, ch, vnd)
        scatter_partials!(A.nzval, Fd, ch, J.bycolor)
    end
    return A
end

"A function barrier (2026-11-19): Fd's type is known only at run time in the threaded loop, so scattering its partials there
was a runtime dispatch per Jacobian entry."
function scatter_partials!(nz::Vector{Float64}, Fd::Vector{<:ForwardDiff.Dual}, ch::Vector{Int}, bycolor::Vector{Vector{Tuple{Int,Int}}})
    for (k, c) in enumerate(ch)
        for (p, i) in bycolor[c]
            nz[p] = ForwardDiff.partials(Fd[i])[k]
        end
    end
    return nothing
end

"The same pattern and colouring for another problem on the same mesh (switches change no dependency outside the probed pattern)."
SparseADJacobian(jp, base::SparseADJacobian) =
    SparseADJacobian((F, x) -> residual!(jp, F, x), base.pattern, base.colors, base.ncolors, base.chunks, base.bycolor, 0.0, base.nd)

"The same pattern and colouring with another chunk width (the test of the chunk size)."
with_chunk_width(J::SparseADJacobian, nd::Int) =
    SparseADJacobian(J.f!, J.pattern, J.colors, J.ncolors, make_chunks(J.ncolors, nd), J.bycolor, 0.0, nd)

"Smallest over the columns of max |entry| (G2.9: no column may have max |entry| < 1e-300)."
function min_column_max(A::SparseMatrixCSC)
    m = Inf
    for j in 1:size(A, 2)
        cm = 0.0
        for p in nzrange(A, j)
            cm = max(cm, abs(A.nzval[p]))
        end
        m = min(m, cm)
    end
    return m
end
