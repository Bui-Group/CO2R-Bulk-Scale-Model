# Stage 4 linear algebra: exact Newton with the local cells condensed (guide 14.6, the nested option; 9.10).
# Each local cell's Jacobian is computed by coloured forward-mode AD of its own residual (the Stage-1 function) with
# respect to its unknowns and its interface (φ_Cu, φ_Al, T); its interior is eliminated exactly by a Schur complement
# onto the interface, leaving a global system of sheet and connector potentials, temperatures, E_cell and I_cell.
# The Newton iterates are those of the monolithic system (the elimination is exact linear algebra), so the kernel is
# the affine-covariant NLEQ-ERR of newton.jl with this solver in place of the monolithic LU.

using SparseArrays, LinearAlgebra

struct S4Tag end
const S4CHUNK = 12

"Pattern of a rectangular map f!(R, x) (m outputs, n inputs) by unit-seed probing at several states."
function probe_rect(f!::Function, states::Vector{Vector{Float64}}, m::Int, n::Int)
    I = Int[]; J = Int[]
    D = ForwardDiff.Dual{S4Tag,Float64,S4CHUNK}
    xd = Vector{D}(undef, n); Rd = Vector{D}(undef, m)
    for x in states
        for j0 in 1:S4CHUNK:n
            for j in 1:n
                xd[j] = D(x[j], ForwardDiff.Partials(ntuple(k -> (j == j0 + k - 1) ? 1.0 : 0.0, S4CHUNK)))
            end
            f!(Rd, xd)
            kmax = min(S4CHUNK, n - j0 + 1)
            for i in 1:m, k in 1:kmax
                ForwardDiff.partials(Rd[i])[k] != 0.0 && (push!(I, i); push!(J, j0 + k - 1))
            end
        end
    end
    for i in 1:min(m, n); push!(I, i); push!(J, i); end
    return sparse(I, J, ones(length(I)), m, n, (a, b) -> 1.0)
end

"Plan of the local cells' Jacobian: pattern, colouring, and the maps into the condensed blocks."
struct ColPlan
    S::SparseMatrixCSC{Float64,Int}
    colors::Vector{Int}; ncolors::Int
    Aii::SparseMatrixCSC{Float64,Int}       # interior pattern (n1 × n1)
    kind::Vector{Int8}                      # per nz of S: 1 Aii, 2 Aib, 3 q-row on interior, 4 q-row on T, 0 none
    pos::Vector{Int}                        # position in Aii.nzval, or (row, col) packed for Aib
    rowv::Vector{Int}; colv::Vector{Int}
end

function col_plan(M::Model3D, w0::Vector{Float64})
    n1 = M.n1; nn = M.mesh.nn; m = n1 + nn; n = n1 + 3
    ctx = M.ctxs[1]
    f!(R, x) = col_eval!(R, x, ctx, M)
    pert(s) = [w0[j] + 1e-3 * sin(s * j + 0.3) * max(abs(w0[j]), 1e-2) for j in 1:n]
    S = probe_rect(f!, [pert(1.7), pert(2.9)], m, n)
    colors, nc = color_columns(S)
    rv = rowvals(S)
    Ii = Int[]; Ji = Int[]
    for j in 1:n1, p in nzrange(S, j)
        rv[p] <= n1 && (push!(Ii, rv[p]); push!(Ji, j))
    end
    Aii = sparse(Ii, Ji, ones(length(Ii)), n1, n1)
    kind = zeros(Int8, nnz(S)); pos = zeros(Int, nnz(S)); rowv = zeros(Int, nnz(S)); colv = zeros(Int, nnz(S))
    for j in 1:n, p in nzrange(S, j)
        i = rv[p]; rowv[p] = i; colv[p] = j
        if i <= n1 && j <= n1
            kind[p] = 1
            r = nzrange(Aii, j); q = searchsortedfirst(view(rowvals(Aii), r), i)
            pos[p] = r[q]
        elseif i <= n1
            kind[p] = 2
        elseif j <= n1
            kind[p] = 3
        elseif j == n1 + 3
            kind[p] = 4
        end
    end
    return ColPlan(S, colors, nc, Aii, kind, pos, rowv, colv)
end

"Per-thread work arrays for the local cells."
struct ColWork
    xd::Vector{ForwardDiff.Dual{S4Tag,Float64,S4CHUNK}}
    Rd::Vector{ForwardDiff.Dual{S4Tag,Float64,S4CHUNK}}
    w::Vector{Float64}
    Aii::SparseMatrixCSC{Float64,Int}
    Aib::Matrix{Float64}
    y::Vector{Float64}; b::Vector{Float64}
end

mutable struct S4Solver
    M::Model3D
    cplans::Dict{Tuple{Symbol,Bool},ColPlan}
    gplans::Dict{Tuple{Symbol,Symbol,Bool},JacPlan}
    lus::Vector{Any}                        # UMFPACK factorisation of each local cell's interior
    lukey::Vector{Tuple{Symbol,Bool}}
    Z::Vector{Matrix{Float64}}              # A_ii⁻¹ A_ib (n1 × 3)
    qw::Vector{Vector{Float64}}             # heat row on the interior (Σ over nodes)
    qT::Vector{Float64}
    glu::Any                                # factorisation of the condensed global matrix
    work::Vector{ColWork}
    jout::Vector{Float64}; qout::Vector{Float64}
    stats::NewtonStats
    t_cols::Float64; t_glob::Float64
end

function S4Solver(M::Model3D)
    nt = Threads.maxthreadid()
    n1 = M.n1; nn = M.mesh.nn
    D = ForwardDiff.Dual{S4Tag,Float64,S4CHUNK}
    work = [ColWork(Vector{D}(undef, n1 + 3), Vector{D}(undef, n1 + nn), zeros(n1 + 3), spzeros(n1, n1), zeros(n1, 3),
                    zeros(n1), zeros(n1)) for _ in 1:nt]
    return S4Solver(M, Dict{Tuple{Symbol,Bool},ColPlan}(), Dict{Tuple{Symbol,Symbol,Bool},JacPlan}(),
                    Any[nothing for _ in 1:M.ncol], [(:none, false) for _ in 1:M.ncol],
                    [zeros(n1, 3) for _ in 1:M.ncol], [zeros(n1) for _ in 1:M.ncol], zeros(M.ncol), nothing, work,
                    zeros(M.ncol), zeros(M.ncol), NewtonStats(0, 0), 0.0, 0.0)
end

"The global rows as a function of the global unknowns only (for the coloured AD of the global block)."
function global_f(M::Model3D)
    return (Fg, g) -> (fill!(Fg, zero(eltype(Fg))); global_rows!(Fg, g, M); Fg)
end

function gplan_for!(S::S4Solver, u::Vector{Float64})
    M = S.M
    key = (M.mode == CV_CH ? :cv : :current, M.kin, M.pin)
    get!(S.gplans, key) do
        g0 = u[M.G0+1:M.n]; ng = length(g0)
        pert(s) = [g0[j] + 1e-3 * sin(s * j + 0.3) * max(abs(g0[j]), 1e-2) for j in 1:ng]
        save = (M.dt, M.a, copy(M.Tn), copy(M.Tnm1))
        M.dt = 1.0; M.a = (1.5, -2.0, 0.5)
        M.nT > 0 && (M.Tn .= view(u, M.iT0+1:M.iT0+M.nT); M.Tnm1 .= M.Tn)
        p = jac_plan(global_f(M), [pert(1.7), pert(2.9)], ng)
        M.dt, M.a = save[1], save[2]; M.Tn .= save[3]; M.Tnm1 .= save[4]
        p
    end
end

function cplan_for!(S::S4Solver, u::Vector{Float64})
    M = S.M
    key = (M.kin, M.pin)
    get!(S.cplans, key) do
        w = zeros(M.n1 + 3); col_ext!(w, u, M, 1)
        c = M.ctxs[1]
        save = (c.dt, c.a, copy(c.Sn), copy(c.Snm1))
        c.dt = 1.0; c.a = (1.5, -2.0, 0.5); S0 = storage(c, view(w, 1:M.n1)); c.Sn .= S0; c.Snm1 .= S0
        p = col_plan(M, w)
        c.dt, c.a = save[1], save[2]; c.Sn .= save[3]; c.Snm1 .= save[4]
        p
    end
end

"""Factorise at u: every local cell's AD Jacobian and its condensation, the global AD Jacobian plus the Schur
blocks, the global LU. Returns F(u) (the residual from the same evaluations)."""
function factor3d!(S::S4Solver, F::Vector{Float64}, u::Vector{Float64})
    M = S.M
    n1 = M.n1; nn = M.mesh.nn
    cp = cplan_for!(S, u); gp = gplan_for!(S, u)
    key = (M.kin, M.pin)
    iapp = M.ctxs[1].ly.iapp
    D = ForwardDiff.Dual{S4Tag,Float64,S4CHUNK}
    t0 = time()
    failed = Threads.Atomic{Bool}(false)
    Threads.@threads :static for k in 1:M.ncol
        W = S.work[Threads.threadid()]
        w = W.w; col_ext!(w, u, M, k)
        Aii = W.Aii
        if size(Aii) != size(cp.Aii) || nnz(Aii) != nnz(cp.Aii) || rowvals(Aii) != rowvals(cp.Aii)
            W2 = ColWork(W.xd, W.Rd, W.w, copy(cp.Aii), W.Aib, W.y, W.b)
            S.work[Threads.threadid()] = W2; W = W2; Aii = W.Aii
        end
        nz = nonzeros(Aii); fill!(nz, 0.0); fill!(W.Aib, 0.0)
        qw = S.qw[k]; fill!(qw, 0.0); qT = 0.0
        ctx = M.ctxs[k]
        for c0 in 1:S4CHUNK:cp.ncolors
            for j in 1:n1+3
                kk = cp.colors[j] - c0 + 1
                W.xd[j] = D(w[j], ForwardDiff.Partials(ntuple(m -> m == kk ? 1.0 : 0.0, S4CHUNK)))
            end
            col_eval!(W.Rd, W.xd, ctx, M)
            if c0 == 1
                off = (k - 1) * n1
                @inbounds for j in 1:n1
                    F[off+j] = ForwardDiff.value(W.Rd[j])
                end
                S.jout[k] = w[iapp]
                S.qout[k] = sum(ForwardDiff.value(W.Rd[n1+i]) for i in 1:nn)
            end
            @inbounds for j in 1:n1+3
                kk = cp.colors[j] - c0 + 1
                (1 <= kk <= S4CHUNK) || continue
                for p in nzrange(cp.S, j)
                    v = ForwardDiff.partials(W.Rd[cp.rowv[p]])[kk]
                    kd = cp.kind[p]
                    if kd == 1
                        nz[cp.pos[p]] = v
                    elseif kd == 2
                        W.Aib[cp.rowv[p], j-n1] = v
                    elseif kd == 3
                        qw[j] += v
                    elseif kd == 4
                        qT += v
                    end
                end
            end
        end
        if M.pin || M.thermal === :off
            fill!(qw, 0.0); qT = 0.0
        end
        S.qT[k] = qT
        try
            if S.lukey[k] == key && S.lus[k] !== nothing
                lu!(S.lus[k], Aii)
            else
                S.lus[k] = lu(Aii); S.lukey[k] = key
            end
        catch
            failed[] = true
            continue
        end
        Z = S.Z[k]
        for c in 1:3
            if any(!=(0.0), view(W.Aib, :, c))
                ldiv!(view(Z, :, c), S.lus[k], W.Aib[:, c])
            else
                fill!(view(Z, :, c), 0.0)
            end
        end
    end
    failed[] && return false
    S.t_cols += time() - t0
    t1 = time()
    # global block: coloured AD of the global rows, then the Schur blocks of every local cell
    ng = M.n - M.G0
    Jg = copy(gp.S); Fg = zeros(ng)
    jacobian!(Jg, Fg, global_f(M), u[M.G0+1:M.n], gp)
    Ii = Int[]; Jj = Int[]; Vv = Float64[]
    sizehint!(Ii, 9 * M.ncol); sizehint!(Jj, 9 * M.ncol); sizehint!(Vv, 9 * M.ncol)
    Fgl = view(F, M.G0+1:M.n); Fgl .= Fg
    for k in 1:M.ncol
        A = M.cols[k].area
        b = (bCu(M, k), bAl(M, k), bT(M, k))
        Z = S.Z[k]; qw = S.qw[k]
        zq = (dot(qw, view(Z, :, 1)), dot(qw, view(Z, :, 2)), dot(qw, view(Z, :, 3)))
        for c in 1:3
            b[c] == 0 && continue
            s1 = A * Z[iapp, c]                                        # Cu row: -A i_app
            s2 = -A * Z[iapp, c]                                       # Al row: +A i_app
            s3 = A * zq[c] + (c == 3 ? -A * S.qT[k] : 0.0)            # T row: -A q
            b[1] != 0 && (push!(Ii, b[1] - M.G0); push!(Jj, b[c] - M.G0); push!(Vv, s1))
            push!(Ii, b[2] - M.G0); push!(Jj, b[c] - M.G0); push!(Vv, s2)
            b[3] != 0 && (push!(Ii, b[3] - M.G0); push!(Jj, b[c] - M.G0); push!(Vv, s3))
        end
        # residual outputs
        b[1] != 0 && (F[b[1]] -= A * S.jout[k])
        F[b[2]] += A * S.jout[k]
        (b[3] != 0 && !M.pin) && (F[b[3]] -= A * S.qout[k])
    end
    Jtot = Jg + sparse(Ii, Jj, Vv, ng, ng)
    S.glu = try
        SCHUR_FACTORIZE[](Jtot)        # UMFPACK by default; Pardiso when a driver sets the Stage-3 hook (cvfe2d.jl)
    catch
        return false
    end
    S.t_glob += time() - t1
    return true
end

"Solve J x = b with the live factorisations (condensed cells, global LU), b and x of full length."
function lsolve3d!(S::S4Solver, x::Vector{Float64}, b::Vector{Float64})
    M = S.M; n1 = M.n1
    iapp = M.ctxs[1].ly.iapp
    d = zeros(3, M.ncol)
    Threads.@threads :static for k in 1:M.ncol
        off = (k - 1) * n1
        y = view(x, off+1:off+n1)
        ldiv!(y, S.lus[k], b[off+1:off+n1])
        A = M.cols[k].area
        d[1, k] = -A * y[iapp]; d[2, k] = A * y[iapp]; d[3, k] = -A * dot(S.qw[k], y)
    end
    rg = b[M.G0+1:M.n]
    for k in 1:M.ncol
        bb = (bCu(M, k), bAl(M, k), bT(M, k))
        for c in 1:3
            bb[c] == 0 && continue
            c == 3 && M.pin && continue
            rg[bb[c] - M.G0] -= d[c, k]
        end
    end
    xg = S.glu \ rg
    x[M.G0+1:M.n] .= xg
    Threads.@threads :static for k in 1:M.ncol
        off = (k - 1) * n1
        bb = (bCu(M, k), bAl(M, k), bT(M, k))
        Z = S.Z[k]
        for c in 1:3
            bb[c] == 0 && continue
            xb = x[bb[c]]
            @inbounds for j in 1:n1
                x[off+j] -= Z[j, c] * xb
            end
        end
    end
    return x
end

"""Weights of the 3D kernel: w_j = |u_j| + max(afrac rms(block), floor(block)). The absolute floors are natural scales
of quantities that pass through zero: in a rest every local cell's current density is zero only to round-off
(~1e-16, not exactly zero as the Stage-1 mode row makes it), and a purely relative floor then weights round-off
noise by 1e16 and stalls the damping (found at the first rest, Stage-4 limit run)."""
function build_weights3d!(w::Vector{Float64}, u::Vector{Float64}, block::Vector{Int}, afrac::Float64, floors::Vector{Float64})
    nb = maximum(block)
    rms = zeros(nb); cnt = zeros(Int, nb)
    for j in eachindex(u)
        rms[block[j]] += u[j]^2; cnt[block[j]] += 1
    end
    for b in 1:nb
        rms[b] = cnt[b] > 0 ? sqrt(rms[b] / cnt[b]) : 0.0
    end
    for j in eachindex(u)
        b = block[j]
        fl = max(afrac * rms[b], b <= length(floors) ? floors[b] : 0.0)
        w[j] = fl == 0.0 ? 1.0 : abs(u[j]) + fl
    end
    return w
end

"Absolute weight floors per block: 1 ln c, 2 φ_l, 3 φ_s, 4 θ, 5 i_app, 6 T, 7/8 Cu/Al-side potentials, 9 E, 10 I."
weight_floors(M::Model3D) = [0.0, 1e-6, 1e-6, 0.0, 1e-3 * M.cell.i1c, 0.0, 1e-6, 1e-6, 1e-6, 1e-3 * M.I1C]

"""The affine-covariant damped Newton kernel of newton.jl (NLEQ-ERR), with the condensed solver: correction-norm
damping, monotonicity test on the simplified correction against the live factorisation, error-estimate termination,
final simplified corrections down to round-off."""
function newton3d!(u::Vector{Float64}, S::S4Solver; rtol = 1e-10, max_iter = 40, alpha_init = 1.0, afrac = 1e-3,
                   alpha_min = 1e-8, final_correction = true, guard = nothing, trace = false)
    M = S.M
    N = length(u); w = ones(N); floors = weight_floors(M)
    F = zeros(N); Ftr = zeros(N); utr = zeros(N)
    du = zeros(N); dub = zeros(N); dub_prev = zeros(N); db = zeros(N)
    residual3d!(F, u, M)
    all(isfinite, F) || return (converged = false, reason = :nonfinite_initial_residual, iterations = 0, err_est = NaN, residual = NaN)
    alpha = alpha_init; alpha_prev = alpha_init; du_prev_n = NaN; dub_n = NaN
    for it in 1:max_iter
        ok = factor3d!(S, F, u)
        S.stats.factorizations += 1; S.stats.iterations += 1
        ok || return (converged = false, reason = :singular_jacobian, iterations = it, err_est = NaN, residual = NaN)
        lsolve3d!(S, du, -F)
        all(isfinite, du) || return (converged = false, reason = :linear_solve_failed, iterations = it, err_est = NaN, residual = NaN)
        if guard !== nothing
            s = guard(du, u)
            s < 1.0 && (du .*= s)
        end
        build_weights3d!(w, u, M.block, afrac, floors)
        du_n = wnorm(du, w)
        if trace
            # the worst component of the correction, decoded by block
            jw = argmax(abs.(du ./ w))
            @printf("    it %d |du| %.3e alpha0 %.3e  worst j %d block %d du %.3e u %.3e  |F|max %.3e at %d\n", it, du_n, alpha, jw,
                    M.block[jw], du[jw], u[jw], maximum(abs, F), argmax(abs.(F)))
            flush(stdout)
        end
        if du_n <= rtol
            u .+= du; residual3d!(F, u, M)
            return (converged = true, reason = :small_correction, iterations = it, err_est = du_n, residual = maximum(abs, F))
        end
        if it > 1 && isfinite(du_prev_n) && isfinite(dub_n)
            den = wnorm(dub_prev .- du, w) * du_n
            den > 0 && (alpha = min(1.0, du_prev_n * dub_n / den * alpha_prev))
        end
        alpha = clamp(alpha, alpha_min, 1.0)
        accepted = false
        while alpha >= alpha_min
            @. utr = u + alpha * du
            residual3d!(Ftr, utr, M)
            if all(isfinite, Ftr)
                lsolve3d!(S, db, -Ftr)
                if all(isfinite, db) && wnorm(db, w) <= (1 - alpha / 2) * du_n
                    dub .= db; accepted = true; break
                end
            end
            trace && (@printf("      alpha %.3e |db| %.3e vs %.3e\n", alpha, all(isfinite, db) ? wnorm(db, w) : NaN, (1 - alpha / 2) * du_n); flush(stdout))
            alpha /= 2
        end
        accepted || return (converged = false, reason = :damping_stalled, iterations = it, err_est = NaN, residual = maximum(abs, F))
        u .= utr; F .= Ftr; dub_n = wnorm(dub, w)
        if dub_n <= rtol
            if final_correction
                u .+= dub; residual3d!(F, u, M)
                prev = dub_n
                for _ in 1:4
                    lsolve3d!(S, db, -F)
                    dn = wnorm(db, w)
                    (all(isfinite, db) && dn < prev) || break
                    u .+= db; residual3d!(F, u, M); prev = dn
                    dn < 1e-15 && break
                end
            end
            return (converged = true, reason = :converged, iterations = it, err_est = dub_n, residual = maximum(abs, F))
        end
        dub_prev .= dub; du_prev_n = du_n; alpha_prev = alpha
    end
    return (converged = false, reason = :max_iter, iterations = max_iter, err_est = dub_n, residual = maximum(abs, F))
end
