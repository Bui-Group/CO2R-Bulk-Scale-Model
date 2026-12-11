# Stage 3: the solver benchmark of guide §29.2.6, which decides the linear solver of Stages 4-5.
#   julia --project=. scripts/run_stage3_bench.jl [levels...] [swept] [tag=<name>]   (tag: solver_benchmark_<name>.csv)
# On the reference's top-layer mesh of roll 1 refined 0, 1, 2 times (each refinement splits every element into four),
# the condensed Newton system of a time step (particles eliminated, guide N10) is solved with: UMFPACK (direct),
# MKL Pardiso (direct; matching off, iparm(13) = 0, as guide §11.11), and FGMRES with P1 (ILU with a drop tolerance),
# P0 (algebraic multigrid on the whole system) and P2 (physics-block Gauss-Seidel: potentials [φ_l, φ_s, E, i_app] by
# AMG, then ln c_l by ILU).
#
# Every system is first equilibrated (rows by their largest entry and signed to a positive diagonal, then columns): the
# foil rows carry conductances of 10⁷ S/m next to electrolyte rows of 10⁻², and an unscaled residual is dominated by them. Each solver is judged by
#   relres  = ‖D_r(S x − g)‖ / ‖D_r g‖ (the scaled residual), and
#   err     = the largest, over the fields (ln c_l, φ_l, φ_s and E, i_app), of ‖x − x_ref‖∞ / ‖x_ref‖∞,
# where x_ref is UMFPACK on the scaled system with three steps of iterative refinement. Krylov runs stop at a scaled
# relative residual of 1e-8. Times and memory are fitted to N^a and extrapolated to the half-cell 3D problem (§29.2:
# 0.97 x 10^6 field unknowns).
#
# "swept": the direct solvers on the graph of the 3D roll. The decoded mesh sweeps the roll cross-section through 8
# element layers in z (506,880 roll hexahedra = 8 x 2 x 31,590 top-layer quadrilaterals), so a swept hexahedron couples
# each node with the 2D stencil of its own and both neighbouring node layers. The proxy S3 = M_z ⊗ S + K_z ⊗ D (M_z
# the consistent 1D mass of the sweep, K_z its stiffness, D the diagonal of S times 10⁻³) has exactly that graph at
# nz node layers; its values are a model, so only the direct solvers (whose cost follows the graph) are timed on it.
# Writes docs/stage3/solver_benchmark.csv and docs/stage3/solver_benchmark_swept.csv.

using LiIon3D, Printf, SparseArrays, LinearAlgebra, Dates
using Krylov, IncompleteLU, AlgebraicMultigrid, Pardiso
const L3 = LiIon3D
include(joinpath(@__DIR__, "pardiso_lu.jl"))

say(x...) = (println(x...); flush(stdout))
do_swept = "swept" in ARGS
tag = something(findfirst(a -> startswith(a, "tag="), ARGS), 0)
suffix = tag == 0 ? "" : "_" * ARGS[tag][5:end]
levels = [parse(Int, a) for a in ARGS if a != "swept" && !startswith(a, "tag=")]
isempty(levels) && !do_swept && (levels = [0, 1, 2])
pt = load_param_table()
DOC = joinpath(L3.REPO, "docs", "stage3"); mkpath(DOC)

"The condensed system S x = g of one Newton step of a time step (BDF1, Δt = 30 s, CC discharge) at the primary state."
function condensed_system(level)
    cell = build_cell(pt)
    xy, conn, reg, core, tabs = L3.load_xsec()
    for _ in 1:level
        xy, conn, reg, core = L3.refine_mesh2d(xy, conn, reg, core)
    end
    m = L3.build_mesh2d(cell, xy, conn, reg, core, tabs; Nr_neg = 10, Nr_pos = 10, Lp = L3.paired_length(cell, pt))
    ctx = L3.make_ctx2d(cell, m; pt)
    it = Integrator(ctx)
    u = L3.initial_guess(ctx)
    ctx.pin = true; ctx.pinvals .= u; ctx.kin = :primary
    r = L3.solve!(it, u; alpha_init = 1.0)
    r.converged || error("primary failed at level $level")
    ctx.pin = false; ctx.kin = :secondary
    ctx.dt = 30.0; ctx.a = (1.0, -1.0, 0.0); ctx.Sn .= L3.storage(ctx, u)
    plan = L3.build_plan(ctx, u)
    F = zeros(ctx.ly.n)
    tj = @elapsed (J = L3.jacobian2d!(F, u, ctx, plan))
    cd = plan.cd
    local Bfac, X, Afp, S
    tc = @elapsed begin
        Bfac, X, Afp, S = L3.condense_fast(J, cd)
    end
    if level == 0                                            # the tridiagonal condensation against the generic one
        S0 = L3.condense(J, cd)[4]
        say(@sprintf("   condense_fast against condense: max |ΔS| / max |S| = %.1e", maximum(abs, S0 .- S) / maximum(abs, S0)))
        # the Pardiso hook of the condensed solve (scripts/pardiso_lu.jl) against UMFPACK, on the full system
        xu = L3.CondensedLU(J, cd) \ (-F)
        use_pardiso!(threads = 8)
        xp = L3.CondensedLU(J, cd) \ (-F)
        L3.SCHUR_FACTORIZE[] = lu
        say(@sprintf("   CondensedLU with Pardiso against UMFPACK: max |Δx| / max |x| = %.1e; residual %.1e / %.1e",
                     maximum(abs, xp .- xu) / maximum(abs, xu), norm(J * xp .+ F) / norm(F), norm(J * xu .+ F) / norm(F)))
    end
    f, p = cd.f, cd.p
    Fp = -F[p]
    y = similar(Fp)
    for (k, rr) in enumerate(cd.blocks)
        y[rr] = Bfac[k] \ Fp[rr]
    end
    g = -F[f] .- Afp * y
    # equilibration: rows, then columns
    St = sparse(S')                                          # rows of S as columns
    # each row divided by its largest entry, signed so that every diagonal is positive (Ruge-Stüben coarsening and
    # ILU assume positive diagonals; the residual sign conventions differ between the balances)
    dS = diag(S)
    dr = [(dS[i] < 0 ? -1 : 1) / maximum(abs, nonzeros(St)[nzrange(St, i)]) for i in 1:size(S, 1)]
    S1 = Diagonal(dr) * S
    dc = [1 / maximum(abs, nonzeros(S1)[nzrange(S1, j)]) for j in 1:size(S, 2)]
    Sh = S1 * Diagonal(dc); gh = dr .* g
    blk = ctx.ly.block[f]
    return (; S = Sh, g = gh, dc, blk, ctx, f, tj, tc, nraw = ctx.ly.n, nodes = m.nn)
end

relres(S, y, g) = norm(S * y - g) / norm(g)

"Largest relative error over the fields; y and yref are scaled unknowns (x = D_c y)."
function field_error(y, yref, dc, blk)
    x = dc .* y; xr = dc .* yref
    e = 0.0
    for b in ((1,), (2,), (3,), (5,))
        ix = findall(in(b), blk)
        isempty(ix) && continue
        e = max(e, maximum(abs, x[ix] .- xr[ix]) / max(maximum(abs, xr[ix]), 1e-300))
    end
    return e
end

function reference(S, g)
    F = lu(S)
    y = F \ g
    for _ in 1:3
        y .+= F \ (g .- S * y)
    end
    return y
end

function pardiso_run(S, g; threads = 8)
    N = size(S, 1)
    ps = MKLPardisoSolver()
    set_nprocs!(ps, threads)
    set_matrixtype!(ps, Pardiso.REAL_NONSYM)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    set_iparm!(ps, 13, 0)                                # no weighted matching (guide §11.11)
    set_iparm!(ps, 11, 1)                                # scaling
    xp = zeros(N)
    set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
    tf = @elapsed pardiso(ps, xp, S, g)
    set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    ts = @elapsed pardiso(ps, xp, S, g)
    mem = max(get_iparm(ps, 15), get_iparm(ps, 16) + get_iparm(ps, 17)) / 1e3
    nnzLU = get_iparm(ps, 18)
    set_phase!(ps, Pardiso.RELEASE_ALL); pardiso(ps)
    return (; x = xp, tf, ts, mem, nnzLU)
end

function bench(level)
    sys = condensed_system(level)
    S, g = sys.S, sys.g
    N = size(S, 1)
    say(@sprintf("== level %d: %d nodes, %d raw unknowns, condensed N = %d, nnz(S) = %d; Jacobian %.1f s, condensation %.1f s",
                 level, sys.nodes, sys.nraw, N, nnz(S), sys.tj, sys.tc))
    yref = reference(S, g)
    say(@sprintf("   reference: scaled residual %.1e", relres(S, yref, g)))
    rows = []
    row(name, tset, tsol, its, y, mem) = begin
        r = (level = level, N = N, nnzS = nnz(S), solver = name, setup_s = tset, solve_s = tsol, iterations = its,
             relres = relres(S, y, g), err = field_error(y, yref, sys.dc, sys.blk), memory_MB = mem)
        push!(rows, r)
        say(@sprintf("   %-52s setup %7.2f s, solve %7.3f s, %4d its, residual %.1e, field error %.1e, memory %s",
                     name, tset, tsol, its, r.relres, r.err, isnan(mem) ? "-" : @sprintf("%.0f MB", mem)))
    end
    GC.gc()
    tf = @elapsed (F = lu(S))
    ts = @elapsed (y = F \ g)
    row("UMFPACK", tf, ts, 0, y, 12 * nnz(F) / 1e6)
    F = nothing; GC.gc()
    try
        pr = pardiso_run(S, g)
        row("Pardiso (8 threads)", pr.tf, pr.ts, 0, pr.x, pr.mem)
    catch err
        say("   Pardiso failed: ", sprint(showerror, err))
    end
    function krylov_run(name, setup; itmax = 1000)
        try
            GC.gc()
            local P
            tset = @elapsed (P = setup())
            local y, st
            ts = @elapsed begin
                y, st = fgmres(S, g; M = P, ldiv = true, memory = 200, rtol = 1e-8, atol = 0.0, itmax)
            end
            row(name * (st.solved ? "" : " (not converged)"), tset, ts, st.niter, y, NaN)
        catch err
            say("   $name failed: ", sprint(showerror, err))
        end
    end
    if level <= 1                                            # P1 doubles its iterations per level (levels 0, 1)
        krylov_run("FGMRES + ILU(1e-3) [P1]", () -> ilu(S; τ = 1e-3))
        krylov_run("FGMRES + ILU(1e-4) [P1]", () -> ilu(S; τ = 1e-4))
    end
    level == 0 && krylov_run("FGMRES + AMG on S [P0]", () -> aspreconditioner(ruge_stuben(S)); itmax = 300)
    # P2: block Gauss-Seidel, potentials first (AMG), then ln c_l (ILU)
    ip = findall(b -> b in (2, 3, 5), sys.blk); ic = findall(==(1), sys.blk)
    krylov_run("FGMRES + block GS (AMG potentials, ILU ln c) [P2]", () -> begin
        App = S[ip, ip]; Acc = S[ic, ic]; Acp = S[ic, ip]
        L3.BlockGS(ip, ic, aspreconditioner(ruge_stuben(App)), ilu(Acc; τ = 1e-4), Acp, N)
    end; itmax = 400)
    return rows, sys
end

"The swept proxy of the 3D roll: nz node layers of the condensed 2D system (see the header)."
function swept(S, nz)
    Mz = spdiagm(-1 => fill(1 / 6, nz - 1), 0 => [k in (1, nz) ? 1 / 3 : 2 / 3 for k in 1:nz], 1 => fill(1 / 6, nz - 1))
    Kz = spdiagm(-1 => fill(-1.0, nz - 1), 0 => [k in (1, nz) ? 1.0 : 2.0 for k in 1:nz], 1 => fill(-1.0, nz - 1))
    D = spdiagm(0 => 1e-3 .* abs.(diag(S)))
    return kron(Mz, S) + kron(Kz, D)
end

say("== Stage 3 solver benchmark: ", now(), ", Julia threads ", Threads.nthreads(), ", BLAS threads ", BLAS.get_num_threads())
allrows = []
for lv in levels
    rows, _ = bench(lv)
    append!(allrows, rows)
    open(joinpath(DOC, "solver_benchmark$suffix.csv"), "w") do f
        println(f, "level,N,nnzS,solver,setup_s,solve_s,iterations,relres_scaled,field_error,memory_MB")
        for r in allrows
            @printf(f, "%d,%d,%d,%s,%.4f,%.4f,%d,%.3e,%.3e,%.1f\n", r.level, r.N, r.nnzS, r.solver, r.setup_s, r.solve_s,
                    r.iterations, r.relres, r.err, r.memory_MB)
        end
    end
end
if do_swept
    sys = condensed_system(0)
    srows = []
    for nz in (3, 5, 9)
        S3 = swept(sys.S, nz)
        g3 = repeat(sys.g, nz)
        N3 = size(S3, 1)
        GC.gc()
        say(@sprintf("== swept proxy, %d node layers: N = %d, nnz = %d", nz, N3, nnz(S3)))
        for th in (8, 16)
            pr = pardiso_run(S3, g3; threads = th)
            rr = relres(S3, pr.x, g3)
            push!(srows, (nz = nz, N = N3, nnz = nnz(S3), solver = "Pardiso ($th threads)", setup_s = pr.tf, solve_s = pr.ts,
                          relres = rr, memory_MB = pr.mem, nnzLU = pr.nnzLU))
            say(@sprintf("   Pardiso (%d threads): factor %.2f s, solve %.3f s, memory %.0f MB, nnz(L+U) %.3e, residual %.1e",
                         th, pr.tf, pr.ts, pr.mem, pr.nnzLU, rr))
        end
        if nz <= 5
            GC.gc()
            tf = @elapsed (F = lu(S3)); ts = @elapsed (y = F \ g3)
            push!(srows, (nz = nz, N = N3, nnz = nnz(S3), solver = "UMFPACK", setup_s = tf, solve_s = ts,
                          relres = relres(S3, y, g3), memory_MB = 12 * nnz(F) / 1e6, nnzLU = nnz(F)))
            say(@sprintf("   UMFPACK: factor %.2f s, solve %.3f s, nnz(L+U) %.3e, residual %.1e", tf, ts, nnz(F), srows[end].relres))
            F = nothing
        end
        open(joinpath(DOC, "solver_benchmark_swept.csv"), "w") do f
            println(f, "nz,N,nnz,solver,setup_s,solve_s,relres_scaled,memory_MB,nnzLU")
            for r in srows
                @printf(f, "%d,%d,%d,%s,%.4f,%.4f,%.3e,%.1f,%d\n", r.nz, r.N, r.nnz, r.solver, r.setup_s, r.solve_s, r.relres,
                        r.memory_MB, r.nnzLU)
            end
        end
    end
end
say("== done ", now())
