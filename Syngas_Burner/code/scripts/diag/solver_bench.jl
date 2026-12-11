# Diagnostic (O-24, the solver benchmark; operator, 2026-11-09): the cost and accuracy of the linear algebra of one Newton
# iteration at cached Stage-4 states, for the production solver and its candidates. Changes no model code and no cache.
#
#   julia --project=scripts/diag/bench -t <threads> scripts/diag/solver_bench.jl <case dir> <mesh> <steps> <umf steps> <variant steps> <stale base> <stale steps> <mkl threads>
#
#   <case dir>      a Stage-4 case directory with MANIFEST.toml, init.bin, ptc/nNNNNN.bin, steady.bin (e.g. ~/syngas/out/output_stage4/M0x2/default)
#   <steps>         comma list of pseudo-steps (or `steady`) at which the candidate (Pardiso without matching, + GMRES) is timed
#   <umf steps>     the subset at which UMFPACK (production) is timed as well (`none` for none)
#   <variant steps> the subset at which the other Pardiso settings and the thread counts are timed (`none` for none)
#   <stale base>    the pseudo-step whose Pardiso analysis is kept for the numeric factorisations at <stale steps> (`none` to skip)
#   <mkl threads>   comma list of thread counts for Pardiso (the largest is used outside the thread study)
#
# At each step n the matrix is the one the march factorised there: the pseudo-time terms frozen at the accepted state n−1 with
# the CFL of step n (the per-cell Δτ factors of F2-6 are not cached and are left at 1), the Jacobian at state n, and the
# right-hand side −F(u_n); equilibrated as src/linsolve.jl does (rows by their largest entry, then columns). Solvers:
#   UMFPACK, production control (unsymmetric strategy, F4-4; default ordering): symbolic + numeric, numeric refresh (the
#     production path, symbolic analysis reused), solve, one refinement step; on M0 also the METIS ordering (no gain, run m0d);
#   MKL Pardiso (Pardiso.jl), real nonsymmetric, METIS nested dissection, static pivoting: the factorisation, Pardiso's own
#     refinement (2 steps), then GMRES(40) on the same matrix with the factors as right preconditioner. The candidate has
#     weighted matching and Pardiso's scaling off (the matrix is equilibrated before): on M0 (runs m0b–m0d) matching on gave
#     factors that precondition nothing (linres 1e13 and worse, GMRES stuck), matching off gave 8 GMRES iterations to 1e-12;
#   the stale analysis: Pardiso's analysis (ordering, symbolic factorisation) of one step kept for the numeric factorisations
#     of later steps, as production would keep it while the pattern is unchanged.
# Not pursued (run m0d): a factorisation kept across pseudo-steps as a GMRES preconditioner (one CFL doubling: 50 iterations
# to 1e-10, slower than refactorising; two or more: no convergence in 120); Pardiso's two-level factorisation and OpenMP
# nested dissection (segfault, run m0b).
# Accuracy: the production measure ‖J x − b‖∞ / ‖b‖∞ on the unscaled matrix.

using SyngasJet, Printf, LinearAlgebra, SparseArrays, TOML, Dates, Random
using SyngasJet: ptc_on!, ptc_off!, load_state, residual!, jacobian_fn
using Pardiso
const LSS = SparseArrays.LibSuiteSparse

pr(fmt, args...) = (print(Printf.format(Printf.Format(fmt), args...)); flush(stdout))
gb(x) = x / 2^30
linres(J, x, b) = maximum(abs, J * x - b) / maximum(abs, b)
uinfo(F, k) = try F.info[k+1] catch; NaN end

function equil(J)
    dr = 1 ./ max.(vec(maximum(abs, J; dims = 2)), floatmin()); Js = Diagonal(dr) * J
    dc = 1 ./ max.(vec(maximum(abs, Js; dims = 1)), floatmin()); Js = Js * Diagonal(dc)
    return Js, dr, dc
end

"The matrix, right-hand side and CFL the march had at pseudo-step `s` (or the steady problem), with the evaluation times."
function system_at(jp, jac, cdir, s)
    if s == "steady"
        u, _ = load_state(joinpath(cdir, "steady.bin")); ptc_off!(jp); cfl = Inf
    else
        n = parse(Int, s)
        uprev, _ = n == 1 ? load_state(joinpath(cdir, "init.bin")) : load_state(joinpath(cdir, "ptc", @sprintf("n%05d.bin", n - 1)))
        u, h = load_state(joinpath(cdir, "ptc", @sprintf("n%05d.bin", n)))
        cfl = h.cfl
        ptc_on!(jp, uprev, cfl)
    end
    F = zeros(jp.ly.N)
    tr = @elapsed residual!(jp, F, u)
    tj = @elapsed (J = jac(u))
    s == "steady" || ptc_off!(jp)
    return J, -F, cfl, tr, tj
end

function bench_umfpack(label, J, Js, dr, dc, b; ordering = nothing)
    ctrl = SyngasJet.umfpack_control()
    ordering === nothing || (ctrl[LSS.UMFPACK_ORDERING+1] = ordering)
    GC.gc()
    F = nothing
    t1 = try
        @elapsed (F = lu(Js; control = ctrl))
    catch e
        pr("  %-30s failed: %s\n", label, sprint(showerror, e)); return
    end
    t2 = @elapsed lu!(F, Js)
    t3 = @elapsed (x = dc .* (F \ (dr .* b)))
    r1 = linres(J, x, b)
    x2 = x + dc .* (F \ (dr .* (b - J * x))); r2 = linres(J, x2, b)
    lnz = uinfo(F, LSS.UMFPACK_LNZ); unz = uinfo(F, LSS.UMFPACK_UNZ)
    unit = uinfo(F, LSS.UMFPACK_SIZE_OF_UNIT)
    pr("  %-30s sym+num %7.1f s  num (refresh) %7.1f s  solve %5.2f s  L+U nnz %.3e  numeric %.1f GB  peak %.1f GB  linres %.1e -> %.1e (1 refinement)  ordering used %d\n",
       label, t1, t2, t3, lnz + unz, gb(uinfo(F, LSS.UMFPACK_NUMERIC_SIZE) * unit), gb(uinfo(F, LSS.UMFPACK_PEAK_MEMORY) * unit),
       r1, r2, Int(uinfo(F, LSS.UMFPACK_ORDERING_USED)))
    finalize(F); F = nothing; GC.gc()
    return nothing
end

const RP = Ref(Int[])     # the a priori row permutation (swap_rows)
const TFLAG = Ref(2)     # iparm 12: the CSC arrays are the CSR of the transpose, so 2 (transposed solve) solves with A

function pardiso_solver(nt; ordering = 2, refine = 2, twolevel = 0, pert = 13, matching = 1, scaling = 1)
    ps = MKLPardisoSolver()
    set_nprocs!(ps, nt)
    set_matrixtype!(ps, Pardiso.REAL_NONSYM)
    pardisoinit(ps)
    set_iparm!(ps, 1, 1)               # use the values below, not the defaults
    set_iparm!(ps, 2, ordering)        # 2: METIS nested dissection; 3: its OpenMP version
    set_iparm!(ps, 8, refine)          # iterative refinement steps (at most)
    set_iparm!(ps, 10, pert)           # pivot perturbation 10^-pert (13: MKL's default for nonsymmetric matrices)
    set_iparm!(ps, 11, scaling)        # Pardiso's own scaling (1) or none (0: the matrix is equilibrated before)
    set_iparm!(ps, 12, TFLAG[])
    set_iparm!(ps, 13, matching)       # weighted matching (1) for the zero diagonals of the continuity rows, or none (0)
    set_iparm!(ps, 18, -1)             # report the factors' nonzeros
    set_iparm!(ps, 24, twolevel)       # 0 classic, 10 two-level parallel factorisation for nonsymmetric matrices
    set_msglvl!(ps, Pardiso.MESSAGE_LEVEL_OFF)
    return ps
end

release!(ps) = (set_phase!(ps, Pardiso.RELEASE_ALL); pardiso(ps); GC.gc(); nothing)

"""
Analysis, two numeric factorisations (the second as a refresh), a solve with Pardiso's refinement; then GMRES on the same
matrix with the factorisation (no refinement) as the right preconditioner: Pardiso's static pivoting perturbs near-zero pivots,
a low-rank change that GMRES removes in a few iterations where stationary refinement may not. Released unless `keep`.
"""
function bench_pardiso(label, J, Js, dr, dc, b; nt, ordering = 2, twolevel = 0, pert = 13, matching = 1, scaling = 1,
                       keep = false, rp = nothing, restart = 40)
    GC.gc()
    ps = pardiso_solver(nt; ordering = ordering, twolevel = twolevel, pert = pert, matching = matching, scaling = scaling)
    bs = dr .* b; y = zeros(length(b))
    Jf = rp === nothing ? Js : Js[rp, :]                 # the matrix factorised: rows permuted a priori (or not)
    bf = rp === nothing ? bs : bs[rp]
    set_phase!(ps, Pardiso.ANALYSIS); ta = @elapsed pardiso(ps, y, Jf, bf)
    set_phase!(ps, Pardiso.NUM_FACT); tn1 = @elapsed pardiso(ps, y, Jf, bf)
    tn2 = @elapsed pardiso(ps, y, Jf, bf)
    set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE); ts = @elapsed pardiso(ps, y, Jf, bf)
    r = linres(J, dc .* y, b)
    pr("  %-30s analysis %5.1f s  num %6.1f / %6.1f s  solve %5.2f s  factor nnz %.3e  mem %.1f GB (analysis peak %.1f)  perturbed %d  refinements %d  linres %.1e\n",
       label, ta, tn1, tn2, ts, get_iparm(ps, 18), gb((get_iparm(ps, 16) + get_iparm(ps, 17)) * 1024.0),
       gb(get_iparm(ps, 15) * 1024.0), get_iparm(ps, 14), get_iparm(ps, 7), r)
    set_iparm!(ps, 8, 0)
    yv = zeros(length(b))
    Minv! = rp === nothing ? (z, v) -> (pardiso(ps, yv, Jf, v); z .= yv; z) : (z, v) -> (pardiso(ps, yv, Jf, v[rp]); z .= yv; z)
    t = @elapsed ((yk, its, hist, tprec) = gmres_right(Js, bs, Minv!; rtol = 1e-12, m = restart, maxit = 100))
    pr("  %-30s + GMRES: %d iterations (to 1e-8: %d, 1e-10: %d, 1e-12: %d), %.2f s, linres %.1e\n", "", its,
       firstbelow(hist, 1e-8), firstbelow(hist, 1e-10), firstbelow(hist, 1e-12), t, linres(J, dc .* yk, b))
    set_iparm!(ps, 8, 2)
    keep && return ps, r
    release!(ps)
    return nothing, r
end

"Restarted GMRES, right-preconditioned (modified Gram–Schmidt): A x = b with x = M⁻¹ y; the relative 2-norm history."
function gmres_right(A, b, Minv!; rtol = 1e-10, m = 40, maxit = 200)
    n = length(b); x = zeros(n); nb = norm(b)
    V = [zeros(n) for _ in 1:m+1]; Z = [zeros(n) for _ in 1:m]
    H = zeros(m + 1, m); cs = zeros(m); sn = zeros(m); g = zeros(m + 1)
    its = 0; hist = Float64[]; tprec = 0.0
    while its < maxit
        r = b - A * x; β = norm(r)
        (β / nb <= rtol || !isfinite(β)) && break
        V[1] .= r ./ β; fill!(g, 0.0); g[1] = β; fill!(H, 0.0)
        j = 0; done = false
        for jj in 1:m
            j = jj; its += 1
            tprec += @elapsed Minv!(Z[j], V[j])
            w = A * Z[j]
            for i in 1:j
                H[i, j] = dot(V[i], w); w .-= H[i, j] .* V[i]
            end
            H[j+1, j] = norm(w); H[j+1, j] > 0 && (V[j+1] .= w ./ H[j+1, j])
            for i in 1:j-1
                t = cs[i] * H[i, j] + sn[i] * H[i+1, j]; H[i+1, j] = -sn[i] * H[i, j] + cs[i] * H[i+1, j]; H[i, j] = t
            end
            ρ = hypot(H[j, j], H[j+1, j]); cs[j] = H[j, j] / ρ; sn[j] = H[j+1, j] / ρ
            H[j, j] = ρ; H[j+1, j] = 0.0
            g[j+1] = -sn[j] * g[j]; g[j] = cs[j] * g[j]
            push!(hist, abs(g[j+1]) / nb)
            (hist[end] <= rtol || its >= maxit) && (done = true; break)
        end
        yv = UpperTriangular(H[1:j, 1:j]) \ g[1:j]
        for i in 1:j
            x .+= yv[i] .* Z[i]
        end
        done && break
    end
    return x, its, hist, tprec
end

firstbelow(h, tol) = (k = findfirst(<=(tol), h); k === nothing ? -1 : k)

"""
A priori row permutation for static pivoting: the continuity row of each cell (zero diagonal: ∂/∂p = 0 in the low-Mach form)
swapped with the momentum row of the cell's own north face u (else its east face v), so that both diagonals are nonzero (the
pressure-gradient and the mass-flux entries). Returns the row order and the number of continuity rows left unpaired.
"""
function swap_rows(ly)
    rp = collect(1:ly.N); left = 0
    for c in 1:ly.ncell
        kp = SyngasJet.p_idx(ly, c); ku = SyngasJet.uN_idx(ly, c); kv = SyngasJet.vE_idx(ly, c)
        kq = ku > 0 ? ku : kv
        kq > 0 ? ((rp[kp], rp[kq]) = (kq, kp)) : (left += 1)
    end
    return rp, left
end

"The API on a small nonsymmetric matrix with zero diagonal entries: which iparm-12 value solves A x = b (sets TFLAG)."
function api_check()
    n = 400
    A = sprandn(MersenneTwister(7), n, n, 0.02) + sparse(1:n, [mod1(i + 1, n) for i in 1:n], fill(10.0, n), n, n)
    for i in 1:3:n
        A[i, i] = 0.0
    end
    dropzeros!(A)
    b = randn(MersenneTwister(8), n)
    for flag in (2, 0)
        TFLAG[] = flag
        ps = pardiso_solver(4)
        x = zeros(n)
        for ph in (Pardiso.ANALYSIS, Pardiso.NUM_FACT, Pardiso.SOLVE_ITERATIVE_REFINE)
            set_phase!(ps, ph); pardiso(ps, x, A, b)
        end
        r = linres(A, x, b); release!(ps)
        pr("API check (n %d, nonsymmetric, a third of the diagonal zero): iparm 12 = %d gives linres %.1e\n", n, flag, r)
        r < 1e-8 && return flag
    end
    error("Pardiso solves neither A nor its transpose on the API check")
end

function main()
    cdir, mesh = ARGS[1], ARGS[2]
    lst(a) = a == "none" ? String[] : String.(split(a, ","))
    steps, umfsteps, varsteps = lst(ARGS[3]), lst(ARGS[4]), lst(ARGS[5])
    stalebase, stalesteps = ARGS[6], lst(ARGS[7])
    mklthreads = parse.(Int, split(ARGS[8], ","))
    ntmax = maximum(mklthreads)
    pr("solver benchmark %s on %s, Julia %s, %d Julia threads, BLAS threads %d\n", now(), gethostname(), VERSION,
       Threads.nthreads(), BLAS.get_num_threads())
    pr("case %s (%s); steps %s; UMFPACK at %s; variants at %s; stale analysis %s -> %s; MKL threads %s\n", cdir, mesh,
       join(steps, ","), join(umfsteps, ","), join(varsteps, ","), stalebase, join(stalesteps, ","), join(mklthreads, ","))
    pr("load: %s\n", strip(read(`uptime`, String)))

    man = TOML.parsefile(joinpath(cdir, "MANIFEST.toml"))
    sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
    P0 = read_parameters()
    ids = Set(r.id for r in P0.rows)
    ov = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in man["numerics"]
                              if Symbol(k) in ids && getproperty(P0, Symbol(k)) != v)
    P = isempty(ov) ? P0 : read_parameters(; overrides = ov)
    jp = JetProblem(P, mesh, sw)
    pr("problem: N %d, %d cells; numerics overrides from the manifest: %s\n", jp.ly.N, jp.nc, isempty(ov) ? "none" : string(ov))
    TFLAG[] = api_check()
    RP[], left = swap_rows(jp.ly)
    pr("a priori row swap: %d continuity rows paired with a face-velocity row, %d left unpaired\n", jp.nc - left, left)
    t = @elapsed (jac = jacobian_fn(jp))
    pr("pattern: probed in %.1f s, nnz %d (%.1f per row), %d colours\n", t, nnz(jac.pattern), nnz(jac.pattern) / jp.ly.N, jac.ncolors)

    for s in steps
        J, b, cfl, tr, tj = system_at(jp, jac, cdir, s)
        te = @elapsed ((Js, dr, dc) = equil(J))
        pr("step %s (CFL %.3g): residual %.2f s, Jacobian %.1f s, equilibration %.2f s\n", s, cfl, tr, tj, te)
        # the candidate (run m0e): the a priori row swap, matching and scaling off
        bench_pardiso("Pardiso, swap, $ntmax thr", J, Js, dr, dc, b; nt = ntmax, matching = 0, scaling = 0, rp = RP[])
        if s in varsteps
            for nt in mklthreads
                nt == ntmax && continue
                bench_pardiso("Pardiso, swap, $nt thr", J, Js, dr, dc, b; nt = nt, matching = 0, scaling = 0, rp = RP[])
            end
            bench_pardiso("Pardiso, no swap (run m0x2a)", J, Js, dr, dc, b; nt = ntmax, matching = 0, scaling = 0)
        end
        s in umfsteps && bench_umfpack("UMFPACK, production control", J, Js, dr, dc, b)
        J = Js = nothing; GC.gc()
    end

    if stalebase != "none"
        pr("stale analysis: Pardiso's analysis at step %s kept for the numeric factorisations of later steps (swap, no matching, %d threads)\n",
           stalebase, ntmax)
        J0, b0, _, _, _ = system_at(jp, jac, cdir, stalebase)
        Js0, dr0, _ = equil(J0)
        rp = RP[]
        pa = pardiso_solver(ntmax; matching = 0, scaling = 0)
        set_phase!(pa, Pardiso.ANALYSIS); ta = @elapsed pardiso(pa, zeros(length(b0)), Js0[rp, :], (dr0 .* b0)[rp])
        pr("  analysis at step %s: %.1f s\n", stalebase, ta)
        J0 = Js0 = nothing
        for s in stalesteps
            J, b, cfl, _, _ = system_at(jp, jac, cdir, s)
            Js, dr, dc = equil(J)
            bs = dr .* b; y = zeros(length(b)); Jf = Js[rp, :]
            set_iparm!(pa, 8, 2)
            set_phase!(pa, Pardiso.NUM_FACT); tn = @elapsed pardiso(pa, y, Jf, bs[rp])
            set_phase!(pa, Pardiso.SOLVE_ITERATIVE_REFINE); tsl = @elapsed pardiso(pa, y, Jf, bs[rp])
            r0 = linres(J, dc .* y, b)
            set_iparm!(pa, 8, 0)
            yv = zeros(length(b))
            Minv! = (z, v) -> (pardiso(pa, yv, Jf, v[rp]); z .= yv; z)
            tg = @elapsed ((yk, its, hist, _) = gmres_right(Js, bs, Minv!; rtol = 1e-12, m = 40, maxit = 100))
            pr("  step %-6s (CFL %.3g): num %.1f s, solve %.2f s, perturbed %d, linres %.1e; + GMRES %d iterations (1e-10: %d, 1e-12: %d), %.2f s, linres %.1e\n",
               s, cfl, tn, tsl, get_iparm(pa, 14), r0, its, firstbelow(hist, 1e-10), firstbelow(hist, 1e-12), tg, linres(J, dc .* yk, b))
            J = Js = nothing; GC.gc()
        end
        release!(pa)
    end
    pr("done %s; max RSS %.1f GB\n", now(), gb(Sys.maxrss()))
end

main()
