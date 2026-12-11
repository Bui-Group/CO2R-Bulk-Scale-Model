# Stage 1 (guide 14.3): the 1D P2D cell, isothermal, through the reference's full cycle.
#   julia --project=. scripts/run_stage1.jl <task> [<task> ...]
# tasks: main (FV production candidate in replay and events modes; FE mirror), mesh (through-thickness, particle
# and time studies), register (R1-R6 and A5 alternatives), cross (C/100 and C/1000 against the OCV; the
# single-particle limit against an independent SPM), bench (dense vs coloured AD, cost per step), all.
# Every run caches its states (output_stage1/<run>/states.bin) and writes steps.csv, r1.csv, profiles.csv,
# manifest.toml; summaries go to docs/stage1/.

using LiIon3D, Printf, SparseArrays, LinearAlgebra, ForwardDiff, SHA, Dates
const L3 = LiIon3D

const OUT = joinpath(L3.REPO, "output_stage1")
const DOC = joinpath(L3.REPO, "docs", "stage1")
mkpath(OUT); mkpath(DOC)
include(joinpath(@__DIR__, "stage_common.jl"))

# ------------------------------------------------------------------------------------------------ tasks
const FE_REF = (Nneg = 12, Nsep = 2, Npos = 12, qneg = 1.0, qpos = 1.0, Nr_neg = 10, Nr_pos = 10)   # the reference's counts

function task_main()
    rows = []
    push!(rows, run_one("s1_fv_prod_replay"; mesh = PROD))
    push!(rows, run_one("s1_fv_prod_events"; mesh = PROD, protocol = :events))
    push!(rows, run_one("s1_fe_mirror_replay"; model = :fe, mesh = FE_REF, rtol_t = 1e-3))
    push!(rows, run_one("s1_fe_mirror_events"; model = :fe, mesh = FE_REF, rtol_t = 1e-3, protocol = :events))
    push!(rows, run_one("s1_fv_refcounts_replay"; mesh = FE_REF, rtol_t = 1e-3))
    write_summary("main_runs.csv", rows)
end

"The FE discretisation converged (fine mesh, tight time): it must meet the converged FV result (same continuum)."
function task_fefine()
    rows = [run_one("s1_fe_fine_replay"; model = :fe, mesh = (Nneg = 48, Nsep = 8, Npos = 48, qneg = 1.0, qpos = 1.0,
                                                              Nr_neg = 40, Nr_pos = 40), rtol_t = 1e-5)]
    write_summary("fe_fine_run.csv", rows)
end

function task_mesh()
    rows = []
    levels = [(4, 2, 2.0), (8, 3, 1.5), (16, 6, 1.25), (32, 12, 1.12), (64, 24, 1.06)]
    for (k, (Ne, Ns, q)) in enumerate(levels), protocol in (:replay, :events)
        push!(rows, run_one("s1_mesh_x$(k)_$(protocol)"; mesh = (Nneg = Ne, Nsep = Ns, Npos = Ne, qneg = q, qpos = q,
                                                                 Nr_neg = 20, Nr_pos = 20), protocol))
    end
    for Nr in (10, 20, 40, 80), protocol in (:replay, :events)
        push!(rows, run_one("s1_mesh_r$(Nr)_$(protocol)"; mesh = (; STUDY_BASE..., Nr_neg = Nr, Nr_pos = Nr), protocol))
    end
    for rt in (1e-3, 1e-4, 1e-5, 1e-6), protocol in (:replay, :events)
        push!(rows, run_one("s1_mesh_t$(round(Int, -log10(rt)))_$(protocol)"; mesh = STUDY_BASE, rtol_t = rt, protocol))
    end
    write_summary("mesh_study.csv", rows)
end

function task_register()
    rows = []
    for (lab, sw) in (("reference", (;)), ("R1_initcl2000", (INIT_CL = :doyle96,)), ("R2_sep_doyle96", (SEP_MODEL = :doyle96,)),
                      ("R3_sigma_pos_effective", (SIGMA_POS = :doyle96_effective,)), ("R5_rp_pos_8p5", (RP_POS = :doyle96,)),
                      ("R6_ocp_pos_B1", (OCP_POS = :doyle96_B1,)), ("A5_spline_natural", (SPLINE_BC = :natural,)),
                      ("A5_eeqpos_constant_extrap", (EEQ_POS_EXTRAP = :constant,)), ("D6_salt_substituted", (SALT_FORM = :substituted,)))
        for protocol in (:replay, :events)
            push!(rows, run_one("s1_reg_$(lab)_$(protocol)"; mesh = PROD, sw, protocol))
        end
    end
    write_summary("register_runs.csv", rows)
end

function task_bench()
    rows = []
    cell = build_cell(PT)
    for (Ne, Ns, q, Nr) in ((4, 2, 2.0, 10), (12, 2, 1.0, 10), (16, 6, 1.25, 20), (32, 12, 1.12, 40))
        m = build_mesh(cell; Nneg = Ne, Nsep = Ns, Npos = Ne, qneg = q, qpos = q, Nr_neg = Nr, Nr_pos = Nr)
        ctx = make_ctx(:fv, cell, m)
        u0 = L3.initial_guess(ctx)
        pert(s) = [u0[j] + 1e-3 * sin(s * j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
        u = pert(0.7)
        ctx.dt = 2.0; ctx.a = (1.5, -2.0, 0.5); ctx.Sn .= L3.storage(ctx, u); ctx.Snm1 .= ctx.Sn
        f! = (F, x) -> L3.residual!(F, x, ctx)
        g = x -> (Fx = similar(x); L3.residual!(Fx, x, ctx); Fx)
        plan = L3.jac_plan(f!, [pert(1.3), pert(2.1)], length(u))
        J = copy(plan.S); F = zeros(length(u))
        L3.jacobian!(J, F, f!, u, plan)
        Jd = ForwardDiff.jacobian(g, u)
        diff = maximum(abs.(Matrix(J) .- Jd)) / maximum(abs, Jd)
        t_sp = @elapsed for _ in 1:20; L3.jacobian!(J, F, f!, u, plan); end
        t_de = @elapsed for _ in 1:3; ForwardDiff.jacobian(g, u); end
        t_lu = @elapsed for _ in 1:20; lu(J) \ F; end
        push!(rows, (Nneg = Ne, Nsep = Ns, Nr = Nr, n = length(u), nnz = nnz(J), colours = plan.ncolors,
                     sparse_vs_dense_maxrel = diff, t_sparse_jac_ms = 1e3 * t_sp / 20, t_dense_jac_ms = 1e3 * t_de / 3,
                     t_umfpack_ms = 1e3 * t_lu / 20))
        @printf("   n %5d nnz %7d colours %3d | sparse vs dense AD %.1e | Jacobian sparse %.2f ms dense %.1f ms | UMFPACK %.2f ms\n",
                length(u), nnz(J), plan.ncolors, diff, 1e3 * t_sp / 20, 1e3 * t_de / 3, 1e3 * t_lu / 20)
    end
    write_summary("benchmark_row1.csv", rows)
end

"""Cross-checks (guide 14.3 task 7): (c) at C/100 and C/1000 the voltage approaches the OCV at the particle-average
stoichiometries; (b) with kappa, D and sigma x 1e4 the model approaches the single-particle model, integrated here
by an independent code (cell-centred shells, implicit Euler with Richardson extrapolation in time)."""
function task_cross()
    rows = []
    cell = build_cell(PT)
    for f in (0.01, 0.001)
        T = 0.4 * 3600 / f / 1.0                                 # 40 % of the capacity
        nm = "s1_cross_lowrate_$(f)"
        sm = run_one(nm; mesh = PROD, current_factor = f, switch_times = [T], stops = collect(range(0, T; length = 41)),
                     profile_t = [0.0], rtol_t = 1e-5, dt_max = 60.0 / f / 100)
        # E vs OCV at the particle-average stoichiometries, from the cached states
        dir = joinpath(OUT, nm)
        m = build_mesh(cell; PROD...); ctx = make_ctx(:fv, L3.with_current(cell, f), m)
        n = ctx.ly.n
        lines = readlines(joinpath(dir, "steps.csv")); hdr = split(lines[1], ',')
        raw = read(joinpath(dir, "states.bin")); U = reshape(reinterpret(Float64, raw), n, :)
        worst = 0.0
        for (j, l) in enumerate(lines[2:end])
            v = split(l, ','); tag = v[findfirst(==("tag"), hdr)]
            tag in ("step",) || continue
            u = U[:, j]
            xb = sum(m.Ved[i] * 3 * sum(m.Mr[1] .* u[ctx.ly.th[i]]) for i in 1:m.nn if m.elec[i] == 1) / cell.neg.L
            yb = sum(m.Ved[i] * 3 * sum(m.Mr[2] .* u[ctx.ly.th[i]]) for i in 1:m.nn if m.elec[i] == 2) / cell.pos.L
            ocv = L3.eeq(cell, cell.pos, yb) - L3.eeq(cell, cell.neg, xb)
            worst = max(worst, abs(L3.cell_voltage(ctx, u) - ocv))
        end
        @printf("   C-rate %g: max |E - OCV(x_avg, y_avg)| = %.4f mV\n", f, 1e3 * worst)
        push!(rows, (check = "lowrate_$(f)", value_mV = 1e3 * worst))
    end
    # single-particle limit
    T = 1800.0
    sm = run_one("s1_cross_spm_limit"; mesh = (; PROD..., Nr_neg = 80, Nr_pos = 80), sw = (TRANSPORT_SCALE = 1e4,), switch_times = [T],
                 stops = collect(0.0:60.0:T), profile_t = [0.0], rtol_t = 1e-6)
    dir = joinpath(OUT, "s1_cross_spm_limit")
    lines = readlines(joinpath(dir, "steps.csv")); hdr = split(lines[1], ',')
    tE = [(parse(Float64, split(l, ',')[1]), parse(Float64, split(l, ',')[findfirst(==("E"), hdr)]), split(l, ',')[2]) for l in lines[2:end]]
    tE = [(t, E) for (t, E, tag) in tE if tag in ("init", "step") && abs(t / 60 - round(t / 60)) < 1e-9]   # the stop times
    spm = spm_voltage(cell, [t for (t, _) in tE])
    d = maximum(abs(E - s) for ((t, E), s) in zip(tE, spm))
    @printf("   single-particle limit: max |E_P2D(x1e4) - E_SPM| = %.4f mV over %d times\n", 1e3 * d, length(tE))
    push!(rows, (check = "spm_limit", value_mV = 1e3 * d))
    write_summary("cross_checks.csv", rows)
end

"""Independent single-particle model at 1C discharge: two spheres, cell-centred finite volumes in r (N = 400
equal-thickness shells, flux boundary at r_p), implicit Euler with steps h and h/2 combined by Richardson
extrapolation; E = U_p(y_s) - U_n(x_s) + η_p - η_n, η = (2RT/F) asinh(i_loc / (2 i_0)) (α = 1/2), uniform c_l."""
function spm_voltage(cell, times; N = 400)
    function particle(el, iloc, ts)
        r = range(0, el.rp; length = N + 1); dr = step(r); rc = (r[1:end-1] .+ r[2:end]) ./ 2
        V = (r[2:end] .^ 3 .- r[1:end-1] .^ 3) ./ 3; A = r[2:end-1] .^ 2
        K = spzeros(N, N)
        for k in 1:N-1
            g = el.Ds * A[k] / dr
            K[k, k] -= g; K[k, k+1] += g; K[k+1, k+1] -= g; K[k+1, k] += g
        end
        Mi = spdiagm(1 ./ V)
        src = zeros(N); src[end] = -el.rp^2 * iloc / F_CONST
        function integrate(h)
            c = fill(el.cs0, N); out = Float64[]; t = 0.0
            Aimp = lu(sparse(I, N, N) - h * Mi * K)
            for tt in ts
                while t < tt - 1e-9
                    hh = min(h, tt - t)                            # land exactly on the output time
                    A_ = hh == h ? Aimp : lu(sparse(I, N, N) - hh * Mi * K)
                    c = A_ \ (c .+ hh .* (Mi * src)); t += hh
                end
                # surface: ghost extrapolation from the outer cell with the flux condition; at t = 0 the particle is
                # still uniform (the flux has not acted yet: the consistent initial state of the DAE)
                push!(out, tt == 0 ? el.cs0 : c[end] - iloc / F_CONST * (el.rp - rc[end]) / el.Ds)
            end
            return out
        end
        return 2 .* integrate(0.25) .- integrate(0.5)
    end
    i = cell.i1c
    il_n = i / (cell.neg.av * cell.neg.L)          # discharge: anodic in the negative
    il_p = -i / (cell.pos.av * cell.pos.L)
    xs = particle(cell.neg, il_n, times) ./ cell.neg.csmax
    ys = particle(cell.pos, il_p, times) ./ cell.pos.csmax
    f = F_CONST / (R_CONST * cell.T)
    E = Float64[]
    for (x, y) in zip(xs, ys)
        i0(el, θ) = F_CONST * el.k * el.csmax * (1 - θ)^0.5 * θ^0.5 * (cell.cl0 / cell.cl_ref)^0.5
        ηn = 2 / f * asinh(il_n / (2i0(cell.neg, x))); ηp = 2 / f * asinh(il_p / (2i0(cell.pos, y)))
        push!(E, L3.eeq(cell, cell.pos, y) + ηp - L3.eeq(cell, cell.neg, x) - ηn)
    end
    return E
end

tasks = isempty(ARGS) ? ["main"] : ARGS
"all" in tasks && (tasks = ["bench", "main", "mesh", "register", "cross", "fefine"])
println("== Stage 1: ", now(), "; tasks ", join(tasks, ", "), "; parameters.csv sha256 ", PARAM_SHA[1:12])
for t in tasks
    t == "main" && task_main()
    t == "mesh" && task_mesh()
    t == "register" && task_register()
    t == "cross" && task_cross()
    t == "bench" && task_bench()
    t == "fefine" && task_fefine()
end
println("== done ", now())
