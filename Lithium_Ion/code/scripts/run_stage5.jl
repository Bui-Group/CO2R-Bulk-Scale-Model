# Stage 5 (guide 14.7): the fully resolved 3D cell on the reference's decoded mesh.
#   julia --project=. -t 16 scripts/run_stage5.jl <task> [half|full] [pardiso] [Nr=<n>] [rtol=<r>]
# Defaults: the full cell (guide §29.4), N_r 10 and rtol 1e-3 (the reference's own resolution, as in the first full-cell run).
# tasks: meshcheck (build the model on the decoded mesh, check volumes, areas, terminals and the pair, and time one
# residual, Jacobian and condensed factorisation), init (the consistent initialisation at t = 0), run (the protocol,
# replay mode), run_events (events mode). Every stored state goes to output_stage5/<run>/states.bin; thermal.csv has
# the temperature extremes and the heat balance of every stored state. The mesh comes from scripts/stage5_export_mesh.py (data/mesh3d/<variant>/, pushed separately).

using LiIon3D, Printf, SparseArrays, LinearAlgebra, Dates, SHA
const L3 = LiIon3D
const OUT = joinpath(L3.REPO, "output_stage5")
const DOC = joinpath(L3.REPO, "docs", "stage5")
mkpath(OUT); mkpath(DOC)
include(joinpath(@__DIR__, "stage_common.jl"))

say(x...) = (println(x...); flush(stdout))

variant = "half" in ARGS ? "half" : "full"                  # the reference-resolution runs are on the full cell (guide §29.4)
iNr = findfirst(a -> startswith(a, "Nr="), ARGS)
Nr = iNr === nothing ? 10 : parse(Int, ARGS[iNr][4:end])         # 10: the reference's particle shells (D5)
irt = findfirst(a -> startswith(a, "rtol="), ARGS)
RTOL = irt === nothing ? 1e-3 : parse(Float64, ARGS[irt][6:end])  # 1e-3: the reference's time-dependent solver
ite = findfirst(a -> startswith(a, "tend="), ARGS)
TEND = ite === nothing ? Inf : parse(Float64, ARGS[ite][6:end])    # a short window (timing and validation runs)
MN = "mn" in ARGS                                                   # modified Newton (solve_segregated_mn!)
PMASS = "pmass=consistent" in ARGS ? :consistent : :lumped           # particle mass (PARTICLE_MASS; lumped: D5)
MIX = "mix=none" in ARGS ? :none : :approx                           # approximate heat of mixing (MIXING_HEAT; default approx, A27 decided 14 Oct 2026)
argval(k, d) = (i = findfirst(a -> startswith(a, k * "="), ARGS); i === nothing ? d : parse(Float64, ARGS[i][length(k)+2:end]))
MN_OPTS = (theta_max = argval("theta", 0.25), gamma_ratio = argval("gamma", 2.0), polish = Int(argval("polish", 2)),
           per_step = "mnstepB" in ARGS ? [:B] : Symbol[], aa = Int(argval("aa", 0)))      # mnstepB: the temperature Jacobian once per step (the reference's ht)
L3.PROF_ON[] = "prof" in ARGS
if "pardiso" in ARGS
    include(joinpath(@__DIR__, "pardiso_lu.jl"))
    ipt = findfirst(a -> startswith(a, "pth="), ARGS)                # Pardiso's threads (default 16, as in the first full-cell run)
    use_pardiso!(threads = ipt === nothing ? 16 : parse(Int, ARGS[ipt][5:end]))
    iir = findfirst(a -> startswith(a, "pir="), ARGS)                # Pardiso's refinement limit iparm(8)
    iir === nothing || (PARDISO_IR[] = parse(Int, ARGS[iir][5:end]))
end

function model(; THERMAL = true, CORE = :separator, SEGREGATED = "segregated" in ARGS)
    cell = build_cell(PT; MIXING_HEAT = MIX)
    t = @elapsed (d = L3.load_mesh3d(joinpath(L3.REPO, "data", "mesh3d", variant)))
    say(@sprintf("   mesh %s: %d nodes, %d elements, %d slaves, %d convective faces (read in %.1f s)", variant, size(d.X, 2),
                 length(d.conn), length(d.slaves), length(d.conv), t))
    Ap = variant == "half" ? cell.A_pos / 2 : cell.A_pos
    t = @elapsed (m = L3.build_mesh3d(cell, PT, d.X, d.conn, d.role; ground_nodes = d.ground, term_nodes = d.term,
                                      conv_faces = d.conv, slaves = d.slaves, Apaired = Ap, Nr_neg = Nr, Nr_pos = Nr, CORE,
                                      spec = (mesh = "decoded reference mesh, $variant cell",)))
    say(@sprintf("   Mesh3D built in %.1f s (%d element colours); peak memory %.1f GB", t, length(m.ecolors), Sys.maxrss() / 1e9))
    ctx = L3.make_ctx3d(cell, m; pt = PT, THERMAL, SEGREGATED, MNEWTON = MN, mn_opts = MN_OPTS, PARTICLE_MASS = PMASS)
    PMASS === :lumped || say("   particle mass: ", PMASS, " (the reference's linear particle elements)")
    MIX === :none || say("   heat of mixing: ", MIX, " (the report's printed Q_h term, MIXING_HEAT)")
    say("   temperature: ", SEGREGATED ? "segregated from the electrochemistry, iterated to convergence" : "monolithic")
    ctx.mn === nothing || say("   modified Newton: ", MN_OPTS)
    return cell, d, m, ctx
end

"""Checks on the decoded mesh, then for each phase of the solve (the segregated phases A and B, or the monolithic
system): the structure, one Jacobian, the condensation, Pardiso's own memory prediction (analysis only), and the
factorisation and a solve only if the prediction fits BUDGET_GB (default 30)."""
function task_meshcheck()
    cell, d, m, ctx = model()
    ly = ctx.ly
    nf = length(L3.condenser(ctx).f)
    say(@sprintf("   unknowns %d (field %d, particle %d), raw rows %d; terminal nodes %d (E), %d (ground)", ly.n, nf, ly.n - nf,
                 ly.nraw, count(m.term), count(m.ground)))
    vol = Dict{Int,Float64}()
    for e in eachindex(m.conn)
        vol[m.role[e]] = get(vol, m.role[e], 0.0) + sum(m.w[e])
    end
    names = Dict(v => k for (k, v) in L3.ROLE3)
    _, rows = L3.read_csv_dicts(L3.datapath("thermal_lumped.csv"))
    ref = Dict(r["quantity"] => parse(Float64, r["value"]) for r in rows)
    f = variant == "half" ? 0.5 : 1.0
    open(joinpath(DOC, "meshcheck_$variant.csv"), "w") do io
        println(io, "quantity,ours,decoded,rel_diff")
        for (r, v) in sort(collect(vol))
            dv = f * ref["volume_" * names[r]]
            @printf(io, "volume %s (m3),%.9e,%.9e,%.2e\n", names[r], v, dv, v / dv - 1)
        end
        Ac = sum(m.Aconv)
        @printf(io, "convective area (m2),%.9e,%.9e,%.2e\n", Ac, f * ref["area_convective"], Ac / (f * ref["area_convective"]) - 1)
        Cth = sum(m.Cth) + sum(m.Vair) * ctx.air_rho_num / cell.T * sum(ctx.air_cp[k] * cell.T^(k - 1) for k in eachindex(ctx.air_cp))
        @printf(io, "heat capacity at T_init (J/K),%.9e,%.9e,%.2e\n", Cth, f * 968.36, Cth / (f * 968.36) - 1)
        say(@sprintf("   volumes within %.1e of the decoded mesh; convective area %.6e m²; heat capacity %.3f J/K",
                     maximum(abs(v / (f * ref["volume_" * names[r]]) - 1) for (r, v) in vol), Ac, Cth))
    end
    ib = findfirst(a -> startswith(a, "budget="), ARGS)
    budget = ib === nothing ? 30.0 : parse(Float64, ARGS[ib][8:end])          # GB
    u = L3.initial_guess(ctx)
    F = zeros(ly.n)
    ctx.dt = 30.0; ctx.a = (1.0, -1.0, 0.0); ctx.Sn .= L3.storage(ctx, u)
    for ph in (ctx.segregated ? (:A, :B) : (:full,))
        ctx.phase = ph; ctx.frozen .= u
        GC.gc()
        t = @elapsed (plan = L3.build_plan(ctx, u))
        say(@sprintf("   [%s] structure %d nonzeros (raw), %d final, %d colours, built in %.1f s; peak memory %.1f GB", ph,
                     length(plan.rawrow), length(plan.Jrow), plan.ncolors, t, Sys.maxrss() / 1e9))
        t = @elapsed (J = L3.jacobian3d!(F, u, ctx, plan))
        say(@sprintf("   [%s] Jacobian %.1f s; peak memory %.1f GB", ph, t, Sys.maxrss() / 1e9))
        t = @elapsed ((Bf, X, Afp, S) = L3.condense_fast(J, plan.cd))
        say(@sprintf("   [%s] condensation %.1f s: S %d × %d, %d nonzeros; peak memory %.1f GB", ph, t, size(S, 1), size(S, 2),
                     nnz(S), Sys.maxrss() / 1e9))
        Bf = nothing; X = nothing; Afp = nothing
        if "pardiso" in ARGS
            a = pardiso_analysis(S; threads = 16)
            say(@sprintf("   [%s] Pardiso analysis %.1f s: predicted analysis peak %.1f GB, permanent %.1f GB, factorisation %.1f GB; nnz(L+U) %.3e",
                         ph, a.seconds, a.analysis_peak_GB, a.permanent_GB, a.factor_GB, a.nnzLU))
            need = max(a.analysis_peak_GB, a.permanent_GB + a.factor_GB)
            if need + Sys.maxrss() / 1e9 > budget
                say(@sprintf("   [%s] not factorised: %.1f GB predicted + %.1f GB held exceeds the %.0f GB budget", ph, need,
                             Sys.maxrss() / 1e9, budget))
                continue
            end
        end
        S = nothing; GC.gc()
        t = @elapsed (fac = L3.CondensedLU(J, plan.cd))
        say(@sprintf("   [%s] condensation + factorisation %.1f s; peak memory %.1f GB", ph, t, Sys.maxrss() / 1e9))
        t = @elapsed (x = fac \ (-F))
        say(@sprintf("   [%s] solve %.2f s, relative residual %.1e", ph, t, norm(J * x .+ F) / norm(F)))
        L3.release_factor!(fac); fac = nothing; J = nothing; GC.gc()      # L and U freed, the analysis kept
        t = @elapsed (J2 = L3.jacobian3d!(F, u, ctx, plan))
        t2 = @elapsed (fac2 = L3.CondensedLU(J2, plan.cd))
        x2 = fac2 \ (-F)
        say(@sprintf("   [%s] again: Jacobian %.1f s, condensation + factorisation %.1f s (analysis reused); solutions differ by %.1e",
                     ph, t, t2, maximum(abs, x2 .- x) / maximum(abs, x)))
        L3.release_factor!(fac2); fac2 = nothing; J2 = nothing; GC.gc()
        say(@sprintf("   [%s] after releasing the factor: peak memory so far %.1f GB", ph, Sys.maxrss() / 1e9))
    end
    ctx.phase = :full
    "pardiso" in ARGS && say(@sprintf("   Pardiso analyses %d, factorisations %d", PARDISO_STATS[:analysis], PARDISO_STATS[:factor]))
    say(@sprintf("   peak memory %.1f GB (Sys.maxrss)", Sys.maxrss() / 1e9))
end

function task_init()
    cell, d, m, ctx = model()
    it = Integrator(ctx)
    local up, u, ir
    t = @elapsed begin
        up, u, ir = L3.initialise(it)
    end
    say(@sprintf("   initialisation %.1f s (primary %d, secondary %d Newton iterations): E(0) %.6f V (primary %.6f V)", t,
                 ir.primary.iterations, ir.secondary.iterations, u[ctx.ly.E], up[ctx.ly.E]))
    open(joinpath(OUT, "init_$variant.bin"), "w") do io
        write(io, u)
    end
end

"Temperature extremes and the heat balance of a state (W, this mesh: the half cell carries half)."
function thermal_row(ctx, u)
    m = ctx.mesh
    T = [L3.temp3(ctx, u, i) for i in 1:m.nn]
    C = [L3.heat_capacity3(ctx, i, T[i]) for i in 1:m.nn]
    hb = L3.heat_balance3d(ctx, u)
    return (T_min = minimum(T), T_max = maximum(T), T_mean = sum(C .* T) / sum(C), Q_source = hb.source,
            Q_conv = hb.convected, Q_stored = hb.stored)
end

function task_run(; protocol = :replay)
    cell, d, m, ctx = model()
    # stops=ref (opt-in; changes the step sequence, so the answers move within the time tolerance): land only on the
    # reference's own steps (the decoded probe table R1 holds every step its solver took) and the slide times, with no
    # step limit, as the reference (its 60 s output grid is interpolated, not stepped to: solver log, "out" rows);
    # default: also every 60 s output and steps ≤ 60 s (the first full-cell run's setting)
    refsteps = "stops=ref" in ARGS
    # every non-default solver option in the name (a run never overwrites another's cache)
    opts = filter(a -> any(startswith(a, k) for k in ("pir=", "theta=", "gamma=", "polish=", "mnstepB", "aa=", "pmass=", "mix=")), ARGS)
    # the mixing setting always in the name: the default changed to approx on 14 October 2026, and the earlier caches
    # without a mix= option ran without it
    any(a -> startswith(a, "mix="), opts) || push!(opts, "mix=$(MIX)")
    name = "s5_$(variant)_$(protocol)_Nr$(Nr)_rtol$(RTOL)" * (MN ? "_mn" : "") * join("_" .* replace.(opts, "=" => "")) *
           (refsteps ? "_refsteps" : "") * (isfinite(TEND) ? "_tend$(Int(TEND))" : "")
    dir = joinpath(OUT, name); mkpath(dir)
    it = Integrator(ctx)
    spec = refsteps ? RunSpec(name, protocol, RTOL, SWITCH_T, sort(unique(vcat(R1T, PROFILE_T))), PROFILE_T, 1.0, Inf, dir) :
                      RunSpec(name, protocol, RTOL, SWITCH_T, STOPS, PROFILE_T, 1.0, 60.0, dir)
    # every run writes a checkpoint after each stored state; `resume` continues from it (scripts/remote/sp_relaunch.sh)
    ckp = "resume" in ARGS ? L3.read_checkpoint(dir) : nothing
    if ckp === nothing
        th = open(joinpath(dir, "thermal.csv"), "w")
        println(th, "t,tag,T_min,T_max,T_mean,Q_source_W,Q_conv_W,Q_stored_W")
    else                                                     # keep the rows of the states the checkpoint counts
        rows = readlines(joinpath(dir, "thermal.csv"))[1:1+ckp.nrec]
        th = open(joinpath(dir, "thermal.csv"), "w")
        foreach(l -> println(th, l), rows); flush(th)
    end
    t0 = time()
    hook = (t, u, tag) -> begin
        r = thermal_row(ctx, u)
        @printf(th, "%.6f,%s,%.6f,%.6f,%.6f,%.6e,%.6e,%.6e\n", t, tag, r.T_min, r.T_max, r.T_mean, r.Q_source, r.Q_conv,
                r.Q_stored)
        flush(th)
        say(@sprintf("  t = %9.3f s %-8s E %.6f V  i_app %+.4f A/m²  T %.3f..%.3f K  Newton %d  wall %.0f s  memory %.1f GB",
                     t, tag, u[ctx.ly.E], u[ctx.ly.iapp], r.T_min, r.T_max, it.stats.iterations, time() - t0, Sys.maxrss() / 1e9))
        if L3.PROF_ON[]                                    # the wall time since the previous stored state, by operation
            mn = ctx.mn
            say("     profile: ", L3.prof_report!(), mn === nothing ? "" :
                @sprintf(" | chord sweeps %d, refreshes A %d B %d, fallbacks %d", mn.sweeps, mn.refreshes[:A], mn.refreshes[:B], mn.fallbacks))
        end
    end
    recs, st = run_cycle!(it, spec; hook, t_end = TEND, checkpoint = true)
    close(th)
    seg_rms, seg_max = r1_compare(recs, dir)
    say(@sprintf("   %s: %d stored states, %d Newton iterations, %d rejected, %.0f s", name, length(recs), st.newton,
                 st.rejected, time() - t0))
    say(@sprintf("   vs R1 (mV): CC dch RMS %.3f max %.3f | rest %.3f | CC ch RMS %.3f max %.3f | rest %.3f", seg_rms[1],
                 seg_max[1], seg_rms[2], seg_rms[3], seg_max[3], seg_rms[5]))
end

"""Compares two runs' stored states (states.bin, aligned by thermal.csv's (t, tag) rows), as far as both go:
E, i_app, the temperature extremes, and the largest weighted difference of each unknown block (weights as the Newton
kernel's: |u| + 1e-3 rms of the block). Writes docs/stage5/compare_<name1>__<name2>.csv.
    julia --project=. scripts/run_stage5.jl compare [half|full] dir1=<run dir> dir2=<run dir>"""
function task_compare()
    cell = build_cell(PT)
    d = L3.load_mesh3d(joinpath(L3.REPO, "data", "mesh3d", variant))
    Ap = variant == "half" ? cell.A_pos / 2 : cell.A_pos
    m = L3.build_mesh3d(cell, PT, d.X, d.conn, d.role; ground_nodes = d.ground, term_nodes = d.term, conv_faces = d.conv,
                        slaves = d.slaves, Apaired = Ap, Nr_neg = Nr, Nr_pos = Nr, CORE = :separator, spec = (mesh = "compare",))
    ctx = L3.make_ctx3d(cell, m; pt = PT, THERMAL = true, SEGREGATED = true)
    ly = ctx.ly; n = ly.n
    dirs = [ARGS[findfirst(a -> startswith(a, k), ARGS)][6:end] for k in ("dir1=", "dir2=")]
    rows(dir) = [split(l, ',')[1:2] for l in eachline(joinpath(dir, "thermal.csv"))][2:end]
    r1, r2 = rows(dirs[1]), rows(dirs[2])
    # the states both runs stored at the same (t, tag), in order (identical step sequences: every state; stops=ref
    # against the first full-cell run's sequence: the reference's step times, the switches and the slide times)
    key(r) = (parse(Float64, r[1]), r[2])
    pairs = Tuple{Int,Int}[]
    i = j = 1
    while i <= length(r1) && j <= length(r2)
        k1, k2 = key(r1[i]), key(r2[j])
        if abs(k1[1] - k2[1]) < 1e-6 && k1[2] == k2[2]
            push!(pairs, (i, j)); i += 1; j += 1
        elseif k1[1] < k2[1] - 1e-6 || (abs(k1[1] - k2[1]) < 1e-6 && k1[2] == "pre")
            i += 1
        else
            j += 1
        end
    end
    nk = length(pairs)
    Ti = [ly.Tn[i] for i in 1:m.nn if ly.Tn[i] > 0]
    out = joinpath(DOC, "compare_" * basename(rstrip(dirs[1], '/')) * "__" * basename(rstrip(dirs[2], '/')) * ".csv")
    io1, io2 = open(joinpath(dirs[1], "states.bin")), open(joinpath(dirs[2], "states.bin"))
    u1 = zeros(n); u2 = zeros(n); w = ones(n)
    worst = zeros(6); wE = 0.0; wT = 0.0
    open(out, "w") do f
        println(f, "t,tag,E1_V,dE_V,diapp_rel,dTmin_K,dTmax_K,dw_lnc,dw_phil,dw_phis_E,dw_theta,dw_iapp,dw_T")
        for (k, (i1, i2)) in enumerate(pairs)
            seek(io1, (i1 - 1) * 8n); seek(io2, (i2 - 1) * 8n)
            read!(io1, u1); read!(io2, u2)
            L3.build_weights!(w, u1, ly.block, 1e-3)
            dw = zeros(6)
            for j in 1:n
                b = ly.block[j]; dw[b] = max(dw[b], abs(u2[j] - u1[j]) / w[j])
            end
            T1, T2 = u1[Ti], u2[Ti]
            dE = u2[ly.E] - u1[ly.E]; dTn = minimum(T2) - minimum(T1); dTx = maximum(T2) - maximum(T1)
            @printf(f, "%s,%s,%.12f,%.3e,%.3e,%.3e,%.3e,%.3e,%.3e,%.3e,%.3e,%.3e,%.3e\n", r1[i1][1], r1[i1][2], u1[ly.E], dE,
                    (u2[ly.iapp] - u1[ly.iapp]) / abs(u1[ly.iapp]), dTn, dTx, dw...)
            worst .= max.(worst, dw); wE = max(wE, abs(dE)); wT = max(wT, abs(dTn), abs(dTx))
        end
    end
    close(io1); close(io2)
    say(@sprintf("   %d common states: max |ΔE| %.2e V, max |ΔT_min|, |ΔT_max| %.2e K; max weighted difference by block (ln c, φ_l, φ_s/E, θ, i_app, T): %s",
                 nk, wE, wT, join([@sprintf("%.1e", x) for x in worst], ", ")))
    say("   written ", out)
end

"""The particle-mass switch on the 1D cell (the 3D code's flat strip, isothermal, the Stage-1 production counts
16/6/16, N_r from the arguments): the whole cycle with the lumped (D5) and the consistent (the reference's) particle
mass; the mean and RMS against R1 by segment (to set beside Stage 1's s1_mesh_r10/r40 and the FE mirror)."""
function task_strip()
    cell = build_cell(PT)
    m1 = build_mesh(cell; Nneg = 16, Nsep = 6, Npos = 16, qneg = 1.25, qpos = 1.25, Nr_neg = Nr, Nr_pos = Nr)
    X, conn, role, ground, term, A = L3.strip_mesh3d(m1; ny = 2, nz = 1)
    for pm in (:lumped, :consistent)
        m3 = L3.build_mesh3d(cell, PT, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = Nr,
                             Nr_pos = Nr)
        ctx = L3.make_ctx3d(cell, m3; pt = PT, THERMAL = false, PARTICLE_MASS = pm)
        it = Integrator(ctx)
        name = "s5_strip_Nr$(Nr)_rtol$(RTOL)_$(pm)"
        dir = joinpath(OUT, name)
        recs, st = run_cycle!(it, RunSpec(name, :replay, RTOL, SWITCH_T, STOPS, PROFILE_T, 1.0, 60.0, dir); verbose = false)
        rms, mx = r1_compare(recs, dir)
        segs = Dict{Int,Vector{Float64}}()
        for l in Iterators.drop(eachline(joinpath(dir, "r1.csv")), 1)
            v = split(l, ','); push!(get!(segs, parse(Int, v[5]), Float64[]), parse(Float64, v[4]))
        end
        mean(v) = sum(v) / length(v)
        say(@sprintf("   strip N_r %d, %-10s E(0) %.6f V; vs R1 mean (RMS) mV: CC dch %+.3f (%.3f) | rest 1 %+.3f (%.3f) | CC ch %+.3f (%.3f) | rest 2 %+.3f (%.3f); %d steps",
                     Nr, pm, recs[2].E, mean(segs[1]), rms[1], mean(segs[2]), rms[2], mean(segs[3]), rms[3], mean(segs[5]), rms[5],
                     length(recs)))
    end
end

say("== Stage 5: ", now(), "; ", join(ARGS, " "), "; threads ", Threads.nthreads(), "; parameters.csv sha256 ", PARAM_SHA[1:12])
for t in ARGS
    t == "meshcheck" && task_meshcheck()
    t == "init" && task_init()
    t == "run" && task_run()
    t == "run_events" && task_run(; protocol = :events)
    t == "compare" && task_compare()
    t == "strip" && task_strip()
end
say("== done ", now())
