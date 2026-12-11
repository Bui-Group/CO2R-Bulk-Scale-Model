# Stage 3 (guide 14.5): the cross-section of one roll in 2D.
#   julia --project=. scripts/run_stage3.jl <task> [<task> ...]
# tasks: anchor (N20: the flat strip reproduces Stage 1), timing (cost of the first steps on the reference's mesh),
# xsec (the protocol on the reference's top-layer mesh of roll 1), reduced (the same with transport only through the
# thickness and the core left out: the in-plane bound for Stage 4), inert (CORE=inert, A3), meshinfo (our structured
# mesh against the decoded one), struct (the protocol on our structured mesh).
# Every run caches its states (output_stage3/<run>/states.bin); summaries go to docs/stage3/.

using LiIon3D, Printf, SparseArrays, LinearAlgebra, ForwardDiff, SHA, Dates
const L3 = LiIon3D

const OUT = joinpath(L3.REPO, "output_stage3")
const DOC = joinpath(L3.REPO, "docs", "stage3")
mkpath(OUT); mkpath(DOC)
include(joinpath(@__DIR__, "stage_common.jl"))

say(x...) = (println(x...); flush(stdout))

function xsec_ctx(; Nr = 40, inplane = :full, core_mode = :separator, sw = (;))
    cell = build_cell(PT; sw...)
    xy, conn, reg, core, tabs = L3.load_xsec()
    normal = inplane === :reduced ? L3.xsec_normal(PT, xy, conn) : nothing
    m = L3.build_mesh2d(cell, xy, conn, reg, core, tabs; Nr_neg = Nr, Nr_pos = Nr, Lp = L3.paired_length(cell, PT),
                        inplane, normal, core_mode, spec = (mesh = "decoded top layer, roll 1",))
    return L3.make_ctx2d(cell, m; pt = PT)
end

"Node fields of a 2D state: position, electrode, c_l, φ_l, φ_s, i_loc, θ_surf, θ_avg."
function node_table(ctx, u, io, t)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    for i in 1:m.nn
        cl = ly.c[i] > 0 ? exp(u[ly.c[i]]) : NaN
        φl = ly.phil[i] > 0 ? u[ly.phil[i]] : NaN
        φs = m.has_s[i] ? L3.phis2(u, ly, m, i) : NaN
        il = NaN; θs = NaN; θa = NaN
        if m.elec[i] > 0
            el = L3.electrode(cell, m.elec[i])
            θ = u[ly.th[i]]
            il, _ = L3.iloc(cell, el, θ[end], cl, φs, φl, cell.T)
            θs = θ[end]; θa = 3 * sum(m.Mr[m.elec[i]] .* θ)
        end
        @printf(io, "%.3f,%d,%.9e,%.9e,%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n", t, i, m.xy[1, i], m.xy[2, i], m.elec[i],
                cl, φl, φs, il, θs, θa)
    end
end

function run2d(name, ctx; protocol = :replay, rtol_t = 1e-4, profile_t = PROFILE_T, switch_times = SWITCH_T,
               stops = STOPS)
    t0 = time()
    dir = joinpath(OUT, name); mkpath(dir)
    it = Integrator(ctx)
    spec = RunSpec(name, protocol, rtol_t, switch_times, stops, profile_t, 1.0, 60.0, dir)
    profs = Dict{Float64,Vector{Float64}}()
    hook = (t, u, tag) -> (tag in ("init", "step", "pre") && any(abs(t - p) < 1e-9 for p in profile_t) && !haskey(profs, t) &&
                           (profs[t] = copy(u)))
    say(@sprintf("== %s: %d nodes, %d elements, %d unknowns (%d raw rows), %s", name, ctx.mesh.nn, length(ctx.mesh.conn),
                 ctx.ly.n, ctx.ly.nraw, string(ctx.mesh.spec)))
    recs, st = run_cycle!(it, spec; hook)
    open(joinpath(dir, "fields.csv"), "w") do f
        println(f, "t_s,node,x,y,electrode,c_l,phi_l,phi_s,i_loc,theta_surf,theta_avg")
        for t in sort(collect(keys(profs)))
            node_table(ctx, profs[t], f, t)
        end
    end
    seg_rms, seg_max = r1_compare(recs, dir)
    body = [r for r in recs if r.tag != "primary"]
    init = only(r for r in recs if r.tag == "init"); prim = only(r for r in recs if r.tag == "primary")
    sm = (name = name, n = ctx.ly.n, nodes = ctx.mesh.nn, E0_primary = prim.E, E0 = init.E,
          rms_cc_dch = seg_rms[1], max_cc_dch = seg_max[1], rms_rest1 = seg_rms[2], rms_cc_ch = seg_rms[3],
          max_cc_ch = seg_max[3], rms_cv = seg_rms[4], rms_rest2 = seg_rms[5],
          Li_max = maximum(abs(r.Li_rel) for r in body), q_neg_max = maximum(abs(r.q_neg) for r in body),
          q_pos_max = maximum(abs(r.q_pos) for r in body), xs_min = minimum(r.xs_min for r in body),
          ys_max = maximum(r.ys_max for r in body), cl_min = minimum(r.cl_min for r in body),
          cl_max = maximum(r.cl_max for r in body), steps = count(r -> r.tag == "step", recs), newton = st.newton,
          rejected = st.rejected, wall_s = time() - t0)
    open(joinpath(dir, "manifest.toml"), "w") do f
        println(f, "run = \"$name\"\nwritten = \"$(now())\"\nprotocol = \"$protocol\"\nrtol_t = $rtol_t")
        println(f, "parameters_sha256 = \"$PARAM_SHA\"\nunknowns = $(ctx.ly.n)\nstates = $(length(recs))\nwall_s = $(round(sm.wall_s; digits = 1))")
        println(f, "state_layout = \"Float64 vectors of length $(ctx.ly.n), one per row of steps.csv, in states.bin\"")
        println(f, "[mesh]"); for (k, v) in pairs(ctx.mesh.spec); println(f, "$k = \"$v\""); end
        println(f, "[switches]"); for (k, v) in ctx.cell.sw; println(f, "$k = \"$v\""); end
    end
    say(@sprintf("   E(0): primary %.6f V, consistent %.6f V; vs R1 (mV): CC dch RMS %.3f max %.3f | rest %.3f | CC ch RMS %.3f max %.3f | rest %.3f",
                 sm.E0_primary, sm.E0, seg_rms[1], seg_max[1], seg_rms[2], seg_rms[3], seg_max[3], seg_rms[5]))
    say(@sprintf("   balances: Li %.2e, charge %.2e / %.2e; %d steps, %d Newton iterations, %d rejected, %.0f s",
                 sm.Li_max, sm.q_neg_max, sm.q_pos_max, sm.steps, sm.newton, sm.rejected, sm.wall_s))
    return sm
end

"N20: the flat strip (the Stage-1 cell as quadrilaterals) reproduces the Stage-1 production run per unit area."
function task_anchor()
    cell = build_cell(PT)
    m1 = build_mesh(cell; PROD...)
    xy, conn, reg, core, ground, term, Lp = L3.strip_mesh(cell, m1; ncol = 3, w = 1e-3)
    m = L3.build_mesh2d(cell, xy, conn, reg, core, Tuple{Int,NTuple{4,Float64}}[]; Nr_neg = PROD.Nr_neg, Nr_pos = PROD.Nr_pos,
                        Lp, ground_nodes = ground, term_nodes = term, spec = (mesh = "flat strip, 3 columns, Stage-1 nodes",))
    ctx = L3.make_ctx2d(cell, m; pt = PT)
    sm = run2d("s3_anchor_strip", ctx)
    # against Stage 1 at the reference's stored times
    a = [parse.(Float64, split(l, ',')[1:3]) for l in readlines(joinpath(OUT, "s3_anchor_strip", "r1.csv"))[2:end]]
    b = [parse.(Float64, split(l, ',')[1:3]) for l in readlines(joinpath(L3.REPO, "output_stage1", "s1_fv_prod_replay", "r1.csv"))[2:end]]
    d = maximum(abs(x[3] - y[3]) for (x, y) in zip(a, b))
    s2 = [split(l, ',') for l in readlines(joinpath(OUT, "s3_anchor_strip", "steps.csv"))[2:end]]
    s1 = [split(l, ',') for l in readlines(joinpath(L3.REPO, "output_stage1", "s1_fv_prod_replay", "steps.csv"))[2:end]]
    same_n = length(s1) == length(s2)
    dt = same_n ? maximum(abs(parse(Float64, x[1]) - parse(Float64, y[1])) for (x, y) in zip(s1, s2)) : NaN
    dE = same_n ? maximum(abs(parse(Float64, x[4]) - parse(Float64, y[4])) for (x, y) in zip(s1, s2)) : NaN
    say(@sprintf("   N20 anchor: %d vs %d stored states; max |Δt| %.2e s, max |E_2D - E_1D| %.2e V over every stored state (12 digits); at the R1 times %.1e V",
                 length(s2), length(s1), dt, dE, d))
    open(joinpath(DOC, "anchor.csv"), "w") do f
        println(f, "check,value")
        @printf(f, "stored states 2D / 1D,%d / %d\n", length(s2), length(s1))
        @printf(f, "max |t_2D - t_1D| over the stored states (s),%.3e\n", dt)
        @printf(f, "max |E_2D - E_1D| over the stored states (V; steps.csv has 12 significant digits),%.3e\n", dE)
        @printf(f, "max |E_2D - E_1D| at the R1 times (V; r1.csv has 9 decimals),%.3e\n", d)
        @printf(f, "lithium balance 2D (relative),%.3e\n", sm.Li_max)
    end
end

"Cost of the first steps on the reference's mesh, at N_r 10 and 40."
function task_timing()
    for Nr in (10, 40)
        ctx = xsec_ctx(; Nr)
        say(@sprintf("   N_r %d: %d nodes, %d unknowns, %d field unknowns", Nr, ctx.mesh.nn, ctx.ly.n,
                     length(L3.condenser(ctx).f)))
        it = Integrator(ctx)
        local up, u, ir
        t = @elapsed begin
            up, u, ir = L3.initialise(it)
        end
        say(@sprintf("   initialisation: %.1f s (primary %d, secondary %d Newton iterations); E(0) %.6f V (primary %.6f V)",
                     t, ir.primary.iterations, ir.secondary.iterations, L3.cell_voltage(ctx, u), L3.cell_voltage(ctx, up)))
        plan = L3.plan_for!(it, u)
        say(@sprintf("   pattern: %d nonzeros (raw), %d colours", nnz(plan.S), plan.ncolors))
        F = zeros(ctx.ly.n)
        local J, fac
        tj = @elapsed begin J = L3.jacobian2d!(F, u, ctx, plan) end
        tc = @elapsed begin fac = L3.CondensedLU(J, plan.cd) end
        ts = @elapsed begin x = fac \ (-F) end
        say(@sprintf("   Jacobian %.2f s, condensation + LU %.2f s, solve %.3f s", tj, tc, ts))
    end
end

"Our structured mesh of roll 1 (src/meshgen2d.jl): counts per material as Stage 1, `hs` along the straight parts."
function struct_ctx(; Nr = 40, hs = 5e-3, nθ = (8, 6), ncore = 8, inplane = :full, mesh = (;))
    cell = build_cell(PT)
    xy, conn, reg, core, tabs = L3.structured_xsec(PT; hs, nθ, ncore, mesh...)
    normal = inplane === :reduced ? L3.xsec_normal(PT, xy, conn) : nothing
    m = L3.build_mesh2d(cell, xy, conn, reg, core, tabs; Nr_neg = Nr, Nr_pos = Nr, Lp = L3.paired_length(cell, PT),
                        inplane, normal, spec = (mesh = "structured (meshgen2d)", hs = hs, ntheta = string(nθ),
                                                 ncore = ncore, counts = string(mesh)))
    return L3.make_ctx2d(cell, m; pt = PT)
end

"The structured mesh against the decoded one: sizes and areas per material."
function task_meshinfo()
    A = material_areas(build_roll(PT); nseg = (8, 6))
    for (name, (xy, conn, reg, core, tabs)) in (("decoded top layer", L3.load_xsec()), ("structured", L3.structured_xsec(PT)))
        area(e) = (P = xy[:, conn[e]]; n = size(P, 2); sum(P[1, k] * P[2, mod1(k + 1, n)] - P[1, mod1(k + 1, n)] * P[2, k] for k in 1:n) / 2)
        a = Dict(r => sum((area(e) for e in eachindex(conn) if reg[e] == r && !core[e]); init = 0.0) for r in 1:5)
        ac = sum(area(e) for e in eachindex(conn) if core[e])
        say(@sprintf("   %-18s %6d nodes, %6d elements (%d triangles); areas rel. to the reconstruction (chords 8/6): neg %+.2e, pos %+.2e, sep %+.2e, Cu %+.2e, Al %+.2e, core %+.2e",
                     name, size(xy, 2), length(conn), count(c -> length(c) == 3, conn), a[L3.REG_NEG] / A[:neg] - 1,
                     a[L3.REG_POS] / A[:pos] - 1, a[L3.REG_SEP] / A[:sep] - 1, a[L3.REG_CU] / A[:Cu] - 1,
                     a[L3.REG_AL] / A[:Al] - 1, ac / A[:core] - 1))
    end
end

function task_struct()
    rows = [run2d("s3_struct_full_replay", struct_ctx())]
    write_summary("struct_runs.csv", rows)
end

function task_xsec()
    rows = [run2d("s3_xsec_full_replay", xsec_ctx())]
    write_summary("xsec_runs.csv", rows)
end

function task_reduced()
    rows = [run2d("s3_xsec_reduced_replay", xsec_ctx(; inplane = :reduced))]
    write_summary("reduced_runs.csv", rows)
end

function task_inert()
    rows = [run2d("s3_xsec_coreinert_replay", xsec_ctx(; core_mode = :inert))]
    write_summary("inert_runs.csv", rows)
end

tasks = isempty(ARGS) ? ["anchor"] : ARGS
println("== Stage 3: ", now(), "; tasks ", join(tasks, ", "), "; parameters.csv sha256 ", PARAM_SHA[1:12])
for t in tasks
    t == "anchor" && task_anchor()
    t == "timing" && task_timing()
    t == "xsec" && task_xsec()
    t == "reduced" && task_reduced()
    t == "inert" && task_inert()
    t == "meshinfo" && task_meshinfo()
    t == "struct" && task_struct()
end
println("== done ", now())
