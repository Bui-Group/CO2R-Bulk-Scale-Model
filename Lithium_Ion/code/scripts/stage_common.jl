# Shared by the stage drivers (scripts/run_stage1.jl, run_stage2.jl): constants of the reference's protocol, the
# production resolution, and run_one (build, integrate, cache every state, compare with R1, summarise).
# The including driver defines OUT (cache root) and DOC (summary directory) first.

const PT = load_param_table()
const SWITCH_T = L3.reference_switch_times()
const R1T, R1E = L3.reference_voltage()
const PROFILE_T = [0.0, 60.0, 3060.0, 3640.0, 6120.0]     # slide times: 60 s and 3060 s of discharge; 60 s and ~2540 s of charge
const STOPS = sort(unique(vcat(R1T, collect(0.0:60.0:7980.0), PROFILE_T)))
const PARAM_SHA = bytes2hex(open(sha256, L3.datapath("parameters.csv")))

segment_of(t) = t < SWITCH_T[1] ? 1 : t < SWITCH_T[2] ? 2 : t < SWITCH_T[3] ? 3 : t < SWITCH_T[4] ? 4 : 5
const SEG_NAMES = ["CC discharge", "rest 1", "CC charge", "CV charge", "rest 2"]

"Node quantities of a state: x, c_l, φ_l, φ_s, i_loc, η, θ_surf, θ_avg."
function node_profile(ctx, u)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    cl = L3.cl_values(ctx, u)
    rows = []
    for i in 1:m.nn
        k = m.elec[i]
        if k > 0
            el = L3.electrode(cell, k)
            θ = u[ly.th[i]]
            il, η = L3.iloc(cell, el, θ[end], cl[i], L3.phis_val(u, ly, i), u[ly.phil[i]], L3.temperature(ctx, u))
            θavg = ctx.model === :fv ? 3 * sum(m.Mr[k] .* θ) : 3 * sum(vec(sum(ctx.fe.MX[k], dims = 1)) .* θ)
            push!(rows, (m.x[i], cl[i], u[ly.phil[i]], L3.phis_val(u, ly, i), il, η, θ[end], θavg))
        else
            push!(rows, (m.x[i], cl[i], u[ly.phil[i]], NaN, NaN, NaN, NaN, NaN))
        end
    end
    return rows
end

"""Compare the stored states with R1 at the reference's own times (replay: pre/post at the switches matched to R1's
duplicated rows); writes dir/r1.csv; returns RMS and max |ΔE| (mV) per protocol segment."""
function r1_compare(recs, dir)
    diffs = Float64[]; segs = Int[]
    open(joinpath(dir, "r1.csv"), "w") do f
        println(f, "t_s,E_ref_V,E_V,diff_mV,segment")
        for k in eachindex(R1T)
            t = R1T[k]
            dup_first = k < length(R1T) && R1T[k+1] == t
            dup_second = k > 1 && R1T[k-1] == t
            cand = [r for r in recs if abs(r.t - t) < 1e-6 && r.tag != "primary"]
            isempty(cand) && continue
            pick(tags, fallback) = (j = findfirst(c -> c.tag in tags, cand); j === nothing ? fallback : cand[j])
            r = dup_first ? pick(("pre",), cand[1]) : dup_second ? pick(("post",), cand[end]) : pick(("init", "step"), cand[1])
            s = dup_second ? segment_of(t + 1e-6) : segment_of(t - (dup_first ? 1e-6 : 0.0))
            d = 1e3 * (r.E - R1E[k])
            push!(diffs, d); push!(segs, s)
            @printf(f, "%.6f,%.9f,%.9f,%.6f,%d\n", t, R1E[k], r.E, d, s)
        end
    end
    rms(v) = isempty(v) ? NaN : sqrt(sum(abs2, v) / length(v))
    return [rms(diffs[segs.==s]) for s in 1:5], [isempty(diffs[segs.==s]) ? NaN : maximum(abs, diffs[segs.==s]) for s in 1:5]
end

"""One run: build, integrate, cache, compare with R1. Returns a summary NamedTuple."""
function run_one(name; model = :fv, mesh = (;), sw = (;), protocol = :replay, rtol_t = 1e-4, current_factor = 1.0,
                 switch_times = SWITCH_T, stops = STOPS, profile_t = PROFILE_T, rtol_newton = 1e-10, verbose = true,
                 dt_max = 60.0, pmass = :lumped, cellmod = identity)
    t0 = time()
    cell = build_cell(PT; sw...)
    current_factor != 1.0 && (cell = L3.with_current(cell, current_factor))
    cell = cellmod(cell)                                            # sandbox variants (scripts/dev); identity by default
    m = build_mesh(cell; mesh...)
    ctx = make_ctx(model, cell, m; fe = model === :fe ? fe_ops(m) : nothing, PARTICLE_MASS = pmass)
    it = Integrator(ctx; rtol_newton)
    dir = joinpath(OUT, name); mkpath(dir)
    spec = RunSpec(name, protocol, rtol_t, switch_times, stops, profile_t, 1.0, dt_max, dir)
    profs = Dict{Float64,Vector{Float64}}()
    hook = (t, u, tag) -> (tag in ("init", "step", "pre") && any(abs(t - p) < 1e-9 for p in profile_t) && !haskey(profs, t) &&
                           (profs[t] = copy(u)))
    verbose && (@printf("== %s: model %s, mesh %s, switches %s, %s, rtol_t %.0e, n = %d\n", name, model, string(m.spec),
                        string(sw), protocol, rtol_t, ctx.ly.n); flush(stdout))
    recs, st = run_cycle!(it, spec; verbose, hook)
    # manifest
    open(joinpath(dir, "manifest.toml"), "w") do f
        println(f, "run = \"$name\"\nwritten = \"$(now())\"\nmodel = \"$model\"\nprotocol = \"$protocol\"\nrtol_t = $rtol_t")
        println(f, "rtol_newton = $rtol_newton\ncurrent_factor = $current_factor\nparameters_sha256 = \"$PARAM_SHA\"")
        println(f, "unknowns = $(ctx.ly.n)\nstates = $(length(recs))\nwall_s = $(round(st.wall; digits = 2))\nnewton_iterations = $(st.newton)")
        println(f, "rejected_steps = $(st.rejected)\nstate_layout = \"Float64 vectors of length $(ctx.ly.n), one per row of steps.csv, in states.bin\"")
        println(f, "[mesh]"); for (k, v) in pairs(m.spec); println(f, "$k = $v"); end
        pmass === :lumped || println(f, "particle_mass = \"$pmass\"")
        println(f, "[switches]"); for (k, v) in cell.sw; println(f, "$k = \"$v\""); end
    end
    # profiles
    open(joinpath(dir, "profiles.csv"), "w") do f
        println(f, "t_s,x_m,c_l,phi_l,phi_s,i_loc,eta,theta_surf,theta_avg")
        for t in sort(collect(keys(profs))), r in node_profile(ctx, profs[t])
            println(f, join([@sprintf("%.6f", t); [@sprintf("%.10g", v) for v in r]], ","))
        end
    end
    open(joinpath(dir, "particles.csv"), "w") do f
        println(f, "t_s,electrode,side,X,theta")
        for t in sort(collect(keys(profs))), (k, side, i) in ((1, "foil", 1), (1, "separator", findlast(==(1), m.elec)),
                                                               (2, "separator", findfirst(==(2), m.elec)), (2, "foil", m.nn))
            for (X, θ) in zip(m.X[k], profs[t][ctx.ly.th[i]])
                @printf(f, "%.6f,%s,%s,%.8f,%.12g\n", t, k == 1 ? "neg" : "pos", side, X, θ)
            end
        end
    end
    seg_rms, seg_max = r1_compare(recs, dir)
    ev = [r.t for r in recs if r.tag == "pre"]
    init = only(r for r in recs if r.tag == "init"); prim = only(r for r in recs if r.tag == "primary")
    body = [r for r in recs if r.tag != "primary"]
    # crossing times interpolated from the stored curve (replay) or exact (events)
    function crossing(seg, level, sgn)
        ts = [r for r in body if segment_of(r.t - 1e-9) == seg && r.tag in ("step", "pre")]
        for j in 2:length(ts)
            a, b = ts[j-1], ts[j]
            if sgn * (a.E - level) > 0 && sgn * (b.E - level) <= 0
                return a.t + (level - a.E) * (b.t - a.t) / (b.E - a.E)
            end
        end
        return NaN
    end
    t_dch = protocol === :events ? (length(ev) >= 1 ? ev[1] : NaN) : crossing(1, cell.Vmin, 1)
    t_ch = protocol === :events ? (length(ev) >= 3 ? ev[3] : NaN) : crossing(3, cell.Vmax, -1)
    prof0 = node_profile(ctx, profs[0.0])
    ηn = [r[6] for (r, e) in zip(prof0, m.elec) if e == 1]; ηp = [r[6] for (r, e) in zip(prof0, m.elec) if e == 2]
    iln = [r[5] for (r, e) in zip(prof0, m.elec) if e == 1]
    soc6120 = haskey(profs, 6120.0) ? node_profile(ctx, profs[6120.0]) : nothing
    sm = (name = name, model = model, protocol = protocol, rtol_t = rtol_t, n = ctx.ly.n,
          Nneg = m.spec.Nneg, Nsep = m.spec.Nsep, Npos = m.spec.Npos, qneg = m.spec.qneg, Nr = m.spec.Nr_neg,
          E0_primary = prim.E, E0 = init.E, t_dch = t_dch, t_ch = t_ch,
          t_cv_end = protocol === :events && length(ev) >= 4 ? ev[4] : NaN,
          rms_cc_dch = seg_rms[1], max_cc_dch = seg_max[1], rms_rest1 = seg_rms[2], rms_cc_ch = seg_rms[3],
          max_cc_ch = seg_max[3], rms_cv = seg_rms[4], rms_rest2 = seg_rms[5],
          xs_min = minimum(r.xs_min for r in body), xs_max = maximum(r.xs_max for r in body),
          ys_min = minimum(r.ys_min for r in body), ys_max = maximum(r.ys_max for r in body),
          cl_min = minimum(r.cl_min for r in body), cl_max = maximum(r.cl_max for r in body),
          Li_max = maximum(abs(r.Li_rel) for r in body), q_neg_max = maximum(abs(r.q_neg) for r in body),
          q_pos_max = maximum(abs(r.q_pos) for r in body),
          eta_neg0_min = 1e3 * minimum(ηn), eta_neg0_max = 1e3 * maximum(ηn), eta_pos0_min = 1e3 * minimum(ηp),
          eta_pos0_max = 1e3 * maximum(ηp), iloc_neg0_max = maximum(iln),
          soc_neg6120_min = soc6120 === nothing ? NaN : minimum(r[8] for (r, e) in zip(soc6120, m.elec) if e == 1),
          soc_neg6120_max = soc6120 === nothing ? NaN : maximum(r[8] for (r, e) in zip(soc6120, m.elec) if e == 1),
          soc_pos6120_min = soc6120 === nothing ? NaN : minimum(r[8] for (r, e) in zip(soc6120, m.elec) if e == 2),
          soc_pos6120_max = soc6120 === nothing ? NaN : maximum(r[8] for (r, e) in zip(soc6120, m.elec) if e == 2),
          steps = count(r -> r.tag == "step", recs), newton = st.newton, rejected = st.rejected, wall_s = time() - t0,
          events = join([@sprintf("%.4f", e) for e in ev], ";"))
    if haskey(body[1], :T)                                          # Stage 2: temperature and heat summaries
        th_rec = [r for r in body if r.tag in ("init", "step", "pre", "post")]
        trap(f) = sum(0.5 * (f(th_rec[k]) + f(th_rec[k-1])) * (th_rec[k].t - th_rec[k-1].t) for k in 2:length(th_rec))
        Qtot = trap(r -> r.Q_total)
        Qstore = sum(0.5 * (th_rec[k].C_th + th_rec[k-1].C_th) * (th_rec[k].T - th_rec[k-1].T) for k in 2:length(th_rec))
        Qconv = trap(r -> r.Q_conv)
        at(t) = (j = findfirst(r -> abs(r.t - t) < 1e-6 && r.tag in ("step", "pre"), th_rec); j === nothing ? NaN : th_rec[j].T)
        pre1 = findfirst(r -> r.tag == "pre", th_rec)
        sm = (; sm..., T0_K = th_rec[1].T, T_end_dch_K = pre1 === nothing ? NaN : th_rec[pre1].T, T_6120_K = at(6120.0),
              T_max_K = maximum(r.T for r in th_rec), T_end_K = th_rec[end].T,
              E_joule_l_J = trap(r -> r.Q_joule_l), E_joule_s_J = trap(r -> r.Q_joule_s), E_irr_J = trap(r -> r.Q_irr),
              E_rev_J = trap(r -> r.Q_rev), E_mix_neg_J = trap(r -> r.Q_mix_neg), E_mix_pos_J = trap(r -> r.Q_mix_pos),
              E_total_J = Qtot, E_stored_J = Qstore, E_convected_J = Qconv,
              energy_balance_rel = (Qtot - Qstore - Qconv) / Qtot,
              closure_max = maximum(abs(r.closure_rel) for r in th_rec if abs(r.Q_total) > 1e-6),
              C_th_JK = th_rec[1].C_th)
    end
    if verbose
        haskey(sm, :T_6120_K) && @printf("   T: end of discharge %.3f °C, 6120 s %.3f °C, max %.3f °C; heat %.1f J (mixing %.1f %%), closure %.1e, balance %.1e\n",
            sm.T_end_dch_K - 273.15, sm.T_6120_K - 273.15, sm.T_max_K - 273.15, sm.E_total_J,
            100 * (sm.E_mix_neg_J + sm.E_mix_pos_J) / sm.E_total_J, sm.closure_max, sm.energy_balance_rel)
        @printf("   E(0): primary %.6f V, consistent %.6f V (T3 4.0786); crossings: 2.8 V at %.3f s, 4.2 V at %.3f s\n",
                sm.E0_primary, sm.E0, t_dch, t_ch)
        @printf("   vs R1 (mV): CC discharge RMS %.3f max %.3f | rest %.3f | CC charge RMS %.3f max %.3f | CV %.3f | rest %.3f\n",
                seg_rms[1], seg_max[1], seg_rms[2], seg_rms[3], seg_max[3], seg_rms[4], seg_rms[5])
        @printf("   balances: Li %.2e, charge neg %.2e pos %.2e; x_s %.4f..%.4f, y_s %.4f..%.4f, c_l %.1f..%.1f mol/m3\n",
                sm.Li_max, sm.q_neg_max, sm.q_pos_max, sm.xs_min, sm.xs_max, sm.ys_min, sm.ys_max, sm.cl_min, sm.cl_max)
        @printf("   %d steps, %d Newton iterations, %d rejected, %.1f s\n", sm.steps, sm.newton, sm.rejected, sm.wall_s)
    end
    flush(stdout)
    return sm
end

function write_summary(file, rows)
    isempty(rows) && return
    open(joinpath(DOC, file), "w") do f
        ks = keys(rows[1])
        println(f, join(ks, ","))
        for r in rows
            println(f, join((v isa AbstractFloat ? @sprintf("%.10g", v) : string(v) for v in values(r)), ","))
        end
    end
end

# production resolution, from the studies (docs/stage1/mesh_richardson.csv): N_r = 40 keeps the voltage within 0.8 mV of
# N_r = 80 even in the first second after a current step (N_r = 20: 1.9 mV there; RMS 0.39 mV)
const PROD = (Nneg = 16, Nsep = 6, Npos = 16, qneg = 1.25, qpos = 1.25, Nr_neg = 40, Nr_pos = 40)
const STUDY_BASE = (Nneg = 16, Nsep = 6, Npos = 16, qneg = 1.25, qpos = 1.25, Nr_neg = 20, Nr_pos = 20)   # base of the mesh studies
