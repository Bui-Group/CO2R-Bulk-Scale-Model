# Time integration of the cycle (guide 7, 12): variable-step BDF2 on the integrated storage, the error estimated on the
# differential unknowns only (as the reference: algebraic variables excluded), steps landing on every stop time (the
# reference's stored times, its 60 s output grid, the switch times), two protocol modes (replay: the reference's
# switch times; events: exact crossings), consistent re-initialisation of the algebraic unknowns at every switch, and
# every accepted state cached to disk before anything else uses it.

using Printf, Serialization

mutable struct Integrator
    ctx::Any
    plans::Dict{Tuple{Symbol,Symbol,Bool},Any}
    f!::Function
    rtol_newton::Float64
    stats::NewtonStats
end

function Integrator(ctx; rtol_newton = 1e-10)
    f! = (F, u) -> residual!(F, u, ctx)
    return Integrator(ctx, Dict{Tuple{Symbol,Symbol,Bool},Any}(), f!, rtol_newton, NewtonStats(0, 0))
end

"The Jacobian plan of the current configuration (the mode row and the pinned rows change the pattern)."
function plan_for!(it::Integrator, u::Vector{Float64})
    c = it.ctx
    key = (c.mode == CV_CH ? :cv : :current, c.kin, c.pin)
    get!(it.plans, key) do
        c isa Ctx || return build_plan(c, u)                     # the 2D model builds its plan from the mesh
        n = length(u)
        pert(s) = [u[j] + 1e-3 * sin(s * j + 0.3) * max(abs(u[j]), 1e-2) for j in 1:n]
        # the transient rows need a step size and coefficients to be probed; any positive values do
        save = (c.dt, c.a, copy(c.Sn), copy(c.Snm1))
        c.dt = 1.0; c.a = (1.5, -2.0, 0.5)
        S0 = storage(c, u); c.Sn .= S0; c.Snm1 .= S0
        p = jac_plan(it.f!, [pert(1.7), pert(2.9)], n)
        c.dt, c.a = save[1], save[2]; c.Sn .= save[3]; c.Snm1 .= save[4]
        p
    end
end

function solve!(it::Integrator, u::Vector{Float64}; kw...)
    # Stage 5: the temperature segregated from the electrochemistry, iterated to convergence (cvfe3d.jl)
    getproperty_or(it.ctx, :segregated, false) && return solve_segregated!(it, u; kw...)
    plan = plan_for!(it, u)
    return newton_affine!(u, it.f!, plan, it.ctx.ly.block; rtol = it.rtol_newton, stats = it.stats,
                          jac = plan_jac(plan, it.ctx), factorize = plan_factorize(plan), kw...)
end
getproperty_or(x, name::Symbol, default) = hasproperty(x, name) ? getproperty(x, name) : default
plan_jac(p::JacPlan, c) = nothing
plan_factorize(p::JacPlan) = lu

"""t = 0 (guide 7.5): the primary current distribution (φ_s - φ_l = E_eq, concentrations frozen), then the full
kinetics at the frozen concentrations (the BDF consistent initialisation). Returns both states."""
function initialise(it::Integrator)
    c = it.ctx
    u = initial_guess(c)
    c.pin = true; c.pinvals .= u
    c.kin = :primary
    r1 = solve!(it, u; alpha_init = 1.0)
    r1.converged || error("primary initialisation failed: $(r1.reason)")
    up = copy(u)
    c.kin = :secondary
    r2 = solve!(it, u; alpha_init = 1e-2, max_iter = 200)
    r2.converged || error("secondary initialisation failed: $(r2.reason)")
    c.pin = false
    return up, u, (primary = r1, secondary = r2)
end

"Consistent re-initialisation after a mode switch: algebraic unknowns re-solved at fixed differential unknowns."
function reinitialise!(it::Integrator, u::Vector{Float64})
    c = it.ctx
    c.pin = true; c.pinvals .= u
    c.mode == CV_CH && (u[E_index(c)] = c.cell.Vmax)
    c.mode in (OC_DCH, OC_CH) && (u[c.ly.iapp] = 0.0)
    c.mode == CC_CH && (u[c.ly.iapp] = c.cell.i1c)
    r = solve!(it, u; alpha_init = 1e-2, max_iter = 200)
    c.pin = false
    r.converged || error("re-initialisation at the switch to $(MODE_NAMES[c.mode]) failed: $(r.reason)")
    return r
end

function set_bdf!(c, dt::Float64, order::Int, h1::Float64)
    c.dt = dt
    if order == 1
        c.a = (1.0, -1.0, 0.0)
    else
        ω = dt / h1
        c.a = ((1 + 2ω) / (1 + ω), -(1 + ω), ω^2 / (1 + ω))
    end
end

"One implicit step from (t_n, u_n) with history; returns (converged, u_new, newton result)."
function try_step(it::Integrator, H, dt::Float64)
    c = it.ctx
    order = length(H.t) >= 2 ? 2 : 1
    h1 = order == 2 ? H.t[end] - H.t[end-1] : NaN
    set_bdf!(c, dt, order, h1)
    c.Sn .= storage(c, H.u[end])
    order == 2 && (c.Snm1 .= storage(c, H.u[end-1]))
    # initial guess: linear extrapolation of the full state (algebraic unknowns included)
    u = order == 2 ? H.u[end] .+ (dt / h1) .* (H.u[end] .- H.u[end-1]) : copy(H.u[end])
    r = solve!(it, u)
    if !r.converged
        u = copy(H.u[end])                                 # retry from the previous state
        r = solve!(it, u; alpha_init = 1e-2, max_iter = 100)
    end
    return r.converged, u, r, order
end

"""Local error estimate of the step on the differential values y (variable-step BDF1/BDF2 against an explicit
predictor of the same order; the ratio follows from the leading error terms, 2/11 at constant steps)."""
function error_estimate(H, ycur::Vector{Float64}, dt::Float64, order::Int, scale::Vector{Float64}, rtol::Float64)
    tn = H.t[end]; yn = H.y[end]
    if order == 1
        ypred = yn .+ dt .* H.ydot0
        est = 0.5 .* (ycur .- ypred)
    else
        h = dt; h1 = tn - H.t[end-1]; ω = h / h1
        Lc = h * (1 + ω) / (1 + 2ω)
        if length(H.t) >= 3
            t0, t1, t2 = H.t[end-2], H.t[end-1], tn; τ = tn + h
            l0 = (τ - t1) * (τ - t2) / ((t0 - t1) * (t0 - t2))
            l1 = (τ - t0) * (τ - t2) / ((t1 - t0) * (t1 - t2))
            l2 = (τ - t0) * (τ - t1) / ((t2 - t0) * (t2 - t1))
            ypred = l0 .* H.y[end-2] .+ l1 .* H.y[end-1] .+ l2 .* yn
            Q = h + h1 + (t1 - t0)
        else                                               # osculating quadratic from the reset derivative
            y0 = H.y[end-1]; s = h1 + h
            cq = (yn .- y0 .- H.ydot0 .* h1) ./ h1^2
            ypred = y0 .+ H.ydot0 .* s .+ cq .* s^2
            Q = h + h1
        end
        est = (Lc / (Lc + Q)) .* (ycur .- ypred)
    end
    atol = 0.1 .* rtol .* scale
    return sqrt(sum(abs2, est ./ (atol .+ rtol .* abs.(ycur))) / length(ycur))
end

"Error scales of the differential values: the reference's manual scales (c_l 1000 mol/m^3, c_s 1e4 mol/m^3)."
function diff_scales(c)
    s = zeros(length(c.ly.diff))
    scale_j = zeros(c.ly.n)
    for i in eachindex(c.ly.th)
        isempty(c.ly.th[i]) && continue
        cs = 1e4 / electrode(c.cell, c.mesh.elec[i]).csmax
        for j in c.ly.th[i]
            scale_j[j] = cs
        end
    end
    for (p, j) in enumerate(c.ly.diff)
        b = c.ly.block[j]
        s[p] = b == 1 ? 1000.0 : b == 6 ? c.cell.T : scale_j[j]
    end
    return s
end

"Derivative of the differential values at a consistent state: one backward-Euler step of δ (COMSOL's consistent
initialisation takes the same step, fraction 1e-3 of the initial step)."
function reset_derivative(it::Integrator, u::Vector{Float64}, t::Float64; δ = 1e-3)
    H = (t = [t], u = [copy(u)], y = [diff_values(it.ctx, u)], ydot0 = zeros(length(it.ctx.ly.diff)))
    ok, uδ, _, _ = try_step(it, H, δ)
    ok || error("derivative step failed at t = $t")
    return (diff_values(it.ctx, uδ) .- H.y[1]) ./ δ
end

# ------------------------------------------------------------------------------------------------ outputs
"∫ i_v dx over each electrode (A/m²): the charge balance (∫_neg = -i_app, ∫_pos = +i_app)."
function reaction_integrals(c::Ctx, u)
    cell, m, ly = c.cell, c.mesh, c.ly
    cl = cl_values(c, u)
    out = [0.0, 0.0]
    if c.model === :fv
        for i in 1:m.nn
            k = m.elec[i]; k == 0 && continue
            el = electrode(cell, k)
            il, _ = iloc(cell, el, u[last(ly.th[i])], cl[i], phis_val(u, ly, i), u[ly.phil[i]], temperature(c, u))
            out[k] += m.Ved[i] * el.av * il
        end
    else
        fe = c.fe
        for e in 1:m.nn-1
            m.reg[e] == 2 && continue
            k = m.reg[e] == 1 ? 1 : 2; el = electrode(cell, k); L, R = e, e + 1
            for g in 1:2
                N = (1 - fe.ξ[g], fe.ξ[g])
                il, _ = iloc(cell, el, N[1] * u[last(ly.th[L])] + N[2] * u[last(ly.th[R])], N[1] * cl[L] + N[2] * cl[R],
                             N[1] * phis_val(u, ly, L) + N[2] * phis_val(u, ly, R), N[1] * u[ly.phil[L]] + N[2] * u[ly.phil[R]])
                out[k] += fe.w[g] * m.h[e] * el.av * il
            end
        end
    end
    return out
end

"Lithium per unit area: electrolyte plus solid (FV: the lumped storage; FE: the consistent integrals)."
function lithium_total(c::Ctx, u)
    cell, m, ly = c.cell, c.mesh, c.ly
    cl = cl_values(c, u)
    tot_l = 0.0; tot_s = 0.0
    if c.model === :fv
        for i in 1:m.nn
            tot_l += m.Vl[i] * cl[i]
            k = m.elec[i]; k == 0 && continue
            el = electrode(cell, k)
            tot_s += m.Ved[i] * el.epss * el.csmax * 3 * sum(m.Mr[k] .* u[ly.th[i]])
        end
    else
        fe = c.fe; eps_r = (cell.neg.epsl, cell.epsl_sep, cell.pos.epsl)
        for e in 1:m.nn-1
            L, R = e, e + 1; k = m.reg[e]
            for g in 1:2
                N = (1 - fe.ξ[g], fe.ξ[g]); w = fe.w[g] * m.h[e]
                tot_l += w * eps_r[k] * (N[1] * cl[L] + N[2] * cl[R])
                if k != 2
                    kk = k == 1 ? 1 : 2; el = electrode(cell, kk)
                    wX = vec(sum(fe.MX[kk], dims = 1))
                    θg = N[1] .* u[ly.th[L]] .+ N[2] .* u[ly.th[R]]
                    tot_s += w * el.epss * el.csmax * 3 * sum(wX .* θg)
                end
            end
        end
    end
    return tot_l, tot_s
end

surface_theta(c::Ctx, u, k::Int) = [u[last(c.ly.th[i])] for i in 1:c.mesh.nn if c.mesh.elec[i] == k]

struct RunSpec
    name::String
    protocol::Symbol            # :replay or :events
    rtol_t::Float64
    switch_times::Vector{Float64}
    stop_times::Vector{Float64} # land on these (R1 times, output grid, profile times)
    profile_times::Vector{Float64}
    dt0::Float64
    dt_max::Float64
    outdir::String
end

"""The reference's switch times at full precision: the duplicated times of the decoded probe table (events stored
before and after), checked against data/protocol.csv (printed to the millisecond)."""
function reference_switch_times()
    t, _ = reference_voltage()
    sw = [t[k] for k in 1:length(t)-1 if t[k+1] == t[k]]
    _, rows = read_csv_dicts(datapath("protocol.csv"))
    pr = [parse(Float64, r["t_end_s"]) for r in rows]
    (length(sw) == length(pr) && all(abs.(sw .- pr) .< 1e-3)) || error("switch times of the probe table and protocol.csv disagree")
    return sw
end
function reference_voltage()
    lines = [l for l in eachline(datapath("comsol_reference", "comsol_cell_voltage_probe.csv")) if !startswith(l, "#")]
    t = Float64[]; E = Float64[]
    for l in lines[2:end]
        a, b = split(l, ','); push!(t, parse(Float64, a)); push!(E, parse(Float64, b))
    end
    return t, E
end

"""The checkpoint of a run (written when `run_cycle!` runs with `checkpoint = true`), or nothing."""
function read_checkpoint(dir::AbstractString)
    f = joinpath(dir, "resume.jls")
    return isfile(f) ? deserialize(f) : nothing
end

"""Integrate the cycle. Writes outdir/states.bin (every accepted state, Float64, column by column), steps.csv (one
row per stored state), and returns the step records."""

function run_cycle!(it::Integrator, spec::RunSpec; verbose = true, hook = nothing, trace = false, t_end = Inf,
                    checkpoint = false)
    c = it.ctx
    mkpath(spec.outdir)
    t_wall = time()
    # checkpoint = true: after every stored state, the integrator's state goes to resume.jls (written atomically), and
    # a run that finds one resumes from it (states.bin cut back to the states it counts): a restart of the machine
    # costs the steps since the last stored state. The states are exact copies, so the kernel resumes bit for bit;
    # the modified Newton refactorises at its first step (answers within the Newton tolerance).
    CK = checkpoint ? read_checkpoint(spec.outdir) : nothing
    n = c.ly.n
    if CK === nothing
        up, u, ir = initialise(it)
        io = open(joinpath(spec.outdir, "states.bin"), "w")
        recs = NamedTuple[]
        L0 = sum(lithium_total(c, u))
    else
        io = open(joinpath(spec.outdir, "states.bin"), "r+")
        truncate(io, 8 * n * CK.nrec); seekend(io)
        recs = NamedTuple[r for r in CK.recs]
        L0 = CK.L0
        it.stats.iterations, it.stats.factorizations = CK.stats
        verbose && (@printf("  resumed at t = %.4f s (%d stored states, mode %s)\n", CK.t, CK.nrec, MODE_NAMES[CK.mode]); flush(stdout))
    end
    nrec = CK === nothing ? 0 : CK.nrec
    scales = diff_scales(c)
    function record!(t, u, tag, nit, dt, err)
        t0 = time_ns()
        write(io, u); flush(io)                                         # cache before anything else
        nrec += 1
        hook === nothing || hook(t, u, tag)
        PROF_ON[] && prof_add!(:io_record, (time_ns() - t0) / 1e9)
        ri = reaction_integrals(c, u); Ll, Ls = lithium_total(c, u); cl = cl_values(c, u)
        θn, θp = surface_theta(c, u, 1), surface_theta(c, u, 2)
        i = u[c.ly.iapp]
        rec = (t = t, tag = tag, mode = Int(c.mode), E = cell_voltage(c, u), iapp = i, I = i * c.cell.A_pos,
               newton = nit, dt = dt, err = err, Li_rel = (Ll + Ls - L0) / L0, Li_l = Ll, Li_s = Ls,
               q_neg = (ri[1] + i) / c.cell.i1c, q_pos = (ri[2] - i) / c.cell.i1c,
               cl_min = minimum(cl), cl_max = maximum(cl), xs_min = minimum(θn), xs_max = maximum(θn),
               ys_min = minimum(θp), ys_max = maximum(θp))
        if c.ly.T > 0                                                  # Stage 2: temperature and heat (W, whole cell)
            Tn = u[c.ly.T]; A = c.cell.A_pos
            hc = heat_components(c, u)
            qgen = hc.joule_l + hc.joule_s + hc.irr + hc.rev
            clo = (qgen - hc.P_el - hc.enth) / max(abs(hc.joule_l) + abs(hc.joule_s) + abs(hc.irr) + abs(hc.rev), 1e-30)
            rec = (; rec..., T = Tn, C_th = heat_capacity(c.cell.th, Tn), Q_joule_l = A * hc.joule_l, Q_joule_s = A * hc.joule_s,
                   Q_irr = A * hc.irr, Q_rev = A * hc.rev, Q_mix_neg = A * hc.mix_neg, Q_mix_pos = A * hc.mix_pos,
                   Q_total = A * (qgen + hc.mix_neg + hc.mix_pos), P_el = A * hc.P_el, Q_enth = A * hc.enth,
                   Q_conv = c.cell.th.hA * (Tn - c.cell.th.T_ext), closure_rel = clo)
        end
        push!(recs, rec)
    end
    CK === nothing && record!(0.0, up, "primary", ir.primary.iterations, 0.0, 0.0)
    CK === nothing && record!(0.0, u, "init", ir.secondary.iterations, 0.0, 0.0)
    t = 0.0
    stops0 = sort(unique(vcat(spec.stop_times, spec.protocol === :replay ? spec.switch_times : Float64[])))
    stops = Float64[]
    for s in stops0                                   # merge stops closer than 1 ms (a near-zero step wrecks BDF2's ratio)
        (isempty(stops) || s - stops[end] > 1e-3) ? push!(stops, s) : (stops[end] = max(stops[end], s))
    end
    for s in (spec.protocol === :replay ? spec.switch_times : Float64[])   # switch times exactly
        k = argmin(abs.(stops .- s)); stops[k] = s
    end
    sw_i = 1
    t_mode_start = 0.0
    if CK === nothing
        ydot0 = reset_derivative(it, u, t)
        H = (t = [t], u = [copy(u)], y = [diff_values(c, u)], ydot0 = ydot0)
        hidx = [nrec]                                  # the stored state behind each history entry
        dt = spec.dt0
        nrej = 0
    else
        t, sw_i, t_mode_start, dt, nrej = CK.t, CK.sw_i, CK.t_mode_start, CK.dt, CK.nrej
        c.mode = CK.mode; c.pin = false; c.kin = :secondary
        ydot0 = CK.ydot0; hidx = copy(CK.hidx)
        Hu = Vector{Vector{Float64}}()
        open(joinpath(spec.outdir, "states.bin")) do f
            for k in hidx
                seek(f, 8 * n * (k - 1)); push!(Hu, read!(f, zeros(n)))
            end
        end
        H = (t = copy(CK.Ht), u = Hu, y = [diff_values(c, v) for v in Hu], ydot0 = ydot0)
        t_wall -= CK.wall
    end
    save_ck() = checkpoint && begin
        tmp = joinpath(spec.outdir, "resume.jls.tmp")
        serialize(tmp, (t = t, sw_i = sw_i, t_mode_start = t_mode_start, dt = dt, nrej = nrej, mode = c.mode,
                        hidx = hidx, Ht = H.t, ydot0 = H.ydot0, recs = recs, L0 = L0, nrec = nrec, wall = time() - t_wall,
                        stats = (it.stats.iterations, it.stats.factorizations)))
        mv(tmp, joinpath(spec.outdir, "resume.jls"); force = true)
    end
    CK === nothing && save_ck()
    while c.mode != DONE && t < t_end - 1e-9          # t_end: a short window (timing and validation runs)
        # next stop: protocol switch (replay), rest timer (events), or an output time
        tnext = Inf
        for s in stops
            s > t + 1e-6 && (tnext = s; break)
        end
        if spec.protocol === :events && c.mode in (OC_DCH, OC_CH)
            tnext = min(tnext, t_mode_start + c.cell.t_rest)
        end
        if spec.protocol === :events && !isempty(spec.switch_times) && t >= spec.switch_times[end] + 2000
            error("events run did not finish")
        end
        h = min(dt, spec.dt_max, tnext - t)
        tnext - t - h < 0.05 * h && (h = tnext - t)     # never leave a sliver before a stop time: land on it
        ok, unew, r, order = try_step(it, H, h)
        trace && (@printf("    t %.6f h %.3e order %d newton %s %d\n", t, h, order, r.reason, r.iterations); flush(stdout))
        if !ok
            dt = h / 2; nrej += 1
            dt < 1e-8 && error("step size underflow at t = $t ($(r.reason))")
            continue
        end
        ynew = diff_values(c, unew)
        err = error_estimate(H, ynew, h, order, scales, spec.rtol_t)
        trace && (@printf("      err %.3e\n", err); flush(stdout))
        if err > 1.0
            dt = h * clamp(0.9 * err^(-1 / (order + 1)), 0.2, 0.9); nrej += 1
            continue
        end
        # event location (events mode): a sign change of the event value inside the step
        if spec.protocol === :events && c.mode in (CC_DCH, CC_CH, CV_CH)
            g0 = event_value(c.cell, c.mode, cell_voltage(c, H.u[end]), H.u[end][c.ly.iapp])
            g1 = event_value(c.cell, c.mode, cell_voltage(c, unew), unew[c.ly.iapp])
            if g0 > 0 && g1 <= 0
                tol = c.mode == CV_CH ? 1e-9 * c.cell.i_cut : 1e-9
                a, ga, b, gb = 0.0, g0, h, g1; side = 0
                hs = h
                for k in 1:60
                    hs = b - gb * (b - a) / (gb - ga)
                    ok2, us, _, _ = try_step(it, H, hs)
                    ok2 || error("event location failed")
                    gs = event_value(c.cell, c.mode, cell_voltage(c, us), us[c.ly.iapp])
                    unew = us; h = hs
                    abs(gs) <= tol && break
                    if gs > 0
                        a, ga = hs, gs; side == -1 && (gb /= 2); side = -1
                    else
                        b, gb = hs, gs; side == 1 && (ga /= 2); side = 1
                    end
                end
                ynew = diff_values(c, unew)
                tsw = t + h
                t = tsw
                push!(H.t, t); push!(H.u, copy(unew)); push!(H.y, ynew)
                record!(t, unew, "pre", r.iterations, h, err)
                c.mode = next_mode(c.mode); t_mode_start = t
                rr = reinitialise!(it, unew)
                record!(t, unew, "post", rr.iterations, 0.0, 0.0)
                verbose && (@printf("  event at t = %.4f s -> %s (E = %.6f V, I = %.5f A)\n", t, MODE_NAMES[c.mode],
                                    cell_voltage(c, unew), unew[c.ly.iapp] * c.cell.A_pos); flush(stdout))
                ydot0 = c.mode == DONE ? ydot0 : reset_derivative(it, unew, t)
                H = (t = [t], u = [copy(unew)], y = [diff_values(c, unew)], ydot0 = ydot0)
                hidx = [nrec]
                dt = spec.dt0
                save_ck()
                continue
            end
        end
        # accept
        t += h
        abs(t - tnext) < 1e-7 && (t = tnext)
        push!(H.t, t); push!(H.u, copy(unew)); push!(H.y, ynew); push!(hidx, nrec + 1)   # stored just below
        if length(H.t) > 3
            popfirst!(H.t); popfirst!(H.u); popfirst!(H.y); popfirst!(hidx)
        end
        dt_prop = h * clamp(0.9 * max(err, 1e-10)^(-1 / (order + 1)), 0.2, 2.0)
        dt = h < dt && t == tnext ? max(dt, dt_prop) : dt_prop        # a step cut by a stop time does not shrink dt
        is_switch = (spec.protocol === :replay && sw_i <= length(spec.switch_times) && t == spec.switch_times[sw_i]) ||
                    (spec.protocol === :events && c.mode in (OC_DCH, OC_CH) && abs(t - (t_mode_start + c.cell.t_rest)) < 1e-7)
        if is_switch
            record!(t, unew, "pre", r.iterations, h, err)
            c.mode = next_mode(c.mode); t_mode_start = t; sw_i += 1
            spec.protocol === :replay && sw_i > length(spec.switch_times) && (c.mode = DONE)
            if c.mode == DONE
                # the reference stores the state after its last event too: the next cycle's discharge, re-initialised
                # (its stop condition, cycle_counter > 0, ends the run there); recorded for the comparison
                c.mode = CC_DCH
                ufin = copy(unew); rr = reinitialise!(it, ufin)
                record!(t, ufin, "post", rr.iterations, 0.0, 0.0)
                c.mode = DONE
            end
            if c.mode != DONE
                rr = reinitialise!(it, unew)
                record!(t, unew, "post", rr.iterations, 0.0, 0.0)
                ydot0 = reset_derivative(it, unew, t)
                H = (t = [t], u = [copy(unew)], y = [diff_values(c, unew)], ydot0 = ydot0)
                hidx = [nrec]
                dt = spec.dt0
            end
            verbose && (@printf("  switch at t = %.4f s -> %s (E = %.6f V)\n", t, MODE_NAMES[c.mode], cell_voltage(c, unew)); flush(stdout))
        else
            record!(t, unew, "step", r.iterations, h, err)
        end
        save_ck()
    end
    close(io)
    wall = time() - t_wall
    # steps.csv
    open(joinpath(spec.outdir, "steps.csv"), "w") do f
        ks = keys(recs[1])
        println(f, join(ks, ","))
        for r in recs
            println(f, join((v isa AbstractString ? v : v isa Integer ? string(v) : @sprintf("%.12g", v) for v in values(r)), ","))
        end
    end
    verbose && (@printf("  %s: %d stored states, %d rejected, %d Newton iterations, %.1f s\n", spec.name, length(recs),
                        nrej, it.stats.iterations, wall); flush(stdout))
    return recs, (wall = wall, rejected = nrej, newton = it.stats.iterations, n = c.ly.n)
end
