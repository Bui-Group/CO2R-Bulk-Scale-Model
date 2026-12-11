# Stage 4 time integration: the BDF2 integrator of timeint.jl (variable steps, error control on the differential
# unknowns only, steps landing on every stop time, replay and events protocols, consistent re-initialisation at every
# switch) on the reduced 3D model. Every accepted state is appended to states.bin before anything else uses it; a
# resume file (the BDF history and the protocol state) is rewritten atomically at every accepted step, so a run
# continues from its cache after an interruption.
#
# Error norm: the Stage-1 RMS within each local cell, averaged over the cells with their area fractions, plus the
# volume-weighted RMS of T counted as one variable per cell (lumped: Stage 2's norm exactly). With identical cells
# it equals the Stage-1 (isothermal) and Stage-2 (lumped) norms, so the limits reproduce their step sequences.

using Printf

mutable struct Run3D
    S::S4Solver
    nd::Int
    scale::Vector{Float64}
    wcol::Vector{Float64}
    wT::Vector{Float64}
    rtol_newton::Float64
end

function Run3D(S::S4Solver; rtol_newton = 1e-10)
    M = S.M
    c = M.ctxs[1]
    sc1 = diff_scales(c)
    nd = length(sc1)
    scale = vcat(repeat(sc1, M.ncol), fill(M.cell.T, M.nT))
    wcol = [col.area for col in M.cols]; wcol ./= sum(wcol)
    wT = if M.thermal === :hex
        V = [((i, j, k) = M.hex.ijk[h]; (M.hex.xb[i+1] - M.hex.xb[i]) * (M.hex.yb[j+1] - M.hex.yb[j]) * (M.hex.zb[k+1] - M.hex.zb[k]))
             for h in 1:M.nT]
        V ./ sum(V)
    else
        fill(1.0, M.nT)
    end
    return Run3D(S, nd, scale, wcol, wT, rtol_newton)
end

"Differential values: every local cell's (c_l, θ) in storage order, then the temperatures."
function diff_values3d(M::Model3D, u::Vector{Float64})
    nd = length(M.ctxs[1].ly.diff)
    y = zeros(M.ncol * nd + M.nT)
    Threads.@threads :static for k in 1:M.ncol
        y[(k-1)*nd+1:k*nd] .= diff_values(M.ctxs[k], view(u, (k-1)*M.n1+1:k*M.n1))
    end
    M.nT > 0 && (y[M.ncol*nd+1:end] .= view(u, M.iT0+1:M.iT0+M.nT))
    return y
end

function solve3d!(R::Run3D, u::Vector{Float64}; kw...)
    return newton3d!(u, R.S; rtol = R.rtol_newton, kw...)
end

function initialise3d!(R::Run3D)
    M = R.S.M
    u = initial_guess3d(M)
    set_pin!(M, true, u); set_kin!(M, :primary)
    r1 = solve3d!(R, u; alpha_init = 1.0)
    r1.converged || error("primary initialisation failed: $(r1.reason)")
    up = copy(u)
    set_kin!(M, :secondary)
    r2 = solve3d!(R, u; alpha_init = 1e-2, max_iter = 200)
    r2.converged || error("secondary initialisation failed: $(r2.reason)")
    set_pin!(M, false, u)
    return up, u, (primary = r1, secondary = r2)
end

function reinitialise3d!(R::Run3D, u::Vector{Float64})
    M = R.S.M
    iapp = M.ctxs[1].ly.iapp
    M.mode == CV_CH && (u[M.iE] = M.cell.Vmax)
    if M.mode in (OC_DCH, OC_CH)
        u[M.iI] = 0.0
        for k in 1:M.ncol; u[(k-1)*M.n1+iapp] = 0.0; end
    elseif M.mode == CC_CH
        u[M.iI] = M.I1C
        for k in 1:M.ncol; u[(k-1)*M.n1+iapp] = M.cell.i1c; end
    end
    set_pin!(M, true, u)
    r = solve3d!(R, u; alpha_init = 1e-2, max_iter = 200)
    set_pin!(M, false, u)
    r.converged || error("re-initialisation at the switch to $(MODE_NAMES[M.mode]) failed: $(r.reason)")
    return r
end

function try_step3d(R::Run3D, H, dt::Float64)
    M = R.S.M
    order = length(H.t) >= 2 ? 2 : 1
    h1 = order == 2 ? H.t[end] - H.t[end-1] : NaN
    a = order == 1 ? (1.0, -1.0, 0.0) : (ω = dt / h1; ((1 + 2ω) / (1 + ω), -(1 + ω), ω^2 / (1 + ω)))
    set_bdf3d!(M, dt, a, H.u[end], order == 2 ? H.u[end-1] : nothing)
    u = order == 2 ? H.u[end] .+ (dt / h1) .* (H.u[end] .- H.u[end-1]) : copy(H.u[end])
    r = solve3d!(R, u)
    if !r.converged
        u = copy(H.u[end])
        r = solve3d!(R, u; alpha_init = 1e-2, max_iter = 100)
    end
    return r.converged, u, r, order
end

"The error estimate of timeint.jl with the area/volume-weighted norm (header)."
function error_estimate3d(R::Run3D, H, ycur::Vector{Float64}, dt::Float64, order::Int, rtol::Float64)
    tn = H.t[end]; yn = H.y[end]
    if order == 1
        est = 0.5 .* (ycur .- (yn .+ dt .* H.ydot0))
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
        else
            y0 = H.y[end-1]; s = h1 + h
            cq = (yn .- y0 .- H.ydot0 .* h1) ./ h1^2
            ypred = y0 .+ H.ydot0 .* s .+ cq .* s^2
            Q = h + h1
        end
        est = (Lc / (Lc + Q)) .* (ycur .- ypred)
    end
    r = est ./ (0.1 .* rtol .* R.scale .+ rtol .* abs.(ycur))
    nd = R.nd; M = R.S.M
    acc = 0.0
    for k in 1:M.ncol
        s = 0.0
        @inbounds for j in (k-1)*nd+1:k*nd
            s += r[j]^2
        end
        acc += R.wcol[k] * s
    end
    for h in 1:M.nT
        acc += R.wT[h] * r[M.ncol*nd+h]^2
    end
    return sqrt(acc / (nd + (M.nT > 0 ? 1 : 0)))
end

function reset_derivative3d(R::Run3D, u::Vector{Float64}, t::Float64; δ = 1e-3)
    M = R.S.M
    H = (t = [t], u = [copy(u)], y = [diff_values3d(M, u)], ydot0 = zeros(R.nd * M.ncol + M.nT))
    ok, uδ, _, _ = try_step3d(R, H, δ)
    ok || error("derivative step failed at t = $t")
    return (diff_values3d(M, uδ) .- H.y[1]) ./ δ
end

# --------------------------------------------------------------------------------------------- outputs
"""Summary of a state: voltage, current, temperatures (extremes with locations), foil potentials (T9, T10: the foils
without tabs; Al relative to the terminal), local SOC ranges, balances (lithium, charge per tab, energy closure)."""
function state_summary(M::Model3D, u::Vector{Float64})
    E = u[M.iE]; I = u[M.iI]
    n1 = M.n1; iapp = M.ctxs[1].ly.iapp
    Li = 0.0; QI = 0.0
    xs = (Inf, -Inf); ys = (Inf, -Inf); xa = (Inf, -Inf); ya = (Inf, -Inf)
    qgen = 0.0; enth = 0.0; qmix = 0.0; pcol = 0.0
    Tc = M.cell.T
    for k in 1:M.ncol
        c = M.ctxs[k]; uk = u[(k-1)*n1+1:k*n1]; A = M.cols[k].area
        Ll, Ls = lithium_total(c, uk); Li += A * (Ll + Ls)
        QI += A * uk[iapp]
        θn = surface_theta(c, uk, 1); θp = surface_theta(c, uk, 2)
        xs = (min(xs[1], minimum(θn)), max(xs[2], maximum(θn))); ys = (min(ys[1], minimum(θp)), max(ys[2], maximum(θp)))
        m = c.mesh
        for i in 1:m.nn
            kk = m.elec[i]; kk == 0 && continue
            θavg = 3 * sum(m.Mr[kk] .* uk[c.ly.th[i]])
            kk == 1 ? (xa = (min(xa[1], θavg), max(xa[2], θavg))) : (ya = (min(ya[1], θavg), max(ya[2], θavg)))
        end
        if M.thermal !== :off
            b = bT(M, k); T = b == 0 ? M.cell.T : u[b]
            th = M.th
            ctxT = c
            # heat_components reads the temperature through the context: evaluate with the local T
            hc = heat_components_at(ctxT, uk, T, th)
            qgen += A * (hc.joule_l + hc.joule_s + hc.irr + hc.rev); qmix += A * (hc.mix_neg + hc.mix_pos)
            enth += A * hc.enth; pcol += A * hc.P_el
        end
    end
    out = Dict{Symbol,Float64}(:E => E, :I => I, :Li => Li, :charge_rel => (QI - I) / max(abs(I), M.Icut),
                               :xs_min => xs[1], :xs_max => xs[2], :ys_min => ys[1], :ys_max => ys[2],
                               :xa_min => xa[1], :xa_max => xa[2], :ya_min => ya[1], :ya_max => ya[2])
    if M.foil === :sheet
        cu = [u[M.is0+i] for (i, s) in enumerate(M.sheet) if s.foil == 1 && s.k <= M.Nz]
        al = [u[M.is0+i] for (i, s) in enumerate(M.sheet) if s.foil == 2 && s.k <= M.Nz]
        out[:cu_min] = 1e3 * minimum(cu); out[:cu_max] = 1e3 * maximum(cu)
        out[:al_min] = 1e3 * (minimum(al) - E); out[:al_max] = 1e3 * (maximum(al) - E)
        # current through each tab (into the plate), per polarity
        tabI = Dict{Tuple{Int,Int},Float64}()
        for (s, c, G) in M.tabc
            key = (M.sheet[s].foil, M.sheet[s].unit)
            tabI[key] = get(tabI, key, 0.0) + G * (u[M.is0+s] - u[M.ic0+c])
        end
        Ipos = sum(v for (k, v) in tabI if k[1] == 2); Ineg = sum(v for (k, v) in tabI if k[1] == 1)
        out[:tab_pos_rel] = (-Ipos - I) / max(abs(I), M.Icut)          # current into the cell through the Al tabs
        out[:tab_neg_rel] = (Ineg - I) / max(abs(I), M.Icut)
        for u_ in 1:8
            out[Symbol("Itab_pos_$u_")] = -get(tabI, (2, u_), 0.0); out[Symbol("Itab_neg_$u_")] = get(tabI, (1, u_), 0.0)
        end
        # Joule heat outside the local cells (sheets, tabs, connectors, terminals)
        qj = 0.0
        for f in eachindex(M.sfa); qj += M.sfG[f] * (u[M.is0+M.sfa[f]] - u[M.is0+M.sfb[f]])^2; end
        for (s, c, G) in M.tabc; qj += G * (u[M.is0+s] - u[M.ic0+c])^2; end
        for f in eachindex(M.cfa); qj += M.cfG[f] * (u[M.ic0+M.cfa[f]] - u[M.ic0+M.cfb[f]])^2; end
        for (c, pol, G) in M.term; qj += G * (u[M.ic0+c] - (pol == 2 ? E : 0.0))^2; end
        out[:Q_joule_cc] = qj
    else
        out[:Q_joule_cc] = 0.0
    end
    if M.thermal !== :off
        Qt = qgen + out[:Q_joule_cc]
        out[:Q_total] = Qt + qmix; out[:Q_mix] = qmix
        # exact energy identity: generated = E I - Σ i_v U_H V (+ mixing, reported separately)
        out[:closure_rel] = (Qt - (E * I + enth)) / max(abs(Qt), 1e-12)
    end
    if M.thermal === :hex
        T = u[M.iT0+1:M.iT0+M.nT]
        hmin = argmin(T); hmax = argmax(T)
        loc(h) = ((i, j, k) = M.hex.ijk[h]; ((M.hex.xb[i] + M.hex.xb[i+1]) / 2, (M.hex.yb[j] + M.hex.yb[j+1]) / 2, (M.hex.zb[k] + M.hex.zb[k+1]) / 2))
        out[:T_min] = T[hmin]; out[:T_max] = T[hmax]
        lmin = loc(hmin); lmax = loc(hmax)
        out[:Tmin_X] = lmin[1]; out[:Tmin_Y] = lmin[2]; out[:Tmin_Z] = lmin[3]
        out[:Tmax_X] = lmax[1]; out[:Tmax_Y] = lmax[2]; out[:Tmax_Z] = lmax[3]
        out[:T_mean] = sum(hex_C(M, h, T[h]) * T[h] for h in 1:M.nT) / sum(hex_C(M, h, T[h]) for h in 1:M.nT)
        hm = M.hex::HexMesh; kair = M.opts[:kair]::Vector{Float64}; ks = M.opts[:K_SCALE]::Float64
        qc = 0.0
        for (q, h) in enumerate(hm.conv_h)
            Th = T[h]; kd = hm.kc[hm.conv_dir[q], h] + ks * hm.fair[h] * air_kT(kair, Th)
            qc += hm.conv_A[q] / (hm.conv_d[q] / kd + 1 / hm.h_eff) * (Th - M.th.T_ext)
        end
        out[:Q_conv] = qc
        out[:H_stored] = sum(M.hex.C[h] * T[h] for h in 1:M.nT)
        # external surfaces (T12): the hexes with convective faces
        ext = unique(hm.conv_h)
        out[:Text_min] = minimum(T[ext]); out[:Text_max] = maximum(T[ext])
        rollT = [T[M.hex_of_col[k]] for k in 1:M.ncol]
        out[:Troll_min] = minimum(rollT); out[:Troll_max] = maximum(rollT)
    elseif M.thermal === :lumped
        T = u[M.iT0+1]
        out[:T_min] = T; out[:T_max] = T; out[:T_mean] = T
        out[:Q_conv] = M.th.hA / 2 * (T - M.th.T_ext)
    end
    return out
end

"heat_components of p2d_fv.jl with the local cell's temperature (the context of a local cell is isothermal)."
function heat_components_at(ctx::Ctx, u, T, th::ThermalLumped)
    qn = zeros(ctx.mesh.nn)
    node_heat!(qn, u, ctx, T, th)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    cl = [exp(u[ly.c[i]]) for i in 1:m.nn]
    jl = 0.0; js = 0.0; irr = 0.0; rev = 0.0; mixn = 0.0; mixp = 0.0; enth = 0.0
    for e in 1:m.nn-1
        il, _ = electrolyte_face(ctx, u, e, cl[e], cl[e+1], T)
        jl += -il * (u[ly.phil[e+1]] - u[ly.phil[e]])
        if m.reg[e] != 2
            σ = electrode(cell, m.reg[e] == 1 ? 1 : 2).sigma
            js += σ * (phis_val(u, ly, e + 1) - phis_val(u, ly, e))^2 / m.h[e]
        end
    end
    for i in 1:m.nn
        k = m.elec[i]; k == 0 && continue
        el = electrode(cell, k); θ = u[ly.th[i]]; θs = θ[end]
        ilc, η = iloc(cell, el, θs, cl[i], phis_val(u, ly, i), u[ly.phil[i]], T)
        iv = el.av * ilc * m.Ved[i]; dEdT = dEeqdT(cell, el, θs)
        irr += iv * η; rev += iv * T * dEdT; enth += -iv * (eeq(cell, el, θs, T) - T * dEdT)
    end
    mix = sum(qn) - (jl + js + irr + rev)
    return (joule_l = jl, joule_s = js, irr = irr, rev = rev, mix_neg = mix, mix_pos = 0.0,
            P_el = phis_val(u, ly, m.nn) * u[ly.iapp], enth = enth)
end

# --------------------------------------------------------------------------------------------- the cycle
struct Spec3D
    name::String
    protocol::Symbol
    rtol_t::Float64
    switch_times::Vector{Float64}
    stop_times::Vector{Float64}
    t_end::Float64              # stop early (limit studies); Inf for the whole cycle
    dt0::Float64
    dt_max::Float64
    outdir::String
end

function write_resume(dir, H, st)
    tmp = joinpath(dir, "resume.bin.tmp")
    open(tmp, "w") do io
        write(io, Int64(length(H.t))); write(io, Float64.(H.t))
        for x in H.u; write(io, x); end
        write(io, H.ydot0)
        write(io, Float64[st.t, st.t_mode_start, st.dt, Float64(Int(st.mode)), Float64(st.sw_i), Float64(st.nrej), Float64(st.nrec)])
    end
    mv(tmp, joinpath(dir, "resume.bin"); force = true)
end

function read_resume(dir, n::Int, ny::Int)
    open(joinpath(dir, "resume.bin")) do io
        nh = read(io, Int64)
        t = [read(io, Float64) for _ in 1:nh]
        U = [read!(io, zeros(n)) for _ in 1:nh]
        ydot0 = read!(io, zeros(ny))
        s = read!(io, zeros(7))
        return t, U, ydot0, (t = s[1], t_mode_start = s[2], dt = s[3], mode = Mode(round(Int, s[4])), sw_i = round(Int, s[5]),
                             nrej = round(Int, s[6]), nrec = round(Int, s[7]))
    end
end

const REC_KEYS = [:E, :I, :T_min, :T_max, :T_mean, :Tmin_X, :Tmin_Y, :Tmin_Z, :Tmax_X, :Tmax_Y, :Tmax_Z, :Text_min, :Text_max,
                  :Troll_min, :Troll_max, :cu_min, :cu_max, :al_min, :al_max, :xs_min, :xs_max, :ys_min, :ys_max, :xa_min, :xa_max,
                  :ya_min, :ya_max, :Li, :charge_rel, :tab_pos_rel, :tab_neg_rel, :Q_total, :Q_mix, :Q_joule_cc, :Q_conv,
                  :H_stored, :closure_rel,
                  [Symbol("Itab_pos_$u") for u in 1:8]..., [Symbol("Itab_neg_$u") for u in 1:8]...]

"""Integrate the cycle (or up to spec.t_end). Appends every accepted state to states.bin and a row to steps.csv;
rewrites resume.bin; with resume = true continues from an existing resume.bin."""
function run_cycle3d!(R::Run3D, spec::Spec3D; resume = true, verbose = true)
    S = R.S; M = S.M
    dir = spec.outdir; mkpath(dir)
    t_wall = time()
    ny = R.nd * M.ncol + M.nT
    stops0 = sort(unique(vcat(spec.stop_times, spec.protocol === :replay ? spec.switch_times : Float64[])))
    stops = Float64[]
    for s in stops0
        (isempty(stops) || s - stops[end] > 1e-3) ? push!(stops, s) : (stops[end] = max(stops[end], s))
    end
    for s in (spec.protocol === :replay ? spec.switch_times : Float64[])
        k = argmin(abs.(stops .- s)); stops[k] = s
    end
    isfinite(spec.t_end) && push!(stops, spec.t_end); sort!(stops)
    steps_file = joinpath(dir, "steps.csv")
    resuming = resume && isfile(joinpath(dir, "resume.bin"))
    local H, t, dt, sw_i, t_mode_start, nrej, nrec, L0
    if resuming
        tt, UU, ydot0, st = read_resume(dir, M.n, ny)
        set_mode!(M, st.mode)
        H = (t = tt, u = UU, y = [diff_values3d(M, x) for x in UU], ydot0 = ydot0)
        t = st.t; dt = st.dt; sw_i = st.sw_i; t_mode_start = st.t_mode_start; nrej = st.nrej; nrec = st.nrec
        L0 = parse(Float64, strip(read(joinpath(dir, "Li0.txt"), String)))
        verbose && (@printf("  resumed at t = %.4f s (%s), %d states stored\n", t, MODE_NAMES[M.mode], nrec); flush(stdout))
        # drop anything stored after the resume point (a crash between a record and the resume file)
        sb = joinpath(dir, "states.bin")
        filesize(sb) > nrec * M.n * 8 && (open(sb, "r+") do io; truncate(io, nrec * M.n * 8); end)
        lines = readlines(steps_file)
        length(lines) > nrec + 1 && (open(steps_file, "w") do io; for l in lines[1:nrec+1]; println(io, l); end; end)
        sio = open(sb, "a"); fio = open(steps_file, "a")
    else
        set_mode!(M, CC_DCH)
        up, u, ir = initialise3d!(R)
        sio = open(joinpath(dir, "states.bin"), "w"); fio = open(steps_file, "w")
        println(fio, "t,tag,mode,newton,dt,err,wall_s,", join(string.(REC_KEYS), ","))
        L0 = state_summary(M, u)[:Li]
        open(joinpath(dir, "Li0.txt"), "w") do f; println(f, repr(L0)); end
        nrec = 0; nrej = 0
        t = 0.0; sw_i = 1; t_mode_start = 0.0
        H = nothing
    end
    function record!(t, u, tag, nit, dt, err)
        write(sio, u); flush(sio)                                          # cache before anything else
        nrec += 1
        sm = state_summary(M, u)
        sm[:Li] = (sm[:Li] - L0) / L0
        @printf(fio, "%.9f,%s,%d,%d,%.6g,%.4g,%.1f", t, tag, Int(M.mode), nit, dt, err, time() - t_wall)
        for k in REC_KEYS
            @printf(fio, ",%.12g", get(sm, k, NaN))
        end
        println(fio); flush(fio)
        if verbose
            @printf("t = %9.3f s %-4s %-12s dt %8.3f it %2d err %.1e  E %.5f V  I %+8.4f A  T %.3f..%.3f K  Li %.1e  q %.1e  cl %.1e  wall %.0f s (cells %.0f, global %.0f)\n",
                    t, tag, MODE_NAMES[M.mode][1:min(12, end)], dt, nit, err, sm[:E], sm[:I], get(sm, :T_min, NaN), get(sm, :T_max, NaN),
                    sm[:Li], sm[:charge_rel], get(sm, :closure_rel, NaN), time() - t_wall, S.t_cols, S.t_glob)
            flush(stdout)
        end
        return sm
    end
    if !resuming
        record!(0.0, up, "primary", ir.primary.iterations, 0.0, 0.0)
        record!(0.0, u, "init", ir.secondary.iterations, 0.0, 0.0)
        ydot0 = reset_derivative3d(R, u, t)
        H = (t = [t], u = [copy(u)], y = [diff_values3d(M, u)], ydot0 = ydot0)
        dt = spec.dt0
        write_resume(dir, H, (t = t, t_mode_start = t_mode_start, dt = dt, mode = M.mode, sw_i = sw_i, nrej = nrej, nrec = nrec))
    end
    while M.mode != DONE && t < spec.t_end - 1e-9
        tnext = Inf
        for s in stops
            s > t + 1e-6 && (tnext = s; break)
        end
        if spec.protocol === :events && M.mode in (OC_DCH, OC_CH)
            tnext = min(tnext, t_mode_start + M.cell.t_rest)
        end
        h = min(dt, spec.dt_max, tnext - t)
        tnext - t - h < 0.05 * h && (h = tnext - t)
        ok, unew, r, order = try_step3d(R, H, h)
        if !ok
            dt = h / 2; nrej += 1
            verbose && (@printf("  step rejected at t = %.4f (h %.3e): %s\n", t, h, r.reason); flush(stdout))
            dt < 1e-8 && error("step size underflow at t = $t ($(r.reason))")
            continue
        end
        ynew = diff_values3d(M, unew)
        err = error_estimate3d(R, H, ynew, h, order, spec.rtol_t)
        if err > 1.0
            dt = h * clamp(0.9 * err^(-1 / (order + 1)), 0.2, 0.9); nrej += 1
            continue
        end
        # event location (events mode, timeint.jl): a sign change of the event value inside the accepted step is
        # located by re-solving from the last accepted state (Illinois-secant), then the switch and re-initialisation
        if spec.protocol === :events && M.mode in (CC_DCH, CC_CH, CV_CH)
            ev(x) = M.mode == CV_CH ? abs(x[M.iI]) - M.Icut : M.mode == CC_DCH ? x[M.iE] - M.cell.Vmin : M.cell.Vmax - x[M.iE]
            g0 = ev(H.u[end]); g1 = ev(unew)
            if g0 > 0 && g1 <= 0
                tol = M.mode == CV_CH ? 1e-9 * M.Icut : 1e-9
                a, ga, b, gb = 0.0, g0, h, g1; side = 0
                for _ in 1:60
                    hs = b - gb * (b - a) / (gb - ga)
                    ok2, us, r2, _ = try_step3d(R, H, hs)
                    ok2 || error("event location failed at t = $t")
                    gs = ev(us)
                    unew = us; h = hs; r = r2
                    abs(gs) <= tol && break
                    if gs > 0
                        a, ga = hs, gs; side == -1 && (gb /= 2); side = -1
                    else
                        b, gb = hs, gs; side == 1 && (ga /= 2); side = 1
                    end
                end
                t += h
                record!(t, unew, "pre", r.iterations, h, err)
                set_mode!(M, next_mode(M.mode)); t_mode_start = t
                rr = reinitialise3d!(R, unew)
                record!(t, unew, "post", rr.iterations, 0.0, 0.0)
                verbose && (@printf("  event at t = %.4f s -> %s (E = %.6f V, I = %.5f A)\n", t, MODE_NAMES[M.mode], unew[M.iE], unew[M.iI]); flush(stdout))
                ydot0 = reset_derivative3d(R, unew, t)
                H = (t = [t], u = [copy(unew)], y = [diff_values3d(M, unew)], ydot0 = ydot0)
                dt = spec.dt0
                write_resume(dir, H, (t = t, t_mode_start = t_mode_start, dt = dt, mode = M.mode, sw_i = sw_i, nrej = nrej, nrec = nrec))
                continue
            end
        end
        t += h
        abs(t - tnext) < 1e-7 && (t = tnext)
        push!(H.t, t); push!(H.u, copy(unew)); push!(H.y, ynew)
        if length(H.t) > 3
            popfirst!(H.t); popfirst!(H.u); popfirst!(H.y)
        end
        dt_prop = h * clamp(0.9 * max(err, 1e-10)^(-1 / (order + 1)), 0.2, 2.0)
        dt = h < dt && t == tnext ? max(dt, dt_prop) : dt_prop
        is_switch = (spec.protocol === :replay && sw_i <= length(spec.switch_times) && t == spec.switch_times[sw_i]) ||
                    (spec.protocol === :events && M.mode in (OC_DCH, OC_CH) && abs(t - (t_mode_start + M.cell.t_rest)) < 1e-7)
        if is_switch
            record!(t, unew, "pre", r.iterations, h, err)
            set_mode!(M, next_mode(M.mode)); t_mode_start = t; sw_i += 1
            spec.protocol === :replay && sw_i > length(spec.switch_times) && set_mode!(M, DONE)
            if M.mode == DONE
                set_mode!(M, CC_DCH)
                ufin = copy(unew); rr = reinitialise3d!(R, ufin)
                record!(t, ufin, "post", rr.iterations, 0.0, 0.0)
                set_mode!(M, DONE)
            else
                rr = reinitialise3d!(R, unew)
                record!(t, unew, "post", rr.iterations, 0.0, 0.0)
                ydot0 = reset_derivative3d(R, unew, t)
                H = (t = [t], u = [copy(unew)], y = [diff_values3d(M, unew)], ydot0 = ydot0)
                dt = spec.dt0
            end
            verbose && (@printf("  switch at t = %.4f s -> %s (E = %.6f V)\n", t, MODE_NAMES[M.mode], unew[M.iE]); flush(stdout))
        else
            record!(t, unew, "step", r.iterations, h, err)
        end
        M.mode != DONE && write_resume(dir, H, (t = t, t_mode_start = t_mode_start, dt = dt, mode = M.mode, sw_i = sw_i,
                                                nrej = nrej, nrec = nrec))
    end
    close(sio); close(fio)
    M.mode == DONE && touch(joinpath(dir, "DONE"))
    wall = time() - t_wall
    verbose && (@printf("  %s: %d stored states, %d rejected, %d Newton iterations, %.1f s (columns %.1f s, global %.1f s)\n",
                        spec.name, nrec, nrej, S.stats.iterations, wall, S.t_cols, S.t_glob); flush(stdout))
    return (wall = wall, rejected = nrej, newton = S.stats.iterations, n = M.n, states = nrec)
end
