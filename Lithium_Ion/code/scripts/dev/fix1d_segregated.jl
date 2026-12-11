# fix1d sandbox, DEV ONLY (never a production default): does the reference's own segregated time stepping explain the
# inventory-like part (A) of the offset against R1? The 1D cell (reference particle: 10 cube-root linear elements,
# consistent mass; lumped T) is stepped on the reference's own steps (every R1 time, as stops=ref), BDF order 1 after
# each start or switch and variable-step BDF2 after it (max order 2, sol3/t1), and each step is solved as the
# reference's solver log and dmodel.xml describe (sol3/t1/se1, report 3.3.1.7.2, solver log steps 119-173):
#   groups in order: [phi_l, phi_s, i_app] (Jacobian every sweep, Newton, two solves per sweep: Res +4, Jac +2,
#   Sol +4 per step), [c_l] (Jacobian once per step), [c_s negative] (Jacobian "minimal": frozen, rebuilt when the
#   step size changes, as the log's count 41 -> 42 at the step-size change of step 125), [c_s positive] (the same,
#   constant damping 0.8: subdamp 1 -> 0.8), [T] (Jacobian once per step); exactly two sweeps per step (every logged
#   step: Res/Sol +2 per group); predictor: linear extrapolation of the last two states; no error control (the steps
#   are replayed).
# Against it: the fully converged solution on the same steps (monolithic Newton, rtol 1e-10). Tracked per step: the
# cell voltage, the total lithium (particles + electrolyte, conserved exactly by the converged solution), the
# negative electrode's solid lithium (the inventory moved) and the charge passed.
#   julia --project=. scripts/dev/fix1d_segregated.jl [variant ...]
# variants: conv (converged), seg2 (as logged), seg1, seg3, seg10, seg2_jupd (particle Jacobians every sweep),
# seg2_nodamp (no 0.8), seg2_tol (sweeps until the update is within the time tolerance, max 10), seg2_aa (Anderson
# acceleration, depth 1, on the sweep), and the same with _mix (MIXING_HEAT = :approx).
using LiIon3D, Printf, SparseArrays, LinearAlgebra, ForwardDiff, Dates
const L3 = LiIon3D
const OUT = joinpath(L3.REPO, "output_fix1d", "segregated")
mkpath(OUT)
const PT = load_param_table()
const R1T, R1E = L3.reference_voltage()
const SW = L3.reference_switch_times()
const CUR = Ref{Any}(nothing)
const DEBUG = Ref(parse(Int, get(ENV, "FX_DEBUG", "0")))

struct SegOpts
    sweeps::Int             # sweeps per step (or the maximum with tol)
    tol::Bool               # stop when the weighted update ≤ 1 (rtol 1e-3, atol 0.1 × 1e-3 × scale)
    jac_particles::Symbol   # :logged (frozen, rebuilt on a step-size change) or :every
    damp_pos::Float64
    aa::Bool
end

function build(mix::Symbol)
    # the salt equation in the reference's substituted form (migration replaced by the charge balance: the weak form
    # of pce1 in the report, (1 - t+) i_v / F with constant t+), as its segregated c_l group sees it
    cell = build_cell(PT; THERMAL = true, MIXING_HEAT = mix, SALT_FORM = :substituted)
    m = build_mesh(cell; Nneg = 16, Nsep = 6, Npos = 16, qneg = 1.25, qpos = 1.25, Nr_neg = 10, Nr_pos = 10)
    ctx = make_ctx(:fv, cell, m; PARTICLE_MASS = :consistent)
    return cell, m, ctx
end

function groups(ctx)
    ly, m = ctx.ly, ctx.mesh
    g1 = sort(vcat(ly.phil, filter(>(0), ly.phis), ly.iapp))
    g2 = copy(ly.c)
    g3 = reduce(vcat, [collect(ly.th[i]) for i in 1:m.nn if m.elec[i] == 1])
    g4 = reduce(vcat, [collect(ly.th[i]) for i in 1:m.nn if m.elec[i] == 2])
    g5 = ly.T > 0 ? [ly.T] : Int[]
    return [g1, g2, g3, g4, g5]
end

function jac!(J, F, u, ctx)
    ForwardDiff.jacobian!(J, (Fo, x) -> L3.residual!(Fo, x, ctx), F, u)
    return J
end

"Solid lithium of the negative electrode per unit area (mol/m²): the inventory the current moves."
function li_neg(ctx, u)
    m, ly, el = ctx.mesh, ctx.ly, ctx.cell.neg
    s = 0.0
    for i in 1:m.nn
        m.elec[i] == 1 || continue
        s += m.Ved[i] * el.epss * el.csmax * 3 * sum(m.Mr[1] .* u[ly.th[i]])
    end
    return s
end

"One step by the segregated sweeps. Jacobian caches in `st` (particle Jacobians kept across steps)."
function seg_step!(u, ctx, G, o::SegOpts, st)
    n = length(u); F = zeros(n); J = zeros(n, n)
    dtkey = (ctx.dt, ctx.a)
    fixed = Dict{Int,Any}()
    prev = nothing; prevf = nothing
    sweeps = 0
    for k in 1:o.sweeps
        u0 = copy(u)
        maxw = 0.0
        for (gi, g) in enumerate(G)
            isempty(g) && continue
            CUR[] = (k, gi, extrema(u[G[3]]), extrema(u[G[4]]), extrema(exp.(u[G[2]])))
            if gi == 1                                         # Newton, Jacobian every sweep, two solves
                L3.residual!(F, u, ctx); jac!(J, F, u, ctx)
                Jg = lu(J[g, g])
                for _ in 1:2
                    L3.residual!(F, u, ctx)
                    u[g] .-= Jg \ F[g]
                end
                all(isfinite, u) || error("non-finite after group 1, sweep $k (dt $(ctx.dt), mode $(ctx.mode))")
                continue
            end
            L3.residual!(F, u, ctx)
            if gi in (3, 4)
                key = (gi, dtkey)
                if o.jac_particles === :every || !haskey(st, gi) || st[gi][1] != dtkey
                    jac!(J, F, u, ctx); st[gi] = (dtkey, lu(J[g, g]))
                    L3.residual!(F, u, ctx)
                end
                Jg = st[gi][2]
            else                                               # c_l and T: once per step
                if !haskey(fixed, gi)
                    jac!(J, F, u, ctx); fixed[gi] = lu(J[g, g])
                    L3.residual!(F, u, ctx)
                end
                Jg = fixed[gi]
            end
            d = -(Jg \ F[g])
            gi == 4 && (d .*= o.damp_pos)
            u[g] .+= d
            all(isfinite, u) || error("non-finite after group $gi, sweep $k (dt $(ctx.dt), mode $(ctx.mode))")
        end
        sweeps = k
        if o.aa && prev !== nothing                           # Anderson, depth 1, on the sweep map u0 -> u
            f1 = u .- u0; f0 = prevf
            df = f1 .- f0
            γ = dot(df, f1) / max(dot(df, df), 1e-300)
            unew = u .- γ .* (u .- prev[2])
            prev = (u0, copy(u)); prevf = f1
            u .= unew
        else
            prev = (u0, copy(u)); prevf = u .- u0
        end
        if o.tol                                               # weighted update of the differential unknowns
            # the reference's weights: rtol 1e-3, atol = 0.1 rtol x scale (c_l 1000, c_s 1e4 mol/m3, T ~ 300 K)
            w = 0.0
            for j in ctx.ly.diff
                bl = ctx.ly.block[j]
                wj = bl == 1 ? abs(u[j] - u0[j]) / (0.1 / exp(u[j]) + 1e-3) :                 # ln c_l
                     bl == 4 ? abs(u[j] - u0[j]) / (1.0 / ctx.cell.neg.csmax + 1e-3 * abs(u[j])) :   # θ
                     abs(u[j] - u0[j]) / (0.03 + 1e-3 * abs(u[j]))                           # T
                w = max(w, wj)
            end
            w <= 1 && break
        end
    end
    return sweeps
end

function run_variant(name; mix = :none, opts = nothing)
    cell, m, ctx = build(mix)
    it = Integrator(ctx)
    _, u, _ = L3.initialise(it)
    G = groups(ctx)
    times = sort(unique(R1T))
    rows = []
    Li0 = sum(L3.lithium_total(ctx, u)); ln0 = li_neg(ctx, u)
    rec(t, tag) = push!(rows, (t = t, tag = tag, E = L3.cell_voltage(ctx, u), Li = (sum(L3.lithium_total(ctx, u)) - Li0) / Li0,
                               qneg = (ln0 - li_neg(ctx, u)) * L3.F_CONST, i = u[ctx.ly.iapp], T = ctx.ly.T > 0 ? u[ctx.ly.T] : NaN))
    rec(0.0, "init")
    H = [(0.0, copy(u))]
    st = Dict{Int,Any}()
    swi = 1
    for t in times[2:end]
        tn, un = H[end]
        dt = t - tn
        order = length(H) >= 2 ? 2 : 1
        h1 = order == 2 ? tn - H[end-1][1] : NaN
        L3.set_bdf!(ctx, dt, order, h1)
        ctx.Sn .= L3.storage(ctx, un)
        order == 2 && (ctx.Snm1 .= L3.storage(ctx, H[end-1][2]))
        u .= order == 2 ? un .+ (dt / h1) .* (un .- H[end-1][2]) : un
        if opts === nothing
            r = L3.solve!(it, u); r.converged || error("$name: step to $t failed")
        else
            try
                seg_step!(u, ctx, G, opts, st)
            catch e
                println("  FAILED at t = $t (dt $dt, order $order): ", sprint(showerror, e), " | sweep, group, x, y, c_l ranges: ", CUR[]); flush(stdout)
                rethrow()                                      # the variant stops here
            end
            if DEBUG[] > 0
                Fd = zeros(length(u)); L3.residual!(Fd, u, ctx)
                @printf("  dbg t %.4f dt %.4f order %d |F| per group %s E %.6f\n", t, dt, order,
                        join([@sprintf("%.1e", isempty(g) ? 0.0 : maximum(abs, Fd[g])) for g in G], " "), L3.cell_voltage(ctx, u))
                DEBUG[] -= 1
            end
            all(isfinite, u) || error("$name: non-finite state at t = $t")
        end
        rec(t, "step")
        push!(H, (t, copy(u)))
        if swi <= length(SW) && abs(t - SW[swi]) < 1e-6        # a switch: mode, consistent re-initialisation, BDF restart
            ctx.mode = L3.next_mode(ctx.mode)
            L3.reinitialise!(it, u)
            rec(t, "post")
            H = [(t, copy(u))]
            swi += 1
        end
    end
    # R1 comparison (pre/post at the switches as the decoded table's duplicates)
    open(joinpath(OUT, "$name.csv"), "w") do f
        println(f, "t_s,tag,E_V,diff_mV,Li_rel,q_neg_C_m2,i_app,T_K")
        k = 1
        for r in rows
            while k <= length(R1T) && R1T[k] < r.t - 1e-6
                k += 1
            end
            kk = k
            r.tag == "post" && kk + 1 <= length(R1T) && R1T[kk+1] == R1T[kk] && (kk += 1)
            d = (kk <= length(R1T) && abs(R1T[kk] - r.t) < 1e-6) ? 1e3 * (r.E - R1E[kk]) : NaN
            @printf(f, "%.6f,%s,%.9f,%.6f,%.6e,%.6f,%.6f,%.6f\n", r.t, r.tag, r.E, d, r.Li, r.qneg, r.i, r.T)
        end
    end
    lim = maximum(abs(r.Li) for r in rows)
    at(tt) = rows[findfirst(r -> abs(r.t - tt) < 0.5 && r.tag == "step", rows)]
    @printf("%-14s Li drift max %.2e | q_neg at 3079 s %.3f C/m2 | E(3576) %.6f V | E(4480) %.6f | E(3059) %.6f\n",
            name, lim, at(3079.165).qneg, at(3576.3).E, at(4480.1).E, at(3059.19).E)
    flush(stdout)
end

const VARIANTS = Dict(
    "conv" => nothing,
    "seg2" => SegOpts(2, false, :logged, 0.8, false),
    "seg1" => SegOpts(1, false, :logged, 0.8, false),
    "seg3" => SegOpts(3, false, :logged, 0.8, false),
    "seg10" => SegOpts(10, false, :logged, 0.8, false),
    "seg2_jupd" => SegOpts(2, false, :every, 0.8, false),
    "seg2_nodamp" => SegOpts(2, false, :logged, 1.0, false),
    "seg2_tol" => SegOpts(10, true, :logged, 0.8, false),
    "seg2_aa" => SegOpts(2, false, :logged, 0.8, true),
)

println("== fix1d segregated emulation: ", now())
for a in (isempty(ARGS) ? ["conv", "seg2"] : ARGS)
    mix = endswith(a, "_mix") ? :approx : :none
    base = replace(a, "_mix" => "")
    haskey(VARIANTS, base) || error("unknown variant $a")
    t0 = time()
    try
        run_variant(a; mix, opts = VARIANTS[base])
    catch e
        println("$a: did not complete (", sprint(showerror, e)[1:min(end, 160)], ")")
    end
    @printf("   (%.1f s)\n", time() - t0)
end
println("== done ", now())
