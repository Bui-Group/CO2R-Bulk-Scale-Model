# Diagnostic (operator, 2026-11-24; O-35): the species solve of one sweep of PTC_STEP = :segregated, opened up. From a saved
# state: the flow group as the sweep takes it, then the species block's raw correction before the limiter: its largest
# entries with the row's right-hand side, diagonal, pseudo-time part d_τ and largest entry, and the cell's composition; the
# far corner cell's own block; the worst row entry by entry.
# Usage: julia -t <threads> sweep_species_first.jl <case dir> <mesh> <state, relative to the case dir> [CFL; default 1] [rows shown; default 8] [dtau | transport: SEG_DIAG; default dtau]
using SyngasJet, Printf, TOML, LinearAlgebra, SparseArrays
using SyngasJet: load_state, residual!, ptc_on!, sweep_groups, sweep_rowops, kernel_services, AffineLU, factor_solve!, sweep_phase!,
                 clip_correction!, step_retraction, decode_str, cell_fields, species_index, decode, sweep_transport_diag, lY_idx
P = read_parameters()
d, mesh, fs = ARGS[1:3]; cfl = parse(Float64, get(ARGS, 4, "1")); nshow = parse(Int, get(ARGS, 5, "8"))
man = TOML.parsefile(joinpath(d, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw); ly = jp.ly
u, _ = load_state(joinpath(d, fs)); v = copy(u)
sweep_phase!(jp, true); ptc_on!(jp, u, cfl)
S = kernel_services(jp, AffineLU()); N = length(u); F = zeros(N); retract = step_retraction(jp)
sp = (:CO, :H2, :O2, :CO2, :H2O); idx = [species_index(s) for s in sp]
for g in sweep_groups(jp)
    residual!(jp, F, v); ops = sweep_rowops(jp, v, F)
    Jp = ops[1] * S.jac!(v) - Diagonal(ops[2]); dtau = ops[3]
    Jg = Jp[g.idx, g.idx]; nfl = 0
    tp = get(ARGS, 6, "dtau") == "transport" ? sweep_transport_diag(jp, Jg, g, v) : nothing
    for (l, k) in enumerate(g.idx)
        lo = tp === nothing ? dtau[k] : dtau[k] + tp[l]
        dtau[k] > 0 && Jg[l, l] < lo && (Jg[l, l] = lo; nfl += 1)
    end
    if g.name === :species                                  # the worst cell's own block before and after the rule
        global cw = something(tryparse(Int, get(ARGS, 7, "")), ly.cell_id[ly.nr, ly.nz])
        kk = [lY_idx(ly, cw, q) for q in 1:SyngasJet.NSOLVED]; ll = [findfirst(==(k), g.idx) for k in kk]
        println("  the block of cell (i=$(ly.cell_i[cw]),j=$(ly.cell_j[cw])), rows and columns ", join((decode_str(jp, k) for k in kk), " "), ":")
        for a in ll; println("    ", join((@sprintf("%+.2e", Jg[a, b]) for b in ll), " ")); end
    end
    bg = -(ops[1] * F)[g.idx]
    dg, ok = factor_solve!(AffineLU(:umfpack), Jg, bg)
    r = Jg * dg .- bg
    @printf("group %s: %d unknowns, diagonal floored in %d rows; max|b| %.2e, max|J d − b| %.2e; max|d| %.2e\n", g.name, length(g.idx), nfl,
            maximum(abs, bg), maximum(abs, r), maximum(abs, dg))
    if g.name === :species
        sc = [SyngasJet.is_log_unknown(jp, k) ? exp(v[k]) : 1.0 for k in g.idx]       # the same system with its columns in φ instead of ln φ
        Js = Jg * Diagonal(1 ./ sc); ys, oks = factor_solve!(AffineLU(:umfpack), Js, bg)
        @printf("  columns scaled to the transported variables: max|J y − b| %.2e (%.1e of max|b|); unscaled: %.1e of max|b|; largest |y| %.2e; max|y/φ − d| / max|d| %.2e\n",
                maximum(abs, Js * ys .- bg), maximum(abs, Js * ys .- bg) / maximum(abs, bg), maximum(abs, r) / maximum(abs, bg), maximum(abs, ys), maximum(abs, ys ./ sc .- dg) / maximum(abs, dg))
        try
            yp, okp = factor_solve!(AffineLU(:pardiso), Js, bg); dp, okd = factor_solve!(AffineLU(:pardiso), Jg, bg)
            @printf("  Pardiso: scaled %.1e of max|b|, unscaled %.1e of max|b|\n", maximum(abs, Js * yp .- bg) / maximum(abs, bg), maximum(abs, Jg * dp .- bg) / maximum(abs, bg))
        catch e
            println("  Pardiso failed: ", sprint(showerror, e)[1:min(end, 200)])
        end
        cf = cell_fields(jp, v)
        println("  the chosen cell, per species: Y, right-hand side b, ΔY of the scaled solve, conservative residual F; the cell's continuity residual ", F[SyngasJet.p_idx(ly, cw)])
        for q in 1:SyngasJet.NSOLVED
            k = lY_idx(ly, cw, q); l = findfirst(==(k), g.idx)
            @printf("    %-20s Y %.3e  b %+.3e  ΔY %+.3e  F %+.3e  d_tau %.3e  transport part %.3e\n", decode_str(jp, k), exp(v[k]), bg[l], ys[l], F[k], dtau[k], tp === nothing ? NaN : tp[l])
        end
        @printf("    T %.0f  k %.2e  w %.2e  u %.2f  v %.2f  rho %.3f  dtau %.2e\n", cf.T[cw], cf.k[cw], cf.w[cw], cf.u[cw], cf.v[cw], cf.rho[cw], jp.dtau[cw])
        Jt = sparse(transpose(Jg)); rvj = rowvals(Jt); nzj = nonzeros(Jt)
        rs = [maximum(abs, view(nzj, nzrange(Jt, l))) for l in 1:length(bg)]     # the row's largest entry
        @printf("  rows whose own scaled residual |J d − b| / max|row| exceeds 1e-6: %d\n", count(l -> abs(r[l]) > 1e-6 * rs[l], eachindex(r)))
        for l in sortperm(abs.(dg); rev = true)[1:nshow]
            k = g.idx[l]; i, j, f = decode(ly, k); c = ly.cell_id[i, j]
            @printf("  %-22s d %+.3e  b %+.3e  diag %+.3e  d_tau %.3e  max|row| %.3e  resid %+.2e | %s  T %.0f k %.1e w %.1e\n", decode_str(jp, k), dg[l], bg[l],
                    Jg[l, l], dtau[k], rs[l], r[l], join((@sprintf("%s %.1e", s, cf.Y[q, c]) for (s, q) in zip(sp, idx)), " "), cf.T[c], cf.k[c], cf.w[c])
        end
        l1 = argmax(abs.(dg)); k1 = g.idx[l1]; i1, j1, _ = decode(ly, k1); c1 = ly.cell_id[i1, j1]      # the worst row, entry by entry
        @printf("  row of %s: F (conservative) %+.3e, the cell's continuity residual %+.3e, E-row right-hand side %+.3e\n", decode_str(jp, k1), F[k1], F[SyngasJet.p_idx(ly, c1)], bg[l1])
        for t in nzrange(Jt, l1)
            abs(nzj[t]) > 1e-3 * rs[l1] || rvj[t] == l1 || continue
            @printf("    %-22s J′ %+.3e  d %+.3e  product %+.3e\n", decode_str(jp, g.idx[rvj[t]]), nzj[t], dg[rvj[t]], nzj[t] * dg[rvj[t]])
        end
        # how many trace unknowns ask for more than the limiter's rise (ΔY = dY_max)
        lYg = log(P.guard_Yguard)
        big = [l for (l, k) in enumerate(g.idx) if v[k] < lYg && dg[l] * exp(v[k]) > P.guard_dY]
        @printf("  trace unknowns asking for a rise above ΔY_max: %d\n", length(big))
        break
    end
    dd = zeros(N); dd[g.idx] .= dg; clip_correction!(jp, dd, v); dd .*= g.damping
    utr = similar(v); retract === nothing ? (utr .= v .+ dd) : retract(utr, v, dd, 1.0); copyto!(v, utr)
end
