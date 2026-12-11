# A27 check 1: the approximate heat of mixing evaluated literally as the reference defines it, on our cached states,
# against heat_components (src/p2d_fv.jl). The reference's compiled variables (model report, docs/comsol_report/
# extracted/variables.csv, porous-electrode reaction nodes):
#   Qmix_tot_pce = iv_per1 * eta_conc_therm                                  [W/m^3]
#   eta_conc_therm = Etherm_per1 - subst(Etherm_per1, liion2.cs_surface, liion2.cs_average)
#   Etherm_per1 = Eeq_per1 + dEeqdT_per1 * minput_temperature
#   Eeq_per1 = Eeq_neg(liion2.cs_surface/csmax_neg) (negative, user-defined: cs_surface appears literally)
#            = material.Eeq (positive: the material's model input; whether subst reaches it is A23)
#   iv_per1 = iloc_per1 * Av, Av = shape_type_nr * epss / rp, shape_type_nr = 3
#   cs_surface = xdsurfop(cs), cs_average = shape_type_nr * xdintop(cs * X^2) / 1[m^3], X in [0, 1]
# Here cs_average is the exact integral of the piecewise-linear particle profile (Simpson per element, exact for the
# cubic integrand), independently of the lumped masses the residual uses.
#   julia --project=. scripts/check_mixing_literal.jl [run_dir]

using LiIon3D, Printf
const L3 = LiIon3D

dir = isempty(ARGS) ? joinpath(L3.REPO, "output_stage2", "s2_thermal_replay") : ARGS[1]
pt = load_param_table()
cell = build_cell(pt; THERMAL = true)
m = build_mesh(cell; Nneg = 16, Nsep = 6, Npos = 16, qneg = 1.25, qpos = 1.25, Nr_neg = 40, Nr_pos = 40)
ctx = make_ctx(:fv, cell, m)
n = ctx.ly.n
U = reshape(reinterpret(Float64, read(joinpath(dir, "states.bin"))), n, :)
lines = readlines(joinpath(dir, "steps.csv")); hdr = split(lines[1], ',')
tcol = findfirst(==("t"), hdr); gcol = findfirst(==("tag"), hdr)

"3 ∫₀¹ c(X) X² dX of the piecewise-linear profile, Simpson per element (exact: the integrand is cubic)."
function particle_average(X, c)
    s = 0.0
    for e in 1:length(X)-1
        a, b = X[e], X[e+1]; h = b - a; mid = (a + b) / 2
        f(x) = (c[e] + (c[e+1] - c[e]) * (x - a) / h) * x^2
        s += h / 6 * (f(a) + 4f(mid) + f(b))
    end
    return 3s
end

worst = 0.0; qmax = 0.0; Eneg = 0.0; Epos = 0.0; tprev = NaN; qprev = (0.0, 0.0)
for k in 1:size(U, 2)
    v = split(lines[k+1], ','); v[gcol] in ("init", "step", "pre", "post") || continue
    u = U[:, k]; t = parse(Float64, v[tcol])
    T = u[ctx.ly.T]
    hc = L3.heat_components(ctx, u)
    lit = [0.0, 0.0]
    for i in 1:m.nn
        kk = m.elec[i]; kk == 0 && continue
        el = L3.electrode(cell, kk)
        θ = u[ctx.ly.th[i]]
        cs = el.csmax .* θ
        cl = exp(u[ctx.ly.c[i]])
        il, _ = L3.iloc(cell, el, θ[end], cl, L3.phis_val(u, ctx.ly, i), u[ctx.ly.phil[i]], T)
        Av = 3 * el.epss / el.rp
        iv = il * Av
        csavg = particle_average(m.X[kk], cs)
        Etherm(c) = L3.eeq(cell, el, c / el.csmax, T) + L3.dEeqdT(cell, el, c / el.csmax) * T
        lit[kk] += m.Ved[i] * iv * (Etherm(cs[end]) - Etherm(csavg))         # W per m² of paired area
    end
    for (a, b) in ((lit[1], hc.mix_neg), (lit[2], hc.mix_pos))
        global worst = max(worst, abs(a - b)); global qmax = max(qmax, abs(a))
    end
    if isfinite(tprev)
        global Eneg += 0.5 * (lit[1] + qprev[1]) * (t - tprev) * cell.A_pos
        global Epos += 0.5 * (lit[2] + qprev[2]) * (t - tprev) * cell.A_pos
    end
    global tprev = t; global qprev = (lit[1], lit[2])
end
@printf("literal mixing heat vs heat_components: largest difference %.2e of the largest value (%.4f W/m²) over %d states\n",
        worst / qmax, qmax, size(U, 2))
@printf("literal mixing heat over the cycle: negative %.1f J, positive %.1f J (nonzero: the substitution acts on the\n", Eneg, Epos)
@printf("negative's E_eq, whose expression contains liion2.cs_surface literally)\n")
open(joinpath(L3.REPO, "docs", "stage2", "mixing_literal_check.csv"), "w") do f
    println(f, "check,value")
    @printf(f, "largest difference literal vs heat_components relative to the largest value,%.3e\n", worst / qmax)
    @printf(f, "literal mixing heat negative over the cycle (J),%.3f\n", Eneg)
    @printf(f, "literal mixing heat positive over the cycle (J),%.3f\n", Epos)
end
