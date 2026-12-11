# Diagnostic (Stage 4): the hottest cells of a converged Stage-4 state. For each: position, T, Bilger Z, the mass fractions,
# the excess enthalpy over adiabatic mixing at that Z (h − [Z h_F + (1 − Z) h_ox]), the Burke–Schumann T at that Z, the
# local viscous dissipation V Q_vd and heat release V q̇ (W per radian), μ_T/μ, and the cell's size.
# Usage: hot_lip_s4.jl <case dir> [n]
using SyngasJet, Printf, TOML
using SyngasJet: residual!, load_state, T_idx, NSOLVED, SPECIES, BurkeSchumann, bs_Y, h_mix, T_from_h, nasa_Cp_H_molar
P = read_parameters()
d = ARGS[1]; n = parse(Int, get(ARGS, 2, "12"))
man = TOML.parsefile(joinpath(d, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, "M0", sw); u, _ = load_state(joinpath(d, "steady.bin"))
cf = cell_fields(jp, u); st = cf.st; ly = jp.ly
q = zeros(jp.nc); R = zeros(2, jp.nc); residual!(jp, zeros(ly.N), u; pseudo = false, qvd = q, rates = R)
hF = h_mix(jp.th, jp.Yin[:, first(jp.m.range[:jet])], jp.T0); hO = h_mix(jp.th, jp.Yamb, jp.T0)
bs = BurkeSchumann(jp.ch, jp.th, jp.Yin[:, first(jp.m.range[:jet])], jp.Yamb, jp.T0)
dH = jp.th.nasa.dHf
@printf("state %s: T_max %.1f K; cells above 2300 K: %d\n", d, maximum(cf.T), count(>(2300), cf.T))
for c in sortperm(cf.T; rev = true)[1:n]
    i, j = ly.cell_i[c], ly.cell_j[c]; V = jp.rc[i] * jp.dr[i] * jp.dz[j]
    Z = clamp(cf.Z[c], 0.0, 1.0); hmixZ = Z * hF + (1 - Z) * hO
    Tbs = T_from_h(jp.th, bs_Y(bs, Z), hmixZ; T0 = P.Th_T0, maxit = Int(P.Th_maxit), tol = P.Th_tol)[1]
    qdot = -sum(R[jr, c] * sum(jp.ch.nu[s, jr] * nasa_Cp_H_molar(jp.th.nasa, s, cf.T[c])[2] for s in 1:6) for jr in 1:2)
    @printf("(i=%d, j=%d) r %.3f mm z−L_p %.3f mm (Δr %.1f µm, Δz %.1f µm): T %.1f K, Z %.4f, T_BS(Z) %.1f K, h − h_mix(Z) %+.3e J/kg; V Q_vd %.3e W, V q̇ %.3e W; μ_T/μ %.2f; u %.2f v %.2f\n",
            i, j, 1e3 * jp.rc[i], 1e3 * (jp.zc[j] - jp.m.Lp), 1e6 * jp.dr[i], 1e6 * jp.dz[j], cf.T[c], cf.Z[c], Tbs, st.h[c] - hmixZ, V * q[c], V * qdot,
            cf.muTmu[c], cf.u[c], cf.v[c])
    @printf("    Y %s\n", join([@sprintf("%s %.3e", SPECIES[s], cf.Y[s, c]) for s in 1:6], "  "))
end
