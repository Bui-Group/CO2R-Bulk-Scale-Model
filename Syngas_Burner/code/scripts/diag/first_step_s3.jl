# Diagnostic (Stage 3): the first Newton correction from the Stage-3 initial state (§7.3: the converged Stage-2 M0 state with
# the Burke–Schumann composition) on M0: the steady residual by group, the corrections by unknown group at two CFLs, the state
# at the worst cells (Z, Y_O2, Y_CO, Y_CO2, ρ, the rates).
using SyngasJet, Printf, LinearAlgebra, SparseArrays, TOML
using SyngasJet: residual!, ptc_on!, decode_str, lY_idx, lk_idx, lw_idx, uN_idx, vE_idx, p_idx, step_guard, load_state
P = read_parameters()
sw3 = resolve_switches(3, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "frozen", "TRACE_UPDATE" => "log1p", "LOCAL_DTAU" => "factors",
                                          "DTAU_SOURCE" => "kgrowth"))
jp = JetProblem(P, "M0", sw3); jp.jac = SparseADJacobian(jp)
d2 = ARGS[1]
man = TOML.parsefile(joinpath(d2, "MANIFEST.toml"))
jp2 = JetProblem(P, "M0", resolve_switches(2, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable")))
u2, _ = load_state(joinpath(d2, "steady.bin"))
u = jet_initial_reacting(jp, jp2, u2); ly = jp.ly
cf = cell_fields(jp, u); R = zeros(2, jp.nc); residual!(jp, zeros(ly.N), u; pseudo = false, rates = R)
groups = Dict("p" => [p_idx(ly, c) for c in 1:jp.nc], "u" => filter(>(0), [uN_idx(ly, c) for c in 1:jp.nc]),
              "v" => filter(>(0), [vE_idx(ly, c) for c in 1:jp.nc]), "lk" => [lk_idx(ly, c) for c in 1:jp.nc], "lw" => [lw_idx(ly, c) for c in 1:jp.nc])
for q in 1:NSOLVED
    groups["lY_$(SPECIES[q])"] = [lY_idx(ly, c, q) for c in 1:jp.nc]
end
F0 = zeros(ly.N); residual!(jp, F0, u; pseudo = false)
println("steady residual at the Stage-3 initial state, largest |F| per group:")
for (g, ks) in sort(collect(groups); by = first)
    k = ks[argmax(abs.(F0[ks]))]; @printf("  %-8s %.3e at %s\n", g, abs(F0[k]), decode_str(jp, k))
end
cellinfo(c) = @sprintf("Z %.4f, Y_O2 %.2e, Y_CO %.2e, Y_CO2 %.2e, ρ %.4f, r1 %.3e, r2 %.3e, u %.2f, k %.3g, ω %.3g", cf.Z[c], cf.Y[2, c], cf.Y[1, c],
                       cf.Y[3, c], cf.rho[c], R[1, c], R[2, c], cf.u[c], cf.k[c], cf.w[c])
for cfl in (10.0, 0.1)
    ptc_on!(jp, u, cfl)
    F = zeros(ly.N); residual!(jp, F, u)
    du = -(lu(jp.jac(u)) \ F)
    @printf("CFL %g: ‖du‖∞ %.3e, non-finite %d\n", cfl, maximum(abs, filter(isfinite, du)), count(!isfinite, du))
    for (g, ks) in sort(collect(groups); by = first)
        o = sortperm(abs.(du[ks]); rev = true)[1:2]
        println(@sprintf("  %-8s ", g), join([@sprintf("%s du=%.2e (u=%.3g)", decode_str(jp, ks[k]), du[ks[k]], u[ks[k]]) for k in o], "; "))
    end
    s, gi = step_guard(jp, du, u); println("  guard s = $s at ", gi > 0 ? decode_str(jp, gi) : "-")
end
for (i, j) in ((43, 134), (40, 156), (31, 157), (20, 160))
    c = jp.cid[i, j]; println(@sprintf("cell (%d,%d) z_exp/D %.2f r/D %.3f: ", i, j, (jp.zc[j] - jp.m.Lp) / P.D, jp.rc[i] / P.D), cellinfo(c))
end
println("Z_st ", SyngasJet.BurkeSchumann(jp.ch, jp.th, jp.Yin[:, 1], jp.Yamb, jp.T0).Zst)
