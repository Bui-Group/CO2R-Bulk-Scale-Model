# Diagnostic (Stage 3): one kernel iteration of the first pseudo-step from the Stage-3 initial state on M0 with the run's
# settings: the guard factor, then for a few damping factors α the weighted norms of the correction and of the simplified
# correction and the components that dominate the simplified correction (decoded, with their weights and states).
using SyngasJet, Printf, LinearAlgebra, SparseArrays, TOML
using SyngasJet: residual!, ptc_on!, decode_str, lY_idx, step_guard, load_state, AffineLU, kernel_services, build_weights!, wnorm
P = read_parameters()
sw3 = resolve_switches(3, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "frozen", "TRACE_UPDATE" => "log1p", "LOCAL_DTAU" => "factors",
                                          "DTAU_SOURCE" => "kgrowth", "SPECIES_NORM" => "yequiv"))
jp = JetProblem(P, "M0", sw3); jp.jac = SparseADJacobian(jp)
d2 = ARGS[1]; man = TOML.parsefile(joinpath(d2, "MANIFEST.toml"))
jp2 = JetProblem(P, "M0", resolve_switches(2, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable")))
u2, _ = load_state(joinpath(d2, "steady.bin"))
u = jet_initial_reacting(jp, jp2, u2); N = jp.ly.N
cfl = parse(Float64, get(ARGS, 2, "10"))
ptc_on!(jp, u, cfl)
plu = AffineLU(); S = kernel_services(jp, plu)
F = zeros(N); residual!(jp, F, u)
du, ok = S.factor_solve!(S.jac!(u), -F)
w = ones(N); build_weights!(w, u, S.blocks, P.afrac); S.reweight!(w, u)
s, gi = step_guard(jp, du, u)
dun = wnorm(du, w)
@printf("CFL %g: guard s %.3e at %s; ‖du‖_w %.3e; top components of |du|/w:\n", cfl, s, gi > 0 ? decode_str(jp, gi) : "-", dun)
q = abs.(du) ./ w; for k in sortperm(q; rev = true)[1:6]
    @printf("    %-22s du %.3e  w %.3e  u %.4g\n", decode_str(jp, k), du[k], w[k], u[k])
end
rt = SyngasJet.step_retraction(jp); rs = SyngasJet.correction_rescale(jp)
for a in (min(1.0, s), 1e-2 * min(1.0, s), 1e-4 * min(1.0, s))
    ut = similar(u); rt === nothing ? (ut .= u .+ a .* du) : rt(ut, u, du, a)
    Ft = zeros(N); residual!(jp, Ft, ut)
    db = S.resolve(-Ft); rs === nothing || rs(db, u, ut)
    dbn = wnorm(db, w)
    @printf("  α %.2e: ‖Δū‖_w %.3e against (1 − α/2)‖du‖_w %.3e (%s); top components of |Δū|/w:\n", a, dbn, (1 - a / 2) * dun,
            dbn <= (1 - a / 2) * dun ? "accepted" : "rejected")
    qq = abs.(db) ./ w; for k in sortperm(qq; rev = true)[1:5]
        @printf("    %-22s Δū %.3e  du %.3e  w %.3e  u %.4g → %.4g\n", decode_str(jp, k), db[k], du[k], w[k], u[k], ut[k])
    end
end
