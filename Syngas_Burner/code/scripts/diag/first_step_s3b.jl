# Diagnostic (Stage 3): the first Newton correction of the first pseudo-step from the Stage-3 initial state on M0, taken apart.
# For θ_r = 1 and θ_r = 0: the backward error of the sparse solve, the largest corrections of each unknown group (decoded,
# with the cell's position, Stage-2 Z, mass fractions, EDM rates and local Δτ), the Y-space size of the species corrections
# (Y Δℓ), and the same with the flow, k and ω frozen (the species block alone).
using SyngasJet, Printf, LinearAlgebra, SparseArrays, TOML
using SyngasJet: residual!, ptc_on!, decode, decode_str, lY_idx, lk_idx, lw_idx, p_idx, uN_idx, vE_idx, load_state, AffineLU,
                 kernel_services, cell_fields, NSOLVED, SPECIES
P = read_parameters()
sw3 = resolve_switches(3, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "frozen", "TRACE_UPDATE" => "log1p", "LOCAL_DTAU" => "factors",
                                          "DTAU_SOURCE" => "kgrowth", "SPECIES_NORM" => "yequiv"))
jp = JetProblem(P, "M0", sw3); jp.jac = SparseADJacobian(jp)
d2 = ARGS[1]; man = TOML.parsefile(joinpath(d2, "MANIFEST.toml"))
jp2 = JetProblem(P, "M0", resolve_switches(2, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable")))
u2, _ = load_state(joinpath(d2, "steady.bin"))
cf2 = cell_fields(jp2, u2)
u = jet_initial_reacting(jp, jp2, u2); N = jp.ly.N; ly = jp.ly
cfl = parse(Float64, get(ARGS, 2, "10"))
Lp = jp.m.Lp
isY = [lY_idx(ly, c, q) for c in 1:jp.nc for q in 1:NSOLVED]
cellof(k) = (d = decode(ly, k); jp.cid[d[1], d[2]])
function describe(c, du, rates)
    i, j = ly.cell_i[c], ly.cell_j[c]
    Ys = [exp(u[lY_idx(ly, c, q)]) for q in 1:NSOLVED]
    @printf("      cell (i=%d, j=%d) r %.3f mm, z−L_p %.3f mm, Z₂ %.4g, Δτ %.3e s, rates %.3e %.3e kmol/m³/s\n", i, j, 1e3 * jp.rc[i],
            1e3 * (jp.zc[j] - Lp), cf2.Z[c], jp.dtau[c], rates[1, c], rates[2, c])
    @printf("      Y    %s\n", join([@sprintf("%s %.3e", SPECIES[q], Ys[q]) for q in 1:NSOLVED], "  "))
    @printf("      ΔY   %s\n", join([@sprintf("%s %+.3e", SPECIES[q], Ys[q] * du[lY_idx(ly, c, q)]) for q in 1:NSOLVED], "  "))
    @printf("      Δℓk %+.3e  Δℓω %+.3e  Δp %+.3e  Δu_N %s  Δv_E %s\n", du[lk_idx(ly, c)], du[lw_idx(ly, c)], du[p_idx(ly, c)],
            uN_idx(ly, c) > 0 ? @sprintf("%+.3e", du[uN_idx(ly, c)]) : "-", vE_idx(ly, c) > 0 ? @sprintf("%+.3e", du[vE_idx(ly, c)]) : "-")
end
for thr in (1.0, 0.0)
    jp.theta_r = thr
    ptc_on!(jp, u, cfl)
    plu = AffineLU(); S = kernel_services(jp, plu)
    F = zeros(N); rates = zeros(2, jp.nc); residual!(jp, F, u; rates = rates)
    J = S.jac!(u)
    du, ok = S.factor_solve!(J, -F)
    lr = J * du + F
    @printf("\n=== θ_r = %g, CFL %g: ‖F‖∞ %.3e; backward error ‖J du + F‖∞/(‖J‖∞‖du‖∞ + ‖F‖∞) %.3e; ‖J du + F‖∞/‖F‖∞ %.3e\n", thr, cfl,
            norm(F, Inf), norm(lr, Inf) / (opnorm(J, Inf) * norm(du, Inf) + norm(F, Inf)), norm(lr, Inf) / norm(F, Inf))
    # the largest Y-space species corrections
    dY = [exp(u[k]) * du[k] for k in isY]
    println("  largest |Y Δℓ| (species, linear):")
    for m in sortperm(abs.(dY); rev = true)[1:4]
        k = isY[m]; @printf("    %-22s Y Δℓ %+.3e (Δℓ %+.3e)\n", decode_str(jp, k), dY[m], du[k]); describe(cellof(k), du, rates)
    end
    for (nm, sel) in (("Δp", k -> decode(ly, k)[3] === :p), ("Δu, Δv", k -> decode(ly, k)[3] in (:u, :v)),
                      ("Δℓk, Δℓω", k -> decode(ly, k)[3] in (:lk, :lw)))
        ks = [k for k in 1:N if sel(k)]
        println("  largest |$nm|:")
        for m in sortperm(abs.(du[ks]); rev = true)[1:3]
            k = ks[m]; @printf("    %-22s %+.3e\n", decode_str(jp, k), du[k]); describe(cellof(k), du, rates)
        end
    end
    # the species block alone (flow, p, k, ω frozen)
    Js = J[isY, isY]; dus = zeros(N); dus[isY] = lu(Js) \ (-F[isY])
    dYs = [exp(u[k]) * dus[k] for k in isY]
    @printf("  species block alone: max |Y Δℓ| %.3e, max |Δℓ| over Y ≥ Y_guard %.3e\n", maximum(abs.(dYs)),
            maximum(abs(dus[k]) for k in isY if exp(u[k]) >= P.guard_Yguard))
    for m in sortperm(abs.(dYs); rev = true)[1:3]
        k = isY[m]; @printf("    %-22s Y Δℓ %+.3e (Δℓ %+.3e)\n", decode_str(jp, k), dYs[m], dus[k]); describe(cellof(k), dus, rates)
    end
end
