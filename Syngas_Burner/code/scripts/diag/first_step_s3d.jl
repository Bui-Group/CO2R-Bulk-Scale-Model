# Diagnostic (Stage 3): where is the near-singular mode of the first pseudo-step's species Jacobian at the Burke–Schumann
# start? In Y-space (columns × 1/Y, so the ℓ form's step equals the Y form's at first order): per cell, the 5×5 species
# block of the cell's own rows and unknowns (condition number, smallest singular value against the row sums of the
# off-diagonal blocks), and the cells with the largest species-only correction, with the cell's mass fractions and density.
using SyngasJet, Printf, LinearAlgebra, SparseArrays, TOML
using SyngasJet: residual!, ptc_on!, decode_str, lY_idx, load_state, AffineLU, kernel_services, cell_fields, NSOLVED, SPECIES, cell_states
P = read_parameters()
sw3 = resolve_switches(3, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "frozen", "TRACE_UPDATE" => "log1p", "LOCAL_DTAU" => "factors",
                                          "DTAU_SOURCE" => "kgrowth", "SPECIES_NORM" => "yequiv"))
jp = JetProblem(P, "M0", sw3); jp.jac = SparseADJacobian(jp)
d2 = ARGS[1]; man = TOML.parsefile(joinpath(d2, "MANIFEST.toml"))
jp2 = JetProblem(P, "M0", resolve_switches(2, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable")))
u2, _ = load_state(joinpath(d2, "steady.bin"))
u = jet_initial_reacting(jp, jp2, u2); N = jp.ly.N; ly = jp.ly
cf2 = cell_fields(jp2, u2); st = cell_states(jp, u); st2 = cell_states(jp2, u2)
isY = [lY_idx(ly, c, q) for c in 1:jp.nc for q in 1:NSOLVED]
Yv = exp.(u[isY])
for (cfl, thl) in ((10.0, 0.0), (10.0, 1.0), (1.0, 1.0))
    jp.theta_lim = thl
    ptc_on!(jp, u, cfl)
    plu = AffineLU(); S = kernel_services(jp, plu)
    F = zeros(N); residual!(jp, F, u)
    J = S.jac!(u)
    JY = J[isY, isY] * spdiagm(0 => 1 ./ Yv)                # species rows, Y-space columns
    dYs = lu(JY) \ (-F[isY])
    @printf("\n=== CFL %g θ_lim %.1f: species-only max|ΔY| %.3e\n", cfl, thl, maximum(abs.(dYs)))
    # per-cell 5×5 blocks
    cnd = zeros(jp.nc); smin = zeros(jp.nc); offs = zeros(jp.nc)
    for c in 1:jp.nc
        rr = (c-1)*NSOLVED+1:c*NSOLVED
        B = Matrix(JY[rr, rr]); sv = svdvals(B)
        cnd[c] = sv[1] / sv[end]; smin[c] = sv[end]
        offs[c] = maximum(sum(abs.(JY[rr, :]); dims = 2)) - maximum(sum(abs.(B); dims = 2))
    end
    println("  cells with the worst-conditioned own species block:")
    for c in sortperm(cnd; rev = true)[1:5]
        i, j = ly.cell_i[c], ly.cell_j[c]
        @printf("    (i=%d, j=%d) r %.3f mm z−L_p %.3f mm Z₂ %.4f: cond %.3e, σ_min %.3e, off-diagonal row sum %.3e; ρ %.4f (Stage 2 %.4f); Δτ %.3e\n",
                i, j, 1e3 * jp.rc[i], 1e3 * (jp.zc[j] - jp.m.Lp), cf2.Z[c], cnd[c], smin[c], offs[c], st.rho[c], st2.rho[c], jp.dtau[c])
        @printf("      Y %s\n", join([@sprintf("%s %.3e", SPECIES[q], Yv[(c-1)*NSOLVED+q]) for q in 1:NSOLVED], "  "))
    end
    println("  cells with the largest species-only |ΔY|:")
    seen = Set{Int}()
    for m in sortperm(abs.(dYs); rev = true)
        c = (m - 1) ÷ NSOLVED + 1; c in seen && continue; push!(seen, c); length(seen) > 8 && break
        i, j = ly.cell_i[c], ly.cell_j[c]; rr = (c-1)*NSOLVED+1:c*NSOLVED
        @printf("    (i=%d, j=%d) r %.3f z−L_p %.3f Z₂ %.4f: ΔY %s; cond %.2e; ρ %.4f (St.2 %.4f); Δτ %.2e; F %s\n", i, j, 1e3 * jp.rc[i],
                1e3 * (jp.zc[j] - jp.m.Lp), cf2.Z[c], join([@sprintf("%+.2e", dYs[k]) for k in rr], " "), cnd[c], st.rho[c], st2.rho[c],
                jp.dtau[c], join([@sprintf("%+.2e", F[isY[k]]) for k in rr], " "))
    end
    flush(stdout)
end
