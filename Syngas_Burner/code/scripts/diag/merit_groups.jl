# Diagnostic (F2-8 march): the contributions of the row groups to the SER merit μ at a cached pseudo-step of M0 :upwind1
# (species in Y): per group, the share of Σ q², the number of rows with q > 0.1, and the same with each species row's gross
# terms floored by its cell's continuity gross terms (a mass-flux scale for a mass-fraction row).
using SyngasJet, Printf
using SyngasJet: residual!, row_group, lY_idx, p_idx, load_state
P = read_parameters()
sw = resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen", "CONVECTION" => "upwind1"))
jp = JetProblem(P, "M0", sw)
fn = ARGS[1]
u, hdr = load_state(fn); println("state $fn: pseudo-step $(hdr.ptc_step), CFL $(hdr.cfl), μ $(hdr.mu)")
F = zeros(jp.ly.N); G = zeros(jp.ly.N); residual!(jp, F, u; gross = G, pseudo = false)
q = [G[i] > 0 ? abs(F[i]) / G[i] : abs(F[i]) for i in eachindex(F)]
Gm = copy(G)
for c in 1:jp.nc, s in 1:NSOLVED
    k = lY_idx(jp.ly, c, s); Gm[k] = max(G[k], G[p_idx(jp.ly, c)])
end
qm = [Gm[i] > 0 ? abs(F[i]) / Gm[i] : abs(F[i]) for i in eachindex(F)]
@printf("μ = %.4f (as defined); μ with species rows on the continuity gross scale = %.4f\n", sqrt(sum(abs2, q) / length(q)), sqrt(sum(abs2, qm) / length(qm)))
tot = sum(abs2, q)
groups = Dict{Symbol,Vector{Int}}()
for i in eachindex(q)
    push!(get!(groups, row_group(jp, i), Int[]), i)
end
for (g, ks) in sort(collect(groups); by = first)
    @printf("  %-12s rows %6d  share of Σq² %.3f  rows q>0.1 %6d  max q %.2e | floored: share %.3e  max %.2e\n", g, length(ks),
            sum(abs2, q[ks]) / tot, count(>(0.1), q[ks]), maximum(q[ks]), sum(abs2, qm[ks]) / sum(abs2, qm), maximum(qm[ks]))
end
