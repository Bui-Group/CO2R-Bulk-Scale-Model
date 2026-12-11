# Diagnostic (Stage 3, F3-2 march): what carries the SER merit μ at a cached pseudo-step (species in ℓ)? Per row group, the
# share of Σ q², the rows with q > 0.1 and the largest q; the species rows split into trace rows (Y < Y_guard), rows inside
# the pipe and the rest; and μ with each species row's gross terms floored by its cell's continuity gross terms (a mass-flux
# scale for a mass-fraction row).
# Usage: merit_groups_s3.jl <state.bin> <CONVECTION>
using SyngasJet, Printf
using SyngasJet: residual!, row_group, lY_idx, p_idx, load_state, decode, NSOLVED
P = read_parameters()
sw = resolve_switches(3, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "frozen", "CONVECTION" => ARGS[2], "TRACE_UPDATE" => "log1p",
                                          "LOCAL_DTAU" => "factors", "DTAU_SOURCE" => "kgrowth", "SPECIES_NORM" => "yequiv"))
jp = JetProblem(P, "M0", sw)
u, hdr = load_state(ARGS[1]); println("state $(ARGS[1]): pseudo-step $(hdr.ptc_step), CFL $(hdr.cfl), μ $(hdr.mu)")
F = zeros(jp.ly.N); G = zeros(jp.ly.N); residual!(jp, F, u; gross = G, pseudo = false)
q = [G[i] > 0 ? abs(F[i]) / G[i] : abs(F[i]) for i in eachindex(F)]
Gm = copy(G)
for c in 1:jp.nc, s in 1:NSOLVED
    k = lY_idx(jp.ly, c, s); Gm[k] = max(G[k], G[p_idx(jp.ly, c)])
end
qm = [Gm[i] > 0 ? abs(F[i]) / Gm[i] : abs(F[i]) for i in eachindex(F)]
@printf("μ = %.4f (as defined); μ with species rows on the continuity gross scale = %.4f\n", sqrt(sum(abs2, q) / length(q)), sqrt(sum(abs2, qm) / length(qm)))
tot = sum(abs2, q)
groups = Dict{String,Vector{Int}}()
for i in eachindex(q)
    g = String(row_group(jp, i))
    if startswith(g, "lY_")
        i_, j_, _ = decode(jp.ly, i)
        g *= exp(u[i]) < P.guard_Yguard ? " trace" : (jp.zc[j_] < jp.m.Lp && jp.rc[i_] < jp.m.R ? " pipe" : " other")
    end
    push!(get!(groups, g, Int[]), i)
end
for (g, ks) in sort(collect(groups); by = first)
    @printf("  %-16s rows %6d  share of Σq² %.3f  rows q>0.1 %6d  max q %.2e | floored: share %.3e  max %.2e\n", g, length(ks),
            sum(abs2, q[ks]) / tot, count(>(0.1), q[ks]), maximum(q[ks]), sum(abs2, qm[ks]) / sum(abs2, qm), maximum(qm[ks]))
end
