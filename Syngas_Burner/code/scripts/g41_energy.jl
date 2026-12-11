# G4.1 (guide §14.6 task 3), the second regression: ENERGY = :solve with REACTIONS = :off and VISC_DISS = :off at the cached
# Stage-2 M0 state (species as ℓ = ln max(Y, Y_trace), T ≡ T₀ everywhere) against ENERGY = :frozen at the same state: every
# non-energy row equal (==), and every energy row equal to Σ_k (h_k − h_N2)(T₀) × species row k + h_N2(T₀) × continuity row
# (identity (c)), so the Stage-2 state with T ≡ T₀ solves the ENERGY = :solve problem exactly when it solves the frozen one.
#   julia --project scripts/g41_energy.jl <Stage-2 case dir> <CONVECTION>
using SyngasJet, Printf, TOML
using SyngasJet: residual!, load_state, lY_idx, p_idx, uN_idx, vE_idx, lk_idx, lw_idx, T_idx, identity_residuals, NSOLVED
P = read_parameters()
d = ARGS[1]; conv = ARGS[2]
base = Dict{String,Any}("REACTIONS" => "off", "CONVECTION" => conv, "SPECIES_VAR" => "log")
jf = JetProblem(P, "M0", resolve_switches(2, merge(base, Dict{String,Any}("ENERGY" => "frozen"))))
je = JetProblem(P, "M0", resolve_switches(4, merge(base, Dict{String,Any}("ENERGY" => "solve", "VISC_DISS" => "off"))))
u2, _ = load_state(joinpath(d, "steady.bin"))
for c in 1:jf.nc, q in 1:NSOLVED
    k = lY_idx(jf.ly, c, q); u2[k] = log(max(u2[k], P.Y_trace))
end
lf, le = jf.ly, je.ly
ue = zeros(le.N); pairs = Tuple{Int,Int}[]
for c in 1:jf.nc
    for f in (p_idx, uN_idx, vE_idx, lk_idx, lw_idx)
        f(lf, c) > 0 && push!(pairs, (f(lf, c), f(le, c)))
    end
    for q in 1:NSOLVED
        push!(pairs, (lY_idx(lf, c, q), lY_idx(le, c, q)))
    end
    ue[T_idx(le, c)] = P.T0
end
for (a, b) in pairs
    ue[b] = u2[a]
end
Ff = zeros(lf.N); Fe = zeros(le.N); residual!(jf, Ff, u2; pseudo = false); residual!(je, Fe, ue; pseudo = false)
neq = count(Fe[b] != Ff[a] for (a, b) in pairs)
ec = identity_residuals(je, ue, :c)
Ge = zeros(le.N); residual!(je, zeros(le.N), ue; pseudo = false, gross = Ge)
kT = [T_idx(le, c) for c in 1:je.nc]
@printf("G4.1 ENERGY = :solve (REACTIONS, VISC_DISS off) vs ENERGY = :frozen at %s (%s): non-energy rows differing %d of %d; identity (c) %.1e; largest energy row relative to its gross terms %.1e\n",
        d, conv, neq, length(pairs), ec, maximum(abs(Fe[k]) / Ge[k] for k in kT))
