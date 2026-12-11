# Diagnostic (operator, 2026-11-23; O-35): two converged states of a case compared in the mass fractions instead of ℓ = ln Y.
# A trace at 1e-20 against 1e-14 differs by 14 in ℓ and by 1e-14 in Y, below the steady solve's tolerance: compare_states.jl,
# which works on the unknowns, reports the first number. Per block: the largest |Δ| of the unknown, and for the species the
# largest |ΔY| and the largest |Δℓ| among the cells where either Y exceeds 1e-8.
# Usage: julia compare_states_y.jl <case dir (for the manifest's switches)> <mesh> <state A> <state B>
using SyngasJet, Printf, TOML
using SyngasJet: load_state, weight_blocks
P = read_parameters()
d, mesh, fa, fb = ARGS[1:4]
man = TOML.parsefile(joinpath(d, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw)
a, _ = load_state(fa); b, _ = load_state(fb)
bl = weight_blocks(jp)
names = vcat(["velocities", "p", "ln k", "ln ω"], ["ℓ species $q" for q in 1:NSOLVED], jp.energy ? ["T"] : String[])
worst = 0.0
for (nb, blk) in enumerate(bl)
    da = maximum(abs, b[blk] .- a[blk])
    if 5 <= nb <= 4 + NSOLVED && !jp.yvar
        ya = exp.(a[blk]); yb = exp.(b[blk]); big = (ya .> 1e-8) .| (yb .> 1e-8)
        dl = any(big) ? maximum(abs, (b[blk] .- a[blk])[big]) : 0.0
        @printf("%-14s max |Δℓ| %.3e; max |ΔY| %.3e; max |Δℓ| where Y > 1e-8: %.3e\n", names[nb], da, maximum(abs, yb .- ya), dl)
        global worst = max(worst, maximum(abs, yb .- ya), dl)
    else
        @printf("%-14s max |Δ| %.3e\n", names[nb], da)
        global worst = max(worst, da)
    end
end
@printf("largest difference with the traces compared in Y: %.3e\n", worst)
