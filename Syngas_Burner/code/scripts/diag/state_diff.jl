# Diagnostic (operator, 2026-11-21; O-35): where two saved states of a case differ most. Per unknown block (velocities, p, ln k,
# ln ω, each species, T): the largest |Δ| with their cells and the values in both states.
# Usage: julia state_diff.jl <case dir> <mesh> <state A, relative to the case dir> <state B> [how many per block; default 4]
using SyngasJet, Printf, TOML
using SyngasJet: load_state, weight_blocks, decode_str
P = read_parameters()
d, mesh, fa, fb = ARGS[1:4]; m = parse(Int, get(ARGS, 5, "4"))
man = TOML.parsefile(joinpath(d, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw)
a, _ = load_state(joinpath(d, fa)); b, _ = load_state(joinpath(d, fb))
for (nb, blk) in enumerate(weight_blocks(jp))
    dv = abs.(b[blk] .- a[blk]); o = sortperm(dv; rev = true)[1:m]
    @printf("block %d: %s\n", nb, join((@sprintf("%s %.4g -> %.4g", decode_str(jp, blk[q]), a[blk[q]], b[blk[q]]) for q in o), "; "))
end
