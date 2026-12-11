# Diagnostic (operator, 2026-11-23; O-35): the turbulence scales of a saved state: the largest mixing length √k/ω against the
# domain's width, the largest k and μ_T/μ, with their cells, and how many cells exceed a mixing length of W/10, W, 10 W.
# Usage: julia lmix_summary.jl <case dir> <mesh> <state file relative to the case dir>...
using SyngasJet, Printf, TOML
using SyngasJet: load_state, cell_fields
P = read_parameters()
d, mesh = ARGS[1:2]
man = TOML.parsefile(joinpath(d, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw); ly = jp.ly
loc(c) = @sprintf("(i=%d,j=%d)", ly.cell_i[c], ly.cell_j[c])
for f in ARGS[3:end]
    u, _ = load_state(joinpath(d, f)); cf = cell_fields(jp, u)
    l = sqrt.(cf.k) ./ cf.w; cl = argmax(l); ck = argmax(cf.k); cm = argmax(cf.muTmu); W = P.W_domain
    @printf("%s  W %.3g m  lmix max %.3g m %s  k max %.3g %s  muT/mu max %.3g %s  cells with lmix > W/10: %d, > W: %d, > 10 W: %d  omega min %.3g\n",
            f, W, l[cl], loc(cl), cf.k[ck], loc(ck), cf.muTmu[cm], loc(cm), count(>(W / 10), l), count(>(W), l), count(>(10W), l), minimum(cf.w))
end
