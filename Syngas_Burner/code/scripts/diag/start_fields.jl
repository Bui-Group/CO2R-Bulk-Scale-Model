# Diagnostic (operator, 2026-11-24; O-35): where a from-rest march's saved sweeps stand, by region. For each state: the SER
# merit's share by row group, and per region (inside the pipe; the coflow annulus beside the pipe; downstream of the exit)
# the largest T, the range of the products' mass fraction (CO₂ + H₂O), the share of cells still under the seeds' level,
# the range of Y_O2 and the largest fuel mass fraction (CO + H₂).
# Usage: julia -t 4 start_fields.jl <case dir> <mesh> <state file under the case dir>...
using SyngasJet, Printf, TOML
using SyngasJet: load_state, cell_fields, species_index, residual!, row_group, merit_gross!
P = read_parameters()
d, mesh = ARGS[1:2]
man = TOML.parsefile(joinpath(d, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw); ly = jp.ly; m = jp.m
rj, rl, rc = m.range[:jet], m.range[:lip], m.range[:coflow]; zp = m.range[:pipe]
println("mesh $mesh: jet i=$(first(rj)):$(last(rj)), lip i=$(first(rl)):$(last(rl)), coflow i=$(first(rc)):$(last(rc)); pipe rows j=$(first(zp)):$(last(zp)), nz $(m.nz)")
loc(c) = @sprintf("(i=%d,j=%d)", ly.cell_i[c], ly.cell_j[c])
iP = [species_index(:CO2), species_index(:H2O)]; iF = [species_index(:CO), species_index(:H2)]; iO = species_index(:O2)
regions = ("pipe" => c -> ly.cell_i[c] in rj && ly.cell_j[c] in zp, "annulus" => c -> ly.cell_i[c] in rc && ly.cell_j[c] in zp,
           "downstream" => c -> !(ly.cell_j[c] in zp))
for f in ARGS[3:end]
    u, hdr = load_state(joinpath(d, f)); cf = cell_fields(jp, u)
    F = zeros(ly.N); G = zeros(ly.N); residual!(jp, F, u; gross = G, pseudo = false); merit_gross!(jp, G)
    q = [G[i] > 0 ? abs(F[i]) / G[i] : abs(F[i]) for i in eachindex(F)]; tot = sum(abs2, q)
    sh = Dict{Symbol,Float64}(); for i in eachindex(q); g = row_group(jp, i); sh[g] = get(sh, g, 0.0) + q[i]^2 / tot; end
    @printf("%s: mu %.3e; share of the merit: %s\n", f, sqrt(tot / length(q)),
            join((@sprintf("%s %.2f", g, s) for (g, s) in sort(collect(sh); by = last, rev = true) if s >= 0.01), ", "))
    yp = [sum(cf.Y[iP, c]) for c in 1:jp.nc]; yf = [sum(cf.Y[iF, c]) for c in 1:jp.nc]
    for (name, isin) in regions
        cs = [c for c in 1:jp.nc if isin(c)]; cT = cs[argmax(cf.T[cs])]; cp_ = cs[argmax(yp[cs])]
        @printf("  %-10s %5d cells  Tmax %6.0f %-14s hot %5d  Yprod %.1e to %.1e %-14s under 5e-6: %5.1f %%  Y_O2 %.2e to %.3f  fuel max %.3f  |u|max %.1f\n",
                name, length(cs), cf.T[cT], loc(cT), count(c -> cf.T[c] > jp.T0 + 50, cs), minimum(yp[cs]), yp[cp_], loc(cp_),
                100 * count(c -> yp[c] < 5e-6, cs) / length(cs), minimum(cf.Y[iO, cs]), maximum(cf.Y[iO, cs]), maximum(yf[cs]), maximum(abs.(cf.u[cs])))
    end
end
