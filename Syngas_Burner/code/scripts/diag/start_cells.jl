# Diagnostic (operator, 2026-11-24; O-35): the first sweeps of a from-rest march, cell by cell. For each state: outside the
# pipe, the cell with the most fuel (CO + H₂) and the cell with the most O₂, each with its composition, T, k, ω and velocity.
# Usage: julia -t 4 start_cells.jl <case dir> <mesh> <state file under the case dir>...
using SyngasJet, Printf, TOML
using SyngasJet: load_state, cell_fields, species_index
P = read_parameters()
d, mesh = ARGS[1:2]
man = TOML.parsefile(joinpath(d, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw); ly = jp.ly; m = jp.m
rj = m.range[:jet]; zp = m.range[:pipe]
sp = (:CO, :H2, :O2, :CO2, :H2O); idx = [species_index(s) for s in sp]
show(cf, c) = @sprintf("(i=%d,j=%d) %s  T %.0f  k %.1e  w %.1e  u %.2f v %.2f", ly.cell_i[c], ly.cell_j[c],
                       join((@sprintf("%s %.2e", s, cf.Y[i, c]) for (s, i) in zip(sp, idx)), " "), cf.T[c], cf.k[c], cf.w[c], cf.u[c], cf.v[c])
out = [c for c in 1:jp.nc if !(ly.cell_i[c] in rj && ly.cell_j[c] in zp)]
for f in ARGS[3:end]
    u, _ = load_state(joinpath(d, f)); cf = cell_fields(jp, u)
    yf = cf.Y[idx[1], :] .+ cf.Y[idx[2], :]
    cF = out[argmax(yf[out])]; cO = out[argmax(cf.Y[idx[3], out])]
    println(f, "\n  most fuel outside the pipe: ", show(cf, cF), "\n  most O2 outside the pipe:   ", show(cf, cO),
            "\n  cells outside the pipe with fuel > 1e-6: ", count(c -> yf[c] > 1e-6, out), ", with Y_O2 > 0.211: ", count(c -> cf.Y[idx[3], c] > 0.211, out))
end
