# Diagnostic (operator, 2026-11-21; O-35): what a march's saved pseudo-steps look like. For each state of a case's ptc/ folder
# (every m-th): the largest T, k, |u|, μ_T/μ and product mass fraction with their cells, and the number of cells hotter than
# T₀ + 50 K, per axial band (rows j ≤ jband: inside or beside the pipe; beyond).
# Usage: julia -t 4 state_summary.jl <case dir> <mesh> <every m-th> <jband> [MANIFEST dir; default the case dir]
using SyngasJet, Printf, TOML
using SyngasJet: load_state, cell_fields, species_index
P = read_parameters()
d, mesh = ARGS[1:2]; m = parse(Int, ARGS[3]); jb = parse(Int, ARGS[4])
man = TOML.parsefile(joinpath(get(ARGS, 5, d), "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw); ly = jp.ly
loc(c) = @sprintf("(i=%d,j=%d)", ly.cell_i[c], ly.cell_j[c])
files = sort(filter(f -> startswith(f, "n") && endswith(f, ".bin"), readdir(joinpath(d, "ptc"))))
iP = [species_index(:CO2), species_index(:H2O)]; iF = [species_index(:CO), species_index(:H2)]
for (q, f) in enumerate(files)
    (q % m == 0 || q == length(files) || q == 1) || continue
    u, _ = load_state(joinpath(d, "ptc", f)); cf = cell_fields(jp, u)
    cT = argmax(cf.T); ck = argmax(cf.k); cu = argmax(abs.(cf.u)); cm = argmax(cf.muTmu)
    yp = [sum(cf.Y[iP, c]) for c in 1:jp.nc]; cp_ = argmax(yp)
    hot = cf.T .> jp.T0 + 50
    nin = count(c -> hot[c] && ly.cell_j[c] <= jb, 1:jp.nc); nout = count(hot) - nin
    yf = [sum(cf.Y[iF, c]) for c in 1:jp.nc]
    jf = maximum((ly.cell_j[c] for c in 1:jp.nc if ly.cell_i[c] == 1 && yf[c] > 0.01); init = 0)      # the fuel front on the axis
    @printf("%s  Tmax %6.0f %s  hot cells j<=%d: %d, beyond: %d  kmax %.2e %s  |u|max %.1f %s  muT/mu max %.1e %s  Yprod max %.2e %s  fuel front on the axis j=%d  Tmin %.0f\n",
            f, cf.T[cT], loc(cT), jb, nin, nout, cf.k[ck], loc(ck), abs(cf.u[cu]), loc(cu), cf.muTmu[cm], loc(cm), yp[cp_], loc(cp_), jf, minimum(cf.T))
end
