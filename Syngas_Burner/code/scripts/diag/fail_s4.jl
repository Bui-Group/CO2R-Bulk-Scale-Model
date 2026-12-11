# Diagnostic (Stage 4): where a rejected pseudo-step's Newton iterate went. Compares the step's start (init.bin or the last
# accepted state) with the saved iterate at the rejection (failed/fail_nXXXXX.bin): the cells with the largest |ΔT|, the T
# maxima, counts of cells past ΔT thresholds, and the merit and worst row of each. No Jacobian is built.
# Usage: fail_s4.jl <case dir> <mesh> <switches MANIFEST dir> <start .bin> <failed .bin> [n]
using SyngasJet, Printf, TOML
using SyngasJet: load_state, merit, decode_str
P = read_parameters()
d, mesh, mdir, f0, f1 = ARGS[1:5]; n = parse(Int, get(ARGS, 6, "15"))
man = TOML.parsefile(joinpath(mdir, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw); ly = jp.ly
u0, _ = load_state(joinpath(d, f0)); u1, _ = load_state(joinpath(d, f1))
c0 = cell_fields(jp, u0); c1 = cell_fields(jp, u1)
for (lab, u, cf) in (("start", u0, c0), ("failed iterate", u1, c1))
    mu, wr, iw = merit(jp, u)
    c = argmax(cf.T); i, j = ly.cell_i[c], ly.cell_j[c]
    @printf("%s: merit %.3e, worst rel.res %.2e (%s); T_max %.1f K at (i=%d, j=%d) r %.3f mm z−L_p %.3f mm; cells > 2300 K: %d\n",
            lab, mu, wr, decode_str(jp, iw), cf.T[c], i, j, 1e3 * jp.rc[i], 1e3 * (jp.zc[j] - jp.m.Lp), count(>(2300), cf.T))
end
dT = c1.T .- c0.T
for th in (50, 100, 300, 600)
    @printf("cells with |ΔT| > %d K: %d\n", th, count(x -> abs(x) > th, dT))
end
println("largest |ΔT|:")
for c in sortperm(abs.(dT); rev = true)[1:n]
    i, j = ly.cell_i[c], ly.cell_j[c]
    @printf("  (i=%d, j=%d) r %.3f mm z−L_p %.3f mm: T %.1f → %.1f K; u %.2f → %.2f, v %.2f → %.2f; μ_T/μ %.2f → %.2f; Z %.3f → %.3f\n",
            i, j, 1e3 * jp.rc[i], 1e3 * (jp.zc[j] - jp.m.Lp), c0.T[c], c1.T[c], c0.u[c], c1.u[c], c0.v[c], c1.v[c],
            c0.muTmu[c], c1.muTmu[c], c0.Z[c], c1.Z[c])
end
du = abs.(c1.u .- c0.u)
println("largest |Δu|:")
for c in sortperm(du; rev = true)[1:6]
    i, j = ly.cell_i[c], ly.cell_j[c]
    @printf("  (i=%d, j=%d) r %.3f mm z−L_p %.3f mm: u %.2f → %.2f, T %.1f → %.1f K\n", i, j, 1e3 * jp.rc[i], 1e3 * (jp.zc[j] - jp.m.Lp),
            c0.u[c], c1.u[c], c0.T[c], c1.T[c])
end
# the first cell row above the lip plane, across the lip top and its neighbours: k, ω, μ_T/μ, T at the start and the iterate
jl = findfirst(j -> jp.zc[j] > jp.m.Lp, 1:jp.nz)
println("first row above the lip plane (j=$jl):")
for i in 1:jp.nr
    r = jp.rc[i]; (r < 0.95 * jp.m.R || r > jp.m.R + 3 * jp.m.tw) && continue
    c = jp.cid[i, jl]; c == 0 && continue
    @printf("  i=%d r %.3f mm: k %.3e → %.3e, ω %.3e → %.3e, μ_T/μ %.3f → %.3f, T %.1f → %.1f K, u %.2f → %.2f\n", i, 1e3 * r,
            c0.k[c], c1.k[c], c0.w[c], c1.w[c], c0.muTmu[c], c1.muTmu[c], c0.T[c], c1.T[c], c0.u[c], c1.u[c])
end
