# Diagnostic (Stage 4): which rows make up the SER merit μ at a cached state (§12.3 with F3-3's gross terms), and whether their
# cells are held by the k-growth cap of F2-6b/F3-4 (λ_c = P_k/(ρk) − β*ω > 0). No Jacobian is built.
# Usage: merit_s4.jl <state .bin> <mesh> <MANIFEST dir for the switches> [n]
using SyngasJet, Printf, TOML
using SyngasJet: residual!, load_state, merit_gross!, decode_str, decode
P = read_parameters()
f, mesh, mdir = ARGS[1:3]; n = parse(Int, get(ARGS, 4, "25"))
man = TOML.parsefile(joinpath(mdir, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw); u, hdr = load_state(f); N = jp.ly.N
F = zeros(N); G = zeros(N); residual!(jp, F, u; gross = G, pseudo = false); merit_gross!(jp, G)
q = [G[i] > 0 ? abs(F[i]) / G[i] : abs(F[i]) for i in 1:N]
mu2 = sum(abs2, q); @printf("state %s (step %d, CFL %.3g): μ %.4e\n", f, hdr.ptc_step, hdr.cfl, sqrt(mu2 / N))
kg = zeros(jp.nc); residual!(jp, zeros(N), u; pseudo = false, kgrowth = kg)
o = sortperm(q; rev = true)
for m in (10, 100, 1000, 10000)
    @printf("top %d rows: %.1f %% of μ²\n", m, 100 * sum(abs2, q[o[1:m]]) / mu2)
end
for th in (0.5, 0.1, 0.01)
    @printf("rows with relative residual > %g: %d\n", th, count(>(th), q))
end
cnt = Dict{Symbol,Int}()
for j in o[1:1000]
    s = decode(jp.ly, j)[3]; cnt[s] = get(cnt, s, 0) + 1
end
println("unknown kinds among the top 1000 rows: ", cnt)
println("largest rows:")
for j in o[1:n]
    d = decode(jp.ly, j); c = jp.cid[d[1], d[2]]
    @printf("  %s: %.3f (λ_k %.2e 1/s; r %.3f mm, z−L_p %.3f mm)\n", decode_str(jp, j), q[j], kg[c], 1e3 * jp.rc[d[1]], 1e3 * (jp.zc[d[2]] - jp.m.Lp))
end
