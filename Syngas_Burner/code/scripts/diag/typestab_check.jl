# Diagnostic (operator, 2026-11-19): residual and Jacobian at a cached state, written to files for a bit-for-bit comparison of
# two code trees (the type-stability change), with their times and allocations. Changes no model code and no cache.
#   julia --project -t <n> typestab_check.jl <out dir> <tag> <case dir> <mesh> <state file | ptc step number>
using SyngasJet, Printf, TOML, SparseArrays
using SyngasJet: load_state, residual!, jacobian_fn, ptc_on!, ptc_off!
pr(fmt, args...) = (print(Printf.format(Printf.Format(fmt), args...)); flush(stdout))
function timed(label, f, n)
    s = [@timed(f()) for _ in 1:n]
    pr("  %-12s %s s; %.3f GB allocated, GC %.2f s (last call)\n", label, join([@sprintf("%.3f", x.time) for x in s], ", "),
       s[end].bytes / 2^30, s[end].gctime)
end
odir, tag, cdir, mesh, sarg = ARGS
man = TOML.parsefile(joinpath(cdir, "MANIFEST.toml"))
sw = resolve_switches(man["stage"], Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
P0 = read_parameters()
ids = Set(r.id for r in P0.rows)
ov = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in man["numerics"] if Symbol(k) in ids && getproperty(P0, Symbol(k)) != v)
P = isempty(ov) ? P0 : read_parameters(; overrides = ov)
jp = JetProblem(P, mesh, sw)
if endswith(sarg, ".bin")
    u, _ = load_state(joinpath(cdir, sarg))
else
    n = parse(Int, sarg)
    uprev, _ = n == 1 ? load_state(joinpath(cdir, "init.bin")) : load_state(joinpath(cdir, "ptc", @sprintf("n%05d.bin", n - 1)))
    u, h = load_state(joinpath(cdir, "ptc", @sprintf("n%05d.bin", n)))
    ptc_on!(jp, uprev, h.cfl)
end
pr("%s: %s %s %s (stage %d), N %d, pseudo %s, typeof(jp) concrete fields: %s\n", tag, cdir, mesh, sarg, man["stage"], jp.ly.N,
   jp.ptc_active, all(isconcretetype, fieldtypes(typeof(jp))[[1, 2]]))
F = zeros(jp.ly.N)
t0 = @elapsed residual!(jp, F, u)
pr("  first residual %.1f s\n", t0)
timed("residual", () -> residual!(jp, F, u), 3)
tp = @elapsed (jac = jacobian_fn(jp)); pr("  pattern %.1f s, %d colours\n", tp, jac.ncolors)
t1 = @elapsed (J = jac(u)); pr("  first Jacobian %.1f s\n", t1)
timed("Jacobian", () -> jac(u), 2)
J = jac(u)
write(joinpath(odir, "$(tag)_F.bin"), F)
write(joinpath(odir, "$(tag)_Jnz.bin"), J.nzval); write(joinpath(odir, "$(tag)_Jcol.bin"), J.colptr); write(joinpath(odir, "$(tag)_Jrow.bin"), J.rowval)
pr("  written; |F|inf %.6e, nnz %d\n", maximum(abs, F), nnz(J))
