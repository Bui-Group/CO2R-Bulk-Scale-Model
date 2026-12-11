# Diagnostic (operator, 2026-11-19): where the time of one Newton iteration goes after the :pardiso backend: the residual
# sweep (Float64) and the colored AD Jacobian, timed with allocations and GC, then sampled with Profile. Changes no model code
# and no cache.   julia --project -t <threads> scripts/diag/prof_residual.jl <case dir> <mesh> <state file>
using SyngasJet, Printf, TOML, Dates, Profile, LinearAlgebra
using SyngasJet: load_state, residual!, jacobian_fn
pr(fmt, args...) = (print(Printf.format(Printf.Format(fmt), args...)); flush(stdout))
const IOW = IOContext(stdout, :displaysize => (2000, 260))

function timed(label, f, n)
    s = [@timed(f()) for _ in 1:n]
    pr("%-34s %s s per call; %.2f GB allocated, GC %.2f s (each call)\n", label,
       join([@sprintf("%.3f", x.time) for x in s], ", "), s[end].bytes / 2^30, s[end].gctime)
end

function main()
    cdir, mesh, sfile = ARGS[1], ARGS[2], ARGS[3]
    pr("profile %s on %s, Julia %s, %d threads; load %s\n", now(), gethostname(), VERSION, Threads.nthreads(),
       strip(read(`uptime`, String)))
    man = TOML.parsefile(joinpath(cdir, "MANIFEST.toml"))
    sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
    P0 = read_parameters()
    ids = Set(r.id for r in P0.rows)
    ov = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in man["numerics"]
                              if Symbol(k) in ids && getproperty(P0, Symbol(k)) != v)
    P = isempty(ov) ? P0 : read_parameters(; overrides = ov)
    jp = JetProblem(P, mesh, sw)
    u, _ = load_state(joinpath(cdir, sfile))
    F = zeros(jp.ly.N)
    pr("problem: N %d, %d cells, state %s\n", jp.ly.N, jp.nc, sfile)
    t0 = @elapsed residual!(jp, F, u); pr("first residual (compile) %.1f s; |F|inf %.3e\n", t0, maximum(abs, F))
    timed("residual! (Float64)", () -> residual!(jp, F, u), 4)
    timed("cell_states (Float64)", () -> SyngasJet.cell_states(jp, u), 3)
    tp = @elapsed (jac = jacobian_fn(jp))
    pr("Jacobian pattern probed in %.1f s; %d colours, chunk width %d\n", tp, jac.ncolors, jac.nd)
    t1 = @elapsed jac(u); pr("first Jacobian (compile) %.1f s\n", t1)
    timed("Jacobian (colored AD, threaded)", () -> jac(u), 2)

    Profile.init(n = 20_000_000, delay = 0.002)
    Profile.clear(); @profile for _ in 1:5; residual!(jp, F, u); end
    pr("\n=== residual!, 5 calls: flat, by self time (overhead) ===\n")
    Profile.print(IOW; format = :flat, sortedby = :overhead, mincount = 20, C = false)
    pr("\n=== residual!, 5 calls: flat, by inclusive count ===\n")
    Profile.print(IOW; format = :flat, sortedby = :count, mincount = 100, C = false)
    Profile.clear(); @profile jac(u)
    pr("\n=== Jacobian, 1 call (all threads): flat, by self time ===\n")
    Profile.print(IOW; format = :flat, sortedby = :overhead, mincount = 100, C = false, groupby = :none)
    pr("\n=== Jacobian, 1 call: flat, by inclusive count ===\n")
    Profile.print(IOW; format = :flat, sortedby = :count, mincount = 300, C = false, groupby = :none)
    pr("done %s\n", now())
end
main()
