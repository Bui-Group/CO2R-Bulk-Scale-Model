# Diagnostic (operator, 2026-11-23; O-35): where a sweep of PTC_STEP = :segregated spends its time, at a saved state of a case:
# the residual, the row operations, the coupled Jacobian, J′ = E J − D, and per group the block's extraction, its
# factorisation and a solve. Each timed on its second call.
# Usage: julia -t <threads> sweep_profile.jl <case dir> <mesh> <state, relative to the case dir> [CFL; default 50]
using SyngasJet, Printf, TOML, LinearAlgebra, SparseArrays
using SyngasJet: load_state, residual!, ptc_on!, sweep_groups, sweep_rowops, kernel_services, AffineLU, factor_solve!, resolve, sweep_phase!
P = read_parameters()
d, mesh, fs = ARGS[1:3]; cfl = parse(Float64, get(ARGS, 4, "50"))
man = TOML.parsefile(joinpath(d, "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw)
u, _ = load_state(joinpath(d, fs))
sweep_phase!(jp, true); ptc_on!(jp, u, cfl)
S = kernel_services(jp, AffineLU()); F = zeros(length(u))
t2(f) = (f(); @elapsed f())
@printf("threads %d, BLAS %d; %d unknowns\n", Threads.nthreads(), BLAS.get_num_threads(), length(u))
@printf("residual            %.3f s\n", t2(() -> residual!(jp, F, u)))
ops = sweep_rowops(jp, u, F)
@printf("row operations      %.3f s\n", t2(() -> sweep_rowops(jp, u, F)))
J = S.jac!(u)
@printf("coupled Jacobian    %.3f s (nnz %d)\n", t2(() -> S.jac!(u)), nnz(J))
Jp = ops[1] * J - Diagonal(ops[2])
@printf("J′ = E J − D        %.3f s\n", t2(() -> ops[1] * J - Diagonal(ops[2])))
tot = 0.0
for g in sweep_groups(jp)
    Jg = Jp[g.idx, g.idx]; bg = -(ops[1] * F)[g.idx]
    te = t2(() -> Jp[g.idx, g.idx])
    lu1 = AffineLU(:umfpack); tf = t2(() -> factor_solve!(lu1, Jg, bg)); ts = t2(() -> resolve(lu1, bg))
    lu2 = AffineLU(:pardiso)
    tp = try t2(() -> factor_solve!(lu2, Jg, bg)) catch e; NaN end
    @printf("group %-12s %6d unknowns, nnz %8d: extraction %.3f s, UMFPACK factor+solve %.3f s, solve %.3f s, Pardiso factor+solve %.3f s\n",
            g.name, length(g.idx), nnz(Jg), te, tf, ts, tp)
    global tot += te + tf + (g.iterations - 1) * ts
end
@printf("blocks in all       %.3f s\n", tot)
