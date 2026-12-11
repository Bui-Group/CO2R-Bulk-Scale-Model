# Diagnostic (Stage 4): why a pseudo-step's kernel stalls ("damping_stalled") without cells beyond the step guard. At a saved
# rejected iterate u (failed/fail_nXXXXX.bin) with the pseudo-time terms of the step's start u° (last_accepted_nXXXXX.bin) at the
# given CFL (per-cell factors 1): (1) the Newton correction Δu in the kernel's weighted norm and its largest components; (2) the
# change of Δu under residual noise of relative size ε (ε × the row's gross terms, random signs), against ‖Δu‖ (a round-off
# floor); (3) the simplified correction at u + αΔu for α → 0 against the kernel's monotonicity test (1 − α/2)‖Δu‖.
# Usage: stall_s4.jl <case dir> <mesh> <start .bin> <failed .bin> <CFL> [MANIFEST dir for the switches; default the case dir]
using SyngasJet, Printf, LinearAlgebra, SparseArrays, TOML, Random
using SyngasJet: residual!, ptc_on!, load_state, build_weights!, weight_blocks, weight_modifier, decode_str, wnorm, trial_point!,
                 step_retraction, correction_rescale, AffineLU, factor_solve!, resolve, jacobian_fn
P = read_parameters()
d, mesh, f0, f1 = ARGS[1:4]; cfl = parse(Float64, ARGS[5])
man = TOML.parsefile(joinpath(get(ARGS, 6, d), "MANIFEST.toml"))
sw = resolve_switches(4, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, mesh, sw); N = jp.ly.N
uold, _ = load_state(joinpath(d, f0)); u, _ = load_state(joinpath(d, f1))
t = @elapsed (J0 = jacobian_fn(jp)); @printf("pattern %.0f s\n", t); flush(stdout)
ptc_on!(jp, uold, cfl)
F = zeros(N); G = zeros(N); residual!(jp, F, u; gross = G)
J = jp.jac(u); plu = AffineLU()
du, ok = factor_solve!(plu, J, -F); ok || error("linear solve failed")
@printf("linear residual of the solve: %.2e (relative to |F|)\n", norm(J * du + F) / norm(F))
w = ones(N); build_weights!(w, u, weight_blocks(jp), P.afrac); wm = weight_modifier(jp); wm === nothing || wm(w, u)
dn = wnorm(du, w)
@printf("‖Δu‖_w %.3e at CFL %.1f (the step's tolerance rtol_ptc %.1e)\n", dn, cfl, P.rtol_ptc)
println("largest weighted components of Δu:")
for j in sortperm(abs.(du) ./ w; rev = true)[1:10]
    @printf("  %s: Δ %.3e, u %.4e, w %.3e\n", decode_str(jp, j), du[j], u[j], w[j])
end
rng = MersenneTwister(1)
for eps in (1e-16, 1e-15, 1e-14)
    dF = eps .* G .* (2 .* rand(rng, N) .- 1)
    dd = resolve(plu, -(F .+ dF)) .- du
    j = argmax(abs.(dd) ./ w)
    @printf("noise ε %.0e: ‖δΔu‖_w %.3e (%.2e of ‖Δu‖), largest at %s (δ %.3e, w %.3e)\n", eps, wnorm(dd, w), wnorm(dd, w) / dn,
            decode_str(jp, j), dd[j], w[j])
end
retract = step_retraction(jp); rescale = correction_rescale(jp)
utr = similar(u); Ftr = zeros(N)
for a in (1.0, 0.25, 1e-2, 1e-4, 1e-6, 1e-8)
    trial_point!(utr, u, du, a, retract)
    residual!(jp, Ftr, utr)
    db = resolve(plu, -Ftr); rescale === nothing || rescale(db, u, utr)
    j = argmax(abs.(db) ./ w)
    @printf("α %.0e: ‖Δū‖_w/‖Δu‖_w %.10f against 1 − α/2 = %.10f (%s); largest Δū at %s\n", a, wnorm(db, w) / dn, 1 - a / 2,
            wnorm(db, w) <= (1 - a / 2) * dn ? "passes" : "fails", decode_str(jp, j))
    flush(stdout)
end
