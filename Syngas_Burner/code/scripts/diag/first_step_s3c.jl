# Diagnostic (Stage 3): is the second-order reconstruction of ln Y across the Burke–Schumann sheet what makes the first
# Newton correction absurd? For θ_lim = 1, 0.5, 0 (the §7.4 limiter blend) at θ_r = 1 and the run's CFL: the largest Y-space
# species correction Y Δℓ, the largest |Δℓ| among components with Y ≥ Y_guard, the step guard, and the kernel's first
# monotonicity test (simplified correction at α = min(1, s), with the F2-4 map and its rescaling, in the F3-1 weights).
# Usage: first_step_s3c.jl <Stage-2 case dir> [CFLs, comma separated] [θ_lim values, comma separated]
using SyngasJet, Printf, LinearAlgebra, SparseArrays, TOML
using SyngasJet: residual!, ptc_on!, decode_str, lY_idx, step_guard, load_state, AffineLU, kernel_services, build_weights!, wnorm, NSOLVED
P = read_parameters()
sw3 = resolve_switches(3, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "frozen", "TRACE_UPDATE" => "log1p", "LOCAL_DTAU" => "factors",
                                          "DTAU_SOURCE" => "kgrowth", "SPECIES_NORM" => "yequiv"))
jp = JetProblem(P, "M0", sw3); jp.jac = SparseADJacobian(jp)
d2 = ARGS[1]; man = TOML.parsefile(joinpath(d2, "MANIFEST.toml"))
jp2 = JetProblem(P, "M0", resolve_switches(2, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable")))
u2, _ = load_state(joinpath(d2, "steady.bin"))
u = jet_initial_reacting(jp, jp2, u2); N = jp.ly.N; ly = jp.ly
isY = [lY_idx(ly, c, q) for c in 1:jp.nc for q in 1:NSOLVED]
rt = SyngasJet.step_retraction(jp); rs = SyngasJet.correction_rescale(jp)
cfls = length(ARGS) > 1 ? parse.(Float64, split(ARGS[2], ",")) : [10.0, 1.0]
thls = length(ARGS) > 2 ? parse.(Float64, split(ARGS[3], ",")) : [1.0, 0.5, 0.0]
for cfl in cfls, thl in thls
    jp.theta_lim = thl
    ptc_on!(jp, u, cfl)
    plu = AffineLU(); S = kernel_services(jp, plu)
    F = zeros(N); residual!(jp, F, u)
    du, ok = S.factor_solve!(S.jac!(u), -F)
    w = ones(N); build_weights!(w, u, S.blocks, P.afrac); S.reweight!(w, u)
    s, gi = step_guard(jp, du, u)
    dY = [exp(u[k]) * du[k] for k in isY]; m = argmax(abs.(dY))
    big = maximum(abs(du[k]) for k in isY if exp(u[k]) >= P.guard_Yguard)
    a = min(1.0, s); ut = similar(u); rt(ut, u, du, a)
    Ft = zeros(N); residual!(jp, Ft, ut); db = S.resolve(-Ft); rs(db, u, ut)
    dun = wnorm(du, w); dbn = wnorm(db, w)
    @printf("CFL %4g θ_lim %.2f: max|YΔℓ| %.3e at %s; max|Δℓ| (Y ≥ Y_guard) %.3e; guard s %.3e at %s; ‖du‖_w %.3e; α %.2e: ‖Δū‖_w %.3e (%s)\n",
            cfl, thl, abs(dY[m]), decode_str(jp, isY[m]), big, s, gi > 0 ? decode_str(jp, gi) : "-", dun, a, dbn,
            dbn <= (1 - a / 2) * dun ? "accepted" : "rejected")
    flush(stdout)
end
