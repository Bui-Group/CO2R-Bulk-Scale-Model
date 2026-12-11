# Diagnostic (Stage 4): the cost of one Newton iteration of the first pseudo-step on M0 from the §7.3 state: the Jacobian's
# nonzeros against the Stage-3 problem's, its row scales (energy rows against the others), the time and memory of the
# Jacobian and of one UMFPACK factorisation, and the factors' nonzeros; the same with the energy rows scaled by 1/c_p,ref.
using SyngasJet, Printf, LinearAlgebra, SparseArrays, TOML
using SyngasJet: residual!, ptc_on!, load_state, T_idx, p_idx
P = read_parameters()
c3 = ARGS[1]; man = TOML.parsefile(joinpath(c3, "MANIFEST.toml"))
sw3 = resolve_switches(3, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
sw4 = resolve_switches(4, merge(Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"), Dict{String,Any}("ENERGY" => "solve")))
jp3 = JetProblem(P, "M0", sw3); jp = JetProblem(P, "M0", sw4)
u3, _ = load_state(joinpath(c3, "steady.bin")); u = jet_initial_energy(jp, jp3, u3)
t = @elapsed (jp.jac = SparseADJacobian(jp)); @printf("pattern: %.1f s, nnz %d, %d colours (N %d)\n", t, nnz(jp.jac.pattern), jp.jac.ncolors, jp.ly.N)
jp3.jac = SparseADJacobian(jp3); @printf("Stage-3 pattern: nnz %d, %d colours (N %d)\n", nnz(jp3.jac.pattern), jp3.jac.ncolors, jp3.ly.N)
ptc_on!(jp, u, 0.1)
GC.gc(); t = @elapsed (J = jp.jac(u)); @printf("Jacobian: %.1f s\n", t)
rmax = [maximum(abs, J[i, :]) for i in 1:size(J, 1)]
kT = [T_idx(jp.ly, c) for c in 1:jp.nc]; kp = [p_idx(jp.ly, c) for c in 1:jp.nc]
@printf("row max |J|: energy rows median %.2e, continuity %.2e, all rows median %.2e\n", sort(rmax[kT])[end÷2+1], sort(rmax[kp])[end÷2+1], sort(rmax)[end÷2+1])
flush(stdout)
Pl = SyngasJet.left_preconditioner(jp)(u); Jp = Pl * J
rmaxp = [maximum(abs, Jp[i, :]) for i in kT]
@printf("left-preconditioned (F4-4): energy rows median row max %.2e; nnz %d\n", sort(rmaxp)[end÷2+1], nnz(Jp))
plu = SyngasJet.AffineLU(); GC.gc()
t = @elapsed SyngasJet.factor_solve!(plu, Jp, Pl * ones(size(J, 1)))
@printf("UMFPACK (equilibrated, F4-4): %.1f s; L+U nnz %d\n", t, nnz(plu.F.L) + nnz(plu.F.U)); flush(stdout)
J3 = jp3.jac(u3); ptc_on!(jp3, u3, 0.1); J3 = jp3.jac(u3)
GC.gc(); t = @elapsed (F3 = lu(J3)); @printf("Stage-3 lu: %.1f s; L+U nnz %d\n", t, nnz(F3.L) + nnz(F3.U))
