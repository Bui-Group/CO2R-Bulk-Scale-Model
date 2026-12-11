# Diagnostic (Stage 4, F4-4): which UMFPACK strategy factors the equilibrated Jacobian at the §7.3 start on M0, at what cost.
# The Stage-3 matrix with the default control (the strategy UMFPACK chose, the factors' nonzeros, the time), then the
# left-preconditioned Stage-4 matrix with the unsymmetric strategy forced (UMFPACK_STRATEGY = 1) and with the default.
using SyngasJet, Printf, LinearAlgebra, SparseArrays, TOML
using SparseArrays: UMFPACK
using SyngasJet: ptc_on!, load_state
const LSS = SparseArrays.LibSuiteSparse
P = read_parameters()
c3 = ARGS[1]; man = TOML.parsefile(joinpath(c3, "MANIFEST.toml"))
sw3 = resolve_switches(3, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
sw4 = resolve_switches(4, merge(Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"), Dict{String,Any}("ENERGY" => "solve")))
jp3 = JetProblem(P, "M0", sw3); jp = JetProblem(P, "M0", sw4)
u3, _ = load_state(joinpath(c3, "steady.bin")); u = jet_initial_energy(jp, jp3, u3)
function equil(J)
    dr = 1 ./ max.(vec(maximum(abs, J; dims = 2)), floatmin()); Js = Diagonal(dr) * J
    dc = 1 ./ max.(vec(maximum(abs, Js; dims = 1)), floatmin()); return Js * Diagonal(dc)
end
function trylu(name, A, strategy)
    ctrl = copy(UMFPACK.get_umfpack_control(Float64, Int))
    strategy === nothing || (ctrl[LSS.UMFPACK_STRATEGY+1] = strategy)
    GC.gc(); t = @elapsed (F = lu(A; control = ctrl))
    @printf("%s (strategy %s): %.1f s; L+U nnz %.3e; strategy used %d (1 unsymmetric, 3 symmetric); ordering used %d\n", name,
            strategy === nothing ? "auto" : string(strategy), t, nnz(F.L) + nnz(F.U), Int(F.info[LSS.UMFPACK_STRATEGY_USED+1]),
            Int(F.info[LSS.UMFPACK_ORDERING_USED+1])); flush(stdout)
end
jp3.jac = SparseADJacobian(jp3); ptc_on!(jp3, u3, 0.1); A3 = equil(jp3.jac(u3))
trylu("Stage 3", A3, nothing)
jp.jac = SparseADJacobian(jp); ptc_on!(jp, u, 0.1)
J = jp.jac(u); Pl = SyngasJet.left_preconditioner(jp)(u)
A4 = equil(Pl * J)
trylu("Stage 4, F4-4", A4, 1)
trylu("Stage 4 raw", equil(J), 1)
trylu("Stage 4, F4-4", A4, nothing)
