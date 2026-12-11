# Diagnostic (operator, 2026-11-19): JET's optimization analysis (runtime dispatches, boxed captures) of residual! with Float64 and
# with the Jacobian's Dual{12}, and of cell_states with Dual{12}; 0 reports expected. Runs in a scratch environment with the
# package by path plus JET and ForwardDiff (JET is not a dependency of the model):
#   julia --project=<env> -e 'using Pkg; Pkg.develop(path="<repo>"); Pkg.add(["JET", "ForwardDiff"])'
#   julia --project=<env> scripts/diag/jet_residual.jl <case dir> <mesh> <state file>
using SyngasJet, TOML, JET, ForwardDiff
using SyngasJet: load_state, residual!
cdir, mesh, sfile = ARGS
man = TOML.parsefile(joinpath(cdir, "MANIFEST.toml"))
sw = resolve_switches(man["stage"], Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
P = read_parameters()
jp = JetProblem(P, mesh, sw)
D = ForwardDiff.Dual{SyngasJet.JacTag,Float64,12}
for (name, f, T) in (("residual! Float64", residual!, Tuple{typeof(jp),Vector{Float64},Vector{Float64}}),
                     ("residual! Dual12", residual!, Tuple{typeof(jp),Vector{D},Vector{D}}),
                     ("cell_states Dual12", SyngasJet.cell_states, Tuple{typeof(jp),Vector{D}}))
    println("\n================ ", name, " ================")
    r = JET.report_opt(f, T; target_modules = (SyngasJet,))
    println(name, ": ", length(JET.get_reports(r)), " reports")
    show(IOContext(stdout, :displaysize => (4000, 250)), r)
end
println("\ndone")
