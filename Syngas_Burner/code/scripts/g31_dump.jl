# G3.1 (guide §14.5): the residual and its sparse AD Jacobian at a cached Stage-2 state, written as raw binary, so that the
# Stage-2 code (its run-of-record worktree) and the Stage-3 code can be compared bit for bit (`==`).
#   julia --project=<worktree> scripts/g31_dump.jl <state.bin> <mesh> <stage> <log|y> <out.bin> [KEY=VALUE switches] [theta_r=…]
# <log|y>: the species unknowns of the state as evaluated (log: ln max(Y, Y_trace) of the Y-form state, a state construction).
# Uses only functions present at the Stage-2 commit.
using SyngasJet, SparseArrays
using SyngasJet: residual!, load_state, lY_idx
st, mesh, stage, form, out = ARGS[1], ARGS[2], parse(Int, ARGS[3]), ARGS[4], ARGS[5]
kv = Dict{String,Any}("ENERGY" => "frozen")
thr = nothing
for a in ARGS[6:end]
    k, v = split(a, "=")
    k == "theta_r" ? (global thr = parse(Float64, v)) : (kv[String(k)] = String(v))   # global: a script's loop is a soft scope
end
P = read_parameters()
sw = resolve_switches(stage, kv)
jp = JetProblem(P, mesh, sw)
u, hdr = load_state(st)
if form == "log"
    for c in 1:jp.nc, q in 1:NSOLVED
        k = lY_idx(jp.ly, c, q); u[k] = log(max(u[k], P.Y_trace))
    end
end
thr === nothing || (jp.theta_r = thr)
F = zeros(jp.ly.N); residual!(jp, F, u; pseudo = false)
J = SparseADJacobian(jp)(u)
open(out, "w") do f
    write(f, Int64(length(F))); write(f, F)
    write(f, Int64(length(J.colptr))); write(f, Int64.(J.colptr))
    write(f, Int64(length(J.rowval))); write(f, Int64.(J.rowval)); write(f, J.nzval)
end
println("wrote $out: N $(length(F)), nnz $(nnz(J)), max|F| $(maximum(abs, F)), switches ", join(["$k=$v" for (k, v) in kv], " "),
        thr === nothing ? "" : " theta_r=$thr")
