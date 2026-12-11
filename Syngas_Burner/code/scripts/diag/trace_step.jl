# Diagnostic (finding F2-4): the first Newton correction of the Stage-2 march at the §7.3 initial state on T12x16, by
# component: the largest |Δℓ| per species, their cells, current Y, and the guard factor with and without the trace map.
using SyngasJet, Printf, LinearAlgebra, SparseArrays, Random
using SyngasJet: residual!, ptc_on!, decode_str, lY_idx, step_guard, coflow_inlet_Y
P = read_parameters()
sw = resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen", "CONVECTION" => "upwind1"))
m = build_mesh(P, "T12x16"); ij = m.range[:jet]; R = P.D / 2
prof = (P.U_jet .* 1.22 .* (1 .- m.rc[ij] ./ R) .^ (1 / 7), fill(21.66, length(ij)), fill(5.3e4, length(ij)))
jp = JetProblem(P, "T12x16", sw; inlet_data = prof)
jp.jac = SparseADJacobian(jp)
u = jet_initial(jp)
for cfl in (1.0, 1e-3, 1e-6)
    ptc_on!(jp, u, cfl)
    F = zeros(jp.ly.N); residual!(jp, F, u)
    A = jp.jac(u)
    du = -(lu(A) \ F)
    println("CFL $cfl: max |du| ", maximum(abs, du))
    for q in 1:NSOLVED
        ks = [lY_idx(jp.ly, c, q) for c in 1:jp.nc]
        o = sortperm(abs.(du[ks]); rev = true)[1:4]
        println("  ", SPECIES[q], ": ", join([@sprintf("%s Y=%.2e dl=%.3e F=%.2e", decode_str(jp, ks[k]), exp(u[ks[k]]), du[ks[k]], F[ks[k]]) for k in o], "; "))
    end
    s, gi = step_guard(jp, du, u)
    println("  guard s = $s at ", gi > 0 ? decode_str(jp, gi) : "-")
end
# the CO2 row of the worst cell: its Jacobian row entries (largest)
ptc_on!(jp, u, 1.0); A = jp.jac(u); F = zeros(jp.ly.N); residual!(jp, F, u); du = -(lu(A) \ F)
ks = [lY_idx(jp.ly, c, 3) for c in 1:jp.nc]; kw = ks[argmax(abs.(du[ks]))]
row = A[kw, :]; nzk = findall(!iszero, row); o = sortperm(abs.(row[nzk] .* du[nzk]); rev = true)[1:min(10, length(nzk))]
println("row ", decode_str(jp, kw), " F = ", F[kw], " diag ", A[kw, kw])
for k in o
    j = nzk[k]; @printf("  col %-22s J %.3e  du %.3e  J*du %.3e\n", decode_str(jp, j), row[j], du[j], row[j] * du[j])
end
