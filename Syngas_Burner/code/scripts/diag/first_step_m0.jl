# Diagnostic (findings F2-4 … F2-8): the first Newton correction of the Stage-2 march at the §7.3 initial state on M0, by
# unknown group: the largest |Δ| with its decoded unknown and value, the guard factor and the per-cell factors; and the state
# of the coflow cells along the outer pipe wall (i = 41): k, ω, the wall-function ω and u_τ.
using SyngasJet, Printf, LinearAlgebra, SparseArrays
using SyngasJet: residual!, ptc_on!, decode_str, lY_idx, lk_idx, lw_idx, uN_idx, vE_idx, p_idx, step_guard, cell_states, wall_cells
P = read_parameters()
sw = resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen", "CONVECTION" => "upwind1", "LOCAL_DTAU" => "factors"))
jp = JetProblem(P, "M0", sw)
jp.jac = SparseADJacobian(jp)
u = jet_initial(jp); ly = jp.ly
st = cell_states(jp, u); wfc = wall_cells(jp, u, st)
println("outer-wall coflow cells (i = 41): j, k, ω, ω_wf, ω_vis, ω_log, τ_w, u_P")
for j in (2, 8, 14, 19, 20)
    c = jp.cid[41, j]; w = jp.cell_wall[c]; w == 0 && continue
    f = wfc[w]
    @printf("  j=%2d  k %.3e  ω %.3e  ω_wf %.3e  ω_vis %.3e  ω_log %.3e  τ_w %.3e  u %.3f  dw %.3e m\n", j, st.k[c], st.w[c],
            f.omega_wf, f.omega_vis, f.omega_log, f.tau_w, u[uN_idx(ly, c)], jp.wall_dw[w])
end
groups = Dict("p" => [p_idx(ly, c) for c in 1:jp.nc], "u" => filter(>(0), [uN_idx(ly, c) for c in 1:jp.nc]),
              "v" => filter(>(0), [vE_idx(ly, c) for c in 1:jp.nc]), "lk" => [lk_idx(ly, c) for c in 1:jp.nc],
              "lw" => [lw_idx(ly, c) for c in 1:jp.nc], "Y" => [lY_idx(ly, c, q) for c in 1:jp.nc for q in 1:NSOLVED])
for cfl in (1.0, 0.25, 0.03)
    ptc_on!(jp, u, cfl)
    F = zeros(ly.N); residual!(jp, F, u)
    A = jp.jac(u)
    du = -(lu(A) \ F)
    @printf("CFL %g: ‖du‖∞ %.3e\n", cfl, maximum(abs, du))
    for (gname, ks) in sort(collect(groups); by = first)
        o = sortperm(abs.(du[ks]); rev = true)[1:3]
        println(@sprintf("  %-3s ", gname), join([@sprintf("%s du=%.2e (u=%.3g)", decode_str(jp, ks[k]), du[ks[k]], u[ks[k]]) for k in o], "; "))
    end
    s, gi = step_guard(jp, du, u); println("  guard s = $s at ", gi > 0 ? decode_str(jp, gi) : "-")
    f = SyngasJet.local_dtau_factor(jp, du, u); println("  local factors: min $(minimum(f)) ($(count(<(1), f)) cells < 1); at i = 41: ",
        join([@sprintf("%.1e", f[jp.cid[41, j]]) for j in (2, 8, 14, 20)], ", "))
end
