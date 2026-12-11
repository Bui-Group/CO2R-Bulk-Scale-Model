# fix1d sandbox: which temperature pathway carries the "thermal-like" part of the offset? Diagnostic only.
# The electrochemistry sees T_k = T + a (T - T0) in one pathway at a time (kinetics F/RT, OCV entropic term,
# electrolyte diffusion potential 2RT/F), the heat balance and every other term unchanged.
#   julia --project=. scripts/dev/fix1d_tpath.jl
using LiIon3D, Printf, SparseArrays, LinearAlgebra, ForwardDiff, SHA, Dates
const L3 = LiIon3D
const OUT = joinpath(L3.REPO, "output_fix1d")
const DOC = OUT
include(joinpath(@__DIR__, "..", "stage_common.jl"))

const AMP = Dict(:kin => 0.0, :ocv => 0.0, :el => 0.0)
Tamp(T, k) = T + AMP[k] * (T - 293.15)

@eval L3 function iloc(cell::Cell1D, el::Electrode, θ, cl, ϕs, ϕl, T = cell.T)
    f = F_CONST / (R_CONST * $Tamp(T, :kin))
    To = $Tamp(T, :ocv)
    aa, ac = el.aa, el.ac
    i0ref = F_CONST * el.k * (0.5 * el.csmax)^(aa + ac)
    clv = ForwardDiff.value(cl)
    w2 = (clv > cell.cl_kin_floor ? cl : zero(cl) + cell.cl_kin_floor) / cell.cl_ref
    w3 = clv < eps(Float64) ? zero(cl) + eps(Float64) : (clv > cell.cl_cath ? zero(cl) + 1.0 : cl / cell.cl_cath)
    θv = ForwardDiff.value(θ)
    xl = el.xwin; xh = 1 - el.xwin
    if θv <= xl || θv >= xh
        xr = θv <= xl ? xl : xh
        Er = eeq(cell, el, xr, ForwardDiff.value(To))
        η = ϕs - ϕl - Er
        pre = i0ref * (2 * (1 - xr))^aa * (2 * xr)^ac * w2^aa
        return pre * (θ / xr * exp(aa * f * η) - w3 * (1 - θ) / (1 - xr) * exp(-ac * f * η)), η
    end
    η = ϕs - ϕl - eeq(cell, el, θ, To)
    return i0ref * (2 * (1 - θ))^aa * (2 * θ)^ac * w2^aa * (exp(aa * f * η) - w3 * exp(-ac * f * η)), η
end

@eval L3 @inline function electrolyte_face(ctx::Ctx, u, e::Int, cL, cR, T = ctx.cell.T)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    L, R = e, e + 1
    f = region_f(cell, m.reg[e]); h = m.h[e]
    κ = cell.kscale * kappa_l(cell.tb, (cL + cR) / 2)
    kD = 2 * R_CONST * $Tamp(T, :el) / F_CONST * (1 + cell.fcl) * (1 - cell.tplus)
    il = f * κ * (-(u[ly.phil[R]] - u[ly.phil[L]]) + kD * (u[ly.c[R]] - u[ly.c[L]])) / h
    N = -f * cell.Dl * (cR - cL) / h
    cell.sw[:SALT_FORM] === :flux && (N += cell.tplus * il / F_CONST)
    return il, N
end

const MESH_REF = (; PROD..., Nr_neg = 10, Nr_pos = 10)
println("== fix1d T pathways: ", now())
for (name, amp) in (("tp_none", (0.0, 0.0, 0.0)), ("tp_kin0.4", (0.4, 0.0, 0.0)), ("tp_ocv0.4", (0.0, 0.4, 0.0)),
                    ("tp_el0.4", (0.0, 0.0, 0.4)), ("tp_all0.4", (0.4, 0.4, 0.4)))
    AMP[:kin], AMP[:ocv], AMP[:el] = amp
    rs = run_one("fx_" * name; mesh = MESH_REF, sw = (THERMAL = true, MIXING_HEAT = :none), pmass = :consistent, verbose = false)
    @printf("%-12s rms vs R1 (mV) %.3f %.3f %.3f %.3f | %.1f s\n", name, rs.rms_cc_dch, rs.rms_rest1, rs.rms_cc_ch, rs.rms_rest2, rs.wall_s)
    flush(stdout)
end
println("== done ", now())
