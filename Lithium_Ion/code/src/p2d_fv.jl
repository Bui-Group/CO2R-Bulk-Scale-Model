# Stage 1 residual: vertex-centred finite volumes (CVFE) of the P2D model, isothermal (guide 14.3, 29.2).
# Integrated per control volume; every face flux is computed once and added to both neighbours with opposite signs,
# so lithium and charge are conserved to the row residuals (guide 4.9, 15.6).
#
# Equations (model report section 2.1-2.4; Doyle et al. 1996 Eqs. A-1 to A-9):
#   salt          ∂(ε_l c)/∂t + ∂N/∂x = i_v/F,  N = -f D ∂c/∂x + t₊ i_l/F            (SALT_FORM=flux, default)
#                 ε_l ∂c/∂t - ∂(f D ∂c/∂x)/∂x = (1 - t₊) i_v/F                          (SALT_FORM=substituted)
#   electrolyte   ∂i_l/∂x = i_v,   i_l = f κ(c) [-∂φ_l/∂x + (2RT/F)(1 + fcl)(1 - t₊) ∂ln c/∂x]
#   solid         ∂i_s/∂x = -i_v,  i_s = -σ ∂φ_s/∂x;  φ_s(0) = 0 (ground); i_app enters at x = L
#   particles     ∂c_s/∂t = (1/r²) ∂(r² D_s ∂c_s/∂r)/∂r,  -D_s ∂c_s/∂r = i_loc/F at r_p;  i_v = (3ε_s/r_p) i_loc
# The unknown is ln c_l (deviation D6); κ is evaluated at the arithmetic mean of the two node concentrations.

mutable struct Ctx
    model::Symbol                       # :fv or :fe
    cell::Cell1D
    mesh::Mesh1D
    ly::Layout
    mode::Mode
    kin::Symbol                         # :secondary (kinetics) or :primary (φ_s - φ_l = E_eq, the CDI step)
    pin::Bool                           # differential unknowns pinned (initialisation, re-initialisation)
    pinvals::Vector{Float64}
    dt::Float64
    a::NTuple{3,Float64}                # BDF coefficients a0, a1, a2
    Sn::Vector{Float64}                 # storage at t_n and t_{n-1}, in the order of ly.diff
    Snm1::Vector{Float64}
    spos::Vector{Int}                   # unknown -> position in ly.diff (0: algebraic)
    scoef::Vector{Float64}              # FV storage coefficient (V_l or M_k); FE: 1
    sexp::BitVector                     # storage = coef * exp(u) (FV electrolyte) or coef * u
    fe::Any                             # FE operators (p2d_fe.jl) or nothing
end

"""Context of the 1D cell. PARTICLE_MASS (FV only; switch, :lumped is the approved D5 and the default, bit for bit the
earlier results): :consistent gives each particle the reference's own mass (model report 2.4.11.14.5: linear elements
on the cube-root vertices, integration order 2, i.e. 2-point Gauss), Σ_l ∫ X² ψ_k ψ_l dX dθ_l/dt in place of the row
sums, as `make_ctx3d` does in 3D; same vertices, stiffness and surface vertex; the row sums are the lumped masses, so
the lithium ∫ X² θ dX is conserved exactly either way."""
function make_ctx(model::Symbol, cell::Cell1D, mesh::Mesh1D; fe = nothing, PARTICLE_MASS::Symbol = :lumped)
    model === :fe && cell.th !== nothing && error("the FE mirror is isothermal (Stage 1 only)")
    PARTICLE_MASS in (:lumped, :consistent) || error("PARTICLE_MASS must be :lumped or :consistent")
    if PARTICLE_MASS === :consistent
        model === :fv || error("PARTICLE_MASS = :consistent is an FV option (the FE mirror is consistent already)")
        ξ = ((1 - 1 / sqrt(3)) / 2, (1 + 1 / sqrt(3)) / 2)
        MX = (particle_fe(mesh.X[1], ξ, (0.5, 0.5))[1], particle_fe(mesh.X[2], ξ, (0.5, 0.5))[1])
        for k in 1:2
            maximum(abs, vec(sum(MX[k]; dims = 2)) .- mesh.Mr[k]) <= 1e-12 * maximum(mesh.Mr[k]) ||
                error("consistent particle mass: row sums differ from the lumped masses")
        end
        fe = (MX = MX,)
    end
    ly = build_layout(mesh; thermal = cell.th !== nothing)
    nd = length(ly.diff)
    spos = zeros(Int, ly.n); scoef = ones(nd); sexp = falses(nd)
    for (p, j) in enumerate(ly.diff)
        spos[j] = p
    end
    if model === :fv
        for i in 1:mesh.nn
            scoef[spos[ly.c[i]]] = mesh.Vl[i]; sexp[spos[ly.c[i]]] = true
            if mesh.elec[i] > 0
                M = mesh.Mr[mesh.elec[i]]
                for (k, j) in enumerate(ly.th[i])
                    scoef[spos[j]] = M[k]
                end
            end
        end
    end
    return Ctx(model, cell, mesh, ly, CC_DCH, :secondary, false, zeros(ly.n), 1.0, (1.0, -1.0, 0.0),
               zeros(nd), zeros(nd), spos, scoef, sexp, fe)
end

"Storage vector S(u) in the order of ly.diff (FV: V_l c_l and M_k θ_k; FE: the nodal values)."
function storage(ctx, u::AbstractVector)
    S = zeros(length(ctx.ly.diff))
    for (p, j) in enumerate(ctx.ly.diff)
        S[p] = ctx.scoef[p] * (ctx.sexp[p] ? exp(u[j]) : u[j])
    end
    return S
end

@inline function bdf_rate(ctx, u, j)
    p = ctx.spos[j]
    s = ctx.scoef[p] * (ctx.sexp[p] ? exp(u[j]) : u[j])
    a0, a1, a2 = ctx.a
    return (a0 * s + a1 * ctx.Sn[p] + a2 * ctx.Snm1[p]) / ctx.dt
end

"The cell temperature: the unknown (Stage 2) or the fixed T of the isothermal cell."
temperature(ctx::Ctx, u) = ctx.ly.T > 0 ? u[ctx.ly.T] : ctx.cell.T

"Electrolyte face current and salt flux on element e (left node L, right node R)."
@inline function electrolyte_face(ctx::Ctx, u, e::Int, cL, cR, T = ctx.cell.T)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    L, R = e, e + 1
    f = region_f(cell, m.reg[e]); h = m.h[e]
    κ = cell.kscale * kappa_l(cell.tb, (cL + cR) / 2)
    kD = 2 * R_CONST * T / F_CONST * (1 + cell.fcl) * (1 - cell.tplus)
    il = f * κ * (-(u[ly.phil[R]] - u[ly.phil[L]]) + kD * (u[ly.c[R]] - u[ly.c[L]])) / h
    N = -f * cell.Dl * (cR - cL) / h
    cell.sw[:SALT_FORM] === :flux && (N += cell.tplus * il / F_CONST)
    return il, N
end

phis_val(u, ly::Layout, i::Int) = ly.phis[i] == 0 ? zero(eltype(u)) : u[ly.phis[i]]

function residual_fv!(F::AbstractVector, u::AbstractVector, ctx::Ctx; Text = nothing)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    T = promote_type(eltype(u), typeof(something(Text, 0.0)))
    fill!(F, zero(eltype(F)))
    nn = m.nn
    Fc = zeros(T, nn); Fl = zeros(T, nn); Fs = zeros(T, nn)
    c = [exp(u[ly.c[i]]) for i in 1:nn]
    # Stage 4: the local cells read the temperature of the 3D thermal field (Text); nothing = Stages 1-2 unchanged
    Tc = Text === nothing ? temperature(ctx, u) : Text
    for e in 1:nn-1
        il, N = electrolyte_face(ctx, u, e, c[e], c[e+1], Tc)
        Fc[e] += N; Fc[e+1] -= N
        Fl[e] += il; Fl[e+1] -= il
        if m.reg[e] != 2
            σ = electrode(cell, m.reg[e] == 1 ? 1 : 2).sigma
            is = -σ * (phis_val(u, ly, e + 1) - phis_val(u, ly, e)) / m.h[e]
            Fs[e] += is; Fs[e+1] -= is
        end
    end
    iapp = u[ly.iapp]
    for i in 1:nn
        k = m.elec[i]
        iv = zero(T)
        if k > 0
            el = electrode(cell, k)
            th = ly.th[i]
            θs = u[last(th)]
            ϕs = phis_val(u, ly, i)
            if ctx.kin === :secondary
                il_loc, _ = iloc(cell, el, θs, c[i], ϕs, u[ly.phil[i]], Tc)
                iv = el.av * il_loc
            else
                il_loc = zero(T)
            end
            # particle rows (θ = c_s / c_s,max)
            M, A, hr = m.Mr[k], m.Ar[k], m.hr[k]
            Nr = length(th)
            if ctx.pin
                for j in th
                    F[j] = u[j] - ctx.pinvals[j]
                end
            else
                if ctx.fe === nothing
                    for j in th
                        F[j] = bdf_rate(ctx, u, j)
                    end
                else                                               # PARTICLE_MASS = :consistent
                    MX = ctx.fe.MX[k]                              # Σ_l M_kl dθ_l/dt, dθ_l/dt = BDF rate of M_l θ_l / M_l
                    for kk in 1:Nr
                        s = zero(T)
                        for l in max(1, kk - 1):min(Nr, kk + 1)
                            s += MX[kk, l] * bdf_rate(ctx, u, th[l]) / M[l]
                        end
                        F[th[kk]] = s
                    end
                end
                g = el.Ds / el.rp^2
                for e in 1:Nr-1
                    q = -g * A[e] * (u[th[e+1]] - u[th[e]]) / hr[e]
                    F[th[e]] += q; F[th[e+1]] -= q
                end
                F[th[Nr]] += il_loc / (F_CONST * el.rp * el.csmax)
            end
            # charge rows
            if ctx.kin === :secondary
                F[ly.phil[i]] = Fl[i] - m.Ved[i] * iv
                i > 1 && (F[ly.phis[i]] = Fs[i] + m.Ved[i] * iv - (i == nn ? iapp : zero(T)))
            else                                                   # primary: λ eliminated
                F[ly.phil[i]] = ϕs - u[ly.phil[i]] - eeq(cell, el, θs, Tc)
                i > 1 && (F[ly.phis[i]] = Fs[i] + Fl[i] - (i == nn ? iapp : zero(T)))
            end
        else
            F[ly.phil[i]] = Fl[i]
        end
        # salt rows
        if ctx.pin
            F[ly.c[i]] = u[ly.c[i]] - ctx.pinvals[ly.c[i]]
        else
            src = cell.sw[:SALT_FORM] === :flux ? iv / F_CONST : (1 - cell.tplus) * iv / F_CONST
            F[ly.c[i]] = bdf_rate(ctx, u, ly.c[i]) + Fc[i] - m.Ved[i] * src
        end
    end
    F[ly.iapp] = mode_residual(cell, ctx.mode, phis_val(u, ly, nn), iapp)
    if ly.T > 0                                                    # Stage 2: the lumped energy balance
        if ctx.pin
            F[ly.T] = u[ly.T] - ctx.pinvals[ly.T]
        else
            th = cell.th
            hc = heat_components(ctx, u, c, Tc)
            q = hc.joule_l + hc.joule_s + hc.irr + hc.rev + hc.mix_neg + hc.mix_pos      # W per m² of paired area
            F[ly.T] = heat_capacity(th, Tc) * bdf_rate(ctx, u, ly.T) - cell.A_pos * q + th.hA * (Tc - th.T_ext)
        end
    end
    return F
end

"""The heat sources of the 1D cell per unit paired area (W/m²), each counted once (guide 4.7, report 28.5):
Joule heat as face work, -i_f (φ_R - φ_L), with the same face currents as the charge balances (ionic: the total
electrolyte current, diffusion part included); reaction heat i_v (η + T dE_eq/dT); the approximate heat of mixing
i_v [E_th(c_s,surf) - E_th(c_s,avg)], E_th = E_eq + s T dE_eq/dT (s = +1 the reference, -1 documented). Also the
electrical power E i_app and the enthalpy term -Σ i_v U_H V (U_H = E_eq - T dE_eq/dT) of the closure identity
Σ q V = E i_app - Σ i_v U_H V + Σ q_mix V (exact when the charge balances hold)."""
function heat_components(ctx::Ctx, u, c = nothing, Tc = temperature(ctx, u))
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    th = cell.th
    E = eltype(u)
    cl = c === nothing ? [exp(u[ly.c[i]]) for i in 1:m.nn] : c
    jl = zero(E); js = zero(E); irr = zero(E); rev = zero(E); mixn = zero(E); mixp = zero(E); enth = zero(E)
    for e in 1:m.nn-1
        il, _ = electrolyte_face(ctx, u, e, cl[e], cl[e+1], Tc)
        jl += -il * (u[ly.phil[e+1]] - u[ly.phil[e]])
        if m.reg[e] != 2
            σ = electrode(cell, m.reg[e] == 1 ? 1 : 2).sigma
            dφ = phis_val(u, ly, e + 1) - phis_val(u, ly, e)
            js += σ * dφ^2 / m.h[e]                                 # -i_s Δφ_s with i_s = -σ Δφ_s / h
        end
    end
    for i in 1:m.nn
        k = m.elec[i]; k == 0 && continue
        el = electrode(cell, k)
        θ = u[ly.th[i]]; θs = θ[end]
        ilc, η = iloc(cell, el, θs, cl[i], phis_val(u, ly, i), u[ly.phil[i]], Tc)
        iv = el.av * ilc * m.Ved[i]
        dEdT = dEeqdT(cell, el, θs)
        irr += iv * η
        rev += iv * Tc * dEdT
        enth += -iv * (eeq(cell, el, θs, Tc) - Tc * dEdT)
        if th !== nothing && th.mixing === :approx && (k == 1 || th.mix_pos)
            θavg = 3 * sum(m.Mr[k] .* θ)
            Eth(x) = eeq(cell, el, x, Tc) + th.etherm_sign * dEeqdT(cell, el, x) * Tc
            qm = iv * (Eth(θs) - Eth(θavg))
            k == 1 ? (mixn += qm) : (mixp += qm)
        end
    end
    P_el = phis_val(u, ly, m.nn) * u[ly.iapp]
    return (joule_l = jl, joule_s = js, irr = irr, rev = rev, mix_neg = mixn, mix_pos = mixp, P_el = P_el, enth = enth)
end

"""Stage 4: the heat sources of the 1D cell per node (W per m² of cell area), the same terms as `heat_components`
(Joule heat as face work split half to each node of the element, reaction and mixing heat at the node), so that
each row of a sparse Jacobian stays local. Σ qn = joule_l + joule_s + irr + rev + mix_neg + mix_pos. Options from
`th` (mixing, etherm_sign, mix_pos); T is the cell's temperature."""
function node_heat!(qn::AbstractVector, u::AbstractVector, ctx::Ctx, Tc, th::ThermalLumped)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    fill!(qn, zero(eltype(qn)))
    cl = [exp(u[ly.c[i]]) for i in 1:m.nn]
    for e in 1:m.nn-1
        il, _ = electrolyte_face(ctx, u, e, cl[e], cl[e+1], Tc)
        w = -il * (u[ly.phil[e+1]] - u[ly.phil[e]])
        if m.reg[e] != 2
            σ = electrode(cell, m.reg[e] == 1 ? 1 : 2).sigma
            dφ = phis_val(u, ly, e + 1) - phis_val(u, ly, e)
            w += σ * dφ^2 / m.h[e]
        end
        qn[e] += w / 2; qn[e+1] += w / 2
    end
    for i in 1:m.nn
        k = m.elec[i]; k == 0 && continue
        el = electrode(cell, k)
        θ = u[ly.th[i]]; θs = θ[end]
        ilc, η = iloc(cell, el, θs, cl[i], phis_val(u, ly, i), u[ly.phil[i]], Tc)
        iv = el.av * ilc * m.Ved[i]
        qn[i] += iv * (η + Tc * dEeqdT(cell, el, θs))
        if th.mixing === :approx && (k == 1 || th.mix_pos)
            θavg = 3 * sum(m.Mr[k] .* θ)
            Eth(x) = eeq(cell, el, x, Tc) + th.etherm_sign * dEeqdT(cell, el, x) * Tc
            qn[i] += iv * (Eth(θs) - Eth(θavg))
        end
    end
    return qn
end

"Initial state: uniform c_l, uniform particles, potentials from the equilibrium potentials (guess), i_app of the mode."
function initial_guess(ctx::Ctx)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    u = zeros(ly.n)
    En = eeq(cell, cell.neg, cell.neg.cs0 / cell.neg.csmax)
    Ep = eeq(cell, cell.pos, cell.pos.cs0 / cell.pos.csmax)
    for i in 1:m.nn
        u[ly.c[i]] = ctx.model === :fv ? log(cell.cl0) : cell.cl0
        u[ly.phil[i]] = -En
        if m.elec[i] > 0
            el = electrode(cell, m.elec[i])
            u[ly.th[i]] .= el.cs0 / el.csmax
            ly.phis[i] > 0 && (u[ly.phis[i]] = m.elec[i] == 1 ? 0.0 : Ep - En)
        end
    end
    u[ly.iapp] = ctx.mode == CC_DCH ? -cell.i1c : ctx.mode == CC_CH ? cell.i1c : 0.0
    ly.T > 0 && (u[ly.T] = cell.T)
    return u
end

residual!(F, u, ctx::Ctx) = ctx.model === :fv ? residual_fv!(F, u, ctx) : residual_fe!(F, u, ctx)

cell_voltage(ctx::Ctx, u) = phis_val(u, ctx.ly, ctx.mesh.nn)
E_index(ctx::Ctx) = ctx.ly.phis[ctx.mesh.nn]
cl_values(ctx::Ctx, u) = [ctx.model === :fv ? exp(u[ctx.ly.c[i]]) : u[ctx.ly.c[i]] for i in 1:ctx.mesh.nn]

"Physical differential values y (c_l and θ) in the order of ly.diff: the variables of the time-error estimate."
function diff_values(ctx::Ctx, u)
    y = zeros(length(ctx.ly.diff))
    for (p, j) in enumerate(ctx.ly.diff)
        y[p] = (ctx.model === :fv && ctx.ly.block[j] == 1) ? exp(u[j]) : u[j]
    end
    return y
end
