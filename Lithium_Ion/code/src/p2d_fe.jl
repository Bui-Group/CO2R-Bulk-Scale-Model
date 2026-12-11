# Stage 1, task 8: the 1D finite-element mirror (guide 26.3). Galerkin linear Lagrange elements in x with the
# reference's weak forms term by term (model report 2.1-2.4), 2-point Gauss quadrature (COMSOL integration order 2),
# consistent masses, the particle as a tensor product of linear elements in x and in X = r/r_p (10 cube-root
# elements, X² weights), c_l (not ln c_l) as the unknown, and the substituted salt form with (1 - t₊) i_v/F as the
# source. Its difference from the converged finite-volume result measures the reference-type discretisation error.

struct FEOps
    ξ::NTuple{2,Float64}
    w::NTuple{2,Float64}
    MX::NTuple{2,Matrix{Float64}}       # ∫ X² ψ_k ψ_l dX (2-point Gauss per particle element)
    KX::NTuple{2,Matrix{Float64}}       # ∫ X² ψ_k' ψ_l' dX
end

function particle_fe(X::Vector{Float64}, ξ, w)
    n = length(X); M = zeros(n, n); K = zeros(n, n)
    for e in 1:n-1
        a, b = X[e], X[e+1]; h = b - a
        for g in 1:2
            Xg = a + ξ[g] * h; wg = w[g] * h
            N = (1 - ξ[g], ξ[g]); dN = (-1 / h, 1 / h)
            for (p, ip) in enumerate((e, e + 1)), (q, iq) in enumerate((e, e + 1))
                M[ip, iq] += wg * Xg^2 * N[p] * N[q]
                K[ip, iq] += wg * Xg^2 * dN[p] * dN[q]
            end
        end
    end
    return M, K
end

function fe_ops(m::Mesh1D)
    ξ = ((1 - 1 / sqrt(3)) / 2, (1 + 1 / sqrt(3)) / 2); w = (0.5, 0.5)
    Mn, Kn = particle_fe(m.X[1], ξ, w); Mp, Kp = particle_fe(m.X[2], ξ, w)
    return FEOps(ξ, w, (Mn, Mp), (Kn, Kp))
end

@inline function rate_raw(ctx::Ctx, u, j)
    p = ctx.spos[j]
    a0, a1, a2 = ctx.a
    return (a0 * u[j] + a1 * ctx.Sn[p] + a2 * ctx.Snm1[p]) / ctx.dt
end

function residual_fe!(F::AbstractVector, u::AbstractVector, ctx::Ctx)
    cell, m, ly, fe = ctx.cell, ctx.mesh, ctx.ly, ctx.fe
    T = eltype(u)
    fill!(F, zero(eltype(F)))
    nn = m.nn
    Fl = zeros(T, nn); Fs = zeros(T, nn)
    kD = 2 * R_CONST * cell.T / F_CONST * (1 + cell.fcl) * (1 - cell.tplus)
    eps_r = (cell.neg.epsl, cell.epsl_sep, cell.pos.epsl)
    sec = ctx.kin === :secondary
    for e in 1:nn-1
        L, R = e, e + 1; h = m.h[e]; reg = m.reg[e]
        f = region_f(cell, reg); εl = eps_r[reg]
        dN = (-1 / h, 1 / h)
        cL, cR = u[ly.c[L]], u[ly.c[R]]
        dc = (cR - cL) / h
        dφl = (u[ly.phil[R]] - u[ly.phil[L]]) / h
        elec = reg != 2
        k = reg == 1 ? 1 : 2
        el = electrode(cell, k)
        dφs = elec ? (phis_val(u, ly, R) - phis_val(u, ly, L)) / h : zero(T)
        is = elec ? -el.sigma * dφs : zero(T)
        for g in 1:2
            ξ = fe.ξ[g]; wg = fe.w[g] * h
            N = (1 - ξ, ξ)
            cg = N[1] * cL + N[2] * cR
            cden = ForwardDiff.value(cg) > 0.1 ? cg : zero(cg) + 0.1         # cl_denom = max(0.1 mol/m^3, c_l)
            il = f * cell.kscale * kappa_l(cell.tb, cg) * (-dφl + kD * dc / cden)
            ivg = zero(T)
            if elec
                θL, θR = ly.th[L], ly.th[R]
                Nr = length(θL)
                θsg = N[1] * u[last(θL)] + N[2] * u[last(θR)]
                if sec
                    ϕsg = N[1] * phis_val(u, ly, L) + N[2] * phis_val(u, ly, R)
                    ϕlg = N[1] * u[ly.phil[L]] + N[2] * u[ly.phil[R]]
                    ilg, _ = iloc(cell, el, θsg, cg, ϕsg, ϕlg)
                    ivg = el.av * ilg
                    if !ctx.pin
                        MX, KX = fe.MX[k], fe.KX[k]; gD = el.Ds / el.rp^2
                        θg = [N[1] * u[θL[l]] + N[2] * u[θR[l]] for l in 1:Nr]
                        θdg = [N[1] * rate_raw(ctx, u, θL[l]) + N[2] * rate_raw(ctx, u, θR[l]) for l in 1:Nr]
                        for kk in 1:Nr
                            s = zero(T)
                            for l in max(1, kk - 1):min(Nr, kk + 1)           # linear elements: tridiagonal
                                s += MX[kk, l] * θdg[l] + gD * KX[kk, l] * θg[l]
                            end
                            kk == Nr && (s += ilg / (F_CONST * el.rp * el.csmax))
                            F[θL[kk]] += wg * N[1] * s
                            F[θR[kk]] += wg * N[2] * s
                        end
                    end
                end
                for (p, i) in enumerate((L, R))
                    Fs[i] += wg * (-is * dN[p] + ivg * N[p])
                end
            end
            for (p, i) in enumerate((L, R))
                Fl[i] += wg * (-il * dN[p] - ivg * N[p])
                if !ctx.pin
                    ċ = N[1] * rate_raw(ctx, u, ly.c[L]) + N[2] * rate_raw(ctx, u, ly.c[R])
                    F[ly.c[i]] += wg * (εl * ċ * N[p] + f * cell.Dl * dc * dN[p] - (1 - cell.tplus) * ivg / F_CONST * N[p])
                end
            end
        end
    end
    iapp = u[ly.iapp]
    for i in 1:nn
        if ctx.pin
            F[ly.c[i]] = u[ly.c[i]] - ctx.pinvals[ly.c[i]]
        end
        if m.elec[i] > 0
            el = electrode(cell, m.elec[i])
            if ctx.pin
                for j in ly.th[i]
                    F[j] = u[j] - ctx.pinvals[j]
                end
            end
            if sec
                F[ly.phil[i]] = Fl[i]
                i > 1 && (F[ly.phis[i]] = Fs[i] - (i == nn ? iapp : zero(T)))
            else
                F[ly.phil[i]] = phis_val(u, ly, i) - u[ly.phil[i]] - eeq(cell, el, u[last(ly.th[i])])
                i > 1 && (F[ly.phis[i]] = Fs[i] + Fl[i] - (i == nn ? iapp : zero(T)))
            end
        else
            F[ly.phil[i]] = Fl[i]
        end
    end
    F[ly.iapp] = mode_residual(cell, ctx.mode, phis_val(u, ly, nn), iapp)
    return F
end
