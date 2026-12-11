# Post-processing of 2D states (guide §15.4, §15.6, §19.3): cell-centred fields, the mixture fraction, the axis and radial
# lines, the key outputs, the lip window, balances, wall statistics; prolongation between non-nested meshes (§7.3).

"Cell-centred fields of a converged state: u, v (means of the cell's face velocities), p, k, ω, μ_T/μ, ρ, Y (6), Z."
function cell_fields(jp::JetProblem, u::Vector{Float64})
    st = cell_states(jp, u); ly = jp.ly; nc = jp.nc
    bf = bilger_beta(jp.ch, jp.Yin[:, first(jp.m.range[:jet])]); bo = bilger_beta(jp.ch, jp.Yamb)
    uc = zeros(nc); vc = zeros(nc); p = zeros(nc); Z = zeros(nc)
    for c in 1:nc
        i, j = ly.cell_i[c], ly.cell_j[c]
        uc[c] = 0.5 * (_uf(jp, u, i, j) + _uf(jp, u, i, j + 1)); vc[c] = 0.5 * (_vf(jp, u, i, j) + _vf(jp, u, i + 1, j))
        p[c] = u[p_idx(ly, c)]
        Z[c] = (bilger_beta(jp.ch, st.Y[:, c]) - bo) / (bf - bo)
    end
    return (u = uc, v = vc, p = p, k = st.k, w = st.w, muTmu = st.muT ./ jp.mu, rho = st.rho, Y = st.Y, Z = Z, st = st,
            T = jp.energy ? copy(st.T) : fill(jp.T0, nc))
end

"Values of a cell field along the axis column (i = 1): z_exp (m) and the field."
axis_line(jp::JetProblem, fld::Vector{Float64}) = (jp.zc .- jp.m.Lp, [fld[jp.cid[1, j]] for j in 1:jp.nz])

"A cell field on the line z = z (linear interpolation between the two rows that bracket it): r_i and values (NaN in blocked cells)."
function radial_line(jp::JetProblem, fld::Vector{Float64}, z::Float64)
    j = searchsortedlast(jp.zc, z); j = clamp(j, 1, jp.nz - 1)
    t = (z - jp.zc[j]) / (jp.zc[j+1] - jp.zc[j])
    vals = [(jp.fluid[i, j] && jp.fluid[i, j+1]) ? (1 - t) * fld[jp.cid[i, j]] + t * fld[jp.cid[i, j+1]] : NaN for i in 1:jp.nr]
    return jp.rc, vals
end

"r at which f(r) first falls through the level (linear interpolation; from the axis outward)."
function crossing_r(r::Vector{Float64}, f::Vector{Float64}, level::Float64)
    for i in 1:length(r)-1
        (isnan(f[i]) || isnan(f[i+1])) && continue
        if (f[i] - level) * (f[i+1] - level) <= 0 && f[i] != f[i+1]
            return r[i] + (level - f[i]) * (r[i+1] - r[i]) / (f[i+1] - f[i])
        end
    end
    return NaN
end

"""
The key outputs of §15.4 for Stage 2 (cold): centreline u and Z at z_exp = 20, 50 D; the half-width and the entrained mass
flow at 50 D; L_rec and u_min,lip (and ω_max,lip, reported).
"""
function key_outputs(jp::JetProblem, u::Vector{Float64}, cf; gates)
    D = jp.P.D; Lp = jp.m.Lp; Ucf = jp.P.U_cf
    za, ua = axis_line(jp, cf.u); _, Za = axis_line(jp, cf.Z)
    out = Dict{String,Float64}()
    for n in (20, 50)
        out["u_axis_$(n)D"] = interp_lin(za, ua, n * D); out["Z_axis_$(n)D"] = interp_lin(za, Za, n * D)
    end
    z50 = Lp + 50D
    r, ur = radial_line(jp, cf.u, z50)
    hf = gates["key_outputs"]["half_width_fraction"]; ef = gates["key_outputs"]["entrainment_edge_fraction"]
    out["half_width_50D"] = crossing_r(r, ur .- Ucf, hf * (ur[1] - Ucf))
    re = crossing_r(r, ur .- Ucf, ef * (ur[1] - Ucf))
    _, rhor = radial_line(jp, cf.rho, z50)
    mdot = 0.0
    for i in 1:jp.nr
        jp.rf[i] >= re && break
        frac = min(1.0, (re - jp.rf[i]) / jp.dr[i])
        A = frac < 1 ? (min(re, jp.rf[i+1])^2 - jp.rf[i]^2) / 2 : jp.rc[i] * jp.dr[i]
        mdot += rhor[i] * ur[i] * A
    end
    mjet = sum(jp.rhoin[i] * jp.uval[i, 1] * jp.rc[i] * jp.dr[i] for i in jp.m.range[:jet])
    out["entrained_50D"] = 2π * (mdot - mjet)
    lw = lip_window(jp, u, cf; gates = gates)
    out["L_rec"] = lw.L_rec; out["h_rec"] = lw.h_rec; out["L_rec_mid"] = lw.L_rec_mid
    out["u_min_lip"] = lw.u_min; out["omega_max_lip"] = lw.omega_max
    return out, lw
end

"""
The lip window of §15.4 and §29.3 R13: the lip columns R ≤ r ≤ R + t_w above the lip, L_p < z ≤ L_p + 2 D. u_min,lip over the
axial-face velocities there; ω_max,lip over the cells excluding the first row above L_p (whose maximum is reported apart, as
is the maximum over the two diagonal cells). The recirculation (the Stage-2 gate's fix of the metric): `L_rec` along the lip
column that holds u_min,lip, the z_exp of the first sign change from negative to positive above the u_min face (linear
interpolation between faces); `h_rec`, the bubble height, the highest such crossing over the lip columns; `L_rec_mid`, §15.4's
literal value on the mid-line r = R + t_w/2 (0 if positive at the first face, which misses a bubble that sits nearer an edge).
"""
function lip_window(jp::JetProblem, u::Vector{Float64}, cf; gates)
    D = jp.P.D; Lp = jp.m.Lp; lip = jp.m.range[:lip]; jd = first(jp.m.range[:downstream])
    zmax = Lp + gates["key_outputs"]["lip_window_D"] * D
    umin = Inf; wmax = -Inf; wtop = -Inf; imin = first(lip); kmin = 1
    jfs = [jf for jf in jd+1:jp.nz+1 if jp.zf[jf] <= zmax]
    zline = jp.zf[jfs] .- Lp
    # the crossing from negative to positive above face index k0 of a column's face line (0 if none negative)
    function crossing_above(ul, k0)
        ul[k0] < 0 || return 0.0
        for k in k0:length(ul)-1
            ul[k] < 0 && ul[k+1] >= 0 && return zline[k] + (0 - ul[k]) * (zline[k+1] - zline[k]) / (ul[k+1] - ul[k])
        end
        return zline[end]
    end
    hrec = 0.0
    for i in lip
        ul = [_uf(jp, u, i, jf) for jf in jfs]
        k = argmin(ul)
        ul[k] < umin && (umin = ul[k]; imin = i; kmin = k)
        kl = findlast(<(0), ul)
        kl === nothing || (hrec = max(hrec, crossing_above(ul, kl)))
        for j in jd:jp.nz
            jp.zc[j] <= zmax || break
            c = jp.cid[i, j]
            j == jd ? (wtop = max(wtop, cf.w[c])) : (wmax = max(wmax, cf.w[c]))
        end
    end
    Lrec = crossing_above([_uf(jp, u, imin, jf) for jf in jfs], kmin)
    wdiag = max(cf.w[jp.cid[first(lip)-1, jd]], cf.w[jp.cid[last(lip)+1, jd]])
    imid = first(lip) + length(lip) ÷ 2 - 1                 # columns imid and imid+1 meet at R + t_w/2
    uline = [0.5 * (_uf(jp, u, imid, jf) + _uf(jp, u, imid + 1, jf)) for jf in jfs]
    Lmid = uline[1] < 0 ? crossing_above(uline, 1) : 0.0
    return (u_min = umin, omega_max = wmax, omega_top_row = wtop, omega_diag = wdiag, L_rec = Lrec, h_rec = hrec,
            L_rec_mid = Lmid, r_umin = jp.rc[imin], z_umin = zline[kmin])
end

"""
Balances of §15.6 for a cold state: mass and the four elements (inlets − outlet; diffusive inlet fluxes included), each
relative to the sum of the magnitudes of its terms; species per species; the outlet backflow.
"""
function balances2d(jp::JetProblem, u::Vector{Float64})
    st = cell_states(jp, u); nr, nz = jp.nr, jp.nz
    min_ = 0.0; mout = 0.0; back = 0.0
    for i in 1:nr
        k = jp.zk[i, 1]
        (k == FK_FUEL || k == FK_COFLOW) && (min_ += jp.rhoin[i] * jp.uval[i, 1] * jp.rc[i] * jp.dr[i])
        c = jp.cid[i, nz]; A = jp.rc[i] * jp.dr[i]; uh = u[jp.uidx[i, nz+1]]
        s = smooth_sign(st.rho[c] * uh * A, jp.eps_up * jp.rho_cf * jp.U_cf * A)
        mf = upwind_blend(s, st.rho[c], jp.rhoamb) * uh * A
        mout += mf; back += min(mf, 0.0)
    end
    bnd = boundary_species_flux(jp, u)          # outward positive: outlet − inlets, per species
    ch = jp.ch
    # magnitudes: the inlet and outlet parts separately
    inl = -boundary_species_flux_inlets(jp, u, st)
    elem = Float64[]
    for e in 1:NELEMENTS
        net = sum(ch.a[e, q] * ch.W[e] / ch.M[q] * bnd[q] for q in 1:NSPECIES)
        mag = sum(ch.a[e, q] * ch.W[e] / ch.M[q] * (abs(inl[q]) + abs(bnd[q] + inl[q])) for q in 1:NSPECIES)
        push!(elem, abs(net) / max(mag, floatmin()))
    end
    # axial momentum over the union of the u-CVs (§15.6): every u-CV face term is computed once and added with opposite signs
    # to the two rows that share it (bit-identical), so the sum of the u rows is the net boundary momentum flux of the union
    F = zeros(jp.ly.N); G = zeros(jp.ly.N)
    residual!(jp, F, u; gross = G, pseudo = false)
    ur = [k for k in jp.uidx if k > 0]
    return (mass = abs(min_ - mout) / (min_ + abs(mout)), elements = elem, species = bnd, mdot_in = min_, mdot_out = mout,
            backflow_rel = abs(back) / max(mout, floatmin()), momentum_z = abs(sum(F[ur])) / sum(G[ur]))
end

"The inlet part of boundary_species_flux (outward positive, so negative for inflow)."
function boundary_species_flux_inlets(jp::JetProblem, u::Vector{Float64}, st)
    out = zeros(NSPECIES)
    for i in 1:jp.nr
        k = jp.zk[i, 1]
        (k == FK_FUEL || k == FK_COFLOW) || continue
        c = jp.cid[i, 1]; A = jp.rc[i] * jp.dr[i]; db = jp.dz[1] / 2; mf = jp.rhoin[i] * jp.uval[i, 1] * A
        Yb = jp.Yin[:, i]; Mb = 1 / sum(Yb ./ collect(jp.Mi))
        js = [-st.rho[c] * st.Dm[q, c] * (jp.Mi[q] / st.M[c]) * (st.X[q, c] - Yb[q] * Mb / jp.Mi[q]) / db -
              st.rho[c] * st.DT[q, c] * (st.Y[q, c] - Yb[q]) / db for q in 1:NSPECIES]
        for q in 1:NSPECIES
            out[q] -= mf * Yb[q] + (js[q] - Yb[q] * sum(js)) * A
        end
    end
    return out
end

"Per wall kind: ranges of y_P⁺ (u_τ from τ_w), ω_P/ω_log and ω_P/ω_vis over the wall cells (O-27 report)."
function wall_stats(jp::JetProblem, u::Vector{Float64})
    st = cell_states(jp, u); wfc = wall_cells(jp, u, st)
    out = Dict{Symbol,Any}()
    for (kind, name) in ((FK_WIN, :inner), (FK_WOUT, :outer), (FK_WTOP, :liptop))
        ws = findall(==(kind), jp.wall_kind)
        isempty(ws) && continue
        yp = Float64[]; ol = Float64[]; ov = Float64[]
        for w in ws
            c = jp.wall_cell[w]
            ut = sqrt(abs(wfc[w].tau_w) / st.rho[c])
            push!(yp, st.rho[c] * ut * jp.wall_dw[w] / jp.mu); push!(ol, st.w[c] / wfc[w].omega_log); push!(ov, st.w[c] / wfc[w].omega_vis)
        end
        out[name] = (yplus = extrema(yp), omega_log = extrema(ol), omega_vis = extrema(ov), n = length(ws))
    end
    return out
end

"r-weighted overlap ∫ r dr of the intervals [a1, b1] and [a2, b2] (r ≥ 0), or plain length for z."
overlap_r(a1, b1, a2, b2) = (lo = max(a1, a2); hi = min(b1, b2); hi > lo ? (hi^2 - lo^2) / 2 : 0.0)
overlap_z(a1, b1, a2, b2) = max(0.0, min(b1, b2) - max(a1, a2))

"""
    prolong(jpc, uc, jpf) -> uf

Prolongation by overlap (guide §7.3, M0 and M0×2 not nested): each fine cell's ρ, ρY_i, ρk, ρω and p are the volume-weighted
averages over the coarse cells it overlaps (products of 1D overlaps); each fine face's mass flux per unit area is the
area-weighted average along its line of the coarse face values, interpolated linearly between the coarse faces that bracket
it; then the unknowns are recovered (Y = ρY/ρ, k = ρk/ρ, ω = ρω/ρ, u = ṁ/(ρ_f A)).
"""
function prolong(jpc::JetProblem, uc::Vector{Float64}, jpf::JetProblem)
    stc = cell_states(jpc, uc); lyc = jpc.ly; lyf = jpf.ly
    nrf, nzf = jpf.nr, jpf.nz
    Wr = [overlap_r(jpf.rf[a], jpf.rf[a+1], jpc.rf[b], jpc.rf[b+1]) for a in 1:nrf, b in 1:jpc.nr]
    Wz = [overlap_z(jpf.zf[a], jpf.zf[a+1], jpc.zf[b], jpc.zf[b+1]) for a in 1:nzf, b in 1:jpc.nz]
    en = jpc.energy && jpf.energy
    nq = 4 + NSOLVED + (en ? 1 : 0)                            # ρ, ρk, ρω, p, ρY (5), and ρh with ENERGY = :solve
    cons = zeros(nq, jpf.nc)
    for cf in 1:jpf.nc
        i, j = lyf.cell_i[cf], lyf.cell_j[cf]
        wsum = 0.0
        for b in findall(>(0), Wr[i, :]), a in findall(>(0), Wz[j, :])
            jpc.fluid[b, a] || continue
            w = Wr[i, b] * Wz[j, a]; cc = jpc.cid[b, a]
            cons[1, cf] += w * stc.rho[cc]; cons[2, cf] += w * stc.rho[cc] * stc.k[cc]; cons[3, cf] += w * stc.rho[cc] * stc.w[cc]
            cons[4, cf] += w * uc[p_idx(lyc, cc)]
            for q in 1:NSOLVED
                cons[4+q, cf] += w * stc.rho[cc] * stc.Y[q, cc]
            end
            en && (cons[nq, cf] += w * stc.rho[cc] * stc.h[cc])
            wsum += w
        end
        cons[:, cf] ./= wsum
    end
    uf = zeros(lyf.N)
    for cf in 1:jpf.nc
        r = cons[1, cf]
        uf[p_idx(lyf, cf)] = cons[4, cf]
        uf[lk_idx(lyf, cf)] = log(cons[2, cf] / r); uf[lw_idx(lyf, cf)] = log(cons[3, cf] / r)
        for q in 1:NSOLVED
            uf[lY_idx(lyf, cf, q)] = yunk(jpf, cons[4+q, cf] / r)
        end
        if en                                                  # T from the averaged enthalpy and the cell's mass fractions (§7.3)
            Yv = [cons[4+q, cf] / r for q in 1:NSOLVED]; push!(Yv, 1 - sum(Yv))
            uf[T_idx(lyf, cf)] = T_from_h(jpf.th, Yv, cons[nq, cf] / r; T0 = jpf.P.Th_T0, maxit = Int(jpf.P.Th_maxit), tol = jpf.P.Th_tol)[1]
        end
    end
    # face mass fluxes per unit area on the coarse mesh
    gz = zeros(jpc.nr, jpc.nz + 1); gr = zeros(jpc.nr + 1, jpc.nz)
    rho_f(jp, st, c1, c2, d1, d2) = (d2 * st.rho[c1] + d1 * st.rho[c2]) / (d1 + d2)
    for i in 1:jpc.nr, jf in 1:jpc.nz+1
        k = jpc.zk[i, jf]
        if k == FK_INT
            gz[i, jf] = rho_f(jpc, stc, jpc.cid[i, jf-1], jpc.cid[i, jf], jpc.dz[jf-1], jpc.dz[jf]) * uc[jpc.uidx[i, jf]]
        elseif k == FK_OUTLET
            gz[i, jf] = stc.rho[jpc.cid[i, jpc.nz]] * uc[jpc.uidx[i, jf]]
        elseif k == FK_FUEL || k == FK_COFLOW
            gz[i, jf] = jpc.rhoin[i] * jpc.uval[i, 1]
        end
    end
    for f in 2:jpc.nr, j in 1:jpc.nz
        jpc.rk[f, j] == FK_INT || continue
        gr[f, j] = rho_f(jpc, stc, jpc.cid[f-1, j], jpc.cid[f, j], jpc.dr[f-1], jpc.dr[f]) * uc[jpc.vidx[f, j]]
    end
    stf = cell_states(jpf, uf)
    for i in 1:nrf, jf in 1:nzf+1
        kf = jpf.uidx[i, jf]; kf > 0 || continue
        z = jpf.zf[jf]; a = clamp(searchsortedlast(jpc.zf, z), 1, jpc.nz); t = (z - jpc.zf[a]) / (jpc.zf[a+1] - jpc.zf[a])
        num = 0.0; den = 0.0
        for b in findall(>(0), Wr[i, :])
            g = (1 - t) * gz[b, a] + t * gz[b, a+1]
            num += Wr[i, b] * g; den += Wr[i, b]
        end
        g = num / den
        rf_ = jf <= nzf ? rho_f(jpf, stf, jpf.cid[i, jf-1], jpf.cid[i, jf], jpf.dz[jf-1], jpf.dz[jf]) : stf.rho[jpf.cid[i, nzf]]
        uf[kf] = g / rf_
    end
    for f in 2:nrf, j in 1:nzf
        kf = jpf.vidx[f, j]; kf > 0 || continue
        r = jpf.rf[f]; b = clamp(searchsortedlast(jpc.rf, r), 1, jpc.nr); t = (r - jpc.rf[b]) / (jpc.rf[b+1] - jpc.rf[b])
        num = 0.0; den = 0.0
        for a in findall(>(0), Wz[j, :])
            g = (1 - t) * gr[b, a] + t * gr[min(b + 1, jpc.nr + 1), a]
            num += Wz[j, a] * g; den += Wz[j, a]
        end
        uf[kf] = (num / den) / rho_f(jpf, stf, jpf.cid[f-1, j], jpf.cid[f, j], jpf.dr[f-1], jpf.dr[f])
    end
    return uf
end

"""
    reacting_outputs(jp, u, cf) -> NamedTuple

The Stage-3 diagnostics (§15.4, §7.5, §15.6): the reaction rates r_j per cell (from the residual's own evaluation), R′(z) =
Σ_i (r₁ + r₂)_ij V_ij/Δz_j and the flame base z_b (the smallest z_exp > 0 with R′ ≥ 0.01 max R′); L_f (the axis Z falling
through the model's Z_st); the centreline Y_CO2, Y_H2O at 20 and 50 D; B1's second criterion (the r of the Y_CO2 maximum on
z = L_p + 0.25 D); B2 (the CO + H₂ leaving through the outlet, convective, × 2π); the formation-enthalpy release Q_f =
−2π Σ V Σ_i Δ_fh_i ω̇_i (for information at frozen T); the smallest rate.
"""
function reacting_outputs(jp::JetProblem, u::Vector{Float64}, cf)
    D = jp.P.D; Lp = jp.m.Lp; ly = jp.ly; nr, nz = jp.nr, jp.nz
    nre = size(jp.ch.nu, 2)
    R = zeros(nre, jp.nc)
    residual!(jp, zeros(ly.N), u; pseudo = false, rates = R)
    Rz = zeros(nz)
    for c in 1:jp.nc
        i, j = ly.cell_i[c], ly.cell_j[c]
        Rz[j] += sum(R[:, c]) * jp.rc[i] * jp.dr[i]          # Σ r V/Δz with V = r Δr Δz (per radian)
    end
    zexp = jp.zc .- Lp
    Rmax = maximum(Rz)
    kb = findfirst(j -> zexp[j] > 0 && Rz[j] >= 0.01 * Rmax, 1:nz)
    zb = kb === nothing ? NaN : zexp[kb]
    bs = BurkeSchumann(jp.ch, jp.th, jp.Yin[:, first(jp.m.range[:jet])], jp.Yamb, jp.T0)
    za, Za = axis_line(jp, cf.Z)
    Lf = NaN
    for j in 1:nz-1
        if za[j] > 0 && Za[j] >= bs.Zst && Za[j+1] < bs.Zst
            Lf = za[j] + (bs.Zst - Za[j]) * (za[j+1] - za[j]) / (Za[j+1] - Za[j]); break
        end
    end
    iCO2, iH2O, iCO, iH2 = species_index(:CO2), species_index(:H2O), species_index(:CO), species_index(:H2)
    _, Yc2 = axis_line(jp, cf.Y[iCO2, :]); _, Yh2o = axis_line(jp, cf.Y[iH2O, :])
    rr, Yline = radial_line(jp, cf.Y[iCO2, :], Lp + 0.25D)
    kk = argmax([isnan(y) ? -Inf : y for y in Yline])
    st = cell_states(jp, u)
    out_fuel = 0.0
    for i in 1:nr
        c = jp.cid[i, nz]; A = jp.rc[i] * jp.dr[i]; uh = u[jp.uidx[i, nz+1]]
        mf = st.rho[c] * uh * A
        out_fuel += mf * (st.Y[iCO, c] + st.Y[iH2, c])
    end
    dH = jp.th.nasa.dHf                                     # J mol⁻¹
    Qf = 0.0
    for c in 1:jp.nc
        i, j = ly.cell_i[c], ly.cell_j[c]
        Qf -= jp.rc[i] * jp.dr[i] * jp.dz[j] * sum(R[jr, c] * sum(jp.ch.nu[q, jr] * dH[q] for q in 1:NSPECIES) for jr in 1:nre)
    end
    # B3 (§7.5): Q_f against Σ_i Δ_fh_i (in − out) through every boundary (an identity of the species balances); the release
    # at the local temperature Q_T = −Σ V Σ_i H_i(T) ω̇_i (molar NASA enthalpies; T₀ with ENERGY = :frozen)
    bnd = boundary_species_flux(jp, u)                       # kg s⁻¹ rad⁻¹, outward
    Qf_bnd = -sum(dH[q] / jp.th.nasa.M[q] * bnd[q] for q in 1:NSPECIES)
    QT = 0.0
    for c in 1:jp.nc
        i, j = ly.cell_i[c], ly.cell_j[c]; Tc = jp.energy ? st.T[c] : jp.T0
        HT = [nasa_Cp_H_molar(jp.th.nasa, q, Tc)[2] for q in 1:NSPECIES]
        QT -= jp.rc[i] * jp.dr[i] * jp.dz[j] * sum(R[jr, c] * sum(jp.ch.nu[q, jr] * HT[q] for q in 1:NSPECIES) for jr in 1:nre)
    end
    return (rates = R, Rz = Rz, z_b = zb, L_f = Lf, Zst = bs.Zst,
            YCO2_20D = interp_lin(za, Yc2, 20D), YCO2_50D = interp_lin(za, Yc2, 50D),
            YH2O_20D = interp_lin(za, Yh2o, 20D), YH2O_50D = interp_lin(za, Yh2o, 50D),
            r_YCO2max_025D = rr[kk], fuel_out = 2π * out_fuel, Q_f = 2π * Qf, rate_min = minimum(R),
            Q_f_bnd = 2π * Qf_bnd, Q_T = 2π * QT)
end

"""
    energy_balance(jp, u) -> (rel, inflow, outflow, Qvd, gross)

The total-enthalpy balance of G4.2 at a state of an ENERGY = :solve problem, from the boundary fluxes computed apart from the
residual's assembly: Σ_inlets (ṁ h + conduction + Σ h_k j_k) − Σ_outlet ṁ h (the outlet's convective flux as in the residual,
F2-5) + Σ_cells V Q_vd = 0, relative to the sum of the magnitudes of the boundary enthalpy fluxes (W per radian; walls,
axis and the slip wall carry none).
"""
function energy_balance(jp::JetProblem, u::Vector{Float64})
    jp.energy || error("energy_balance needs ENERGY = :solve")
    st = cell_states(jp, u); ly = jp.ly; nr, nz = jp.nr, jp.nz; P = jp.P; ko = jp.ko
    hdiff = get(jp.sw, :ENTHALPY_DIFFUSION, :on) === :on
    inflow = 0.0; gross = 0.0
    for i in 1:nr
        k = jp.zk[i, 1]; (k == FK_FUEL || k == FK_COFLOW) || continue
        c = jp.cid[i, 1]; A = jp.rc[i] * jp.dr[i]; db = jp.dz[1] / 2
        mf = jp.rhoin[i] * jp.uval[i, 1] * A
        Yb = view(jp.Yin, :, i); Mb = 1 / sum(Yb[q] / jp.Mi[q] for q in 1:NSPECIES)
        js = [-st.rho[c] * st.Dm[q, c] * (jp.Mi[q] / st.M[c]) * (st.X[q, c] - Yb[q] * Mb / jp.Mi[q]) / db -
              st.rho[c] * st.DT[q, c] * (st.Y[q, c] - Yb[q]) / db for q in 1:NSPECIES]
        sj = sum(js)
        conv = mf * hmixth(jp, Yb, jp.T0); cond = -st.lam[c] * A * (st.T[c] - jp.T0) / db
        dif = sum((hdiff ? hth(jp, q, jp.T0) : st.hk[q, c]) * (js[q] - Yb[q] * sj) * A for q in 1:NSPECIES)
        inflow += conv + cond + dif; gross += abs(conv) + abs(cond) + abs(dif)
    end
    outflow = 0.0
    osplit = get(jp.sw, :OUTLET_SCALAR, :blend) === :split; hamb = hmixth(jp, jp.Yamb, jp.T0)
    for i in 1:nr
        jp.zk[i, nz+1] == FK_OUTLET || continue
        c = jp.cid[i, nz]; A = jp.rc[i] * jp.dr[i]; uh = u[jp.uidx[i, nz+1]]
        s = smooth_sign(st.rho[c] * uh * A, jp.eps_up * jp.rho_cf * jp.U_cf * A)
        mf = upwind_blend(s, st.rho[c], jp.rhoamb) * uh * A; dlt_up = jp.eps_up * jp.rho_cf * jp.U_cf * A
        f = osplit ? split_flux(mf, dlt_up, st.h[c], hamb) : mf * upwind_blend(smooth_sign(mf, dlt_up), st.h[c], hamb)
        outflow += f; gross += abs(f)
    end
    q = zeros(jp.nc); residual!(jp, zeros(ly.N), u; pseudo = false, qvd = q)
    Qvd = sum(jp.rc[ly.cell_i[c]] * jp.dr[ly.cell_i[c]] * jp.dz[ly.cell_j[c]] * q[c] for c in 1:jp.nc)
    gross += abs(Qvd)
    return (rel = abs(inflow - outflow + Qvd) / gross, inflow = 2π * inflow, outflow = 2π * outflow, Qvd = 2π * Qvd, gross = 2π * gross)
end

"""
The temperature outputs of a Stage-4 state (§15.4, G4.8): T_max and its position (r, z_exp), T_min, the centreline T at 20,
40 and 60 D and the position of the centreline peak.
"""
function temperature_outputs(jp::JetProblem, cf)
    D = jp.P.D; Lp = jp.m.Lp; ly = jp.ly
    cm = argmax(cf.T); i, j = ly.cell_i[cm], ly.cell_j[cm]
    za, Ta = axis_line(jp, cf.T)
    ka = argmax([za[j] > 0 ? Ta[j] : -Inf for j in eachindex(za)])
    return (T_max = cf.T[cm], r_Tmax = jp.rc[i], z_Tmax = jp.zc[j] - Lp, T_min = minimum(cf.T),
            Tc_20D = interp_lin(za, Ta, 20D), Tc_40D = interp_lin(za, Ta, 40D), Tc_60D = interp_lin(za, Ta, 60D),
            Tc_peak = Ta[ka], z_Tc_peak = za[ka])
end
