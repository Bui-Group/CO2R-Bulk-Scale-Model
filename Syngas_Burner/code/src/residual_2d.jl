# The 2D axisymmetric residual of Stages 2–5 (guide §4.2–4.4, §6, §9.3; Stage 2: REACTIONS = :off, ENERGY = :frozen).
# Integrated finite volumes on the MAC grid of §9.1: p, ℓ_k, ℓ_ω, ℓ_Y (5) at cell centres; u on axial faces; v on radial faces.
# Indices: cell (i, j); axial face (i, jf), jf = 1…nz+1, below cell (i, jf); radial face (f, j), f = 1…nr+1, left of cell (f, j);
# corner (f, jf) at (r_f, z_jf) with the cells SW (f−1, jf−1), SE (f, jf−1), NW (f−1, jf), NE (f, jf).
# Every term is added to its row as "net outflow − source" (guide §4.8); the gross magnitudes of the terms are accumulated on
# request (the relative residual of §11.7).

const FK_INT, FK_FUEL, FK_COFLOW, FK_OUTLET, FK_AXIS, FK_SLIP, FK_WIN, FK_WOUT, FK_WTOP, FK_SOLID = Int8.(0:9)
const _FK = Dict(:interior => FK_INT, :fuel_inlet => FK_FUEL, :coflow_inlet => FK_COFLOW, :outlet => FK_OUTLET,
                 :axis => FK_AXIS, :slip => FK_SLIP, :wall_inner => FK_WIN, :wall_outer => FK_WOUT, :wall_liptop => FK_WTOP,
                 :solid => FK_SOLID)

# Parametric in the types of P, sw and edm (2026-11-19): as the abstract `Params` and `NamedTuple` every access to them in the
# residual was a runtime dispatch (JET: 163 sites; 2.7 GB allocated per residual call on M0×2). Same arithmetic, same results.
mutable struct JetProblem{PT<:Params,SWT<:NamedTuple,EDT<:NamedTuple} <: AbstractProblem
    P::PT
    sw::SWT
    m::Mesh
    ly::Layout
    nr::Int; nz::Int; nc::Int
    rc::Vector{Float64}; zc::Vector{Float64}; dr::Vector{Float64}; dz::Vector{Float64}; rf::Vector{Float64}; zf::Vector{Float64}
    fluid::BitMatrix
    cid::Matrix{Int}
    zk::Matrix{Int8}; rk::Matrix{Int8}
    uidx::Matrix{Int}; uval::Matrix{Float64}      # axial faces: global index of u, or the prescribed value
    vidx::Matrix{Int}                              # radial faces: global index of v, or 0 (v = 0 prescribed)
    Yin::Matrix{Float64}; rhoin::Vector{Float64}; kin::Vector{Float64}; win::Vector{Float64}   # per inlet column i
    Yamb::Vector{Float64}; rhoamb::Float64; kamb::Float64; wamb::Float64   # the outlet's ambient (coflow inlet) values
    ch::Chemistry; th::Thermo; tr::Transport; ko::KOmega
    Cbin::Matrix{Float64}                          # D_ik(T) = Cbin[i, k] T^n (Fuller, at p_ref, × diff_scale)
    T0::Float64
    mu::Float64
    wall_cell::Vector{Int}; wall_kind::Vector{Int8}; wall_dw::Vector{Float64}; wall_area::Vector{Float64}
    cell_wall::Vector{Int}                         # wall face of a cell (0: none; no cell touches two walls)
    eps_up::Float64; rho_cf::Float64; U_cf::Float64
    eps_vel::Float64; eps_log::Float64; dfac::Float64
    convection::Symbol
    shear_mean::Symbol                             # SHEAR_FACE_MEAN: :arithmetic (the guide's corner mean) or :harmonic
    Mi::NTuple{6,Float64}
    ptc_active::Bool
    uold::Vector{Float64}
    dtau::Vector{Float64}                          # per cell
    rho_o::Vector{Float64}; Y_o::Matrix{Float64}; k_o::Vector{Float64}; w_o::Vector{Float64}
    mesh_id::UInt64
    jac::Any                                       # the sparse AD Jacobian (built on first use)
    yvar::Bool                                     # SPECIES_VAR = :y: the species unknowns are Y_i (F2-8), else ℓ_i = ln Y_i
    theta_lim::Float64                             # §7.4 step 3: φ_f = φ_up + θ_lim (limited correction); 1 = the scheme itself
    react::Bool                                    # REACTIONS = :on (Stage 3): the EDM source of §4.5
    theta_r::Float64                               # the reaction homotopy θ_r (§9.10; 1 = the model); REACTIONS = :off ≡ rate × 0
    edm::EDT                                       # A, ln B, n, the regularisation (RATE_REG), τ_T form (TAU_T), the O₂ index
    kcap_fac::Float64                              # F3-4: the k-growth cap's relaxation factor (μ_0/μ_n)^p_cap, ≥ 1
    ncap::Int                                      # cells whose Δτ the k-growth cap shortened at the last ptc_on!
    energy::Bool                                   # ENERGY = :solve (Stage 4): T per cell, the enthalpy-form rows of §4.6
    eps_T::Float64                                 # van Albada ε for T: ε_lim S_T / D (§9.3)
    h_o::Vector{Float64}                           # mixture enthalpy of the previous pseudo-time level (ENERGY = :solve)
    Tlim::NTuple{2,Float64}                        # the NASA fits' common range [max T_lo, min T_hi] (the T step guard)
    theta_h::Float64                               # the heat-release homotopy θ_h (§7.3 Stage 4 fallback, B5; 1 = the model)
    uval_in::Vector{Float64}                       # INLET_RAMP (O-35): the prescribed velocities of the inlet row jf = 1 (θ_u = 1)
    ramp_n::Int                                    # INLET_RAMP: pseudo-steps of the ramp (0: off)
    sweeping::Bool                                 # PTC_STEP = :segregated, during the sweeps (O-35): Δτ as with DTAU_SOURCE = :kgrowth and DTAU_INFLOW = :on
end

"""
Species enthalpy of the energy rows under the heat-release homotopy (§7.3): h_i(T; θ_h) = h_i(T) − (1 − θ_h) Δ_fh_i, with
Δ_fh_i = H_i(298.15 K)/M_i of the NASA record (th.href); θ_h = 1 is h_i(T) exactly (x − 0.0 ≡ x).
"""
hth(jp, q::Int, T) = h_species(jp.th, q, T) - (1 - jp.theta_h) * jp.th.href[q]
"Mixture enthalpy Σ Y_i h_i(T; θ_h) of the energy rows."
function hmixth(jp, Y::AbstractVector, T)
    acc = zero(promote_type(eltype(Y), typeof(T)))
    for q in 1:NSPECIES
        acc += Y[q] * hth(jp, q, T)
    end
    return acc
end

"The species unknown of a mass fraction Y (Y itself with SPECIES_VAR = :y; ln Y, floored at Y_trace, with :log)."
yunk(jp, Y) = jp.yvar ? Y : log(max(Y, jp.P.Y_trace))
"The mass fraction of a species unknown x."
yval(jp, x) = jp.yvar ? x : exp(x)

"Read an inlet profile CSV (r, u, k, ω on the jet block's cell centres) and check its radii against the mesh."
function read_inlet_profile(path::AbstractString, rc::AbstractVector{Float64})
    header, rows, _ = read_csv(path)
    r = [parse(Float64, f[column(header, "r_m")]) for f in rows]
    length(r) == length(rc) || error("inlet profile $(basename(path)): $(length(r)) cells, the jet block has $(length(rc))")
    maximum(abs.(r .- rc) ./ rc) <= 1e-12 || error("inlet profile $(basename(path)): radii differ from the mesh's cell centres")
    return ([parse(Float64, f[column(header, c)]) for f in rows] for c in ("u_ms", "k_m2s2", "omega_1s"))
end

"""
    JetProblem(P, mesh_id, sw; inlet_profile = data/inlet_profiles/<mesh>.csv)

The Stage-2 problem on a mesh of data/tables/meshes.csv with the switches `sw` (REACTIONS and ENERGY stated).
"""
function JetProblem(P::Params, mesh::AbstractString, sw::NamedTuple; inlet_profile::AbstractString = "",
                    no_pipe::Bool = false, inlet_override = nothing, inlet_data = nothing)
    # ENERGY = :solve (Stage 4) needs the ℓ species form (the Stage-3 path; the Y form is Stage 2's only)
    (sw.ENERGY === :solve && get(sw, :SPECIES_VAR, :log) === :y) && error("ENERGY = :solve needs SPECIES_VAR = :log")
    # with reactions the species are solved in ℓ = ln Y (§3.6, the rate is evaluated from ℓ); SPECIES_VAR = :y is the Stage-2
    # form of F2-8 only, where the reaction block is not evaluated (a mass fraction of a Y-form state may be slightly negative)
    (sw.REACTIONS === :on && get(sw, :SPECIES_VAR, :log) === :y) && error("REACTIONS = :on needs SPECIES_VAR = :log (§3.6)")
    sw.WALL_TREATMENT === :wallfunction || error("WALL_TREATMENT: only :wallfunction in 2D")
    m = build_mesh(P, mesh; no_pipe = no_pipe)
    ly = Layout(m; has_T = sw.ENERGY === :solve)
    nr, nz = m.nr, m.nz
    th = Thermo(P; mode = sw.PROPS_CP); ch = Chemistry(P, th.nasa)
    zk = [_FK[k] for k in m.zkind]; rk = [_FK[k] for k in m.rkind]
    uidx = zeros(Int, nr, nz + 1); uval = zeros(nr, nz + 1); vidx = zeros(Int, nr + 1, nz)
    for c in 1:ly.ncell
        i, j = ly.cell_i[c], ly.cell_j[c]
        uN_idx(ly, c) > 0 && (uidx[i, j+1] = uN_idx(ly, c))
        vE_idx(ly, c) > 0 && (vidx[i+1, j] = vE_idx(ly, c))
    end
    Yf = fuel_inlet_Y(P, ch); Yo = coflow_inlet_Y(P; o2 = sw.COFLOW_O2, seeds = sw.COFLOW_SEEDS)
    rhoF = density(P, ch, Yf, P.T0); rhoO = density(P, ch, Yo, P.T0)
    ko = KOmega(P, sw)
    kcf = 1.5 * (P.I_T_cf * P.U_cf)^2; wcf = sqrt(kcf) / (ko.beta0s^(1 / 4) * P.L_T_cf)
    # the fully developed pipe profile at the model's viscosity (Stage 1): MU_MODEL = :fuel_value has its own (Stage 5b)
    pfile = sw.MU_MODEL === :fuel_value ? "$(mesh)_fuel_value.csv" : "$(mesh).csv"
    path = isempty(inlet_profile) ? joinpath(P.datadir, "inlet_profiles", pfile) : inlet_profile
    ij = m.range[:jet]
    uin, kin_, win_ = inlet_data === nothing ? read_inlet_profile(path, m.rc[ij]) : inlet_data
    Yin = fill(NaN, NSPECIES, nr); rhoin = fill(NaN, nr); kin = fill(NaN, nr); win = fill(NaN, nr)
    for i in 1:nr
        if zk[i, 1] == FK_FUEL
            k = i - first(ij) + 1
            uval[i, 1] = uin[k]; Yin[:, i] .= Yf; rhoin[i] = rhoF; kin[i] = kin_[k]; win[i] = win_[k]
        elseif zk[i, 1] == FK_COFLOW
            uval[i, 1] = P.U_cf; Yin[:, i] .= Yo; rhoin[i] = rhoO; kin[i] = kcf; win[i] = wcf
        end
    end
    if inlet_override !== nothing          # the exact identities of §9.8: every inlet (and the outlet's ambient) one state
        o = inlet_override
        for i in 1:nr
            zk[i, 1] in (FK_FUEL, FK_COFLOW) || continue
            o.u === nothing || (uval[i, 1] = o.u)
            Yin[:, i] .= o.Y; rhoin[i] = density(P, ch, o.Y, P.T0); kin[i] = o.k; win[i] = o.w
        end
        Yo = collect(o.Y); rhoO = density(P, ch, o.Y, P.T0); kcf = o.k; wcf = o.w
    end
    mu = sw.MU_MODEL === :constant ? P.mu_mix : P.TNF_nu * rhoF
    tr = Transport(P, th.nasa; mu_model = :constant)
    Cbin = [D_binary(tr, i, k, 1.0) for i in 1:NSPECIES, k in 1:NSPECIES]
    # wall faces (one per wall cell)
    wc = Int[]; wkd = Int8[]; wdw = Float64[]; wa = Float64[]
    cell_wall = zeros(Int, ly.ncell)
    for j in 1:nz, f in 2:nr
        if rk[f, j] == FK_WIN
            c = ly.cell_id[f-1, j]; push!(wc, c); push!(wkd, FK_WIN); push!(wdw, m.dr[f-1] / 2); push!(wa, m.rf[f] * m.dz[j])
        elseif rk[f, j] == FK_WOUT
            c = ly.cell_id[f, j]; push!(wc, c); push!(wkd, FK_WOUT); push!(wdw, m.dr[f] / 2); push!(wa, m.rf[f] * m.dz[j])
        end
    end
    for jf in 2:nz, i in 1:nr
        if zk[i, jf] == FK_WTOP
            c = ly.cell_id[i, jf]; push!(wc, c); push!(wkd, FK_WTOP); push!(wdw, m.dz[jf] / 2); push!(wa, m.rc[i] * m.dr[i])
        end
    end
    for (w, c) in enumerate(wc)
        cell_wall[c] == 0 || error("cell $c touches two walls")
        cell_wall[c] = w
    end
    shear = Symbol(get(sw, :SHEAR_FACE_MEAN, :arithmetic))
    N = ly.N
    # INLET_RAMP (O-35): the inlet velocities rise linearly over ramp_n pseudo-steps, each step adding at most half the velocity
    # guard: from rest, continuity has no pseudo-time term, so the first step must carry the whole inflow into the pipe whatever
    # Δτ, and the guard (Δu_max = 15 m/s against ≈ 90 m/s) stalls the damping at every CFL (run s4_all_restM0_20261120-1527)
    ramp_n = get(sw, :INLET_RAMP, :off) === :on ? ceil(Int, maximum(abs, view(uval, :, 1)) / (P.guard_du / 2)) : 0
    return JetProblem(P, sw, m, ly, nr, nz, ly.ncell, m.rc, m.zc, m.dr, m.dz, m.rf, m.zf, m.fluid, ly.cell_id, zk, rk,
                      uidx, uval, vidx, Yin, rhoin, kin, win, Yo, rhoO, kcf, wcf, ch, th, tr, ko, Cbin, P.T0, mu,
                      wc, wkd, wdw, wa, cell_wall, P.upwind_eps, P.rho_cf_ref, P.U_cf, P.limiter_eps * P.U_jet / P.D,
                      P.limiter_eps / P.D, P.limiter_delta, sw.CONVECTION, shear, Tuple(ch.M), false, zeros(N),
                      ones(ly.ncell), zeros(ly.ncell), zeros(NSPECIES, ly.ncell), zeros(ly.ncell), zeros(ly.ncell),
                      mesh_id64(m.sha256), nothing, get(sw, :SPECIES_VAR, :log) === :y, 1.0, sw.REACTIONS === :on, 1.0,
                      (A = P.EDM_A, lnB = log(P.EDM_B), n = P.smoothmin_n, reg = get(sw, :RATE_REG, :off) === :damp,
                       reglim = P.EDM_reg_limit, beta0 = get(sw, :TAU_T, :beta_star) === :beta0_star, iO2 = species_index(:O2)),
                      1.0, 0, sw.ENERGY === :solve, P.limiter_eps * P.S_phi_T / P.D, zeros(ly.ncell),
                      (maximum(th.nasa.Tlo), minimum(th.nasa.Thi)), 1.0, uval[:, 1], ramp_n, false)
end

nunknowns(jp::JetProblem) = jp.ly.N

"""
Cell states of u: ρ, Y (6), x (6), M, k, ω, μ_T, μ_e, D^m (6), D_T (6); with ENERGY = :solve also T, the species enthalpies
h_k(T) (6), the mixture h and c_p, and λ_eff = λ + c_p μ_T/Pr_T (Kays–Crawford, §4.6). With ENERGY = :frozen T ≡ T₀ (the
Stage-2/3 arithmetic unchanged).
"""
function cell_states(jp::JetProblem, u::AbstractVector{ElT}; probe::Bool = false) where {ElT}
    kw06 = jp.ko.model === :wilcox2006
    ly = jp.ly; nc = jp.nc; P = jp.P; Mi = jp.Mi
    rho = Vector{ElT}(undef, nc); kk = similar(rho); ww = similar(rho); muT = similar(rho); mue = similar(rho); Mm = similar(rho)
    muTd = similar(rho)
    Y = Matrix{ElT}(undef, NSPECIES, nc); X = similar(Y); Dm = similar(Y); DT = similar(Y)
    en = jp.energy
    Tc = Vector{ElT}(undef, en ? nc : 0); hk = Matrix{ElT}(undef, NSPECIES, en ? nc : 0)
    hm = similar(Tc); cpm = similar(Tc); lam = similar(Tc)
    T = jp.T0; tn = T^jp.tr.Texp
    for c in 1:nc
        if en
            T = u[T_idx(ly, c)]; tn = T^jp.tr.Texp; Tc[c] = T
        end
        kk[c] = exp(clamp(u[lk_idx(ly, c)], -50.0, 50.0)); ww[c] = exp(clamp(u[lw_idx(ly, c)], -50.0, 50.0))
        s5 = zero(ElT); inv = zero(ElT)
        for s in 1:NSOLVED
            x = u[lY_idx(ly, c, s)]
            y = jp.yvar ? x : exp(clamp(x, -700.0, 5.0)); Y[s, c] = y; s5 += y; inv += y / Mi[s]
        end
        Y[6, c] = 1 - s5; inv += Y[6, c] / Mi[6]
        M = 1 / inv; Mm[c] = M
        rho[c] = P.p_ref * M / (P.R_gas * T)
        if kw06                     # S20 Eq. (6): μ_T = ρk/ω̃; the k and ω diffusion keep ρk/ω (Eqs. (8)–(9))
            muTd[c] = rho[c] * kk[c] / ww[c]
            muT[c] = rho[c] * kk[c] / omega_limited(jp.ko, ww[c], cell_strain2(jp, u, c), probe)
        else
            muT[c] = rho[c] * kk[c] / ww[c]; muTd[c] = muT[c]
        end
        mue[c] = jp.mu + muT[c]
        for s in 1:NSPECIES
            X[s, c] = Y[s, c] * M / Mi[s]
        end
        for s in 1:NSPECIES
            acc = zero(ElT)
            for q in 1:NSPECIES
                q == s && continue
                acc += X[q, c] / (jp.Cbin[s, q] * tn)
            end
            Dm[s, c] = (1 - Y[s, c]) / acc
            Sct = jp.sw.SCT_MODEL === :constant ? one(ElT) * P.ScT_inf : jp.sw.SCT_MODEL === :sensitivity ? one(ElT) * P.ScT_sens :
                  kays_crawford((muT[c] / jp.mu) * (jp.mu / (rho[c] * Dm[s, c])), P.ScT_inf, P.KC_C)
            DT[s, c] = muT[c] / (rho[c] * Sct)
        end
        if en
            h = zero(ElT); cp = zero(ElT)
            for s in 1:NSPECIES
                hk[s, c] = hth(jp, s, T); h += Y[s, c] * hk[s, c]; cp += Y[s, c] * cp_species(jp.th, s, T)
            end
            hm[c] = h; cpm[c] = cp
            Prt = jp.sw.PRT_MODEL === :constant ? one(ElT) * P.PrT_inf : jp.sw.PRT_MODEL === :sensitivity ? one(ElT) * P.PrT_sens :
                  kays_crawford((muT[c] / jp.mu) * (jp.mu * cp / P.lambda_mix), P.PrT_inf, P.KC_C)
            lam[c] = P.lambda_mix + cp * muT[c] / Prt
        end
    end
    return (rho = rho, k = kk, w = ww, muT = muT, mue = mue, M = Mm, Y = Y, X = X, Dm = Dm, DT = DT,
            T = Tc, hk = hk, h = hm, cp = cpm, lam = lam, muTd = muTd)
end

"""
    cell_strain2(jp, u, c) -> 2S̄:S̄ of cell c

The zero-trace strain invariant of the 2006 model's stress limiter (S20 Eq. (6)), from the same cell-centred gradients as the
cell's P_k (§4.3): 2(∂v/∂r)² + 2(v/r)² + 2(∂u/∂z)² − ⅔(∇·u)² + γ², γ² the mean of the corner shears. Wall corners are left out
(their γ is τ_w/μ_e, which needs μ_T itself): in a wall cell the limiter sees the interior corners only.
"""
function cell_strain2(jp::JetProblem, u::AbstractVector{ElT}, c::Int) where {ElT}
    ly = jp.ly; i, j = ly.cell_i[c], ly.cell_j[c]; rc, dr, dz = jp.rc, jp.dr, jp.dz
    dvdr = (_vf(jp, u, i + 1, j) - _vf(jp, u, i, j)) / dr[i]
    dudz = (_uf(jp, u, i, j + 1) - _uf(jp, u, i, j)) / dz[j]
    vr = 0.5 * (_vf(jp, u, i, j) + _vf(jp, u, i + 1, j)) / rc[i]
    D = dvdr + vr + dudz
    g2 = zero(ElT)
    for (f, jf) in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))
        gb, _, kind = corner_bracket(jp, u, f, jf)
        (kind === :wall || kind === :zero || kind === :none) || (g2 += gb^2)
    end
    return max(zero(ElT), 2 * dvdr^2 + 2 * vr^2 + 2 * dudz^2 - (2 / 3) * D^2) + g2 / 4
end

@inline _uf(jp, u, i, jf) = (k = jp.uidx[i, jf]; k > 0 ? u[k] : oftype(u[1], jp.uval[i, jf]))
@inline _vf(jp, u, f, j) = (k = jp.vidx[f, j]; k > 0 ? u[k] : zero(u[1]))
@inline _uav(jp, i, jf) = 1 <= i <= jp.nr && 1 <= jf <= jp.nz + 1 && jp.zk[i, jf] != FK_SOLID
@inline _vav(jp, f, j) = 1 <= f <= jp.nr + 1 && 1 <= j <= jp.nz && jp.rk[f, j] != FK_SOLID
@inline _fl(jp, i, j) = 1 <= i <= jp.nr && 1 <= j <= jp.nz && jp.fluid[i, j]

"The wall-function quantities of every wall cell from its own state (u_∥ = the mean of its two wall-parallel face velocities)."
function wall_cells(jp::JetProblem, u::AbstractVector{ElT}, st) where {ElT}
    # a comprehension, so the element type is the wall function's concrete NamedTuple (a Vector{Any} made every use dispatch)
    return [begin
                c = jp.wall_cell[w]; i, j = jp.ly.cell_i[c], jp.ly.cell_j[c]
                upar = jp.wall_kind[w] == FK_WTOP ? 0.5 * (_vf(jp, u, i, j) + _vf(jp, u, i + 1, j)) :
                                                    0.5 * (_uf(jp, u, i, j) + _uf(jp, u, i, j + 1))
                wall_function(jp.ko, jp.sw.WF_FORM, st.rho[c], st.k[c], upar, jp.wall_dw[w], jp.mu)
            end for w in 1:length(jp.wall_cell)]
end

"Corner viscosity: arithmetic (the guide's rule, §9.3) or harmonic (the SHEAR_FACE_MEAN sensitivity) mean over the fluid cells."
function corner_mu(jp::JetProblem, st, f, jf)
    ElT = eltype(st.mue)
    s = zero(ElT); n = 0
    for (ii, jj) in ((f - 1, jf - 1), (f, jf - 1), (f - 1, jf), (f, jf))
        _fl(jp, ii, jj) || continue
        s += jp.shear_mean === :arithmetic ? st.mue[jp.cid[ii, jj]] : 1 / st.mue[jp.cid[ii, jj]]
        n += 1
    end
    return jp.shear_mean === :arithmetic ? s / n : n / s
end

"""
The corner shear bracket γ_c = (∂v/∂z + ∂u/∂r)_c and the rotation (∂v/∂z − ∂u/∂r)_c by the corner rules of §9.3: interior and
convex edges by velocity differences (wall velocities 0 at their staggered positions), inlet and outlet rows with the boundary
v = 0 at the half cell, axis and slip 0. Straight-wall corners return `:wall` (their γ_c comes from the wall functions).
"""
function corner_bracket(jp::JetProblem, u::AbstractVector{ElT}, f, jf) where {ElT}
    nr, nz = jp.nr, jp.nz
    (f == 1 || f == nr + 1) && return (zero(ElT), zero(ElT), :zero)
    nfl = count(((ii, jj),) -> _fl(jp, ii, jj), ((f - 1, jf - 1), (f, jf - 1), (f - 1, jf), (f, jf)))
    dru = jp.rc[f] - jp.rc[f-1]
    if jf == 1
        (_fl(jp, f - 1, 1) && _fl(jp, f, 1)) || return (zero(ElT), zero(ElT), :wall)
        dvdz = (_vf(jp, u, f, 1) - 0) / (jp.dz[1] / 2)
        dudr = (_uf(jp, u, f, 1) - _uf(jp, u, f - 1, 1)) / dru
        return (dvdz + dudr, dvdz - dudr, :inlet)
    elseif jf == nz + 1
        dvdz = (0 - _vf(jp, u, f, nz)) / (jp.dz[nz] / 2)
        dudr = (_uf(jp, u, f, nz + 1) - _uf(jp, u, f - 1, nz + 1)) / dru
        return (dvdz + dudr, dvdz - dudr, :outlet)
    end
    nfl == 2 && return (zero(ElT), zero(ElT), :wall)
    nfl >= 3 || return (zero(ElT), zero(ElT), :none)
    dvdz = (_vf(jp, u, f, jf) - _vf(jp, u, f, jf - 1)) / (jp.zc[jf] - jp.zc[jf-1])
    dudr = (_uf(jp, u, f, jf) - _uf(jp, u, f - 1, jf)) / dru
    return (dvdz + dudr, dvdz - dudr, nfl == 4 ? :interior : :convex)
end

"Wall cells touching a straight-wall corner (one or two), for γ_c = mean of τ_w/μ_e,P."
function corner_wall_cells(jp::JetProblem, f, jf)
    out = Int[]
    for (ii, jj) in ((f - 1, jf - 1), (f, jf - 1), (f - 1, jf), (f, jf))
        _fl(jp, ii, jj) || continue
        c = jp.cid[ii, jj]
        jp.cell_wall[c] > 0 && push!(out, c)
    end
    return out
end

"""
    residual!(jp::JetProblem, F, u; gross = nothing, pseudo = jp.ptc_active)

The Stage-2 residual (continuity, u, v, k, ω, five species rows).
"""
function residual!(jp::JetProblem, F::AbstractVector, u::AbstractVector; gross = nothing, pseudo::Bool = jp.ptc_active,
                   probe::Bool = false, kgrowth = nothing, rates = nothing, qvd = nothing)
    ElT = eltype(u)
    fill!(F, zero(ElT))
    ly = jp.ly; nr, nz, nc = jp.nr, jp.nz, jp.nc; P = jp.P; ko = jp.ko; sw = jp.sw
    rc, zc, dr, dz, rf, zf = jp.rc, jp.zc, jp.dr, jp.dz, jp.rf, jp.zf
    add!(i, x) = (F[i] += x; gross === nothing || (gross[i] += abs(ForwardDiff.value(x))); nothing)
    st = cell_states(jp, u; probe = probe)
    wfc = wall_cells(jp, u, st)
    va = jp.convection === :vanalbada
    el, ev, dfac = jp.eps_log, jp.eps_vel, jp.dfac
    th = jp.theta_lim                              # §7.4 step 3 blend of the limited correction (1: unchanged, bit for bit)
    # explicit arguments, not `a...`: the closures' vararg tuple was heap-allocated at every face (--track-allocation, 2026-11-19)
    recl(fLL, fL, fR, xLL, xL, xR, xf, e, d) = th == 1.0 ? recon_left(fLL, fL, fR, xLL, xL, xR, xf, e, d) :
                                               fL + th * (recon_left(fLL, fL, fR, xLL, xL, xR, xf, e, d) - fL)
    recr(fL, fR, fRR, xL, xR, xRR, xf, e, d) = th == 1.0 ? recon_right(fL, fR, fRR, xL, xR, xRR, xf, e, d) :
                                               fR + th * (recon_right(fL, fR, fRR, xL, xR, xRR, xf, e, d) - fR)
    lnk(c) = u[lk_idx(ly, c)]; lnw(c) = u[lw_idx(ly, c)]; lnY(c, s) = u[lY_idx(ly, c, s)]
    en = jp.energy; Tun(c) = u[T_idx(ly, c)]
    hdiff = get(sw, :ENTHALPY_DIFFUSION, :on) === :on
    # ------------------------------------------------------------------------------------------------ mass fluxes
    mz = zeros(ElT, nr, nz + 1); mr = zeros(ElT, nr + 1, nz)
    for i in 1:nr, jf in 1:nz+1
        k = jp.zk[i, jf]; A = rc[i] * dr[i]
        if k == FK_INT
            cb, ca = jp.cid[i, jf-1], jp.cid[i, jf]
            rhof = (dz[jf] * st.rho[cb] + dz[jf-1] * st.rho[ca]) / (dz[jf-1] + dz[jf])
            mz[i, jf] = rhof * _uf(jp, u, i, jf) * A
        elseif k == FK_FUEL || k == FK_COFLOW
            mz[i, jf] = jp.rhoin[i] * jp.uval[i, 1] * A
        elseif k == FK_OUTLET
            c = jp.cid[i, nz]; uh = _uf(jp, u, i, jf)
            s = smooth_sign(st.rho[c] * uh * A, jp.eps_up * jp.rho_cf * jp.U_cf * A)
            mz[i, jf] = upwind_blend(s, st.rho[c], jp.rhoamb) * uh * A
        end
    end
    for f in 2:nr, j in 1:nz
        jp.rk[f, j] == FK_INT || continue
        cw, ce = jp.cid[f-1, j], jp.cid[f, j]
        rhof = (dr[f] * st.rho[cw] + dr[f-1] * st.rho[ce]) / (dr[f-1] + dr[f])
        mr[f, j] = rhof * _vf(jp, u, f, j) * rf[f] * dz[j]
    end
    # ------------------------------------------------------------------------------------------------ continuity
    for c in 1:nc
        i, j = ly.cell_i[c], ly.cell_j[c]; r = p_idx(ly, c)
        add!(r, mz[i, j+1]); add!(r, -mz[i, j]); add!(r, mr[i+1, j]); add!(r, -mr[i, j])
    end
    # ------------------------------------------------------------------------------------- scalar fluxes (k, ω, Y)
    osplit = get(jp.sw, :OUTLET_SCALAR, :blend) === :split
    # one interior face between cells cL (left/below) and cR; cLL, cRR beyond (0 if none); positions along the normal
    function scalar_face!(cL, cR, cLL, cRR, xLL, xL, xR, xRR, xf, mf, A, dlt, dL, dR)
        s = smooth_sign(mf, jp.eps_up * jp.rho_cf * jp.U_cf * A)
        # reconstructions in the unknown variables, then physical values
        # lin: the unknown is the physical value (Y with :y, T), else its logarithm; e: the limiter's ε. Positional only: a
        # local function with keyword (or default) arguments has several methods and is boxed when captured (JET)
        function rec(fv, lin, e)
            fl, fr = fv(cL), fv(cR)
            vL = (va && cLL > 0) ? recl(fv(cLL), fl, fr, xLL, xL, xR, xf, e, dfac * e) : fl
            vR = (va && cRR > 0) ? recr(fl, fr, fv(cRR), xL, xR, xRR, xf, e, dfac * e) : fr
            return lin ? upwind_blend(s, vL, vR) : upwind_blend(s, exp(clamp(vL, -700.0, 50.0)), exp(clamp(vR, -700.0, 50.0)))
        end
        kf = rec(lnk, false, el); wf_ = rec(lnw, false, el)
        Gk = harmonic_face(jp.mu + ko.sigmas * st.muTd[cL], jp.mu + ko.sigmas * st.muTd[cR], dL, dR)
        Gw = harmonic_face(jp.mu + ko.sigma * st.muTd[cL], jp.mu + ko.sigma * st.muTd[cR], dL, dR)
        fk = mf * kf - Gk * A * (st.k[cR] - st.k[cL]) / dlt
        fw = mf * wf_ - Gw * A * (st.w[cR] - st.w[cL]) / dlt
        add!(lk_idx(ly, cL), fk); add!(lk_idx(ly, cR), -fk)
        add!(lw_idx(ly, cL), fw); add!(lw_idx(ly, cR), -fw)
        # species: convective (N₂ the complement of the five reconstructed face values), diffusive with the correction
        wL = dR / dlt; wR = dL / dlt                      # linear interpolation weights to the face
        rhof = wL * st.rho[cL] + wR * st.rho[cR]
        Yd = ntuple(q -> wL * st.Y[q, cL] + wR * st.Y[q, cR], NSPECIES)
        Mf = 1 / sum(Yd[q] / jp.Mi[q] for q in 1:NSPECIES)
        js = ntuple(q -> -rhof * harmonic_face(st.Dm[q, cL], st.Dm[q, cR], dL, dR) * (jp.Mi[q] / Mf) *
                         (st.X[q, cR] - st.X[q, cL]) / dlt -
                         rhof * harmonic_face(st.DT[q, cL], st.DT[q, cR], dL, dR) * (st.Y[q, cR] - st.Y[q, cL]) / dlt, NSPECIES)
        sj = sum(js)
        Ycs = ntuple(q -> rec(c -> lnY(c, q), jp.yvar, el), NSOLVED)
        for q in 1:NSOLVED
            fq = mf * Ycs[q] + (js[q] - Yd[q] * sj) * A
            add!(lY_idx(ly, cL, q), fq); add!(lY_idx(ly, cR, q), -fq)
        end
        if en                                             # energy (§9.3): ṁ h(T_f, Y_f) − λ_eff,f A ΔT/δ + Σ_k h_k(T̄_f) j_k A
            Tf = rec(Tun, true, jp.eps_T)
            yn2 = 1 - sum(Ycs)
            hf = yn2 * hth(jp, NSPECIES, Tf)
            for q in 1:NSOLVED
                hf += Ycs[q] * hth(jp, q, Tf)
            end
            lf = harmonic_face(st.lam[cL], st.lam[cR], dL, dR)
            fh = mf * hf - lf * A * (st.T[cR] - st.T[cL]) / dlt
            if hdiff
                Tb = wL * st.T[cL] + wR * st.T[cR]
                for q in 1:NSPECIES
                    fh += hth(jp, q, Tb) * (js[q] - Yd[q] * sj) * A
                end
                add!(T_idx(ly, cL), fh); add!(T_idx(ly, cR), -fh)
            else                                          # ENTHALPY_DIFFUSION = :off: h_k of each receiving cell (non-conservative)
                dL_ = zero(ElT); dR_ = zero(ElT)
                for q in 1:NSPECIES
                    jq = (js[q] - Yd[q] * sj) * A
                    dL_ += st.hk[q, cL] * jq; dR_ += st.hk[q, cR] * jq
                end
                add!(T_idx(ly, cL), fh + dL_); add!(T_idx(ly, cR), -(fh + dR_))
            end
        end
    end
    # boundary face of cell c with prescribed state (inlet); the face normal points into the cell (sgn = +1: flux into c)
    function inlet_face!(c, i, mf, A, db)
        kb, wb = jp.kin[i], jp.win[i]
        fk = mf * kb - (jp.mu + ko.sigmas * st.muTd[c]) * A * (st.k[c] - kb) / db
        fw = mf * wb - (jp.mu + ko.sigma * st.muTd[c]) * A * (st.w[c] - wb) / db
        add!(lk_idx(ly, c), -fk); add!(lw_idx(ly, c), -fw)
        Yb = view(jp.Yin, :, i)
        Mb = 1 / sum(Yb[q] / jp.Mi[q] for q in 1:NSPECIES)
        js = ntuple(q -> -st.rho[c] * st.Dm[q, c] * (jp.Mi[q] / st.M[c]) * (st.X[q, c] - Yb[q] * Mb / jp.Mi[q]) / db -
                         st.rho[c] * st.DT[q, c] * (st.Y[q, c] - Yb[q]) / db, NSPECIES)
        sj = sum(js)
        for q in 1:NSOLVED
            fq = mf * Yb[q] + (js[q] - Yb[q] * sj) * A
            add!(lY_idx(ly, c, q), -fq)
        end
        if en                                             # the inlet's T₀ at the half cell; h_k(T_b) in the enthalpy diffusion
            Tb = jp.T0
            fh = mf * hmixth(jp, Yb, Tb) - st.lam[c] * A * (st.T[c] - Tb) / db
            for q in 1:NSPECIES
                fh += (hdiff ? hth(jp, q, Tb) : st.hk[q, c]) * (js[q] - Yb[q] * sj) * A
            end
            add!(T_idx(ly, c), -fh)
        end
    end
    for i in 1:nr, jf in 1:nz+1
        k = jp.zk[i, jf]
        if k == FK_INT
            cL, cR = jp.cid[i, jf-1], jp.cid[i, jf]
            cLL = _fl(jp, i, jf - 2) ? jp.cid[i, jf-2] : 0; cRR = _fl(jp, i, jf + 1) ? jp.cid[i, jf+1] : 0
            xLL = cLL > 0 ? zc[jf-2] : 0.0; xRR = cRR > 0 ? zc[jf+1] : 0.0
            scalar_face!(cL, cR, cLL, cRR, xLL, zc[jf-1], zc[jf], xRR, zf[jf], mz[i, jf], rc[i] * dr[i], zc[jf] - zc[jf-1],
                         zf[jf] - zc[jf-1], zc[jf] - zf[jf])
        elseif k == FK_FUEL || k == FK_COFLOW
            inlet_face!(jp.cid[i, 1], i, mz[i, 1], rc[i] * dr[i], dz[1] / 2)
        elseif k == FK_OUTLET
            c = jp.cid[i, nz]; mf = mz[i, jf]; A = rc[i] * dr[i]; dlt_up = jp.eps_up * jp.rho_cf * jp.U_cf * A
            if osplit                                                       # F2-5 (OUTLET_SCALAR = :split)
                add!(lk_idx(ly, c), split_flux(mf, dlt_up, st.k[c], jp.kamb))
                add!(lw_idx(ly, c), split_flux(mf, dlt_up, st.w[c], jp.wamb))
                for q in 1:NSOLVED
                    add!(lY_idx(ly, c, q), split_flux(mf, dlt_up, st.Y[q, c], jp.Yamb[q]))
                end
                en && add!(T_idx(ly, c), split_flux(mf, dlt_up, st.h[c], hmixth(jp, jp.Yamb, jp.T0)))
            else
                s = smooth_sign(mf, dlt_up)
                add!(lk_idx(ly, c), mf * upwind_blend(s, st.k[c], jp.kamb))
                add!(lw_idx(ly, c), mf * upwind_blend(s, st.w[c], jp.wamb))
                for q in 1:NSOLVED
                    add!(lY_idx(ly, c, q), mf * upwind_blend(s, st.Y[q, c], jp.Yamb[q]))
                end
                en && add!(T_idx(ly, c), mf * upwind_blend(s, st.h[c], hmixth(jp, jp.Yamb, jp.T0)))
            end
        end
    end
    for f in 2:nr, j in 1:nz
        jp.rk[f, j] == FK_INT || continue
        cL, cR = jp.cid[f-1, j], jp.cid[f, j]
        cLL = _fl(jp, f - 2, j) ? jp.cid[f-2, j] : 0; cRR = _fl(jp, f + 1, j) ? jp.cid[f+1, j] : 0
        xLL = cLL > 0 ? rc[f-2] : 0.0; xRR = cRR > 0 ? rc[f+1] : 0.0
        scalar_face!(cL, cR, cLL, cRR, xLL, rc[f-1], rc[f], xRR, rf[f], mr[f, j], rf[f] * dz[j], rc[f] - rc[f-1],
                     rf[f] - rc[f-1], rc[f] - rf[f])
    end
    # wall faces: the ω penalty toward ω_wf (no k or species flux)
    for (w, c) in enumerate(jp.wall_cell)
        add!(lw_idx(ly, c), -ko.gamma_pen * jp.mu * (wfc[w].omega_wf - st.w[c]) / jp.wall_dw[w] * jp.wall_area[w])
    end
    # ------------------------------------------------------------------------------------- momentum: helpers
    # convected u along z at the face between axial faces jfL and jfR = jfL + 1 (position zc[jfL] for u faces jfL … )
    function uconv_z(i, jfL, mflux, A)
        s = smooth_sign(mflux, jp.eps_up * jp.rho_cf * jp.U_cf * A)
        uL0 = _uf(jp, u, i, jfL); uR0 = _uf(jp, u, i, jfL + 1); uL, uR = uL0, uR0; xf = zc[jfL]
        if va
            _uav(jp, i, jfL - 1) && (uL = recl(_uf(jp, u, i, jfL - 1), uL0, uR0, zf[jfL-1], zf[jfL], zf[jfL+1], xf, ev, dfac * ev))
            _uav(jp, i, jfL + 2) && (uR = recr(uL0, uR0, _uf(jp, u, i, jfL + 2), zf[jfL], zf[jfL+1], zf[jfL+2], xf, ev, dfac * ev))
        end
        return upwind_blend(s, uL, uR)
    end
    # convected u along r in face row jf at the radial face f (between columns f−1 and f)
    function uconv_r(f, jf, mflux, A)
        s = smooth_sign(mflux, jp.eps_up * jp.rho_cf * jp.U_cf * A)
        uL0 = _uf(jp, u, f - 1, jf); uR0 = _uf(jp, u, f, jf); uL, uR = uL0, uR0
        if va
            _uav(jp, f - 2, jf) && (uL = recl(_uf(jp, u, f - 2, jf), uL0, uR0, rc[f-2], rc[f-1], rc[f], rf[f], ev, dfac * ev))
            _uav(jp, f + 1, jf) && (uR = recr(uL0, uR0, _uf(jp, u, f + 1, jf), rc[f-1], rc[f], rc[f+1], rf[f], ev, dfac * ev))
        end
        return upwind_blend(s, uL, uR)
    end
    # convected v along r at position rc[iL] between radial faces iL and iL+1 (row j)
    function vconv_r(iL, j, mflux, A)
        s = smooth_sign(mflux, jp.eps_up * jp.rho_cf * jp.U_cf * A)
        vL0 = _vf(jp, u, iL, j); vR0 = _vf(jp, u, iL + 1, j); vL, vR = vL0, vR0
        if va
            _vav(jp, iL - 1, j) && (vL = recl(_vf(jp, u, iL - 1, j), vL0, vR0, rf[iL-1], rf[iL], rf[iL+1], rc[iL], ev, dfac * ev))
            _vav(jp, iL + 2, j) && (vR = recr(vL0, vR0, _vf(jp, u, iL + 2, j), rf[iL], rf[iL+1], rf[iL+2], rc[iL], ev, dfac * ev))
        end
        return upwind_blend(s, vL, vR)
    end
    # convected v along z at the axial face jf (between rows jf−1 and jf) on radial face f
    function vconv_z(f, jf, mflux, A)
        jf == nz + 1 && return zero(ElT)                                  # outlet: normal flow, v = 0
        s = smooth_sign(mflux, jp.eps_up * jp.rho_cf * jp.U_cf * A)
        vR0 = _vf(jp, u, f, jf)
        if jf == 1                                                         # inlet: v = 0 at z = 0
            return upwind_blend(s, zero(ElT), vR0)
        end
        vL0 = _vf(jp, u, f, jf - 1); vL, vR = vL0, vR0
        if va
            _vav(jp, f, jf - 2) && (vL = recl(_vf(jp, u, f, jf - 2), vL0, vR0, zc[jf-2], zc[jf-1], zc[jf], zf[jf], ev, dfac * ev))
            _vav(jp, f, jf + 1) && (vR = recr(vL0, vR0, _vf(jp, u, f, jf + 1), zc[jf-1], zc[jf], zc[jf+1], zf[jf], ev, dfac * ev))
        end
        return upwind_blend(s, vL, vR)
    end
    tke = sw.TKE_IN_STRESS === :on
    Dc(c) = (i = ly.cell_i[c]; j = ly.cell_j[c];
             (rf[i+1] * _vf(jp, u, i + 1, j) - rf[i] * _vf(jp, u, i, j)) / (rc[i] * dr[i]) + (_uf(jp, u, i, j + 1) - _uf(jp, u, i, j)) / dz[j])
    tauzz(c) = (i = ly.cell_i[c]; j = ly.cell_j[c];
                st.mue[c] * (2 * (_uf(jp, u, i, j + 1) - _uf(jp, u, i, j)) / dz[j] - (2 / 3) * Dc(c)) - (tke ? (2 / 3) * st.rho[c] * st.k[c] : zero(ElT)))
    taurr(c) = (i = ly.cell_i[c]; j = ly.cell_j[c];
                st.mue[c] * (2 * (_vf(jp, u, i + 1, j) - _vf(jp, u, i, j)) / dr[i] - (2 / 3) * Dc(c)) - (tke ? (2 / 3) * st.rho[c] * st.k[c] : zero(ElT)))
    taurz_corner(f, jf) = (b = corner_bracket(jp, u, f, jf); b[3] in (:zero, :none, :wall) ? zero(ElT) : corner_mu(jp, st, f, jf) * b[1])
    # wall shear on a momentum CV's wall face: CV velocity, the mean k, ρ of the wall cells (or the one wall cell of a split face)
    function cv_wall_tau(cells, upar, dw)
        kb = sum(st.k[c] for c in cells) / length(cells); rb = sum(st.rho[c] for c in cells) / length(cells)
        return wall_function(ko, sw.WF_FORM, rb, kb, upar, dw, jp.mu).tau_w
    end
    Lp = jp.m.Lp; R = jp.m.R; Rt = R + jp.m.tw
    # ------------------------------------------------------------------------------------- momentum: u-CVs
    for i in 1:nr, jf in 2:nz+1
        row = jp.uidx[i, jf]; row > 0 || continue
        uC = u[row]
        if jf <= nz                                                        # a full u-CV between cells jb, ja
            jb, ja = jf - 1, jf; cb, ca = jp.cid[i, jb], jp.cid[i, ja]
            dzu = zc[ja] - zc[jb]; Az = rc[i] * dr[i]
            mlo = 0.5 * (mz[i, jf-1] + mz[i, jf]); mhi = 0.5 * (mz[i, jf] + mz[i, jf+1])
            add!(row, mhi * uconv_z(i, jf, mhi, Az)); add!(row, -mlo * uconv_z(i, jf - 1, mlo, Az))
            for (f, sgn) in ((i + 1, 1), (i, -1))
                mrad = 0.5 * (mr[f, jb] + mr[f, ja]); Arad = rf[f] * dzu
                f >= 2 && f <= nr && (add!(row, sgn * mrad * uconv_r(f, jf, mrad, Arad)))
            end
            add!(row, -(tauzz(ca) - tauzz(cb)) * Az)
            add!(row, (u[p_idx(ly, ca)] - u[p_idx(ly, cb)]) * Az)
            # radial-face shear: east (f = i+1) and west (f = i) faces
            for (f, sgn) in ((i + 1, 1), (i, -1))
                (f == 1 || f == nr + 1) && continue                         # axis (zero area) and slip wall (no shear)
                kb_, ka_ = jp.rk[f, jb], jp.rk[f, ja]
                if (kb_ == FK_WIN || kb_ == FK_WOUT) && (ka_ == FK_WIN || ka_ == FK_WOUT)      # whole face on a pipe wall
                    wcol = kb_ == FK_WIN ? f - 1 : f
                    tau = cv_wall_tau((jp.cid[wcol, jb], jp.cid[wcol, ja]), uC, kb_ == FK_WIN ? dr[f-1] / 2 : dr[f] / 2)
                    trz = kb_ == FK_WIN ? -tau : tau                       # τ_rz at the wall (outward normal +r on the east)
                    add!(row, -sgn * rf[f] * trz * dzu)
                elseif (kb_ == FK_WIN || kb_ == FK_WOUT) && ka_ == FK_INT                          # split face at the lip edge
                    wcol = kb_ == FK_WIN ? f - 1 : f
                    tau = cv_wall_tau((jp.cid[wcol, jb],), uC, kb_ == FK_WIN ? dr[f-1] / 2 : dr[f] / 2)
                    trz = kb_ == FK_WIN ? -tau : tau
                    add!(row, -sgn * rf[f] * trz * (Lp - zc[jb]))
                    add!(row, -sgn * rf[f] * taurz_corner(f, jf) * (zc[ja] - Lp))
                elseif kb_ == FK_INT && ka_ == FK_INT
                    add!(row, -sgn * rf[f] * taurz_corner(f, jf) * dzu)
                end
            end
            if pseudo
                rhoz = (dz[ja] * st.rho[cb] + dz[jb] * st.rho[ca]) / (dz[jb] + dz[ja])
                rhoz_o = (dz[ja] * jp.rho_o[cb] + dz[jb] * jp.rho_o[ca]) / (dz[jb] + dz[ja])
                add!(row, Az * dzu * (rhoz * uC - rhoz_o * jp.uold[row]) / (0.5 * (jp.dtau[cb] + jp.dtau[ca])))
            end
        else                                                               # the outlet half CV (§6.6)
            c = jp.cid[i, nz]; Az = rc[i] * dr[i]; hz = jp.m.H - zc[nz]
            mH = mz[i, nz+1]; mlo = 0.5 * (mz[i, nz] + mH)
            add!(row, mH * uC)
            # lower face: smooth upwind between u(i, nz) (reconstructed from below) and u_H
            s = smooth_sign(mlo, jp.eps_up * jp.rho_cf * jp.U_cf * Az)
            uL = _uf(jp, u, i, nz)
            va && _uav(jp, i, nz - 1) && (uL = recl(_uf(jp, u, i, nz - 1), uL, uC, zf[nz-1], zf[nz], zf[nz+1], zc[nz], ev, dfac * ev))
            add!(row, -mlo * upwind_blend(s, uL, uC))
            for (f, sgn) in ((i + 1, 1), (i, -1))
                (f == 1 || f == nr + 1) && continue
                mrad = 0.5 * mr[f, nz]; Arad = rf[f] * hz
                add!(row, sgn * mrad * uconv_r(f, nz + 1, mrad, Arad))
                add!(row, -sgn * rf[f] * taurz_corner(f, nz + 1) * hz)
            end
            add!(row, -(0 - (-u[p_idx(ly, c)] + tauzz(c))) * Az)
            if pseudo
                sH = smooth_sign(st.rho[c] * uC * Az, jp.eps_up * jp.rho_cf * jp.U_cf * Az)
                rf_ = upwind_blend(sH, st.rho[c], jp.rhoamb)
                sHo = smooth_sign(jp.rho_o[c] * jp.uold[row] * Az, jp.eps_up * jp.rho_cf * jp.U_cf * Az)
                rf_o = upwind_blend(sHo, jp.rho_o[c], jp.rhoamb)
                add!(row, Az * hz * (rf_ * uC - rf_o * jp.uold[row]) / jp.dtau[c])
            end
        end
    end
    # ------------------------------------------------------------------------------------- momentum: v-CVs
    for f in 2:nr, j in 1:nz
        row = jp.vidx[f, j]; row > 0 || continue
        vC = u[row]; iw, ie = f - 1, f; cw, ce = jp.cid[iw, j], jp.cid[ie, j]
        Vv = (rc[ie]^2 - rc[iw]^2) / 2 * dz[j]; Aax = (rc[ie]^2 - rc[iw]^2) / 2
        mw = 0.5 * (mr[f-1, j] + mr[f, j]); me = 0.5 * (mr[f, j] + mr[f+1, j])
        add!(row, me * vconv_r(f, j, me, rc[ie] * dz[j])); add!(row, -mw * vconv_r(f - 1, j, mw, rc[iw] * dz[j]))
        ms = 0.5 * (mz[iw, j] + mz[ie, j]); mn = 0.5 * (mz[iw, j+1] + mz[ie, j+1])
        add!(row, mn * vconv_z(f, j + 1, mn, Aax)); add!(row, -ms * vconv_z(f, j, ms, Aax))
        add!(row, -(rc[ie] * taurr(ce) - rc[iw] * taurr(cw)) * dz[j])
        # axial-face shear: north (jf = j+1) and south (jf = j)
        for (jf, sgn) in ((j + 1, 1), (j, -1))
            if jf == 1 || jf == nz + 1
                add!(row, -sgn * taurz_corner(f, jf) * Aax)
                continue
            end
            kw_, ke_ = jp.zk[iw, jf], jp.zk[ie, jf]
            if kw_ == FK_WTOP && ke_ == FK_WTOP                                   # whole face on the lip top
                tau = cv_wall_tau((cw, ce), vC, dz[j] / 2)
                add!(row, -sgn * tau * Aax)                                       # τ_rz at a wall below = +τ_w (outward −z)
            elseif kw_ == FK_INT && ke_ == FK_WTOP                                # split at r = R: fluid part r < R, wall part
                tau = cv_wall_tau((ce,), vC, dz[j] / 2)
                add!(row, -sgn * tau * (rc[ie]^2 - R^2) / 2)
                add!(row, -sgn * taurz_corner(f, jf) * (R^2 - rc[iw]^2) / 2)
            elseif kw_ == FK_WTOP && ke_ == FK_INT                                # split at r = R + t_w
                tau = cv_wall_tau((cw,), vC, dz[j] / 2)
                add!(row, -sgn * tau * (Rt^2 - rc[iw]^2) / 2)
                add!(row, -sgn * taurz_corner(f, jf) * (rc[ie]^2 - Rt^2) / 2)
            else
                add!(row, -sgn * taurz_corner(f, jf) * Aax)
            end
        end
        # hoop term (stress, with the r-weight) and pressure
        wE = (rf[f] - rc[iw]) / (rc[ie] - rc[iw]); wW = 1 - wE
        muef = wW * st.mue[cw] + wE * st.mue[ce]; Df = wW * Dc(cw) + wE * Dc(ce)
        rkf = wW * st.rho[cw] * st.k[cw] + wE * st.rho[ce] * st.k[ce]
        tthth = muef * (2 * vC / rf[f] - (2 / 3) * Df) - (tke ? (2 / 3) * rkf : zero(ElT))
        add!(row, tthth * (rc[ie] - rc[iw]) * dz[j])
        add!(row, (u[p_idx(ly, ce)] - u[p_idx(ly, cw)]) * Vv / (rc[ie] - rc[iw]))
        if pseudo
            rhor = (dr[ie] * st.rho[cw] + dr[iw] * st.rho[ce]) / (dr[iw] + dr[ie])
            rhor_o = (dr[ie] * jp.rho_o[cw] + dr[iw] * jp.rho_o[ce]) / (dr[iw] + dr[ie])
            add!(row, Vv * (rhor * vC - rhor_o * jp.uold[row]) / (0.5 * (jp.dtau[cw] + jp.dtau[ce])))
        end
    end
    # ------------------------------------------------------------------------------------- k, ω sources
    for c in 1:nc
        i, j = ly.cell_i[c], ly.cell_j[c]
        V = rc[i] * dr[i] * dz[j]
        dvdr = (_vf(jp, u, i + 1, j) - _vf(jp, u, i, j)) / dr[i]
        dudz = (_uf(jp, u, i, j + 1) - _uf(jp, u, i, j)) / dz[j]
        vr = 0.5 * (_vf(jp, u, i, j) + _vf(jp, u, i + 1, j)) / rc[i]
        D = dvdr + vr + dudz
        g2 = zero(ElT); o2 = zero(ElT)
        for (f, jf) in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))
            gb, ob, kind = corner_bracket(jp, u, f, jf)
            if kind === :wall
                cs = corner_wall_cells(jp, f, jf)
                gc = isempty(cs) ? zero(ElT) : sum(wfc[jp.cell_wall[q]].tau_w / st.mue[q] for q in cs) / length(cs)
                g2 += gc^2; o2 += (gc / 2)^2
            elseif kind === :zero || kind === :none
                nothing
            else
                g2 += gb^2; o2 += (ob / 2)^2
            end
        end
        g2 /= 4; o2 /= 4
        w = jp.cell_wall[c]
        shearP = w > 0 ? wall_production(ko, sw.WF_FORM, wfc[w], st.muT[c], jp.mu, st.rho[c], jp.wall_dw[w]) : st.muT[c] * g2
        Pk = st.muT[c] * (2 * dvdr^2 + 2 * vr^2 + 2 * dudz^2 - (2 / 3) * D^2) + shearP - (tke ? (2 / 3) * st.rho[c] * st.k[c] * D : zero(ElT))
        # viscous dissipation (§4.6, §4.10): Q_vd = μ_e Φ from the same cell-centred gradients as P_k (wall corners γ = τ_w/μ_e)
        if en && sw.VISC_DISS === :on
            Qvd = st.mue[c] * (2 * dvdr^2 + 2 * vr^2 + 2 * dudz^2 - (2 / 3) * D^2 + g2)
            add!(T_idx(ly, c), -V * Qvd)
            qvd === nothing || (qvd[c] = ForwardDiff.value(Qvd))
        end
        # χ_ω (S or Ŝ) and χ_k from cell gradients (boundary face gradients per §9.3)
        bw = ko.beta0s * st.w[c]
        kw06 = ko.model === :wilcox2006          # 2006: χ_ω on Ŝ (S20 Eq. (13)), no f_β*, cross diffusion in the ω row
        xw = (sw.CHI_W_TENSOR === :S && !kw06) ? o2 * (dvdr + dudz) / bw^3 : o2 * (-vr) / bw^3
        beta = ko.beta0 * f_beta(ko, xw, sw.F_BETA)
        gk = cell_grad_kw(jp, st, wfc, c, i, j)
        dkw = gk[1] * gk[3] + gk[2] * gk[4]
        chik = dkw / st.w[c]^3
        # (the pattern probe forces f_β* onto its χ_k > 0 branch so that its dependencies appear; §9.5)
        bstar = kw06 ? one(ElT) * ko.beta0s :
                ko.beta0s * ((probe && sw.F_BETA_STAR === :on) ? (1 + ko.fbs_a * chik^2) / (1 + ko.fbs_b * chik^2) :
                             f_beta_star(ko, chik, sw.F_BETA_STAR))
        kw06 && add!(lw_idx(ly, c), -V * cross_diffusion(ko, st.rho[c], st.w[c], dkw, probe))
        # F2-6b: the local growth rate of k (production minus destruction per unit k), recorded for the local Δτ
        kgrowth === nothing || (kgrowth[c] = max(0.0, ForwardDiff.value(Pk / (st.rho[c] * st.k[c]) - bstar * st.w[c])))
        add!(lk_idx(ly, c), -V * Pk); add!(lk_idx(ly, c), V * bstar * st.rho[c] * st.k[c] * st.w[c])
        # the eddy-dissipation reactions (§4.5) in log form: r_j = (A ρ/τ_T) m_n(a₁, a₂, a₃), τ_T = 1/(β* ω) (TAU_T), the smooth
        # minimum ln m_n = −(1/n) logsumexp(−n ln a_k); the rate is multiplied by θ_r, and by zero when REACTIONS = :off (§29.3
        # R15: the same code path; every entry then equals the Stage-2 entry plus an exact zero). Not evaluated in the Y form.
        if !jp.yvar
            E = jp.edm; ch = jp.ch
            rf_ = (jp.react ? jp.theta_r : 0.0) * E.A * st.rho[c] * (E.beta0 ? ko.beta0s : bstar) * st.w[c]
            for jr in 1:size(ch.nu, 2)
                f = ch.fuel[jr]; pr = ch.product[jr]; o = E.iO2
                la1 = lnY(c, f) - log(abs(ch.nu[f, jr]) * jp.Mi[f])
                la2 = lnY(c, o) - log(abs(ch.nu[o, jr]) * jp.Mi[o])
                la3 = E.lnB + lnY(c, pr) - log(ch.nu[pr, jr] * jp.Mi[pr])
                if E.reg                                   # RATE_REG = :damp: a_k × Y_k/(Y_k + Y_lim) on the fuel and O₂ terms
                    la1 += lnY(c, f) - log(exp(lnY(c, f)) + E.reglim); la2 += lnY(c, o) - log(exp(lnY(c, o)) + E.reglim)
                end
                rj = rf_ * exp(smooth_min_log(E.n, la1, la2, la3))
                rates === nothing || (rates[jr, c] = ForwardDiff.value(rj))
                for q in 1:NSOLVED
                    ch.nu[q, jr] == 0 && continue
                    add!(lY_idx(ly, c, q), -V * jp.Mi[q] * ch.nu[q, jr] * rj)
                end
            end
        end
        add!(lw_idx(ly, c), -V * ko.alpha * st.w[c] * Pk / st.k[c]); add!(lw_idx(ly, c), V * beta * st.rho[c] * st.w[c]^2)
    end
    # ------------------------------------------------------------------------------------- pseudo-time: scalar rows
    if pseudo
        for c in 1:nc
            i, j = ly.cell_i[c], ly.cell_j[c]
            a = rc[i] * dr[i] * dz[j] / jp.dtau[c]
            add!(p_idx(ly, c), a * (st.rho[c] - jp.rho_o[c]))
            add!(lk_idx(ly, c), a * (st.rho[c] * st.k[c] - jp.rho_o[c] * jp.k_o[c]))
            add!(lw_idx(ly, c), a * (st.rho[c] * st.w[c] - jp.rho_o[c] * jp.w_o[c]))
            for q in 1:NSOLVED
                add!(lY_idx(ly, c, q), a * (st.rho[c] * st.Y[q, c] - jp.rho_o[c] * jp.Y_o[q, c]))
            end
            en && add!(T_idx(ly, c), a * (st.rho[c] * st.h[c] - jp.rho_o[c] * jp.h_o[c]))
        end
    end
    return F
end

"""
Cell gradients (∂k/∂r, ∂k/∂z, ∂ω/∂r, ∂ω/∂z) of cell c: each the mean of its two face gradients; boundary faces: inlet
values at the half cell; wall-function walls: zero for k, the target ω_wf at the half cell for ω; axis, slip, outlet: zero.
"""
function cell_grad_kw(jp::JetProblem, st, wfc, c, i, j)
    ElT = eltype(st.k)
    rc, zc, dr, dz = jp.rc, jp.zc, jp.dr, jp.dz
    w = jp.cell_wall[c]
    function face(fv, bval_in, wallval, dir, side)   # side −1: west/south, +1: east/north
        if dir === :r
            f = side < 0 ? i : i + 1; k = jp.rk[f, j]
            if k == FK_INT
                cn = jp.cid[side < 0 ? i - 1 : i + 1, j]
                return side < 0 ? (fv(c) - fv(cn)) / (rc[i] - rc[i-1]) : (fv(cn) - fv(c)) / (rc[i+1] - rc[i])
            elseif (k == FK_WIN || k == FK_WOUT) && wallval !== nothing
                return side < 0 ? (fv(c) - wallval) / (dr[i] / 2) : (wallval - fv(c)) / (dr[i] / 2)
            end
            return zero(ElT)
        else
            jf = side < 0 ? j : j + 1; k = jp.zk[i, jf]
            if k == FK_INT
                cn = jp.cid[i, side < 0 ? j - 1 : j + 1]
                return side < 0 ? (fv(c) - fv(cn)) / (zc[j] - zc[j-1]) : (fv(cn) - fv(c)) / (zc[j+1] - zc[j])
            elseif (k == FK_FUEL || k == FK_COFLOW)
                return (fv(c) - bval_in) / (dz[1] / 2)
            elseif k == FK_WTOP && wallval !== nothing
                return (fv(c) - wallval) / (dz[j] / 2)
            end
            return zero(ElT)
        end
    end
    fk(q) = st.k[q]; fw(q) = st.w[q]
    wv = w > 0 ? wfc[w].omega_wf : nothing
    kin = jp.kin[i]; win = jp.win[i]
    dkr = 0.5 * (face(fk, kin, nothing, :r, -1) + face(fk, kin, nothing, :r, 1))
    dkz = 0.5 * (face(fk, kin, nothing, :z, -1) + face(fk, kin, nothing, :z, 1))
    dwr = 0.5 * (face(fw, win, wv, :r, -1) + face(fw, win, wv, :r, 1))
    dwz = 0.5 * (face(fw, win, wv, :z, -1) + face(fw, win, wv, :z, 1))
    return (dkr, dkz, dwr, dwz)
end

# ------------------------------------------------------------------------------------------------------- PTC and the kernel
function ptc_on!(jp::JetProblem, uold::Vector{Float64}, cfl::Float64; fac = nothing)
    copyto!(jp.uold, uold)
    st = cell_states(jp, uold)
    ly = jp.ly; nr, nz = jp.nr, jp.nz
    copyto!(jp.rho_o, st.rho); copyto!(jp.Y_o, st.Y); copyto!(jp.k_o, st.k); copyto!(jp.w_o, st.w)
    jp.energy && copyto!(jp.h_o, st.h)
    den = zeros(jp.nc)
    # §12.2; with ENERGY = :solve also the energy diffusivity λ_eff/c_p (λ/c_p ≈ 9 μ with the reference's constants)
    Gam(c) = jp.energy ? max(st.mue[c], st.rho[c] * (maximum(view(st.Dm, :, c)) + maximum(view(st.DT, :, c))), st.lam[c] / st.cp[c]) :
                         max(st.mue[c], st.rho[c] * (maximum(view(st.Dm, :, c)) + maximum(view(st.DT, :, c))))
    # F2-6b (DTAU_SOURCE = :kgrowth): the source time scale of k. Where production exceeds destruction (ω small beside shear)
    # k grows at λ = P_k/(ρk) − β*ω, and the pseudo-time Jacobian of the k row is singular where Δτ_c λ = 1 (the §7.3 column
    # spans λ up to ~10¹¹ s⁻¹, so at any CFL some cell is near it). The cap Δτ_c ≤ τ/λ_c (τ = guard_tau) keeps every cell at
    # most the fraction τ of the way to its singular step, whatever the CFL.
    # F3-4 (DTAU_SOURCE = :kgrowth_relax): the cap relaxes with the march's progress, Δτ_c ≤ (τ/λ_c)(μ_0/μ_n)^p_cap (Stage-2 gate,
    # item 3): at steady state the cap stays active wherever production exceeds destruction, so a fixed cap holds the march.
    kg = zeros(jp.nc)
    # O-35: during the sweeps of PTC_STEP = :segregated the cap is unrelaxed and the inflow is counted, whatever the two switches
    # say (the pseudo-time step the sweeps were developed with); from the hand-over on the switches apply
    dsrc = jp.sweeping ? :kgrowth : get(jp.sw, :DTAU_SOURCE, :guide)
    dsrc in (:kgrowth, :kgrowth_relax) && residual!(jp, zeros(jp.ly.N), uold; pseudo = false, kgrowth = kg)
    capf = dsrc === :kgrowth_relax ? jp.kcap_fac : 1.0
    jp.ncap = 0
    # O-35 (DTAU_INFLOW = :on): the convective part of the denominator is max(Σ outflow, Σ inflow) instead of Σ outflow. A cell at
    # rest behind an inlet (B6) has no outflow yet, so the guide's Δτ_c is its diffusive time scale, ≈ 300 × the transit time of
    # the 80 m/s inflow, and the march's first step fails at the fuel inlet's first cell. Where Σ in = Σ out (every cell at a
    # steady state) Δτ_c is the guide's. With :off nothing is added (the guide's Δτ_c bit for bit).
    inflow = jp.sweeping || get(jp.sw, :DTAU_INFLOW, :off) === :on
    for c in 1:jp.nc
        i, j = ly.cell_i[c], ly.cell_j[c]
        oc = 0.0; ic = 0.0
        for (f, jj, side) in ((i, j, -1), (i + 1, j, 1))
            A = jp.rf[f] * jp.dz[j]; A == 0 && continue
            k = jp.rk[f, j]
            vface = k == FK_INT ? uold[jp.vidx[f, j]] : 0.0
            rho_ = st.rho[c]
            out = side * rho_ * vface * A
            den[c] += max(out, 0.0)
            oc += max(out, 0.0); ic += max(-out, 0.0)
            if k == FK_INT
                cn = jp.cid[side < 0 ? i - 1 : i + 1, j]
                den[c] += max(Gam(c), Gam(cn)) * A / abs(jp.rc[side < 0 ? i - 1 : i + 1] - jp.rc[i])
            elseif k == FK_WIN || k == FK_WOUT
                den[c] += Gam(c) * A / (jp.dr[i] / 2)
            end
        end
        for (jf, side) in ((j, -1), (j + 1, 1))
            A = jp.rc[i] * jp.dr[i]; k = jp.zk[i, jf]
            uface = jp.uidx[i, jf] > 0 ? uold[jp.uidx[i, jf]] : jp.uval[i, jf]
            out = side * st.rho[c] * uface * A
            den[c] += max(out, 0.0)
            oc += max(out, 0.0); ic += max(-out, 0.0)
            if k == FK_INT
                cn = jp.cid[i, side < 0 ? j - 1 : j + 1]
                den[c] += max(Gam(c), Gam(cn)) * A / abs(jp.zc[side < 0 ? j - 1 : j + 1] - jp.zc[j])
            elseif k == FK_FUEL || k == FK_COFLOW || k == FK_WTOP
                den[c] += Gam(c) * A / (jp.dz[j] / 2)
            end
        end
        inflow && ic > oc && (den[c] += ic - oc)
        jp.dtau[c] = cfl * (fac === nothing ? 1.0 : fac[c]) * st.rho[c] * jp.rc[i] * jp.dr[i] * jp.dz[j] / den[c]
        if kg[c] > 0 && capf * jp.P.guard_tau / kg[c] < jp.dtau[c]
            jp.dtau[c] = capf * jp.P.guard_tau / kg[c]; jp.ncap += 1
        end
    end
    jp.ptc_active = true
    return jp
end
ptc_off!(jp::JetProblem) = (jp.ptc_active = false; jp)

"""
INLET_RAMP (O-35): before pseudo-step n the prescribed inlet velocities are θ_u = min(1, n/ramp_n) of their values (every
inflow term follows: the inlet mass fluxes, the momentum boundary values, Δτ); returns θ_u. θ_u = 1 restores the values
exactly; with the switch off (ramp_n = 0) nothing changes.
"""
function inlet_ramp!(jp::JetProblem, n::Int)
    jp.ramp_n == 0 && return 1.0
    th = min(1.0, n / jp.ramp_n)
    for i in 1:jp.nr
        jp.uval[i, 1] = th == 1.0 ? jp.uval_in[i] : th * jp.uval_in[i]
    end
    return th
end

"""
Per-cell pseudo-time factors of finding F2-6 from a Newton correction du at u°: f_c = min(1, 1/r_c), r_c the largest of
|Δℓ_k|/Δℓ_max, |Δℓ_ω|/Δℓ_max, |Δℓ_i|/Δℓ_max (every species but a rising trace, which the map of F2-4 moves in Y; a
falling trace's correction comes from its neighbours' changes through the fluxes and would take it below zero in Y) and
|Δu|/Δu_max of the cell's own velocity unknowns, with the guard limits of §9.10. A component driven by a source that does not vanish with it
(ω in the stagnant strip above the lip: α ρ S²) has Δℓ ∝ Δτ_c, so the reduced Δτ_c brings its correction to the limit; the
factors relax by the SER growth cap per accepted step (a path device: the steady state does not depend on Δτ).
"""
has_local_dtau(jp::JetProblem) = (s = get(jp.sw, :LOCAL_DTAU, :guide); s === :factors || s === :factors_start)
local_dtau_iterate(jp::JetProblem) = get(jp.sw, :LOCAL_DTAU, :guide) === :factors
function local_dtau_factor(jp::JetProblem, du::Vector{Float64}, u::Vector{Float64})
    P = jp.P; ly = jp.ly
    lYg = log(P.guard_Yguard); tr = get(jp.sw, :TRACE_UPDATE, :log) === :log1p
    f = ones(jp.nc)
    for c in 1:jp.nc
        r = max(abs(du[lk_idx(ly, c)]), abs(du[lw_idx(ly, c)])) / P.guard_dlnk
        for q in 1:NSOLVED
            k = lY_idx(ly, c, q)
            if jp.yvar
                r = max(r, abs(du[k]) / P.guard_dY); continue
            end
            (tr && u[k] < lYg && du[k] >= 0) && continue          # a rising trace moves exactly enough in Y (F2-4)
            r = max(r, abs(du[k]) / P.guard_dlnY)                 # a falling trace: ΔY = Y Δℓ ∝ Δτ_c must stay within Y
        end
        for k in (uN_idx(ly, c), vE_idx(ly, c))
            k > 0 && (r = max(r, abs(du[k]) / P.guard_du))
        end
        jp.energy && (r = max(r, abs(du[T_idx(ly, c)]) / P.guard_dT))
        r > 1 && (f[c] = 1 / r)
    end
    return f
end

"""
The update map of finding F2-4 (`TRACE_UPDATE = :log1p`): a species component whose current mass fraction is below Y_guard
(a trace) moves by ℓ_new = ℓ + sign(Δℓ) log1p(α|Δℓ|), i.e. Y_new = Y (1 + αΔℓ) when it rises (linear in Y) and
Y_new = Y/(1 + α|Δℓ|) when it falls (positive for every α); every other component moves as u + α du. The direction stays
the Newton direction (dY = Y dℓ), and the map agrees with u + α du to first order in α du. In ℓ a trace at 10⁻²⁰ that receives
a finite flux has a correction ΔY/Y ~ 10¹⁷ (and the coupled corrections of its neighbours' traces can be as large, of either
sign), and the guide's uniform scaling (§9.10) then freezes every unknown; the species rows are nearly linear in Y (exactly so
at frozen flow without reaction), where the Y-space step is close to exact.
"""
function step_retraction(jp::JetProblem)
    (!jp.yvar && get(jp.sw, :TRACE_UPDATE, :log) === :log1p) || return nothing
    lYg = log(jp.P.guard_Yguard)
    isY = falses(jp.ly.N)
    for c in 1:jp.nc, q in 1:NSOLVED
        isY[lY_idx(jp.ly, c, q)] = true
    end
    return function (utr, u, du, a)
        @inbounds for j in eachindex(u)
            utr[j] = (isY[j] && u[j] < lYg) ? u[j] + sign(du[j]) * log1p(a * abs(du[j])) : u[j] + a * du[j]
        end
        return utr
    end
end

"""
The companion of the F2-4 map: a simplified correction is computed with the Jacobian at u, whose trace rows scale with
Y(u); after the map has moved a trace to Y(utr), its correction is expressed at the trial point, Δū Y(u)/Y(utr) (the same
change of Y in the trial point's logarithm). Without it a trace lifted from 10⁻²⁰ to 10⁻³ turns any leftover residual of its
row into a simplified correction of 10⁸ and the monotonicity test of the kernel fails on it.
"""
function correction_rescale(jp::JetProblem)
    (!jp.yvar && get(jp.sw, :TRACE_UPDATE, :log) === :log1p) || return nothing
    lYg = log(jp.P.guard_Yguard)
    ks = [lY_idx(jp.ly, c, q) for c in 1:jp.nc for q in 1:NSOLVED]
    return function (db, u, utr)
        @inbounds for j in ks
            u[j] < lYg && (db[j] *= exp(u[j] - utr[j]))
        end
        return db
    end
end

"""
The uniform step guard of §9.10 (species logs, N₂ fraction to boundary, k and ω logs, velocities; none on p). With
`TRACE_UPDATE = :log1p` (F2-4) a trace (current Y < Y_guard) is not limited by the ℓ rule: a rising trace enters the N₂
fraction to boundary through its Y-space value, a falling one the floor rule through its mapped value (ℓ − log1p(s|Δℓ|) ≥
ℓ − τ(ℓ − ℓ_floor)).
"""
function step_guard(jp::JetProblem, du::Vector{Float64}, u::Vector{Float64})
    P = jp.P; ly = jp.ly
    s = 1.0; idx = 0
    tr = get(jp.sw, :TRACE_UPDATE, :log) === :log1p
    lYg = log(P.guard_Yguard)
    for c in 1:jp.nc
        for q in 1:NSOLVED
            k = lY_idx(ly, c, q)
            if jp.yvar                                              # F2-8: |ΔY_i| ≤ ΔY_max (replaces the ℓ rule)
                si = P.guard_dY / max(abs(du[k]), eps()); si < s && (s = si; idx = k)
                continue
            end
            if tr && u[k] < lYg
                if du[k] < 0                                        # falling trace: the floor through the mapped value
                    si = expm1(P.guard_tau * max(u[k] - P.ell_floor, 0.0)) / -du[k]; si < s && (s = si; idx = k)
                end
                continue
            end
            Y = exp(u[k]); Yn = exp(u[k] + du[k])
            if max(Y, Yn) >= P.guard_Yguard
                si = P.guard_dlnY / max(abs(du[k]), eps()); si < s && (s = si; idx = k)
            elseif du[k] < 0
                si = P.guard_tau * max(u[k] - P.ell_floor, 0.0) / -du[k]; si < s && (s = si; idx = k)
            end
        end
        for k in (lk_idx(ly, c), lw_idx(ly, c))
            si = P.guard_dlnk / max(abs(du[k]), eps()); si < s && (s = si; idx = k)
        end
        for k in (uN_idx(ly, c), vE_idx(ly, c))
            k > 0 || continue
            si = P.guard_du / max(abs(du[k]), eps()); si < s && (s = si; idx = k)
        end
        if jp.energy                                    # |ΔT| ≤ ΔT_max, and the fraction to boundary of the NASA fits' range
            k = T_idx(ly, c); dT = du[k]
            si = P.guard_dT / max(abs(dT), eps()); si < s && (s = si; idx = k)
            gap = dT < 0 ? u[k] - jp.Tlim[1] : jp.Tlim[2] - u[k]
            si = P.guard_tau * gap / max(abs(dT), eps()); si < s && (s = si; idx = k)
        end
    end
    # N₂ fraction to boundary: Y_N2(u + s du) ≥ (1 − τ) Y_N2(u) in every cell (bisection on the exact closure)
    Yq(k, a) = jp.yvar ? u[k] + a * du[k] : (tr && u[k] < lYg) ? exp(u[k] + sign(du[k]) * log1p(a * abs(du[k]))) : exp(u[k] + a * du[k])
    yn2(c, a) = 1 - sum(Yq(lY_idx(ly, c, q), a) for q in 1:NSOLVED)
    for c in 1:jp.nc
        y0 = yn2(c, 0.0); lim = (1 - P.guard_tau) * y0
        yn2(c, s) >= lim && continue
        lo, hi = 0.0, s
        for _ in 1:Int(P.n2_bisections)
            mid = (lo + hi) / 2
            yn2(c, mid) >= lim ? (lo = mid) : (hi = mid)
        end
        lo < s && (s = lo; idx = lY_idx(ly, c, 1))
    end
    return s, idx
end

ptc_step_mode(jp::JetProblem) = get(jp.sw, :PTC_STEP, :converged)
sweep_phase!(jp::JetProblem, on::Bool) = (jp.sweeping = on; nothing)

"""
The sweeps' mixing-length limit (O-35), a projection after the turbulence group's update: √k/ω ≤ W/10, i.e. ln ω ≥ ½ ln k −
ln(W/10), W the domain's width. In the model's converged states the largest mixing length is W/40 to W/60 (M0: 3.9 mm second
order, 5.9 mm first order, W = 229 mm; scripts/diag/lmix_summary.jl), so the limit is inactive there; in run
s4_all_restsegM0_20261121-1259 the sweeps reached 43 mm by sweep 60 and 356 m by sweep 80 (ω 6e-4 1/s, μ_T/μ 5e7) in the jet's
outer shear layer far downstream, and the coupled march could not start from those states (run s4_all_handoverM0_20261123-1257).
"""
function sweep_project!(jp::JetProblem, u::Vector{Float64}, group::Symbol)
    group === :turbulence || return 0
    ly = jp.ly; ll = log(jp.P.W_domain / 10); n = 0
    for c in 1:jp.nc
        lo = 0.5 * u[lk_idx(ly, c)] - ll
        u[lw_idx(ly, c)] < lo && (u[lw_idx(ly, c)] = lo; n += 1)
    end
    return n
end

"""
`SEG_DIAG = :transport` (O-35): the transport part of each scalar row's diagonal in a group's block. In the non-conservative
rows the convection and diffusion of φ read Σ a_nb (φ_c − φ_nb) with a_nb ≥ 0, so their part of the diagonal is the sum of the
row's negative entries for the same unknown in the other cells, each taken back from the column's variable to φ (an entry for
ln φ_nb carries the factor φ_nb) and into the row's own (φ_c). With it the least diagonal is the row without its sources' positive
feedback. The pseudo-time part alone is not: where a source's feedback exceeds the transport part the row loses its
dominance over its neighbours, and the block is close to singular wherever Δτ is large (run s4_all_restoneM0air200_20261123-2204:
from air, at rest, the first sweep's species solve asked for Δℓ of 10¹⁹ in the far field, with alternating signs from cell to
cell, and the trace map took each as ΔY = 0.1; from the coflow's composition the same corrections were cut by the Δℓ limit).
The flow group has no such rows. The residual is untouched.
"""
function sweep_transport_diag(jp::JetProblem, Jg, g, u)
    g.name === :flow && return nothing
    ly = jp.ly; n = length(g.idx)
    fld = [decode(ly, k)[3] for k in g.idx]
    sc = [is_log_unknown(jp, k) ? exp(u[k]) : 1.0 for k in g.idx]
    acc = zeros(n); rv = rowvals(Jg); nz = nonzeros(Jg)
    for m in 1:n, t in nzrange(Jg, m)
        l = rv[t]
        l != m && nz[t] < 0 && fld[l] === fld[m] && (acc[l] -= nz[t] / sc[m])
    end
    return acc .* sc
end

"""
`SEG_CHORD = :scaled` (O-35): a group's second iteration reuses the first's factors, which hold ∂R/∂φ · φ(u_J) for a logarithm
ln φ. Its solution is Δφ/φ(u_J), and the correction of ln φ at the current state is Δφ/φ(u): each logarithm's entry times
φ(u_J)/φ(u). Without it a trace that the first iteration raised from 10⁻²⁰ to 10⁻⁹ has its second correction multiplied by 10¹¹
(run s4_all_restoneM0air200g_20261124-1250: from air every trace at the outlet's backflow reached the map's cap, ΔY = 0.1 halved
by the damping, in the first sweep; from the coflow's composition the first iteration moves a logarithm by 1 at most).

`SEG_SCALE = :columns`: the scalar groups' blocks with their columns in φ (Y, k, ω) instead of ln φ. A column for ln Y carries
the factor Y, 10⁻²⁰ for a trace beside 0.2 for O₂, and UMFPACK, which scales rows only, lost the species block on such states
(run s4_all_restoneM0x2air200cs_20261124-1318, the state of sweep 109 at CFL 34: |J d − b| of 10¹⁹ max|b| as it is, 5×10⁻¹⁵ with
the columns scaled; Pardiso, which scales both, 9×10⁻¹⁵ either way): the `linear_residual_species` rejections, and the block
"nearly singular" on prolonged states at CFL ≳ 10. The flow group is solved as it is.
"""
sweep_column_scale(jp::JetProblem, g, u) = g.name === :flow ? nothing : [is_log_unknown(jp, k) ? exp(u[k]) : 1.0 for k in g.idx]

function sweep_chord_scale!(jp::JetProblem, dg, g, uj, u)
    for (l, k) in enumerate(g.idx)
        is_log_unknown(jp, k) && (dg[l] *= exp(uj[k] - u[k]))
    end
    return dg
end

"""
`SEG_BOUNDS = :dtau` (O-35): the species block couples a cell's species through the linearised rate, and the eddy-dissipation
rate is a minimum: its linearisation follows the limiting branch past zero, so with a large Δτ the block's solution can run
the reaction backward (run s4_all_restoneM0air200p_20261124-1555, the fuel inlet's wall cell, ω 4×10⁷ s⁻¹: ΔY_O2 = +5.6 with a
right-hand side asking for less O₂; the limiter scaled the direction and kept it, and the sweeps settled there at 6,000 K with
Y_O2 0.8). A cell in which the solution takes any species outside [0, 1] has the pseudo-time part of its species rows
multiplied by 1 + `add` (Δτ divided by it), and the sweep solves the block again: the cell's species stay coupled, so the
correction stays stoichiometric, and it shrinks until the linearisation holds. Removing the cell's couplings instead (tried
first, run s4_all_restoneM0air200b_20261124-1612) kept O₂ in range and made products without limit (Y_CO2 + Y_H2O = 1.0 in
the pipe). Returns the number of cells.
"""
function sweep_bound_cells!(jp::JetProblem, Jg, g, d, u, dtau, sc, add)
    g.name === :species || return 0
    ly = jp.ly; loc = Dict{Int,Int}(k => l for (l, k) in enumerate(g.idx)); n = 0; ls = zeros(Int, NSOLVED)
    for c in 1:jp.nc
        bad = false
        for q in 1:NSOLVED
            k = lY_idx(ly, c, q); l = loc[k]; ls[q] = l
            y = jp.yvar ? u[k] + d[l] : exp(u[k]) * (1 + d[l])
            (y < 0 || y > 1) && (bad = true)
        end
        bad || continue
        for (q, l) in enumerate(ls)
            Jg[l, l] += add * dtau[lY_idx(ly, c, q)] / (sc === nothing ? 1.0 : sc[l])
        end
        n += 1
    end
    return n
end

"""
The sweeps' row operations (O-35), (E, D, d_τ). k, ω, Y_i: the row minus the cell's value times its continuity row
(pseudo-time term included): the conservative rows Σ ṁ φ_f + … + V(ρφ − ρ°φ°)/Δτ become Σ ṁ (φ_f − φ_c) + … + V ρ°(φ_c − φ°)/Δτ,
and the mass imbalance left between the groups of a sweep is not a source of the scalars. The energy row in its temperature
form: minus h_N2(T_c) times the continuity row and minus (h_i(T_c) − h_N2(T_c)) times each species row, so that the
composition carried into a cell is not read as a change of T while the species lag (run s4_all_restsegM0_20261121-1234: T fell
23 K per sweep at the fuel inlet, the fuel's formation enthalpy flowing into cells still holding the start's composition) and the
heat release appears as Σ h_i ω̇_i. D: the derivative of these coefficients by the row's own unknown times the rows they
multiply. d_τ: the pseudo-time part of each scalar row's diagonal, V ρ° φ′/Δτ (φ′ = k, ω, Y or 1, c_p), which the sweep keeps as
the least diagonal (no positive feedback of a source on its own unknown: the k growth, the product-limited rate).
"""
function sweep_rowops(jp::JetProblem, u::Vector{Float64}, F::Vector{Float64})
    st = cell_states(jp, u); ly = jp.ly; N = ly.N
    ri = collect(1:N); ci = collect(1:N); vv = ones(N); D = zeros(N); dt = zeros(N)
    for c in 1:jp.nc
        p = p_idx(ly, c); Fp = F[p]
        a = jp.ptc_active ? jp.rc[ly.cell_i[c]] * jp.dr[ly.cell_i[c]] * jp.dz[ly.cell_j[c]] / jp.dtau[c] * jp.rho_o[c] : 0.0
        k = lk_idx(ly, c); push!(ri, k); push!(ci, p); push!(vv, -st.k[c]); D[k] = st.k[c] * Fp; dt[k] = a * st.k[c]
        k = lw_idx(ly, c); push!(ri, k); push!(ci, p); push!(vv, -st.w[c]); D[k] = st.w[c] * Fp; dt[k] = a * st.w[c]
        for q in 1:NSOLVED
            k = lY_idx(ly, c, q); dphi = jp.yvar ? 1.0 : st.Y[q, c]
            push!(ri, k); push!(ci, p); push!(vv, -st.Y[q, c]); D[k] = dphi * Fp; dt[k] = a * dphi
        end
        if jp.energy
            k = T_idx(ly, c); T = st.T[c]
            hn = st.hk[NSPECIES, c]; cpn = cp_species(jp.th, NSPECIES, T)
            push!(ri, k); push!(ci, p); push!(vv, -hn); dd = cpn * Fp
            for q in 1:NSOLVED
                kq = lY_idx(ly, c, q)
                push!(ri, k); push!(ci, kq); push!(vv, -(st.hk[q, c] - hn)); dd += (cp_species(jp.th, q, T) - cpn) * F[kq]
            end
            D[k] = dd; dt[k] = a * st.cp[c]
        end
    end
    return sparse(ri, ci, vv, N, N), D, dt
end

"""
The groups of `PTC_STEP = :segregated` (O-35), those of the reference's segregated solver in its order: the flow (velocities
and pressure, with the momentum and continuity rows), the species, the temperature (ENERGY = :solve), the turbulence (ln k,
ln ω). Damping 0.5 each; one iteration for the flow and the temperature, two for the species and the turbulence per sweep
(guide choices of 2026-11-21, to be tuned; the reference uses 0.35–0.5 and 1–3).
"""
function sweep_groups(jp::JetProblem)
    b = weight_blocks(jp)
    g = [(name = :flow, idx = sort(vcat(b[1], b[2])), damping = 0.5, iterations = 1),
         (name = :species, idx = sort(reduce(vcat, b[5:4+NSOLVED])), damping = 0.5, iterations = 2)]
    jp.energy && push!(g, (name = :temperature, idx = sort(b[end]), damping = 0.5, iterations = 1))
    push!(g, (name = :turbulence, idx = sort(vcat(b[3], b[4])), damping = 0.5, iterations = 2))
    return g
end

"""
`PTC_STEP = :linear_clip` (O-35): the limits of the uniform guard of §9.10 applied cell by cell. The scalars of a cell
(species, ln k, ln ω, T) are scaled by the cell's own factor, the largest that keeps each within its limit: a species logarithm
Δℓ_max (and the floor rule below Y_guard), a species in Y ΔY_max and the fraction τ of itself, ln k and ln ω Δℓ_max, T ΔT_max
and the fraction τ of its distance to the fits' range. A trace under F2-4's map is clipped on its own (it rises by at most
ΔY_max in Y and falls by at most Δℓ_max and the floor rule). Then, cell by cell, the species corrections are scaled so that
Y_N2 keeps the fraction 1 − τ. The velocities and the pressure are scaled together by one factor, the largest that keeps every
velocity within Δu_max (a clipped velocity field would not conserve mass). Returns the number of clipped cells and traces (the
flow block counting as one), the smallest kept fraction and its index.
"""
function clip_correction!(jp::JetProblem, du::Vector{Float64}, u::Vector{Float64})
    P = jp.P; ly = jp.ly
    tr = get(jp.sw, :TRACE_UPDATE, :log) === :log1p
    lYg = log(P.guard_Yguard)
    nclip = 0; amin = 1.0; iw = 0
    # the flow unknowns (u, v, p) by one common factor: continuity has no pseudo-time term, and velocities clipped one by one
    # leave a field that does not conserve mass (run s4_all_restlinM0_20261121-1144: |u| 377 m/s behind a 90 m/s inlet by step 68,
    # k 1e14 m²/s²)
    sf = 1.0; kf = 0
    for c in 1:jp.nc, k in (uN_idx(ly, c), vE_idx(ly, c))
        k > 0 || continue
        si = P.guard_du / max(abs(du[k]), eps()); si < sf && (sf = si; kf = k)
    end
    if sf < 1
        for c in 1:jp.nc, k in (uN_idx(ly, c), vE_idx(ly, c), p_idx(ly, c))
            k > 0 && (du[k] *= sf)
        end
        nclip += 1; amin = sf; iw = kf
    end
    # the scalars cell by cell: a trace under F2-4's map is clipped on its own (its correction in ℓ is carried by its neighbours'
    # fluxes and says nothing about the cell); every other scalar of the cell (species, ln k, ln ω, T) by the cell's one factor,
    # the largest that keeps each within its limit, so that the coupled unknowns of a cell (k with ω, T with the composition)
    # keep the Newton direction (run s4_all_restlinM0_20261121-1151 clipped them one by one: k 7e3 m²/s² in the pipe, T 80 K below T₀)
    for c in 1:jp.nc
        r = 1.0; kr = 0
        for q in 1:NSOLVED
            k = lY_idx(ly, c, q); d = du[k]
            if jp.yvar
                lim = d > 0 ? P.guard_dY : min(P.guard_dY, P.guard_tau * max(u[k], 0.0))
            elseif tr && u[k] < lYg
                hi = P.guard_dY * exp(-u[k]); lo = -expm1(min(P.guard_dlnY, P.guard_tau * max(u[k] - P.ell_floor, 0.0)))
                dn = clamp(d, lo, hi)
                if dn != d
                    nclip += 1; a = abs(dn) / abs(d); a < amin && (amin = a; iw = k); du[k] = dn
                end
                continue
            else
                lim = (d > 0 || u[k] >= lYg) ? P.guard_dlnY : min(P.guard_dlnY, P.guard_tau * max(u[k] - P.ell_floor, 0.0))
            end
            ri = abs(d) / max(lim, floatmin()); ri > r && (r = ri; kr = k)
        end
        for k in (lk_idx(ly, c), lw_idx(ly, c))
            ri = abs(du[k]) / P.guard_dlnk; ri > r && (r = ri; kr = k)
        end
        if jp.energy
            k = T_idx(ly, c); d = du[k]
            lim = d > 0 ? min(P.guard_dT, P.guard_tau * max(jp.Tlim[2] - u[k], 0.0)) : min(P.guard_dT, P.guard_tau * max(u[k] - jp.Tlim[1], 0.0))
            ri = abs(d) / max(lim, floatmin()); ri > r && (r = ri; kr = k)
        end
        r > 1 || continue
        f = 1 / r
        for q in 1:NSOLVED
            k = lY_idx(ly, c, q)
            (!jp.yvar && tr && u[k] < lYg) || (du[k] *= f)
        end
        du[lk_idx(ly, c)] *= f; du[lw_idx(ly, c)] *= f
        jp.energy && (du[T_idx(ly, c)] *= f)
        nclip += 1; f < amin && (amin = f; iw = kr)
    end
    # Y_N2(u + du) ≥ (1 − τ) Y_N2(u), cell by cell (bisection on the exact closure, as the uniform guard's)
    Yq(k, a) = jp.yvar ? u[k] + a * du[k] : (tr && u[k] < lYg) ? exp(u[k] + sign(du[k]) * log1p(a * abs(du[k]))) : exp(u[k] + a * du[k])
    yn2(c, a) = 1 - sum(Yq(lY_idx(ly, c, q), a) for q in 1:NSOLVED)
    for c in 1:jp.nc
        lim = (1 - P.guard_tau) * yn2(c, 0.0)
        yn2(c, 1.0) >= lim && continue
        lo = 0.0; hi = 1.0
        for _ in 1:Int(P.n2_bisections)
            mid = (lo + hi) / 2
            yn2(c, mid) >= lim ? (lo = mid) : (hi = mid)
        end
        for q in 1:NSOLVED
            du[lY_idx(ly, c, q)] *= lo
        end
        nclip += 1; lo < amin && (amin = lo; iw = lY_idx(ly, c, 1))
    end
    return nclip, amin, iw
end

"""
Finding F3-1 (`SPECIES_NORM = :yequiv`, ℓ species only): the kernel's weight of a species component ℓ_i is replaced by its
Y-equivalent, w = (Y_i + afrac rms(Y_i over the block))/Y_i, so that a correction Δℓ counts as the change of mass fraction
Y Δℓ relative to the species' own scale (the measure of the Y form). With §11.3's weight |ℓ| + afrac rms(ℓ) a trace at
10⁻²⁰ (|ℓ| ≈ 46) whose correction is 10¹² in ℓ (10⁻⁸ in Y) dominates the norm, and the damping test fails on it.
"""
function weight_modifier(jp::JetProblem)
    (!jp.yvar && get(jp.sw, :SPECIES_NORM, :guide) === :yequiv) || return nothing
    blocks = weight_blocks(jp)[5:4+NSOLVED]            # the species blocks (vel, p, k, ω first; T last with ENERGY = :solve)
    afrac = jp.P.afrac
    return function (w, u)
        for b in blocks
            s = 0.0
            for j in b
                s += exp(2 * u[j])
            end
            sc = afrac * sqrt(s / length(b))
            for j in b
                Y = exp(u[j]); w[j] = (Y + sc) / Y
            end
        end
        return w
    end
end

"F3-4: the march's progress μ_0/μ_n sets the k-growth cap's relaxation (DTAU_SOURCE = :kgrowth_relax; otherwise no effect)."
function merit_progress!(jp::JetProblem, ratio::Float64)
    jp.kcap_fac = get(jp.sw, :DTAU_SOURCE, :guide) === :kgrowth_relax ? max(1.0, ratio)^jp.P.kcap_relax_exp : 1.0
    return jp
end
"The cells the k-growth cap shortened at this pseudo-step and the cap's relaxation factor, for the march's log line."
ptc_note(jp::JetProblem) = get(jp.sw, :DTAU_SOURCE, :guide) === :guide ? "" : @sprintf("  kcap %d cells (×%.1e)", jp.ncap, jp.kcap_fac)
"F3-5: CFL_GROWTH = :easy."
cfl_easy(jp::JetProblem) = get(jp.sw, :CFL_GROWTH, :ser) === :easy

"""
Finding F3-3 (`MERIT_SCALE = :massflux`): in the SER merit only (not in the residual, the gates or REL_RES_TOL), each species
row's gross terms are floored by its cell's continuity gross terms, G_i ← max(G_i, G_cont), so that a species imbalance counts
as a fraction of the cell's mass throughput (the scale of a mass-fraction row; with ℓ unknowns the row's own gross terms scale
with Y). With §12.3's measure the rows of traces and of small mass fractions (O₂ at 10⁻²⁰ on the rich side, the coflow's
seeds on the lean side) sit at q ≈ 1 until they relax, carry ≈ 96 % of Σq² from the Burke–Schumann start, and SER cannot grow
the CFL (run `s3_all_upwind1_20261101-1057`: μ flat at 0.16, CFL 0.008). A path device: the steady state does not depend on it.
"""
function merit_gross!(jp::JetProblem, G::Vector{Float64})
    get(jp.sw, :MERIT_SCALE, :row) === :massflux || return G
    for c in 1:jp.nc
        gc = G[p_idx(jp.ly, c)]
        for q in 1:NSOLVED
            k = lY_idx(jp.ly, c, q); G[k] = max(G[k], gc)
        end
    end
    return G
end

function weight_blocks(jp::JetProblem)
    ly = jp.ly
    vel = Int[]; pp = Int[]; kk = Int[]; ww = Int[]; ys = [Int[] for _ in 1:NSOLVED]; tt = Int[]
    for c in 1:jp.nc
        push!(pp, p_idx(ly, c)); push!(kk, lk_idx(ly, c)); push!(ww, lw_idx(ly, c))
        uN_idx(ly, c) > 0 && push!(vel, uN_idx(ly, c)); vE_idx(ly, c) > 0 && push!(vel, vE_idx(ly, c))
        for q in 1:NSOLVED
            push!(ys[q], lY_idx(ly, c, q))
        end
        jp.energy && push!(tt, T_idx(ly, c))
    end
    # the species blocks stay at positions 5:4+NSOLVED (F3-1's weight_modifier); T last
    return jp.energy ? vcat([vel, pp, kk, ww], ys, [tt]) : vcat([vel, pp, kk, ww], ys)
end

"The unknown's name, Y_i instead of lY_i with SPECIES_VAR = :y."
_uname(jp::JetProblem, f::Symbol) = (jp.yvar && startswith(String(f), "lY_")) ? Symbol(String(f)[2:end]) : f
function row_group(jp::JetProblem, k::Int)
    _, _, f = decode(jp.ly, k)
    return f === :p ? :continuity : _uname(jp, f)
end
decode_str(jp::JetProblem, k::Int) = (d = decode(jp.ly, k); d[3] === :p ? "cont(i=$(d[1]),j=$(d[2]))" : "$(_uname(jp, d[3]))(i=$(d[1]),j=$(d[2]))")
cache_id(jp::JetProblem) = (2, jp.mesh_id)
is_log_unknown(jp::JetProblem, k::Int) = (f = decode(jp.ly, k)[3]; !(f in (:p, :u, :v, :T)) && !(jp.yvar && startswith(String(f), "lY_")))
jacobian_fn(jp::JetProblem) = (jp.jac === nothing && (jp.jac = SparseADJacobian(jp)); jp.jac)

"""
The a priori row order for static pivoting (src/linsolve.jl, :pardiso; O-24): each cell's continuity row, whose diagonal is
zero (∂/∂p = 0 in the low-Mach form), swapped with the momentum row of its own north-face u (else its east-face v), so that
the pressure-gradient and mass-flux entries sit on the diagonal. Every cell has one of the two on M0 and M0×2.
"""
function static_pivot_rows(jp::JetProblem)
    ly = jp.ly; rp = collect(1:ly.N)
    for c in 1:ly.ncell
        kp = p_idx(ly, c); kq = uN_idx(ly, c) > 0 ? uN_idx(ly, c) : vE_idx(ly, c)
        kq > 0 && ((rp[kp], rp[kq]) = (kq, kp))
    end
    return rp
end

"""
    jet_initial_reacting(jp, jp2, u2) -> u

The Stage-3 initial state (§7.3): the converged Stage-2 state (u, v, p, ℓ_k, ℓ_ω) of `jp2` (same mesh), with
Y_i = max(Y_i^BS(Z), Y_trace) (N₂ the balance) from the Stage-2 mixture fraction Z clamped to [0, 1] (Bilger from the Stage-2
element fractions), in the unknowns of `jp` (ℓ = ln Y).
"""
function jet_initial_reacting(jp::JetProblem, jp2::JetProblem, u2::Vector{Float64})
    jp.ly.N == jp2.ly.N && jp.mesh_id == jp2.mesh_id || error("the Stage-2 state is on another mesh or layout")
    ly = jp.ly; P = jp.P
    cf2 = cell_fields(jp2, u2)
    bs = BurkeSchumann(jp.ch, jp.th, jp.Yin[:, first(jp.m.range[:jet])], jp.Yamb, jp.T0)
    u = copy(u2)
    for c in 1:jp.nc
        Z = cf2.Z[c] < 0 ? 0.0 : (cf2.Z[c] > 1 ? 1.0 : cf2.Z[c])       # an initial-state construction, not a residual
        Y = bs_Y(bs, Z)
        Ys = [max(Y[q], P.Y_trace) for q in 1:NSOLVED]
        for q in 1:NSOLVED
            u[lY_idx(ly, c, q)] = yunk(jp, Ys[q])
        end
    end
    return u
end

"""
    jet_initial_energy(jp, jp3, u3) -> u

The Stage-4 initial state (§7.3): the converged Stage-3 state u3 of `jp3` (same mesh; every unknown copied by cell into the
layout of `jp`, which has T), with T from the adiabatic mixing enthalpy h(Z) = Z h_F(T₀) + (1 − Z) h_ox(T₀) and the Stage-3
mass fractions, T solved from h(T, Y) = h(Z) (§4.6; rows Th_T0, Th_maxit, Th_tol); Z is Bilger's from the Stage-3 state,
clamped to [0, 1] (an initial-state construction, not a residual).
"""
function jet_initial_energy(jp::JetProblem, jp3::JetProblem, u3::Vector{Float64})
    jp.energy && !jp3.energy && jp.mesh_id == jp3.mesh_id || error("jet_initial_energy: needs an ENERGY = :solve problem and a Stage-3 state on the same mesh")
    ly, l3 = jp.ly, jp3.ly; P = jp.P
    cf3 = cell_fields(jp3, u3)
    hF = h_mix(jp.th, jp.Yin[:, first(jp.m.range[:jet])], jp.T0); hO = h_mix(jp.th, jp.Yamb, jp.T0)
    u = zeros(ly.N)
    for c in 1:jp.nc
        u[p_idx(ly, c)] = u3[p_idx(l3, c)]
        uN_idx(ly, c) > 0 && (u[uN_idx(ly, c)] = u3[uN_idx(l3, c)])
        vE_idx(ly, c) > 0 && (u[vE_idx(ly, c)] = u3[vE_idx(l3, c)])
        u[lk_idx(ly, c)] = u3[lk_idx(l3, c)]; u[lw_idx(ly, c)] = u3[lw_idx(l3, c)]
        for q in 1:NSOLVED
            u[lY_idx(ly, c, q)] = u3[lY_idx(l3, c, q)]
        end
        Z = cf3.Z[c] < 0 ? 0.0 : (cf3.Z[c] > 1 ? 1.0 : cf3.Z[c])
        T, _ = T_from_h(jp.th, cf3.Y[:, c], Z * hF + (1 - Z) * hO; T0 = P.Th_T0, maxit = Int(P.Th_maxit), tol = P.Th_tol)
        u[T_idx(ly, c)] = T
    end
    return u
end

"""
The Stage-2 initial state (guide §7.3): a non-spreading column (the inlet profile for r < R at every z, the coflow outside,
u = 0 above the lip with the coflow's k, ω and composition), v = 0, p = 0.
"""
function jet_initial(jp::JetProblem)
    ly = jp.ly; u = zeros(ly.N); P = jp.P
    ij = jp.m.range[:jet]
    for c in 1:jp.nc
        i, j = ly.cell_i[c], ly.cell_j[c]
        if i in ij
            uu = jp.uval[i, 1]; k = jp.kin[i]; w = jp.win[i]; Y = view(jp.Yin, :, i)
        elseif jp.rc[i] > jp.m.R + jp.m.tw
            uu = jp.uval[i, 1]; k = jp.kin[i]; w = jp.win[i]; Y = view(jp.Yin, :, i)
        else                                                    # above the lip
            uu = 0.0; k = jp.kamb; w = jp.wamb; Y = jp.Yamb
        end
        u[p_idx(ly, c)] = 0.0
        uN_idx(ly, c) > 0 && (u[uN_idx(ly, c)] = uu)
        vE_idx(ly, c) > 0 && (u[vE_idx(ly, c)] = 0.0)
        u[lk_idx(ly, c)] = log(k); u[lw_idx(ly, c)] = log(w)
        for q in 1:NSOLVED
            u[lY_idx(ly, c, q)] = yunk(jp, Y[q])
        end
        jp.energy && (u[T_idx(ly, c)] = jp.T0)              # T₀ everywhere (also the start of the pattern probe)
    end
    return u
end

"""
The species fluxes through the inlet and outlet faces of state u (convective + diffusive, kg s⁻¹ rad⁻¹, outward positive),
computed apart from the residual's assembly: the right-hand side of identity (d) of §9.8.
"""
function boundary_species_flux(jp::JetProblem, u::Vector{Float64})
    st = cell_states(jp, u); nr, nz = jp.nr, jp.nz
    out = zeros(NSPECIES)
    for i in 1:nr
        k = jp.zk[i, 1]
        if k == FK_FUEL || k == FK_COFLOW
            c = jp.cid[i, 1]; A = jp.rc[i] * jp.dr[i]; db = jp.dz[1] / 2; mf = jp.rhoin[i] * jp.uval[i, 1] * A
            Yb = jp.Yin[:, i]; Mb = 1 / sum(Yb ./ collect(jp.Mi))
            js = [-st.rho[c] * st.Dm[q, c] * (jp.Mi[q] / st.M[c]) * (st.X[q, c] - Yb[q] * Mb / jp.Mi[q]) / db -
                  st.rho[c] * st.DT[q, c] * (st.Y[q, c] - Yb[q]) / db for q in 1:NSPECIES]
            for q in 1:NSPECIES
                out[q] -= mf * Yb[q] + (js[q] - Yb[q] * sum(js)) * A          # inflow through the bottom face
            end
        end
        c = jp.cid[i, nz]; A = jp.rc[i] * jp.dr[i]; uh = u[jp.uidx[i, nz+1]]
        s = smooth_sign(st.rho[c] * uh * A, jp.eps_up * jp.rho_cf * jp.U_cf * A)
        mf = upwind_blend(s, st.rho[c], jp.rhoamb) * uh * A
        dlt_up = jp.eps_up * jp.rho_cf * jp.U_cf * A
        if get(jp.sw, :OUTLET_SCALAR, :blend) === :split
            fq = [split_flux(mf, dlt_up, st.Y[q, c], jp.Yamb[q]) for q in 1:NSOLVED]
            out .+= vcat(fq, mf - sum(fq))
        else
            sm = smooth_sign(mf, dlt_up)
            Yf = [upwind_blend(sm, st.Y[q, c], jp.Yamb[q]) for q in 1:NSOLVED]
            push!(Yf, 1 - sum(Yf))
            out .+= mf .* Yf
        end
    end
    return out
end

"""
    identity_residuals(jp, u, which) -> worst relative defect

(b) every species row equals Y*_i × the continuity row of its cell; (d) Σ_cells Σ_i a_ei W_e/M_i × species row i (N₂ row =
continuity − Σ species rows) equals the element flux through the inlet and outlet; (a) continuity and momentum rows vanish.
Defects relative to the gross magnitude of the rows' terms (§11.7).
"""
function identity_residuals(jp::JetProblem, u::Vector{Float64}, which::Symbol; Ystar = nothing)
    ly = jp.ly; n = ly.N
    F = zeros(n); G = zeros(n)
    residual!(jp, F, u; gross = G, pseudo = false)
    if which === :a
        worst = 0.0
        for c in 1:jp.nc
            for k in (p_idx(ly, c), uN_idx(ly, c), vE_idx(ly, c))
                k > 0 || continue
                worst = max(worst, abs(F[k]) / max(G[k], floatmin()))
            end
        end
        return worst
    elseif which === :b
        worst = 0.0
        for c in 1:jp.nc, q in 1:NSOLVED
            k = lY_idx(ly, c, q); kc = p_idx(ly, c)
            d = F[k] - Ystar[q] * F[kc]
            worst = max(worst, abs(d) / max(G[k] + Ystar[q] * G[kc], floatmin()))
        end
        return worst
    elseif which === :c
        # (c) uniform temperature (§9.8): each energy row = Σ_{k≤5} (h_k(T₀) − h_N2(T₀)) × species row k + h_N2(T₀) × continuity row
        jp.energy || error("identity (c) needs ENERGY = :solve")
        hk = [hth(jp, q, jp.T0) for q in 1:NSPECIES]
        worst = 0.0
        for c in 1:jp.nc
            kt = T_idx(ly, c); kc = p_idx(ly, c)
            rhs = hk[NSPECIES] * F[kc]; sc = G[kt] + abs(hk[NSPECIES]) * G[kc]
            for q in 1:NSOLVED
                rhs += (hk[q] - hk[NSPECIES]) * F[lY_idx(ly, c, q)]; sc += abs(hk[q] - hk[NSPECIES]) * G[lY_idx(ly, c, q)]
            end
            worst = max(worst, abs(F[kt] - rhs) / max(sc, floatmin()))
        end
        return worst
    elseif which === :d
        ch = jp.ch
        sumrows = zeros(NSPECIES); grossrows = zeros(NSPECIES)
        for c in 1:jp.nc
            n2 = F[p_idx(ly, c)]; g2 = G[p_idx(ly, c)]
            for q in 1:NSOLVED
                sumrows[q] += F[lY_idx(ly, c, q)]; grossrows[q] += G[lY_idx(ly, c, q)]
                n2 -= F[lY_idx(ly, c, q)]; g2 += G[lY_idx(ly, c, q)]
            end
            sumrows[6] += n2; grossrows[6] += g2
        end
        bnd = boundary_species_flux(jp, u)
        worst = 0.0
        for e in 1:NELEMENTS
            lhs = sum(ch.a[e, q] * ch.W[e] / ch.M[q] * sumrows[q] for q in 1:NSPECIES)
            rhs = sum(ch.a[e, q] * ch.W[e] / ch.M[q] * bnd[q] for q in 1:NSPECIES)
            sc = sum(ch.a[e, q] * ch.W[e] / ch.M[q] * (grossrows[q] + abs(bnd[q])) for q in 1:NSPECIES)
            worst = max(worst, abs(lhs - rhs) / max(sc, floatmin()))
        end
        return worst
    end
    error("identity $which")
end
