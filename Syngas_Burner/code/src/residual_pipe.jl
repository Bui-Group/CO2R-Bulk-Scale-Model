# Stage 1: fully developed turbulent pipe flow in 1D (guide §2.2, §14.3). Unknowns per radial cell i = 1…N (axis to wall):
# u_i, ℓ_k,i = ln k_i, ℓ_ω,i = ln ω_i; one global G = −dp/dz. Integrated over cell i, per radian and per unit length.
# Every operator is the radial part of the 2D code (the same face and gradient rules of §9.3); the wall uses the wall
# functions of §6.3 (WALL_TREATMENT = :wallfunction, the model).

"Radial diffusive flux of axial momentum through a face (outward): q = −μ_e,f r_f (u_R − u_L)/δ, μ_e,f the arithmetic mean."
radial_shear_flux(mueL, mueR, rf, uL, uR, dlt) = -0.5 * (mueL + mueR) * rf * (uR - uL) / dlt

"""
The same flux with the distance-weighted harmonic face viscosity: a Stage-1 DIAGNOSTIC only (finding F1-4), not the model's
rule (the guide's momentum face viscosity is the arithmetic corner mean, §9.3, §14.3).
"""
radial_shear_flux_harmonic(mueL, mueR, rf, uL, uR, dL, dR) = -harmonic_face(mueL, mueR, dL, dR) * rf * (uR - uL) / (dL + dR)

"Cell gradient along r: the mean of the two face gradients (guide §9.3); boundary face gradients passed in."
cell_gradient(gW, gE) = 0.5 * (gW + gE)

mutable struct PipeProblem <: AbstractProblem
    mesh::String
    N::Int
    rf::Vector{Float64}; rc::Vector{Float64}; dr::Vector{Float64}; dlt::Vector{Float64}   # faces, centres, widths, δ_{i+½}
    R::Float64
    rho::Float64            # fuel density at T₀ (uniform)
    mu::Float64             # molecular viscosity (MU_MODEL)
    mdot::Float64           # ṁ_jet/(2π), kg s⁻¹ rad⁻¹
    Ub::Float64
    ko::KOmega
    wf_form::Symbol
    f_beta_sw::Symbol
    f_beta_star_sw::Symbol
    lay::Layout1D
    ptc_active::Bool
    uold::Vector{Float64}
    dtau::Vector{Float64}   # per cell, frozen per pseudo-step
    mesh_id::UInt64
    P::Params
    shear_mean::Symbol      # :arithmetic (the guide's rule) or :harmonic (the SHEAR_FACE_MEAN sensitivity, F1-4)
    wall::Symbol            # WALL_TREATMENT: :wallfunction (the model) or :integrate (the 1D wall-resolved check)
end

"""
    PipeProblem(P, m::Mesh, sw; rho, mu, shear_mean = :arithmetic)

The jet block of a 2D mesh (cells r ∈ [0, R], the same faces), so the inlet profile lives on the 2D mesh's own cells (§6.2).
"""
function PipeProblem(P::Params, m::Mesh, sw::NamedTuple; rho::Float64, mu::Float64, shear_mean::Symbol = sw.SHEAR_FACE_MEAN)
    ij = m.range[:jet]
    N = length(ij)
    rf = m.rf[1:N+1]; rf[end] == m.R || error("jet block does not end at R")
    return PipeProblem(P, rf, sw; rho = rho, mu = mu, shear_mean = shear_mean, id = m.id, mesh_id = mesh_id64(m.sha256))
end

"""
    PipeProblem(P, rf::Vector, sw; rho, mu, shear_mean, id, mesh_id)

A pipe on the radial faces rf (0 … R): the wall-resolved lines of the `:integrate` check (§14.3 task 5) are built this way.
"""
function PipeProblem(P::Params, rf::Vector{Float64}, sw::NamedTuple; rho::Float64, mu::Float64, shear_mean::Symbol = sw.SHEAR_FACE_MEAN,
                     id::AbstractString = "line", mesh_id::UInt64 = UInt64(0))
    shear_mean in (:arithmetic, :harmonic) || error("shear_mean = $shear_mean")
    sw.WALL_TREATMENT in (:wallfunction, :integrate) || error("WALL_TREATMENT = $(sw.WALL_TREATMENT)")
    N = length(rf) - 1; R = rf[end]
    rc = (rf[1:end-1] .+ rf[2:end]) ./ 2; dr = diff(rf); dlt = diff(rc)
    mdot = rho * P.U_jet * R^2 / 2
    mid = mesh_id
    if mid == 0
        ctx = SHA.SHA256_CTX(); SHA.update!(ctx, reinterpret(UInt8, rf)); mid = mesh_id64(bytes2hex(SHA.digest!(ctx)))
    end
    return PipeProblem(String(id), N, collect(rf), rc, dr, dlt, R, rho, mu, mdot, P.U_jet, KOmega(P, sw), sw.WF_FORM, sw.F_BETA,
                       sw.F_BETA_STAR, Layout1D(N), false, zeros(3N + 1), ones(N), mid, P, shear_mean, sw.WALL_TREATMENT)
end

"""
Integration to the wall (WALL_TREATMENT = :integrate, guide §6.3 table): the wall value of ω, C_w · 6ν_P/(β₀ d_w²) with
C_w = OMEGA_WALL_FACTOR (row omega_wall_factor; Menter 1994, S6, NOT yet opened), ν_P = μ/ρ_P.
"""
omega_wall_integrate(ko::KOmega, Cw, mu, rho, dw) = Cw * 6 * (mu / rho) / (ko.beta0 * dw^2)

nunknowns(pb::PipeProblem) = 3pb.N + 1

"Physical fields of a state (the clamp only guards exp, guide §9.2)."
function pipe_fields(pb::PipeProblem, u::AbstractVector)
    l = pb.lay
    U = [u[u1_idx(l, i)] for i in 1:pb.N]
    k = [exp(clamp(u[lk1_idx(l, i)], -50.0, 50.0)) for i in 1:pb.N]
    w = [exp(clamp(u[lw1_idx(l, i)], -50.0, 50.0)) for i in 1:pb.N]
    return U, k, w, u[G1_idx(l)]
end

"""
    residual!(pb::PipeProblem, F, u; gross = nothing, pseudo = pb.ptc_active)

The integrated residual of §14.3 (rows: net outflow − source; units N m⁻¹ rad⁻¹, W m⁻¹ rad⁻¹, kg s⁻² m⁻¹ rad⁻¹, kg s⁻¹ rad⁻¹).
"""
function residual!(pb::PipeProblem, F::AbstractVector, u::AbstractVector; gross = nothing, pseudo::Bool = pb.ptc_active)
    ElT = eltype(u)
    fill!(F, zero(ElT))
    l = pb.lay; N = pb.N; ko = pb.ko; rho = pb.rho; mu = pb.mu
    rf, rc, dr, dlt = pb.rf, pb.rc, pb.dr, pb.dlt
    add!(i, x) = (F[i] += x; gross === nothing || (gross[i] += abs(ForwardDiff.value(x))); nothing)
    U, k, w, G = pipe_fields(pb, u)
    kw06 = ko.model === :wilcox2006
    # 2006 (S20 Eq. (6)): μ_T = ρk/ω̃ with 2S̄:S̄ = (∂u/∂r)² as the cell mean of its faces' squares (the wall face left out, as
    # in 2D); the k and ω diffusion keep ρk/ω (Eqs. (8)–(9))
    muTd = [rho * k[i] / w[i] for i in 1:N]
    muT = kw06 ? [rho * k[i] / omega_limited(ko, w[i], ((i == 1 ? zero(ElT) : ((U[i] - U[i-1]) / dlt[i-1])^2) +
                                                         (i == N ? zero(ElT) : ((U[i+1] - U[i]) / dlt[i])^2)) / 2) for i in 1:N] : muTd
    mue = [mu + muT[i] for i in 1:N]
    yP = dr[N] / 2
    integ = pb.wall === :integrate
    wf = wall_function(ko, pb.wf_form, rho, k[N], U[N], yP, mu)
    omw = integ ? omega_wall_integrate(ko, pb.P.omega_wall_factor, mu, rho, yP) : zero(ElT)
    # momentum: interior faces, wall face (τ_w; with :integrate the molecular shear μ u_P/d_w), the driving pressure gradient
    for f in 1:N-1
        q = pb.shear_mean === :arithmetic ? radial_shear_flux(mue[f], mue[f+1], rf[f+1], U[f], U[f+1], dlt[f]) :
            radial_shear_flux_harmonic(mue[f], mue[f+1], rf[f+1], U[f], U[f+1], rf[f+1] - rc[f], rc[f+1] - rf[f+1])
        add!(u1_idx(l, f), q); add!(u1_idx(l, f + 1), -q)
    end
    add!(u1_idx(l, N), (integ ? mu * U[N] / yP : wf.tau_w) * pb.R)
    for i in 1:N
        add!(u1_idx(l, i), -G * rc[i] * dr[i])
    end
    # face gradients of u (axis face 0), cell production; the wall cell's shear production is P_wf
    dudr = [(U[f+1] - U[f]) / dlt[f] for f in 1:N-1]
    Pk = Vector{ElT}(undef, N)
    for i in 1:N-1
        gW = i == 1 ? zero(ElT) : dudr[i-1]
        Pk[i] = muT[i] * (gW^2 + dudr[i]^2) / 2
    end
    Pk[N] = integ ? muT[N] * ((N > 1 ? dudr[N-1] : zero(ElT))^2 + (U[N] / yP)^2) / 2 :   # :integrate: wall gradient (0 − u_P)/d_w
            wall_production(ko, pb.wf_form, wf, muT[N], mu, rho, yP)
    # cell gradients of k and ω (axis: zero; wall: zero for k, (ω_wf − ω_P)/d_w for ω)
    dkf = [(k[f+1] - k[f]) / dlt[f] for f in 1:N-1]
    dwf = [(w[f+1] - w[f]) / dlt[f] for f in 1:N-1]
    for i in 1:N
        gkW = i == 1 ? zero(ElT) : dkf[i-1]; gkE = i == N ? (integ ? (0 - k[N]) / yP : zero(ElT)) : dkf[i]
        gwW = i == 1 ? zero(ElT) : dwf[i-1]; gwE = i == N ? ((integ ? omw : wf.omega_wf) - w[N]) / yP : dwf[i]
        dkw = cell_gradient(gkW, gkE) * cell_gradient(gwW, gwE)
        chik = dkw / w[i]^3
        bstar = kw06 ? one(ElT) * ko.beta0s : ko.beta0s * f_beta_star(ko, chik, pb.f_beta_star_sw)
        beta = ko.beta0 * f_beta(ko, zero(ElT), pb.f_beta_sw)          # χ_ω = 0 in fully developed pipe flow (v = 0, ∂/∂z = 0)
        V = rc[i] * dr[i]
        kw06 && add!(lw1_idx(l, i), -V * cross_diffusion(ko, rho, w[i], dkw))
        add!(lk1_idx(l, i), -V * Pk[i]); add!(lk1_idx(l, i), V * bstar * rho * k[i] * w[i])
        add!(lw1_idx(l, i), -V * ko.alpha * w[i] * Pk[i] / k[i]); add!(lw1_idx(l, i), V * beta * rho * w[i]^2)
    end
    # k and ω diffusive fluxes (harmonic face coefficients); the wall: no k flux, the ω penalty toward ω_wf
    for f in 1:N-1
        dL = rf[f+1] - rc[f]; dR = rc[f+1] - rf[f+1]
        Gk = harmonic_face(mu + ko.sigmas * muTd[f], mu + ko.sigmas * muTd[f+1], dL, dR)
        Gw = harmonic_face(mu + ko.sigma * muTd[f], mu + ko.sigma * muTd[f+1], dL, dR)
        Qk = -Gk * rf[f+1] * (k[f+1] - k[f]) / dlt[f]
        Qw = -Gw * rf[f+1] * (w[f+1] - w[f]) / dlt[f]
        add!(lk1_idx(l, f), Qk); add!(lk1_idx(l, f + 1), -Qk)
        add!(lw1_idx(l, f), Qw); add!(lw1_idx(l, f + 1), -Qw)
    end
    if integ                       # ghost faces: k = 0 and ω = ω_w at the wall, molecular μ (μ_T = 0 there)
        add!(lk1_idx(l, N), mu * k[N] / yP * pb.R)
        add!(lw1_idx(l, N), -mu * (omw - w[N]) / yP * pb.R)
    else
        add!(lw1_idx(l, N), -ko.gamma_pen * mu * (wf.omega_wf - w[N]) / yP * pb.R)
    end
    # the constraint on G: the bulk flow
    for i in 1:N
        add!(G1_idx(l), rho * U[i] * rc[i] * dr[i])
    end
    add!(G1_idx(l), -pb.mdot)
    # pseudo-time terms in the physical conserved quantities (none on the G row)
    if pseudo
        Uo, ko_, wo, _ = pipe_fields(pb, pb.uold)
        for i in 1:N
            c = rho * rc[i] * dr[i] / pb.dtau[i]
            add!(u1_idx(l, i), c * (U[i] - Uo[i]))
            add!(lk1_idx(l, i), c * (k[i] - ko_[i]))
            add!(lw1_idx(l, i), c * (w[i] - wo[i]))
        end
    end
    return F
end

"Freeze the local pseudo-time steps from uold at this CFL (guide §12.2): Δτ_i = CFL ρ V_i/Σ_f Γ_f A_f/δ_f."
function ptc_on!(pb::PipeProblem, uold::Vector{Float64}, cfl::Float64; fac = nothing)
    copyto!(pb.uold, uold)
    U, k, w, _ = pipe_fields(pb, uold)
    N = pb.N
    mue = [pb.mu + pb.rho * k[i] / w[i] for i in 1:N]
    for i in 1:N
        den = 0.0
        i > 1 && (den += 0.5 * (mue[i-1] + mue[i]) * pb.rf[i] / pb.dlt[i-1])
        den += i < N ? 0.5 * (mue[i] + mue[i+1]) * pb.rf[i+1] / pb.dlt[i] : mue[N] * pb.R / (pb.dr[N] / 2)
        pb.dtau[i] = cfl * pb.rho * pb.rc[i] * pb.dr[i] / den
    end
    pb.ptc_active = true
    return pb
end
ptc_off!(pb::PipeProblem) = (pb.ptc_active = false; pb)

function jacobian_fn(pb::PipeProblem)
    f! = (F, u) -> residual!(pb, F, u)
    return DenseADJacobian(f!, nunknowns(pb))
end

"The uniform step guard of §9.10 for the Stage-1 layout: |Δℓ_k|, |Δℓ_ω| ≤ 2, |Δu| ≤ 15 m/s, none on G."
function step_guard(pb::PipeProblem, du::Vector{Float64}, u::Vector{Float64})
    P = pb.P; l = pb.lay
    s = 1.0; idx = 0
    for i in 1:pb.N
        for (k, lim) in ((u1_idx(l, i), P.guard_du), (lk1_idx(l, i), P.guard_dlnk), (lw1_idx(l, i), P.guard_dlnk))
            si = lim / max(abs(du[k]), eps())
            si < s && (s = si; idx = k)
        end
    end
    return s, idx
end

weight_blocks(pb::PipeProblem) = [[u1_idx(pb.lay, i) for i in 1:pb.N], [lk1_idx(pb.lay, i) for i in 1:pb.N],
                                  [lw1_idx(pb.lay, i) for i in 1:pb.N], [G1_idx(pb.lay)]]

function row_group(pb::PipeProblem, k::Int)
    k == G1_idx(pb.lay) && return :G
    return (:u, :k, :w)[mod1(k, 3)]
end
decode_str(pb::PipeProblem, k::Int) = k == G1_idx(pb.lay) ? "G" : "$(row_group(pb, k))[$((k - 1) ÷ 3 + 1)]"
cache_id(pb::PipeProblem) = (1, pb.mesh_id)
is_log_unknown(pb::PipeProblem, k::Int) = k != G1_idx(pb.lay) && mod1(k, 3) != 1

"""
Initial state of guide §7.3: u_i = c (1 − r_i/R)^{1/n} with c fixed by the discrete bulk flow, k = 1.5 (I U_b)² and
ω = k^{1/2}/(β₀*^{1/4} l R) in every cell, G from the Blasius f (rows stage1_init_I, stage1_init_l, init_powerlaw_n,
init_blasius_a, init_blasius_b).
"""
function pipe_initial(pb::PipeProblem)
    P = pb.P; l = pb.lay; N = pb.N
    shape = [(1 - pb.rc[i] / pb.R)^(1 / P.init_powerlaw_n) for i in 1:N]
    c = pb.mdot / (pb.rho * sum(shape[i] * pb.rc[i] * pb.dr[i] for i in 1:N))
    k0 = 1.5 * (P.stage1_init_I * pb.Ub)^2
    w0 = sqrt(k0) / (pb.ko.beta0s^(1 / 4) * P.stage1_init_l * pb.R)
    Re = pb.rho * pb.Ub * 2pb.R / pb.mu
    f = P.init_blasius_a * Re^(-P.init_blasius_b)
    u = zeros(nunknowns(pb))
    for i in 1:N
        u[u1_idx(l, i)] = c * shape[i]; u[lk1_idx(l, i)] = log(k0); u[lw1_idx(l, i)] = log(w0)
    end
    u[G1_idx(l)] = f * pb.rho * pb.Ub^2 / (2 * 2pb.R)
    return u, (c_over_Ub = c / pb.Ub, k0 = k0, omega0 = w0, f_blasius = f, Re = Re)
end

"""
Initial state for the wall-resolved check (WALL_TREATMENT = :integrate; finding F2-2). The uniform state of §7.3 puts
k = 21.7 m² s⁻² and ω = 5.3×10⁴ s⁻¹ in cells 1–2 µm from the wall, where k must vanish like y² and ω rise to 6ν/(β₀y²); its
march crawls or fails at any CFL. This state carries the wall asymptotes, from rows already in data/: u from Reichardt's u⁺
with the Blasius u_τ (rows kappa_vk, B_log, wf_c1, wf_c2, init_blasius_*), scaled so that the discrete bulk flow is exact;
ω = √(ω₀² + ω_vis²), ω_vis = 6ν/(β₀ y²); k = k₀ (1 − e^{−y⁺/c₁})² (c₁ = Reichardt's damping length, row wf_c1); G as §7.3.
A path device only: the steady state does not depend on it.
"""
function pipe_initial_wallresolved(pb::PipeProblem)
    u, info = pipe_initial(pb)
    P = pb.P; l = pb.lay; N = pb.N; ko = pb.ko
    utau = pb.Ub * sqrt(info.f_blasius / 8); nu = pb.mu / pb.rho
    y = pb.R .- pb.rc
    shape = [reichardt(ko, y[i] * utau / nu) for i in 1:N]
    c = pb.mdot / (pb.rho * sum(shape[i] * pb.rc[i] * pb.dr[i] for i in 1:N))
    for i in 1:N
        yp = y[i] * utau / nu
        u[u1_idx(l, i)] = c * shape[i]
        u[lk1_idx(l, i)] = log(info.k0 * (1 - exp(-yp / ko.c1))^2)
        u[lw1_idx(l, i)] = log(sqrt(info.omega0^2 + (6 * nu / (ko.beta0 * y[i]^2))^2))
    end
    return u, info
end

"Linear interpolation of y at x (xs increasing); NaN outside the range (never extrapolate)."
function interp_lin(xs::AbstractVector, ys::AbstractVector, x::Real)
    (x < xs[1] || x > xs[end]) && return NaN
    j = searchsortedlast(xs, x)
    j >= length(xs) && return ys[end]
    t = (x - xs[j]) / (xs[j+1] - xs[j])
    return ys[j] + t * (ys[j+1] - ys[j])
end

"""
Diagnostics of a converged pipe state (§14.3 task 4, G1.1, G1.2, G1.5w, G1.6): f = 8τ_w/(ρU_b²), U_c/U_b (the axis cell),
u_τ = √(τ_w/ρ), max k/u_τ², u⁺ at y⁺ = 30 and 100 (linear interpolation between cell centres), the wall cell's y_P⁺, ω_P/ω_log,
ω_P/ω_vis, the momentum budget G R²/2 = R τ_w and the bulk flow, and the log-law intercept B over 30 ≤ y⁺ ≤ 0.2 R⁺.
"""
function pipe_diagnostics(pb::PipeProblem, u::Vector{Float64}; yplus_lo::Float64, yplus_hi_frac::Float64)
    U, k, w, G = pipe_fields(pb, u)
    N = pb.N; yP = pb.dr[N] / 2
    wf = wall_function(pb.ko, pb.wf_form, pb.rho, k[N], U[N], yP, pb.mu)
    tau = pb.wall === :integrate ? pb.mu * U[N] / yP : wf.tau_w
    utau = sqrt(tau / pb.rho)
    nu = pb.mu / pb.rho
    y = pb.R .- pb.rc
    yp = y .* utau ./ nu
    up = U ./ utau
    order = sortperm(yp)
    up30 = interp_lin(yp[order], up[order], 30.0)
    up100 = interp_lin(yp[order], up[order], 100.0)
    Rp = pb.R * utau / nu
    sel = [i for i in 1:N if yplus_lo <= yp[i] <= yplus_hi_frac * Rp]
    Bs = [up[i] - log(yp[i]) / pb.ko.kappa for i in sel]
    bulk = sum(pb.rho * U[i] * pb.rc[i] * pb.dr[i] for i in 1:N)
    return (tau_w = tau, utau = utau, f = 8tau / (pb.rho * pb.Ub^2), Uc_over_Ub = U[1] / pb.Ub, G = G,
            kmax_over_utau2 = maximum(k) / utau^2, uplus30 = up30, uplus100 = up100,
            yP_plus = yP * utau / nu, yP_plus_uk = wf.yplus, omega_P_over_log = w[N] / wf.omega_log,
            omega_P_over_vis = w[N] / wf.omega_vis, omega_wf = wf.omega_wf,
            momentum_budget_rel = abs(G * pb.R^2 / 2 - pb.R * tau) / (G * pb.R^2 / 2),
            bulk_rel = abs(bulk - pb.mdot) / pb.mdot, Rplus = Rp, B_cells = length(sel),
            B_min = isempty(Bs) ? NaN : minimum(Bs), B_max = isempty(Bs) ? NaN : maximum(Bs),
            B_mean = isempty(Bs) ? NaN : sum(Bs) / length(Bs), U = U, k = k, omega = w, muT_over_mu = pb.rho .* k ./ w ./ pb.mu,
            yplus = yp, uplus = up)
end

"""
    pipe_mms(N, R, mu, U; q) -> (r, u_discrete, u_exact, Linf)

Method of manufactured solutions for the laminar radial operator (§14.3 task 3): u_m = U(1 − (r/R)²)(1 + 0.3 cos(π r/R)),
μ_e,m = μ(1 + 50 (r/R)²(1 − r/R)) prescribed at the cell centres (face values by the operator's arithmetic mean), the cell
source the difference of the exact outward flux −r μ_e,m u_m′ at the cell's faces (ForwardDiff of u_m); the wall face
r = R with u_m(R) = 0 at the half-cell distance and the molecular μ (= μ_e,m(R)); the axis face has zero area.
Graded meshes are fine at the wall with ratio q (q = 1: uniform).
"""
function pipe_mms(N::Int, R::Float64, mu::Float64, U::Float64; q::Float64 = 1.0)
    rf = graded(N, R; q = q, fine = :right)
    rc = (rf[1:end-1] .+ rf[2:end]) ./ 2; dr = diff(rf); dlt = diff(rc)
    um(r) = U * (1 - (r / R)^2) * (1 + 0.3 * cos(π * r / R))
    muem(r) = mu * (1 + 50 * (r / R)^2 * (1 - r / R))
    Qex(r) = -r * muem(r) * ForwardDiff.derivative(um, r)
    mue = muem.(rc)
    A = zeros(N, N); b = zeros(N)
    for f in 1:N-1          # q = −½(μL+μR) r_f (u_R − u_L)/δ is linear in u: assemble its coefficients
        c = 0.5 * (mue[f] + mue[f+1]) * rf[f+1] / dlt[f]
        A[f, f] += c; A[f, f+1] -= c; A[f+1, f+1] += c; A[f+1, f] -= c
    end
    A[N, N] += mu * R / (dr[N] / 2)        # wall: q_w = −μ R (0 − u_N)/d_w
    for i in 1:N
        b[i] = Qex(rf[i+1]) - Qex(rf[i])
    end
    ud = A \ b
    ue = um.(rc)
    return rc, ud, ue, maximum(abs.(ud .- ue))
end
