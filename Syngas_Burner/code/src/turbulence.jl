# Wilcox (1998) k-ω closures and the wall functions (guide §4.3, §6.3). Constants from data/parameters.csv: the five k-ω
# constants read from the reference's settings (rows kw_*, primary source S1 NOT yet opened), f_β and f_β* coefficients
# (rows kw_fb_*, kw_fbs_*: the guide writer's recollection, S1 NOT yet opened), κ and B (reference settings), Reichardt's
# damping lengths (rows wf_c1, wf_c2: S34 opened 2026-11-01, Eq. (18) p. 213; c2 = 3.0 rounds the paper's 1/0.33, finding F4-1),
# the penalty and smoothing settings (guide choices).
# Every function is generic in its arguments (AD through all of them), and is shared by the 1D (Stage 1) and 2D residuals.

struct KOmega
    alpha::Float64          # 13/25
    beta0::Float64          # 9/125
    beta0s::Float64         # 9/100
    sigma::Float64          # σ (ω diffusion)
    sigmas::Float64         # σ* (k diffusion)
    fb_a::Float64; fb_b::Float64        # f_β = (1 + a χ)/(1 + b χ)
    fbs_a::Float64; fbs_b::Float64      # f_β* = (1 + a χ²)/(1 + b χ²) for χ > 0
    fbeta_eps::Float64      # smooth |χ_ω|
    kappa::Float64
    B::Float64
    CR::Float64             # Reichardt's constant C_R = B − ln(κ)/κ (computed; row wf_CR is the check)
    c1::Float64; c2::Float64            # Reichardt's damping lengths (y+ units)
    gamma_pen::Float64      # ω wall penalty in units of μ
    wf_abs_eps::Float64     # smooth |τ_w| of WF_FORM = :log
    U_cf::Float64           # velocity scale of that smoothing
    # TURB_MODEL (2026-11-29): :wilcox1998 (the reference's, the default) or :wilcox2006 (S20, Eqs. (4)–(13)); with :wilcox2006
    # beta0, sigmas, fb_a, fb_b above hold the 2006 values (0.0708, 3/5, 85, 100), f_β* is not used, χ_ω is taken on Ŝ, the ω
    # equation gains σ_d (ρ/ω) ∇k·∇ω and μ_T = ρk/ω̃ with the stress limiter; α, β*, σ are the same in both (S20 Eq. (10))
    model::Symbol
    sigmad0::Float64        # σ_do (2006: 1/8; 1998: 0, unused)
    clim::Float64           # C_lim (2006: 7/8; 1998: 0, unused)
end

function KOmega(P::Params, model::Symbol = :wilcox1998)
    CR = P.B_log - log(P.kappa_vk) / P.kappa_vk
    if model === :wilcox1998
        return KOmega(P.kw_alpha, P.kw_beta0, P.kw_beta0s, P.kw_sigma, P.kw_sigmas, P.kw_fb_a, P.kw_fb_b, P.kw_fbs_a, P.kw_fbs_b,
                      P.fbeta_eps, P.kappa_vk, P.B_log, CR, P.wf_c1, P.wf_c2, P.gamma_pen, P.wf_abs_eps, P.U_cf, model, 0.0, 0.0)
    elseif model === :wilcox2006
        return KOmega(P.kw_alpha, P.kw06_beta0, P.kw_beta0s, P.kw_sigma, P.kw06_sigmas, P.kw06_fb_a, P.kw06_fb_b, P.kw_fbs_a,
                      P.kw_fbs_b, P.fbeta_eps, P.kappa_vk, P.B_log, CR, P.wf_c1, P.wf_c2, P.gamma_pen, P.wf_abs_eps, P.U_cf, model,
                      P.kw06_sigmad0, P.kw06_clim)
    end
    error("TURB_MODEL = $model")
end
KOmega(P::Params, sw) = KOmega(P, get(sw, :TURB_MODEL, :wilcox1998))

"The 2006 model's ω̃ = max(ω, C_lim √(2S̄:S̄/β*)) (S20 Eq. (6)); `s2` = 2S̄:S̄ ≥ 0. With `probe` (the Jacobian pattern probe) the sum
ω + C_lim √(…) so that both dependencies appear (§9.5, as f_β*'s probe branch)."
function omega_limited(ko::KOmega, w, s2, probe::Bool = false)
    lim = ko.clim * sqrt((s2 + 1e-30) / ko.beta0s)
    return probe ? w + lim : max(w, lim)
end

"The 2006 model's cross-diffusion source σ_d (ρ/ω) ∇k·∇ω, σ_d = σ_do where ∇k·∇ω > 0, else 0 (S20 Eqs. (9), (11)); `dkw` = ∇k·∇ω.
With `probe` the σ_do branch (its dependencies are those of ∇k·∇ω)."
cross_diffusion(ko::KOmega, rho, w, dkw, probe::Bool = false) =
    (probe || ForwardDiff.value(dkw) > 0) ? ko.sigmad0 * rho * dkw / w : zero(dkw)

"Smooth absolute value |x|_ε = √(x² + ε²) − ε (guide §4.3)."
abs_eps(x, eps) = sqrt(x^2 + eps^2) - eps

"Vortex-stretching function f_β(χ_ω) = (1 + 70|χ|_ε)/(1 + 80|χ|_ε) (F_BETA = :on), or 1 (:off)."
function f_beta(ko::KOmega, chi_w, onoff::Symbol)
    onoff === :off && return one(chi_w)
    c = abs_eps(chi_w, ko.fbeta_eps)
    return (1 + ko.fb_a * c) / (1 + ko.fb_b * c)
end

"Cross-diffusion function f_β*(χ_k): 1 for χ_k ≤ 0, (1 + 680χ²)/(1 + 400χ²) for χ_k > 0 (C¹ at 0; F_BETA_STAR = :off → 1)."
function f_beta_star(ko::KOmega, chi_k, onoff::Symbol)
    (onoff === :off || ForwardDiff.value(chi_k) <= 0) && return one(chi_k)
    return (1 + ko.fbs_a * chi_k^2) / (1 + ko.fbs_b * chi_k^2)
end

"Reichardt's smooth law u⁺(y⁺) = (1/κ) ln(1 + κ y⁺) + C_R [1 − e^{−y⁺/c1} − (y⁺/c1) e^{−y⁺/c2}] (guide §6.3; S34 Eq. (18), p. 213)."
reichardt(ko::KOmega, yp) = log(1 + ko.kappa * yp) / ko.kappa +
                            ko.CR * (1 - exp(-yp / ko.c1) - (yp / ko.c1) * exp(-yp / ko.c2))

"""
    wall_function(ko, form, rho, k, upar, yP, mu) -> NamedTuple

The wall-function quantities of one wall face (guide §6.3), as explicit smooth functions of the wall cell's state:
u_k = (β₀*)^{1/4} k^{1/2}, y⁺ = ρ u_k y_P/μ, u⁺ (Reichardt), τ_w = ρ u_k u_∥/u⁺ (signed, opposes u_∥), ω_log, ω_vis and the
target ω_wf (:blended √(ω_vis² + ω_log²); :log ω_log).
"""
function wall_function(ko::KOmega, form::Symbol, rho, k, upar, yP, mu)
    uk = ko.beta0s^(1 / 4) * sqrt(k)
    yp = rho * uk * yP / mu
    up = reichardt(ko, yp)
    tau = rho * uk * upar / up
    om_log = uk / (sqrt(ko.beta0s) * ko.kappa * yP)
    om_vis = 6 * (mu / rho) / (ko.beta0 * yP^2)
    om_wf = form === :blended ? sqrt(om_vis^2 + om_log^2) : form === :log ? om_log : error("WF_FORM = $form")
    return (uk = uk, yplus = yp, uplus = up, tau_w = tau, omega_log = om_log, omega_vis = om_vis, omega_wf = om_wf)
end

"""
Wall-cell shear production P_wf (guide §6.3), replacing μ_T γ² in the wall cell: :blended μ_T,P (τ_w/μ_e,P)²;
:log |τ_w|_ε u_k/(κ y_P) with |τ_w|_ε = √(τ_w² + τ_ε²) − τ_ε, τ_ε = ρ u_k ε_wf U_cf/u⁺.
"""
function wall_production(ko::KOmega, form::Symbol, wf, muT, mu, rho, yP)
    if form === :blended
        return muT * (wf.tau_w / (mu + muT))^2
    elseif form === :log
        teps = rho * wf.uk * ko.wf_abs_eps * ko.U_cf / wf.uplus
        return abs_eps(wf.tau_w, teps) * wf.uk / (ko.kappa * yP)
    end
    error("WF_FORM = $form")
end

"Harmonic distance-weighted face mean Γ_f = δ/((x_f − x_L)/Γ_L + (x_R − x_f)/Γ_R) (guide §9.3)."
harmonic_face(GL, GR, dL, dR) = (dL + dR) / (dL / GL + dR / GR)
