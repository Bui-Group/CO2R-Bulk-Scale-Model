# Transport closures (guide §4.4, §4.6, §4.7, §5.3, §5.4): Fuller–Schettler–Giddings binary diffusivities, the
# mixture-averaged diffusivity, the Kays–Crawford turbulent Prandtl and Schmidt numbers, the constant μ and λ, μ_T.

"""
Transport data and settings: Fuller diffusion volumes (cm³ mol⁻¹; data/tables/fuller_diffusion_volumes.csv, status "primary
source NOT yet opened"), molecular weights (g mol⁻¹, NASA records), the FSG prefactor and exponent (rows Fuller_pref,
Fuller_Texp), the factor diff_scale (1.0 except the E_props budget run), the thermodynamic pressure p_ref, the molecular μ
(per MU_MODEL) and λ (per LAMBDA_MODEL), and the Kays–Crawford constants.
"""
struct Transport
    v::Vector{Float64}
    Mg::Vector{Float64}
    pref::Float64
    Texp::Float64
    diff_scale::Float64
    p::Float64
    mu::Float64
    lambda::Float64
    ScT_inf::Float64
    PrT_inf::Float64
    C_KC::Float64
end

function read_fuller_volumes(path::AbstractString)
    header, rows, _ = read_csv(path)
    cs, cv, cst = column(header, "species"), column(header, "v_cm3_mol"), column(header, "status")
    v = fill(NaN, NSPECIES); status = fill("", NSPECIES)
    for f in rows
        s = species_index(Symbol(strip(f[cs])))
        v[s] = parse(Float64, f[cv]); status[s] = strip(f[cst])
    end
    any(isnan, v) && error("fuller_diffusion_volumes.csv: species missing")
    return v, status
end

"""
    Transport(P, nasa; mu_model = :constant, lambda_model = :constant, rho_fuel = NaN)

`mu_model = :fuel_value` needs the fuel density at T₀ (μ = ν_TNF ρ_F; derived row mu_fuel_TNF).
"""
function Transport(P::Params, nasa::NASA9; mu_model::Symbol = :constant, lambda_model::Symbol = :constant,
                   rho_fuel::Real = NaN)
    v, _ = read_fuller_volumes(joinpath(P.datadir, "tables", "fuller_diffusion_volumes.csv"))
    mu = if mu_model === :constant
        P.mu_mix
    elseif mu_model === :fuel_value
        isfinite(rho_fuel) || error("MU_MODEL = :fuel_value needs rho_fuel")
        P.TNF_nu * rho_fuel
    else
        error("MU_MODEL = $mu_model not built")
    end
    lambda_model === :constant || error("LAMBDA_MODEL = $lambda_model not built")
    return Transport(v, copy(nasa.Mg), P.Fuller_pref, P.Fuller_Texp, P.diff_scale, P.p_ref, mu, P.lambda_mix,
                     P.ScT_inf, P.PrT_inf, P.KC_C)
end

"""
Binary diffusivity D_ik (m² s⁻¹), Fuller–Schettler–Giddings (guide §5.3):
D_ik = c_FSG · T^n · √(1/M_i + 1/M_k) / ((p/1 atm) (v_i^{1/3} + v_k^{1/3})²), T in K, M in g mol⁻¹, v in cm³ mol⁻¹,
times diff_scale.
"""
function D_binary(tr::Transport, i::Int, k::Int, T::Real)
    vv = cbrt(tr.v[i]) + cbrt(tr.v[k])
    return tr.diff_scale * tr.pref * T^tr.Texp * sqrt(1 / tr.Mg[i] + 1 / tr.Mg[k]) / ((tr.p / ATM_TO_PA) * vv^2)
end

"""
Mixture-averaged diffusivities D_i^m = (1 − Y_i)/Σ_{k≠i} (x_k/D_ik) (guide §4.4; Curtiss–Hirschfelder, S7, not yet opened),
for all six species; Y and x in species order.
"""
function D_mix(tr::Transport, Y::AbstractVector, x::AbstractVector, T::Real)
    ElT = promote_type(eltype(Y), eltype(x), typeof(T))
    out = Vector{ElT}(undef, NSPECIES)
    for i in 1:NSPECIES
        acc = zero(ElT)
        for k in 1:NSPECIES
            k == i && continue
            acc += x[k] / D_binary(tr, i, k, T)
        end
        out[i] = (1 - Y[i]) / acc
    end
    return out
end

"""
Kays–Crawford turbulent Prandtl (or Schmidt) number (guide §4.4, §4.6; Kays 1994, S3, not yet opened):
[ 1/(2 X∞) + C Pe/√X∞ − (C Pe)² (1 − exp(−1/(C Pe √X∞))) ]⁻¹, the last factor coded as −expm1(−x).
Tends to 2 X∞ as Pe → 0 and to X∞ as Pe → ∞.
"""
function kays_crawford(Pe::Real, Xinf::Real, C::Real)
    cpe = C * Pe
    return inv(1 / (2 * Xinf) + cpe / sqrt(Xinf) - cpe^2 * (-expm1(-1 / (cpe * sqrt(Xinf)))))
end

"Turbulent Schmidt number of one species: Kays–Crawford with Pe_t,i = (μ_T/μ) Sc_i, Sc_i = μ/(ρ D_i^m); or constant."
function Sc_T(tr::Transport, model::Symbol, mu_T::Real, rho::Real, Dm::Real)
    model === :constant && return one(mu_T) * tr.ScT_inf
    model === :kays_crawford || error("Sc_T: SCT_MODEL = $model is evaluated in the 2D residual only")
    Pe = (mu_T / tr.mu) * (tr.mu / (rho * Dm))
    return kays_crawford(Pe, tr.ScT_inf, tr.C_KC)
end

"Turbulent Prandtl number: Kays–Crawford with Pe_t = (μ_T/μ) Pr, Pr = μ c_p/λ; or constant."
function Pr_T(tr::Transport, model::Symbol, mu_T::Real, cp::Real)
    model === :constant && return one(mu_T) * tr.PrT_inf
    model === :kays_crawford || error("Pr_T: PRT_MODEL = $model is evaluated in the 2D residual only")
    Pe = (mu_T / tr.mu) * (tr.mu * cp / tr.lambda)
    return kays_crawford(Pe, tr.PrT_inf, tr.C_KC)
end

"Eddy viscosity μ_T = ρ k/ω (one function, used by every equation; guide §4.10)."
mu_turb(rho::Real, k::Real, omega::Real) = rho * k / omega
