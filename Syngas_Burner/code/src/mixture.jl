# Mixture relations (guide §4.6, §4.7, §5.5, §6.2): element composition and atomic weights, mole/mass conversions, the
# inlet compositions, Bilger's mixture fraction, the complete-combustion (Burke–Schumann) state and T_ad.

"""
Element composition (data/tables/species_elements.csv), the reactions (data/tables/reactions.csv), molar masses (NASA
records) and the atomic weights they imply (guide §5.5: W_O = M_O2/2, W_H = M_H2/2, W_N = M_N2/2, W_C = M_CO2 − M_O2).
"""
struct Chemistry
    a::Matrix{Int}               # a[e, i]: atoms of element e in species i
    M::Vector{Float64}           # species molar masses, kg mol⁻¹
    W::Vector{Float64}           # atomic weights, kg mol⁻¹
    nu::Matrix{Int}              # nu[i, j]: stoichiometric coefficient of species i in reaction j (integer form)
    fuel::Vector{Int}            # the fuel reactant of each reaction
    product::Vector{Int}         # the single product of each reaction
    beta_c::Vector{Float64}      # Bilger: β = Σ_e beta_c[e] Y_e/W_e (C: O demand per C of CO₂; H: per H of H₂O; O: −1; N: 0)
end

function read_species_elements(path::AbstractString)
    header, rows, _ = read_csv(path)
    cs = column(header, "species")
    ce = [column(header, String(e)) for e in ELEMENTS]
    a = fill(-1, NELEMENTS, NSPECIES)
    for f in rows
        s = species_index(Symbol(strip(f[cs])))
        for e in 1:NELEMENTS
            a[e, s] = parse(Int, f[ce[e]])
        end
    end
    any(<(0), a) && error("species_elements.csv: species missing")
    return a
end

function read_reactions(path::AbstractString)
    header, rows, _ = read_csv(path)
    csp = [column(header, String(s)) for s in SPECIES]
    cf, cp = column(header, "fuel"), column(header, "product")
    nr = length(rows)
    nu = zeros(Int, NSPECIES, nr); fuel = zeros(Int, nr); prod = zeros(Int, nr)
    for (j, f) in enumerate(rows)
        parse(Int, f[column(header, "reaction")]) == j || error("reactions.csv: reactions must be numbered 1, 2, … in order")
        for s in 1:NSPECIES
            nu[s, j] = parse(Int, f[csp[s]])
        end
        fuel[j] = species_index(Symbol(strip(f[cf]))); prod[j] = species_index(Symbol(strip(f[cp])))
        nu[fuel[j], j] < 0 || error("reactions.csv: the fuel of reaction $j is not a reactant")
        nu[prod[j], j] > 0 || error("reactions.csv: the product of reaction $j is not a product")
        count(>(0), nu[:, j]) == 1 || error("reactions.csv: reaction $j must have exactly one product (guide §4.5)")
    end
    return nu, fuel, prod
end

function Chemistry(P::Params, nasa::NASA9)
    a = read_species_elements(joinpath(P.datadir, "tables", "species_elements.csv"))
    nu, fuel, prod = read_reactions(joinpath(P.datadir, "tables", "reactions.csv"))
    M = copy(nasa.M)
    W = zeros(NELEMENTS)
    W[E_O] = M[I_O2] / a[E_O, I_O2]
    W[E_H] = M[I_H2] / a[E_H, I_H2]
    W[E_N] = M[I_N2] / a[E_N, I_N2]
    W[E_C] = (M[I_CO2] - a[E_O, I_CO2] * W[E_O]) / a[E_C, I_CO2]
    bc = zeros(NELEMENTS)
    bc[E_C] = a[E_O, I_CO2] / a[E_C, I_CO2]
    bc[E_H] = a[E_O, I_H2O] / a[E_H, I_H2O]
    bc[E_O] = -1.0
    return Chemistry(a, M, W, nu, fuel, prod, bc)
end

"Mixture molar mass M = 1/Σ(Y_i/M_i) (kg mol⁻¹)."
function molar_mass(ch::Chemistry, Y::AbstractVector)
    acc = zero(eltype(Y))
    for s in 1:NSPECIES
        acc += Y[s] / ch.M[s]
    end
    return inv(acc)
end

"Mole fractions from mass fractions."
mass_to_mole(ch::Chemistry, Y::AbstractVector) = (Mm = molar_mass(ch, Y); [Y[s] * Mm / ch.M[s] for s in 1:NSPECIES])

"Mass fractions from mole fractions."
function mole_to_mass(ch::Chemistry, x::AbstractVector)
    Mm = sum(x[s] * ch.M[s] for s in 1:NSPECIES)
    return [x[s] * ch.M[s] / Mm for s in 1:NSPECIES]
end

"Ideal-gas density at the thermodynamic pressure: ρ = p_ref M/(R T) (guide §4.7; R = row R_gas, CODATA 2018)."
density(P::Params, ch::Chemistry, Y::AbstractVector, T::Real) = P.p_ref * molar_mass(ch, Y) / (P.R_gas * T)

"Element mass fractions Y_e = Σ_i a_ei W_e Y_i/M_i, in element order."
function element_fractions(ch::Chemistry, Y::AbstractVector)
    ElT = eltype(Y)
    Ye = zeros(ElT, NELEMENTS)
    for e in 1:NELEMENTS, s in 1:NSPECIES
        ch.a[e, s] == 0 && continue
        Ye[e] += ch.a[e, s] * ch.W[e] * Y[s] / ch.M[s]
    end
    return Ye
end

"Bilger's β = 2 Y_C/W_C + Y_H/(2 W_H) − Y_O/W_O (guide §4.6; S23 not yet opened), from element mass fractions."
function bilger_beta(ch::Chemistry, Y::AbstractVector)
    Ye = element_fractions(ch, Y)
    return sum(ch.beta_c[e] * Ye[e] / ch.W[e] for e in 1:NELEMENTS)
end

"Bilger's β from given element mass fractions (C, H, O, N order)."
bilger_beta_elements(ch::Chemistry, Ye::AbstractVector) = sum(ch.beta_c[e] * Ye[e] / ch.W[e] for e in 1:NELEMENTS)

"Mixture fraction Z = (β − β_ox)/(β_fuel − β_ox)."
mixture_fraction(ch::Chemistry, Y::AbstractVector, beta_fuel::Real, beta_ox::Real) =
    (bilger_beta(ch, Y) - beta_ox) / (beta_fuel - beta_ox)

"Stoichiometric mixture fraction Z_st = −β_ox/(β_fuel − β_ox) (β = 0 at stoichiometry)."
z_stoich(beta_fuel::Real, beta_ox::Real) = -beta_ox / (beta_fuel - beta_ox)

"""
Fuel inlet composition (guide §6.2): from the mole fractions of rows x_fuel_*; every species absent from the fuel (O₂, CO₂,
H₂O) at Y_trace (deviation D13), N₂ the balance. With `traces = false` the exact stream (zeros kept) for definitions.
"""
function fuel_inlet_Y(P::Params, ch::Chemistry; traces::Bool = true)
    x = zeros(NSPECIES)
    x[I_CO] = P.x_fuel_CO; x[I_H2] = P.x_fuel_H2; x[I_N2] = P.x_fuel_N2
    Y = mole_to_mass(ch, x)
    traces || return Y
    for s in (I_O2, I_CO2, I_H2O)
        Y[s] = P.Y_trace
    end
    Y[I_N2] = 1 - sum(Y[s] for s in 1:NSOLVED)
    return Y
end

"""
Coflow inlet composition (guide §6.2): Y_O2 per COFLOW_O2 (`:reference` row Y_O2_cf, `:air` row Y_O2_air); CO, CO₂, H₂, H₂O at
the seed value (COFLOW_SEEDS = :on) or at Y_trace (`:off`; no inlet zero); N₂ the balance.
"""
function coflow_inlet_Y(P::Params; o2::Symbol = :reference, seeds::Symbol = :on)
    Y = zeros(NSPECIES)
    Y[I_O2] = o2 === :reference ? P.Y_O2_cf : o2 === :air ? P.Y_O2_air : error("COFLOW_O2 = $o2")
    ys = seeds === :on ? P.Y_seed_cf : seeds === :off ? P.Y_trace : error("COFLOW_SEEDS = $seeds")
    for s in (I_CO, I_CO2, I_H2, I_H2O)
        Y[s] = ys
    end
    Y[I_N2] = 1 - sum(Y[s] for s in 1:NSOLVED)
    return Y
end

"""
Complete oxidation of a mixture (all CO → CO₂, all H₂ → H₂O through the reactions of reactions.csv), consuming O₂. At Z_st
the O₂ left is zero up to round-off; on the rich side it would go negative (not used there).
"""
function complete_products(ch::Chemistry, Y::AbstractVector)
    Yp = collect(float.(Y))
    for j in axes(ch.nu, 2)
        f = ch.fuel[j]
        xi = Y[f] / (ch.M[f] * abs(ch.nu[f, j]))           # mol of reaction j per kg of mixture
        for s in 1:NSPECIES
            Yp[s] += ch.M[s] * ch.nu[s, j] * xi
        end
    end
    return Yp
end

"""
The Burke–Schumann (complete, infinitely fast chemistry) state of guide §4.6, for initial states and bounds only.
"""
struct BurkeSchumann
    Yfuel::Vector{Float64}
    Yox::Vector{Float64}
    Yst::Vector{Float64}       # complete products at Z_st
    beta_fuel::Float64
    beta_ox::Float64
    Zst::Float64
    hfuel::Float64             # h of the fuel stream at T₀ (J kg⁻¹)
    hox::Float64
end

function BurkeSchumann(ch::Chemistry, th::Thermo, Yfuel::AbstractVector, Yox::AbstractVector, T0::Real)
    bf, bo = bilger_beta(ch, Yfuel), bilger_beta(ch, Yox)
    Zst = z_stoich(bf, bo)
    Ymix = Zst .* Yfuel .+ (1 - Zst) .* Yox
    Yst = complete_products(ch, Ymix)
    return BurkeSchumann(collect(Yfuel), collect(Yox), Yst, bf, bo, Zst, h_mix(th, Yfuel, T0), h_mix(th, Yox, T0))
end

"Y^BS(Z): linear in Z from the oxidiser to the products at Z_st, then from the products to the fuel."
function bs_Y(bs::BurkeSchumann, Z::Real)
    if ForwardDiff.value(Z) <= bs.Zst
        return [bs.Yox[s] + (Z / bs.Zst) * (bs.Yst[s] - bs.Yox[s]) for s in 1:NSPECIES]
    else
        return [bs.Yst[s] + ((Z - bs.Zst) / (1 - bs.Zst)) * (bs.Yfuel[s] - bs.Yst[s]) for s in 1:NSPECIES]
    end
end

"h^BS(Z) = Z h_fuel(T₀) + (1 − Z) h_ox(T₀) (adiabatic mixing)."
bs_h(bs::BurkeSchumann, Z::Real) = Z * bs.hfuel + (1 - Z) * bs.hox

"T^BS(Z) from h(T, Y^BS(Z)) = h^BS(Z)."
bs_T(bs::BurkeSchumann, th::Thermo, P::Params, Z::Real) = T_from_h(th, P, bs_Y(bs, Z), bs_h(bs, Z))[1]
