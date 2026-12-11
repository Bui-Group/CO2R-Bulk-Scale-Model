# Derived quantities (guide §14.2 task 8, gate G0.1): every row of data/derived_quantities.csv recomputed from data/ with
# the model's own functions, under the same names. The formulas are those stated in the CSV's formula column.

"Smallest width of the jet block of a mesh (the wall cell's width at r = R), from data/tables/meshes.csv."
function jet_wall_cell_width(P::Params, id::AbstractString)
    specs, _ = read_mesh_specs(joinpath(P.datadir, "tables", "meshes.csv"))
    s = only(filter(b -> b.block === :jet, specs[id]))
    R = P.D / 2
    q = s.spec == "N,q" ? s.q : q_from_hmin(s.N, R, s.hmin, s.fine)
    f = graded(s.N, R; q = q, fine = s.fine)
    w = diff(f)
    s.fine === :right || error("jet block of $id is not fine at the wall")
    return w[end]
end

"Burke–Schumann maximum of T^BS on the grid Z_k = k/n, k = 1 … n − 1: (T_max, Z at the maximum)."
function bs_grid_max(bs::BurkeSchumann, th::Thermo, P::Params, n::Int)
    Tbest, Zbest = -Inf, NaN
    for k in 1:n-1
        Z = k / n
        T = bs_T(bs, th, P, Z)
        T > Tbest && (Tbest = T; Zbest = Z)
    end
    return Tbest, Zbest
end

"Reaction enthalpy at T_ref per mol of the reaction's fuel (J mol⁻¹), from the NASA molar enthalpies."
function reaction_enthalpy_per_fuel(th::Thermo, ch::Chemistry, j::Int)
    acc = 0.0
    for s in 1:NSPECIES
        ch.nu[s, j] == 0 && continue
        acc += ch.nu[s, j] * nasa_Cp_H_molar(th.nasa, s, th.Tref)[2]
    end
    return acc / abs(ch.nu[ch.fuel[j], j])
end

"""
    derived_quantities(P; bs_grid_n) -> Dict{String,Float64}

Every quantity of data/derived_quantities.csv, recomputed (units as in the CSV's unit column).
"""
function derived_quantities(P::Params; bs_grid_n::Int)
    th = Thermo(P; mode = :nasa)
    ch = Chemistry(P, th.nasa)
    d = Dict{String,Float64}()
    T0 = P.T0
    # fuel
    x = zeros(NSPECIES); x[I_CO] = P.x_fuel_CO; x[I_H2] = P.x_fuel_H2; x[I_N2] = P.x_fuel_N2
    Yf = fuel_inlet_Y(P, ch)
    d["M_fuel"] = sum(x[s] * th.nasa.Mg[s] for s in 1:NSPECIES)
    d["Y_fuel_CO"] = Yf[I_CO]; d["Y_fuel_H2"] = Yf[I_H2]; d["Y_fuel_N2"] = Yf[I_N2]
    rhoF = density(P, ch, Yf, T0)
    d["rho_fuel_292K"] = rhoF
    # coflows and Z_st
    for (tag, o2, seeds) in (("ref", :reference, :on), ("air", :air, :on), ("ref_noseed", :reference, :off))
        Yo = coflow_inlet_Y(P; o2 = o2, seeds = seeds)
        d["M_coflow_$tag"] = molar_mass(ch, Yo) / GMOL_TO_KGMOL
        d["rho_coflow_$tag"] = density(P, ch, Yo, T0)
        d["Z_st_$tag"] = z_stoich(bilger_beta(ch, Yf), bilger_beta(ch, Yo))
    end
    rhoC = d["rho_coflow_ref"]
    # stoichiometric O2 of the fuel: the O2 consumed by its complete oxidation
    Yp = complete_products(ch, Yf)
    d["s_O2"] = Yf[I_O2] - Yp[I_O2]
    # jet
    d["Q_jet"] = P.U_jet * π * P.D^2 / 4
    d["mdot_jet"] = rhoF * d["Q_jet"]
    d["Re_jet_mu_const"] = rhoF * P.U_jet * P.D / P.mu_mix
    d["Re_jet_TNF"] = P.U_jet * P.D / P.TNF_nu
    d["mu_fuel_TNF"] = P.TNF_nu * rhoF
    d["mdot_coflow_inlet"] = rhoC * P.U_cf * π * (P.W_domain^2 - (P.D / 2 + P.Pth)^2)
    # heat release
    dH = [reaction_enthalpy_per_fuel(th, ch, j) for j in axes(ch.nu, 2)]
    d["dH_r1_298"] = dH[1]; d["dH_r2_298"] = dH[2]
    d["LHV_fuel"] = -sum(Yf[ch.fuel[j]] / ch.M[ch.fuel[j]] * dH[j] for j in axes(ch.nu, 2))
    d["Q_release_complete"] = d["mdot_jet"] * d["LHV_fuel"]
    # Burke–Schumann
    for (tag, o2) in (("ref", :reference), ("air", :air))
        Yo = coflow_inlet_Y(P; o2 = o2, seeds = :on)
        bs = BurkeSchumann(ch, th, Yf, Yo, T0)
        d["Y_O2_at_Zst_check_$tag"] = bs.Yst[I_O2]
        d["T_ad_Zst_$tag"] = bs_T(bs, th, P, bs.Zst)
        Tm, Zm = bs_grid_max(bs, th, P, bs_grid_n)
        d["T_BS_max_$tag"] = Tm; d["Z_at_T_BS_max_$tag"] = Zm
    end
    # NASA values at the reference's table temperatures (its Tables 1-2)
    T1, T2 = th.ratio_T
    for s in 1:NSPECIES
        n = String(SPECIES[s])
        d["cp_$(n)_$(Int(T1))K"] = nasa_Cp_H_molar(th.nasa, s, T1)[1]
        d["cp_$(n)_$(Int(T2))K"] = nasa_Cp_H_molar(th.nasa, s, T2)[1]
        d["Hf_$(n)_298K"] = nasa_Cp_H_molar(th.nasa, s, th.Tref)[2] / KJ_TO_J
    end
    # pipe flow and wall cells
    f = P.init_blasius_a * d["Re_jet_mu_const"]^(-P.init_blasius_b)
    d["f_Blasius_mu_const"] = f
    utau = P.U_jet * sqrt(f / 8)
    nu = P.mu_mix / rhoF
    d["u_tau_pipe"] = utau
    d["nu_over_utau"] = nu / utau
    w0 = jet_wall_cell_width(P, "M0")
    d["ref_pipe_first_cell"] = w0
    d["ref_pipe_first_cell_yplus"] = w0 * utau / nu
    for id in ("M0", "M0x2", "M0x4")
        w = jet_wall_cell_width(P, id)
        d["pipe_first_cell_$id"] = w
        d["wall_cell_yplus_$id"] = (w / 2) * utau / nu
        d["node_yplus_$id"] = w * utau / nu
    end
    # coflow inlet turbulence
    k = 1.5 * (P.I_T_cf * P.U_cf)^2
    om = sqrt(k) / (P.kw_beta0s^(1 / 4) * P.L_T_cf)
    d["k_coflow_inlet"] = k
    d["omega_coflow_inlet"] = om
    d["nuT_over_nu_coflow_inlet"] = (k / om) / (P.mu_mix / rhoC)
    d["d_eff_cold"] = P.D * sqrt(rhoF / rhoC)
    return d
end

"Read data/derived_quantities.csv: (names in order, Dict name → (value, unit, formula))."
function read_derived_csv(P::Params)
    header, rows, _ = read_csv(joinpath(P.datadir, "derived_quantities.csv"))
    cn, cv, cu, cf = column(header, "name"), column(header, "value"), column(header, "unit"), column(header, "formula")
    names = String[]; d = Dict{String,NamedTuple}()
    for f in rows
        n = strip(f[cn]); push!(names, n)
        d[n] = (value = parse(Float64, f[cv]), text = strip(f[cv]), unit = f[cu], formula = f[cf])
    end
    return names, d
end

"""
    derived_check(P, gates) -> Vector of NamedTuples (G0.1)

Each row: name, CSV value, Julia value, absolute and relative difference, the criterion applied, pass.
Criterion (G0.1): relative ≤ rel_tol, or absolute ≤ abs_tol in the row's unit where |CSV value| < abs_below.
"""
function derived_check(P::Params; rel_tol::Float64, abs_tol::Float64, abs_below::Float64, bs_grid_n::Int)
    names, ref = read_derived_csv(P)
    jl = derived_quantities(P; bs_grid_n = bs_grid_n)
    out = NamedTuple[]
    for n in names
        haskey(jl, n) || error("derived quantity $n not recomputed")
        v = ref[n].value; w = jl[n]
        ad = abs(w - v); rd = v == 0 ? (w == 0 ? 0.0 : Inf) : ad / abs(v)
        useabs = abs(v) < abs_below
        pass = useabs ? ad <= abs_tol : rd <= rel_tol
        push!(out, (name = n, unit = ref[n].unit, csv = v, julia = w, absdiff = ad, reldiff = rd,
                    criterion = useabs ? "abs <= $(abs_tol)" : "rel <= $(rel_tol)", pass = pass))
    end
    extra = setdiff(keys(jl), names)
    isempty(extra) || error("recomputed quantities not in the CSV: $(collect(extra))")
    return out
end
