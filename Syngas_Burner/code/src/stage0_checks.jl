# Stage-0 checks (guide §14.2, gates G0.2–G0.5 and G0.7), shared by test/runtests.jl and scripts/run_stage0.jl.
# Thresholds are passed in from test/gates.toml; nothing here decides pass or fail on its own numbers.

"""
G0.2: AD of H°(T) against C_p°(T) per species at the temperatures `Ts`; H°(T_ref) against the tabulated Δ_fH°; the jumps of
C_p, H, S at the common point of the two intervals. Returns (ad = rows, hf = rows, jumps = rows).
"""
function nasa_checks(th::Thermo, Ts::AbstractVector{<:Real})
    nasa = th.nasa
    ad = NamedTuple[]
    for s in 1:NSPECIES, T in Ts
        dHdT = ForwardDiff.derivative(t -> nasa_Cp_H_molar(nasa, s, t)[2], T)
        Cp = nasa_Cp_H_molar(nasa, s, T)[1]
        dhdT = ForwardDiff.derivative(t -> h_species(th, s, t), T)      # mass based, the model's function
        cp = cp_species(th, s, T)
        push!(ad, (species = SPECIES[s], T = Float64(T), dHdT = dHdT, Cp = Cp, rel = abs(dHdT - Cp) / abs(Cp),
                   rel_mass = abs(dhdT - cp) / abs(cp)))
    end
    hf = NamedTuple[]
    for s in 1:NSPECIES
        H = nasa_Cp_H_molar(nasa, s, th.Tref)[2]
        tab = nasa.dHf[s]
        push!(hf, (species = SPECIES[s], H_Tref = H, dHf_table = tab, absdiff = abs(H - tab),
                   reldiff = tab == 0 ? NaN : abs(H - tab) / abs(tab)))
    end
    jumps = NamedTuple[]
    for s in 1:NSPECIES
        Tm = nasa.Tmid[s]
        cl, hl = nasa_cp_h_interval(nasa, s, Tm, :lo)
        cu, hu = nasa_cp_h_interval(nasa, s, Tm, :hi)
        sl, su = nasa_s(nasa, s, Tm; interval = :lo), nasa_s(nasa, s, Tm; interval = :hi)
        push!(jumps, (species = SPECIES[s], Tmid = Tm, cp_rel = abs(cl - cu) / abs(cu), h_rel = abs(hl - hu) / abs(hu),
                      h_abs_Jmol = abs(hl - hu) * nasa.R * Tm, s_rel = abs(sl - su) / abs(su)))
    end
    return (ad = ad, hf = hf, jumps = jumps)
end

"""
G0.3: the reference's Tables 1–2 read back (every value against its text field) and compared with NASA.
"""
function comsol_table_checks(P::Params, th::Thermo)
    ct = read_comsol_cp_table(joinpath(P.datadir, "tables", "comsol_cp_table2.csv"))
    rows = NamedTuple[]
    exact = true
    cpc = [k for k in eachindex(ct.header) if occursin(r"^cp\d+_J_molK$", ct.header[k])]
    chf = column(ct.header, "dHf298_kJ_mol")
    for s in 1:NSPECIES
        raw = ct.raw[SPECIES[s]]
        exact &= ct.cp[s][1] == parse(Float64, raw[cpc[1]]) && ct.cp[s][2] == parse(Float64, raw[cpc[2]]) &&
                 ct.dHf[s] == parse(Float64, raw[chf]) * KJ_TO_J
        cn1 = nasa_Cp_H_molar(th.nasa, s, ct.T[1])[1]; cn2 = nasa_Cp_H_molar(th.nasa, s, ct.T[2])[1]
        hn = nasa_Cp_H_molar(th.nasa, s, th.Tref)[2]
        push!(rows, (species = SPECIES[s], T1 = ct.T[1], cp_nasa_T1 = cn1, cp_comsol_T1 = ct.cp[s][1],
                     rel_T1 = (ct.cp[s][1] - cn1) / cn1, T2 = ct.T[2], cp_nasa_T2 = cn2, cp_comsol_T2 = ct.cp[s][2],
                     rel_T2 = (ct.cp[s][2] - cn2) / cn2, dHf_nasa = hn, dHf_comsol = ct.dHf[s], dHf_diff = ct.dHf[s] - hn))
    end
    return (exact = exact, rows = rows, n = length(ct.raw))
end

"""
G0.4: Bilger's Z of the fuel and of the coflows; Z_st for the reference coflow and real air; Z_st from the TNF Table 2
element mass fractions (rows TNF_Y*), with our atomic weights.
"""
function bilger_checks(P::Params, ch::Chemistry)
    Yf = fuel_inlet_Y(P, ch)
    bf = bilger_beta(ch, Yf)
    out = Dict{String,Float64}()
    for (tag, o2) in (("ref", :reference), ("air", :air))
        Yo = coflow_inlet_Y(P; o2 = o2)
        bo = bilger_beta(ch, Yo)
        out["Z_fuel_$tag"] = mixture_fraction(ch, Yf, bf, bo)
        out["Z_coflow_$tag"] = mixture_fraction(ch, Yo, bf, bo)
        out["Z_st_$tag"] = z_stoich(bf, bo)
    end
    Yef = zeros(NELEMENTS); Yeo = zeros(NELEMENTS)
    Yef[E_C] = P.TNF_YC_fuel; Yef[E_H] = P.TNF_YH_fuel; Yef[E_O] = P.TNF_YO_fuel
    Yeo[E_H] = P.TNF_YH_cf; Yeo[E_O] = P.TNF_YO_cf
    out["Z_st_TNF_table2"] = z_stoich(bilger_beta_elements(ch, Yef), bilger_beta_elements(ch, Yeo))
    out["Z_st_TNF_stated"] = P.TNF_Zst
    return out
end

"""
G0.5: on the grid Z_k = k/n: element fractions of Y^BS(Z) against Z Y_e^fuel + (1 − Z) Y_e^ox (max abs difference); Σ Y^BS − 1;
O₂ at Z_st; T^BS maximum at Z_st (no grid value above T^BS(Z_st); one-sided derivatives of T^BS positive left of Z_st and
negative right of it, by AD); T_ad = T^BS(Z_st).
"""
function bs_checks(P::Params, th::Thermo, ch::Chemistry, bs::BurkeSchumann, n::Int)
    Yef = element_fractions(ch, bs.Yfuel); Yeo = element_fractions(ch, bs.Yox)
    elem_err = 0.0; sum_err = 0.0; minY = Inf
    for k in 0:n
        Z = k / n
        Y = bs_Y(bs, Z)
        Ye = element_fractions(ch, Y)
        for e in 1:NELEMENTS
            elem_err = max(elem_err, abs(Ye[e] - (Z * Yef[e] + (1 - Z) * Yeo[e])))
        end
        sum_err = max(sum_err, abs(sum(Y) - 1))
        minY = min(minY, minimum(Y))
    end
    Tad = bs_T(bs, th, P, bs.Zst)
    Tgrid = [bs_T(bs, th, P, k / n) for k in 1:n-1]
    dZ = 1 / n
    dTl = ForwardDiff.derivative(Z -> bs_T(bs, th, P, Z), bs.Zst - dZ / 2)
    dTr = ForwardDiff.derivative(Z -> bs_T(bs, th, P, Z), bs.Zst + dZ / 2)
    return (elem_err = elem_err, sum_err = sum_err, minY = minY, O2_at_Zst = bs.Yst[I_O2], Tad = Tad,
            Tgrid_max = maximum(Tgrid), max_at_Zst = maximum(Tgrid) <= Tad, dTdZ_left = dTl, dTdZ_right = dTr)
end
