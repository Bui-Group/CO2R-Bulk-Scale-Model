# Thermodynamics (guide §5.2, §5.5, §5.6): NASA 9-coefficient polynomials of NASA/TP-2002-211556 (McBride, Zehe and
# Gordon 2002), p. 2 eqs. (1)–(3); coefficients from data/tables/nasa9_coefficients.csv (Appendix D pages in the table).
# The fits are of C_p/R, H/(RT), S/R with R = R_NASA = 8.314510 J mol⁻¹ K⁻¹ (report p. 7; row R_NASA).
# H° is on the NASA scale: H°(298.15 K) = Δ_fH°(298.15 K) (report p. 2, eqs. (4)–(5)), so h_i contains the formation enthalpy.

"NASA 9-coefficient fits of the six species (two intervals), in species order."
struct NASA9
    lo::Vector{NTuple{9,Float64}}     # a1..a7, b1, b2 of the low interval
    hi::Vector{NTuple{9,Float64}}     # of the high interval
    Tlo::Vector{Float64}              # lower end of the low interval (K)
    Tmid::Vector{Float64}             # common point of the two intervals (K)
    Thi::Vector{Float64}              # upper end of the high interval (K)
    Mg::Vector{Float64}               # molecular weight, g mol⁻¹ (record header)
    M::Vector{Float64}                # kg mol⁻¹
    dHf::Vector{Float64}              # tabulated Δ_fH°(298.15 K), J mol⁻¹
    page::Vector{Int}
    R::Float64                        # R_NASA
end

function read_nasa9(path::AbstractString, R_NASA::Float64)
    header, rows, _ = read_csv(path)
    ca = [column(header, "a$k") for k in 1:7]
    cb = [column(header, "b1"), column(header, "b2")]
    cs, ctl, cth = column(header, "species"), column(header, "Tlo_K"), column(header, "Thi_K")
    cM, cH, cp = column(header, "M_g_mol"), column(header, "dHf298_J_mol"), column(header, "page")
    lo = Vector{NTuple{9,Float64}}(undef, NSPECIES); hi = similar(lo)
    Tlo = fill(NaN, NSPECIES); Tmid = fill(NaN, NSPECIES); Thi = fill(NaN, NSPECIES)
    Mg = fill(NaN, NSPECIES); dHf = fill(NaN, NSPECIES); page = zeros(Int, NSPECIES)
    nseen = zeros(Int, NSPECIES)
    for f in rows
        s = species_index(Symbol(strip(f[cs])))
        coef = ntuple(k -> parse(Float64, k <= 7 ? f[ca[k]] : f[cb[k-7]]), 9)
        t1, t2 = parse(Float64, f[ctl]), parse(Float64, f[cth])
        if nseen[s] == 0
            lo[s] = coef; Tlo[s] = t1; Tmid[s] = t2
        else
            hi[s] = coef; t1 == Tmid[s] || error("NASA table: intervals of $(SPECIES[s]) are not contiguous"); Thi[s] = t2
        end
        nseen[s] += 1
        Mg[s] = parse(Float64, f[cM]); dHf[s] = parse(Float64, f[cH]); page[s] = parse(Int, f[cp])
    end
    all(==(2), nseen) || error("NASA table: every species needs exactly two intervals (found $nseen)")
    return NASA9(lo, hi, Tlo, Tmid, Thi, Mg, Mg .* GMOL_TO_KGMOL, dHf, page, R_NASA)
end

"Molar cp/R and H/(RT) of species s at T; AD-safe: interval from the Float64 value, polynomial on the Dual (guide §5.6)."
function nasa_cp_h(tab::NASA9, s::Int, T::Real)
    Tv = ForwardDiff.value(T)
    (tab.Tlo[s] <= Tv <= tab.Thi[s]) || throw(DomainError(Tv, "NASA fit range exceeded (species $(SPECIES[s]))"))
    a = Tv < tab.Tmid[s] ? tab.lo[s] : tab.hi[s]
    iT = inv(T); lT = log(T)
    cpR = a[1]*iT^2 + a[2]*iT + a[3] + a[4]*T + a[5]*T^2 + a[6]*T^3 + a[7]*T^4
    hRT = -a[1]*iT^2 + a[2]*lT*iT + a[3] + a[4]*T/2 + a[5]*T^2/3 + a[6]*T^3/4 + a[7]*T^4/5 + a[8]*iT
    return cpR, hRT
end

"Molar S°/R of species s at T (eq. 3); interval chosen as in `nasa_cp_h`, or forced with `interval = :lo | :hi`."
function nasa_s(tab::NASA9, s::Int, T::Real; interval::Symbol = :auto)
    Tv = ForwardDiff.value(T)
    a = interval === :lo ? tab.lo[s] : interval === :hi ? tab.hi[s] : (Tv < tab.Tmid[s] ? tab.lo[s] : tab.hi[s])
    iT = inv(T)
    return -a[1]*iT^2/2 - a[2]*iT + a[3]*log(T) + a[4]*T + a[5]*T^2/2 + a[6]*T^3/3 + a[7]*T^4/4 + a[9]
end

"cp/R and H/(RT) from one interval (`:lo` or `:hi`), without the range check: used only to measure the jumps at Tmid."
function nasa_cp_h_interval(tab::NASA9, s::Int, T::Real, interval::Symbol)
    a = interval === :lo ? tab.lo[s] : tab.hi[s]
    iT = inv(T); lT = log(T)
    cpR = a[1]*iT^2 + a[2]*iT + a[3] + a[4]*T + a[5]*T^2 + a[6]*T^3 + a[7]*T^4
    hRT = -a[1]*iT^2 + a[2]*lT*iT + a[3] + a[4]*T/2 + a[5]*T^2/3 + a[6]*T^3/4 + a[7]*T^4/5 + a[8]*iT
    return cpR, hRT
end

"Molar C_p°(T) (J mol⁻¹ K⁻¹) and H°(T) (J mol⁻¹) on the NASA scale."
function nasa_Cp_H_molar(tab::NASA9, s::Int, T::Real)
    cpR, hRT = nasa_cp_h(tab, s, T)
    return tab.R * cpR, tab.R * T * hRT
end

# ------------------------------------------------------------------------------------------------------------------------
# The thermodynamic model used by every term (guide §4.10: one description, used everywhere). PROPS_CP = :nasa is the
# model; :comsol_ratio is a diagnostic (guide §5.2): for each species the ratio C_p^COMSOL/C_p^NASA at the reference's two
# tabulated temperatures (its Tables 1–2, data/tables/comsol_cp_table2.csv), linear in T between them and constant outside,
# multiplies c_p; h_i^C(T) = h_i^NASA(T_ref) + ∫_{T_ref}^{T} c_p,i^C dT′ by Gauss–Legendre quadrature on each smooth
# sub-interval (split at the two table temperatures and at the NASA common point, where the integrand has kinks; F0-5).

struct Thermo
    nasa::NASA9
    mode::Symbol                         # :nasa | :comsol_ratio
    Tref::Float64                        # 298.15 K (row T_ref_formation)
    ratio_T::NTuple{2,Float64}           # the reference's table temperatures (from the table's column names)
    ratio::Vector{NTuple{2,Float64}}     # C_p^COMSOL/C_p^NASA at ratio_T, per species
    comsol_cp::Vector{NTuple{2,Float64}} # the reference's C_p (J mol⁻¹ K⁻¹) at ratio_T
    comsol_dHf::Vector{Float64}          # the reference's Δ_fH° (J mol⁻¹)
    gl_x::Vector{Float64}                # Gauss–Legendre nodes on [−1, 1]
    gl_w::Vector{Float64}                # and weights
    href::Vector{Float64}                # h_i^NASA(T_ref), J kg⁻¹
end

"Gauss–Legendre nodes and weights on [−1, 1] (Golub–Welsch: eigen-decomposition of the Jacobi matrix)."
function gauss_legendre(n::Int)
    n >= 1 || error("gauss_legendre: n ≥ 1")
    n == 1 && return [0.0], [2.0]
    off = [k / sqrt(4k^2 - 1) for k in 1:n-1]
    E = eigen(SymTridiagonal(zeros(n), off))
    x = E.values
    w = 2 .* E.vectors[1, :] .^ 2
    p = sortperm(x)
    return x[p], w[p]
end

"Read the reference's Tables 1–2 (data/tables/comsol_cp_table2.csv); the temperatures come from the column names."
function read_comsol_cp_table(path::AbstractString)
    header, rows, _ = read_csv(path)
    cpcols = [k for k in eachindex(header) if occursin(r"^cp\d+_J_molK$", header[k])]
    length(cpcols) == 2 || error("comsol_cp_table2.csv: expected two cp columns, found $(header[cpcols])")
    Ts = Tuple(parse(Float64, match(r"^cp(\d+)_J_molK$", header[k]).captures[1]) for k in cpcols)
    cs, ch = column(header, "species"), column(header, "dHf298_kJ_mol")
    cp = Vector{NTuple{2,Float64}}(undef, NSPECIES); dHf = fill(NaN, NSPECIES); seen = falses(NSPECIES)
    raw = Dict{Symbol,Vector{String}}()
    for f in rows
        s = species_index(Symbol(strip(f[cs])))
        cp[s] = (parse(Float64, f[cpcols[1]]), parse(Float64, f[cpcols[2]]))
        dHf[s] = parse(Float64, f[ch]) * KJ_TO_J
        seen[s] = true
        raw[SPECIES[s]] = f
    end
    all(seen) || error("comsol_cp_table2.csv: species missing")
    return (T = Ts, cp = cp, dHf = dHf, header = header, raw = raw)
end

"""
    Thermo(P::Params; mode = :nasa)

Builds the thermodynamic model from data/tables/nasa9_coefficients.csv and data/tables/comsol_cp_table2.csv.
"""
function Thermo(P::Params; mode::Symbol = :nasa)
    mode in SWITCH_REGISTRY.PROPS_CP.values || error("PROPS_CP = $mode not built")
    nasa = read_nasa9(joinpath(P.datadir, "tables", "nasa9_coefficients.csv"), P.R_NASA)
    ct = read_comsol_cp_table(joinpath(P.datadir, "tables", "comsol_cp_table2.csv"))
    ratio = [(ct.cp[s][1] / nasa_Cp_H_molar(nasa, s, ct.T[1])[1], ct.cp[s][2] / nasa_Cp_H_molar(nasa, s, ct.T[2])[1])
             for s in 1:NSPECIES]
    x, w = gauss_legendre(Int(P.cp_ratio_gl_n))
    href = [nasa_Cp_H_molar(nasa, s, P.T_ref_formation)[2] / nasa.M[s] for s in 1:NSPECIES]
    return Thermo(nasa, mode, P.T_ref_formation, ct.T, ratio, ct.cp, ct.dHf, x, w, href)
end

with_mode(th::Thermo, mode::Symbol) =
    Thermo(th.nasa, mode, th.Tref, th.ratio_T, th.ratio, th.comsol_cp, th.comsol_dHf, th.gl_x, th.gl_w, th.href)

"The :comsol_ratio factor of species s at T: linear between the table temperatures, constant outside."
function cp_ratio(th::Thermo, s::Int, T::Real)
    T1, T2 = th.ratio_T
    r1, r2 = th.ratio[s]
    Tv = ForwardDiff.value(T)
    Tv <= T1 && return one(T) * r1
    Tv >= T2 && return one(T) * r2
    return r1 + (r2 - r1) * (T - T1) / (T2 - T1)
end

"Species specific heat c_p,i (J kg⁻¹ K⁻¹)."
function cp_species(th::Thermo, s::Int, T::Real)
    cpR, _ = nasa_cp_h(th.nasa, s, T)
    c = th.nasa.R * cpR / th.nasa.M[s]
    return th.mode === :nasa ? c : cp_ratio(th, s, T) * c
end

"Species enthalpy h_i (J kg⁻¹), including the enthalpy of formation."
function h_species(th::Thermo, s::Int, T::Real)
    if th.mode === :nasa
        _, hRT = nasa_cp_h(th.nasa, s, T)
        return th.nasa.R * T * hRT / th.nasa.M[s]
    end
    # :comsol_ratio: h(T_ref) + ∫ c_p^C over the smooth sub-intervals between T_ref and T
    Tv = ForwardDiff.value(T)
    lo, hi = minmax(th.Tref, Tv)
    brk = sort([b for b in (th.ratio_T[1], th.nasa.Tmid[s], th.ratio_T[2]) if lo < b < hi]; rev = Tv < th.Tref)
    # the sub-interval ends T_ref, brk..., T without an Any array (2026-11-19: Any[T_ref; brk; T] made h_species return Any for
    # every mode, and every energy term of the residual a runtime dispatch); the same arithmetic
    nb = length(brk)
    acc = zero(T) + th.href[s]
    for k in 1:nb+1
        a = k == 1 ? th.Tref : brk[k-1]
        b = k <= nb ? brk[k] : T
        mid = (a + b) / 2; half = (b - a) / 2
        for q in eachindex(th.gl_x)
            acc += half * th.gl_w[q] * cp_species(th, s, mid + half * th.gl_x[q])
        end
    end
    return acc
end

"Mixture c_p = Σ Y_i c_p,i (J kg⁻¹ K⁻¹); Y has the six mass fractions in species order."
function cp_mix(th::Thermo, Y::AbstractVector, T::Real)
    acc = zero(promote_type(eltype(Y), typeof(T)))
    for s in 1:NSPECIES
        acc += Y[s] * cp_species(th, s, T)
    end
    return acc
end

"Mixture enthalpy h = Σ Y_i h_i(T) (J kg⁻¹)."
function h_mix(th::Thermo, Y::AbstractVector, T::Real)
    acc = zero(promote_type(eltype(Y), typeof(T)))
    for s in 1:NSPECIES
        acc += Y[s] * h_species(th, s, T)
    end
    return acc
end

"Mixture h at T from one NASA interval (`:lo` or `:hi`), in the arithmetic of h_species/h_mix; also Σ|Y_i h_i|."
function h_mix_interval(th::Thermo, Y::AbstractVector, T::Float64, interval::Symbol)
    acc = 0.0; mag = 0.0
    for s in 1:NSPECIES
        hRT = nasa_cp_h_interval(th.nasa, s, T, interval)[2]
        t = Y[s] * (th.nasa.R * T * hRT / th.nasa.M[s])
        acc += t; mag += abs(t)
    end
    return acc, mag
end

"""
    T_from_h(th, Y, h; T0, maxit, tol) -> (T, iterations)

Newton on h(T, Y) − h = 0 with c_p as the derivative, from T0 (row Th_T0), at most `maxit` iterations (Th_maxit), to a
relative step ≤ tol (Th_tol) (guide §4.6). The iteration runs on Float64 values; derivatives with respect to Y and h (Duals)
come from one Newton correction at the converged value (implicit-function theorem), so AD through the inversion is exact.

The NASA fits of two intervals agree at their common point only to the printed digits (h jumps by 1e-10–2e-9 relative at
1000 K, measured in Stage 0), so h(T) has a gap there. A target inside the gap has no exact root: Newton would oscillate
across the switch by ~1e-6 K forever. When an iterate crosses the switch and the target lies between the two intervals'
values there, the switch temperature is returned (error ≤ gap/c_p ~ 1e-6 K; finding F0-7).
"""
function T_from_h(th::Thermo, Y::AbstractVector, h::Real; T0::Real, maxit::Integer, tol::Real)
    Yv = ForwardDiff.value.(Y); hv = ForwardDiff.value(h)
    Tm = th.nasa.Tmid[1]
    all(==(Tm), th.nasa.Tmid) || error("T_from_h: the gap rule assumes one common interval point for all species")
    T = Float64(ForwardDiff.value(T0))
    iters = 0; conv = false
    for it in 1:maxit
        iters = it
        dT = (h_mix(th, Yv, T) - hv) / cp_mix(th, Yv, T)
        Tn = T - dT
        if th.mode === :nasa && Tn != T && (T - Tm) * (Tn - Tm) <= 0
            hl, mag = h_mix_interval(th, Yv, Tm, :lo)
            hh, _ = h_mix_interval(th, Yv, Tm, :hi)
            slack = 8 * eps(Float64) * mag                    # round-off of the sums (the target is computed the same way)
            if min(hl, hh) - slack <= hv <= max(hl, hh) + slack
                T = Tm; conv = true; break
            end
        end
        T = Tn
        if abs(dT) <= tol * abs(T)
            conv = true; break
        end
    end
    conv || error("T_from_h: no convergence in $maxit iterations (h = $hv)")
    ElT = promote_type(eltype(Y), typeof(h))
    ElT === Float64 && return T, iters
    corr = (h_mix(th, Y, T) - h) / cp_mix(th, Y, T)          # value ≈ 0; its partials give dT = −∂(h(T,Y) − h)/c_p
    return T - (corr - ForwardDiff.value(corr)), iters
end

T_from_h(th::Thermo, P::Params, Y::AbstractVector, h::Real) =
    T_from_h(th, Y, h; T0 = P.Th_T0, maxit = Int(P.Th_maxit), tol = P.Th_tol)
