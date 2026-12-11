# The 1D electrochemical cell of Stage 1 (negative | separator | positive, foils as boundary faces): parameters,
# meshes and the vertex-centred finite-volume (CVFE) layout. Every value comes from data/parameters.csv (params.jl)
# or, under a register switch, from data/register_alternatives.csv (guide section 29.6).

struct Electrode
    name::Symbol
    L::Float64          # coating thickness (m)
    epsl::Float64       # electrolyte (plasticized-electrolyte) fraction
    epss::Float64       # active-solid fraction
    fl::Float64         # transport factor on kappa and D: epsl^brugg (user-defined in the reference)
    sigma::Float64      # solid conductivity, no porosity correction (S/m)
    rp::Float64         # particle radius (m)
    Ds::Float64         # solid diffusivity (m^2/s)
    csmax::Float64      # maximum concentration (mol/m^3)
    cs0::Float64        # initial concentration (mol/m^3)
    k::Float64          # rate constant k_neg / k_pos as COMSOL evaluated it
    aa::Float64         # anodic transfer coefficient
    ac::Float64         # cathodic transfer coefficient
    xwin::Float64       # kinetic window width (xpolsoc)
    av::Float64         # 3 epss / rp (particle-based area)
end

struct Cell1D
    neg::Electrode
    pos::Electrode
    Lsep::Float64
    epsl_sep::Float64
    f_sep::Float64      # epsl^1.5 (COMSOL Bruggeman option)
    Dl::Float64         # electrolyte salt diffusivity (m^2/s)
    tplus::Float64
    fcl::Float64        # d ln f / d ln c
    cl_ref::Float64     # kinetic reference concentration
    cl0::Float64        # initial electrolyte concentration
    T::Float64          # temperature (Stage 1: the initial temperature, fixed)
    cl_kin_floor::Float64   # max(1 mol/m^3, c_l) in the anodic factor
    cl_cath::Float64        # min(c_l / 1 mol/m^3, 1) on the cathodic term
    i1c::Float64        # 1C current density on the paired positive area (A/m^2)
    A_pos::Float64      # paired positive-coating area V_intop3 / L_pos (m^2)
    Vmin::Float64
    Vmax::Float64
    i_cut::Float64      # CV end: |i| <= i1c / 20
    t_rest::Float64     # rest duration setting (s)
    tb::Tables
    kscale::Float64     # transport multiplier on kappa (cross-check only: the single-particle limit; 1 by default)
    sw::Dict{Symbol,Any}
    th::Any             # ThermalLumped (Stage 2, THERMAL = true) or nothing (isothermal at T)
end

"""Stage 2: one temperature for the whole cell (guide 14.4). Heat capacity of every domain of the cell from the
decoded volumes (data/thermal_lumped.csv) and the properties of the reference (data/parameters.csv): the layer
values of Heat Transfer in Solids (solid2 separator and roll cores, solid3 negative, solid4 positive), copper and
aluminium for the foils, tabs and connectors, steel, rubber, and air with its temperature-dependent density and
heat capacity; convection h (T - T_ext) over the boundaries of Heat Flux 1 that are not in contact.
Heat-source options (guide 4.7, 28.5): mixing (:approx | :none), etherm_sign (+1 the reference's E_eq + T dE/dT,
-1 the documented E_eq - T dE/dT; A22, R4), mix_pos (true | false; A23)."""
struct ThermalLumped
    C_const::Float64            # sum of rho c_p V over every non-air domain (J/K)
    V_air::Float64
    air_cp::Vector{Float64}     # c_p(T) = sum air_cp[k+1] T^k (J/(kg K)), valid air_cp_range
    air_cp_range::Tuple{Float64,Float64}
    air_rho_num::Float64        # rho = air_rho_num / T: pA * M / R
    hA::Float64                 # h * A_ext (W/K)
    T_ext::Float64
    mixing::Symbol
    etherm_sign::Int
    mix_pos::Bool
    parts::Vector{Pair{String,Float64}}   # rho c_p V per role at T_ext, for the report
end

air_cp(th::ThermalLumped, T) = sum(th.air_cp[k] * T^(k - 1) for k in eachindex(th.air_cp))
heat_capacity(th::ThermalLumped, T) = th.C_const + th.V_air * th.air_rho_num / T * air_cp(th, T)

# MIXING_HEAT default :approx (the user's decision of 14 October 2026, guide A27): the reference's own setting
# (UseApproximateHeatOfMixing = 1), and the COMSOL 6.4 solve behind R1 has it; the temperature targets that had argued
# against it (13 October) come from an earlier solve without it. :none is the labelled switch (the Stage 2-4 gate runs).
function build_thermal(pt::ParamTable; MIXING_HEAT = :approx, ETHERM_SIGN = :reference, MIX_POS = :on)
    g(id) = pval(pt, id)
    _, rows = read_csv_dicts(datapath("thermal_lumped.csv"))
    d = Dict(r["quantity"] => parse(Float64, r["value"]) for r in rows)
    rc(rho, cp) = g(rho) * g(cp)
    props = Dict("neg" => rc("ht/solid3:rho", "ht/solid3:Cp"), "pos" => rc("ht/solid4:rho", "ht/solid4:Cp"),
                 "sep" => rc("ht/solid2:rho", "ht/solid2:Cp"), "roll_core_sep" => rc("ht/solid2:rho", "ht/solid2:Cp"),
                 "neg_cc_foil" => rc("mat6/def:density", "mat6/def:heatcapacity"),
                 "neg_tab" => rc("mat6/def:density", "mat6/def:heatcapacity"),
                 "neg_connector" => rc("mat6/def:density", "mat6/def:heatcapacity"),
                 "pos_cc_foil" => rc("mat5/def:density", "mat5/def:heatcapacity"),
                 "pos_tab" => rc("mat5/def:density", "mat5/def:heatcapacity"),
                 "pos_connector" => rc("mat5/def:density", "mat5/def:heatcapacity"),
                 "steel" => rc("mat9/def:density", "mat9/def:heatcapacity"),
                 "rubber" => rc("mat10/def:density", "mat10/def:heatcapacity"))
    roles = [k[8:end] for k in keys(d) if startswith(k, "volume_")]
    for r in roles
        (r == "air" || haskey(props, r)) || error("no heat capacity for domain role $r")
    end
    parts = [r => props[r] * d["volume_" * r] for r in sort(roles) if r != "air"]
    # air: c_p(T) polynomial and rho = pA * M / (R T) as stored (mat8)
    cpx = pexpr(pt, "mat8/def:heatcapacity")
    coef = zeros(5)
    for m in eachmatch(r"([+-]?\s*[0-9.]+(?:E[+-]?[0-9]+)?)(?:\*T\^([0-9]))?", replace(cpx, " " => ""))
        k = m[2] === nothing ? 0 : parse(Int, m[2])
        coef[k+1] += parse(Float64, replace(m[1], " " => ""))
    end
    rng = match(r"valid ([0-9.]+)-([0-9.]+) K", pt.rows["mat8/def:heatcapacity"]["description"])
    mrho = match(r"pA\*([0-9.]+)/R_const", pexpr(pt, "mat8/def:density"))
    rho_num = g("ht/solid1:minput_pressure") * parse(Float64, mrho[1]) / R_CONST
    T_ext = g("ht/hf1:Text")
    th = ThermalLumped(sum(last, parts), d["volume_air"], coef, (parse(Float64, rng[1]), parse(Float64, rng[2])),
                       rho_num, g("ht/hf1:h") * d["area_convective"], T_ext, MIXING_HEAT,
                       ETHERM_SIGN === :reference ? 1 : ETHERM_SIGN === :documented ? -1 : error("ETHERM_SIGN"),
                       MIX_POS === :on, vcat(parts, ["air" => d["volume_air"] * rho_num / T_ext * 0.0]))
    th.parts[end] = "air" => d["volume_air"] * rho_num / T_ext * air_cp(th, T_ext)
    return th
end

"Parse the single number in an expression such as 'Qcell/3600[s]/20' after the given prefix pattern."
function expr_number(e::AbstractString, rx::Regex)
    m = match(rx, e); m === nothing && error("cannot parse '$e' with $rx")
    return parse(Float64, m[1])
end

"""Build the Stage-1 cell. Defaults are the reference's values; each keyword is a labelled switch (guide 22, 29.6):
INIT_CL (:reference | :doyle96 = 2000), SEP_MODEL (:reference | :doyle96), SIGMA_POS (:reference |
:doyle96_effective), RP_POS (:reference | :doyle96), OCP_POS (:table | :doyle96_B1), SPLINE_BC (:notaknot |
:natural, A5), EEQ_POS_EXTRAP (:linear | :constant), SALT_FORM (:flux | :substituted)."""
function build_cell(pt::ParamTable = load_param_table(); INIT_CL = :reference, SEP_MODEL = :reference,
                    SIGMA_POS = :reference, RP_POS = :reference, OCP_POS = :table, SPLINE_BC = :notaknot,
                    EEQ_POS_EXTRAP = :linear, SALT_FORM = :flux, TRANSPORT_SCALE = 1.0, THERMAL = false,
                    MIXING_HEAT = :approx, ETHERM_SIGN = :reference, MIX_POS = :on, DUDT_NEG = :reference)
    g(id) = pval(pt, id)
    brugg = g("P.brugg")
    for (id, want) in (("liion2/pce1:fl", "epsl_neg^brugg"), ("liion2/pce1:fDl", "epsl_neg^brugg"),
                       ("liion2/pce2:fl", "epsl_pos^brugg"), ("liion2/pce2:fDl", "epsl_pos^brugg"))
        pexpr(pt, id) == want || error("$id is '$(pexpr(pt, id))', expected '$want'")
    end
    tb = load_tables(pt; spline_bc = SPLINE_BC, ocp_pos = OCP_POS, eeq_pos_extrap = EEQ_POS_EXTRAP)
    ts = TRANSPORT_SCALE
    mk(name, L, el, es, sig, rp, Ds, cmax, c0, k, node) = Electrode(name, L, el, es, el^brugg, ts * sig, rp, Ds, cmax, c0, k,
        g("liion2/$node/per1:alphaa"), g("liion2/$node/per1:alphac"), g("liion2/$node/per1:xpolsoc"), 3es / rp)
    neg = mk(:neg, g("P.L_neg"), g("P.epsl_neg"), g("P.epss_neg"), g("P.Ks_neg"), g("P.rp_neg"), g("P.Ds_neg"),
             g("P.csmax_neg"), g("P.cs0_neg"), g("P.k_neg"), "pce1")
    rp_pos = RP_POS === :reference ? g("P.rp_pos") : aval(pt, "R5.rp_pos")
    sig_pos = SIGMA_POS === :reference ? g("mat7/def:electricconductivity") : aval(pt, "R3.sigma_pos")
    pos = mk(:pos, g("P.L_pos"), g("P.epsl_pos"), g("P.epss_pos"), sig_pos, rp_pos, g("P.Ds_pos"),
             g("mat7/ElectrodePotential:cEeqref"), g("P.cs0_pos"), g("P.k_pos"), "pce2")
    epsl_sep = SEP_MODEL === :reference ? g("liion2/sep1:epsl") : aval(pt, "R2.sep_epsl")
    f_sep = epsl_sep^g("report:sep_bruggeman_exponent")
    cl0 = INIT_CL === :reference ? g("liion2/init1:cl2") : aval(pt, "R1.cl0")
    ccap, dsoc = qcell_numbers(pt)
    t1c = expr_number(pexpr(pt, "liion2/cdc1:Ich"), r"Qcell/([0-9.]+)\[s\]")
    ncut = expr_number(pexpr(pt, "liion2/cdc1:iupper"), r"Qcell/[0-9.]+\[s\]/([0-9.]+)")
    i1c = ccap * dsoc * F_CONST * pos.epss * pos.L / t1c          # Qcell / (3600 s A_pos), A_pos = V_intop3 / L_pos
    _, grows = read_csv_dicts(datapath("geometry.csv"))
    V_intop3 = parse(Float64, only(r for r in grows if startswith(r["quantity"], "positive electrode volume in intop3"))["value"])
    pval(pt, "liion2/cdc1:trech") == pval(pt, "liion2/cdc1:tredch") || error("rest settings differ")
    sw = Dict{Symbol,Any}(:INIT_CL => INIT_CL, :SEP_MODEL => SEP_MODEL, :SIGMA_POS => SIGMA_POS, :RP_POS => RP_POS,
                          :OCP_POS => OCP_POS, :SPLINE_BC => SPLINE_BC, :EEQ_POS_EXTRAP => EEQ_POS_EXTRAP,
                          :SALT_FORM => SALT_FORM, :TRANSPORT_SCALE => TRANSPORT_SCALE, :THERMAL => THERMAL,
                          :MIXING_HEAT => MIXING_HEAT, :ETHERM_SIGN => ETHERM_SIGN, :MIX_POS => MIX_POS, :DUDT_NEG => DUDT_NEG)
    th = THERMAL ? build_thermal(pt; MIXING_HEAT, ETHERM_SIGN, MIX_POS) : nothing
    DUDT_NEG === :reference || (tb = with_dudt_neg(tb, pt))
    return Cell1D(neg, pos, g("P.L_sep"), epsl_sep, f_sep, ts * g("mat4/def:diffusion"), g("mat4/SpeciesProperties:transpNum"),
                  g("mat4/SpeciesProperties:fcl"), g("P.cl_ref"), cl0, g("ht/init1:Tinit"),
                  g("report:kin_cl_floor"), g("report:kin_cl_cathodic"), i1c, V_intop3 / pos.L,
                  g("liion2/cdc1:Vmin"), g("liion2/cdc1:Vmax"), i1c / ncut, g("liion2/cdc1:trech"), tb, ts, sw, th)
end

"The same cell with the 1C current density scaled (cross-checks at low rate)."
with_current(c::Cell1D, f::Float64) = Cell1D(c.neg, c.pos, c.Lsep, c.epsl_sep, c.f_sep, c.Dl, c.tplus, c.fcl, c.cl_ref, c.cl0, c.T,
    c.cl_kin_floor, c.cl_cath, f * c.i1c, c.A_pos, c.Vmin, c.Vmax, f * c.i_cut, c.t_rest, c.tb, c.kscale,
    merge(c.sw, Dict{Symbol,Any}(:CURRENT_FACTOR => f)), c.th)

eeq(cell::Cell1D, el::Electrode, θ, T = cell.T) = el.name === :neg ? Eeq_neg(cell.tb, θ, T) : Eeq_pos(cell.tb, θ, T)
"Entropic coefficient dE_eq/dT (V/K): 0 in the negative (user-defined in the reference; R7 switch), the table in the positive."
dEeqdT(cell::Cell1D, el::Electrode, θ) = el.name === :neg ? dEdT_neg(cell.tb, θ) : dEdT_pos(cell.tb, θ)

"""Local current density of the reference's 'lithium insertion' kinetics with its first-order extrapolation outside
the window (model report variables i0_ref, ilocmid, iloclow, ilochigh, cl_wrap2, cl_wrap3; guide 4.4, 28.3).
θ = c_s,surf / c_s,max. Branches are chosen on values; E_eq at the window edges is a constant (nojac)."""
function iloc(cell::Cell1D, el::Electrode, θ, cl, ϕs, ϕl, T = cell.T)
    f = F_CONST / (R_CONST * T)
    aa, ac = el.aa, el.ac
    i0ref = F_CONST * el.k * (0.5 * el.csmax)^(aa + ac)
    clv = ForwardDiff.value(cl)
    w2 = (clv > cell.cl_kin_floor ? cl : zero(cl) + cell.cl_kin_floor) / cell.cl_ref
    w3 = clv < eps(Float64) ? zero(cl) + eps(Float64) : (clv > cell.cl_cath ? zero(cl) + 1.0 : cl / cell.cl_cath)
    θv = ForwardDiff.value(θ)
    xl = el.xwin; xh = 1 - el.xwin
    if θv <= xl || θv >= xh
        xr = θv <= xl ? xl : xh
        Er = eeq(cell, el, xr, ForwardDiff.value(T))              # nojac(subst(Eeq, cs, cs_ref)): no derivative
        η = ϕs - ϕl - Er
        pre = i0ref * (2 * (1 - xr))^aa * (2 * xr)^ac * w2^aa
        return pre * (θ / xr * exp(aa * f * η) - w3 * (1 - θ) / (1 - xr) * exp(-ac * f * η)), η
    end
    η = ϕs - ϕl - eeq(cell, el, θ, T)
    return i0ref * (2 * (1 - θ))^aa * (2 * θ)^ac * w2^aa * (exp(aa * f * η) - w3 * exp(-ac * f * η)), η
end

# ------------------------------------------------------------------------------------------------ meshes
"Element widths of a line of length L with N elements, finer at both ends; q = largest / smallest width."
function graded_two_sided(N::Int, L::Float64, q::Float64)
    N == 1 && return [L]
    nh = cld(N, 2)
    r = nh > 1 ? q^(1 / (nh - 1)) : 1.0
    w = [r^min(i - 1, N - i) for i in 1:N]
    return w .* (L / sum(w))
end

"Particle vertices in X = r/r_p: the reference's cube-root distribution, X_k = (k/N)^(1/3)."
particle_nodes(N::Int) = [(k / N)^(1 / 3) for k in 0:N]

"""Lumped (row-sum) particle mass M_k = ∫ X² φ_k dX and the element coefficients A_e = ∫ X² dX / h_e of linear
elements on the X nodes: the vertex-centred finite volumes in the particle (exact conservation of ∫ X² c dX)."""
function particle_fv(X::Vector{Float64})
    N = length(X) - 1; M = zeros(N + 1); A = zeros(N); h = diff(X)
    for e in 1:N
        a, b = X[e], X[e+1]
        Ib = ((b^4 - a^4) / 4 - a * (b^3 - a^3) / 3) / h[e]          # ∫ X² (X - a)/h dX
        It = (b^3 - a^3) / 3
        M[e] += It - Ib; M[e+1] += Ib
        A[e] = It / h[e]
    end
    return M, A, h
end

struct Mesh1D
    x::Vector{Float64}          # nodes
    h::Vector{Float64}          # element widths
    reg::Vector{Int}            # element region: 1 negative, 2 separator, 3 positive
    nn::Int
    elec::Vector{Int}           # node electrode: 0 none, 1 negative, 2 positive
    Vl::Vector{Float64}         # electrolyte storage weight Σ ε_l h/2
    Ved::Vector{Float64}        # electrode half-element length Σ h/2 over electrode elements
    X::NTuple{2,Vector{Float64}}
    Mr::NTuple{2,Vector{Float64}}
    Ar::NTuple{2,Vector{Float64}}
    hr::NTuple{2,Vector{Float64}}
    spec::NamedTuple
end

function build_mesh(cell::Cell1D; Nneg = 12, Nsep = 2, Npos = 12, qneg = 1.0, qpos = 1.0, Nr_neg = 10, Nr_pos = 10)
    w = vcat(graded_two_sided(Nneg, cell.neg.L, qneg), fill(cell.Lsep / Nsep, Nsep), graded_two_sided(Npos, cell.pos.L, qpos))
    reg = vcat(fill(1, Nneg), fill(2, Nsep), fill(3, Npos))
    x = [0.0; cumsum(w)]
    nn = length(x)
    elec = zeros(Int, nn); Vl = zeros(nn); Ved = zeros(nn)
    eps_r = (cell.neg.epsl, cell.epsl_sep, cell.pos.epsl)
    for e in 1:nn-1
        for i in (e, e + 1)
            Vl[i] += eps_r[reg[e]] * w[e] / 2
            if reg[e] != 2
                Ved[i] += w[e] / 2
                elec[i] = reg[e] == 1 ? 1 : 2
            end
        end
    end
    Xn, Xp = particle_nodes(Nr_neg), particle_nodes(Nr_pos)
    Mn, An, hn = particle_fv(Xn); Mp, Ap, hp = particle_fv(Xp)
    return Mesh1D(x, w, reg, nn, elec, Vl, Ved, (Xn, Xp), (Mn, Mp), (An, Ap), (hn, hp),
                  (Nneg = Nneg, Nsep = Nsep, Npos = Npos, qneg = qneg, qpos = qpos, Nr_neg = Nr_neg, Nr_pos = Nr_pos))
end

electrode(cell::Cell1D, k::Int) = k == 1 ? cell.neg : cell.pos
region_f(cell::Cell1D, r::Int) = r == 1 ? cell.neg.fl : r == 2 ? cell.f_sep : cell.pos.fl

# ------------------------------------------------------------------------------------------------ layout
"""Unknowns per node: electrolyte (ln c_l or c_l, φ_l) everywhere; φ_s at electrode nodes except the grounded
negative-foil node 1; the particle stoichiometries θ_k = c_s,k / c_s,max (k = 0..N_r) at electrode nodes; then the
applied current density i_app (A/m², positive on charge). Block ids: 1 c, 2 φ_l, 3 φ_s, 4 θ, 5 i_app."""
struct Layout
    c::Vector{Int}
    phil::Vector{Int}
    phis::Vector{Int}
    th::Vector{UnitRange{Int}}
    iapp::Int
    T::Int                      # the cell temperature (Stage 2, lumped); 0 when isothermal
    n::Int
    diff::Vector{Int}           # differential unknowns (c, θ, and T), in storage order
    block::Vector{Int}
end

function build_layout(m::Mesh1D; thermal::Bool = false)
    c = zeros(Int, m.nn); phil = zeros(Int, m.nn); phis = zeros(Int, m.nn); th = [1:0 for _ in 1:m.nn]
    k = 0; block = Int[]
    for i in 1:m.nn
        c[i] = (k += 1); push!(block, 1)
        phil[i] = (k += 1); push!(block, 2)
        if m.elec[i] > 0
            if i > 1
                phis[i] = (k += 1); push!(block, 3)
            end
            nr = length(m.X[m.elec[i]])
            th[i] = (k + 1):(k + nr); k += nr; append!(block, fill(4, nr))
        end
    end
    iapp = (k += 1); push!(block, 5)
    T = thermal ? (k += 1) : 0
    thermal && push!(block, 6)
    diff = Int[]
    for i in 1:m.nn
        push!(diff, c[i]); append!(diff, th[i])
    end
    thermal && push!(diff, T)
    return Layout(c, phil, phis, th, iapp, T, k, diff, block)
end

# ------------------------------------------------------------------------------------------------ protocol
@enum Mode CC_DCH OC_DCH CC_CH CV_CH OC_CH DONE
const MODE_NAMES = Dict(CC_DCH => "CC discharge", OC_DCH => "rest after discharge", CC_CH => "CC charge",
                        CV_CH => "CV charge", OC_CH => "rest after charge", DONE => "done")
next_mode(m::Mode) = m == CC_DCH ? OC_DCH : m == OC_DCH ? CC_CH : m == CC_CH ? CV_CH : m == CV_CH ? OC_CH : DONE

"Mode row (guide 7.2): the prescribed equation of the mode, in A/m² or V."
function mode_residual(cell::Cell1D, mode::Mode, E, i)
    mode == CC_DCH && return i + cell.i1c
    mode == CC_CH && return i - cell.i1c
    mode == CV_CH && return E - cell.Vmax
    return i
end

"Event value; a sign change from + to − ends the mode (rests end on their timers)."
function event_value(cell::Cell1D, mode::Mode, E, i)
    mode == CC_DCH && return E - cell.Vmin
    mode == CC_CH && return cell.Vmax - E
    mode == CV_CH && return abs(i) - cell.i_cut
    return 1.0
end
