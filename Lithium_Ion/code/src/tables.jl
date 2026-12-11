# Material tables (data/tables/*.csv) as AD-safe interpolants with the reference's interpolation and extrapolation
# rules, and an evaluation counter outside each table's range (the extrapolation never acts silently, guide section 5).
#
# COMSOL's rules (Reference Manual, "Interpolation" function page; COMSOL 6.2 documentation, doc.comsol.com,
# comsol_ref_definitions.19.056; read 2026-10-13):
#   Linear (default): piecewise linear.  Piecewise cubic: "piecewise-cubic Hermite polynomial with continuous first
#   derivatives. It preserves the shape of the data and respects monotonicity" (implemented as the shape-preserving
#   PCHIP of Fritsch & Butland, the MATLAB/SciPy form).  Cubic spline: C2 piecewise cubic (end conditions not stated:
#   ambiguity A5; natural and not-a-knot are options).
#   Extrapolation Constant (default): "the value from the closest point inside the grid". Linear: "linear outside the
#   grid with a continuous function value and continuous first derivative at the boundary". Nearest function:
#   "evaluates the polynomial from the closest grid point" (the end cubic continued).

using ForwardDiff

mutable struct Table1D
    name::String
    x::Vector{Float64}
    y::Vector{Float64}
    m::Vector{Float64}          # node slopes of the Hermite form (pchip, spline); empty for linear
    kind::Symbol                # :linear, :pchip, :spline
    extrap::Symbol              # :constant, :linear, :nearest_function
    @atomic nout::Int           # evaluations outside [x[1], x[end]] (atomic: the 3D assembly is threaded)
end

"Read a two-column table from data/tables/<file> (comment lines start with #)."
function read_table(file::AbstractString)
    lines = [l for l in eachline(datapath("tables", file)) if !isempty(strip(l)) && !startswith(l, "#")]
    x = Float64[]; y = Float64[]
    for l in lines[2:end]                       # first line is the column header
        a, b = split(l, ',')
        push!(x, parse(Float64, a)); push!(y, parse(Float64, b))
    end
    issorted(x) || error("$file: x not increasing")
    return x, y
end

"Shape-preserving piecewise-cubic Hermite slopes (Fritsch-Butland weighted harmonic mean; three-point ends)."
function pchip_slopes(x::Vector{Float64}, y::Vector{Float64})
    n = length(x); h = diff(x); d = diff(y) ./ h; m = zeros(n)
    n == 2 && return fill(d[1], 2)
    for k in 2:n-1
        if d[k-1] * d[k] <= 0
            m[k] = 0.0
        else
            w1 = 2h[k] + h[k-1]; w2 = h[k] + 2h[k-1]
            m[k] = (w1 + w2) / (w1 / d[k-1] + w2 / d[k])
        end
    end
    endslope(h0, h1, d0, d1) = begin
        s = ((2h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if sign(s) != sign(d0)
            0.0
        elseif sign(d0) != sign(d1) && abs(s) > 3abs(d0)
            3d0
        else
            s
        end
    end
    m[1] = endslope(h[1], h[2], d[1], d[2])
    m[n] = endslope(h[n-1], h[n-2], d[n-1], d[n-2])
    return m
end

"Slopes of the C2 cubic spline (end condition :natural or :notaknot), for the exact Hermite representation."
function spline_slopes(x::Vector{Float64}, y::Vector{Float64}, bc::Symbol)
    n = length(x); h = diff(x); d = diff(y) ./ h
    A = zeros(n, n); b = zeros(n)
    for i in 2:n-1
        A[i, i-1] = h[i-1]; A[i, i] = 2(h[i-1] + h[i]); A[i, i+1] = h[i]
        b[i] = 6(d[i] - d[i-1])
    end
    if bc === :natural
        A[1, 1] = 1.0; A[n, n] = 1.0
    elseif bc === :notaknot
        A[1, 1] = h[2]; A[1, 2] = -(h[1] + h[2]); A[1, 3] = h[1]
        A[n, n-2] = h[n-1]; A[n, n-1] = -(h[n-2] + h[n-1]); A[n, n] = h[n-2]
    else
        error("spline end condition $bc")
    end
    M = A \ b                                   # second derivatives at the nodes
    m = zeros(n)
    for i in 1:n-1
        m[i] = d[i] - h[i] * (2M[i] + M[i+1]) / 6
    end
    m[n] = d[n-1] + h[n-1] * (M[n-1] + 2M[n]) / 6
    return m
end

function make_table(name, file; kind::Symbol, extrap::Symbol, spline_bc::Symbol = :notaknot)
    x, y = read_table(file)
    m = kind === :pchip ? pchip_slopes(x, y) : kind === :spline ? spline_slopes(x, y, spline_bc) : Float64[]
    return Table1D(name, x, y, m, kind, extrap, 0)
end

@inline function hermite(t::Table1D, i::Int, x)
    h = t.x[i+1] - t.x[i]
    s = (x - t.x[i]) / h                         # Dual arithmetic from here on
    h00 = (1 + 2s) * (1 - s)^2; h10 = s * (1 - s)^2
    h01 = s^2 * (3 - 2s);       h11 = s^2 * (s - 1)
    return h00 * t.y[i] + h10 * h * t.m[i] + h01 * t.y[i+1] + h11 * h * t.m[i+1]
end

"Evaluate the table at x (Real or ForwardDiff.Dual); the branch is chosen on the value, the formula carries the Dual."
function (t::Table1D)(x)
    xv = ForwardDiff.value(x)
    n = length(t.x)
    if xv < t.x[1] || xv > t.x[n]
        @atomic t.nout += 1
        lo = xv < t.x[1]; j = lo ? 1 : n
        if t.extrap === :constant
            return zero(x) + t.y[j]
        elseif t.extrap === :linear
            slope = t.kind === :linear ? (lo ? (t.y[2] - t.y[1]) / (t.x[2] - t.x[1]) :
                                               (t.y[n] - t.y[n-1]) / (t.x[n] - t.x[n-1])) : t.m[j]
            return t.y[j] + slope * (x - t.x[j])
        elseif t.extrap === :nearest_function
            t.kind === :linear && return t.y[lo ? 1 : n-1] + (t.y[lo ? 2 : n] - t.y[lo ? 1 : n-1]) /
                                         (t.x[lo ? 2 : n] - t.x[lo ? 1 : n-1]) * (x - t.x[lo ? 1 : n-1])
            return hermite(t, lo ? 1 : n - 1, x)
        else
            error("$(t.name): extrapolation $(t.extrap)")
        end
    end
    i = clamp(searchsortedlast(t.x, xv), 1, n - 1)
    if t.kind === :linear
        s = (x - t.x[i]) / (t.x[i+1] - t.x[i])
        return t.y[i] + s * (t.y[i+1] - t.y[i])
    end
    return hermite(t, i, x)
end

"Doyle et al. 1996 Eq. B-1 (R6 alternative): coefficients from data/register_alternatives.csv."
struct OCPB1
    c::Dict{String,Float64}
end
function (o::OCPB1)(y)
    c = o.c
    return c["a0"] + c["a1"] * tanh(c["b1"] * y + c["b2"]) - c["a2"] * ((c["a3"] - y)^c["b3"] - c["a4"]) -
           c["a5"] * exp(c["b4"] * y^8) + c["a6"] * exp(c["b5"] * (y - c["a7"]))
end
load_ocp_b1(pt::ParamTable) = OCPB1(Dict(k => aval(pt, "R6.B1." * k) for k in
                                         ("a0", "a1", "b1", "b2", "a2", "a3", "b3", "a4", "a5", "b4", "a6", "b5", "a7")))

"""The reference's four tables with its rules; `spline_bc` (A5) and `pchip` choose among the undocumented details.
kappa: linear, constant extrapolation (COMSOL defaults; the table header says defaults). Eeq_neg: cubic spline,
nearest function. Eeq_pos: piecewise cubic, linear extrapolation. dEdT_pos: piecewise cubic, constant (default)."""
struct Tables
    kappa::Table1D
    Eeq_neg::Table1D
    Eeq_pos::Table1D
    dEdT_pos::Table1D
    kappa_cref::Float64         # mat4 c_ref: kappa = table(c / c_ref)
    T_ocp_ref::Float64          # 298 K in the mat7 Eeq expression
    ocp_pos_alt::Union{Nothing,OCPB1}
    dudt_neg::Union{Nothing,Dict{String,Float64}}   # R7: Srinivasan & Wang 2003 Eq. 8 (V/K after conversion)
end

function load_tables(pt::ParamTable; spline_bc::Symbol = :notaknot, ocp_pos::Symbol = :table,
                     eeq_pos_extrap::Symbol = :linear)
    m = match(r"\(T-([0-9.]+)\[K\]\)", pexpr(pt, "mat7/ElectrodePotential:Eeq"))
    m === nothing && error("cannot read the OCP reference temperature from the mat7 Eeq expression")
    return Tables(make_table("kappa", "electrolyte_conductivity.csv"; kind = :linear, extrap = :constant),
                  make_table("Eeq_neg", "Eeq_neg.csv"; kind = :spline, extrap = :nearest_function, spline_bc),
                  make_table("Eeq_pos", "Eeq_pos_LMO.csv"; kind = :pchip, extrap = eeq_pos_extrap),
                  make_table("dEdT_pos", "dEeqdT_pos_LMO.csv"; kind = :pchip, extrap = :constant),
                  pval(pt, "mat4/ElectrolyteConductivity:c_ref"), parse(Float64, m[1]),
                  ocp_pos === :doyle96_B1 ? load_ocp_b1(pt) : nothing, nothing)
end

"R7 (DUDT_NEG=sw2003): the negative gets Srinivasan & Wang 2003 Eq. 8 as its entropic coefficient, in its OCP as the
positive has it, E_eq(x, T) = E_eq(x) + dU/dT (T - 298 K), and in the heat."
with_dudt_neg(tb::Tables, pt::ParamTable) = Tables(tb.kappa, tb.Eeq_neg, tb.Eeq_pos, tb.dEdT_pos, tb.kappa_cref, tb.T_ocp_ref,
    tb.ocp_pos_alt, Dict(k => aval(pt, "R7." * k) for k in ("c1", "b1", "b2", "c2", "b3", "b4", "c3", "c4", "c5")))

kappa_l(tb::Tables, c) = tb.kappa(c / tb.kappa_cref)
function Eeq_neg(tb::Tables, x, T)                              # dE/dT = 0 in the reference (per1 user-defined)
    tb.dudt_neg === nothing && return tb.Eeq_neg(x)
    return tb.Eeq_neg(x) + dEdT_neg(tb, x) * (T - tb.T_ocp_ref)
end
function dEdT_neg(tb::Tables, x)
    tb.dudt_neg === nothing && return zero(x)
    c = tb.dudt_neg
    return 1e-3 * (c["c1"] * exp(c["b1"] * x + c["b2"]) / (1 + c["c2"] * exp(c["b3"] * x + c["b4"])) +
                   c["c3"] * x + c["c4"] * x^2 + c["c5"])                 # Eq. 8 is in mV/K
end
function Eeq_pos(tb::Tables, y, T)
    E0 = tb.ocp_pos_alt === nothing ? tb.Eeq_pos(y) : tb.ocp_pos_alt(y)
    return E0 + tb.dEdT_pos(y) * (T - tb.T_ocp_ref)
end
dEdT_pos(tb::Tables, y) = tb.dEdT_pos(y)

reset_counters!(tb::Tables) = foreach(t -> (@atomic t.nout = 0), (tb.kappa, tb.Eeq_neg, tb.Eeq_pos, tb.dEdT_pos))
counters(tb::Tables) = (kappa = tb.kappa.nout, Eeq_neg = tb.Eeq_neg.nout, Eeq_pos = tb.Eeq_pos.nout, dEdT_pos = tb.dEdT_pos.nout)
