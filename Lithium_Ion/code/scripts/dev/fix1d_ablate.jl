# fix1d sandbox (branch fix1d): one-setting-at-a-time ablations of the 1D cell (Stage 2, lumped T, MIXING_HEAT=none)
# to locate the ~2 mV offset against R1 in rest 1 and the CC charge.
#   julia --project=. scripts/dev/fix1d_ablate.jl <task> [...]
# tasks: base (the two baselines), ablate (every variant on the reference-particle baseline), <variant name> (one).
# Caches: output_fix1d/<run>/ (states.bin, r1.csv, manifest.toml); summary: output_fix1d/ablation.csv.
# The 1D cell has no foil or tab resistance, so its CC segments sit off R1 by the in-plane IR of the 3D cell; compare
# the rests directly and the CC segments as changes against the baseline (these add to the 3D model's error).

using LiIon3D, Printf, SparseArrays, LinearAlgebra, ForwardDiff, SHA, Dates
const L3 = LiIon3D
const OUT = joinpath(L3.REPO, "output_fix1d")
const DOC = OUT
mkpath(OUT)
include(joinpath(@__DIR__, "..", "stage_common.jl"))

const TH = (THERMAL = true, MIXING_HEAT = :none)
const MESH_REF = (; PROD..., Nr_neg = 10, Nr_pos = 10)            # the reference's particle: 10 cube-root elements

# ---------------------------------------------------------------- cell and table variants (sandbox only)
"A copy of a struct with some fields replaced."
remake(x; kw...) = (T = typeof(x); T((haskey(kw, f) ? kw[f] : getfield(x, f) for f in fieldnames(T))...))

"Akima (1970) slopes, or the modified Akima of MATLAB's makima; end differences extended linearly."
function akima_slopes(x, y; modified = false)
    n = length(x); d = diff(y) ./ diff(x)
    dd = vcat(3d[1] - 2d[2], 2d[1] - d[2], d, 2d[end] - d[end-1], 3d[end] - 2d[end-1])   # d_{-1}, d_0, d_1..d_{n-1}, d_n, d_{n+1}
    m = zeros(n)
    for i in 1:n
        dm2, dm1, d0, dp1 = dd[i], dd[i+1], dd[i+2], dd[i+3]
        w1 = abs(dp1 - d0); w2 = abs(dm1 - dm2)
        if modified
            w1 += abs(dp1 + d0) / 2; w2 += abs(dm1 + dm2) / 2
        end
        m[i] = (w1 + w2) == 0 ? (dm1 + d0) / 2 : (w1 * dm1 + w2 * d0) / (w1 + w2)
    end
    return m
end

function table_variant(t::L3.Table1D, kind::Symbol)
    kind === :pchip && return t
    kind === :linear && return L3.Table1D(t.name, t.x, t.y, Float64[], :linear, t.extrap, 0)
    kind === :spline && return L3.Table1D(t.name, t.x, t.y, L3.spline_slopes(t.x, t.y, :notaknot), :spline, t.extrap, 0)
    kind === :akima && return L3.Table1D(t.name, t.x, t.y, akima_slopes(t.x, t.y), :pchip, t.extrap, 0)
    kind === :makima && return L3.Table1D(t.name, t.x, t.y, akima_slopes(t.x, t.y; modified = true), :pchip, t.extrap, 0)
    error("table variant $kind")
end

with_tables(cell; kw...) = remake(cell; tb = remake(cell.tb; kw...))
scale_el(cell, f::Symbol, s) = remake(cell; neg = remake(cell.neg; (f => s * getfield(cell.neg, f),)...),
                                      pos = remake(cell.pos; (f => s * getfield(cell.pos, f),)...))

# name => (keyword arguments of run_one)
const VARIANTS = [
    "pm_ref" => (;),                                                         # baseline: reference particle, consistent mass
    "iso" => (sw = (;),),                                                     # isothermal (decomposition)
    "spline_natural" => (sw = (; TH..., SPLINE_BC = :natural),),
    "eeqpos_akima" => (cellmod = c -> with_tables(c; Eeq_pos = table_variant(c.tb.Eeq_pos, :akima)),),
    "eeqpos_makima" => (cellmod = c -> with_tables(c; Eeq_pos = table_variant(c.tb.Eeq_pos, :makima)),),
    "eeqpos_linear" => (cellmod = c -> with_tables(c; Eeq_pos = table_variant(c.tb.Eeq_pos, :linear)),),
    "eeqpos_spline" => (cellmod = c -> with_tables(c; Eeq_pos = table_variant(c.tb.Eeq_pos, :spline)),),
    "dedt_linear" => (cellmod = c -> with_tables(c; dEdT_pos = table_variant(c.tb.dEdT_pos, :linear)),),
    "dedt_zero" => (cellmod = c -> with_tables(c; dEdT_pos = L3.Table1D("dEdT0", c.tb.dEdT_pos.x, 0 .* c.tb.dEdT_pos.y,
                                                                        0 .* c.tb.dEdT_pos.m, :pchip, :constant, 0)),),
    "tocp_29815" => (cellmod = c -> with_tables(c; T_ocp_ref = 298.15),),
    "current_m1e-3" => (current_factor = 1 - 1e-3,),
    "rtol_1e-3" => (rtol_t = 1e-3,),
    "Dl_x0.95" => (cellmod = c -> remake(c; Dl = 0.95c.Dl),),
    "kappa_x0.95" => (cellmod = c -> remake(c; kscale = 0.95c.kscale),),
    "k0_x0.9" => (cellmod = c -> scale_el(c, :k, 0.9),),
    "Ds_x0.95" => (cellmod = c -> scale_el(c, :Ds, 0.95),),
    "csmax_neg_x1.001" => (cellmod = c -> remake(c; neg = remake(c.neg; csmax = 1.001c.neg.csmax, cs0 = 1.001c.neg.cs0)),),
    "nokinwin" => (cellmod = c -> remake(c; neg = remake(c.neg; xwin = 1e-9), pos = remake(c.pos; xwin = 1e-9)),),
    "spline_natural_iso" => (sw = (; SPLINE_BC = :natural),),
    "mix_approx" => (sw = (; TH..., MIXING_HEAT = :approx),),
    "hA_x0.7" => (cellmod = c -> remake(c; th = remake(c.th; hA = 0.7c.th.hA)),),
    "Cth_x0.8" => (cellmod = c -> remake(c; th = remake(c.th; C_const = 0.8c.th.C_const, V_air = 0.8c.th.V_air)),),
    "dedt_x1.4" => (cellmod = c -> with_tables(c; dEdT_pos = L3.Table1D("dEdTx", c.tb.dEdT_pos.x, 1.4 .* c.tb.dEdT_pos.y,
                                                                        1.4 .* c.tb.dEdT_pos.m, :pchip, :constant, 0)),),
    "current_m1.65e-3" => (current_factor = 1 - 1.65e-3,),
    "cs0_neg_x1.001" => (cellmod = c -> remake(c; neg = remake(c.neg; cs0 = 1.001c.neg.cs0)),),
    "cs0_pos_x0.99" => (cellmod = c -> remake(c; pos = remake(c.pos; cs0 = 0.99c.pos.cs0)),),
    "csmax_pos_x1.001" => (cellmod = c -> remake(c; pos = remake(c.pos; csmax = 1.001c.pos.csmax, cs0 = 1.001c.pos.cs0)),),
    "epss_pos_x1.001" => (cellmod = c -> remake(c; pos = remake(c.pos; epss = 1.001c.pos.epss, av = 1.001c.pos.av)),),
    "epss_neg_x1.001" => (cellmod = c -> remake(c; neg = remake(c.neg; epss = 1.001c.neg.epss, av = 1.001c.neg.av)),),
    "Ds_neg_x0.95" => (cellmod = c -> remake(c; neg = remake(c.neg; Ds = 0.95c.neg.Ds)),),
    "Ds_pos_x0.95" => (cellmod = c -> remake(c; pos = remake(c.pos; Ds = 0.95c.pos.Ds)),),
    "k0_neg_x0.9" => (cellmod = c -> remake(c; neg = remake(c.neg; k = 0.9c.neg.k)),),
    "k0_pos_x0.9" => (cellmod = c -> remake(c; pos = remake(c.pos; k = 0.9c.pos.k)),),
]

"Mean, RMS and selected values of r1.csv per segment."
function r1_stats(dir)
    rows = [split(l, ',') for l in eachline(joinpath(dir, "r1.csv"))][2:end]
    t = [parse(Float64, r[1]) for r in rows]; d = [parse(Float64, r[4]) for r in rows]; s = [parse(Int, r[5]) for r in rows]
    mean(v) = isempty(v) ? NaN : sum(v) / length(v)
    rms(v) = isempty(v) ? NaN : sqrt(sum(abs2, v) / length(v))
    at(tt) = (j = findlast(k -> abs(t[k] - tt) < 0.5, eachindex(t)); j === nothing ? NaN : d[j])
    return (mean = [mean(d[s.==k]) for k in 1:5], rms = [rms(d[s.==k]) for k in 1:5],
            e3576 = at(3576.0), e3097 = at(3097.0), e4500 = at(4480.0), e5848 = at(5848.0), e7802 = at(7743.0))
end

function run_variant(name, kw; base_mesh = MESH_REF, pmass = :consistent)
    k = Dict{Symbol,Any}(pairs(kw))
    sw = pop!(k, :sw, TH)
    rs = run_one("fx_" * name; mesh = base_mesh, sw, pmass, verbose = false, k...)
    st = r1_stats(joinpath(OUT, "fx_" * name))
    @printf("%-20s mean %7.3f %7.3f %7.3f %7.3f | rms %6.3f %6.3f %6.3f %6.3f | E3097 %6.2f E3576 %6.2f E4480 %6.2f E5848 %6.2f E7743 %6.2f | %.1f s\n",
            name, st.mean[1], st.mean[2], st.mean[3], st.mean[5], st.rms[1], st.rms[2], st.rms[3], st.rms[5],
            st.e3097, st.e3576, st.e4500, st.e5848, st.e7802, rs.wall_s)
    flush(stdout)
    return (name = name, st...)
end

function write_ablation(rows)
    open(joinpath(OUT, "ablation.csv"), "w") do f
        println(f, "variant,mean_ccd,mean_rest1,mean_ccc,mean_cv,mean_rest2,rms_ccd,rms_rest1,rms_ccc,rms_cv,rms_rest2,E3097,E3576,E4480,E5848,E7743")
        for r in rows
            println(f, join([r.name; [@sprintf("%.4f", v) for v in (r.mean..., r.rms..., r.e3097, r.e3576, r.e4500, r.e5848, r.e7802)]], ","))
        end
    end
end

println("== fix1d ablations: ", now(), "; parameters.csv sha256 ", PARAM_SHA[1:12])
println("columns: mean error vs R1 (mV) CC discharge / rest 1 / CC charge / rest 2 | RMS the same | errors at times (mV)")
tasks = isempty(ARGS) ? ["base"] : ARGS
rows = []
for t in tasks
    if t == "base"
        push!(rows, run_variant("lumped_N40", (;); base_mesh = PROD, pmass = :lumped))
        push!(rows, run_variant("pm_ref", (;)))
    elseif t == "ablate"
        for (n, kw) in VARIANTS
            push!(rows, run_variant(n, kw))
        end
    else
        j = findfirst(p -> first(p) == t, VARIANTS)
        j === nothing && error("unknown task $t")
        push!(rows, run_variant(t, last(VARIANTS[j])))
    end
end
write_ablation(rows)
println("== done ", now())
