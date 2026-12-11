# Stage 0 (guide 14.2): parameters and tables read and checked, the roll geometry reconstructed from the reference's
# work-plane sequence and checked against the decoded mesh, the 1C current, the initial OCV, the OCV residual.
#   julia --project=. scripts/run_stage0.jl
# Writes docs/stage0/ (tables of the gate) and output_stage0/ (the layer polygons for the overlay plot).

using LiIon3D, Printf, ForwardDiff
const L3 = LiIon3D

repo = L3.REPO
out = joinpath(repo, "docs", "stage0"); mkpath(out)
cache = joinpath(repo, "output_stage0"); mkpath(cache)
pt = load_param_table()

println("== Stage 0: ", L3.Dates.now())
println("-- provenance of data/parameters.csv")
cnt = L3.provenance_count(pt)
for (k, v) in sort(collect(cnt); by = x -> -x[2])
    @printf("   %3d  %s\n", v, k)
end

println("-- tables: AD derivative against central differences (inside and outside each range)")
tb = load_tables(pt)
worst = 0.0
for (name, t) in (("kappa", tb.kappa), ("Eeq_neg", tb.Eeq_neg), ("Eeq_pos", tb.Eeq_pos), ("dEdT_pos", tb.dEdT_pos))
    xs = range(t.x[1] - 0.05 * (t.x[end] - t.x[1]), t.x[end] + 0.05 * (t.x[end] - t.x[1]); length = 401)
    w = 0.0
    for x in xs
        any(abs.(x .- t.x) .< 1e-6) && continue                  # nodes: one-sided kinks of the linear table
        d = ForwardDiff.derivative(t, x); h = 1e-7
        fd = (t(x + h) - t(x - h)) / (2h)
        w = max(w, abs(d - fd) / max(abs(fd), 1e-3))
    end
    nodes = maximum(abs.(t.(t.x) .- t.y))
    @printf("   %-9s  AD vs FD max rel %.2e   reproduces its %d nodes to %.1e\n", name, w, length(t.x), nodes)
    global worst = max(worst, w)
end
L3.reset_counters!(tb)

println("-- initial open-circuit voltage at T0 (documented rules: piecewise cubic with C1 linear extrapolation)")
T0 = pval(pt, "ht/init1:Tinit")
x0 = pval(pt, "P.cs0_neg") / pval(pt, "P.csmax_neg"); y0 = pval(pt, "P.cs0_pos") / pval(pt, "mat7/ElectrodePotential:cEeqref")
ocv(tbx) = L3.Eeq_pos(tbx, y0, T0) - L3.Eeq_neg(tbx, x0, T0)
@printf("   x0 = %.6f, y0 = %.6f, T0 = %.2f K\n", x0, y0, T0)
@printf("   OCV(t=0) = %.6f V (Eeq_pos %.6f, Eeq_neg %.6f)\n", ocv(tb), L3.Eeq_pos(tb, y0, T0), L3.Eeq_neg(tb, x0, T0))
for (lab, kw) in (("spline natural", (spline_bc = :natural,)), ("Eeq_pos constant extrapolation", (eeq_pos_extrap = :constant,)),
                  ("Doyle 1996 Eq. B-1 (R6)", (ocp_pos = :doyle96_B1,)))
    @printf("   alternative %-32s OCV = %.6f V (%+.2f mV)\n", lab, ocv(load_tables(pt; kw...)), 1e3 * (ocv(load_tables(pt; kw...)) - ocv(tb)))
end

println("-- geometry: one roll reconstructed from the work-plane sequence (report 2.2.2.1)")
R = build_roll(pt)
A = material_areas(R)
@printf("   %d layer pieces per roll; core area %.4f mm^2 (left half-disk r %.4f mm, right r %.4f mm)\n",
        length(R.pieces), R.core_area * 1e6, sqrt(2 * R.core_parts[1].area / π) * 1e3, sqrt(2 * R.core_parts[4].area / π) * 1e3)
_, xrows = L3.read_csv_dicts(L3.datapath("decoded_cross_section.csv"))
xs = Dict(r["quantity"] => parse(Float64, r["value"]) for r in xrows)
nseg = (round(Int, xs["angular_elements_left_half_annulus"]), round(Int, xs["angular_elements_right_half_annulus"]))
@printf("   decoded mesh: %d and %d straight-sided angular elements per half-annulus (left, right)\n", nseg...)
println("   (a) polygon for polygon: the reconstruction with the decoded mesh's straight-sided arcs")
vc = volume_check(pt, R; nseg)
open(joinpath(out, "volume_check.csv"), "w") do f
    println(f, "# Stage 0: layer volumes of both rolls, reconstructed (area x H_jr x 2) vs the decoded reference mesh")
    println(f, "# arcs: polygon = the decoded mesh's straight-sided angular elements; exact = circular arcs (what the reference")
    println(f, "# integrates: quadratic geometry shape functions)")
    println(f, "domain_group,arcs,reconstructed_m3,decoded_m3,relative_difference")
    for r in vc
        @printf("   %-28s ours %.9e m^3  decoded %.9e m^3  %+.2e\n", r.name, r.ours, r.decoded, r.rel)
        @printf(f, "%s,polygon,%.9e,%.9e,%.6e\n", r.name, r.ours, r.decoded, r.rel)
    end
    println("   (b) exact arcs (the reference's curved elements)")
    for r in volume_check(pt, R)
        @printf("   %-28s ours %.9e m^3  (decoded straight-sided %.9e)  %+.4f %%\n", r.name, r.ours, r.decoded, 100r.rel)
        @printf(f, "%s,exact,%.9e,%.9e,%.6e\n", r.name, r.ours, r.decoded, r.rel)
    end
end
Ap = material_areas(R; nseg)
for (k, key) in ((:neg, "neg"), (:pos, "pos"), (:sep, "sep"), (:Cu, "neg_cc_foil"), (:Al, "pos_cc_foil"), (:core, "roll_core_sep"))
    @printf("   cross-section area %-14s ours (polygon) %.9e m^2  decoded %.9e m^2  %+.1e\n", key, Ap[k], xs["area_$(key)_roll1"],
            (Ap[k] - xs["area_$(key)_roll1"]) / xs["area_$(key)_roll1"])
end
I1Cp, Vi_p = one_c_current(pt, R)                                  # the reference: straight-sided elements (A25)
I1C, Vi = one_c_current(pt, R; QCELL_GEOM = :exact_arcs)
@printf("   I_1C = Qcell/3600 s = %.5f A on the reference's straight-sided elements (intop3 %.9e m^3)\n", I1Cp, Vi_p)
@printf("   I_1C = %.5f A on the exact arcs (switch QCELL_GEOM = :exact_arcs; intop3 %.9e m^3)\n", I1C, Vi)
cell = build_cell(pt)
@printf("   1C current density on A_pos: %.5f A/m^2; A_pos = V_intop3(decoded)/L_pos = %.6f m^2; I_1C(decoded) = %.5f A\n",
        cell.i1c, cell.A_pos, cell.i1c * cell.A_pos)
gate_vol = maximum(abs(r.rel) for r in vc)   # polygon for polygon
open(joinpath(cache, "roll_pieces.csv"), "w") do f
    println(f, "piece,part,material,unit,layer,x_mm,y_mm")
    for (k, p) in enumerate(R.pieces)
        for (x, y) in L3.piece_polygon(p)
            @printf(f, "%d,%s,%s,%d,%d,%.6f,%.6f\n", k, p.part, p.material, p.unit, p.layer, 1e3x, 1e3y)
        end
    end
end
open(joinpath(out, "areas_per_roll.csv"), "w") do f
    println(f, "# Stage 0: cross-section areas of one roll by material (reconstructed), m^2; pos_inner = core-facing positive")
    println(f, "material,area_m2")
    for k in (:pos, :pos_inner, :neg, :sep, :Cu, :Al, :core)
        @printf(f, "%s,%.9e\n", k, A[k])
    end
end

println("-- OCV residual on a toy 1D layout (guide 11.10 step 2): must be exactly zero")
m = build_mesh(cell; Nneg = 4, Nsep = 2, Npos = 4, Nr_neg = 5, Nr_pos = 5)
ctx = make_ctx(:fv, cell, m)
ctx.mode = L3.OC_DCH
u = L3.initial_guess(ctx)
ctx.Sn .= L3.storage(ctx, u); ctx.dt = 1.0; ctx.a = (1.0, -1.0, 0.0)
Fv = zeros(length(u)); L3.residual!(Fv, u, ctx)
@printf("   FV: max |F| = %.3e over %d rows\n", maximum(abs, Fv), length(Fv))
ctxe = make_ctx(:fe, cell, m; fe = fe_ops(m)); ctxe.mode = L3.OC_DCH
ue = L3.initial_guess(ctxe); ctxe.Sn .= L3.storage(ctxe, ue); ctxe.dt = 1.0; ctxe.a = (1.0, -1.0, 0.0)
Fe = zeros(length(ue)); L3.residual!(Fe, ue, ctxe)
@printf("   FE: max |F| = %.3e over %d rows\n", maximum(abs, Fe), length(Fe))

println("-- gate")
@printf("   volumes within 0.1 %%: %s (worst %.4f %%)\n", gate_vol <= 1e-3 ? "PASS" : "FAIL", 100gate_vol)
@printf("   I_1C as the reference applies it (straight-sided): %.4f A, within 0.01 A of T1 17.21 A: %s; exact arcs %.4f A (%+.2f %%)\n",
        I1Cp, abs(I1Cp - 17.21) < 0.01 ? "PASS" : "FAIL", I1C, 100 * (I1C - I1Cp) / I1Cp)
@printf("   interpolant AD = FD: %s (worst %.1e)\n", worst < 1e-6 ? "PASS" : "FAIL", worst)
@printf("   OCV residual: FV exactly zero %s; FE zero to round-off (<= 1e-20) %s\n", maximum(abs, Fv) == 0 ? "PASS" : "FAIL",
        maximum(abs, Fe) <= 1e-20 ? "PASS" : "FAIL")
