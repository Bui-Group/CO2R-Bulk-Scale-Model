# Stage 5, target T13 (the local SOC ranges at 6120 s, the reference's pg37/pg38 `liion2.socloc_average`): where our
# four extremes sit, whether they are single nodes or regions, the ranges over the interior of the sheet, and how the
# outer-sheet-end extremes move with the mesh in Stage 3's 2D cross-section. Post-processing of stored fields only:
# nothing is solved.
#   julia --project=. -t 8 scripts/stage5_t13_locate.jl <run under output_stage5> [out=<dir>] [win=<dir>] [s3=<dir>]
# Inputs: output_stage5/<run>/page/ (scripts/stage5_page_extract.jl: fields.f32, meta.json, sheet.f32), the decoded mesh
# data/mesh3d/full, and the Stage-3 runs' fields.csv. Writes to <dir> (default docs/stage5):
#   t13_check.csv        T13 reproduced from fields.f32 (the extractor's node sets) against meta.json and the reference
#   t13_locations.csv    each extreme and the next ten nodes: position, roll, piece, unit, layer, s, distances, neighbours
#   t13_resolution.csv   at each extreme node, its edge neighbours in the coating on either side along the sheet, through
#                        the thickness and in z: spacing, values, second difference and the local discretisation scale
#   t13_history.csv      the four extreme nodes (and the interior ranges) at every time of the page extraction
#   t13_regions.csv      the nodes within 0.002 and 0.005 (the tolerance) of each extreme: count, extent, classes
#   t13_interior.csv     the ranges without the sheet ends (cut distance d) and without the unpaired coatings
#   t13_classes.csv      the range within each class of electrode nodes (outer end, inner end, unpaired, interior)
#   t13_zlayers.csv      the ranges per node layer in z
#   t13_profiles.csv     the coatings at the outer sheet end along x_wp, at the top, middle and bottom node layers
#   t13_mesh2d.csv       the same quantities in Stage 3's 2D runs (decoded mesh at N_r 40 and 10; structured st1, st2)
#   t13_window_nodes.csv, t13_window_faces.csv   (in <win>, default output_stage5/t13_window, git-ignored) the roll's
#                        top and bottom faces in slide 24's window, for scripts/stage5_t13_slide.py
# Sheet coordinates: work plane x_wp = X0 - X, y_wp = |Y0 - Y| (data/geometry.csv: local x = -X, local y = -Y; roll 1 at
# Y < Y0, roll 2 its mirror image), as src/geometry.jl, sheet3d.jl, cvfe2d.jl and stage0_crosssection.py use it. The
# extractor's sheet.f32 used x_wp = X - X0 (mirrored in x) until 14 October 2026 (fixed on branch stage5-wrap); the
# script counts where the two disagree.

using LiIon3D, Printf, SHA
const L3 = LiIon3D
include(joinpath(@__DIR__, "stage_common.jl"))

say(x...) = (println(x...); flush(stdout))
arg(k, d) = (a = findfirst(s -> startswith(s, k * "="), ARGS); a === nothing ? d : split(ARGS[a], "=", limit = 2)[2])
run = ARGS[1]
OUTD = arg("out", joinpath(L3.REPO, "docs", "stage5")); mkpath(OUTD)
S3 = arg("s3", joinpath(L3.REPO, "output_stage3"))
WIN = arg("win", joinpath(L3.REPO, "output_stage5", "t13_window")); mkpath(WIN)
pdir = joinpath(L3.REPO, "output_stage5", run, "page")
const TOL13 = 0.005                                         # T13 tolerance (guide 24.6)
const REF13 = Dict("neg" => (0.3317645199692257, 0.592822250689528),                  # pg37/vol1 rangedatamin/max
                   "pos" => (0.16454548318837894, 0.42543101249175774))                # pg38/vol1 (dmodel.xml)
med(v) = (s = sort(v); n = length(s); n == 0 ? NaN : isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)
f6(x) = isfinite(x) ? @sprintf("%.6f", x) : "NaN"
f3(x) = isfinite(x) ? @sprintf("%.3f", x) : "NaN"

# ------------------------------------------------------------------------------------------------ geometry
g(id) = pval(PT, "P." * id)
const Wss, Lu, Th, yp, W = g("W_straight_short"), g("L_unit"), g("Th_roll"), g("y_postion"), g("W_roll")
const Wst = W / 2 - Th / 2
const ybot = yp - Th / 2
_, grows = L3.read_csv_dicts(L3.datapath("geometry.csv"))
const X0, Y0 = parse.(Float64, split(strip(only(r for r in grows if startswith(r["quantity"], "work plane origin"))["value"],
                                           ['(', ')', ' ']), ',')[1:2])
R = build_roll(PT)
const UL8 = extrema(vcat([[p.y0, p.y1] for p in R.pieces if p.part === :upper_left && p.unit == 8]...))
const PARTS = Dict(:lower_right => :LR, :lower_left => :LL, :annulus_left => :annL, :upper_left => :UL,
                   :upper_right => :UR, :annulus_right => :annR)
segdist(x, y, xe, ya, yb) = hypot(x - xe, max(ya - y, 0.0, y - yb))
"In-plane distance (m) to the outer sheet end face (unit 1 ends at x_wp = W_straight_short) and to the inner one."
d_outer(x, y) = segdist(x, y, Wss, ybot, ybot + Lu)
d_inner(x, y) = segdist(x, y, 0.0, UL8[1], UL8[2])

"""The piece of material `mat` (nothing: any) holding the work-plane point (x, y): the decoded half-annuli are
straight-sided polygons (8 chords left, 6 right), so a point is moved to the exact arc at its angle first (as in
scripts/stage5_page_extract.jl). Returns (piece, unit, layer, s) or nothing."""
function locate(x, y, mat)
    for p in R.pieces
        (mat === nothing || p.material === mat) || continue
        if p.shape === :rect
            (p.x0 - 1e-9 <= x <= p.x1 + 1e-9 && p.y0 - 1e-9 <= y <= p.y1 + 1e-9) || continue
            xe, ye = x, y
        else
            dx, dy = x - p.x0, y - p.y0
            (p.side < 0 ? dx <= 1e-9 : dx >= -1e-9) || continue
            r = hypot(dx, dy); φ = atan(dy, dx)
            α = p.side < 0 ? mod(φ - π / 2, 2π) : mod(π / 2 - φ, 2π)
            α > π + 1e-9 && continue
            ns = p.side < 0 ? 8 : 6; Δ = π / ns
            mid = (clamp(floor(Int, α / Δ), 0, ns - 1) + 0.5) * Δ
            rx = r * cos(α - mid) / cos(Δ / 2)
            (p.r0 - 1e-9 <= rx <= p.r1 + 1e-9) || continue
            xe, ye = p.x0 + rx * cos(φ), p.y0 + rx * sin(φ)
        end
        part = PARTS[p.part]; u = p.unit == 0 ? 8 : p.unit
        return (piece = part, unit = u, layer = p.layer, s = L3.sheet_s(PT, part, u, xe, ye))
    end
    return nothing
end
"The unpaired coatings: the outermost negative (unit 1's layer 2, and unit 2's beyond unit 1's end) and the core-facing positive."
unpaired(k, q, x) = q === nothing ? false :
    k == 1 ? (q.layer == 2 && (q.unit == 1 || (q.unit == 2 && (q.piece in (:UR, :annR) || (q.piece === :LR && x > Wss + 1e-9))))) :
             (q.unit == 8 && q.layer == 8)

# ------------------------------------------------------------------------------------------------ mesh and fields
cell = build_cell(PT)
d = L3.load_mesh3d(joinpath(L3.REPO, "data", "mesh3d", "full"))
m = L3.build_mesh3d(cell, PT, d.X, d.conn, d.role; ground_nodes = d.ground, term_nodes = d.term, conv_faces = d.conv,
                    slaves = d.slaves, Apaired = cell.A_pos, Nr_neg = 10, Nr_pos = 10, CORE = :separator,
                    spec = (mesh = "t13",))
nn = m.nn; ne = length(m.conn)
# COMSOL domain numbers per element, in load_mesh3d's order (hex, prism, pyr, tet)
dom = Int[]
for t in ("hex", "prism", "pyr", "tet")
    mm = match(Regex("\"$t\": \\[\\s*([0-9]+)"), d.manifest)
    mm === nothing && continue
    append!(dom, Int.(read!(joinpath(L3.REPO, "data", "mesh3d", "full", t * "_dom.i32"), Vector{Int32}(undef, parse(Int, mm[1])))))
end
length(dom) == ne || error("domain numbers: $(length(dom)) for $ne elements")
say("== T13 locate: ", run, "; ", nn, " nodes, ", ne, " elements, ", count(>(0), m.elec), " electrode nodes")

FIELDS = ["T", "phis", "phil", "cl", "soc", "iloc", "q"]
meta = read(joinpath(pdir, "meta.json"), String)
tlist = [parse(Float64, mm[1]) for mm in eachmatch(r"\"t\":([0-9.eE+-]+)", meta)]
kt = findfirst(t -> abs(t - 6120.0) < 1e-6, tlist)
function block(k)
    F = Matrix{Float32}(undef, length(FIELDS), nn)
    open(joinpath(pdir, "fields.f32")) do f
        seek(f, 4 * length(FIELDS) * nn * (k - 1)); read!(f, F)
    end
    return F
end
F = block(kt)
soc = Float64.(F[5, :]); il = Float64.(F[6, :]); Tn = Float64.(F[1, :]); cl = Float64.(F[4, :])
S = Matrix{Float32}(undef, 4, nn); read!(joinpath(pdir, "sheet.f32"), S)

# T13 as the extractor computes it, against meta.json and the reference
neg = findall(==(1), m.elec); pos = findall(==(2), m.elec)
jl(name) = [parse.(Float64, split(mm[1], ',')) for mm in eachmatch(Regex("\"$name\":\\[([^\\]]*)\\]"), meta)][kt]
mt = Dict("neg" => jl("T13_soc_neg"), "pos" => jl("T13_soc_pos"))
open(joinpath(OUTD, "t13_check.csv"), "w") do f
    println(f, "electrode,quantity,ours_fields_f32,ours_meta_json,reference,diff,tolerance,verdict")
    for (name, set) in (("neg", neg), ("pos", pos))
        v = soc[set]
        for (q, x, j) in (("min", minimum(v), 1), ("max", maximum(v), 2))
            x == mt[name][j] || error("T13 not reproduced: $name $q $x against $(mt[name][j])")
            r = REF13[name][j]
            @printf(f, "%s,%s,%.8f,%.8f,%.8f,%+.5f,%.3f,%s\n", name, q, x, mt[name][j], r, x - r, TOL13,
                    abs(x - r) <= TOL13 ? "pass" : "FAIL")
        end
    end
end
say(@sprintf("   T13 reproduced from fields.f32 at t = %.1f s: negative %.5f .. %.5f, positive %.5f .. %.5f",
             tlist[kt], minimum(soc[neg]), maximum(soc[neg]), minimum(soc[pos]), maximum(soc[pos])))

# ------------------------------------------------------------------------------------------------ node classification
Zr = extrema(m.X[3, i] for i in neg)                      # the roll's z range (electrode nodes)
zlev = sort(unique(round.(m.X[3, vcat(neg, pos)]; digits = 9)))
say(@sprintf("   roll z %.4f .. %.4f m; %d node layers in z among the electrode nodes", Zr..., length(zlev)))
el = findall(>(0), m.elec)
xw = fill(NaN, nn); yw = fill(NaN, nn); roll = zeros(Int, nn)
Q = Vector{Any}(nothing, nn)
Threads.@threads for i in el
    X, Y = m.X[1, i], m.X[2, i]
    xw[i] = X0 - X; yw[i] = abs(Y0 - Y); roll[i] = Y < Y0 ? 1 : 2
    Q[i] = locate(xw[i], yw[i], m.elec[i] == 1 ? :neg : :pos)
end
nunloc = count(i -> Q[i] === nothing, el)
say("   electrode nodes not located in a coating of their electrode: ", nunloc)
dout = [m.elec[i] > 0 ? 1e3 * d_outer(xw[i], yw[i]) : NaN for i in 1:nn]
din = [m.elec[i] > 0 ? 1e3 * d_inner(xw[i], yw[i]) : NaN for i in 1:nn]
dz = [1e3 * min(m.X[3, i] - Zr[1], Zr[2] - m.X[3, i]) for i in 1:nn]
unp = [m.elec[i] > 0 && unpaired(m.elec[i], Q[i], xw[i]) for i in 1:nn]
vmed = Dict(k => med([m.Ved[i] for i in el if m.elec[i] == k]) for k in (1, 2))
roles_of = [Int[] for _ in 1:nn]; doms_of = [Int[] for _ in 1:nn]
for e in 1:ne, i in m.conn[e]
    m.elec[i] > 0 || continue
    m.role[e] in roles_of[i] || push!(roles_of[i], m.role[e]); dom[e] in doms_of[i] || push!(doms_of[i], dom[e])
end
RNAME = Dict(L3.R3_NEG => "neg", L3.R3_SEP => "sep", L3.R3_POS => "pos", L3.R3_CU => "Cu", L3.R3_AL => "Al",
             L3.R3_CORE => "core", L3.R3_NTAB => "Cu tab", L3.R3_PTAB => "Al tab", L3.R3_NCON => "Cu plate",
             L3.R3_PCON => "Al plate", L3.R3_STEEL => "steel", L3.R3_RUBBER => "insulator", L3.R3_AIR => "air")
rolestr(i) = join(sort([get(RNAME, r, string(r)) for r in roles_of[i]]), "|")
klass(i, c) = unp[i] ? (m.elec[i] == 1 ? "unpaired outer negative" : "unpaired core-facing positive") :
              dout[i] <= c ? "outer sheet end" : din[i] <= c ? "inner sheet end" : "interior"

# the extractor's sheet coordinates (x_wp = X - X0) against ours (x_wp = X0 - X), on the electrode nodes
nA = count(i -> !isnan(S[1, i]), el); nB = count(i -> Q[i] !== nothing, el)
same = count(i -> !isnan(S[1, i]) && Q[i] !== nothing && abs(S[1, i] - Q[i].s) < 1e-6 && S[2, i] == Q[i].unit, el)
say(@sprintf("   sheet coordinates of the %d electrode nodes: extractor (x_wp = X - X0) locates %d, this script (x_wp = X0 - X) %d; same s and unit for %d",
             length(el), nA, nB, same))
# role check: a node whose only roll role is one coating must lie in a coating of that electrode in our frame; in the
# extractor's frame the layer it found has a material we can compare
lmat = R.layer_mat
okB = count(i -> Q[i] !== nothing, el)
pure = [i for i in el if length(roles_of[i]) == 1]
okA = count(i -> !isnan(S[1, i]) && S[3, i] > 0 && lmat[Int(S[3, i])] === (m.elec[i] == 1 ? :neg : :pos), pure)
say(@sprintf("   nodes inside one coating (%d): material of the located layer matches in this frame for %d, in the extractor's for %d",
             length(pure), count(i -> Q[i] !== nothing, pure), okA))
# tab check: the positive tabs (decoded, X 29.5..47.5 mm) sit on the LR strip at x_wp 40..58 mm in this frame
ptab = unique(vcat([m.conn[e] for e in 1:ne if m.role[e] == L3.R3_PTAB]...))
say(@sprintf("   positive tab nodes: X %.1f .. %.1f mm -> x_wp %.1f .. %.1f mm (this frame)", 1e3 * minimum(m.X[1, ptab]),
             1e3 * maximum(m.X[1, ptab]), 1e3 * (X0 - maximum(m.X[1, ptab])), 1e3 * (X0 - minimum(m.X[1, ptab]))))

# neighbours of a node within its own coating (elements of its electrode only: not across a foil or separator)
function neighbours(i)
    nb = Int[]
    re = m.elec[i] == 1 ? L3.R3_NEG : L3.R3_POS
    for e in 1:ne
        (m.role[e] == re && i in m.conn[e]) || continue
        for j in m.conn[e]
            j != i && m.elec[j] == m.elec[i] && !(j in nb) && push!(nb, j)
        end
    end
    return nb
end
"""Largest |Δ soc| to an edge neighbour within the coating along the sheet (x_wp in the straight parts), through the
thickness (y_wp) and in z (edge neighbours: the other two offsets below 0.1 µm), with that edge's length (mm)."""
function jumps(i)
    out = Dict("sheet" => (0.0, NaN), "thick" => (0.0, NaN), "z" => (0.0, NaN))
    for j in neighbours(i)
        dv = [xw[j] - xw[i], yw[j] - yw[i], m.X[3, j] - m.X[3, i]] .* 1e3
        k = argmax(abs.(dv)); key = ("sheet", "thick", "z")[k]
        sum(abs, dv) - abs(dv[k]) < 1e-4 || continue
        Δ = soc[j] - soc[i]
        abs(Δ) > abs(out[key][1]) && (out[key] = (Δ, abs(dv[k])))
    end
    return out
end

# ------------------------------------------------------------------------------------------------ the extremes
EXT = (("neg_min", neg, false), ("neg_max", neg, true), ("pos_min", pos, false), ("pos_max", pos, true))
NTOP = 11
open(joinpath(OUTD, "t13_locations.csv"), "w") do f
    println(f, "extreme,rank,node,soc,minus_extreme,X_mm,Y_mm,Z_mm,roll,piece,unit,layer,roles,x_wp_mm,y_wp_mm,s_mm," *
               "d_outer_end_mm,d_inner_end_mm,d_zface_mm,unpaired,class_3mm,cv_volume_rel,jump_sheet,h_sheet_mm," *
               "jump_thick,h_thick_mm,jump_z,h_z_mm,i_loc_A_m2,c_l_mol_m3,T_K")
    for (name, set, hi) in EXT
        ord = sortperm(soc[set]; rev = hi)
        for r in 1:NTOP
            i = set[ord[r]]; q = Q[i]; J = jumps(i)
            @printf(f, "%s,%d,%d,%.6f,%+.6f,%.4f,%.4f,%.3f,%d,%s,%s,%s,%s,%.4f,%.4f,%s,%.4f,%.3f,%.3f,%s,%s,%.3f,%+.5f,%s,%+.5f,%s,%+.5f,%s,%.4f,%.2f,%.3f\n",
                    name, r, i, soc[i], soc[i] - soc[set[ord[1]]], (1e3 .* m.X[:, i])..., roll[i],
                    q === nothing ? "-" : string(q.piece), q === nothing ? "-" : string(q.unit),
                    q === nothing ? "-" : string(q.layer), rolestr(i), 1e3 * xw[i], 1e3 * yw[i],
                    q === nothing ? "NaN" : @sprintf("%.3f", 1e3 * q.s), dout[i], din[i], dz[i], unp[i], klass(i, 3.0),
                    m.Ved[i] / vmed[m.elec[i]], J["sheet"][1], f3(J["sheet"][2]), J["thick"][1], f3(J["thick"][2]),
                    J["z"][1], f3(J["z"][2]), il[i], cl[i], Tn[i])
        end
        i = set[ord[1]]; q = Q[i]
        say(@sprintf("   %s %.5f at node %d: X %.3f Y %.3f Z %.2f mm, roll %d, %s unit %s layer %s, x_wp %.3f y_wp %.4f mm, d_outer %.3f d_inner %.2f d_z %.2f mm, %s, CV %.2f × median",
                     name, soc[i], i, (1e3 .* m.X[:, i])..., roll[i], q === nothing ? "-" : q.piece,
                     q === nothing ? "-" : q.unit, q === nothing ? "-" : q.layer, 1e3 * xw[i], 1e3 * yw[i], dout[i], din[i],
                     dz[i], klass(i, 3.0), m.Ved[i] / vmed[m.elec[i]]))
    end
end

# local resolution at the extreme nodes: edge neighbours on either side in each direction; for an interior extremum the
# three-point second difference f'' (non-uniform spacing) gives the scale of a second-order scheme's nodal error,
# h_max² |f''| / 8 (the interpolation error of a piecewise-linear field at an extremum); on a one-sided (boundary) node
# half the jump to its neighbour, an O(h) scale
open(joinpath(OUTD, "t13_resolution.csv"), "w") do f
    println(f, "extreme,node,soc,direction,h_minus_mm,soc_minus,h_plus_mm,soc_plus,second_diff_per_mm2,scale,c_l,c_l_minus,c_l_plus")
    for (name, set, hi) in EXT
        i = set[hi ? argmax(soc[set]) : argmin(soc[set])]
        nb = neighbours(i)
        for (k, dname) in enumerate(("sheet", "thickness", "z"))
            best = Dict(-1 => (Inf, 0), 1 => (Inf, 0))
            for j in nb
                dv = [xw[j] - xw[i], yw[j] - yw[i], m.X[3, j] - m.X[3, i]] .* 1e3
                (abs(dv[k]) > 0 && sum(abs, dv) - abs(dv[k]) < 1e-4) || continue
                sd = Int(sign(dv[k]))
                abs(dv[k]) < best[sd][1] && (best[sd] = (abs(dv[k]), j))
            end
            hm, jm = best[-1]; hp, jp = best[1]
            fm = jm > 0 ? soc[jm] : NaN; fp = jp > 0 ? soc[jp] : NaN
            if jm > 0 && jp > 0
                d2 = 2 * ((fp - soc[i]) / hp - (soc[i] - fm) / hm) / (hm + hp)
                sc = max(hm, hp)^2 * abs(d2) / 8
            else
                d2 = NaN; sc = jm > 0 ? abs(fm - soc[i]) / 2 : jp > 0 ? abs(fp - soc[i]) / 2 : NaN
            end
            @printf(f, "%s,%d,%.6f,%s,%s,%s,%s,%s,%s,%s,%.2f,%s,%s\n", name, i, soc[i], dname, f3(hm), f6(fm), f3(hp), f6(fp),
                    isfinite(d2) ? @sprintf("%.4f", d2) : "NaN", f6(sc), cl[i], jm > 0 ? @sprintf("%.2f", cl[jm]) : "NaN",
                    jp > 0 ? @sprintf("%.2f", cl[jp]) : "NaN")
        end
    end
end
# the extreme nodes (found at 6120 s) at every time of the page extraction, beside the interior ranges
open(joinpath(OUTD, "t13_history.csv"), "w") do f
    ext_nodes = [(name, set[hi ? argmax(soc[set]) : argmin(soc[set])]) for (name, set, hi) in EXT]
    println(f, "t_s,", join(["soc_at_$(n)_node" for (n, _) in ext_nodes], ","),
            ",neg_interior3_min,neg_interior3_max,pos_interior3_min,pos_interior3_max,neg_min,neg_max,pos_min,pos_max")
    ineg = filter(i -> klass(i, 3.0) == "interior", neg); ipos = filter(i -> klass(i, 3.0) == "interior", pos)
    for k in eachindex(tlist)
        Fk = block(k); sk = Float64.(Fk[5, :])
        @printf(f, "%.3f,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", tlist[k], join([@sprintf("%.6f", sk[i]) for (_, i) in ext_nodes], ","),
                extrema(sk[ineg])..., extrema(sk[ipos])..., extrema(sk[neg])..., extrema(sk[pos])...)
    end
end

# regions: every node within δ of each extreme
open(joinpath(OUTD, "t13_regions.csv"), "w") do f
    println(f, "extreme,delta,nodes,columns_xy,z_layers,rolls,x_wp_min_mm,x_wp_max_mm,y_wp_min_mm,y_wp_max_mm,Z_min_mm," *
               "Z_max_mm,d_outer_max_mm,d_inner_min_mm,classes")
    for (name, set, hi) in EXT, δ in (0.002, TOL13)
        v = soc[set]; e = hi ? maximum(v) : minimum(v)
        sel = [i for i in set if (hi ? soc[i] >= e - δ : soc[i] <= e + δ)]
        cols = unique([(round(xw[i]; digits = 7), round(yw[i]; digits = 7), roll[i]) for i in sel])
        cls = Dict{String,Int}()
        for i in sel; cls[klass(i, 3.0)] = get(cls, klass(i, 3.0), 0) + 1; end
        @printf(f, "%s,%.3f,%d,%d,%d,%s,%.3f,%.3f,%.4f,%.4f,%.2f,%.2f,%.3f,%.3f,%s\n", name, δ, length(sel), length(cols),
                length(unique(round.(m.X[3, sel]; digits = 7))), join(sort(unique(roll[sel])), "+"),
                1e3 * minimum(xw[sel]), 1e3 * maximum(xw[sel]), 1e3 * minimum(yw[sel]), 1e3 * maximum(yw[sel]),
                1e3 * minimum(m.X[3, sel]), 1e3 * maximum(m.X[3, sel]), maximum(dout[sel]), minimum(din[sel]),
                join(["$k: $v" for (k, v) in sort(collect(cls))], "; "))
    end
end

# ------------------------------------------------------------------------------------------------ interior ranges
rng(v) = isempty(v) ? (NaN, NaN) : extrema(v)
argext(set, hi) = isempty(set) ? 0 : set[hi ? argmax(soc[set]) : argmin(soc[set])]
where_(i) = i == 0 ? "-" : @sprintf("%s r%d u%s l%s x_wp %.2f y_wp %.3f Z %.1f d_out %.2f", Q[i] === nothing ? "-" : Q[i].piece,
                                    roll[i], Q[i] === nothing ? "-" : Q[i].unit, Q[i] === nothing ? "-" : Q[i].layer,
                                    1e3 * xw[i], 1e3 * yw[i], 1e3 * m.X[3, i], dout[i])
open(joinpath(OUTD, "t13_interior.csv"), "w") do f
    println(f, "rule,cut_mm,neg_nodes,neg_min,neg_max,pos_nodes,pos_min,pos_max,neg_min_d,neg_max_d,pos_min_d,pos_max_d," *
               "neg_min_at,pos_max_at")
    for rule in ("ends", "ends+unpaired"), c in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
        keep = i -> dout[i] > c && din[i] > c && (rule == "ends" || !unp[i])
        sn = filter(keep, neg); sp = filter(keep, pos)
        a = rng(soc[sn]); b = rng(soc[sp])
        @printf(f, "%s,%.2f,%d,%.6f,%.6f,%d,%.6f,%.6f,%+.5f,%+.5f,%+.5f,%+.5f,%s,%s\n", rule, c, length(sn), a..., length(sp), b...,
                a[1] - REF13["neg"][1], a[2] - REF13["neg"][2], b[1] - REF13["pos"][1], b[2] - REF13["pos"][2],
                where_(argext(sn, false)), where_(argext(sp, true)))
    end
end
open(joinpath(OUTD, "t13_classes.csv"), "w") do f
    println(f, "class_3mm,electrode,nodes,min,max,min_at,max_at")
    for k in (1, 2), cname in ("outer sheet end", "inner sheet end", "unpaired outer negative", "unpaired core-facing positive", "interior")
        set = [i for i in (k == 1 ? neg : pos) if klass(i, 3.0) == cname]
        isempty(set) && continue
        a = rng(soc[set])
        @printf(f, "%s,%s,%d,%.6f,%.6f,%s,%s\n", cname, k == 1 ? "neg" : "pos", length(set), a..., where_(argext(set, false)),
                where_(argext(set, true)))
    end
end
open(joinpath(OUTD, "t13_zlayers.csv"), "w") do f
    println(f, "Z_mm,neg_min,neg_max,pos_min,pos_max,neg_min_interior3,neg_max_interior3,pos_min_interior3,pos_max_interior3")
    for z in zlev
        sn = [i for i in neg if abs(m.X[3, i] - z) < 1e-8]; sp = [i for i in pos if abs(m.X[3, i] - z) < 1e-8]
        isn = filter(i -> klass(i, 3.0) == "interior", sn); isp = filter(i -> klass(i, 3.0) == "interior", sp)
        @printf(f, "%.3f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", 1e3 * z, rng(soc[sn])..., rng(soc[sp])..., rng(soc[isn])...,
                rng(soc[isp])...)
    end
end

# the range over the nodes COMSOL's volume plots evaluate: pg37/pg38 draw the boundary of their selection (sel2: every
# negative coating; sel1: every positive one), each quadrilateral as two triangles. A face of a selected element is drawn
# when no element of the selection lies across it (faces between two selected domains are inside the selection); the
# breakdown also lists the faces between two different selected domains, which are not drawn
const HEXF = ((1, 2, 4, 3), (5, 6, 8, 7), (1, 2, 6, 5), (3, 4, 8, 7), (1, 3, 7, 5), (2, 4, 8, 6))
const PRIF = ((1, 2, 5, 4), (2, 3, 6, 5), (3, 1, 4, 6), (1, 2, 3), (4, 5, 6))
const PYRF = ((1, 2, 4, 3), (1, 2, 5), (2, 4, 5), (4, 3, 5), (3, 1, 5))
const TETF = ((1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4))
lfaces(n) = n == 8 ? HEXF : n == 6 ? PRIF : n == 5 ? PYRF : TETF
fkey(c, lf) = (v = sort([c[a] for a in lf]); length(v) == 3 ? (0, v...) : Tuple(v))
fowner = Dict{NTuple{4,Int},Vector{Int}}()
for e in 1:ne
    m.role[e] in (L3.R3_NEG, L3.R3_POS) || continue
    for lf in lfaces(length(m.conn[e]))
        push!(get!(fowner, fkey(m.conn[e], lf), Int[]), e)
    end
end
# every element's faces once more, to name what lies across each drawn face (the breakdown below)
fall = Dict{NTuple{4,Int},Vector{Int}}()
for e in 1:ne, lf in lfaces(length(m.conn[e]))
    k = fkey(m.conn[e], lf)
    haskey(fowner, k) && push!(get!(fall, k, Int[]), e)
end
drawn = falses(nn); ntri = Dict(L3.R3_NEG => 0, L3.R3_POS => 0)
brk = Dict{Tuple{Int,String},Int}()
for e in 1:ne
    m.role[e] in (L3.R3_NEG, L3.R3_POS) || continue
    for lf in lfaces(length(m.conn[e]))
        own = fowner[fkey(m.conn[e], lf)]
        any(o -> o != e && dom[o] == dom[e], own) && continue          # inside one domain
        nodes = [m.conn[e][a] for a in lf]
        nt = length(lf) == 4 ? 2 : 1
        across = [o for o in fall[fkey(m.conn[e], lf)] if o != e]
        inside = any(o -> m.role[o] == m.role[e], across)                # between two domains of the selection
        zface = all(i -> abs(m.X[3, i] - m.X[3, nodes[1]]) < 1e-9, nodes)
        key = (inside ? "not drawn, " : "") * (zface ? "z face" : "side") * " | " *
              (isempty(across) ? "nothing" : join(sort(unique([get(RNAME, m.role[o], string(m.role[o])) for o in across])), "+"))
        brk[(m.role[e], key)] = get(brk, (m.role[e], key), 0) + nt
        inside && continue
        drawn[nodes] .= true
        ntri[m.role[e]] += nt
    end
end
for ((r, key), v) in sort(collect(brk))
    say(@sprintf("      %s selection, faces %-40s %7d triangles", r == L3.R3_NEG ? "negative" : "positive", key, v))
end
dn = filter(i -> drawn[i], neg); dp = filter(i -> drawn[i], pos)
say(@sprintf("   volume-plot node set (the selections' boundaries): %d of %d negative, %d of %d positive nodes; drawn triangles %d / %d (pg37/pg38 resultinfo: 169632 each)",
             length(dn), length(neg), length(dp), length(pos), ntri[L3.R3_NEG], ntri[L3.R3_POS]))
say(@sprintf("   T13 over that set: negative %.5f .. %.5f, positive %.5f .. %.5f", rng(soc[dn])..., rng(soc[dp])...))
open(joinpath(OUTD, "t13_check.csv"), "a") do f
    for (name, set, j, q) in (("neg", dn, 1, "min"), ("neg", dn, 2, "max"), ("pos", dp, 1, "min"), ("pos", dp, 2, "max"))
        x = rng(soc[set])[j]; r = REF13[name][j]
        @printf(f, "%s,%s over the volume-plot nodes (%d; %d triangles),%.8f,,%.8f,%+.5f,%.3f,%s\n", name, q, length(set),
                ntri[name == "neg" ? L3.R3_NEG : L3.R3_POS], x, r, x - r, TOL13, abs(x - r) <= TOL13 ? "pass" : "FAIL")
    end
end

# ------------------------------------------------------------------------------------------------ outer-end profiles
zsel = (("top", zlev[end]), ("middle", zlev[(length(zlev)+1)÷2]), ("bottom", zlev[1]))
LAYERS = ((1, 2, 1, "unit 1 layer 2 negative (outermost, unpaired)"), (1, 4, 1, "unit 1 layer 4 negative"),
          (1, 6, 2, "unit 1 layer 6 positive"), (1, 8, 2, "unit 1 layer 8 positive"),
          (2, 2, 1, "unit 2 layer 2 negative (opposite unit 1's layer 8; unpaired beyond x_wp 62 mm)"))
open(joinpath(OUTD, "t13_profiles.csv"), "w") do f
    println(f, "roll,z_layer,Z_mm,unit,layer,electrode,x_wp_mm,nodes,soc_min,soc_max,soc_mean,c_l_min,c_l_max,coating")
    for r in (1, 2), (zn, z) in zsel, (u, l, k, lab) in LAYERS
        set = [i for i in (k == 1 ? neg : pos) if roll[i] == r && abs(m.X[3, i] - z) < 1e-8 && Q[i] !== nothing &&
               Q[i].piece === :LR && Q[i].unit == u && Q[i].layer == l && 1e3 * xw[i] >= 54.0]
        xs = sort(unique(round.(1e3 .* xw[set]; digits = 4)))
        for x in xs
            s = [i for i in set if abs(1e3 * xw[i] - x) < 1e-3]
            v = soc[s]
            @printf(f, "%d,%s,%.3f,%d,%d,%s,%.4f,%d,%.6f,%.6f,%.6f,%.2f,%.2f,%s\n", r, zn, 1e3 * z, u, l, k == 1 ? "neg" : "pos", x,
                    length(s), minimum(v), maximum(v), sum(v) / length(v), extrema(cl[s])..., lab)
        end
    end
end

# ------------------------------------------------------------------------------------------------ slide 24's window
# the roll's top and bottom faces for X 5..30 mm (the slide shows the outer sheet ends of both rolls, X about 6.6..28.3 mm)
wnode = falses(nn)
open(joinpath(WIN, "t13_window_faces.csv"), "w") do f
    println(f, "face,electrode,n1,n2,n3,n4")
    for e in 1:ne
        m.role[e] in (L3.R3_NEG, L3.R3_POS) || continue
        c = m.conn[e]
        all(i -> 0.005 <= m.X[1, i] <= 0.030, c) || continue
        for lf in lfaces(length(c))
            nodes = [c[a] for a in lf]
            for (fz, z) in (("top", Zr[2]), ("bottom", Zr[1]))
                all(i -> abs(m.X[3, i] - z) < 1e-8, nodes) || continue
                wnode[nodes] .= true
                @printf(f, "%s,%s,%s\n", fz, m.role[e] == L3.R3_NEG ? "neg" : "pos",
                        join(length(nodes) == 4 ? nodes : vcat(nodes, nodes[end]), ","))
            end
        end
    end
end
open(joinpath(WIN, "t13_window_nodes.csv"), "w") do f
    println(f, "node,X_mm,Y_mm,Z_mm,electrode,soc,roll,d_outer_end_mm,unpaired")
    for i in findall(wnode)
        @printf(f, "%d,%.5f,%.5f,%.3f,%s,%.6f,%d,%.4f,%s\n", i, (1e3 .* m.X[:, i])..., m.elec[i] == 1 ? "neg" : "pos", soc[i],
                roll[i], dout[i], unp[i])
    end
end
say("   slide-24 window: ", count(wnode), " face nodes written to ", WIN)

# ------------------------------------------------------------------------------------------------ Stage 3 (2D) runs
RUNS2D = (("s3_xsec_full_replay", "decoded top layer (dec0); N_r 40; rtol 1e-4"),
          ("s3_study_dec0_Nr10", "decoded top layer (dec0); N_r 10"),
          ("s3_study_st1_Nr10", "structured st1 (8/3/8 through; 10 mm along); N_r 10"),
          ("s3_study_st2_Nr10", "structured st2 (16/6/16 through; 5 mm along); N_r 10"))
open(joinpath(OUTD, "t13_mesh2d.csv"), "w") do f
    println(f, "run,mesh,nodes_electrode,quantity,value,diff_vs_reference,x_wp_mm,y_wp_mm,unit,layer,d_outer_end_mm,d_inner_end_mm,class_3mm")
    for (rn, lab) in RUNS2D
        p = joinpath(S3, rn, "fields.csv")
        isfile(p) || (say("   2D: ", rn, " has no fields.csv; skipped"); continue)
        rows = Tuple{Float64,Float64,Int,Float64}[]
        for l in eachline(p)
            startswith(l, "6120.000,") || continue
            c = split(l, ',')
            k = parse(Int, c[5]); k > 0 || continue
            push!(rows, (parse(Float64, c[3]), parse(Float64, c[4]), k, parse(Float64, c[11])))
        end
        isempty(rows) && (say("   2D: ", rn, " has no 6120 s rows; skipped"); continue)
        x2 = [X0 - r[1] for r in rows]; y2 = [Y0 - r[2] for r in rows]; k2 = [r[3] for r in rows]; v2 = [r[4] for r in rows]
        q2 = [locate(x2[j], y2[j], k2[j] == 1 ? :neg : :pos) for j in eachindex(rows)]
        do2 = [1e3 * d_outer(x2[j], y2[j]) for j in eachindex(rows)]; di2 = [1e3 * d_inner(x2[j], y2[j]) for j in eachindex(rows)]
        up2 = [unpaired(k2[j], q2[j], x2[j]) for j in eachindex(rows)]
        cls2 = j -> up2[j] ? (k2[j] == 1 ? "unpaired outer negative" : "unpaired core-facing positive") :
                    do2[j] <= 3 ? "outer sheet end" : di2[j] <= 3 ? "inner sheet end" : "interior"
        line = (qn, j, ref) -> begin
            q = q2[j]
            @printf(f, "%s,%s,%d,%s,%.6f,%s,%.4f,%.4f,%s,%s,%.4f,%.3f,%s\n", rn, lab, length(rows), qn, v2[j],
                    ref === nothing ? "" : @sprintf("%+.5f", v2[j] - ref), 1e3 * x2[j], 1e3 * y2[j],
                    q === nothing ? "-" : q.unit, q === nothing ? "-" : q.layer, do2[j], di2[j], cls2(j))
        end
        for (k, name) in ((1, "neg"), (2, "pos"))
            js = findall(==(k), k2)
            line("$(name)_min", js[argmin(v2[js])], REF13[name][1]); line("$(name)_max", js[argmax(v2[js])], REF13[name][2])
            for c in (1.0, 3.0)
                ji = [j for j in js if do2[j] > c && di2[j] > c && !up2[j]]
                line("$(name)_min_interior_$(Int(c))mm", ji[argmin(v2[ji])], nothing)
                line("$(name)_max_interior_$(Int(c))mm", ji[argmax(v2[ji])], nothing)
            end
            jo = [j for j in js if do2[j] <= 3.0]
            line("$(name)_min_outer_end_3mm", jo[argmin(v2[jo])], nothing); line("$(name)_max_outer_end_3mm", jo[argmax(v2[jo])], nothing)
        end
        # the along-sheet node spacing at the outer end: distinct x_wp of unit 1's coatings within 1 mm of it
        xs = sort(unique(round.([1e3 * x2[j] for j in eachindex(rows) if q2[j] !== nothing && q2[j].unit == 1 &&
                                 q2[j].piece === :LR && 1e3 * x2[j] >= 61.0]; digits = 4)))
        say(@sprintf("   2D %s: %d electrode nodes; x_wp nodes of unit 1 in 61..62 mm: %s", rn, length(rows), join(xs, " ")))
    end
end
say("== done")
