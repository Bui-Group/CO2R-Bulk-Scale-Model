# Geometry of the jelly rolls: the 2D cross-section exactly as the reference's work-plane sequence builds it (model
# report section 2.2.2.1, guide section 28.9), every layer piece with its material, area, and the core. Work-plane
# coordinates in metres; the global frame is X = X_wp0 - x, Y = Y_wp0 - y (guide section 28.9; data/geometry.csv).
#
# Layer order of one winding unit, from the outside of the roll inward (circle and rectangle layer lists of c1, r1):
#   sep, neg, Cu, neg, sep, pos, Al, pos
# The core-facing positive coating (layer 8 of the innermost unit, 13 domains per roll in the reference) faces no
# negative electrode: it is excluded from the capacity integral intop3 (guide section 7.1).

struct GeoPiece
    shape::Symbol               # :rect or :halfannulus
    part::Symbol                # :lower_left, :upper_left, :lower_right, :upper_right, :annulus_left, :annulus_right
    material::Symbol            # :sep, :neg, :Cu, :pos, :Al
    unit::Int                   # winding unit counted from the outside (1..8); 0 for the closing separator
    layer::Int                  # 1..8 within the unit; 0 for the closing separator
    x0::Float64; x1::Float64    # rect: x range; annulus: centre x and unused
    y0::Float64; y1::Float64    # rect: y range; annulus: centre y and unused
    r0::Float64; r1::Float64    # annulus radii (inner, outer)
    side::Int                   # annulus: -1 left half (90..270 deg), +1 right half
end

"""Area of a piece. `nseg` = (left, right) angular elements per half-annulus: 0 gives the exact arcs (what the
reference integrates with its quadratic geometry shape functions); n > 0 the straight-sided polygon of n segments
(what a sum of element volumes over the decoded vertices gives)."""
function area(p::GeoPiece; nseg = (0, 0))
    p.shape === :rect && return (p.x1 - p.x0) * (p.y1 - p.y0)
    n = p.side < 0 ? nseg[1] : nseg[2]
    f = n == 0 ? 1.0 : sin(π / n) / (π / n)
    return f * π * (p.r1^2 - p.r0^2) / 2
end

struct RollGeometry
    pieces::Vector{GeoPiece}
    core_area::Float64
    core_parts::Vector{NamedTuple}
    H_jr::Float64
    L_unit::Float64
    layer_t::Vector{Float64}
    layer_mat::Vector{Symbol}
end

"""Reconstruct one roll (the upper one in work-plane coordinates, y_postion > 0). The second roll is its mirror about
y = 0 (mir1), with identical areas."""
function build_roll(pt::ParamTable)
    g(id) = pval(pt, "P." * id)
    Ls, Ln, Lc, Lp, La = g("L_sep"), g("L_neg"), g("L_neg_cc"), g("L_pos"), g("L_pos_cc")
    Th, W, yp, Nu, Lu = g("Th_roll"), g("W_roll"), g("y_postion"), round(Int, g("N_units")), g("L_unit")
    Wss, H = g("W_straight_short"), g("H_jr")
    abs(Lu - (2(Ls + Ln + Lp) + Lc + La)) < 1e-12 || error("L_unit inconsistent")
    t = [Ls, Ln, Lc, Ln, Ls, Lp, La, Lp]
    mat = [:sep, :neg, :Cu, :neg, :sep, :pos, :Al, :pos]
    P = GeoPiece[]
    Wst = W / 2 - Th / 2                                     # straight length, 75 mm
    xL = Th / 2 - W / 2                                      # -75 mm: left straight start, left circle centre
    ybot = yp - Th / 2                                       # outer edge of the lower straight parts
    # --- straight unit stacks: lower edge y_lo, layers from the outside (bottom) up; flip = mirrored stack
    function stack!(part, x0, x1, y_lo, units, flip_about, shift)
        for u in units
            yb = y_lo + (u - 1) * Lu
            for (k, (tk, mk)) in enumerate(zip(t, mat))
                a = yb + sum(t[1:k-1]); b = a + tk
                if flip_about !== nothing
                    a, b = 2flip_about - b + shift, 2flip_about - a + shift
                end
                push!(P, GeoPiece(:rect, part, mk, u, k, x0, x1, a, b, 0, 0, 0))
            end
        end
        a = y_lo + Nu * Lu; b = a + Ls                       # closing separator r36
        if flip_about !== nothing
            a, b = 2flip_about - b + shift, 2flip_about - a + shift
        end
        push!(P, GeoPiece(:rect, part, :sep, 0, 0, x0, x1, a, b, 0, 0, 0))
    end
    stack!(:lower_left, xL, 0.0, ybot, 1:Nu, nothing, 0.0)          # r1, arr1, r36
    stack!(:upper_left, xL, 0.0, ybot, 1:Nu, yp, 0.0)               # mir2
    # lower right: r15 (unit 1, short, x 0..W_straight_short) and copy1 of arr1(2..8), r36 shifted by 75 mm
    for (k, (tk, mk)) in enumerate(zip(t, mat))
        a = ybot + sum(t[1:k-1])
        push!(P, GeoPiece(:rect, :lower_right, mk, 1, k, 0.0, Wss, a, a + tk, 0, 0, 0))
    end
    stack!(:lower_right, 0.0, Wst, ybot, 2:Nu, nothing, 0.0)
    # upper right: mir3 of the copies about y_postion, then mov1 by +L_unit
    stack!(:upper_right, 0.0, Wst, ybot, 2:Nu, yp, Lu)
    # --- half-annuli: layers from the outer radius inward
    function annulus!(part, cx, cy, Ro, nunits, side)
        r = Ro
        for u in 1:nunits, (k, (tk, mk)) in enumerate(zip(t, mat))
            push!(P, GeoPiece(:halfannulus, part, mk, u, k, cx, 0, cy, 0, r - tk, r, side)); r -= tk
        end
        push!(P, GeoPiece(:halfannulus, part, :sep, 0, 0, cx, 0, cy, 0, r - Ls, r, side)); r -= Ls
        return r                                              # core radius
    end
    rcL = annulus!(:annulus_left, xL, yp, Th / 2, Nu, -1)                         # c1: 65 layers
    rcR = annulus!(:annulus_right, W / 2 - Th / 2, yp + Lu / 2, (Th - Lu) / 2, Nu - 1, +1)   # c3: 57 layers
    # renumber the right annulus units 2..8 so that "unit" means the same winding everywhere
    for (i, p) in enumerate(P)
        if p.part === :annulus_right && p.unit > 0
            P[i] = GeoPiece(p.shape, p.part, p.material, p.unit + 1, p.layer, p.x0, p.x1, p.y0, p.y1, p.r0, p.r1, p.side)
        end
    end
    # The reference has no separator on the outer surface of the roll (the separator facing the can): the decoded mesh
    # has none there (Stage 0, scripts/stage0_crosssection.py), consistent with the domain deletions del1 and del2 of
    # the sequence. The outer surface is unit 1's outer separator, and on the lower right beyond the outer sheet end
    # (x > W_straight_short) unit 2's outer separator.
    keep = trues(length(P))
    for (i, p) in enumerate(P)
        p.material === :sep && p.layer == 1 || continue
        if p.unit == 1 || (p.unit == 2 && p.part in (:upper_right, :annulus_right))
            keep[i] = false
        elseif p.unit == 2 && p.part === :lower_right
            P[i] = GeoPiece(p.shape, p.part, p.material, p.unit, p.layer, p.x0, Wss, p.y0, p.y1, p.r0, p.r1, p.side)
        end
    end
    P = P[keep]
    # --- core: inside the closing separators
    yc_lo = ybot + Nu * Lu + Ls                                      # top of the lower closing separator
    yc_hiL = 2yp - yc_lo                                             # bottom of the upper-left closing separator
    yc_hiR = yc_hiL + Lu                                             # upper right is moved up by one unit
    parts = [(name = :core_left_disk, area = π * rcL^2 / 2),
             (name = :core_left_rect, area = (0.0 - xL) * (yc_hiL - yc_lo)),
             (name = :core_right_rect, area = Wst * (yc_hiR - yc_lo)),
             (name = :core_right_disk, area = π * rcR^2 / 2)]
    # consistency of the joints: the half-disk diameters equal the straight core heights
    abs(2rcL - (yc_hiL - yc_lo)) < 1e-12 || error("left core height mismatch")
    abs(2rcR - (yc_hiR - yc_lo)) < 1e-12 || error("right core height mismatch")
    return RollGeometry(P, sum(p.area for p in parts), parts, H, Lu, t, mat)
end

"Areas per material of one roll; :pos_inner is the core-facing positive coating (excluded from intop3)."
function material_areas(R::RollGeometry; nseg = (0, 0))
    A = Dict{Symbol,Float64}(:sep => 0.0, :neg => 0.0, :Cu => 0.0, :pos => 0.0, :Al => 0.0, :pos_inner => 0.0)
    for p in R.pieces
        A[p.material] += area(p; nseg)
        if p.material === :pos && p.unit == 8 && p.layer == 8
            A[:pos_inner] += area(p; nseg)
        end
    end
    fL = nseg[1] == 0 ? 1.0 : sin(π / nseg[1]) / (π / nseg[1])
    fR = nseg[2] == 0 ? 1.0 : sin(π / nseg[2]) / (π / nseg[2])
    A[:core] = R.core_parts[1].area * fL + R.core_parts[2].area + R.core_parts[3].area + R.core_parts[4].area * fR
    return A
end

"Stage-0 volume table: reconstructed volumes of both rolls against the decoded mesh (data/comsol_mesh_stats.csv)."
function volume_check(pt::ParamTable, R::RollGeometry; nseg = (0, 0))
    A = material_areas(R; nseg)
    V(k) = 2 * A[k] * R.H_jr
    _, rows = read_csv_dicts(datapath("comsol_mesh_stats.csv"))
    dec = Dict(r["element_type"] => (tryparse(Float64, r["count"]) === nothing ? NaN : parse(Float64, r["count"])) for r in rows)
    _, drows = read_csv_dicts(datapath("geometry.csv"))
    intop3 = parse(Float64, only(r for r in drows if startswith(r["quantity"], "positive electrode volume in intop3"))["value"])
    table = [(name = "positive (all)", ours = V(:pos), decoded = dec["volume_pos"]),
             (name = "positive (intop3: paired)", ours = V(:pos) - V(:pos_inner), decoded = intop3),
             (name = "negative", ours = V(:neg), decoded = dec["volume_neg"]),
             (name = "separator", ours = V(:sep), decoded = dec["volume_sep"]),
             (name = "cores", ours = V(:core), decoded = dec["volume_roll_core_sep"]),
             (name = "Cu foil", ours = V(:Cu), decoded = dec["volume_neg_cc_foil"]),
             (name = "Al foil", ours = V(:Al), decoded = dec["volume_pos_cc_foil"])]
    return [(; r..., rel = (r.ours - r.decoded) / r.decoded) for r in table]
end

"""I_1C = Qcell/3600 s, Qcell = intop3(21190 x 0.89) F eps_s,pos over the 374 paired positive domains (T1).

`QCELL_GEOM = :reference` (default) integrates, as the reference does, over straight-sided elements: its component
compiles with "Geometry shape function: Linear Lagrange" (the first of the three lines of every compile log, in the
order of the component-geometry map geom2, then the two particle extra dimensions; guide A25), so the arcs are the
decoded mesh's chords (`nseg` angular elements per half-annulus, data/decoded_cross_section.csv): 17.2056 A.
`QCELL_GEOM = :exact_arcs` integrates the circular arcs: 17.2446 A (+0.23 %)."""
function one_c_current(pt::ParamTable, R::RollGeometry; QCELL_GEOM::Symbol = :reference)
    nseg = QCELL_GEOM === :reference ? decoded_nseg() : QCELL_GEOM === :exact_arcs ? (0, 0) :
           error("QCELL_GEOM = $QCELL_GEOM")
    A = material_areas(R; nseg)
    Vi = 2 * (A[:pos] - A[:pos_inner]) * R.H_jr
    ccap, dsoc = qcell_numbers(pt)
    return Vi * ccap * dsoc * F_CONST * pval(pt, "P.epss_pos") / 3600, Vi
end

"Angular elements per half-annulus of the reference's mesh (left, right), counted on the decoded mesh."
function decoded_nseg()
    _, rows = read_csv_dicts(datapath("decoded_cross_section.csv"))
    d = Dict(r["quantity"] => parse(Float64, r["value"]) for r in rows)
    return (round(Int, d["angular_elements_left_half_annulus"]), round(Int, d["angular_elements_right_half_annulus"]))
end

"Layer outlines for plotting (work-plane mm): one polygon per piece, arcs sampled every 2 degrees."
function piece_polygon(p::GeoPiece)
    if p.shape === :rect
        return [(p.x0, p.y0), (p.x1, p.y0), (p.x1, p.y1), (p.x0, p.y1)]
    end
    θ = p.side < 0 ? range(π / 2, 3π / 2; length = 91) : range(-π / 2, π / 2; length = 91)
    outer = [(p.x0 + p.r1 * cos(a), p.y0 + p.r1 * sin(a)) for a in θ]
    inner = [(p.x0 + p.r0 * cos(a), p.y0 + p.r0 * sin(a)) for a in reverse(θ)]
    return vcat(outer, inner)
end
