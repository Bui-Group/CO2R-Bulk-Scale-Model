# Stage 4 geometry (guide 2.4, 14.6): the unrolled sheet of one jelly roll (the half cell's roll, y_wp > 0 in the work
# plane, global Y < 13.25 mm) and the structured hexahedral thermal mesh of the half cell.
#
# The sheet. One roll is one continuous wound sandwich. Work-plane pieces (geometry.jl): lower-left LL and lower-right
# LR straight strips, upper-left UL and upper-right UR (mirrored; UR shifted outward by one unit), the left and right
# half-annuli. Units are counted from the outside (1..8); layer l of unit u sits at the same depth from the outside in
# every piece. Following the foil from its outer end (LR unit 1 at x = W_straight_short) inward:
#   LR(1) -> LL(1) -> annL(1) -> UL(1) -> UR(2) -> annR(2) -> LR(2) -> LL(2) -> annL(2) -> UL(2) -> UR(3) -> ...
#   ... -> UL(7) -> UR(8) -> annR(8) -> LR(8) -> LL(8) -> annL(8) -> UL(8) -> inner end at x = 0.
# Every piece has one along-grid shared by all its units, so the wound topology is local: cell B of unit u at an
# along-cell couples the Al foil of unit u with the Cu foil of unit u+1 in the SAME piece and along-cell (that cell
# of unit u+1 lies one winding further along the sheet: s + P(s)). Cell A of unit u couples Cu(u) and Al(u).
#   A: neg (layer 4) | sep (5) | pos (6) between Cu (3) and Al (7) of unit u
#   B: neg (layer 2 of u+1) | sep (layer 1 of u+1) | pos (layer 8 of u) between Cu (3) of u+1 and Al (7) of u
# Unpaired coatings (no counter-electrode across a separator): the outermost negative (layer 2 of the outermost unit,
# facing the can, A26) and the innermost positive (layer 8 of unit 8, facing the core). In the reduced model they
# carry no current (in-plane electrolyte transport is neglected, guide 1.4); their heat capacity is in the laminate.
# Areas of the planar local cells: the paired positive coating's straight-sided area (the reference integrates on
# straight-sided elements, A25) over the positive thickness, so the paired areas sum to V_intop3 / L_pos exactly.
#
# Coordinates: work plane (x, y) in metres; global X = X0 - x, Y = Y0 - y, Z = Z0 - (depth below the work plane).

using LinearAlgebra

const PIECES = (:LL, :annL, :UL, :UR, :annR, :LR)

struct AlongCell
    piece::Symbol
    j::Int                       # index within the piece's along-grid
    # straight: x range; annulus: chord c, sub-part i of m, chord angles (radians) and centre
    x0::Float64; x1::Float64
    c::Int; i::Int; m::Int
    φa::Float64; φb::Float64
    cx::Float64; cy::Float64
end

struct SheetGeo
    R::RollGeometry
    t::Vector{Float64}           # layer thicknesses of one unit, from the outside: sep neg Cu neg sep pos Al pos
    Lu::Float64; Th::Float64; yp::Float64; Wss::Float64; Wst::Float64
    RoL::Float64; RoR::Float64   # outer radii of the annuli (left: units 1..8; right: units 2..8)
    cyR::Float64                 # right annulus centre y
    X0::Float64; Y0::Float64; Z0::Float64; H::Float64
    cells::Dict{Symbol,Vector{AlongCell}}   # along-grid per piece
    units::Dict{Symbol,UnitRange{Int}}
end

"Layer depth from the outside of a unit: start offset of layer l."
layer_off(G::SheetGeo, l::Int) = sum(G.t[1:l-1]; init = 0.0)

"Does unit u exist at this along-cell?"
function unit_exists(G::SheetGeo, a::AlongCell, u::Int)
    u in G.units[a.piece] || return false
    (a.piece === :LR && u == 1) && return a.x1 <= G.Wss + 1e-12
    return true
end

"Radial range (r_in, r_out) of layer l of unit u in an annulus piece."
function layer_radii(G::SheetGeo, piece::Symbol, u::Int, l::Int)
    ro = piece === :annL ? G.RoL - (u - 1) * G.Lu : G.RoR - (u - 2) * G.Lu
    ro -= layer_off(G, l)
    return ro - G.t[l], ro
end

"y range (work plane) of layer l of unit u in a straight piece."
function layer_y(G::SheetGeo, piece::Symbol, u::Int, l::Int)
    ybot = G.yp - G.Th / 2
    a = ybot + (u - 1) * G.Lu + layer_off(G, l); b = a + G.t[l]
    piece in (:LL, :LR) && return a, b
    a2, b2 = 2G.yp - b, 2G.yp - a
    piece === :UL && return a2, b2
    return a2 + G.Lu, b2 + G.Lu                                         # UR: mirrored, moved out by one unit
end

"Cross-section area (m², straight-sided arcs) of layer l of unit u within the along-cell."
function cell_layer_area(G::SheetGeo, a::AlongCell, u::Int, l::Int)
    if a.piece in (:annL, :annR)
        r0, r1 = layer_radii(G, a.piece, u, l)
        return (r1^2 - r0^2) / 2 * sin(abs(a.φb - a.φa)) / a.m
    end
    return (a.x1 - a.x0) * G.t[l]
end

"Length along the sheet of the foil (layer l, a foil) of unit u in the along-cell (chord at the layer's mid radius)."
function cell_layer_length(G::SheetGeo, a::AlongCell, u::Int, l::Int)
    if a.piece in (:annL, :annR)
        r0, r1 = layer_radii(G, a.piece, u, l)
        return 2 * (r0 + r1) / 2 * sin(abs(a.φb - a.φa) / 2) / a.m
    end
    return a.x1 - a.x0
end

"Work-plane centre of layer l of unit u in the along-cell."
function cell_layer_centre(G::SheetGeo, a::AlongCell, u::Int, l::Int)
    if a.piece in (:annL, :annR)
        r0, r1 = layer_radii(G, a.piece, u, l); r = (r0 + r1) / 2
        f = (a.i - 0.5) / a.m
        pa = (cos(a.φa), sin(a.φa)); pb = (cos(a.φb), sin(a.φb))
        return a.cx + r * ((1 - f) * pa[1] + f * pb[1]), a.cy + r * ((1 - f) * pa[2] + f * pb[2])
    end
    y0, y1 = layer_y(G, a.piece, u, l)
    return (a.x0 + a.x1) / 2, (y0 + y1) / 2
end

"""Breakpoints of [a, b] with the given interior points, every interval split uniformly to at most dmax; an interval
equal to one of `force` (a, b, n) gets at least n cells."""
function split_line(a::Float64, b::Float64, pts::Vector{Float64}, dmax::Float64; force = ())
    p = sort(unique(vcat(a, b, filter(x -> a + 1e-12 < x < b - 1e-12, pts))))
    out = [p[1]]
    for k in 1:length(p)-1
        n = max(1, ceil(Int, (p[k+1] - p[k]) / dmax - 1e-9))
        for (fa, fb, fn) in force
            abs(fa - p[k]) < 1e-12 && abs(fb - p[k+1]) < 1e-12 && (n = max(n, fn))
        end
        for i in 1:n
            push!(out, p[k] + (p[k+1] - p[k]) * i / n)
        end
    end
    return out
end

"""Breakpoints of [a, b] with interior hard points `pts`; cell size h(x) = min(dmax, h0 + (r - 1) d(x)), d the
distance to the nearest of `refine` (geometric-like growth by r away from the refine points); each interval between
hard points is equidistributed in ∫ dx / h. With isempty(refine) this is split_line."""
function graded_line(a::Float64, b::Float64, pts::Vector{Float64}, dmax::Float64, refine::Vector{Float64}, h0::Float64, r::Float64;
                     force = ())
    isempty(refine) && return split_line(a, b, pts, dmax; force)
    p = sort(unique(vcat(a, b, filter(x -> a + 1e-12 < x < b - 1e-12, pts))))
    hfun(x) = min(dmax, h0 + (r - 1) * minimum(abs(x - q) for q in refine))
    out = [p[1]]
    for k in 1:length(p)-1
        xa, xb = p[k], p[k+1]
        xs = range(xa, xb; length = 4001)
        I = zeros(length(xs))
        for i in 2:length(xs)
            I[i] = I[i-1] + (xs[i] - xs[i-1]) * (1 / hfun(xs[i-1]) + 1 / hfun(xs[i])) / 2
        end
        n = max(1, ceil(Int, I[end] - 1e-9))
        for (fa, fb, fn) in force
            abs(fa - xa) < 1e-12 && abs(fb - xb) < 1e-12 && (n = max(n, fn))
        end
        for i in 1:n-1
            target = I[end] * i / n
            j = searchsortedlast(I, target)
            j = clamp(j, 1, length(xs) - 1)
            push!(out, xs[j] + (target - I[j]) / (I[j+1] - I[j]) * (xs[j+1] - xs[j]))
        end
        push!(out, xb)
    end
    return out
end

"""Build the sheet geometry. ds: maximum along-cell length in the straight strips (m); ntab: cells across each tab;
m_annulus: sub-parts per chord of the decoded mesh's straight-sided half-annuli (8 left, 6 right)."""
function build_sheet_geo(pt::ParamTable; ds = 0.01, ntab = 3, m_annulus = 1, nseg = decoded_nseg(), h_edge = 0.0, r_edge = 1.3)
    R = build_roll(pt)
    g(id) = pval(pt, "P." * id)
    Lu, Th, yp, Wss, W, H = g("L_unit"), g("Th_roll"), g("y_postion"), g("W_straight_short"), g("W_roll"), g("H_jr")
    Wst = W / 2 - Th / 2
    _, grows = read_csv_dicts(datapath("geometry.csv"))
    wp = only(r for r in grows if startswith(r["quantity"], "work plane origin"))["value"]
    X0, Y0, Z0 = parse.(Float64, split(strip(wp, ['(', ')', ' ']), ','))
    tabx = tab_ranges(pt)
    cells = Dict{Symbol,Vector{AlongCell}}()
    # straight strips: x breakpoints at the joint (0), the short strip's end (W_straight_short, LR) and the tab edges
    # h_edge > 0: graded toward the tab edges (cell size h_edge there, growth r_edge), where the sheet current funnels
    rn = h_edge > 0 ? [tabx.neg...] : Float64[]; rp = h_edge > 0 ? [tabx.pos...] : Float64[]
    xLL = graded_line(-Wst, 0.0, [tabx.neg[1], tabx.neg[2]], ds, rn, h_edge, r_edge; force = ((tabx.neg[1], tabx.neg[2], ntab),))
    xLR = graded_line(0.0, Wst, [Wss, tabx.pos[1], tabx.pos[2]], ds, rp, h_edge, r_edge; force = ((tabx.pos[1], tabx.pos[2], ntab),))
    xUL = split_line(-Wst, 0.0, Float64[], ds)
    xUR = split_line(0.0, Wst, Float64[], ds)
    for (p, xs) in ((:LL, xLL), (:LR, xLR), (:UL, xUL), (:UR, xUR))
        cells[p] = [AlongCell(p, k, xs[k], xs[k+1], 0, 0, 0, 0.0, 0.0, 0.0, 0.0) for k in 1:length(xs)-1]
    end
    # half-annuli: the decoded mesh's straight-sided chords, in the spiral direction
    nL, nR = nseg
    cyR = yp + Lu / 2
    for (p, n, φ0, cx, cy) in ((:annL, nL, 3π / 2, -Wst, yp), (:annR, nR, π / 2, Wst, cyR))
        v = AlongCell[]
        dφ = π / n
        for c in 1:n, i in 1:m_annulus
            φa = φ0 - (c - 1) * dφ; φb = φa - dφ
            push!(v, AlongCell(p, length(v) + 1, 0.0, 0.0, c, i, m_annulus, φa, φb, cx, cy))
        end
        cells[p] = v
    end
    units = Dict(:LL => 1:8, :UL => 1:8, :annL => 1:8, :LR => 1:8, :UR => 2:8, :annR => 2:8)
    round(Int, g("N_units")) == 8 || error("the unit ranges assume 8 windings")
    return SheetGeo(R, R.layer_t, Lu, Th, yp, Wss, Wst, Th / 2, (Th - Lu) / 2, cyR, X0, Y0, Z0, H, cells, units)
end

"""Tab x ranges (work plane, m) from the decoded tab domains (data/geometry_domains.csv): positive on LR, negative on
LL (guide 28.9: tab edges at 40, 58 and -60, -42 mm)."""
function tab_ranges(pt::ParamTable)
    _, rows = read_csv_dicts(datapath("geometry_domains.csv"))
    _, grows = read_csv_dicts(datapath("geometry.csv"))
    wp = only(r for r in grows if startswith(r["quantity"], "work plane origin"))["value"]
    X0 = parse(Float64, split(strip(wp, ['(', ')', ' ']), ',')[1])
    rng(role) = begin
        rs = [r for r in rows if r["role"] == role]
        a = minimum(parse(Float64, r["xmin"]) for r in rs); b = maximum(parse(Float64, r["xmax"]) for r in rs)
        (X0 - b, X0 - a)
    end
    return (pos = rng("pos_tab"), neg = rng("neg_tab"))
end

"The along-cells of the foil of the sheet in spiral order from the outer end: a vector of (piece, unit, cell index)."
function spiral_order(G::SheetGeo)
    seq = Tuple{Symbol,Int,Int}[]
    rev(p) = reverse(eachindex(G.cells[p]))
    fwd(p) = eachindex(G.cells[p])
    for k in rev(:LR)
        unit_exists(G, G.cells[:LR][k], 1) && push!(seq, (:LR, 1, k))
    end
    for k in rev(:LL); push!(seq, (:LL, 1, k)); end
    for k in fwd(:annL); push!(seq, (:annL, 1, k)); end
    for k in fwd(:UL); push!(seq, (:UL, 1, k)); end
    for u in 2:8
        for k in fwd(:UR); push!(seq, (:UR, u, k)); end
        for k in fwd(:annR); push!(seq, (:annR, u, k)); end
        for k in rev(:LR); push!(seq, (:LR, u, k)); end
        for k in rev(:LL); push!(seq, (:LL, u, k)); end
        for k in fwd(:annL); push!(seq, (:annL, u, k)); end
        for k in fwd(:UL); push!(seq, (:UL, u, k)); end
    end
    return seq
end

"Global (X, Y) of a work-plane point."
to_global(G::SheetGeo, x, y) = (G.X0 - x, G.Y0 - y)

"Graded z faces over the roll height, finer at the top (q = largest / smallest cell); returned as global Z (m)."
function z_faces_roll(G::SheetGeo, Nz::Int, q::Float64)
    r = Nz > 1 ? q^(1 / (Nz - 1)) : 1.0
    w = [r^(Nz - i) for i in 1:Nz]                 # largest at the bottom
    w .*= G.H / sum(w)
    zb = G.Z0 - G.H
    return [zb; zb .+ cumsum(w)]
end
