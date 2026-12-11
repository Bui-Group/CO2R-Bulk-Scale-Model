# Our own structured mesh of the roll cross-section (guide §14.5 task 1, the first piece of sub-stage 3M): built from
# the work-plane reconstruction of geometry.jl, conforming through the layers, every material interface a mesh line.
#
# Every layer piece is a tensor grid: through the thickness, the Stage-1 element counts per material (coatings graded
# two-sided toward both faces, ratio q); along the sheet, the common breakpoints of its part (straight parts: uniform
# spacing ≤ hs between the key points: the part ends, the tab edges, the outer sheet end; half-annuli: nθ equal angles,
# straight-sided like the reference's mesh, A25). Shared nodes are merged by position, so the pieces of one part and
# the parts that meet at x = 0 and at the half-annulus junctions conform node for node.
#
# The cores: the straight core rectangles are tensor grids (the parts' breakpoints × a uniform y spacing); each core
# half-disk is a polar grid on the annulus angles (rings at the core rectangle's y nodes, triangles at the centre). At
# the inner sheet end (x = 0) the right core faces the ends of the innermost layers of the upper-left part over one
# unit thickness; a column of triangles joins those nodes to the right core's own y nodes (the only triangles of the
# mesh besides the disk centres).
#
# Returns (xy, conn, reg, core, tabs) in global coordinates, like load_xsec: X = 87.5 mm − x_wp, Y = 13.25 mm − y_wp.

"Positions of the tensor-grid nodes along [a, b] through the key points: uniform spacing ≤ h between keys."
function keyed_grid(keys::Vector{Float64}, h::Float64)
    k = sort(unique(keys))
    out = [k[1]]
    for i in 1:length(k)-1
        n = max(1, ceil(Int, (k[i+1] - k[i]) / h - 1e-9))
        for j in 1:n
            push!(out, j == n ? k[i+1] : k[i] + (k[i+1] - k[i]) * j / n)
        end
    end
    return out
end

"cos and sin of θ, exact at the multiples of π/2."
function cs_exact(θ)
    m = θ / (π / 2)
    if abs(m - round(m)) < 1e-12
        k = mod(round(Int, m), 4)
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[k+1]
    end
    return (cos(θ), sin(θ))
end

"""Structured mesh of roll 1 (see the file header). Keywords: through-thickness elements per material (`Nneg`,
`Nsep`, `Npos` with grading `qneg`, `qpos` as Stage 1; `Ncu`, `Nal` for the foils), `hs` the largest element length
along the straight parts, `nθ` = (left, right) straight-sided chords per half-annulus (the reference's mesh: 8, 6), each
split into `msub` elements along the chord (the same polygon at every refinement), `ncore`
the core rectangles' elements across the left core height."""
function structured_xsec(pt::ParamTable; Nneg = 16, Nsep = 6, Npos = 16, qneg = 1.25, qpos = 1.25, Ncu = 1, Nal = 1,
                         hs = 5e-3, nθ = (8, 6), msub = 1, ncore = 8)
    iseven(ncore) || error("ncore must be even (the core centres are nodes)")
    R = build_roll(pt)
    g(id) = pval(pt, "P." * id)
    Th, W, yp, Lu, Ls = g("Th_roll"), g("W_roll"), g("y_postion"), g("L_unit"), g("L_sep")
    Wss = g("W_straight_short")
    X0, Y0 = 0.0875, 0.01325
    xL = Th / 2 - W / 2; Wst = W / 2 - Th / 2
    cL = (xL, yp); cR = (Wst, yp + Lu / 2)
    # tab footprints (global boxes) -> work-plane x key points
    _, trows = read_csv_dicts(joinpath(datapath("xsec"), "roll1_tabs.csv"))
    tabs = [(r["role"] == "pos_tab" ? REG_AL : REG_CU,
             (parse(Float64, r["xmin"]), parse(Float64, r["xmax"]), parse(Float64, r["ymin"]), parse(Float64, r["ymax"])))
            for r in trows]
    tabx = unique(vcat([[X0 - t[2][1], X0 - t[2][2]] for t in tabs]...))
    BL = keyed_grid(vcat([xL, 0.0], filter(x -> xL < x < 0, tabx)), hs)
    BR = keyed_grid(vcat([0.0, Wss, Wst], filter(x -> 0 < x < Wst, tabx)), hs)
    # through-thickness widths per material
    t_of = Dict(:neg => g("L_neg"), :sep => Ls, :pos => g("L_pos"), :Cu => g("L_neg_cc"), :Al => g("L_pos_cc"))
    widths(m) = m === :neg ? graded_two_sided(Nneg, t_of[:neg], qneg) : m === :pos ? graded_two_sided(Npos, t_of[:pos], qpos) :
                m === :sep ? fill(Ls / Nsep, Nsep) : m === :Cu ? fill(t_of[:Cu] / Ncu, Ncu) : fill(t_of[:Al] / Nal, Nal)
    regof = Dict(:neg => REG_NEG, :sep => REG_SEP, :pos => REG_POS, :Cu => REG_CU, :Al => REG_AL)
    # nodes, merged by position (spatial hash, 10 nm cells, 0.1 nm tolerance)
    pts = Vector{NTuple{2,Float64}}(); hgrid = Dict{NTuple{2,Int},Vector{Int}}()
    cell_of(p) = (floor(Int, p[1] / 1e-8), floor(Int, p[2] / 1e-8))
    function node!(p)
        c = cell_of(p)
        for dx in -1:1, dy in -1:1
            for k in get(hgrid, (c[1] + dx, c[2] + dy), Int[])
                q = pts[k]
                (abs(q[1] - p[1]) < 1e-10 && abs(q[2] - p[2]) < 1e-10) && return k
            end
        end
        push!(pts, p); push!(get!(hgrid, c, Int[]), length(pts))
        return length(pts)
    end
    conn = Vector{Vector{Int}}(); reg = Int[]; core = Bool[]
    function elem!(ids, r, iscore)
        P = [pts[i] for i in ids]
        a = sum(P[k][1] * P[mod1(k + 1, length(P))][2] - P[mod1(k + 1, length(P))][1] * P[k][2] for k in eachindex(P))
        abs(a) > 0 || error("degenerate element")
        push!(conn, a > 0 ? ids : reverse(ids)); push!(reg, r); push!(core, iscore)
    end
    function tensor!(xs, ys, r, iscore; map = (x, y) -> (x, y))
        ids = [node!(map(x, y)) for x in xs, y in ys]
        for i in 1:length(xs)-1, j in 1:length(ys)-1
            elem!([ids[i, j], ids[i+1, j], ids[i+1, j+1], ids[i, j+1]], r, iscore)
        end
        return ids
    end
    # half-annuli: n straight-sided chords (the reference's), each split into msub equal parts along the chord, so the
    # geometry is the same polygon at every refinement; positions are chord parameters sp in [0, n]
    θs(side, n) = [k / msub for k in 0:n*msub]
    angle(side, n, i) = side < 0 ? π / 2 + π * i / n : -π / 2 + π * i / n
    polar(c, side, n) = (sp, ρ) -> begin
        i = min(floor(Int, sp + 1e-12), n - 1); t = sp - i
        a = cs_exact(angle(side, n, i)); b = cs_exact(angle(side, n, i + 1))
        (c[1] + ρ * ((1 - t) * a[1] + t * b[1]), c[2] + ρ * ((1 - t) * a[2] + t * b[2]))
    end
    # --- the layer pieces
    for p in R.pieces
        w = widths(p.material)
        if p.shape === :rect
            B = p.part in (:lower_left, :upper_left) ? BL : BR
            xs = [x for x in B if p.x0 - 1e-12 <= x <= p.x1 + 1e-12]
            (abs(xs[1] - p.x0) < 1e-12 && abs(xs[end] - p.x1) < 1e-12) || error("piece ends are not breakpoints")
            ys = [p.y0; p.y0 .+ cumsum(w)]; ys[end] = p.y1
            tensor!(xs, ys, regof[p.material], false)
        else
            n = p.side < 0 ? nθ[1] : nθ[2]
            ρs = [p.r0; p.r0 .+ cumsum(w)]; ρs[end] = p.r1
            tensor!(θs(p.side, n), ρs, regof[p.material], false; map = polar((p.x0, p.y0), p.side, n))
        end
    end
    # --- the cores
    ybot = yp - Th / 2
    yc_lo = ybot + round(Int, g("N_units")) * Lu + Ls
    yc_hiL = 2yp - yc_lo; yc_hiR = yc_hiL + Lu
    rcL = (yc_hiL - yc_lo) / 2; rcR = (yc_hiR - yc_lo) / 2
    YL = [yc_lo + (yc_hiL - yc_lo) * j / ncore for j in 0:ncore]; YL[end] = yc_hiL
    nR = 2 * cld(round(Int, ncore * rcR / rcL), 2)
    YR = [yc_lo + (yc_hiR - yc_lo) * j / nR for j in 0:nR]; YR[end] = yc_hiR
    tensor!(BL, YL, REG_SEP, true)                                   # left core rectangle
    tensor!(BR[2:end], YR, REG_SEP, true)                            # right core rectangle beyond the joint column
    # the joint column x in [0, BR[2]]: left edge = the left core's nodes and the layer ends of the upper-left part
    left = [node!((0.0, y)) for y in YL]
    for (k, q) in enumerate(pts)
        if abs(q[1]) < 1e-12 && yc_hiL + 1e-12 < q[2] <= yc_hiR + 1e-12
            push!(left, k)
        end
    end
    sort!(unique!(left); by = k -> pts[k][2])
    right = [node!((BR[2], y)) for y in YR]
    i = 1; j = 1
    while i < length(left) || j < length(right)
        if j == length(right) || (i < length(left) && pts[left[i+1]][2] <= pts[right[j+1]][2])
            elem!([left[i], right[j], left[i+1]], REG_SEP, true); i += 1
        else
            elem!([left[i], right[j], right[j+1]], REG_SEP, true); j += 1
        end
    end
    # the half-disks: polar grids, rings at the rectangles' y nodes (symmetric about the centres), centre fan
    for (c, Y, side, n) in ((cL, YL, -1, nθ[1]), (cR, YR, +1, nθ[2]))
        ρa = sort(abs.(Y .- c[2])); ρ = [ρa[1]]
        for r in ρa[2:end]
            r - ρ[end] > 1e-12 && push!(ρ, r)
        end
        ρ[end] = side < 0 ? rcL : rcR
        ρ[1] < 1e-12 || error("core rings: the centre is not a node")
        θ = θs(side, n)
        ids = [node!(polar(c, side, n)(a, r)) for a in θ, r in ρ[2:end]]
        o = node!((c[1], c[2]))
        for a in 1:length(θ)-1
            elem!([o, ids[a, 1], ids[a+1, 1]], REG_SEP, true)
            for k in 1:length(ρ)-2
                elem!([ids[a, k], ids[a, k+1], ids[a+1, k+1], ids[a+1, k]], REG_SEP, true)
            end
        end
    end
    # global coordinates (the work plane is rotated by π: orientation preserved)
    xy = zeros(2, length(pts))
    for (k, q) in enumerate(pts)
        xy[1, k] = X0 - q[1]; xy[2, k] = Y0 - q[2]
    end
    conforming_check(xy, conn)
    return xy, conn, reg, BitVector(core), tabs
end

"""Every interior edge is shared by two elements at most, and no boundary node lies inside a boundary edge of another
element (no hanging nodes). Returns the number of boundary edges."""
function conforming_check(xy, conn)
    ecount = Dict{NTuple{2,Int},Int}()
    for nodes in conn, k in eachindex(nodes)
        a, b = nodes[k], nodes[mod1(k + 1, length(nodes))]
        key = a < b ? (a, b) : (b, a)
        ecount[key] = get(ecount, key, 0) + 1
    end
    maximum(values(ecount)) <= 2 || error("an edge is shared by more than two elements")
    bnd = [k for (k, v) in ecount if v == 1]
    bnodes = unique!(reduce(vcat, [[a, b] for (a, b) in bnd]))
    h = 2e-4                                                # edge buckets of 0.2 mm
    cellr(v) = floor(Int, v / h)
    buckets = Dict{NTuple{2,Int},Vector{Int}}()
    for (k, (a, b)) in enumerate(bnd)
        for gx in cellr(min(xy[1, a], xy[1, b])):cellr(max(xy[1, a], xy[1, b])),
            gy in cellr(min(xy[2, a], xy[2, b])):cellr(max(xy[2, a], xy[2, b]))
            push!(get!(buckets, (gx, gy), Int[]), k)
        end
    end
    nhang = 0
    for i in bnodes
        p = xy[:, i]
        for k in get(buckets, (cellr(p[1]), cellr(p[2])), Int[])
            a, b = bnd[k]
            (i == a || i == b) && continue
            pa, pb = xy[:, a], xy[:, b]
            L2 = sum(abs2, pb .- pa)
            s = sum((p .- pa) .* (pb .- pa)) / L2
            d = p .- (pa .+ s .* (pb .- pa))
            (1e-9 < s < 1 - 1e-9 && sqrt(sum(abs2, d)) < 1e-10) && (nhang += 1)
        end
    end
    nhang == 0 || error("$nhang hanging nodes on boundary edges")
    return length(bnd)
end

# ------------------------------------------------------------------------------------------------ sheet coordinates
"""Where a work-plane point (x, y) (m) lies in the wound sheet of roll 1: the piece (:LR, :LL, :annL, :UL, :UR, :annR
as in sheet3d.jl, or :core), the unit (1 outermost .. 8; the closing separator counts with unit 8), the layer (1..8 from
the unit's outside; 0 the closing separator), and s, the arc length along the unit's centre line from the outer sheet
end (LR of unit 1 at x = W_straight_short), following the spiral order of sheet3d.jl (LR → LL → annL → UL → UR of the
next unit → annR → LR ...). Straight parts are measured in x, half-annuli on exact arcs at the unit's centre radius.
Returns `nothing` outside the roll."""
function sheet_position(R::RollGeometry, pt::ParamTable, x::Real, y::Real; tol = 1e-12)
    g(id) = pval(pt, "P." * id)
    Th, W, yp, Lu, Wss = g("Th_roll"), g("W_roll"), g("y_postion"), g("L_unit"), g("W_straight_short")
    Wst = W / 2 - Th / 2
    hit = nothing
    for p in R.pieces
        if p.shape === :rect
            (p.x0 - tol <= x <= p.x1 + tol && p.y0 - tol <= y <= p.y1 + tol) && (hit = p; break)
        else
            r = hypot(x - p.x0, y - p.y0)
            onside = p.side < 0 ? x <= p.x0 + tol : x >= p.x0 - tol
            (onside && p.r0 - tol <= r <= p.r1 + tol) && (hit = p; break)
        end
    end
    hit === nothing && return nothing
    part = Dict(:lower_right => :LR, :lower_left => :LL, :annulus_left => :annL, :upper_left => :UL,
                :upper_right => :UR, :annulus_right => :annR)[hit.part]
    u = hit.unit == 0 ? round(Int, g("N_units")) : hit.unit
    return (piece = part, unit = u, layer = hit.layer, s = sheet_s(pt, part, u, x, y))
end

"Centre-line radius of unit u in a half-annulus (exact arcs)."
unit_radius(pt::ParamTable, piece::Symbol, u::Int) = begin
    g(id) = pval(pt, "P." * id)
    Th, Lu = g("Th_roll"), g("L_unit")
    piece === :annL ? Th / 2 - (u - 1) * Lu - Lu / 2 : (Th - Lu) / 2 - (u - 2) * Lu - Lu / 2
end

"Arc length from the outer sheet end to the start of each segment of unit u, and the segment lengths."
function sheet_segments(pt::ParamTable, u::Int)
    g(id) = pval(pt, "P." * id)
    Th, W, Wss = g("Th_roll"), g("W_roll"), g("W_straight_short")
    Wst = W / 2 - Th / 2
    seq = Tuple{Symbol,Int,Float64}[]
    push!(seq, (:LR, 1, Wss)); push!(seq, (:LL, 1, Wst)); push!(seq, (:annL, 1, π * unit_radius(pt, :annL, 1))); push!(seq, (:UL, 1, Wst))
    for v in 2:round(Int, g("N_units"))
        push!(seq, (:UR, v, Wst)); push!(seq, (:annR, v, π * unit_radius(pt, :annR, v)))
        push!(seq, (:LR, v, Wst)); push!(seq, (:LL, v, Wst))
        push!(seq, (:annL, v, π * unit_radius(pt, :annL, v))); push!(seq, (:UL, v, Wst))
    end
    start = Dict{Tuple{Symbol,Int},Float64}(); len = Dict{Tuple{Symbol,Int},Float64}()
    s = 0.0
    for (p, v, L) in seq
        start[(p, v)] = s; len[(p, v)] = L; s += L
    end
    return start, len
end

"""s of a point of unit u in a piece (see sheet_position): the segment start plus the distance travelled within it
(LR and LL toward −x, UL and UR toward +x, annL from its bottom through x < centre to its top, annR from its top to its
bottom)."""
function sheet_s(pt::ParamTable, piece::Symbol, u::Int, x::Real, y::Real)
    g(id) = pval(pt, "P." * id)
    Th, W, yp, Lu, Wss = g("Th_roll"), g("W_roll"), g("y_postion"), g("L_unit"), g("W_straight_short")
    Wst = W / 2 - Th / 2
    start, _ = sheet_segments(pt, u)
    s0 = start[(piece, u)]
    piece === :LR && return s0 + ((u == 1 ? Wss : Wst) - x)
    piece === :LL && return s0 + (0.0 - x)
    piece === :UL && return s0 + (x + Wst)
    piece === :UR && return s0 + x
    if piece === :annL
        φ = atan(y - yp, x + Wst)                          # π/2 (top) .. ±π .. -π/2 (bottom)
        α = φ < 0 ? -π / 2 - φ : 3π / 2 - φ               # 0 at the bottom, π at the top
        return s0 + α * unit_radius(pt, :annL, u)
    end
    φ = atan(y - (yp + Lu / 2), x - Wst)                   # annR: π/2 (top) .. 0 .. -π/2 (bottom)
    return s0 + (π / 2 - φ) * unit_radius(pt, :annR, u)
end

"""P(s): the length of one winding at s, from a point of unit u to the same place one unit further in (s of the
next unit minus s here); the innermost unit uses the winding before it."""
function sheet_period(pt::ParamTable, piece::Symbol, u::Int, x::Real, y::Real)
    nu = round(Int, pval(pt, "P.N_units"))
    if u < nu && !(piece in (:UR, :annR) && u + 1 > nu)
        return sheet_s(pt, piece, u + 1, x, y) - sheet_s(pt, piece, u, x, y)
    end
    return sheet_s(pt, piece, u, x, y) - sheet_s(pt, piece, u - 1, x, y)
end
