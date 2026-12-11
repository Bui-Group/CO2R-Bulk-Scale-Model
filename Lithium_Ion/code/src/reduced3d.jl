# Stage 4: the reduced 3D cell (guide 2.4, 14.6), half cell with the mirror plane at Y = 13.25 mm (decision 4).
#
#   * Foils: the Cu and Al foils of the roll as 2D conducting sheets (sheet conductance σ t) on the unrolled grid of
#     sheet3d.jl; the tabs are sheet extensions above the roll top, 18 mm wide and H_tab tall, joined at their top
#     edge to the connector plates; plates, rivets and poles are 3D conductors on the hexahedral mesh; the positive
#     terminal is the top face of the positive rivet (boundary 6527: φ = E_cell), ground the negative rivet's (6786).
#   * Local electrochemistry: at every sheet point the cells A and B (sheet3d.jl), each the Stage-1 column (the same
#     residual function, p2d_fv.jl) in relative potentials (a column is invariant to a common potential shift): its
#     Stage-1 mode row is replaced by the coupling constraint φ_s(foil node) − φ_s(Cu node) = φ_Al − φ_Cu, and its
#     i_app unknown is the current density entering the column from the Al foil, which leaves it into the Cu foil.
#   * Heat: the half cell on a structured hexahedral mesh; the roll as the laminate-homogenised medium (k_in-plane
#     along the sheet and in z, k_through across it; exact series/parallel averages of one unit); can, lid, plates,
#     poles, rivets, insulators and air from the decoded domain boxes, every role's heat capacity matched to its
#     decoded volume (deviation D1), the convective area matched to the decoded boundaries (h = 5 W m⁻² K⁻¹).
#   * Limits (N20): FOIL = :ideal (one potential per foil: σ → ∞) and THERMAL = :off (isothermal) or :lumped (one
#     temperature: k → ∞, the Stage-2 balance on half the cell).
#
# Global unknowns: [columns (n1 each, Stage-1 layout); sheet φ; connector φ; T; E_cell; I_cell].

struct SheetCell
    foil::Int                   # 1 Cu, 2 Al
    piece::Symbol; unit::Int; j::Int; k::Int    # k > Nz: tab row
    len::Float64; dz::Float64; t::Float64       # along length, height, foil thickness
    X::Float64; Y::Float64; Z::Float64
end

struct Column
    kind::Symbol                # :A or :B
    piece::Symbol; unit::Int; j::Int; k::Int
    area::Float64               # m² (paired positive coating area of the cell)
    sCu::Int; sAl::Int          # sheet cell indices
    X::Float64; Y::Float64; Z::Float64
end

struct HexMesh
    xb::Vector{Float64}; yb::Vector{Float64}; zb::Vector{Float64}
    id::Array{Int,3}            # hex id (0: void)
    ijk::Vector{NTuple{3,Int}}
    C::Vector{Float64}          # constant heat capacity (J/K), every role but air, matched to the decoded volumes
    Vair::Vector{Float64}       # air volume (scaled), for ρ(T) c_p(T)
    kc::Matrix{Float64}         # constant conductivity part per direction (3 × nh)
    fair::Vector{Float64}       # air volume fraction (conduction)
    role::Vector{Symbol}        # dominant role (for reports)
    fr::Dict{Symbol,Vector{Float64}}   # volume fractions per role
    conv_h::Vector{Int}; conv_A::Vector{Float64}; conv_d::Vector{Float64}; conv_dir::Vector{Int}
    h_eff::Float64
    links::Vector{NTuple{3,Float64}}   # extra thermal links (hex a, hex b, G): the tabs
end

mutable struct Model3D
    pt::ParamTable
    cell::Cell1D                # isothermal Stage-1 cell (the local cells read T from outside)
    mesh::Mesh1D
    th::ThermalLumped           # heat-source options and the lumped data (Stage 2)
    foil::Symbol                # :sheet | :ideal
    thermal::Symbol             # :off | :lumped | :hex
    G::Any                      # SheetGeo
    Nz::Int; zf::Vector{Float64}
    sheet::Vector{SheetCell}
    sfa::Vector{Int}; sfb::Vector{Int}; sfG::Vector{Float64}       # sheet faces (conductance, S)
    cols::Vector{Column}
    hex::Any                    # HexMesh or nothing
    con_hex::Vector{Int}        # connector hexes (hex ids) with φ unknowns
    con_pol::Vector{Int}        # 1 negative (Cu), 2 positive (Al)
    cfa::Vector{Int}; cfb::Vector{Int}; cfG::Vector{Float64}       # connector faces (local connector indices)
    term::Vector{Tuple{Int,Int,Float64}}      # (connector index, polarity, G) ghost faces at the rivet tops
    tabc::Vector{Tuple{Int,Int,Float64}}      # (sheet cell, connector index, G): tab tops into the plates
    hex_of_sheet::Vector{Int}; hex_of_col::Vector{Int}; hex_of_con::Vector{Int}
    # layout
    n1::Int; ncol::Int; G0::Int
    is0::Int; ns::Int; ic0::Int; nc::Int; iT0::Int; nT::Int; iE::Int; iI::Int; n::Int
    block::Vector{Int}
    ctxs::Vector{Ctx}           # one Stage-1 context per column (storage history, pin values)
    I1C::Float64                # 1C current of the half cell (A)
    Icut::Float64
    mode::Mode
    dt::Float64; a::NTuple{3,Float64}
    Tn::Vector{Float64}; Tnm1::Vector{Float64}   # thermal storage history (T)
    pin::Bool; pinT::Vector{Float64}
    kin::Symbol
    sigma_scale::Float64
    opts::Dict{Symbol,Any}
end

# --------------------------------------------------------------------------------------------- sheet network
function build_sheet_network(G::SheetGeo, pt::ParamTable, zf::Vector{Float64}; ntabz = 2, sigma_scale = 1.0)
    g(id) = pval(pt, id)
    σ = (sigma_scale * g("mat6/def:electricconductivity"), sigma_scale * g("mat5/def:electricconductivity"))
    tf = (g("P.L_neg_cc"), g("P.L_pos_cc"))
    Htab = g("P.H_tab")
    Nz = length(zf) - 1
    zt = collect(range(zf[end], zf[end] + Htab; length = ntabz + 1))
    zall = vcat(zf, zt[2:end])
    tabx = tab_ranges(pt)
    cells = SheetCell[]
    idx = Dict{NTuple{5,Any},Int}()           # (foil, piece, unit, j, k) -> index
    seq = spiral_order(G)
    lay = (3, 7)                               # Cu, Al layer numbers in the unit
    for f in 1:2, (p, u, j) in seq, k in 1:Nz + ntabz
        a = G.cells[p][j]
        if k > Nz
            # tab rows: positive tabs on LR (Al), negative on LL (Cu), within the tab x range
            f == 2 && !(p === :LR && a.x0 >= tabx.pos[1] - 1e-12 && a.x1 <= tabx.pos[2] + 1e-12) && continue
            f == 1 && !(p === :LL && a.x0 >= tabx.neg[1] - 1e-12 && a.x1 <= tabx.neg[2] + 1e-12) && continue
        end
        x, y = cell_layer_centre(G, a, u, lay[f]); X, Y = to_global(G, x, y)
        push!(cells, SheetCell(f, p, u, j, k, cell_layer_length(G, a, u, lay[f]), zall[k+1] - zall[k], tf[f], X, Y,
                               (zall[k] + zall[k+1]) / 2))
        idx[(f, p, u, j, k)] = length(cells)
    end
    fa = Int[]; fb = Int[]; fG = Float64[]
    for f in 1:2
        # along the sheet (spiral order): consecutive along-cells at the same height
        for q in 1:length(seq)-1, k in 1:Nz + ntabz
            a = get(idx, (f, seq[q]..., k), 0); b = get(idx, (f, seq[q+1]..., k), 0)
            (a == 0 || b == 0) && continue
            ca, cb = cells[a], cells[b]
            push!(fa, a); push!(fb, b); push!(fG, σ[f] * tf[f] * ca.dz / ((ca.len + cb.len) / 2))
        end
        # up the roll and into the tabs
        for (p, u, j) in seq, k in 1:Nz + ntabz - 1
            a = get(idx, (f, p, u, j, k), 0); b = get(idx, (f, p, u, j, k + 1), 0)
            (a == 0 || b == 0) && continue
            ca, cb = cells[a], cells[b]
            push!(fa, a); push!(fb, b); push!(fG, σ[f] * tf[f] * ca.len / ((ca.dz + cb.dz) / 2))
        end
    end
    return cells, idx, fa, fb, fG, zall
end

"The local cells A and B at every sheet point of the roll (paired coatings only)."
function build_columns(G::SheetGeo, pt::ParamTable, zf::Vector{Float64}, idx)
    Lp = pval(pt, "P.L_pos")
    cols = Column[]
    Nz = length(zf) - 1
    for p in PIECES, a in G.cells[p], u in G.units[p], k in 1:Nz
        unit_exists(G, a, u) || continue
        z = (zf[k] + zf[k+1]) / 2; dz = zf[k+1] - zf[k]
        # A: Cu(u) | neg 4 | sep 5 | pos 6 | Al(u)
        x, y = cell_layer_centre(G, a, u, 5); X, Y = to_global(G, x, y)
        push!(cols, Column(:A, p, u, a.j, k, cell_layer_area(G, a, u, 6) / Lp * dz, idx[(1, p, u, a.j, k)],
                           idx[(2, p, u, a.j, k)], X, Y, z))
        # B: Cu(u+1) | neg 2 of u+1 | sep 1 of u+1 | pos 8 of u | Al(u)
        if unit_exists(G, a, u + 1)
            x, y = cell_layer_centre(G, a, u + 1, 1); X, Y = to_global(G, x, y)
            push!(cols, Column(:B, p, u, a.j, k, cell_layer_area(G, a, u, 8) / Lp * dz, idx[(1, p, u + 1, a.j, k)],
                               idx[(2, p, u, a.j, k)], X, Y, z))
        end
    end
    return cols
end

# --------------------------------------------------------------------------------------------- thermal mesh
"Domain boxes (global, m) of data/geometry_domains.csv: id => (role, xmin, xmax, ymin, ymax, zmin, zmax, volume)."
function domain_boxes()
    _, rows = read_csv_dicts(datapath("geometry_domains.csv"))
    d = Dict{Int,NamedTuple}()
    for r in rows
        f(k) = parse(Float64, r[k])
        d[parse(Int, r["domain"])] = (role = Symbol(r["role"]), x0 = f("xmin"), x1 = f("xmax"), y0 = f("ymin"), y1 = f("ymax"),
                                      z0 = f("zmin"), z1 = f("zmax"), V = f("volume_m3"))
    end
    return d
end

"""Laminate conductivities of one winding unit (exact parallel / series averages, guide 4.7) and its heat capacity
per volume; checked against data/derived_quantities.csv."""
function laminate_props(pt::ParamTable, G::SheetGeo)
    g(id) = pval(pt, id)
    k = Dict(:sep => g("ht/solid2:k"), :neg => g("ht/solid3:k"), :pos => g("ht/solid4:k"),
             :Cu => g("mat6/def:thermalconductivity"), :Al => g("mat5/def:thermalconductivity"))
    rc = Dict(:sep => g("ht/solid2:rho") * g("ht/solid2:Cp"), :neg => g("ht/solid3:rho") * g("ht/solid3:Cp"),
              :pos => g("ht/solid4:rho") * g("ht/solid4:Cp"), :Cu => g("mat6/def:density") * g("mat6/def:heatcapacity"),
              :Al => g("mat5/def:density") * g("mat5/def:heatcapacity"))
    t = G.t; mat = G.R.layer_mat
    kin = sum(k[m] * ti for (m, ti) in zip(mat, t)) / sum(t)
    kth = sum(t) / sum(ti / k[m] for (m, ti) in zip(mat, t))
    rcp = sum(rc[m] * ti for (m, ti) in zip(mat, t)) / sum(t)
    _, rows = read_csv_dicts(datapath("derived_quantities.csv"))
    dq(name) = parse(Float64, only(r for r in rows if r["quantity"] == name)["value"])
    for (nm, v) in (("laminate k in-plane", kin), ("laminate k through-plane", kth), ("laminate rho*cp", rcp))
        ref = dq(nm)
        abs(v - ref) <= 1e-4 * abs(ref) || error("$nm: $v against derived_quantities.csv $ref")
    end
    return (kin = kin, kth = kth, rcp = rcp, k = k, rc = rc)
end

"""Classify a work-plane point of the roll cross-section: 0 outside, 1 laminate, 2 core; also the in-plane angle
of the annulus (NaN in the straight parts). The outer separator is absent (A26): the outline is Ls inside."""
function roll_class(G::SheetGeo, x::Float64, y::Float64)
    Ls = G.t[1]
    ybot = G.yp - G.Th / 2; ytop = G.yp + G.Th / 2
    yc_lo = ybot + 8 * G.Lu + Ls; yc_hiL = 2G.yp - yc_lo; yc_hiR = yc_hiL + G.Lu
    if -G.Wst <= x <= 0.0
        (y < ybot + Ls || y > ytop - Ls) && return 0, NaN
        return (yc_lo < y < yc_hiL ? 2 : 1), NaN
    elseif 0.0 < x <= G.Wst
        lo = x <= G.Wss ? ybot + Ls : ybot + G.Lu + Ls
        (y < lo || y > ytop - Ls) && return 0, NaN
        return (yc_lo < y < yc_hiR ? 2 : 1), NaN
    elseif x < -G.Wst
        dx, dy = x + G.Wst, y - G.yp; r = hypot(dx, dy)
        r > G.RoL - Ls && return 0, NaN
        return (r < (yc_hiL - yc_lo) / 2 ? 2 : 1), atan(dy, dx)
    else
        dx, dy = x - G.Wst, y - G.cyR; r = hypot(dx, dy)
        r > G.RoR - Ls && return 0, NaN
        return (r < (yc_hiR - yc_lo) / 2 ? 2 : 1), atan(dy, dx)
    end
end

"""Structured hexahedral mesh of the half cell (Y ≤ Y0, the mirror plane), or with `full = true` of the full cell
(both rolls; the symmetry check). zroll: the roll's z faces (the same as the sheet's, so every local cell maps into
one hex layer). dx, dy: maximum hex sizes."""
function build_hexmesh(pt::ParamTable, G::SheetGeo, zroll::Vector{Float64}, ztab::Float64; dx = 0.004, dy = 0.001, nsub = 16,
                       full::Bool = false)
    vf = full ? 1.0 : 0.5                          # fraction of the cell meshed (heat capacities, convective area)
    g(id) = pval(pt, id)
    B = domain_boxes()
    Y0 = G.Y0
    lam = laminate_props(pt, G)
    # rivets: squares of the decoded cross-section (D1), centred on their boxes
    riv = Dict{Int,Vector{Int}}(2 => [1614, 1615, 1616, 1617], 1 => [1656, 1657, 1658, 1659])
    rsq = Dict{Int,NTuple{4,Float64}}()
    for (pol, ds) in riv
        V = sum(B[d].V for d in ds); h = sum(B[d].z1 - B[d].z0 for d in ds); a = sqrt(V / h)
        xc = (B[ds[1]].x0 + B[ds[1]].x1) / 2; yc = (B[ds[1]].y0 + B[ds[1]].y1) / 2
        rsq[pol] = (xc - a / 2, xc + a / 2, yc - a / 2, yc + a / 2)
    end
    conbox = Dict(2 => [1610, 1611, 1613, 1618], 1 => [1635, 1636, 1654, 1655])
    # breakpoints
    xs = Float64[0.0]; ys = Float64[0.0]; zs = Float64[]
    for (id, b) in B
        b.role in (:neg, :pos, :sep, :neg_cc_foil, :pos_cc_foil, :roll_core_sep, :pos_tab, :neg_tab) && continue
        append!(xs, (b.x0, b.x1)); b.y0 < Y0 && append!(ys, (b.y0, min(b.y1, Y0)))
        append!(zs, (b.z0, b.z1))
    end
    for (pol, s) in rsq
        append!(xs, (s[1], s[2])); append!(ys, (s[3], min(s[4], Y0)))
    end
    Ls = G.t[1]
    ybot = G.yp - G.Th / 2; yc_lo = ybot + 8 * G.Lu + Ls; yc_hiL = 2G.yp - yc_lo; yc_hiR = yc_hiL + G.Lu
    for x in (-G.Wst - G.RoL, -G.Wst, 0.0, G.Wss, G.Wst, G.Wst + G.RoR)
        push!(xs, G.X0 - x)
    end
    tabx = tab_ranges(pt)
    append!(xs, G.X0 .- [tabx.pos..., tabx.neg...])
    for y in (ybot + Ls, ybot + G.Lu + Ls, G.yp + G.Th / 2 - Ls, yc_lo, yc_hiL, yc_hiR)
        push!(ys, Y0 - y)
    end
    append!(zs, zroll); push!(zs, ztab)
    clean(v) = (v = sort(v); out = [v[1]]; for x in v[2:end]; x - out[end] > 1e-7 && push!(out, x); end; out)
    xs = clean(xs); ys = clean(filter(y -> y <= Y0 + 1e-12, ys)); ys[end] = Y0
    if full                                        # the second roll and its parts: the mirror image about Y0
        ys = clean(vcat(ys, 2Y0 .- ys)); ys[end] = 2Y0
    end
    zs = clean(zs)
    xb = split_line(xs[1], xs[end], xs, dx); yb = split_line(ys[1], ys[end], ys, dy)
    zb = clean(zs)
    nx, ny, nz = length(xb) - 1, length(yb) - 1, length(zb) - 1
    inbox(b, X, Y, Z) = b.x0 - 1e-9 <= X <= b.x1 + 1e-9 && b.y0 - 1e-9 <= Y <= b.y1 + 1e-9 && b.z0 - 1e-9 <= Z <= b.z1 + 1e-9
    insq(s, X, Y) = s[1] <= X <= s[2] && s[3] <= Y <= s[4]
    zr0, zr1 = zroll[1], zroll[end]
    air3 = B[3]; air9 = B[1609]; rub8 = B[1608]
    roles = (:steel, :air, :rubber, :lam, :core, :pos_connector, :neg_connector)
    fr = Dict(r => Float64[] for r in roles)
    id = zeros(Int, nx, ny, nz); ijk = NTuple{3,Int}[]
    kc = Float64[]; fair = Float64[]
    kXX = Float64[]; kYY = Float64[]
    # roll-plane fractions (laminate, core, air) and the averaged laminate in-plane diagonal per (ix, iy)
    rollfrac = Dict{Tuple{Int,Int},NTuple{5,Float64}}()
    for ix in 1:nx, iy in 1:ny
        Xc = (xb[ix] + xb[ix+1]) / 2; Yc = (yb[iy] + yb[iy+1]) / 2
        (air3.x0 <= Xc <= air3.x1 && air3.y0 <= Yc <= air3.y1) || continue
        nl = 0; nc = 0; sx = 0.0; sy = 0.0
        for a in 1:nsub, b in 1:nsub
            X = xb[ix] + (a - 0.5) / nsub * (xb[ix+1] - xb[ix]); Y = yb[iy] + (b - 0.5) / nsub * (yb[iy+1] - yb[iy])
            cl, φ = roll_class(G, G.X0 - X, Y0 - (Y <= Y0 ? Y : 2Y0 - Y))
            if cl == 1
                nl += 1
                if isnan(φ)
                    sx += lam.kin; sy += lam.kth
                else
                    sx += lam.kin * sin(φ)^2 + lam.kth * cos(φ)^2; sy += lam.kin * cos(φ)^2 + lam.kth * sin(φ)^2
                end
            elseif cl == 2
                nc += 1
            end
        end
        N = nsub^2
        rollfrac[(ix, iy)] = (nl / N, nc / N, 1 - (nl + nc) / N, nl > 0 ? sx / nl : 0.0, nl > 0 ? sy / nl : 0.0)
    end
    kmat = Dict(:steel => g("mat9/def:thermalconductivity"), :rubber => g("mat10/def:thermalconductivity"),
                :pos_connector => g("mat5/def:thermalconductivity"), :neg_connector => g("mat6/def:thermalconductivity"),
                :core => g("ht/solid2:k"))
    for iz in 1:nz, iy in 1:ny, ix in 1:nx
        X = (xb[ix] + xb[ix+1]) / 2; Y = (yb[iy] + yb[iy+1]) / 2; Z = (zb[iz] + zb[iz+1]) / 2
        f = Dict(r => 0.0 for r in roles)
        rl = :void
        if Z < zr0
            rl = :steel
        elseif Z < zr1
            if haskey(rollfrac, (ix, iy))
                rf = rollfrac[(ix, iy)]
                f[:lam] = rf[1]; f[:core] = rf[2]; f[:air] = rf[3]; rl = :roll
            else
                rl = :steel
            end
        elseif Z < 0.205 + 1e-9
            pol = 0
            for p in (1, 2)
                any(inbox(B[d], X, Y, Z) for d in conbox[p]) && (pol = p)
                inbox((x0 = 0, x1 = 1, y0 = 0, y1 = 1, z0 = B[riv[p][1]].z0, z1 = B[riv[p][end]].z1), X, Y, Z) &&
                    insq(rsq[p], X, Y) && (pol = p)
            end
            if pol > 0
                rl = pol == 2 ? :pos_connector : :neg_connector
            elseif Z < rub8.z1 && inbox(air9, X, Y, Z)
                rl = :air
            elseif Z < rub8.z1 && inbox(rub8, X, Y, Z)
                rl = :rubber
            elseif Z < B[1607].z1
                rl = :steel
            elseif inbox(B[1612], X, Y, Z) || inbox(B[1653], X, Y, Z)
                rl = :rubber
            end
        end
        rl === :void && continue
        rl in (:steel, :air, :rubber, :pos_connector, :neg_connector) && (f[rl] = 1.0)
        push!(ijk, (ix, iy, iz)); id[ix, iy, iz] = length(ijk)
        for r in roles; push!(fr[r], f[r]); end
        rf = rl === :roll ? rollfrac[(ix, iy)] : (0.0, 0.0, 0.0, 0.0, 0.0)
        kcon = sum(f[r] * get(kmat, r, 0.0) for r in roles)
        push!(kXX, kcon + rf[1] * rf[4]); push!(kYY, kcon + rf[1] * rf[5])
        push!(kc, kcon + f[:lam] * lam.kin)                                # Z: in-plane everywhere in the roll
        push!(fair, f[:air])
    end
    nh = length(ijk)
    vol(h) = ((i, j, k) = ijk[h]; (xb[i+1] - xb[i]) * (yb[j+1] - yb[j]) * (zb[k+1] - zb[k]))
    V = [vol(h) for h in 1:nh]
    # heat capacities matched to the decoded volumes (half cell; D1)
    _, trows = read_csv_dicts(datapath("thermal_lumped.csv"))
    tv = Dict(r["quantity"] => parse(Float64, r["value"]) for r in trows)
    rc = lam.rc
    C_lam = (rc[:neg] * tv["volume_neg"] + rc[:pos] * tv["volume_pos"] + rc[:sep] * tv["volume_sep"] +
             rc[:Cu] * tv["volume_neg_cc_foil"] + rc[:Al] * tv["volume_pos_cc_foil"]) * vf
    rcs(m) = g("$m/def:density") * g("$m/def:heatcapacity")
    target = Dict(:lam => C_lam, :core => rc[:sep] * tv["volume_roll_core_sep"] * vf,
                  :steel => rcs("mat9") * tv["volume_steel"] * vf, :rubber => rcs("mat10") * tv["volume_rubber"] * vf,
                  :pos_connector => rcs("mat5") * tv["volume_pos_connector"] * vf,
                  :neg_connector => rcs("mat6") * tv["volume_neg_connector"] * vf)
    C = zeros(nh)
    for (r, Ct) in target
        Vm = sum(fr[r] .* V)
        Vm > 0 || error("no mesh volume for role $r")
        C .+= fr[r] .* V .* (Ct / Vm)
    end
    Vair_m = sum(fr[:air] .* V)
    Vair = fr[:air] .* V .* (tv["volume_air"] * vf / Vair_m)
    # convective faces: hex faces on the exterior (void or outside), never the mirror plane Y = Y0
    conv_h = Int[]; conv_A = Float64[]; conv_d = Float64[]; conv_dir = Int[]
    dims = (nx, ny, nz)
    for h in 1:nh
        i, j, k = ijk[h]
        w = (xb[i+1] - xb[i], yb[j+1] - yb[j], zb[k+1] - zb[k])
        for d in 1:3, s in (-1, 1)
            nb = collect((i, j, k)); nb[d] += s
            outside = nb[d] < 1 || nb[d] > dims[d]
            (!full && d == 2 && s == 1 && outside) && continue          # mirror plane: no flux
            if outside || id[nb...] == 0
                A = d == 1 ? w[2] * w[3] : d == 2 ? w[1] * w[3] : w[1] * w[2]
                push!(conv_h, h); push!(conv_A, A); push!(conv_d, w[d] / 2); push!(conv_dir, d)
            end
        end
    end
    h_eff = g("ht/hf1:h") * (tv["area_convective"] * vf) / sum(conv_A)
    hm = HexMesh(xb, yb, zb, id, ijk, C, Vair, vcat(kXX', kYY', kc'), fair, Symbol[], fr, conv_h, conv_A, conv_d, conv_dir,
                 h_eff, NTuple{3,Float64}[])
    return hm, rsq
end

"Hex containing a global point (0 if void)."
function hex_at(hm::HexMesh, X, Y, Z)
    i = clamp(searchsortedlast(hm.xb, X), 1, length(hm.xb) - 1)
    j = clamp(searchsortedlast(hm.yb, Y), 1, length(hm.yb) - 1)
    k = clamp(searchsortedlast(hm.zb, Z), 1, length(hm.zb) - 1)
    return hm.id[i, j, k]
end

air_k(pt::ParamTable) = poly_coeffs(pexpr(pt, "mat8/def:thermalconductivity"))
"Coefficients c[1..5] of a polynomial a0 + a1*T^1 + ... as stored in the material library expressions."
function poly_coeffs(e::AbstractString)
    coef = zeros(5)
    for m in eachmatch(r"([+-]?\s*[0-9.]+(?:E[+-]?[0-9]+)?)(?:\*T\^([0-9]))?", replace(e, " " => ""))
        k = m[2] === nothing ? 0 : parse(Int, m[2])
        coef[k+1] += parse(Float64, replace(m[1], " " => ""))
    end
    return coef
end

# --------------------------------------------------------------------------------------------- the model
"""Build the reduced 3D model of the half cell. Switches: FOIL (:sheet | :ideal), THERMAL (:hex | :lumped | :off),
SIGMA_SCALE (foils, tabs and connectors; the σ → ∞ study), K_SCALE (every conductivity of the 3D heat; the k → ∞
study), MIXING_HEAT (A27: :approx, the user's decision of 14 October 2026; the Stage-4 gate runs used :none), the 1D column resolution `mesh` (Stage 1 production by default)."""
function build_model3d(pt::ParamTable; FOIL = :sheet, THERMAL = :hex, ds = 0.01, Nz = 8, qz = 2.0, ntab = 3, ntabz = 2,
                       m_annulus = 1, dx = 0.004, dy = 0.001, h_edge = 0.0, r_edge = 1.3, FULL_CELL = false, SIGMA_SCALE = 1.0, K_SCALE = 1.0, MIXING_HEAT = :approx,
                       ETHERM_SIGN = :reference, MIX_POS = :on,
                       mesh = (Nneg = 16, Nsep = 6, Npos = 16, qneg = 1.25, qpos = 1.25, Nr_neg = 40, Nr_pos = 40))
    g(id) = pval(pt, id)
    cell = build_cell(pt)                                   # isothermal column cell: T comes from outside
    th = build_thermal(pt; MIXING_HEAT, ETHERM_SIGN, MIX_POS)
    m1 = build_mesh(cell; mesh...)
    tmpl = make_ctx(:fv, cell, m1)
    n1 = tmpl.ly.n
    G = build_sheet_geo(pt; ds, ntab, m_annulus, h_edge, r_edge)
    zf = z_faces_roll(G, Nz, qz)
    sheet, idx, sfa, sfb, sfG, zall = build_sheet_network(G, pt, zf; ntabz, sigma_scale = SIGMA_SCALE)
    cols = build_columns(G, pt, zf, idx)
    if FULL_CELL
        # the full cell (symmetry check, decision 4): the second roll is the first one's mirror image about Y0, with
        # its own sheets and local cells; both rolls' tabs meet the same plates
        FOIL === :sheet && THERMAL !== :lumped || error("FULL_CELL needs FOIL = :sheet and a hex or no heat model")
        ns1 = length(sheet); Ym = G.Y0
        append!(sheet, [SheetCell(c.foil, c.piece, c.unit, c.j, c.k, c.len, c.dz, c.t, c.X, 2Ym - c.Y, c.Z) for c in sheet])
        nf = length(sfa); append!(sfa, sfa[1:nf] .+ ns1); append!(sfb, sfb[1:nf] .+ ns1); append!(sfG, sfG[1:nf])
        append!(cols, [Column(c.kind, c.piece, c.unit, c.j, c.k, c.area, c.sCu + ns1, c.sAl + ns1, c.X, 2Ym - c.Y, c.Z) for c in cols])
    end
    ncol = length(cols)
    Apair = sum(c.area for c in cols)
    # the 1C current of the half cell: the Stage-1 density on the paired area (Qcell over the half cell's paired volume)
    I1C = cell.i1c * Apair
    # thermal mesh (also carries the 3D conductors)
    hex = nothing; con_hex = Int[]; con_pol = Int[]; cfa = Int[]; cfb = Int[]; cfG = Float64[]
    term = Tuple{Int,Int,Float64}[]; tabc = Tuple{Int,Int,Float64}[]
    hos = zeros(Int, length(sheet)); hoc = zeros(Int, ncol); hocon = Int[]
    if FOIL === :sheet || THERMAL === :hex
        hex, rsq = build_hexmesh(pt, G, zf, zall[end]; dx, dy, full = FULL_CELL)
        for (k, c) in enumerate(cols); hoc[k] = hex_at(hex, c.X, c.Y, c.Z); end
        for (k, s) in enumerate(sheet)
            # a tab's heat (and capacity) goes to its metal path: the lower tab rows into the roll-top hex below, the
            # upper rows into the plate hex above (never into the air hexes it crosses, which barely conduct)
            Zs = s.k <= Nz ? s.Z : (s.k - Nz <= ntabz ÷ 2 ? zf[end] - 1e-7 : zall[end] + 1e-7)
            hos[k] = hex_at(hex, s.X, s.Y, Zs)
        end
        any(==(0), hoc) && error("a local cell maps to no hex")
        any(==(0), hos) && error("a sheet cell maps to no hex")
        # tab capacity onto the hexes of the tab cells; tab heat conduction as links from the roll top to the plates
        ktab = (g("mat6/def:thermalconductivity"), g("mat5/def:thermalconductivity"))
        _, trows = read_csv_dicts(datapath("thermal_lumped.csv"))
        tv = Dict(r["quantity"] => parse(Float64, r["value"]) for r in trows)
        vf = FULL_CELL ? 1.0 : 0.5
        Ctab = (g("mat6/def:density") * g("mat6/def:heatcapacity") * tv["volume_neg_tab"] * vf,
                g("mat5/def:density") * g("mat5/def:heatcapacity") * tv["volume_pos_tab"] * vf)
        for f in 1:2
            ts = [k for (k, s) in enumerate(sheet) if s.foil == f && s.k > Nz]
            wsum = sum(sheet[k].len * sheet[k].dz for k in ts)
            for k in ts
                hex.C[hos[k]] += Ctab[f] * sheet[k].len * sheet[k].dz / wsum
            end
            for k in ts
                s = sheet[k]; s.k == Nz + 1 || continue
                hb = hex_at(hex, s.X, s.Y, zf[end] - 1e-7); ha = hex_at(hex, s.X, s.Y, zall[end] + 1e-7)
                (hb == 0 || ha == 0) && error("tab link without hexes")
                push!(hex.links, (hb, ha, K_SCALE * ktab[f] * s.t * s.len / (zall[end] - zf[end])))
            end
        end
    end
    if FOIL === :sheet
        σc = (SIGMA_SCALE * g("mat6/def:electricconductivity"), SIGMA_SCALE * g("mat5/def:electricconductivity"))
        loc = Dict{Int,Int}()
        for h in eachindex(hex.ijk)
            p = hex.fr[:pos_connector][h] > 0.5 ? 2 : hex.fr[:neg_connector][h] > 0.5 ? 1 : 0
            p == 0 && continue
            push!(con_hex, h); push!(con_pol, p); loc[h] = length(con_hex)
        end
        hocon = copy(con_hex)
        xb, yb, zb = hex.xb, hex.yb, hex.zb
        w(h) = ((i, j, k) = hex.ijk[h]; (xb[i+1] - xb[i], yb[j+1] - yb[j], zb[k+1] - zb[k]))
        for (a, h) in enumerate(con_hex)
            i, j, k = hex.ijk[h]; wa = w(h)
            for d in 1:3
                nb = [i, j, k]; nb[d] += 1
                nb[d] > size(hex.id, d) && continue
                h2 = hex.id[nb...]
                (h2 == 0 || !haskey(loc, h2)) && continue
                b = loc[h2]; con_pol[b] == con_pol[a] || continue
                wb = w(h2)
                A = d == 1 ? wa[2] * wa[3] : d == 2 ? wa[1] * wa[3] : wa[1] * wa[2]
                push!(cfa, a); push!(cfb, b); push!(cfG, σc[con_pol[a]] * A / ((wa[d] + wb[d]) / 2))
            end
            # terminals: the rivet's top face (boundary 6527 positive: φ = E_cell; 6786 negative: ground)
            if k == length(zb) - 1
                s = rsq[con_pol[a]]
                Xc = (xb[i] + xb[i+1]) / 2; Yc = (yb[j] + yb[j+1]) / 2
                if s[1] <= Xc <= s[2] && s[3] <= Yc <= s[4]
                    push!(term, (a, con_pol[a], σc[con_pol[a]] * wa[1] * wa[2] / (wa[3] / 2)))
                end
            end
        end
        isempty(term) && error("no terminal faces")
        # tab tops into the plates above
        σf = (SIGMA_SCALE * g("mat6/def:electricconductivity"), SIGMA_SCALE * g("mat5/def:electricconductivity"))
        for (k, s) in enumerate(sheet)
            s.k == Nz + ntabz || continue
            h = hex_at(hex, s.X, s.Y, zall[end] + 1e-7)
            haskey(loc, h) || error("tab top at ($(s.X), $(s.Y)) meets no connector")
            con_pol[loc[h]] == s.foil || error("tab top meets the other polarity")
            wh = w(h)
            Gt = 1 / ((s.dz / 2) / (σf[s.foil] * s.t * s.len) + (wh[3] / 2) / (σc[s.foil] * wh[1] * wh[2]))
            push!(tabc, (k, loc[h], Gt))
        end
    end
    # layout
    G0 = ncol * n1
    ns = FOIL === :sheet ? length(sheet) : 0
    nc = length(con_hex)
    nT = THERMAL === :hex ? length(hex.ijk) : THERMAL === :lumped ? 1 : 0
    is0 = G0; ic0 = is0 + ns; iT0 = ic0 + nc; iE = iT0 + nT + 1; iI = iE + 1; n = iI
    block = Int[]
    for k in 1:ncol; append!(block, tmpl.ly.block); end
    for s in (FOIL === :sheet ? sheet : SheetCell[]); push!(block, s.foil == 1 ? 7 : 8); end
    for p in con_pol; push!(block, p == 1 ? 7 : 8); end
    append!(block, fill(6, nT)); push!(block, 9); push!(block, 10)
    ctxs = Ctx[]
    for k in 1:ncol
        push!(ctxs, Ctx(:fv, cell, m1, tmpl.ly, CC_DCH, :secondary, false, zeros(n1), 1.0, (1.0, -1.0, 0.0),
                        zeros(length(tmpl.ly.diff)), zeros(length(tmpl.ly.diff)), tmpl.spos, tmpl.scoef, tmpl.sexp, nothing))
    end
    if hex !== nothing && K_SCALE != 1.0
        hex.kc .*= K_SCALE                                           # air conduction is scaled in global_rows!
    end
    opts = Dict{Symbol,Any}(:ds => ds, :Nz => Nz, :qz => qz, :ntab => ntab, :ntabz => ntabz, :m_annulus => m_annulus,
                            :dx => dx, :dy => dy, :h_edge => h_edge, :r_edge => r_edge, :FULL_CELL => FULL_CELL, :SIGMA_SCALE => SIGMA_SCALE, :K_SCALE => K_SCALE, :MIXING_HEAT => MIXING_HEAT,
                            :ETHERM_SIGN => ETHERM_SIGN, :MIX_POS => MIX_POS, :mesh => mesh, :Apair => Apair,
                            :kair => air_k(pt), :T_ext => th.T_ext)
    M = Model3D(pt, cell, m1, th, FOIL, THERMAL, G, Nz, zf, sheet, sfa, sfb, sfG, cols, hex, con_hex, con_pol, cfa, cfb, cfG,
                term, tabc, hos, hoc, hocon, n1, ncol, G0, is0, ns, ic0, nc, iT0, nT, iE, iI, n, block, ctxs, I1C, I1C / 20,
                CC_DCH, 1.0, (1.0, -1.0, 0.0), zeros(nT), zeros(nT), false, zeros(nT), :secondary, SIGMA_SCALE, opts)
    return M
end

# interface indices of local cell k (0: a fixed value)
bCu(M::Model3D, k::Int) = M.foil === :sheet ? M.is0 + M.cols[k].sCu : 0
bAl(M::Model3D, k::Int) = M.foil === :sheet ? M.is0 + M.cols[k].sAl : M.iE
bT(M::Model3D, k::Int) = M.thermal === :hex ? M.iT0 + M.hex_of_col[k] : M.thermal === :lumped ? M.iT0 + 1 : 0

"Fill the extended vector of local cell k: its Stage-1 unknowns, then φ_Cu, φ_Al and T."
function col_ext!(w::AbstractVector, u::AbstractVector, M::Model3D, k::Int)
    n1 = M.n1; off = (k - 1) * n1
    @inbounds for j in 1:n1
        w[j] = u[off+j]
    end
    a = bCu(M, k); b = bAl(M, k); c = bT(M, k)
    w[n1+1] = a == 0 ? zero(eltype(w)) : u[a]
    w[n1+2] = u[b]
    w[n1+3] = c == 0 ? M.cell.T : u[c]
    return w
end

"""Rows of local cell k (the Stage-1 residual, its mode row replaced by the coupling constraint) and its node heat
sources: R[1:n1] the cell's rows, R[n1+1:n1+nn] the heat per node (W per m² of cell area)."""
function col_eval!(R::AbstractVector, w::AbstractVector, ctx::Ctx, M::Model3D)
    n1 = M.n1; ly = ctx.ly; nn = ctx.mesh.nn
    u = view(w, 1:n1)
    Rv = view(R, 1:n1)
    Text = M.thermal === :off ? nothing : w[n1+3]
    residual_fv!(Rv, u, ctx; Text)
    Rv[ly.iapp] = u[ly.phis[nn]] - (w[n1+2] - w[n1+1])
    qv = view(R, n1+1:n1+nn)
    if M.thermal === :off
        fill!(qv, zero(eltype(R)))
    else
        node_heat!(qv, u, ctx, w[n1+3], M.th)
    end
    return R
end

"Air conductivity k(T) of the material library (valid 200-1600 K; the cell stays near 300 K)."
air_kT(c::Vector{Float64}, T) = c[1] + c[2] * T + c[3] * T^2 + c[4] * T^3 + c[5] * T^4
air_kT(M::Model3D, T) = air_kT(M.opts[:kair]::Vector{Float64}, T)
hex_C(M::Model3D, h::Int, T) = (hm = M.hex::HexMesh; hm.C[h] + hm.Vair[h] * M.th.air_rho_num / T * air_cp(M.th, T))
"Global-only rows (sheets, connectors, terminals, heat): added into Fg (the global slice), g the global unknowns."
function global_rows!(Fg::AbstractVector, g::AbstractVector, M::Model3D)
    ns, nc, nT = M.ns, M.nc, M.nT
    iE = ns + nc + nT + 1; iI = iE + 1
    ET = eltype(Fg)
    E = g[iE]; I = g[iI]
    T3 = M.thermal === :hex
    tr(h) = ns + nc + h
    heat!(h, w) = (T3 && !M.pin) && (Fg[tr(h)] -= w)
    heatL!(w) = (M.thermal === :lumped && !M.pin) && (Fg[ns + nc + 1] -= w)
    if M.foil === :sheet
        hos = M.hex_of_sheet
        for f in eachindex(M.sfa)
            a, b = M.sfa[f], M.sfb[f]; G = M.sfG[f]
            dφ = g[a] - g[b]; i = G * dφ
            Fg[a] += i; Fg[b] -= i
            wk = G * dφ^2; heat!(hos[a], wk / 2); heat!(hos[b], wk / 2); heatL!(wk)
        end
        for (s, c, G) in M.tabc
            dφ = g[s] - g[ns+c]; i = G * dφ
            Fg[s] += i; Fg[ns+c] -= i
            wk = G * dφ^2; heat!(hos[s], wk / 2); heat!(M.con_hex[c], wk / 2); heatL!(wk)
        end
        for f in eachindex(M.cfa)
            a, b = M.cfa[f], M.cfb[f]; G = M.cfG[f]
            dφ = g[ns+a] - g[ns+b]; i = G * dφ
            Fg[ns+a] += i; Fg[ns+b] -= i
            wk = G * dφ^2; heat!(M.con_hex[a], wk / 2); heat!(M.con_hex[b], wk / 2); heatL!(wk)
        end
        for (c, pol, G) in M.term
            φt = pol == 2 ? E : zero(ET)
            i = G * (g[ns+c] - φt)
            Fg[ns+c] += i
            pol == 2 && (Fg[iE] -= i)                                  # current into the cell at the terminal
            wk = G * (g[ns+c] - φt)^2; heat!(M.con_hex[c], wk); heatL!(wk)
        end
    end
    Fg[iE] -= I
    Fg[iI] += M.mode == CC_DCH ? I + M.I1C : M.mode == CC_CH ? I - M.I1C : M.mode == CV_CH ? E - M.cell.Vmax : I
    a0, a1, a2 = M.a
    if T3
        hm = M.hex::HexMesh; xb, yb, zb = hm.xb, hm.yb, hm.zb
        ks = M.opts[:K_SCALE]::Float64; kair = M.opts[:kair]::Vector{Float64}   # typed: opts is a Dict{Symbol,Any}
        if M.pin
            for h in 1:nT
                Fg[tr(h)] += g[tr(h)] - M.pinT[h]
            end
        else
            for h in 1:nT
                T = g[tr(h)]
                Fg[tr(h)] += hex_C(M, h, T) * (a0 * T + a1 * M.Tn[h] + a2 * M.Tnm1[h]) / M.dt
            end
            kdir(h, d, T) = hm.kc[d, h] + ks * hm.fair[h] * air_kT(kair, T)
            for h in 1:nT
                i, j, k = hm.ijk[h]
                wa = (xb[i+1] - xb[i], yb[j+1] - yb[j], zb[k+1] - zb[k])
                Ta = g[tr(h)]
                for d in 1:3
                    nb = (d == 1 ? i + 1 : i, d == 2 ? j + 1 : j, d == 3 ? k + 1 : k)
                    nb[d] > size(hm.id, d) && continue
                    h2 = hm.id[nb...]; h2 == 0 && continue
                    i2, j2, k2 = nb
                    wb = (xb[i2+1] - xb[i2], yb[j2+1] - yb[j2], zb[k2+1] - zb[k2])
                    A = d == 1 ? wa[2] * wa[3] : d == 2 ? wa[1] * wa[3] : wa[1] * wa[2]
                    Tb = g[tr(h2)]
                    G = A / (wa[d] / 2 / kdir(h, d, Ta) + wb[d] / 2 / kdir(h2, d, Tb))
                    q = G * (Ta - Tb)
                    Fg[tr(h)] += q; Fg[tr(h2)] -= q
                end
            end
            for (q, h) in enumerate(hm.conv_h)
                T = g[tr(h)]
                G = hm.conv_A[q] / (hm.conv_d[q] / kdir(h, hm.conv_dir[q], T) + 1 / hm.h_eff)
                Fg[tr(h)] += G * (T - M.th.T_ext)
            end
            for (a, b, G) in hm.links
                ha, hb = Int(a), Int(b)
                q = G * (g[tr(ha)] - g[tr(hb)])
                Fg[tr(ha)] += q; Fg[tr(hb)] -= q
            end
        end
    elseif M.thermal === :lumped
        iT = ns + nc + 1; T = g[iT]
        if M.pin
            Fg[iT] += T - M.pinT[1]
        else
            # Stage 2's balance on half the cell: C(T)/2 dT/dt + hA/2 (T - T_ext) = heat
            Fg[iT] += heat_capacity(M.th, T) / 2 * (a0 * T + a1 * M.Tn[1] + a2 * M.Tnm1[1]) / M.dt + M.th.hA / 2 * (T - M.th.T_ext)
        end
    end
    return Fg
end

"""Full residual. Local cells in parallel; their outputs (current density from the Al foil into the cell, which
leaves it into the Cu foil; heat) are scattered serially. Returns F; jout, qout (per cell) as side results."""
function residual3d!(F::Vector{Float64}, u::Vector{Float64}, M::Model3D; jout = zeros(M.ncol), qout = zeros(M.ncol))
    n1 = M.n1; nn = M.mesh.nn
    nt = Threads.maxthreadid()
    bufs = [(zeros(n1 + 3), zeros(n1 + nn)) for _ in 1:nt]
    iapp = M.ctxs[1].ly.iapp
    Threads.@threads :static for k in 1:M.ncol
        w, R = bufs[Threads.threadid()]
        col_ext!(w, u, M, k)
        col_eval!(R, w, M.ctxs[k], M)
        off = (k - 1) * n1
        @inbounds for j in 1:n1
            F[off+j] = R[j]
        end
        jout[k] = w[iapp]; qout[k] = sum(view(R, n1+1:n1+nn))
    end
    fill!(view(F, M.G0+1:M.n), 0.0)
    for k in 1:M.ncol
        A = M.cols[k].area
        a = bCu(M, k); b = bAl(M, k); c = bT(M, k)
        a != 0 && (F[a] -= A * jout[k])
        F[b] += A * jout[k]
        (c != 0 && !M.pin) && (F[c] -= A * qout[k])
    end
    Fg = zeros(M.n - M.G0)
    global_rows!(Fg, view(u, M.G0+1:M.n), M)
    @views F[M.G0+1:M.n] .+= Fg
    return F
end

"The OCV state (guide 9.8) as the initial guess, in the given mode."
function initial_guess3d(M::Model3D)
    u = zeros(M.n)
    cell = M.cell
    En = eeq(cell, cell.neg, cell.neg.cs0 / cell.neg.csmax); Ep = eeq(cell, cell.pos, cell.pos.cs0 / cell.pos.csmax)
    for k in 1:M.ncol
        c = M.ctxs[k]; c.mode = M.mode
        u[(k-1)*M.n1+1:k*M.n1] .= initial_guess(c)
    end
    for (i, s) in enumerate(M.foil === :sheet ? M.sheet : SheetCell[])
        u[M.is0+i] = s.foil == 1 ? 0.0 : Ep - En
    end
    for (i, p) in enumerate(M.con_pol)
        u[M.ic0+i] = p == 1 ? 0.0 : Ep - En
    end
    u[M.iT0+1:M.iT0+M.nT] .= cell.T
    u[M.iE] = Ep - En
    u[M.iI] = M.mode == CC_DCH ? -M.I1C : M.mode == CC_CH ? M.I1C : 0.0
    return u
end

"Set the protocol state on the model and every local cell."
function set_mode!(M::Model3D, m::Mode)
    M.mode = m
    for c in M.ctxs; c.mode = m; end
end
function set_kin!(M::Model3D, kin::Symbol)
    M.kin = kin
    for c in M.ctxs; c.kin = kin; end
end
function set_pin!(M::Model3D, pin::Bool, u::Vector{Float64})
    M.pin = pin
    for (k, c) in enumerate(M.ctxs)
        c.pin = pin
        pin && (c.pinvals .= view(u, (k-1)*M.n1+1:k*M.n1))
    end
    pin && M.nT > 0 && (M.pinT .= view(u, M.iT0+1:M.iT0+M.nT))
end
"BDF coefficients and storage history of every local cell and of T."
function set_bdf3d!(M::Model3D, dt::Float64, a::NTuple{3,Float64}, un::Vector{Float64}, unm1)
    M.dt = dt; M.a = a
    Threads.@threads :static for k in 1:M.ncol
        c = M.ctxs[k]; c.dt = dt; c.a = a
        c.Sn .= storage(c, view(un, (k-1)*M.n1+1:k*M.n1))
        unm1 === nothing || (c.Snm1 .= storage(c, view(unm1, (k-1)*M.n1+1:k*M.n1)))
    end
    M.nT > 0 && (M.Tn .= view(un, M.iT0+1:M.iT0+M.nT))
    (M.nT > 0 && unm1 !== nothing) && (M.Tnm1 .= view(unm1, M.iT0+1:M.iT0+M.nT))
end
