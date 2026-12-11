# Finite-volume mesh (guide §9.1, decision 2 and 4): a tensor-product grid in (r, z) whose lines pass through every corner
# of the simplified geometry, the pipe wall as whole blocked cells (lip block × pipe block), every wall a set of whole faces.
# Block definitions from data/tables/meshes.csv (no mesh number is typed here).

"""
    graded(N, L; q, fine = :right | :left | :both) -> faces (length N+1, from 0 to L)

q is the ratio of the largest to the smallest width (not a per-cell growth factor); `:both` is symmetric about the block
centre (q within each half). The guide's function (§9.1) with the last face set to L exactly.
"""
function graded(N::Int, L::Float64; q::Float64 = 1.0, fine::Symbol = :right)
    N >= 1 || error("graded: N ≥ 1")
    fine in (:right, :left, :both) || error("graded: fine = $fine")
    if fine === :both
        iseven(N) || error("graded: fine = :both needs an even N (got $N)")
        hL = graded(N ÷ 2, L / 2; q = q, fine = :left)              # 0 … L/2, fine at 0
        return vcat(hL, (L .- reverse(hL))[2:end])                    # mirrored: fine at L as well
    end
    r = N > 1 ? q^(1 / (N - 1)) : 1.0
    w = [r^(k - 1) for k in 1:N]                                      # increasing: fine at the left
    fine === :right && reverse!(w)
    w .*= L / sum(w)
    f = [0.0; cumsum(w)]
    f[end] = L
    return f
end

"""
q of a block given its count N and smallest width h_min (rule N17): bisection on the growth ratio g of the graded half (or
whole) block, to the resolution of Float64 (the loop stops when the midpoint equals an end of the bracket).
"""
function q_from_hmin(N::Int, L::Float64, hmin::Float64, fine::Symbol)
    Nh, Lh = fine === :both ? (N ÷ 2, L / 2) : (N, L)
    Nh == 1 && return 1.0
    hmin < Lh / Nh || error("q_from_hmin: h_min = $hmin ≥ the uniform width $(Lh / Nh)")
    width(g) = Lh / sum(g^k for k in 0:Nh-1)                         # smallest width at growth ratio g (decreasing in g)
    lo, hi = 1.0, 2.0
    while width(hi) > hmin
        hi *= 2
    end
    while true
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        width(mid) > hmin ? (lo = mid) : (hi = mid)
    end
    g = abs(width(lo) - hmin) <= abs(width(hi) - hmin) ? lo : hi
    return g^(Nh - 1)
end

struct Block
    name::Symbol          # :jet, :lip, :coflow (r); :pipe, :downstream (z)
    dir::Symbol           # :r or :z
    N::Int
    q::Float64            # largest/smallest width
    hmin_spec::Float64    # the specified h_min (NaN for spec "N,q")
    spec::String
    fine::Symbol
    x0::Float64           # block start (m)
    x1::Float64           # block end (m)
    status::String
end

"""
The mesh: faces and centres in r and z, block index ranges, the fluid mask, the kind of every axial face (`zkind[i, jf]`,
the face below cell (i, jf); jf = nz + 1 is the top) and radial face (`rkind[if, j]`, the face left of cell (if, j);
if = nr + 1 is r = W), and the geometry. Face kinds: :interior, :fuel_inlet, :coflow_inlet, :outlet, :axis, :slip,
:wall_inner (r = R), :wall_outer (r = R + t_w), :wall_liptop (z = L_p), :solid (between blocked cells or below a blocked cell).
"""
struct Mesh
    id::String
    rf::Vector{Float64}
    zf::Vector{Float64}
    rc::Vector{Float64}
    zc::Vector{Float64}
    dr::Vector{Float64}
    dz::Vector{Float64}
    nr::Int
    nz::Int
    blocks::Vector{Block}
    range::Dict{Symbol,UnitRange{Int}}
    fluid::BitMatrix
    zkind::Matrix{Symbol}
    rkind::Matrix{Symbol}
    R::Float64
    tw::Float64
    W::Float64
    Lp::Float64
    H::Float64
    sha256::String
end

"Rows of data/tables/meshes.csv grouped by mesh id, in file order."
function read_mesh_specs(path::AbstractString)
    header, rows, _ = read_csv(path)
    c = Dict(n => column(header, n) for n in ("mesh", "block", "direction", "N", "q", "h_min", "spec", "fine_end", "status"))
    specs = Dict{String,Vector{NamedTuple}}()
    order = String[]
    for f in rows
        id = strip(f[c["mesh"]])
        haskey(specs, id) || (specs[id] = NamedTuple[]; push!(order, id))
        qs, hs = strip(f[c["q"]]), strip(f[c["h_min"]])
        push!(specs[id], (block = Symbol(strip(f[c["block"]])), dir = Symbol(strip(f[c["direction"]])),
                          N = parse(Int, f[c["N"]]), q = isempty(qs) ? NaN : parse(Float64, qs),
                          hmin = isempty(hs) ? NaN : parse(Float64, hs), spec = strip(f[c["spec"]]),
                          fine = Symbol(strip(f[c["fine_end"]])), status = strip(f[c["status"]])))
    end
    return specs, order
end

"Mesh ids available in data/tables/meshes.csv."
mesh_ids(P::Params) = read_mesh_specs(joinpath(P.datadir, "tables", "meshes.csv"))[2]

"""
    build_mesh(P, id) -> Mesh

The geometry from the rows D, Pth, Lpipe, W_domain, H_domain (R = D/2); blocks jet [0, R], lip [R, R + t_w], coflow
[R + t_w, W] in r; pipe [0, L_p], downstream [L_p, H] in z; the lip block × pipe block is blocked (the pipe wall).
"""
function build_mesh(P::Params, id::AbstractString; no_pipe::Bool = false)
    specs, _ = read_mesh_specs(joinpath(P.datadir, "tables", "meshes.csv"))
    haskey(specs, id) || error("mesh $id not in meshes.csv")
    R = P.D / 2; tw = P.Pth; W = P.W_domain; Lp = P.Lpipe; H = P.H_domain
    ends = Dict(:jet => (0.0, R), :lip => (R, R + tw), :coflow => (R + tw, W), :pipe => (0.0, Lp), :downstream => (Lp, H))
    rorder = (:jet, :lip, :coflow); zorder = (:pipe, :downstream)
    rows = Dict(s.block => s for s in specs[id])
    Set(keys(rows)) == Set((rorder..., zorder...)) || error("mesh $id: blocks $(keys(rows)) incomplete")
    blocks = Block[]
    function line(order, dir)
        faces = [0.0]
        rng = Dict{Symbol,UnitRange{Int}}()
        for name in order
            s = rows[name]
            s.dir === dir || error("mesh $id: block $name has direction $(s.dir), expected $dir")
            x0, x1 = ends[name]
            L = x1 - x0
            q = if s.spec == "N,q"
                s.q
            elseif s.spec == "N,h_min"
                q_from_hmin(s.N, L, s.hmin, s.fine)
            else
                error("mesh $id block $name: spec $(s.spec)")
            end
            loc = graded(s.N, L; q = q, fine = s.fine)
            glob = x0 .+ loc
            glob[1] = x0; glob[end] = x1
            n0 = length(faces) - 1
            append!(faces, glob[2:end])
            rng[name] = (n0 + 1):(n0 + s.N)
            push!(blocks, Block(name, dir, s.N, q, s.hmin, s.spec, s.fine, x0, x1, s.status))
        end
        return faces, rng
    end
    rf, rr = line(rorder, :r)
    zf, zr = line(zorder, :z)
    nr, nz = length(rf) - 1, length(zf) - 1
    rc = (rf[1:end-1] .+ rf[2:end]) ./ 2; dr = diff(rf)
    zc = (zf[1:end-1] .+ zf[2:end]) ./ 2; dz = diff(zf)
    fluid = trues(nr, nz)
    if !no_pipe                                  # TEST_NO_PIPE (identity (a) of §9.8): the lip block is fluid too
        for i in rr[:lip], j in zr[:pipe]
            fluid[i, j] = false
        end
    end
    zkind = fill(:solid, nr, nz + 1)
    for i in 1:nr
        zkind[i, 1] = !fluid[i, 1] ? :solid : i in rr[:jet] ? :fuel_inlet : :coflow_inlet
        zkind[i, nz+1] = fluid[i, nz] ? :outlet : :solid
        for jf in 2:nz
            a, b = fluid[i, jf-1], fluid[i, jf]
            zkind[i, jf] = a && b ? :interior : (!a && b) ? :wall_liptop : (a && !b) ? :wall_bottom : :solid
        end
    end
    any(==(:wall_bottom), zkind) && error("mesh $id: a fluid cell sits below a blocked cell (not this geometry)")
    rkind = fill(:solid, nr + 1, nz)
    for j in 1:nz
        rkind[1, j] = :axis
        rkind[nr+1, j] = fluid[nr, j] ? :slip : :solid
        for f in 2:nr
            a, b = fluid[f-1, j], fluid[f, j]
            rkind[f, j] = a && b ? :interior : (a && !b) ? :wall_inner : (!a && b) ? :wall_outer : :solid
        end
    end
    ctx = SHA.SHA256_CTX()
    SHA.update!(ctx, reinterpret(UInt8, rf)); SHA.update!(ctx, reinterpret(UInt8, zf))
    SHA.update!(ctx, Vector{UInt8}(vec(fluid)))
    sha = bytes2hex(SHA.digest!(ctx))
    rng = merge(rr, zr)
    return Mesh(no_pipe ? String(id) * "-nopipe" : String(id), rf, zf, rc, zc, dr, dz, nr, nz, blocks, rng, fluid, zkind, rkind,
                R, tw, W, Lp, H, sha)
end

# Geometric quantities (per radian; guide §9.1)
"Scalar control volume V_ij = r_i Δr_i Δz_j."
cell_volume(m::Mesh, i::Int, j::Int) = m.rc[i] * m.dr[i] * m.dz[j]
"Axial face area A^z_i = r_i Δr_i."
area_z(m::Mesh, i::Int) = m.rc[i] * m.dr[i]
"Radial face area A^r = r_f Δz_j at the face left of cell index `f` (r_f = rf[f])."
area_r(m::Mesh, f::Int, j::Int) = m.rf[f] * m.dz[j]

"Analytic fluid volume per radian: (W² H − ((R + t_w)² − R²) L_p)/2."
exact_fluid_volume(m::Mesh) = (m.W^2 * m.H - ((m.R + m.tw)^2 - m.R^2) * m.Lp) / 2

"Number of wall faces of each fluid cell (walls of every kind)."
function walls_per_cell(m::Mesh)
    nw = zeros(Int, m.nr, m.nz)
    for i in 1:m.nr, j in 1:m.nz
        m.fluid[i, j] || continue
        for k in (m.zkind[i, j], m.zkind[i, j+1], m.rkind[i, j], m.rkind[i+1, j])
            startswith(String(k), "wall") && (nw[i, j] += 1)
        end
    end
    return nw
end

"Fluid cells reachable from the outlet row through interior faces (breadth-first)."
function connected_to_outlet(m::Mesh)
    seen = falses(m.nr, m.nz)
    queue = Tuple{Int,Int}[]
    for i in 1:m.nr
        m.zkind[i, m.nz+1] === :outlet && (seen[i, m.nz] = true; push!(queue, (i, m.nz)))
    end
    while !isempty(queue)
        i, j = popfirst!(queue)
        for (ii, jj, k) in ((i, j + 1, j + 1 <= m.nz ? m.zkind[i, j+1] : :none), (i, j - 1, m.zkind[i, j]),
                            (i + 1, j, m.rkind[i+1, j]), (i - 1, j, m.rkind[i, j]))
            k === :interior || continue
            seen[ii, jj] && continue
            seen[ii, jj] = true
            push!(queue, (ii, jj))
        end
    end
    return seen
end

"""
    mesh_checks(m) -> NamedTuple

The Stage-0 mesh checks (gate G0.6, §11.10 step 3): fluid count; Σ V against the analytic volume; face counts by kind;
walls on grid lines; no fluid cell isolated from the outlet; no fluid cell touching two walls; faces strictly increasing.
"""
function mesh_checks(m::Mesh)
    nfluid = count(m.fluid)
    vsum = sum([cell_volume(m, i, j) for i in 1:m.nr, j in 1:m.nz if m.fluid[i, j]])   # array sum: pairwise
    vex = exact_fluid_volume(m)
    kinds = Dict{Symbol,Int}()
    for k in m.zkind
        kinds[k] = get(kinds, k, 0) + 1
    end
    for k in m.rkind
        kinds[k] = get(kinds, k, 0) + 1
    end
    nconn = count(connected_to_outlet(m) .& m.fluid)
    nw = walls_per_cell(m)
    on_lines = (m.R in m.rf) && ((m.R + m.tw) in m.rf) && (m.Lp in m.zf) && m.rf[end] == m.W && m.zf[end] == m.H &&
               m.rf[1] == 0.0 && m.zf[1] == 0.0
    return (nfluid = nfluid, vol_sum = vsum, vol_exact = vex, vol_relerr = abs(vsum - vex) / vex, kinds = kinds,
            walls_on_gridlines = on_lines, n_connected = nconn, isolated = nfluid - nconn,
            max_walls_per_cell = maximum(nw), increasing = all(diff(m.rf) .> 0) && all(diff(m.zf) .> 0))
end

"Block of a mesh by name."
block(m::Mesh, name::Symbol) = m.blocks[findfirst(b -> b.name === name, m.blocks)]
