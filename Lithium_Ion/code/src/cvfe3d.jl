# Stage 5: the fully resolved 3D cell (guide 14.7) by vertex-centred finite volumes (CVFE, guide 29.2) on the
# reference's decoded mesh (scripts/stage5_export_mesh.py: tetrahedra, pyramids, prisms, hexahedra), or on any mesh of
# the same element types.
#
# Every roll layer is resolved as in Stage 3, now in 3D: electrolyte (ln c_l, φ_l) in the coatings, separators and cores;
# φ_s in the coatings, foils, tabs, connector plates, rivets and poles; the particles of every electrode node, condensed
# exactly (N10); and one temperature per node of every domain, solved monolithically (decision of 29.2). The cell's
# terminals are faces: the positive pole top (boundary 6527) is at E_cell, the negative one (6786) grounded. The lower
# and upper parts of the mesh meet on the identity pair at z = 193.5 mm: every destination node is a slave whose
# values are the source face's interpolation, u_s = Σ w u_m, and whose balance rows are added to its masters with the
# same weights (strong continuity, deviation D7), which conserves charge and energy across the pair.
#
# Fluxes are the element's pair couplings K_ab = ∫ ∇φ_a·∇φ_b dV times the element's coefficient, in the difference
# form Σ_b K_ab (u_b − u_a) (Stage 3: the foils' 10⁷ S/m cancel otherwise). The heat sources are the face work of every
# pair flux (Joule heat of the ionic and electronic currents, split half to each node) and, at the electrode nodes,
# the reaction heat i_v (η + T ∂E_eq/∂T) and the approximate heat of mixing (MIXING_HEAT, :approx by default since the
# user's decision of 14 October 2026, A27; segregated solve only).
# Storage, reaction, convection and the particles sit at the nodes. The current unknown i_app is the mean current
# density on the paired positive area, as in Stages 1-3; the cell current is i_app A_paired (the half cell carries half).
#
# Switches: THERMAL (true: the temperature field; false: isothermal at T_init, which on a flat strip reproduces Stage 1:
# the N20 anchor), CORE (:separator, the reference; :inert, A3).

const R3_NEG = 1; const R3_SEP = 2; const R3_POS = 3; const R3_CU = 4; const R3_AL = 5
const R3_NTAB = 6; const R3_PTAB = 7; const R3_NCON = 8; const R3_PCON = 9; const R3_CORE = 10
const R3_STEEL = 11; const R3_RUBBER = 12; const R3_AIR = 13
const ROLE3 = Dict("neg" => R3_NEG, "sep" => R3_SEP, "pos" => R3_POS, "neg_cc_foil" => R3_CU, "pos_cc_foil" => R3_AL,
                   "neg_tab" => R3_NTAB, "pos_tab" => R3_PTAB, "neg_connector" => R3_NCON, "pos_connector" => R3_PCON,
                   "roll_core_sep" => R3_CORE, "steel" => R3_STEEL, "rubber" => R3_RUBBER, "air" => R3_AIR)
r3_electrolyte(r) = r == R3_NEG || r == R3_SEP || r == R3_POS || r == R3_CORE
r3_solid(r) = r == R3_NEG || r == R3_POS || (R3_CU <= r <= R3_PCON)
r3_copper(r) = r == R3_CU || r == R3_NTAB || r == R3_NCON
r3_aluminium(r) = r == R3_AL || r == R3_PTAB || r == R3_PCON

# ------------------------------------------------------------------------------------------------ elements
const GL2 = (-1 / sqrt(3), 1 / sqrt(3))
const GL3 = ((-sqrt(3 / 5), 5 / 9), (0.0, 8 / 9), (sqrt(3 / 5), 5 / 9))
const TRI3 = ((1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3))

"Reference shape functions and their gradients (rows) at a point, for the element types of the decoded mesh."
function shape3d(k::Int, ξ, η, ζ)
    if k == 8                                   # hexahedron, lexicographic: node a-1 = bits (ξ, η, ζ)
        N = zeros(8); dN = zeros(8, 3)
        for a in 1:8
            s = ((a - 1) & 1 == 1 ? 1.0 : -1.0, (a - 1) & 2 == 2 ? 1.0 : -1.0, (a - 1) & 4 == 4 ? 1.0 : -1.0)
            fx, fy, fz = 1 + s[1] * ξ, 1 + s[2] * η, 1 + s[3] * ζ
            N[a] = fx * fy * fz / 8
            dN[a, 1] = s[1] * fy * fz / 8; dN[a, 2] = s[2] * fx * fz / 8; dN[a, 3] = s[3] * fx * fy / 8
        end
        return N, dN
    elseif k == 6                               # prism: triangle (1-ξ-η, ξ, η) × line, bottom 1 2 3, top 4 5 6
        L = (1 - ξ - η, ξ, η); dL = ((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0))
        N = zeros(6); dN = zeros(6, 3)
        for i in 1:3, (a, s) in ((i, -1.0), (i + 3, 1.0))
            N[a] = L[i] * (1 + s * ζ) / 2
            dN[a, 1] = dL[i][1] * (1 + s * ζ) / 2; dN[a, 2] = dL[i][2] * (1 + s * ζ) / 2; dN[a, 3] = L[i] * s / 2
        end
        return N, dN
    elseif k == 5                               # pyramid as a collapsed hexahedron: base lexicographic, apex 5
        N = zeros(5); dN = zeros(5, 3)
        for a in 1:4
            s = ((a - 1) & 1 == 1 ? 1.0 : -1.0, (a - 1) & 2 == 2 ? 1.0 : -1.0)
            N[a] = (1 + s[1] * ξ) * (1 + s[2] * η) * (1 - ζ) / 8
            dN[a, 1] = s[1] * (1 + s[2] * η) * (1 - ζ) / 8
            dN[a, 2] = s[2] * (1 + s[1] * ξ) * (1 - ζ) / 8
            dN[a, 3] = -(1 + s[1] * ξ) * (1 + s[2] * η) / 8
        end
        N[5] = (1 + ζ) / 2; dN[5, 3] = 0.5
        return N, dN
    end
    error("shape3d: $k nodes")
end

function quadrature3d(k::Int)
    k == 8 && return [((x, y, z), 1.0) for x in GL2, y in GL2, z in GL2] |> vec
    k == 6 && return vec([((p[1], p[2], z), 1 / 6) for p in TRI3, z in GL2])
    k == 5 && return vec([((x[1], y[1], z[1]), x[2] * y[2] * z[2]) for x in GL3, y in GL3, z in GL3])
    error("quadrature3d: $k nodes")
end

"""Stiffness K_ab = ∫ ∇φ_a·∇φ_b dV and lumped weights w_a = ∫ φ_a dV of one element (4, 5, 6 or 8 nodes, COMSOL's
local order). Tetrahedra exactly; the others by Gauss quadrature on the reference element (pyramids as collapsed
hexahedra, 27 points). K is made exactly symmetric (antisymmetric pair fluxes)."""
function element_matrices3d(X::Matrix{Float64}, nodes::AbstractVector{<:Integer})
    k = length(nodes)
    P = X[:, nodes]
    K = zeros(k, k); w = zeros(k)
    if k == 4
        M = hcat(P[:, 2] .- P[:, 1], P[:, 3] .- P[:, 1], P[:, 4] .- P[:, 1])
        V = abs(det(M)) / 6
        Gr = [-1.0 -1.0 -1.0; 1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0] / M       # rows: ∇φ_a (Gr * M = ref gradients)
        K .= V .* (Gr * Gr')
        w .= V / 4
    else
        for ((ξ, η, ζ), wq) in quadrature3d(k)
            N, dN = shape3d(k, ξ, η, ζ)
            J = P * dN                              # 3 × 3: ∂x/∂(ξ, η, ζ)
            dJ = det(J)
            G = dN / J                              # rows: ∇φ_a = dN_a J⁻¹
            K .+= (abs(dJ) * wq) .* (G * G')
            w .+= (abs(dJ) * wq) .* N
        end
    end
    K .= (K .+ K') ./ 2
    return K, w
end

"Lumped weights ∫ φ_a dA of a boundary face: triangle (A/3 each) or lexicographic quadrilateral (bilinear, 2×2 Gauss)."
function face_weights(X::Matrix{Float64}, f::AbstractVector{<:Integer})
    if length(f) == 3
        a = norm(cross(X[:, f[2]] .- X[:, f[1]], X[:, f[3]] .- X[:, f[1]])) / 2
        return fill(a / 3, 3)
    end
    w = zeros(4)
    for ξ in GL2, η in GL2
        N = ((1 - ξ) * (1 - η), (1 + ξ) * (1 - η), (1 - ξ) * (1 + η), (1 + ξ) * (1 + η)) ./ 4
        dξ = (-(1 - η), (1 - η), -(1 + η), (1 + η)) ./ 4
        dη = (-(1 - ξ), -(1 + ξ), (1 - ξ), (1 + ξ)) ./ 4
        t1 = sum(X[:, f[a]] .* dξ[a] for a in 1:4); t2 = sum(X[:, f[a]] .* dη[a] for a in 1:4)
        w .+= norm(cross(t1, t2)) .* collect(N)
    end
    return w
end

# ------------------------------------------------------------------------------------------------ mesh
struct Mesh3D
    X::Matrix{Float64}                  # 3 × nn (m)
    conn::Vector{Vector{Int}}
    role::Vector{Int}
    active::BitVector                   # false: element left out (CORE = :inert)
    K::Vector{Matrix{Float64}}
    w::Vector{Vector{Float64}}
    nn::Int
    elec::Vector{Int}                   # 0, 1 negative, 2 positive
    has_l::BitVector
    has_s::BitVector
    ground::BitVector                   # φ_s = 0 (negative terminal face)
    term::BitVector                     # φ_s = E_cell (positive terminal face)
    Vl::Vector{Float64}                 # Σ ε_l ∫φ (m³)
    Ved::Vector{Float64}                # Σ ∫φ over electrode elements (m³)
    Cth::Vector{Float64}                # Σ ρ c_p ∫φ over every element but air (J/K)
    Vair::Vector{Float64}               # Σ ∫φ over air elements (m³)
    Aconv::Vector{Float64}              # convective area (m²)
    slave::BitVector                    # pair destination node: no unknowns of its own
    smaster::Vector{Vector{Int}}
    sweight::Vector{Vector{Float64}}
    Xr::NTuple{2,Vector{Float64}}
    Mr::NTuple{2,Vector{Float64}}
    Ar::NTuple{2,Vector{Float64}}
    hr::NTuple{2,Vector{Float64}}
    Apaired::Float64                    # paired positive-coating area carried by the mesh (m²): I = i_app A_paired
    kth::Vector{Float64}                # thermal conductivity per element (air: NaN, k(T) at the element mean)
    ecolors::Vector{Vector{Int}}        # element colours (no shared nodes within a colour): the threaded assembly
    spec::NamedTuple
end

"""The 3D mesh structure. `conn`, `role` (codes R3_*) and node coordinates `X` (3 × nn); terminal node sets; the
convective faces (triangles and lexicographic quadrilaterals); the slaves as (node, masters, weights) triples."""
function build_mesh3d(cell::Cell1D, pt::ParamTable, X::Matrix{Float64}, conn::Vector{Vector{Int}}, role::Vector{Int};
                      ground_nodes::Vector{Int}, term_nodes::Vector{Int}, conv_faces = Vector{Vector{Int}}(),
                      slaves = Tuple{Int,Vector{Int},Vector{Float64}}[], Apaired::Float64, Nr_neg = 40, Nr_pos = 40,
                      CORE::Symbol = :separator, spec = (;))
    g(id) = pval(pt, id)
    nn = size(X, 2); ne = length(conn)
    active = trues(ne)
    CORE === :inert && (active .= role .!= R3_CORE)
    K = Vector{Matrix{Float64}}(undef, ne); w = Vector{Vector{Float64}}(undef, ne)
    Threads.@threads for e in 1:ne
        K[e], w[e] = element_matrices3d(X, conn[e])
    end
    ρc = Dict(R3_NEG => g("ht/solid3:rho") * g("ht/solid3:Cp"), R3_POS => g("ht/solid4:rho") * g("ht/solid4:Cp"),
              R3_SEP => g("ht/solid2:rho") * g("ht/solid2:Cp"), R3_CORE => g("ht/solid2:rho") * g("ht/solid2:Cp"),
              R3_STEEL => g("mat9/def:density") * g("mat9/def:heatcapacity"),
              R3_RUBBER => g("mat10/def:density") * g("mat10/def:heatcapacity"))
    kt = Dict(R3_NEG => g("ht/solid3:k"), R3_POS => g("ht/solid4:k"), R3_SEP => g("ht/solid2:k"), R3_CORE => g("ht/solid2:k"),
              R3_STEEL => g("mat9/def:thermalconductivity"), R3_RUBBER => g("mat10/def:thermalconductivity"), R3_AIR => NaN)
    for r in (R3_CU, R3_NTAB, R3_NCON)
        ρc[r] = g("mat6/def:density") * g("mat6/def:heatcapacity"); kt[r] = g("mat6/def:thermalconductivity")
    end
    for r in (R3_AL, R3_PTAB, R3_PCON)
        ρc[r] = g("mat5/def:density") * g("mat5/def:heatcapacity"); kt[r] = g("mat5/def:thermalconductivity")
    end
    elec = zeros(Int, nn); has_l = falses(nn); has_s = falses(nn)
    Vl = zeros(nn); Ved = zeros(nn); Cth = zeros(nn); Vair = zeros(nn)
    eps_r = Dict(R3_NEG => cell.neg.epsl, R3_SEP => cell.epsl_sep, R3_POS => cell.pos.epsl, R3_CORE => cell.epsl_sep)
    for e in 1:ne
        r = role[e]
        for (a, i) in enumerate(conn[e])
            role[e] == R3_AIR ? (Vair[i] += w[e][a]) : (Cth[i] += ρc[r] * w[e][a])    # heat capacity: every element
            active[e] || continue
            if r3_electrolyte(r)
                has_l[i] = true; Vl[i] += eps_r[r] * w[e][a]
            end
            r3_solid(r) && (has_s[i] = true)
            if r == R3_NEG || r == R3_POS
                k = r == R3_NEG ? 1 : 2
                (elec[i] == 0 || elec[i] == k) || error("node $i touches both electrodes")
                elec[i] = k; Ved[i] += w[e][a]
            end
        end
    end
    ground = falses(nn); term = falses(nn)
    ground[ground_nodes] .= true; term[term_nodes] .= true
    any(ground) && any(term) || error("no terminal nodes")
    all(has_s[ground]) && all(has_s[term]) || error("a terminal node carries no electronic potential")
    Aconv = zeros(nn)
    for f in conv_faces
        Aconv[f] .+= face_weights(X, f)
    end
    slave = falses(nn); smaster = [Int[] for _ in 1:nn]; sweight = [Float64[] for _ in 1:nn]
    for (s, ms, ws) in slaves
        slave[s] = true; smaster[s] = ms; sweight[s] = ws
    end
    for s in findall(slave)
        has_l[s] && error("slave node $s carries the electrolyte (the pair has none)")
        (ground[s] || term[s] || elec[s] > 0) && error("slave node $s is a terminal or electrode node")
        for m in smaster[s]
            slave[m] && error("slave $s has a slave master $m")
            has_s[s] && !has_s[m] && error("slave $s carries φ_s but its master $m does not")
        end
    end
    Xn, Xp = particle_nodes(Nr_neg), particle_nodes(Nr_pos)
    Mn, An, hn = particle_fv(Xn); Mp, Ap, hp = particle_fv(Xp)
    kth = [kt[role[e]] for e in 1:ne]
    return Mesh3D(X, conn, role, active, K, w, nn, elec, has_l, has_s, ground, term, Vl, Ved, Cth, Vair, Aconv,
                  slave, smaster, sweight, (Xn, Xp), (Mn, Mp), (An, Ap), (hn, hp), Apaired, kth, element_colors(conn, nn),
                  (; spec..., Nr_neg, Nr_pos, CORE, ne, nn))
end

"""Read the exported decoded mesh (scripts/stage5_export_mesh.py) as (X, conn, role, ground, term, conv faces,
slaves, manifest); every index 1-based."""
function load_mesh3d(dir::AbstractString)
    man = read(joinpath(dir, "manifest.json"), String)
    shape(name) = (m = match(Regex("\"$name\": \\[\\s*([0-9]+)(?:,\\s*([0-9]+))?\\s*\\]"), man);
                   m === nothing ? (0, 0) : (parse(Int, m[1]), m[2] === nothing ? 1 : parse(Int, m[2])))
    nn = parse(Int, match(r"\"nodes\": ([0-9]+)", man)[1])
    X = Matrix{Float64}(undef, 3, nn)
    read!(joinpath(dir, "nodes.f64"), X)
    rdi(name, (r, c)) = (r == 0 ? zeros(Int32, 0, 0) :
                         permutedims(reshape(read!(joinpath(dir, name * ".i32"), Vector{Int32}(undef, r * c)), c, r)))
    roles = Dict{Int,Int}()
    for l in readlines(joinpath(dir, "domains.csv"))[2:end]
        d, r = split(l, ","); roles[parse(Int, d)] = ROLE3[r]
    end
    conn = Vector{Vector{Int}}(); role = Int[]
    for t in ("hex", "prism", "pyr", "tet")
        sh = shape(t); sh[1] == 0 && continue
        A = rdi(t, sh)
        dom = read!(joinpath(dir, t * "_dom.i32"), Vector{Int32}(undef, sh[1]))
        for e in 1:sh[1]
            push!(conn, Int.(A[e, :]) .+ 1); push!(role, roles[Int(dom[e])])
        end
    end
    faces(name) = (sh = shape(name); sh[1] == 0 ? Vector{Vector{Int}}() : [Int.(r) .+ 1 for r in eachrow(rdi(name, sh))])
    conv = vcat(faces("conv_tri"), faces("conv_quad"))
    term = unique(reduce(vcat, faces("term_pos"))); ground = unique(reduce(vcat, faces("term_neg")))
    ns = shape("slave")[1]
    sl = read!(joinpath(dir, "slave.i32"), Vector{Int32}(undef, ns))
    ptr = read!(joinpath(dir, "slave_ptr.i32"), Vector{Int32}(undef, ns + 1))
    mst = read!(joinpath(dir, "slave_master.i32"), Vector{Int32}(undef, ptr[end]))
    wts = read!(joinpath(dir, "slave_w.f64"), Vector{Float64}(undef, ptr[end]))
    slaves = [(Int(sl[k]) + 1, Int.(mst[ptr[k]+1:ptr[k+1]]) .+ 1, wts[ptr[k]+1:ptr[k+1]]) for k in 1:ns]
    return (; X, conn, role, ground, term, conv, slaves, manifest = man)
end

# ------------------------------------------------------------------------------------------------ layout and context
struct Layout3D
    c::Vector{Int}
    phil::Vector{Int}
    phis::Vector{Int}                   # the unknown holding φ_s (E for the positive terminal nodes); 0 none or grounded
    th::Vector{UnitRange{Int}}
    Tn::Vector{Int}                     # the node's temperature unknown; 0 isothermal or slave
    iapp::Int
    E::Int
    T::Int                              # 0: the integrator's lumped-temperature hooks stay off
    n::Int
    diff::Vector{Int}
    block::Vector{Int}                  # 1 ln c, 2 φ_l, 3 φ_s and E, 4 θ, 5 i_app, 6 T
    term_nodes::Vector{Int}
    srow::Vector{Int}                   # raw row of each node's solid balance (slaves: a raw row of their own)
    Trow::Vector{Int}                   # raw row of each node's energy balance (slaves: a raw row of their own)
    nraw::Int
end

function build_layout3d(m::Mesh3D, thermal::Bool)
    nn = m.nn
    c = zeros(Int, nn); phil = zeros(Int, nn); phis = zeros(Int, nn); th = [1:0 for _ in 1:nn]; Tn = zeros(Int, nn)
    k = 0; block = Int[]
    for i in 1:nn
        m.slave[i] && continue
        if m.has_l[i]
            c[i] = (k += 1); push!(block, 1)
            phil[i] = (k += 1); push!(block, 2)
        end
        if m.has_s[i] && !m.ground[i] && !m.term[i]
            phis[i] = (k += 1); push!(block, 3)
        end
        if m.elec[i] > 0
            nr = length(m.Xr[m.elec[i]])
            th[i] = (k + 1):(k + nr); k += nr; append!(block, fill(4, nr))
        end
        if thermal
            Tn[i] = (k += 1); push!(block, 6)
        end
    end
    iapp = (k += 1); push!(block, 5)
    E = (k += 1); push!(block, 3)
    n = k
    term_nodes = findall(m.term)
    srow = zeros(Int, nn); Trow = copy(Tn); nraw = n
    for i in 1:nn
        phis[i] > 0 && (srow[i] = phis[i])
    end
    for (j, i) in enumerate(term_nodes)
        phis[i] = E
        srow[i] = j == 1 ? E : (nraw += 1)
    end
    # the slaves' balances are raw rows of their own, added into their masters' rows afterwards (Craw): folded inside
    # the residual they would give the masters rows of up to 900 columns (a coarse face under a fine one) and the
    # colouring as many colours
    for i in 1:nn
        m.slave[i] || continue
        m.has_s[i] && (srow[i] = (nraw += 1))
        thermal && (Trow[i] = (nraw += 1))
    end
    diff = Int[]
    for i in 1:nn
        c[i] > 0 && push!(diff, c[i]); append!(diff, th[i]); Tn[i] > 0 && push!(diff, Tn[i])
    end
    return Layout3D(c, phil, phis, th, Tn, iapp, E, 0, n, diff, block, term_nodes, srow, Trow, nraw)
end

mutable struct Ctx3D
    model::Symbol
    cell::Cell1D
    mesh::Mesh3D
    ly::Layout3D
    mode::Mode
    kin::Symbol
    pin::Bool
    pinvals::Vector{Float64}
    dt::Float64
    a::NTuple{3,Float64}
    Sn::Vector{Float64}
    Snm1::Vector{Float64}
    spos::Vector{Int}
    scoef::Vector{Float64}
    sexp::BitVector
    fe::Any
    Craw::SparseMatrixCSC{Float64,Int}
    sigma_cu::Float64
    sigma_al::Float64
    thermal::Bool
    h::Float64                          # convective coefficient (W m⁻² K⁻¹)
    T_ext::Float64
    air_cp::Vector{Float64}
    air_rho_num::Float64
    air_k::Vector{Float64}
    segregated::Bool                    # solve the temperature apart from the electrochemistry, iterated to convergence
    phase::Symbol                       # :full, :A (electrochemistry, T held at frozen), :B (T, the rest held)
    frozen::Vector{Float64}
    plans3d::Dict{Any,Any}              # Jacobian plans per (phase, mode, kin, pin) for the segregated solve
    mn::Any                             # nothing, or the modified-Newton state (MNEWTON, solve_segregated_mn!)
    mixing::Int                         # approximate heat of mixing: 0 off (A27 default), +1 E_th = E_eq + T dE/dT (the
                                        # report's compiled form), -1 E_eq - T dE/dT (documented sign, A22)
    mix_pos::Bool                       # the positive's term (A23)
end

function make_ctx3d(cell::Cell1D, mesh::Mesh3D; pt::ParamTable = load_param_table(), THERMAL::Bool = true,
                    SEGREGATED::Bool = false, MNEWTON::Bool = false, mn_opts::NamedTuple = (;),
                    PARTICLE_MASS::Symbol = :lumped)
    # MIXING_HEAT (:approx, the reference's setting and the default since the user's decision of 14 October 2026, A27;
    # :none the switch): the printed term i_v [E_th(c_s,surf) - E_th(c_s,avg)] of the report's Q_h, as Stage 2's
    # heat_components. Its node term depends on every particle shell (c_s,avg), which the monolithic Jacobian pattern
    # (node rows see the surface shell only) does not carry, so it needs the segregated solve, where the temperature rows
    # are Jacobian rows of phase B only (the shells held) and exact there. Isothermal, there is no heat equation to
    # carry it. The monolithic thermal solve refuses it rather than dropping it.
    mixsw = get(cell.sw, :MIXING_HEAT, :approx)
    mixsw in (:none, :approx) || error("MIXING_HEAT must be :none or :approx")
    mixsw === :approx && THERMAL && !SEGREGATED &&
        error("MIXING_HEAT = :approx (the reference's setting, the default since 14 October 2026, guide A27) needs the " *
              "segregated thermal solve in 3D: make_ctx3d(...; SEGREGATED = true) (`segregated` in run_stage5.jl), or " *
              "build the cell with MIXING_HEAT = :none (`mix=none`) for the monolithic solver")
    mixing = (mixsw === :none || !THERMAL) ? 0 : get(cell.sw, :ETHERM_SIGN, :reference) === :documented ? -1 : 1
    mix_pos = get(cell.sw, :MIX_POS, :on) === :on
    ly = build_layout3d(mesh, THERMAL)
    nd = length(ly.diff)
    spos = zeros(Int, ly.n); scoef = ones(nd); sexp = falses(nd)
    for (p, j) in enumerate(ly.diff)
        spos[j] = p
    end
    for i in 1:mesh.nn
        if ly.c[i] > 0
            scoef[spos[ly.c[i]]] = mesh.Vl[i]; sexp[spos[ly.c[i]]] = true
        end
        if mesh.elec[i] > 0
            M = mesh.Mr[mesh.elec[i]]
            for (k, j) in enumerate(ly.th[i])
                scoef[spos[j]] = M[k]
            end
        end
    end
    I = collect(1:ly.n); J = collect(1:ly.n); V = ones(ly.n)
    for i in ly.term_nodes
        r = ly.srow[i]
        r > ly.n && (push!(I, ly.E); push!(J, r); push!(V, 1.0))
    end
    for s in 1:mesh.nn
        mesh.slave[s] || continue
        for (k, mm) in enumerate(mesh.smaster[s])
            wk = mesh.sweight[s][k]
            (mesh.term[mm] || mesh.ground[mm]) && error("a pair master is a terminal node")
            ly.srow[s] > 0 && (push!(I, ly.srow[mm]); push!(J, ly.srow[s]); push!(V, wk))
            ly.Trow[s] > 0 && (push!(I, ly.Trow[mm]); push!(J, ly.Trow[s]); push!(V, wk))
        end
    end
    Craw = sparse(I, J, V, ly.n, ly.nraw)
    th = build_thermal(pt)
    # PARTICLE_MASS (switch; :lumped is the approved D5 and the default): :consistent gives the particle the
    # reference's own discretisation (model report 2.4.11.14.5: linear elements, 10, cube-root sequence; its default
    # integration order 2, i.e. 2-point Gauss) with the consistent mass ∫ X² ψ_k ψ_l dX in place of the row sums. The
    # vertices, the stiffness ∫ X² ψ_k' ψ_l' dX and the surface vertex are the same in both; the row sums of the
    # consistent mass are the lumped masses, so ∫ X² θ dX (the lithium) is conserved exactly either way.
    PARTICLE_MASS in (:lumped, :consistent) || error("PARTICLE_MASS must be :lumped or :consistent")
    pfe = nothing
    if PARTICLE_MASS === :consistent
        ξ = ((1 - 1 / sqrt(3)) / 2, (1 + 1 / sqrt(3)) / 2)
        MX = (particle_fe(mesh.Xr[1], ξ, (0.5, 0.5))[1], particle_fe(mesh.Xr[2], ξ, (0.5, 0.5))[1])
        for k in 1:2
            maximum(abs, vec(sum(MX[k]; dims = 2)) .- mesh.Mr[k]) <= 1e-12 * maximum(mesh.Mr[k]) ||
                error("consistent particle mass: row sums differ from the lumped masses")
        end
        pfe = (MX = MX,)
    end
    return Ctx3D(:cvfe3d, cell, mesh, ly, CC_DCH, :secondary, false, zeros(ly.n), 1.0, (1.0, -1.0, 0.0), zeros(nd), zeros(nd),
                 spos, scoef, sexp, pfe, Craw, pval(pt, "mat6/def:electricconductivity"),
                 pval(pt, "mat5/def:electricconductivity"), THERMAL, pval(pt, "ht/hf1:h"), th.T_ext, th.air_cp,
                 th.air_rho_num, air_k(pt), SEGREGATED && THERMAL, :full, zeros(ly.n), Dict{Any,Any}(),
                 (MNEWTON && SEGREGATED && THERMAL) ? ChordState(; mn_opts...) : nothing, mixing, mix_pos)
end

E_index(ctx::Ctx3D) = ctx.ly.E
cell_voltage(ctx::Ctx3D, u) = u[ctx.ly.E]

"Node value of a field (index vector idx) with the slaves interpolated; `zero_val` where the node has no unknown."
@inline function nval(u, idx::Vector{Int}, m::Mesh3D, i::Int, zero_val)
    if m.slave[i]
        s = zero(eltype(u))
        for (k, mm) in enumerate(m.smaster[i])
            s += m.sweight[i][k] * (idx[mm] > 0 ? u[idx[mm]] : zero_val)
        end
        return s
    end
    return idx[i] > 0 ? u[idx[i]] : oftype(u[1] * 0, zero_val)
end

"Electronic potential of a node: grounded 0, positive terminal E, slaves interpolated."
@inline phis3(u, ly::Layout3D, m::Mesh3D, i::Int) = nval(u, ly.phis, m, i, 0.0)
@inline temp3(ctx::Ctx3D, u, i::Int) = ctx.thermal ? nval(u, ctx.ly.Tn, ctx.mesh, i, ctx.cell.T) : zero(eltype(u)) + ctx.cell.T

"dT/dt of a node by the BDF formula (slaves: interpolated from their masters)."
function dTdt3(ctx::Ctx3D, u, i::Int)
    m, ly = ctx.mesh, ctx.ly
    m.slave[i] || return bdf_rate(ctx, u, ly.Tn[i])
    s = zero(eltype(u))
    for (k, mm) in enumerate(m.smaster[i])
        s += m.sweight[i][k] * bdf_rate(ctx, u, ly.Tn[mm])
    end
    return s
end

heat_capacity3(ctx::Ctx3D, i::Int, T) = ctx.mesh.Cth[i] +
    ctx.mesh.Vair[i] * ctx.air_rho_num / T * sum(ctx.air_cp[k] * T^(k - 1) for k in eachindex(ctx.air_cp))

# ------------------------------------------------------------------------------------------------ threads
"Threaded loops of the residual and Jacobian (false: serial; the results are identical either way)."
const THREAD3D = Ref(true)
const TFOR_MIN = Ref(256)                    # shorter loops run serially (the tests set 1)

@inline function tfor(f::Fn, r) where {Fn}
    if THREAD3D[] && Threads.nthreads() > 1 && length(r) >= TFOR_MIN[]
        Threads.@threads :static for k in r
            f(k)
        end
    else
        for k in r
            f(k)
        end
    end
    return nothing
end

"""Greedy colouring of the elements: no two elements of a colour share a node. Elements are taken in index order, so
the colouring (and with it the summation order of the residual) is fixed by the mesh alone."""
function element_colors(conn::Vector{Vector{Int}}, nn::Int)
    ne = length(conn)
    deg = zeros(Int, nn)
    for nodes in conn, i in nodes
        deg[i] += 1
    end
    ptr = vcat(1, 1 .+ cumsum(deg)); adj = zeros(Int, ptr[end] - 1); fill_ = copy(ptr)
    for (e, nodes) in enumerate(conn), i in nodes
        adj[fill_[i]] = e; fill_[i] += 1
    end
    color = zeros(Int, ne); stamp = zeros(Int, ne + 1)
    for e in 1:ne
        for i in conn[e], p in ptr[i]:ptr[i+1]-1
            c = color[adj[p]]
            c > 0 && (stamp[c] = e)
        end
        c = 1
        while stamp[c] == e
            c += 1
        end
        color[e] = c
    end
    nc = maximum(color; init = 0)
    return [findall(==(k), color) for k in 1:nc]
end

# ------------------------------------------------------------------------------------------------ residual
"Post-processing hook: a Vector{Float64} of length nn here receives each node's heat source (W) at every Float64 residual."
const Q_OUT = Ref{Any}(nothing)

"The raw residual (length nraw): every row with the positive terminal nodes' solid rows kept apart."
function residual3d_raw!(F::AbstractVector, u::AbstractVector, ctx::Ctx3D)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    TT = eltype(u)
    fill!(F, zero(eltype(F)))
    nn = m.nn
    Fc = zeros(TT, nn); Fl = zeros(TT, nn); Fs = zeros(TT, nn); FT = zeros(TT, nn); q = zeros(TT, nn); RT = zeros(TT, nn)
    c = Vector{TT}(undef, nn); ps = Vector{TT}(undef, nn); Tn = Vector{TT}(undef, nn)
    tfor(1:nn) do i
        c[i] = ly.c[i] > 0 ? exp(u[ly.c[i]]) : zero(TT)
        ps[i] = m.has_s[i] ? phis3(u, ly, m, i) : zero(TT)
        Tn[i] = temp3(ctx, u, i)
    end
    flux = cell.sw[:SALT_FORM] === :flux
    kDc = 2 * R_CONST / F_CONST * (1 + cell.fcl) * (1 - cell.tplus)
    # elements colour by colour: no two elements of a colour share a node, so each node receives its contributions in
    # the colour order whatever the number of threads (bit-reproducible)
    for col in m.ecolors
        tfor(col) do e
            elem3d!(Fc, Fl, Fs, FT, q, u, c, ps, Tn, ctx, e, kDc, flux)
        end
    end
    tfor(1:nn) do i
        node3d!(F, RT, Fc, Fl, Fs, FT, q, u, c, ps, Tn, ctx, i, flux)
    end
    # every node writes its rows; a slave's rows are raw rows of their own, which Craw adds into its masters' rows with
    # the interpolation weights (strong continuity on the pair, conservative)
    tfor(1:nn) do i
        ly.c[i] > 0 && (F[ly.c[i]] = Fc[i])
        ly.phil[i] > 0 && (F[ly.phil[i]] = Fl[i])
        ly.srow[i] > 0 && (F[ly.srow[i]] = Fs[i])
        ly.Trow[i] > 0 && (F[ly.Trow[i]] = RT[i])
    end
    Q_OUT[] isa Vector{Float64} && TT === Float64 && copyto!(Q_OUT[], q)    # post-processing only (heat per node, W)
    iapp = u[ly.iapp]
    F[ly.E] -= iapp * m.Apaired                                  # the terminal current, once
    F[ly.iapp] = mode_residual(cell, ctx.mode, u[ly.E], iapp)
    ctx.phase === :full || freeze_rows!(F, u, ctx)
    return F
end

"""The segregated phases: in :A the energy rows hold T at `frozen` (its other rows are the full model's); in :B every
other row holds its unknown at `frozen` (the energy rows are the full model's). The raw rows that Craw adds into
others (the terminal and slave rows) are zeroed where they belong to the held rows."""
function freeze_rows!(F, u, ctx::Ctx3D)
    m, ly = ctx.mesh, ctx.ly
    if ctx.phase === :A
        tfor(1:m.nn) do i
            r = ly.Trow[i]
            r > 0 || return
            F[r] = m.slave[i] ? zero(eltype(F)) : u[ly.Tn[i]] - ctx.frozen[ly.Tn[i]]
        end
    else
        tfor(1:ly.n) do j
            ly.block[j] == 6 && return
            F[j] = u[j] - ctx.frozen[j]
        end
        for i in ly.term_nodes                                # the terminal and slave solid rows (raw, above n); the
            r = ly.srow[i]; r > ly.n && (F[r] = zero(eltype(F)))   # slaves' energy rows stay
        end
        for i in 1:m.nn
            m.slave[i] && ly.srow[i] > 0 && (F[ly.srow[i]] = zero(eltype(F)))
        end
    end
    return F
end

"One element's fluxes (electrolyte, electronic, heat) and its Joule heat, added to its nodes."
function elem3d!(Fc, Fl, Fs, FT, q, u, c, ps, Tn, ctx::Ctx3D, e::Int, kDc, flux::Bool)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    TT = eltype(Fl)
    r = m.role[e]; nodes = m.conn[e]; k = length(nodes); K = m.K[e]
    Tbar = zero(TT)
    for i in nodes
        Tbar += Tn[i]
    end
    Tbar /= k
    if m.active[e] && r3_electrolyte(r)
        f = r == R3_NEG ? cell.neg.fl : r == R3_POS ? cell.pos.fl : cell.f_sep
        cbar = zero(TT)
        for i in nodes
            cbar += c[i]
        end
        cbar /= k
        κ = f * cell.kscale * kappa_l(cell.tb, cbar)
        kD = kDc * Tbar
        Dl = f * cell.Dl
        for a in 1:k
            ia = nodes[a]
            il = zero(TT); N = zero(TT)
            for b in 1:k
                b == a && continue
                ib = nodes[b]
                dφ = u[ly.phil[ib]] - u[ly.phil[ia]]
                ilab = K[a, b] * κ * (dφ - kD * (u[ly.c[ib]] - u[ly.c[ia]]))
                il += ilab
                N += K[a, b] * Dl * (c[ib] - c[ia])
                ctx.thermal && (q[ia] -= ilab * dφ / 2)              # face work, half to each node of the pair
            end
            Fl[ia] += il
            Fc[ia] += flux ? N + cell.tplus * il / F_CONST : N
        end
    end
    if m.active[e] && r3_solid(r)
        σ = r == R3_NEG ? cell.neg.sigma : r == R3_POS ? cell.pos.sigma : r3_copper(r) ? ctx.sigma_cu : ctx.sigma_al
        for a in 1:k
            ia = nodes[a]
            s = zero(TT)
            for b in 1:k
                b == a && continue
                dφ = ps[nodes[b]] - ps[ia]
                s += K[a, b] * σ * dφ
                ctx.thermal && (q[ia] -= K[a, b] * σ * dφ^2 / 2)
            end
            Fs[ia] += s
        end
    end
    if ctx.thermal
        kth = r == R3_AIR ? air_kT(ctx.air_k, Tbar) : m.kth[e]
        for a in 1:k
            ia = nodes[a]
            s = zero(TT)
            for b in 1:k
                b == a && continue
                s += K[a, b] * kth * (Tn[nodes[b]] - Tn[ia])
            end
            FT[ia] += s
        end
    end
    return nothing
end

"One node's rows: reaction, particles, storage and the energy balance (slaves: their energy row, folded later)."
function node3d!(F, RT, Fc, Fl, Fs, FT, q, u, c, ps, Tn, ctx::Ctx3D, i::Int, flux::Bool)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    TT = eltype(Fl)
    kel = m.elec[i]
    iv = zero(TT)
    if kel > 0
        el = electrode(cell, kel)
        th = ly.th[i]
        θs = u[last(th)]
        ϕs = ps[i]
        if ctx.kin === :secondary
            il_loc, η = iloc(cell, el, θs, c[i], ϕs, u[ly.phil[i]], Tn[i])
            iv = el.av * il_loc
            ctx.thermal && (q[i] += m.Ved[i] * iv * (η + Tn[i] * dEeqdT(cell, el, θs)))
            if ctx.thermal && ctx.mixing != 0 && (kel == 1 || ctx.mix_pos)   # approximate heat of mixing (MIXING_HEAT)
                Mk = m.Mr[kel]
                θa = 3 * sum(Mk[qq] * u[th[qq]] for qq in eachindex(th))      # c_s,avg / c_s,max (cs_average)
                Eth(x) = eeq(cell, el, x, Tn[i]) + ctx.mixing * dEeqdT(cell, el, x) * Tn[i]
                q[i] += m.Ved[i] * iv * (Eth(θs) - Eth(θa))
            end
        else
            il_loc = zero(TT)
        end
        A, hr = m.Ar[kel], m.hr[kel]
        Nr = length(th)
        if ctx.pin
            for j in th
                F[j] = u[j] - ctx.pinvals[j]
            end
        elseif ctx.fe === nothing
            for j in th
                F[j] = bdf_rate(ctx, u, j)
            end
        else
            # consistent particle mass: Σ_l M_kl dθ_l/dt, dθ_l/dt = (BDF rate of the lumped storage M_l θ_l) / M_l
            MX, M = ctx.fe.MX[kel], m.Mr[kel]
            for kk in 1:Nr
                s = zero(TT)
                for l in max(1, kk - 1):min(Nr, kk + 1)
                    s += MX[kk, l] * bdf_rate(ctx, u, th[l]) / M[l]
                end
                F[th[kk]] = s
            end
        end
        if !ctx.pin
            gr = el.Ds / el.rp^2
            for qq in 1:Nr-1
                fl = -gr * A[qq] * (u[th[qq+1]] - u[th[qq]]) / hr[qq]
                F[th[qq]] += fl; F[th[qq+1]] -= fl
            end
            F[th[Nr]] += il_loc / (F_CONST * el.rp * el.csmax)
        end
        if ctx.kin === :secondary
            Fl[i] -= m.Ved[i] * iv
            Fs[i] += m.Ved[i] * iv
        else
            Fs[i] += Fl[i]
            Fl[i] = ϕs - u[ly.phil[i]] - eeq(cell, el, θs, Tn[i])           # primary: the equilibrium potential
        end
    end
    if ly.c[i] > 0
        if ctx.pin
            Fc[i] = u[ly.c[i]] - ctx.pinvals[ly.c[i]]
        else
            src = flux ? iv / F_CONST : (1 - cell.tplus) * iv / F_CONST
            Fc[i] = bdf_rate(ctx, u, ly.c[i]) + Fc[i] - m.Ved[i] * src
        end
    end
    if ctx.thermal
        if ctx.pin
            RT[i] = m.slave[i] ? zero(TT) : u[ly.Tn[i]] - ctx.pinvals[ly.Tn[i]]
        else
            # FT is the conductive outflow (Σ_b K_ab k (T_b − T_a), as Fl and Fc are outflows): storage + outflow
            # − sources + convection = 0
            RT[i] = heat_capacity3(ctx, i, Tn[i]) * dTdt3(ctx, u, i) + FT[i] - q[i] + ctx.h * m.Aconv[i] * (Tn[i] - ctx.T_ext)
        end
    end
    return nothing
end

function residual!(F, u, ctx::Ctx3D)
    Fr = zeros(eltype(F), ctx.ly.nraw)
    residual3d_raw!(Fr, u, ctx)
    F .= ctx.Craw * Fr
    return F
end

function initial_guess(ctx::Ctx3D)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    u = zeros(ly.n)
    En = eeq(cell, cell.neg, cell.neg.cs0 / cell.neg.csmax)
    Ep = eeq(cell, cell.pos, cell.pos.cs0 / cell.pos.csmax)
    pos_node = falses(m.nn)
    for e in eachindex(m.conn)
        (m.role[e] == R3_POS || r3_aluminium(m.role[e])) && (pos_node[m.conn[e]] .= true)
    end
    for i in 1:m.nn
        m.slave[i] && continue
        if ly.c[i] > 0
            u[ly.c[i]] = log(cell.cl0); u[ly.phil[i]] = -En
        end
        ly.phis[i] > 0 && ly.phis[i] != ly.E && (u[ly.phis[i]] = pos_node[i] ? Ep - En : 0.0)
        m.elec[i] > 0 && (u[ly.th[i]] .= electrode(cell, m.elec[i]).cs0 / electrode(cell, m.elec[i]).csmax)
        ly.Tn[i] > 0 && (u[ly.Tn[i]] = cell.T)
    end
    u[ly.E] = Ep - En
    u[ly.iapp] = ctx.mode == CC_DCH ? -cell.i1c : ctx.mode == CC_CH ? cell.i1c : 0.0
    return u
end

cl_values(ctx::Ctx3D, u) = [exp(u[ctx.ly.c[i]]) for i in 1:ctx.mesh.nn if ctx.ly.c[i] > 0]
surface_theta(c::Ctx3D, u, k::Int) = [u[last(c.ly.th[i])] for i in 1:c.mesh.nn if c.mesh.elec[i] == k]

function diff_values(ctx::Ctx3D, u)
    y = zeros(length(ctx.ly.diff))
    for (p, j) in enumerate(ctx.ly.diff)
        y[p] = ctx.ly.block[j] == 1 ? exp(u[j]) : u[j]
    end
    return y
end

"∫ i_v dV over each electrode, per paired positive area (A/m²): ∫_neg = −i_app, ∫_pos = +i_app at steady charge balance."
function reaction_integrals(c::Ctx3D, u)
    cell, m, ly = c.cell, c.mesh, c.ly
    out = [0.0, 0.0]
    for i in 1:m.nn
        k = m.elec[i]; k == 0 && continue
        el = electrode(cell, k)
        il, _ = iloc(cell, el, u[last(ly.th[i])], exp(u[ly.c[i]]), phis3(u, ly, m, i), u[ly.phil[i]], temp3(c, u, i))
        out[k] += m.Ved[i] * el.av * il
    end
    return out ./ m.Apaired
end

function lithium_total(c::Ctx3D, u)
    cell, m, ly = c.cell, c.mesh, c.ly
    tl = 0.0; ts = 0.0
    for i in 1:m.nn
        ly.c[i] > 0 && (tl += m.Vl[i] * exp(u[ly.c[i]]))
        k = m.elec[i]; k == 0 && continue
        el = electrode(cell, k)
        ts += m.Ved[i] * el.epss * el.csmax * 3 * sum(m.Mr[k] .* u[ly.th[i]])
    end
    return tl, ts
end

"Heat balance of a state (W): the sources Σ q, the convected heat, and the stored-heat rate Σ C dT/dt (BDF)."
function heat_balance3d(ctx::Ctx3D, u)
    ctx.thermal || return (source = 0.0, convected = 0.0, stored = 0.0)
    m = ctx.mesh
    F = zeros(ctx.ly.nraw)
    # the T rows summed: stored + Σ outflow (= 0, antisymmetric pairs) − sources + convected
    conv = 0.0; stor = 0.0
    for i in 1:m.nn
        Ti = temp3(ctx, u, i)
        conv += ctx.h * m.Aconv[i] * (Ti - ctx.T_ext)
        stor += heat_capacity3(ctx, i, Ti) * dTdt3(ctx, u, i)
    end
    residual3d_raw!(F, u, ctx)
    tot = sum(F[ctx.ly.Trow[i]] for i in 1:m.nn if ctx.ly.Trow[i] > 0)      # = stored − sources + convected
    src = stor + conv - tot
    return (source = src, convected = conv, stored = stor)
end

# ------------------------------------------------------------------------------------------------ Jacobian
"Unknowns a node's values depend on (slaves: their masters'), per field."
function node_cols(ly::Layout3D, m::Mesh3D, i::Int)
    nodes = m.slave[i] ? m.smaster[i] : (i,)
    cols = Int[]
    for j in nodes
        ly.c[j] > 0 && push!(cols, ly.c[j], ly.phil[j])
        ly.phis[j] > 0 && push!(cols, ly.phis[j])
        ly.Tn[j] > 0 && push!(cols, ly.Tn[j])
    end
    return cols
end

"Raw rows of a node's balances (a slave's are its own raw rows)."
function node_rows(ly::Layout3D, m::Mesh3D, i::Int)
    return [r for r in (ly.c[i], ly.phil[i], ly.srow[i], ly.Trow[i]) if r > 0]
end

"Structural pattern of the raw residual (nraw × n), element by element (the reference for the tests; build_plan uses
the lean column-wise construction)."
function pattern3d(ctx::Ctx3D)
    m, ly = ctx.mesh, ctx.ly
    I = Int[]; J = Int[]
    add(r, c) = (r > 0 && c > 0) && (push!(I, r); push!(J, c))
    for e in eachindex(m.conn)
        nodes = m.conn[e]
        cols = Int[]; rows = Int[]
        for i in nodes
            append!(cols, node_cols(ly, m, i)); append!(rows, node_rows(ly, m, i))
        end
        unique!(cols); unique!(rows)
        for r in rows, c in cols
            add(r, c)
        end
    end
    for i in 1:m.nn
        m.slave[i] && continue
        cols = node_cols(ly, m, i)
        th = ly.th[i]
        for r in (ly.c[i], ly.phil[i], ly.srow[i], ly.Tn[i]), c in cols
            add(r, c)
        end
        isempty(th) && continue
        s = last(th)
        for c in cols
            add(s, c)
        end
        for r in (ly.c[i], ly.phil[i], ly.srow[i], ly.Tn[i])
            add(r, s)
        end
        for qq in eachindex(th)
            add(th[qq], th[qq]); qq > 1 && add(th[qq], th[qq-1]); qq < length(th) && add(th[qq], th[qq+1])
        end
    end
    add(ly.iapp, ly.iapp); add(ly.iapp, ly.E); add(ly.E, ly.iapp); add(ly.E, ly.E)
    return sparse(I, J, ones(length(I)), ly.nraw, ly.n, (a, b) -> 1.0)
end

"""The Jacobian plan: the raw pattern (nraw × n: the positive terminal nodes' solid rows apart) for the colouring, and
for every raw nonzero the position it adds into in the final Jacobian (n × n: those rows summed into the E row), so
the Jacobian is assembled directly into its final storage (no pattern copy, no product with Craw)."""
struct JacPlan3D
    rawptr::Vector{Int}
    rawrow::Vector{Int32}
    dest::Vector{Int32}                 # > 0: the one destination (weight one); < 0: -k, the list mptr[k]:mptr[k+1]-1
    multi::Tuple{Vector{Int},Vector{Int32},Vector{Float64}}   # (mptr, mpos, mw): the slaves' raw entries
    Jptr::Vector{Int}
    Jrow::Vector{Int}
    colors::Vector{Int}
    ncolors::Int
    cd::Any
    hpos::Vector{Int}                   # positions in J of the held columns' identity entries (segregated phases)
end

function condenser(ctx::Ctx3D)
    ly = ctx.ly
    isp = falses(ly.n); blocks = UnitRange{Int}[]; p = Int[]
    for i in 1:ctx.mesh.nn
        th = ly.th[i]
        isempty(th) && continue
        isp[th] .= true
        push!(blocks, (length(p) + 1):(length(p) + length(th)))
        append!(p, th)
    end
    return Condenser(findall(.!isp), p, blocks)
end

"""The raw pattern column by column without element-pair lists (the full cell has 2 × 10⁸ nonzeros): from the
row-node/column-node adjacency of the elements (columns: slaves replaced by their masters; rows: every node, a slave
with its own raw rows), the rows of every column are the balance rows of the adjacent nodes plus the node's own
particle surface row; particle columns couple along their shell chain and, at the surface, to the node's rows.
Returns the raw CSC structure (Int32 rows); the final structure (raw rows combined by Craw: terminal rows into E,
slave rows into their masters with the weights); the destination of every raw nonzero in it (> 0 a single
destination with weight one; < 0 the index of its list in mptr/mpos/mw); and the raw pattern by rows."""
function plan_structure3d(ctx::Ctx3D)
    m, ly = ctx.mesh, ctx.ly
    nn, n, nraw = m.nn, ly.n, ly.nraw
    ex = [m.slave[i] ? m.smaster[i] : [i] for i in 1:nn]
    I = Int32[]; Jv = Int32[]
    for nodes in m.conn
        cs = unique(reduce(vcat, (ex[i] for i in nodes)))
        for a in nodes, b in cs
            push!(I, a); push!(Jv, b)
        end
        for s in nodes                                         # a slave's own rows depend on its masters' values
            m.slave[s] || continue
            for b in ex[s]
                push!(I, s); push!(Jv, b)
            end
        end
    end
    Nrc = sparse(I, Jv, trues(length(I)), nn, nn)            # rows: row nodes, columns: column nodes
    I = Int32[]; Jv = Int32[]
    ph = ctx.phase
    # the rows a column can reach: all balances (:full); all but the energy rows (:A, T held); the energy rows only (:B)
    rowsof(a) = ph === :full ? (ly.c[a], ly.phil[a], ly.srow[a], ly.Trow[a]) :
                ph === :A ? (ly.c[a], ly.phil[a], ly.srow[a], 0) : (0, 0, 0, ly.Trow[a])
    owner = zeros(Int, n); okind = zeros(Int, n); oq = zeros(Int, n)
    for i in 1:nn
        m.slave[i] && continue
        for col in (ly.c[i], ly.phil[i], ly.phis[i], ly.Tn[i])
            (col > 0 && col != ly.E) && (owner[col] = i; okind[col] = 1)
        end
        for (q, col) in enumerate(ly.th[i])
            owner[col] = i; okind[col] = 2; oq[col] = q
        end
    end
    okind[ly.iapp] = 3; okind[ly.E] = 4
    terms = ly.term_nodes
    C = ctx.Craw; Crv = rowvals(C); Cnz = nonzeros(C)
    single(r) = length(nzrange(C, r)) == 1 && Cnz[first(nzrange(C, r))] == 1.0
    mark = zeros(Int, nraw); buf = Int[]; fbuf = Int[]
    rawptr = ones(Int, n + 1); rawrow = Int32[]; Jptr = ones(Int, n + 1); Jrow = Int[]; dest = Int32[]
    mptr = [1]; mpos = Int32[]; mw = Float64[]
    nzA = rowvals(Nrc)
    add!(r, j) = (r > 0 && mark[r] != j) && (mark[r] = j; push!(buf, r))
    for j in 1:n
        empty!(buf)
        k = okind[j]
        isT = ly.block[j] == 6
        if (ph === :A && isT) || (ph === :B && !isT)
            add!(j, j)                                         # a held unknown: its identity row only
        elseif k == 1 || k == 4
            for b in (k == 1 ? (owner[j],) : terms)
                for p in nzrange(Nrc, b), r in rowsof(nzA[p])
                    add!(r, j)
                end
                th = ly.th[b]
                (isempty(th) || ph === :B) || add!(last(th), j)
            end
            k == 4 && (add!(ly.iapp, j); add!(ly.E, j))
        elseif k == 2
            i = owner[j]; th = ly.th[i]; q = oq[j]
            add!(j, j); q > 1 && add!(th[q-1], j); q < length(th) && add!(th[q+1], j)
            if q == length(th)
                for r in rowsof(i)
                    add!(r, j)
                end
            end
        else
            add!(ly.iapp, j); add!(ly.E, j)
        end
        sort!(buf)
        append!(rawrow, buf); rawptr[j+1] = rawptr[j] + length(buf)
        empty!(fbuf)
        for r in buf, q in nzrange(C, r)
            push!(fbuf, Crv[q])
        end
        sort!(unique!(fbuf))
        append!(Jrow, fbuf); Jptr[j+1] = Jptr[j] + length(fbuf)
        for r in buf
            if single(r)
                push!(dest, Jptr[j] - 1 + searchsortedfirst(fbuf, Crv[first(nzrange(C, r))]))
            else
                push!(dest, -(length(mptr)))
                for q in nzrange(C, r)
                    push!(mpos, Jptr[j] - 1 + searchsortedfirst(fbuf, Crv[q])); push!(mw, Cnz[q])
                end
                push!(mptr, length(mpos) + 1)
            end
        end
    end
    cnt = zeros(Int, nraw + 1)
    for r in rawrow
        cnt[r+1] += 1
    end
    rowptr = cumsum(cnt) .+ 1; nxt = rowptr[1:end-1]; rowcol = Vector{Int32}(undef, length(rawrow))
    for j in 1:n, p in rawptr[j]:rawptr[j+1]-1
        r = rawrow[p]; rowcol[nxt[r]] = j; nxt[r] += 1
    end
    return rawptr, rawrow, Jptr, Jrow, dest, (mptr, mpos, mw), rowptr, rowcol
end

"""Greedy column colouring on the raw structure (the algorithm of color_columns): columns sharing a row differ. Held
columns (the segregated phases) get colour 0: they are never seeded, their identity entry is set directly."""
function color_columns3d(n::Int, rawptr, rawrow, rowptr, rowcol; held = falses(n))
    colors = zeros(Int, n); forbidden = zeros(Int, n + 1)
    for j in 1:n
        held[j] && continue
        for p in rawptr[j]:rawptr[j+1]-1
            i = rawrow[p]
            for q in rowptr[i]:rowptr[i+1]-1
                c = colors[rowcol[q]]
                c > 0 && (forbidden[c] = j)
            end
        end
        c = 1
        while forbidden[c] == j
            c += 1
        end
        colors[j] = c
    end
    return colors, maximum(colors; init = 0)
end

function build_plan(ctx::Ctx3D, u)
    ly = ctx.ly
    rawptr, rawrow, Jptr, Jrow, dest, multi, rowptr, rowcol = plan_structure3d(ctx)
    held = ctx.phase === :A ? (ly.block .== 6) : ctx.phase === :B ? (ly.block .!= 6) : falses(ly.n)
    colors, nc = color_columns3d(ly.n, rawptr, rawrow, rowptr, rowcol; held)
    hpos = Int[]                                               # the identity entries of the held columns
    for j in findall(held)
        rng = Jptr[j]:Jptr[j+1]-1
        k = searchsortedfirst(view(Jrow, rng), j)
        (k <= length(rng) && Jrow[rng[k]] == j) || error("held column $j has no diagonal entry")
        push!(hpos, rng[k])
    end
    return JacPlan3D(rawptr, rawrow, dest, multi, Jptr, Jrow, colors, nc, condenser(ctx), hpos)
end

"Exact Jacobian by compressed forward AD of the raw residual, assembled into the final storage. Also returns F."
function jacobian3d!(F::Vector{Float64}, u::Vector{Float64}, ctx::Ctx3D, plan::JacPlan3D)
    n = length(u); nraw = ctx.ly.nraw
    D = ForwardDiff.Dual{LiTag,Float64,CHUNK}
    ud = Vector{D}(undef, n); Fd = Vector{D}(undef, nraw)
    nzJ = zeros(length(plan.Jrow))
    Fr = zeros(nraw)
    rp, rr, dest = plan.rawptr, plan.rawrow, plan.dest
    mptr, mpos, mw = plan.multi
    for c0 in 1:CHUNK:plan.ncolors
        tfor(1:n) do j
            k = plan.colors[j] - c0 + 1
            ud[j] = D(u[j], ForwardDiff.Partials(ntuple(q -> q == k ? 1.0 : 0.0, CHUNK)))
        end
        residual3d_raw!(Fd, ud, ctx)
        c0 == 1 && (Fr .= ForwardDiff.value.(Fd))
        # every raw nonzero of column j adds into column j of J: columns are independent (threads), and within a
        # column the raw entries add in a fixed order (bit-reproducible)
        tfor(1:n) do j
            k = plan.colors[j] - c0 + 1
            (1 <= k <= CHUNK) || return
            for p in rp[j]:rp[j+1]-1
                v = ForwardDiff.partials(Fd[rr[p]])[k]
                d = dest[p]
                if d > 0
                    nzJ[d] += v
                else
                    for q in mptr[-d]:mptr[-d+1]-1
                        nzJ[mpos[q]] += mw[q] * v
                    end
                end
            end
        end
    end
    if plan.ncolors == 0                                       # nothing seeded: the residual once
        residual3d_raw!(Fr, u, ctx)
    end
    for p in plan.hpos
        nzJ[p] = 1.0
    end
    F .= ctx.Craw * Fr
    return SparseMatrixCSC(n, n, plan.Jptr, plan.Jrow, nzJ)
end

plan_jac(p::JacPlan3D, c::Ctx3D) = (F, u) -> jacobian3d!(F, u, c, p)
plan_factorize(p::JacPlan3D) = J -> CondensedLU(J, p.cd)

# ------------------------------------------------------------------------------------------------ test meshes
"""The flat strip in 3D (N20): the Stage-1 cell as hexahedra, nodes at the Stage-1 positions through the thickness,
`ny` × `nz` columns of size w; the negative foil face (x = 0) grounded, the positive foil face (x = L) at E."""
function strip_mesh3d(m1::Mesh1D; ny = 2, nz = 2, w = 1e-3)
    x = m1.x; nx = length(x)
    id(i, j, k) = ((k - 1) * (ny + 1) + (j - 1)) * nx + i
    X = zeros(3, nx * (ny + 1) * (nz + 1))
    for k in 1:nz+1, j in 1:ny+1, i in 1:nx
        X[:, id(i, j, k)] .= (x[i], (j - 1) * w, (k - 1) * w)
    end
    conn = Vector{Vector{Int}}(); role = Int[]
    rmap = (R3_NEG, R3_SEP, R3_POS)
    for k in 1:nz, j in 1:ny, e in 1:nx-1
        push!(conn, [id(e, j, k), id(e + 1, j, k), id(e, j + 1, k), id(e + 1, j + 1, k),
                     id(e, j, k + 1), id(e + 1, j, k + 1), id(e, j + 1, k + 1), id(e + 1, j + 1, k + 1)])
        push!(role, rmap[m1.reg[e]])
    end
    ground = [id(1, j, k) for j in 1:ny+1, k in 1:nz+1] |> vec
    term = [id(nx, j, k) for j in 1:ny+1, k in 1:nz+1] |> vec
    return X, conn, role, ground, term, ny * nz * w^2
end

# ------------------------------------------------------------------------------------------------ segregated solve
"""The temperature segregated from the electrochemistry, iterated to convergence: the reference's own transient
solver is segregated (report 3.3.1.7.2, Segregated 1: groups Battery Current Distribution, Electrolyte Salt
Concentration, the two particle concentrations and Temperature, Anderson acceleration; data/solver_settings.csv).
(A) the electrochemistry with T held, by the Newton kernel; (B) the temperature with the rest held; repeated until
(B)'s temperature correction, in the Newton kernel's weighted norm, is below the Newton tolerance, so the converged
state solves the monolithic equations. From the second pass on, (A) first tries chord corrections with its last
factor, and solves by Newton only if they stall (keep_factor = true; by default each phase's factor is released when
the phase ends, so the two never coexist: the full cell's electrochemical factor alone is about 21 GB). The
electrochemical factor (three fields) needs a fraction of the monolithic one's memory (the four-field factor of the
full cell exceeded 64 GB)."""
function solve_segregated!(it, u::Vector{Float64}; rtol = it.rtol_newton, max_outer = 20, keep_factor = false, kw...)
    c = it.ctx
    # the modified Newton (MNEWTON) serves the plain time steps; the initialisation, the re-initialisations and the
    # retries (damped, pinned or primary) keep the Newton kernel below
    if c.mn !== nothing && isempty(kw) && !c.pin && c.kin === :secondary
        r = solve_segregated_mn!(it, u; rtol)
        r === nothing || return r
        c.mn.fallbacks += 1                                    # u was restored: the kernel below takes the step
    end
    # the kernel refactorises (and releases) the phases' patterns: the held chord factorisations are void after it
    c.mn === nothing || (c.mn.stale[:A] = true; c.mn.stale[:B] = true)
    ly = c.ly
    Tidx = findall(==(6), ly.block)
    total = 0
    facA = Ref{Any}(nothing)
    w = ones(length(u)); F = zeros(length(u))
    # one plan per phase: the structure is a superset of every mode's, kin's and pin's dependencies (a pinned or
    # primary row depends on fewer unknowns; the mode row's two forms are both in it), and each A plan holds 2 GB
    plan!(ph) = get!(() -> build_plan(c, u), c.plans3d, ph)
    try
        for k in 1:max_outer
            c.phase = :A; c.frozen .= u; PROF_TAG[] = :A
            pA = plan!(:A)
            done = false
            if k > 1 && facA[] !== nothing                     # chord corrections with the last factor of (A)
                residual!(F, u, c)
                prev = Inf
                for _ in 1:6
                    d = facA[] \ (-F)
                    build_weights!(w, u, ly.block, 1e-3)
                    dn = wnorm(d, w)
                    (all(isfinite, d) && dn < 0.5 * prev) || break
                    u .+= d; residual!(F, u, c); prev = dn
                    dn <= rtol && (done = true; break)
                end
            end
            if !done
                rA = newton_affine!(u, it.f!, pA, ly.block; rtol, stats = it.stats, jac = plan_jac(pA, c),
                                    factorize = plan_factorize(pA), fac_out = facA, kw...)
                total += rA.iterations
                rA.converged || return (; rA..., reason = Symbol(:A_, rA.reason), iterations = total)
            end
            keep_factor || (release_factor!(facA[]); facA[] = nothing)
            c.phase = :B; c.frozen .= u; PROF_TAG[] = :B
            pB = plan!(:B)
            Told = u[Tidx]
            facB = Ref{Any}(nothing)
            rB = newton_affine!(u, it.f!, pB, ly.block; rtol, stats = it.stats, jac = plan_jac(pB, c),
                                factorize = plan_factorize(pB), fac_out = facB, kw...)
            keep_factor || release_factor!(facB[])
            total += rB.iterations
            rB.converged || return (; rB..., reason = Symbol(:B_, rB.reason), iterations = total)
            build_weights!(w, u, ly.block, 1e-3)
            dT = isempty(Tidx) ? 0.0 : sqrt(sum(abs2, (u[Tidx] .- Told) ./ w[Tidx]) / length(Tidx))
            if dT <= rtol
                c.phase = :full
                residual!(F, u, c)
                return (converged = true, reason = :converged, iterations = total, err_est = dT, residual = maximum(abs, F))
            end
        end
        return (converged = false, reason = :segregated_max_outer, iterations = total, err_est = NaN, residual = NaN)
    finally
        c.phase = :full
    end
end

# ------------------------------------------------------------------------------------------------ modified Newton
"""State of the modified (simplified, chord) Newton of the segregated solve (MNEWTON; off by default). Each phase's
condensed factorisation (A: electrochemistry with T held; B: temperature with the rest held) is kept across sweeps and
time steps and refreshed by the rule in `solve_segregated_mn!`."""
mutable struct ChordState
    theta_max::Float64          # refresh a phase's Jacobian when its corrections contract worse than this
    gamma_ratio::Float64        # ... or when a0/Δt moved by more than this factor since its factorisation
    max_sweeps::Int             # sweeps before giving the step to the Newton kernel
    polish::Int                 # sweeps after convergence while the corrections still decrease (toward round-off)
    per_step::Vector{Symbol}    # phases refreshed once per time step whatever the rule (the reference: T, c_l)
    aa::Int                     # Anderson acceleration of the sweeps: history depth (0 off; the reference's se1 uses it)
    fac::Dict{Symbol,Any}       # phase -> CondensedLU (held)
    key::Dict{Symbol,Any}       # phase -> (mode, kin, a0/Δt) of its factorisation
    stale::Dict{Symbol,Bool}    # phase -> refresh at the next use
    refreshes::Dict{Symbol,Int}
    sweeps::Int
    fallbacks::Int
end
ChordState(; theta_max = 0.25, gamma_ratio = 2.0, max_sweeps = 40, polish = 2, per_step = Symbol[], aa = 0) =
    ChordState(theta_max, gamma_ratio, max_sweeps, polish, per_step, aa, Dict{Symbol,Any}(), Dict{Symbol,Any}(),
               Dict(:A => true, :B => true), Dict(:A => 0, :B => 0), 0, 0)

"""Frees the held factorisations (before a phase that needs the memory, or at the end of a run)."""
function release_chord!(st::ChordState)
    for (ph, f) in st.fac
        release_factor!(f)
        st.stale[ph] = true
    end
    empty!(st.fac)
    return nothing
end

"""The segregated solve as a modified Newton iteration (block Gauss-Seidel sweeps over the phases A and B, as the
reference's segregated solver; each phase one chord correction per sweep with its held factorisation):

    u ← u − M_A⁻¹ F_A(u);   u ← u − M_B⁻¹ F_B(u)

M_A, M_B are the phases' exact condensed Jacobians at an earlier iterate (this or an earlier step). The fixed point
is F(u) = 0, the monolithic equations, whatever M is; M only sets the contraction. Termination as the Newton kernel:
both phases' weighted corrections ≤ rtol (the same rtol), then up to `polish` sweeps while the corrections still
decrease (toward round-off). Refresh rule (Jacobian and numeric factorisation; the symbolic analysis is kept, the
pattern being fixed): a phase is refreshed (i) at the first use, (ii) when the mode or kinetics changed since its
factorisation, (iii) when a0/Δt (the BDF mass coefficient) moved by more than `gamma_ratio`, (iv) when its correction
contracted worse than `theta_max` against its previous sweep (θ = |d_k|/|d_{k-1}|, Deuflhard's simplified-Newton
contraction): flagged for the next sweep, or at once if θ ≥ 1 (the correction is then not applied). A fresh
factorisation that still does not contract, or `max_sweeps` sweeps, return `nothing` with u restored: the caller
takes the step with the Newton kernel (damped, exact Jacobians)."""
function solve_segregated_mn!(it, u::Vector{Float64}; rtol = it.rtol_newton)
    c = it.ctx; ly = c.ly; st = c.mn
    n = length(u)
    u0 = copy(u)
    w = ones(n); F = zeros(n)
    γ = c.a[1] / c.dt
    plan!(ph) = get!(() -> build_plan(c, u), c.plans3d, ph)
    prev = Dict(:A => Inf, :B => Inf)
    conv = 0; lastn = Inf; nsolve = 0
    for ph in st.per_step
        st.stale[ph] = true
    end
    # Anderson acceleration (Walker & Ni, SIAM J. Numer. Anal. 49, 1715 (2011), type II) of the sweep map G:
    # u ← G(u) − ΔG γ with γ the weighted least-squares fit of the last `aa` differences of f = G(u) − u; the history
    # restarts whenever a factorisation changes (G changes) or the corrections grew; off after convergence (polishing)
    ma = st.aa
    dFh = Vector{Vector{Float64}}(); dGh = Vector{Vector{Float64}}()
    fprev = Float64[]; gprev = Float64[]; uin = ma > 0 ? zeros(n) : Float64[]; lastd = Inf
    try
        for k in 1:st.max_sweeps
            st.sweeps += 1
            dmax = 0.0; refreshed = false
            ma > 0 && copyto!(uin, u)
            for ph in (:A, :B)
                c.phase = ph; c.frozen .= u; PROF_TAG[] = ph
                plan = plan!(ph)
                key = (c.mode, c.kin)
                fresh = false
                local d
                for attempt in 1:2
                    f = get(st.fac, ph, nothing)
                    if f === nothing || st.stale[ph] || st.key[ph][1] != key ||
                       !(1 / st.gamma_ratio <= γ / st.key[ph][2] <= st.gamma_ratio)
                        f === nothing || release_factor!(f)
                        st.fac[ph] = nothing; f = nothing; GC.gc(false)
                        J = @prof :jacobian jacobian3d!(F, u, c, plan)
                        f = @prof :factorize CondensedLU(J, plan.cd)
                        st.fac[ph] = f; st.key[ph] = (key, γ); st.stale[ph] = false
                        st.refreshes[ph] += 1; it.stats.factorizations += 1
                        fresh = true; refreshed = true; prev[ph] = Inf
                    else
                        @prof :residual residual!(F, u, c)
                    end
                    d = @prof :solve condensed_solve(f, -F)
                    it.stats.iterations += 1; nsolve += 1
                    dn = all(isfinite, d) ? (build_weights!(w, u, ly.block, 1e-3); wnorm(d, w)) : Inf
                    θ = dn / prev[ph]
                    if dn <= rtol                                        # below the tolerance: no refresh decisions
                        u .+= d; prev[ph] = dn; dmax = max(dmax, dn)
                        break
                    elseif θ < 1.0
                        θ > st.theta_max && (st.stale[ph] = true)        # contracting, but slowly: refresh next sweep
                        u .+= d; prev[ph] = dn; dmax = max(dmax, dn)
                        break
                    end
                    fresh && (copyto!(u, u0); return nothing)           # a fresh Jacobian that does not contract
                    st.stale[ph] = true                                  # not contracting: refresh now and redo
                end
            end
            if ma > 0 && conv == 0 && dmax > rtol
                fk = u .- uin
                if refreshed || isempty(fprev) || dmax > lastd
                    empty!(dFh); empty!(dGh)
                else
                    push!(dFh, fk .- fprev); push!(dGh, u .- gprev)
                    length(dFh) > ma && (popfirst!(dFh); popfirst!(dGh))
                end
                fprev = fk; gprev = copy(u)
                if !isempty(dFh)
                    build_weights!(w, u, ly.block, 1e-3)
                    γa = @prof :anderson reduce(hcat, [v ./ w for v in dFh]) \ (fk ./ w)
                    if all(isfinite, γa)
                        for (j, v) in enumerate(dGh)
                            u .-= γa[j] .* v
                        end
                    end
                end
            end
            lastd = dmax
            if conv == 0
                dmax <= rtol && (conv = 1; lastn = dmax; dmax <= 1e-15 && break)
            else
                # polishing sweeps: kept while the corrections decrease, at most `polish`
                (dmax < lastn && dmax > 1e-15 && conv <= st.polish) || break
                lastn = dmax; conv += 1
            end
            if conv > 0 && conv > st.polish
                break
            end
        end
        conv > 0 || (copyto!(u, u0); return nothing)
        c.phase = :full
        residual!(F, u, c)
        return (converged = true, reason = :converged, iterations = nsolve, err_est = lastn, residual = maximum(abs, F))
    finally
        c.phase = :full
    end
end
