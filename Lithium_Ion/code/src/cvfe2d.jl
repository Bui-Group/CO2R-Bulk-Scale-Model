# Stage 3: the cross-section of one roll in 2D (guide 14.5), vertex-centred finite volumes (CVFE) on unstructured
# meshes of triangles and quadrilaterals (the reference's own top-layer mesh, or ours).
#
# Discretisation (guide 29.2): the control volume of a node is its share of every adjacent element (∫ φ_i dA, the
# row-sum lumping of the linear/bilinear element); every flux between two nodes of an element is the element's
# stiffness coupling K_ab = ∫ ∇φ_a·∇φ_b dA times the element's coefficient (κ and D at the element-mean c_l), so each
# element adds antisymmetric pair fluxes and lithium and charge are conserved to the row residuals. Storage, reaction
# and particles sit at the nodes, exactly as in the 1D CVFE (which this reproduces on a flat strip: the N20 anchor).
# Foils are 2D conductors. The Cu foil nodes inside the negative tab footprints are grounded (φ_s = 0); the Al foil
# nodes inside the positive tab footprints share one potential E_cell, and their solid-current rows are summed into
# the terminal row (the 2D analogue of the 1D foil node). Quantities are per unit height (m); the current unknown
# i_app is the mean current density on the paired positive area, so that the mode rows are those of Stage 1.

const REG_NEG = 1
const REG_SEP = 2
const REG_POS = 3
const REG_CU = 4
const REG_AL = 5

struct Mesh2D
    xy::Matrix{Float64}             # 2 × nn, m
    conn::Vector{Vector{Int}}       # element nodes, counter-clockwise (3 or 4)
    reg::Vector{Int}
    core::BitVector                 # element in a roll core (separator material)
    active_el::BitVector            # false: element left out (CORE=inert, or the reduced model's core)
    K::Vector{Matrix{Float64}}      # stiffness of every element for the electrolyte and electrode-solid fields
    Ks::Vector{Matrix{Float64}}     # stiffness for the foils (always isotropic)
    w::Vector{Vector{Float64}}      # ∫ φ_a dA per element node
    nn::Int
    elec::Vector{Int}               # node electrode: 0, 1 negative, 2 positive
    has_l::BitVector                # node carries the electrolyte
    has_s::BitVector                # node carries an electronic potential
    ground::BitVector               # Cu terminal node: φ_s = 0
    term::BitVector                 # Al terminal node: φ_s = E_cell
    Vl::Vector{Float64}             # Σ ε_l ∫φ (electrolyte storage weight, m² per m of height)
    Ved::Vector{Float64}            # Σ ∫φ over electrode elements
    X::NTuple{2,Vector{Float64}}
    Mr::NTuple{2,Vector{Float64}}
    Ar::NTuple{2,Vector{Float64}}
    hr::NTuple{2,Vector{Float64}}
    Lp::Float64                     # paired positive-coating length per unit height (m): current = i_app * Lp
    ecolors::Vector{Vector{Int}}    # element colours (no shared node within a colour): the threaded assembly
    spec::NamedTuple
end

const GP2 = ((-1 / sqrt(3), -1 / sqrt(3)), (1 / sqrt(3), -1 / sqrt(3)), (1 / sqrt(3), 1 / sqrt(3)), (-1 / sqrt(3), 1 / sqrt(3)))

"Stiffness ∫ (∇φ_a)ᵀ D (∇φ_b) dA and node weights ∫ φ_a dA of a linear triangle or a bilinear quadrilateral; D is a 2×2 tensor."
function element_matrices(xy::Matrix{Float64}, nodes::Vector{Int}, D::AbstractMatrix)
    k = length(nodes)
    P = xy[:, nodes]
    K = zeros(k, k); w = zeros(k)
    if k == 3
        x1, y1 = P[:, 1]; x2, y2 = P[:, 2]; x3, y3 = P[:, 3]
        A2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        G = [y2 - y3 x3 - x2; y3 - y1 x1 - x3; y1 - y2 x2 - x1] ./ A2          # rows: ∇φ_a
        A = abs(A2) / 2
        K .= A .* (G * D * G')
        w .= A / 3
    else
        for (ξ, η) in GP2
            N = ((1 - ξ) * (1 - η), (1 + ξ) * (1 - η), (1 + ξ) * (1 + η), (1 - ξ) * (1 + η)) ./ 4
            dξ = (-(1 - η), (1 - η), (1 + η), -(1 + η)) ./ 4
            dη = (-(1 - ξ), -(1 + ξ), (1 + ξ), (1 - ξ)) ./ 4
            J = [sum(P[1, a] * dξ[a] for a in 1:4) sum(P[1, a] * dη[a] for a in 1:4);
                 sum(P[2, a] * dξ[a] for a in 1:4) sum(P[2, a] * dη[a] for a in 1:4)]
            dJ = det(J)
            dJ > 0 || error("element with non-positive Jacobian (nodes not counter-clockwise or degenerate)")
            Ji = inv(J)
            G = hcat([dξ[a] * Ji[1, 1] + dη[a] * Ji[2, 1] for a in 1:4], [dξ[a] * Ji[1, 2] + dη[a] * Ji[2, 2] for a in 1:4])
            K .+= dJ .* (G * D * G')
            w .+= dJ .* collect(N)
        end
    end
    K .= (K .+ K') ./ 2                                     # exactly symmetric: antisymmetric pair fluxes
    return K, w
end

"""Build the 2D mesh structure. `normal(e)` (optional) gives the through-thickness direction of element e: with
`inplane = :reduced` the electrolyte and electrode-solid transport of the layers acts only along it (independent
through-thickness columns coupled by the foils: the Stage-4 reduction) and the cores are left out."""
function build_mesh2d(cell::Cell1D, xy::Matrix{Float64}, conn::Vector{Vector{Int}}, reg::Vector{Int}, core::BitVector,
                      tabs::Vector{Tuple{Int,NTuple{4,Float64}}}; Nr_neg = 40, Nr_pos = 40, Lp::Float64,
                      inplane::Symbol = :full, normal = nothing, core_mode::Symbol = :separator, spec = (;),
                      ground_nodes = Int[], term_nodes = Int[])
    ne = length(conn); nn = size(xy, 2)
    active = trues(ne)
    for e in 1:ne
        core[e] && (inplane === :reduced || core_mode === :inert) && (active[e] = false)
    end
    I2 = Matrix(1.0I, 2, 2)
    K = Vector{Matrix{Float64}}(undef, ne); Ks = Vector{Matrix{Float64}}(undef, ne); w = Vector{Vector{Float64}}(undef, ne)
    for e in 1:ne
        Ki, wi = element_matrices(xy, conn[e], I2)
        Ks[e] = Ki; w[e] = wi
        if inplane === :reduced && reg[e] in (REG_NEG, REG_SEP, REG_POS)
            n = normal(e)
            K[e], _ = element_matrices(xy, conn[e], n * n')
        else
            K[e] = Ki
        end
    end
    elec = zeros(Int, nn); has_l = falses(nn); has_s = falses(nn)
    Vl = zeros(nn); Ved = zeros(nn)
    eps_r = Dict(REG_NEG => cell.neg.epsl, REG_SEP => cell.epsl_sep, REG_POS => cell.pos.epsl)
    for e in 1:ne
        active[e] || continue
        r = reg[e]
        for (a, i) in enumerate(conn[e])
            if r in (REG_NEG, REG_SEP, REG_POS)
                has_l[i] = true
                Vl[i] += eps_r[r] * w[e][a]
            end
            if r in (REG_NEG, REG_POS, REG_CU, REG_AL)
                has_s[i] = true
            end
            if r in (REG_NEG, REG_POS)
                k = r == REG_NEG ? 1 : 2
                (elec[i] == 0 || elec[i] == k) || error("node $i touches both electrodes")
                elec[i] = k
                Ved[i] += w[e][a]
            end
        end
    end
    # terminals: foil nodes inside a tab footprint (box in x, y)
    ground = falses(nn); term = falses(nn)
    tol = 1e-9
    for e in 1:ne
        reg[e] in (REG_CU, REG_AL) || continue
        for i in conn[e]
            x, y = xy[1, i], xy[2, i]
            for (tr, (x0, x1, y0, y1)) in tabs
                tr == reg[e] || continue
                if x0 - tol <= x <= x1 + tol && y0 - tol <= y <= y1 + tol
                    tr == REG_CU ? (ground[i] = true) : (term[i] = true)
                end
            end
        end
    end
    ground[ground_nodes] .= true; term[term_nodes] .= true          # explicit terminals (the flat strip)
    any(ground) && any(term) || error("no terminal nodes found")
    Xn, Xp = particle_nodes(Nr_neg), particle_nodes(Nr_pos)
    Mn, An, hn = particle_fv(Xn); Mp, Ap, hp = particle_fv(Xp)
    return Mesh2D(xy, conn, reg, core, active, K, Ks, w, nn, elec, has_l, has_s, ground, term, Vl, Ved,
                  (Xn, Xp), (Mn, Mp), (An, Ap), (hn, hp), Lp, element_colors(conn, nn),
                  (; spec..., Nr_neg, Nr_pos, inplane, core_mode, ne, nn))
end

struct Layout2D
    c::Vector{Int}
    phil::Vector{Int}
    phis::Vector{Int}               # the unknown holding φ_s (E for the Al terminal nodes); 0 none or grounded
    th::Vector{UnitRange{Int}}
    iapp::Int
    E::Int
    T::Int                          # 0: isothermal
    n::Int
    diff::Vector{Int}
    block::Vector{Int}
    term_nodes::Vector{Int}         # Al terminal nodes: their solid rows are raw rows summed into the terminal row
    srow::Vector{Int}               # raw row of each node's solid balance (0 none)
    nraw::Int
end

function build_layout2d(m::Mesh2D)
    nn = m.nn
    c = zeros(Int, nn); phil = zeros(Int, nn); phis = zeros(Int, nn); th = [1:0 for _ in 1:nn]
    k = 0; block = Int[]
    for i in 1:nn
        if m.has_l[i]
            c[i] = (k += 1); push!(block, 1)
            phil[i] = (k += 1); push!(block, 2)
        end
        if m.has_s[i] && !m.ground[i] && !m.term[i]
            phis[i] = (k += 1); push!(block, 3)
        end
        if m.elec[i] > 0
            nr = length(m.X[m.elec[i]])
            th[i] = (k + 1):(k + nr); k += nr; append!(block, fill(4, nr))
        end
    end
    iapp = (k += 1); push!(block, 5)
    E = (k += 1); push!(block, 3)
    n = k
    term_nodes = findall(m.term)
    srow = zeros(Int, nn)
    nraw = n
    for i in 1:nn
        if phis[i] > 0
            srow[i] = phis[i]
        end
    end
    for (j, i) in enumerate(term_nodes)
        phis[i] = E
        srow[i] = j == 1 ? E : (nraw += 1)
    end
    diff = Int[]
    for i in 1:nn
        c[i] > 0 && push!(diff, c[i]); append!(diff, th[i])
    end
    return Layout2D(c, phil, phis, th, iapp, E, 0, n, diff, block, term_nodes, srow, nraw)
end

mutable struct Ctx2D
    model::Symbol
    cell::Cell1D
    mesh::Mesh2D
    ly::Layout2D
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
    Craw::SparseMatrixCSC{Float64,Int}   # combination of the raw rows into the residual (terminal rows summed)
    sigma_cu::Float64
    sigma_al::Float64
end

function make_ctx2d(cell::Cell1D, mesh::Mesh2D; pt::ParamTable = load_param_table())
    ly = build_layout2d(mesh)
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
    I = collect(1:ly.n); J = collect(1:ly.n)
    for r in ly.n+1:ly.nraw
        push!(I, ly.E); push!(J, r)
    end
    Craw = sparse(I, J, ones(length(I)), ly.n, ly.nraw)
    return Ctx2D(:cvfe2d, cell, mesh, ly, CC_DCH, :secondary, false, zeros(ly.n), 1.0, (1.0, -1.0, 0.0),
                 zeros(nd), zeros(nd), spos, scoef, sexp, nothing, Craw,
                 pval(pt, "mat6/def:electricconductivity"), pval(pt, "mat5/def:electricconductivity"))
end

temperature(ctx::Ctx2D, u) = ctx.cell.T
E_index(ctx::Ctx2D) = ctx.ly.E
cell_voltage(ctx::Ctx2D, u) = u[ctx.ly.E]
phis2(u, ly::Layout2D, m::Mesh2D, i::Int) = m.ground[i] ? zero(eltype(u)) : u[ly.phis[i]]

"The raw residual (length nraw): every row of the model with the Al terminal nodes' solid rows kept apart. Elements are
assembled colour by colour and nodes independently, so the result does not depend on the number of threads."
function residual2d_raw!(F::AbstractVector, u::AbstractVector, ctx::Ctx2D)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    T = eltype(u)
    fill!(F, zero(eltype(F)))
    nn = m.nn
    Fc = zeros(T, nn); Fl = zeros(T, nn); Fs = zeros(T, nn)
    c = Vector{T}(undef, nn)
    tfor(1:nn) do i
        c[i] = ly.c[i] > 0 ? exp(u[ly.c[i]]) : zero(T)
    end
    Tc = cell.T
    kD = 2 * R_CONST * Tc / F_CONST * (1 + cell.fcl) * (1 - cell.tplus)
    flux = cell.sw[:SALT_FORM] === :flux
    for col in m.ecolors
        tfor(col) do e
            elem2d!(Fc, Fl, Fs, u, c, ctx, e, kD, flux)
        end
    end
    tfor(1:nn) do i
        node2d!(F, Fc, Fl, Fs, u, c, ctx, i, Tc, flux)
    end
    iapp = u[ly.iapp]
    F[ly.E] -= iapp * m.Lp                                       # the terminal current, once
    F[ly.iapp] = mode_residual(cell, ctx.mode, u[ly.E], iapp)
    return F
end

function elem2d!(Fc, Fl, Fs, u, c, ctx::Ctx2D, e::Int, kD, flux::Bool)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    T = eltype(Fl)
    m.active_el[e] || return nothing
    r = m.reg[e]; nodes = m.conn[e]; k = length(nodes)
    if r in (REG_NEG, REG_SEP, REG_POS)
        f = r == REG_NEG ? cell.neg.fl : r == REG_POS ? cell.pos.fl : cell.f_sep
        cbar = zero(T)
        for i in nodes
            cbar += c[i]
        end
        cbar /= k
        κ = f * cell.kscale * kappa_l(cell.tb, cbar)
        Dl = f * cell.Dl
        K = m.K[e]
        for a in 1:k
            il = zero(T); N = zero(T)
            ja = nodes[a]
            for b in 1:k
                b == a && continue
                jb = nodes[b]
                # pair form: the row sums of K vanish, so Σ_b K_ab u_b = Σ_b K_ab (u_b - u_a); the differences avoid
                # the cancellation of large terms (the foils' 10⁷ S/m) and make the pair fluxes antisymmetric
                il += K[a, b] * (κ * (u[ly.phil[jb]] - u[ly.phil[ja]]) - κ * kD * (u[ly.c[jb]] - u[ly.c[ja]]))
                N += K[a, b] * Dl * (c[jb] - c[ja])
            end
            Fl[ja] += il
            Fc[ja] += flux ? N + cell.tplus * il / F_CONST : N
        end
    end
    if r in (REG_NEG, REG_POS, REG_CU, REG_AL)
        σ = r == REG_NEG ? cell.neg.sigma : r == REG_POS ? cell.pos.sigma : r == REG_CU ? ctx.sigma_cu : ctx.sigma_al
        K = r in (REG_CU, REG_AL) ? m.Ks[e] : m.K[e]
        for a in 1:k
            s = zero(T)
            φa = phis2(u, ly, m, nodes[a])
            for b in 1:k
                b == a && continue
                s += K[a, b] * σ * (phis2(u, ly, m, nodes[b]) - φa)
            end
            Fs[nodes[a]] += s
        end
    end
    return nothing
end

function node2d!(F, Fc, Fl, Fs, u, c, ctx::Ctx2D, i::Int, Tc, flux::Bool)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    T = eltype(Fl)
    kel = m.elec[i]
    iv = zero(T)
    if kel > 0
        el = electrode(cell, kel)
        th = ly.th[i]
        θs = u[last(th)]
        ϕs = phis2(u, ly, m, i)
        if ctx.kin === :secondary
            il_loc, _ = iloc(cell, el, θs, c[i], ϕs, u[ly.phil[i]], Tc)
            iv = el.av * il_loc
        else
            il_loc = zero(T)
        end
        A, hr = m.Ar[kel], m.hr[kel]
        Nr = length(th)
        if ctx.pin
            for j in th
                F[j] = u[j] - ctx.pinvals[j]
            end
        else
            for j in th
                F[j] = bdf_rate(ctx, u, j)
            end
            g = el.Ds / el.rp^2
            for q in 1:Nr-1
                fl = -g * A[q] * (u[th[q+1]] - u[th[q]]) / hr[q]
                F[th[q]] += fl; F[th[q+1]] -= fl
            end
            F[th[Nr]] += il_loc / (F_CONST * el.rp * el.csmax)
        end
        if ctx.kin === :secondary
            F[ly.phil[i]] = Fl[i] - m.Ved[i] * iv
            ly.srow[i] > 0 && (F[ly.srow[i]] = Fs[i] + m.Ved[i] * iv)
        else
            F[ly.phil[i]] = ϕs - u[ly.phil[i]] - eeq(cell, el, θs, Tc)
            ly.srow[i] > 0 && (F[ly.srow[i]] = Fs[i] + Fl[i])
        end
    else
        ly.phil[i] > 0 && (F[ly.phil[i]] = Fl[i])
        ly.srow[i] > 0 && (F[ly.srow[i]] = Fs[i])
    end
    if ly.c[i] > 0
        if ctx.pin
            F[ly.c[i]] = u[ly.c[i]] - ctx.pinvals[ly.c[i]]
        else
            src = flux ? iv / F_CONST : (1 - cell.tplus) * iv / F_CONST
            F[ly.c[i]] = bdf_rate(ctx, u, ly.c[i]) + Fc[i] - m.Ved[i] * src
        end
    end
    return nothing
end

function residual!(F, u, ctx::Ctx2D)
    Fr = zeros(eltype(F), ctx.ly.nraw)
    residual2d_raw!(Fr, u, ctx)
    copyto!(F, 1, Fr, 1, ctx.ly.n)
    for r in ctx.ly.n+1:ctx.ly.nraw
        F[ctx.ly.E] += Fr[r]
    end
    return F
end

function initial_guess(ctx::Ctx2D)
    cell, m, ly = ctx.cell, ctx.mesh, ctx.ly
    u = zeros(ly.n)
    En = eeq(cell, cell.neg, cell.neg.cs0 / cell.neg.csmax)
    Ep = eeq(cell, cell.pos, cell.pos.cs0 / cell.pos.csmax)
    # which foil a solid node belongs to: positive electrode and Al nodes at Ep - En, the rest at 0
    pos_node = falses(m.nn)
    for e in eachindex(m.conn)
        m.reg[e] in (REG_POS, REG_AL) && (pos_node[m.conn[e]] .= true)
    end
    for i in 1:m.nn
        if ly.c[i] > 0
            u[ly.c[i]] = log(cell.cl0); u[ly.phil[i]] = -En
        end
        ly.phis[i] > 0 && ly.phis[i] != ly.E && (u[ly.phis[i]] = pos_node[i] ? Ep - En : 0.0)
        if m.elec[i] > 0
            el = electrode(cell, m.elec[i])
            u[ly.th[i]] .= el.cs0 / el.csmax
        end
    end
    u[ly.E] = Ep - En
    u[ly.iapp] = ctx.mode == CC_DCH ? -cell.i1c : ctx.mode == CC_CH ? cell.i1c : 0.0
    return u
end

cl_values(ctx::Ctx2D, u) = [exp(u[ctx.ly.c[i]]) for i in 1:ctx.mesh.nn if ctx.ly.c[i] > 0]
surface_theta(c::Ctx2D, u, k::Int) = [u[last(c.ly.th[i])] for i in 1:c.mesh.nn if c.mesh.elec[i] == k]

function diff_values(ctx::Ctx2D, u)
    y = zeros(length(ctx.ly.diff))
    for (p, j) in enumerate(ctx.ly.diff)
        y[p] = ctx.ly.block[j] == 1 ? exp(u[j]) : u[j]
    end
    return y
end

"∫ i_v dA over each electrode, per unit paired area (A/m²): ∫_neg = -i_app, ∫_pos = +i_app."
function reaction_integrals(c::Ctx2D, u)
    cell, m, ly = c.cell, c.mesh, c.ly
    out = [0.0, 0.0]
    for i in 1:m.nn
        k = m.elec[i]; k == 0 && continue
        el = electrode(cell, k)
        il, _ = iloc(cell, el, u[last(ly.th[i])], exp(u[ly.c[i]]), phis2(u, ly, m, i), u[ly.phil[i]], cell.T)
        out[k] += m.Ved[i] * el.av * il
    end
    return out ./ m.Lp
end

function lithium_total(c::Ctx2D, u)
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

# ------------------------------------------------------------------------------------------------ Jacobian
"Structural pattern of the raw residual (nraw × n): element blocks, node-local reaction and particle couplings, globals."
function pattern2d(ctx::Ctx2D)
    m, ly = ctx.mesh, ctx.ly
    I = Int[]; J = Int[]
    add(r, c) = (r > 0 && c > 0) && (push!(I, r); push!(J, c))
    for e in eachindex(m.conn)
        m.active_el[e] || continue
        nodes = m.conn[e]
        cols = Int[]
        for i in nodes
            ly.c[i] > 0 && push!(cols, ly.c[i], ly.phil[i])
            ly.phis[i] > 0 && push!(cols, ly.phis[i])
        end
        for i in nodes, col in cols
            add(ly.c[i], col); add(ly.phil[i], col); add(ly.srow[i], col)
        end
    end
    for i in 1:m.nn
        add(ly.c[i], ly.c[i]); add(ly.phil[i], ly.phil[i]); add(ly.srow[i], ly.phis[i])
        add(ly.phil[i], ly.phis[i]); add(ly.srow[i], ly.phil[i]); add(ly.srow[i], ly.c[i])
        th = ly.th[i]
        isempty(th) && continue
        s = last(th)
        for col in (ly.c[i], ly.phil[i], ly.phis[i])
            add(s, col)
        end
        for row in (ly.c[i], ly.phil[i], ly.srow[i])
            add(row, s)
        end
        for q in eachindex(th)
            add(th[q], th[q]); q > 1 && add(th[q], th[q-1]); q < length(th) && add(th[q], th[q+1])
        end
    end
    add(ly.iapp, ly.iapp); add(ly.iapp, ly.E); add(ly.E, ly.iapp); add(ly.E, ly.E)
    return sparse(I, J, ones(length(I)), ly.nraw, ly.n, (a, b) -> 1.0)
end

struct JacPlan2D
    S::SparseMatrixCSC{Float64,Int}         # raw pattern
    colors::Vector{Int}
    ncolors::Int
    cd::Any                                 # condensation data (particle blocks)
end

function build_plan(ctx::Ctx2D, u)
    S = pattern2d(ctx)
    colors, nc = color_columns(S)
    return JacPlan2D(S, colors, nc, condenser(ctx))
end

"Exact Jacobian of the raw residual by compressed forward AD, then combined: J = Craw * J_raw. Also returns F."
function jacobian2d!(F::Vector{Float64}, u::Vector{Float64}, ctx::Ctx2D, plan::JacPlan2D)
    n = length(u); nraw = ctx.ly.nraw
    D = ForwardDiff.Dual{LiTag,Float64,CHUNK}
    ud = Vector{D}(undef, n); Fd = Vector{D}(undef, nraw)
    Jr = copy(plan.S)
    rv = rowvals(Jr); nz = nonzeros(Jr)
    Fr = zeros(nraw)
    for c0 in 1:CHUNK:plan.ncolors
        tfor(1:n) do j
            k = plan.colors[j] - c0 + 1
            ud[j] = D(u[j], ForwardDiff.Partials(ntuple(q -> q == k ? 1.0 : 0.0, CHUNK)))
        end
        residual2d_raw!(Fd, ud, ctx)
        c0 == 1 && (Fr .= ForwardDiff.value.(Fd))
        tfor(1:n) do j
            k = plan.colors[j] - c0 + 1
            (1 <= k <= CHUNK) || return
            for p in nzrange(Jr, j)
                nz[p] = ForwardDiff.partials(Fd[rv[p]])[k]
            end
        end
    end
    F .= ctx.Craw * Fr
    return ctx.Craw * Jr
end

plan_jac(p::JacPlan2D, c::Ctx2D) = (F, u) -> jacobian2d!(F, u, c, p)
plan_factorize(p::JacPlan2D) = J -> CondensedLU(J, p.cd)

# ------------------------------------------------------------------------------------------------ condensation
"""Particle condensation (guide N10): the particle unknowns of every electrode node form a block that couples to the
rest only through the node's own surface reaction. Eliminating the blocks leaves the field unknowns (c_l, φ_l, φ_s,
E, i_app): S = A_ff - A_fp A_pp⁻¹ A_pf, solved with UMFPACK; the particle corrections follow block by block."""
struct Condenser
    f::Vector{Int}
    p::Vector{Int}
    blocks::Vector{UnitRange{Int}}          # in p-local numbering
end

function condenser(ctx::Ctx2D)
    ly = ctx.ly
    isp = falses(ly.n)
    blocks = UnitRange{Int}[]
    p = Int[]
    for i in 1:ctx.mesh.nn
        th = ly.th[i]
        isempty(th) && continue
        isp[th] .= true
        push!(blocks, (length(p) + 1):(length(p) + length(th)))
        append!(p, th)
    end
    return Condenser(findall(.!isp), p, blocks)
end

struct CondensedLU
    J::SparseMatrixCSC{Float64,Int}         # kept for iterative refinement
    cd::Condenser
    Bfac::Vector{Any}                       # LU of every particle block
    X::SparseMatrixCSC{Float64,Int}         # A_pp⁻¹ A_pf
    Afp::SparseMatrixCSC{Float64,Int}
    Sfac::Any
end

"""The particle blocks' factors, X = A_pp⁻¹ A_pf, A_fp and the Schur complement S = A_ff - A_fp X (not factorised)."""
function condense(J::SparseMatrixCSC{Float64,Int}, cd::Condenser)
    f, p = cd.f, cd.p
    App = J[p, p]; Apf = J[p, f]; Afp = J[f, p]; Aff = J[f, f]
    Bfac = Vector{Any}(undef, length(cd.blocks))
    XI = Int[]; XJ = Int[]; XV = Float64[]
    Apf_t = sparse(Apf')                                     # rows of A_pf as columns
    rvt = rowvals(Apf_t)
    for (b, r) in enumerate(cd.blocks)
        Ab = Matrix(App[r, r])
        Bfac[b] = lu(Ab)
        cols = Int[]
        for row in r, q in nzrange(Apf_t, row)
            push!(cols, rvt[q])
        end
        unique!(cols)
        isempty(cols) && continue
        R = Matrix(Apf[r, cols])
        Xb = Bfac[b] \ R
        for (jj, col) in enumerate(cols), (ii, row) in enumerate(r)
            push!(XI, row); push!(XJ, col); push!(XV, Xb[ii, jj])
        end
    end
    X = sparse(XI, XJ, XV, length(p), length(f))
    return Bfac, X, Afp, Aff - Afp * X
end

"""The same as `condense`, without copying J: the particle blocks are tridiagonal (finite volumes in r), so each is
factorised as a tridiagonal matrix; the particle rows are gathered in one pass over the columns (no transpose of J), and
S = A_ff − A_fp X is formed in place on A_ff (A_fp X couples each node's own fields only, which A_ff already holds).
Memory: J, A_ff and the small particle arrays."""
function condense_fast(J::SparseMatrixCSC{Float64,Int}, cd::Condenser)
    n = size(J, 1)
    f, p = cd.f, cd.p
    floc = zeros(Int, n); floc[f] = 1:length(f)
    ploc = zeros(Int, n); ploc[p] = 1:length(p)
    rv, nz = rowvals(J), nonzeros(J)
    # the particle rows of J in CSR form (columns ascending within a row)
    cnt = zeros(Int, length(p) + 1)
    for col in 1:n, q in nzrange(J, col)
        k = ploc[rv[q]]; k > 0 && (cnt[k+1] += 1)
    end
    ptr = cumsum(cnt) .+ 1
    pcol = Vector{Int}(undef, ptr[end] - 1); pval = Vector{Float64}(undef, ptr[end] - 1); nxt = ptr[1:end-1]
    for col in 1:n, q in nzrange(J, col)
        k = ploc[rv[q]]
        k > 0 || continue
        pcol[nxt[k]] = col; pval[nxt[k]] = nz[q]; nxt[k] += 1
    end
    nb = length(cd.blocks)
    Bfac = Vector{Any}(undef, nb)
    Xb = Vector{Tuple{Vector{Int},Vector{Int},Vector{Float64}}}(undef, nb)
    Fb = Vector{Tuple{Vector{Int},Vector{Int},Vector{Float64}}}(undef, nb)
    # every block on its own (threads), the entries concatenated in block order (bit-reproducible)
    tfor(1:nb) do b
        r = cd.blocks[b]
        g = p[r]                                             # global indices of the block (contiguous)
        g1, g2 = first(g), last(g); m = length(g)
        dl = zeros(m - 1); d = zeros(m); du = zeros(m - 1)
        ext = Dict{Int,Vector{Float64}}()                    # external column -> the block's A_pf column
        for (k, row) in enumerate(g), q in ptr[ploc[row]]:ptr[ploc[row]+1]-1
            col = pcol[q]; v = pval[q]
            if g1 <= col <= g2
                kk = col - g1 + 1
                kk == k ? (d[k] = v) : kk == k + 1 ? (du[k] = v) : kk == k - 1 ? (dl[kk] = v) :
                    error("particle block not tridiagonal")
            else
                floc[col] > 0 || error("particle block couples to another particle block")
                get!(() -> zeros(m), ext, col)[k] = v
            end
        end
        Bfac[b] = lu(Tridiagonal(dl, d, du))
        xi = Int[]; xj = Int[]; xv = Float64[]
        for col in sort!(collect(keys(ext)))
            xb = Bfac[b] \ ext[col]
            for k in 1:m
                push!(xi, ploc[g[k]]); push!(xj, floc[col]); push!(xv, xb[k])
            end
        end
        Xb[b] = (xi, xj, xv)
        fi = Int[]; fj = Int[]; fv = Float64[]
        for (k, col) in enumerate(g), q in nzrange(J, col)
            row = rv[q]
            (g1 <= row <= g2) && continue
            push!(fi, floc[row]); push!(fj, ploc[col]); push!(fv, nz[q])
        end
        Fb[b] = (fi, fj, fv)
    end
    catv(vs, T) = (out = Vector{T}(undef, sum(length, vs; init = 0)); k = 0;
                   for v in vs; copyto!(out, k + 1, v, 1, length(v)); k += length(v); end; out)
    XI = catv([x[1] for x in Xb], Int); XJ = catv([x[2] for x in Xb], Int); XV = catv([x[3] for x in Xb], Float64)
    FI = catv([x[1] for x in Fb], Int); FJ = catv([x[2] for x in Fb], Int); FV = catv([x[3] for x in Fb], Float64)
    Xb = nothing; Fb = nothing
    X = sparse(XI, XJ, XV, length(p), length(f))
    Afp = sparse(FI, FJ, FV, length(f), length(p))
    S = J[f, f]
    AX = Afp * X
    rS, vS = rowvals(S), nonzeros(S)
    for col in 1:size(AX, 2), q in nzrange(AX, col)
        row = rowvals(AX)[q]
        rng = nzrange(S, col)
        k = searchsortedfirst(view(rS, rng), row)
        (k <= length(rng) && rS[rng[k]] == row) || error("A_fp X reaches outside A_ff's pattern at ($row, $col)")
        vS[rng[k]] -= nonzeros(AX)[q]
    end
    return Bfac, X, Afp, S
end

"""The factorisation of the condensed system S (the field unknowns): UMFPACK (`lu`) by default. The Stage-3 solver
benchmark decided MKL Pardiso for the large runs (guide §29.2.6): a driver on a machine with MKL ([workstation]) sets this
hook to a Pardiso factorisation, so the module itself does not depend on MKL."""
const SCHUR_FACTORIZE = Ref{Any}(lu)
"Frees a factorisation's memory now (Pardiso: its L and U, the analysis kept); the default lets the GC do it."
const SCHUR_RELEASE = Ref{Any}(F -> nothing)
release_factor!(c) = (c isa CondensedLU && SCHUR_RELEASE[](c.Sfac); nothing)

function CondensedLU(J::SparseMatrixCSC{Float64,Int}, cd::Condenser)
    Bfac, X, Afp, S = @prof :condense condense_fast(J, cd)
    return CondensedLU(J, cd, Bfac, X, Afp, @prof(:schur_factor, SCHUR_FACTORIZE[](S)))
end

"Block Gauss-Seidel preconditioner (P2): potentials first with Pp, then ln c_l with Pc on the updated residual."
struct BlockGS{A,B}
    ip::Vector{Int}
    ic::Vector{Int}
    Pp::A
    Pc::B
    Acp::SparseMatrixCSC{Float64,Int}
    N::Int
end
function LinearAlgebra.ldiv!(y::AbstractVector, P::BlockGS, x::AbstractVector)
    xp = x[P.ip]; yp = similar(xp); ldiv!(yp, P.Pp, xp)
    rc = x[P.ic] .- P.Acp * yp
    yc = similar(rc); ldiv!(yc, P.Pc, rc)
    y[P.ip] = yp; y[P.ic] = yc
    return y
end
LinearAlgebra.ldiv!(P::BlockGS, x::AbstractVector) = (y = similar(x); ldiv!(y, P, x); x .= y)

"""Solve J x = b: condensed solve plus two steps of iterative refinement on the full system (the foil rows carry
conductances of 10⁷ S/m next to electrolyte rows of 10⁻²: one solve alone leaves a relative residual of 10⁻⁸, which
stalls the Newton kernel's monotonicity test at the round-off floor)."""
function Base.:\(c::CondensedLU, b::AbstractVector)
    x = condensed_solve(c, b)
    nb = norm(b)
    for _ in 1:2                                             # refine only while the residual is above round-off level
        r = @prof :refine_matvec b .- c.J * x
        norm(r) <= 1e-13 * nb && break
        x .+= condensed_solve(c, r)
    end
    return x
end

function condensed_solve(c::CondensedLU, b::AbstractVector)
    cd = c.cd
    bp = b[cd.p]; bf = b[cd.f]
    y = similar(bp)
    tfor(1:length(cd.blocks)) do k                           # independent blocks (threads; bit-identical)
        r = cd.blocks[k]
        y[r] = c.Bfac[k] \ bp[r]
    end
    xf = @prof :schur_solve c.Sfac \ (bf .- c.Afp * y)
    xp = y .- c.X * xf
    x = similar(b, Float64)
    x[cd.f] = xf; x[cd.p] = xp
    return x
end

# ------------------------------------------------------------------------------------------------ meshes
const ROLE_REGION = Dict("neg" => REG_NEG, "pos" => REG_POS, "sep" => REG_SEP, "roll_core_sep" => REG_SEP,
                         "neg_cc_foil" => REG_CU, "pos_cc_foil" => REG_AL)

"The reference's top-layer mesh of roll 1 (data/xsec/, scripts/stage3_export_xsec.py)."
function load_xsec(; file = datapath("xsec"))
    _, nrows = read_csv_dicts(joinpath(file, "roll1_nodes.csv"))
    xy = zeros(2, length(nrows))
    for r in nrows
        k = parse(Int, r["node"]); xy[1, k] = parse(Float64, r["x"]); xy[2, k] = parse(Float64, r["y"])
    end
    _, crows = read_csv_dicts(joinpath(file, "roll1_cells.csv"))
    conn = Vector{Vector{Int}}(); reg = Int[]; core = Bool[]
    for r in crows
        ids = [parse(Int, r[k]) for k in ("n1", "n2", "n3", "n4")]
        push!(conn, ids[4] == 0 ? ids[1:3] : ids)
        push!(reg, ROLE_REGION[r["role"]]); push!(core, r["role"] == "roll_core_sep")
    end
    _, trows = read_csv_dicts(joinpath(file, "roll1_tabs.csv"))
    tabs = [(r["role"] == "pos_tab" ? REG_AL : REG_CU,
             (parse(Float64, r["xmin"]), parse(Float64, r["xmax"]), parse(Float64, r["ymin"]), parse(Float64, r["ymax"])))
            for r in trows]
    return xy, conn, reg, BitVector(core), tabs
end

"""Through-thickness direction of an element of the reference's roll 1, from the work-plane construction (guide
28.9): radial in the half-annuli, along y in the straight parts. Global x = 87.5 mm - x_wp, y = 13.25 mm - y_wp."""
function xsec_normal(pt::ParamTable, xy, conn)
    g(id) = pval(pt, "P." * id)
    Th, W, yp, Lu = g("Th_roll"), g("W_roll"), g("y_postion"), g("L_unit")
    X0, Y0 = 0.0875, 0.01325                                # data/geometry.csv: work-plane origin
    cL = (Th / 2 - W / 2, yp); cR = (W / 2 - Th / 2, yp + Lu / 2)
    function n(e)
        c = vec(sum(xy[:, conn[e]], dims = 2)) ./ length(conn[e])
        xw, yw = X0 - c[1], Y0 - c[2]
        if xw < cL[1]
            v = [xw - cL[1], yw - cL[2]]
        elseif xw > cR[1]
            v = [xw - cR[1], yw - cR[2]]
        else
            v = [0.0, 1.0]
        end
        v ./= sqrt(sum(abs2, v))
        return [-v[1], -v[2]]                               # back to global axes (both flipped)
    end
    return n
end

"Paired positive-coating length per unit height of one roll: A_pos / (2 H_jr) (A_pos from the decoded intop3 volume)."
paired_length(cell::Cell1D, pt::ParamTable) = cell.A_pos / (2 * pval(pt, "P.H_jr"))

"""Flat strip for the N20 anchor: the Stage-1 cell (negative | separator | positive) as quadrilaterals, nodes at the
Stage-1 positions through the thickness and `ncol` columns of width w along the sheet; the negative foil face (x = 0)
grounded, the positive foil face at E. Reproduces the 1D model per unit area to round-off."""
function strip_mesh(cell::Cell1D, m1::Mesh1D; ncol = 3, w = 1e-3)
    x = m1.x; ny = length(x)
    nn = ny * (ncol + 1)
    xy = zeros(2, nn)
    id(i, j) = (j - 1) * ny + i                             # i through the thickness, j along the sheet
    for j in 1:ncol+1, i in 1:ny
        xy[1, id(i, j)] = x[i]; xy[2, id(i, j)] = (j - 1) * w
    end
    conn = Vector{Vector{Int}}(); reg = Int[]
    for j in 1:ncol, e in 1:ny-1
        push!(conn, [id(e, j), id(e + 1, j), id(e + 1, j + 1), id(e, j + 1)])     # counter-clockwise
        push!(reg, m1.reg[e])
    end
    # the foils are the strip's faces (as in Stage 1): grounded at x = 0, at E at x = L
    ground = [id(1, j) for j in 1:ncol+1]; term = [id(ny, j) for j in 1:ncol+1]
    return xy, conn, reg, falses(length(conn)), ground, term, ncol * w
end


"Uniform refinement: every quadrilateral into four (edge midpoints and centre), every triangle into four."
function refine_mesh2d(xy::Matrix{Float64}, conn::Vector{Vector{Int}}, reg::Vector{Int}, core::BitVector)
    pts = [xy[:, i] for i in 1:size(xy, 2)]
    mid = Dict{Tuple{Int,Int},Int}()
    function midpoint(a, b)
        key = a < b ? (a, b) : (b, a)
        get!(mid, key) do
            push!(pts, (pts[a] .+ pts[b]) ./ 2); length(pts)
        end
    end
    conn2 = Vector{Vector{Int}}(); reg2 = Int[]; core2 = Bool[]
    for (e, nodes) in enumerate(conn)
        if length(nodes) == 4
            a, b, c, d = nodes
            ab, bc, cd, da = midpoint(a, b), midpoint(b, c), midpoint(c, d), midpoint(d, a)
            push!(pts, (pts[a] .+ pts[b] .+ pts[c] .+ pts[d]) ./ 4); o = length(pts)
            append!(conn2, [[a, ab, o, da], [ab, b, bc, o], [o, bc, c, cd], [da, o, cd, d]])
            n4 = 4
        else
            a, b, c = nodes
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            append!(conn2, [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
            n4 = 4
        end
        append!(reg2, fill(reg[e], n4)); append!(core2, fill(core[e], n4))
    end
    return reduce(hcat, pts), conn2, reg2, BitVector(core2)
end
