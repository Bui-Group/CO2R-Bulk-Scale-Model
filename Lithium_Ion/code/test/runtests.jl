# Tests run before every commit (CLAUDE.md, guide 16.2):
#   julia --project=. test/runtests.jl
using LiIon3D, Test, ForwardDiff, SparseArrays, LinearAlgebra
const L3 = LiIon3D

pt = load_param_table()

@testset "parameter readers" begin
    @test pval(pt, "P.L_neg") == 108e-6
    @test pval(pt, "P.brugg") == 3.3
    @test L3.qcell_numbers(pt) == (21190.0, 0.89)
    @test pval(pt, "report:sep_bruggeman_exponent") == 1.5
    @test L3.aval(pt, "R1.cl0") == 2000.0
    @test sum(values(L3.provenance_count(pt))) == length(pt.rows)
    @test !haskey(L3.provenance_count(pt), "primary source NOT yet opened")
end

@testset "interpolants" begin
    tb = load_tables(pt)
    for t in (tb.kappa, tb.Eeq_neg, tb.Eeq_pos, tb.dEdT_pos)
        @test maximum(abs.(t.(t.x) .- t.y)) < 1e-14
    end
    # shape-preserving end slope of the positive OCP (SciPy PchipInterpolator gives -5.51 at y = 0.175)
    @test isapprox(tb.Eeq_pos.m[1], -5.51; atol = 1e-12)
    # C1 linear extrapolation (COMSOL "Linear") below the table
    @test tb.Eeq_pos(0.17) ≈ tb.Eeq_pos.y[1] + tb.Eeq_pos.m[1] * (0.17 - 0.175)
    @test ForwardDiff.derivative(tb.Eeq_pos, 0.17) ≈ tb.Eeq_pos.m[1]
    # constant extrapolation of kappa and dE/dT (COMSOL default)
    @test tb.kappa(3.5) == tb.kappa.y[end] && ForwardDiff.derivative(tb.kappa, 3.5) == 0.0
    # cubic spline: C2 at the interior nodes
    t = tb.Eeq_neg
    d2(x) = ForwardDiff.derivative(z -> ForwardDiff.derivative(t, z), x)
    @test all(abs(d2(x - 1e-9) - d2(x + 1e-9)) < 1e-4 * max(1, abs(d2(x))) for x in t.x[2:end-1])
    # AD vs central differences
    for tt in (tb.Eeq_neg, tb.Eeq_pos, tb.dEdT_pos), x in range(tt.x[1] + 1e-3, tt.x[end] - 1e-3; length = 37)
        @test isapprox(ForwardDiff.derivative(tt, x), (tt(x + 1e-7) - tt(x - 1e-7)) / 2e-7; rtol = 1e-5, atol = 1e-9)
    end
end

@testset "kinetics" begin
    cell = build_cell(pt)
    for el in (cell.neg, cell.pos)
        # i0 = i0,ref at (c_s,ref, c_l,ref): k was built from it (guide 4.4)
        i0ref = Dict(:neg => pval(pt, "P.i0_neg_ref"), :pos => pval(pt, "P.i0_pos_ref"))[el.name]
        θ = el.cs0 / el.csmax
        η = 1e-3; f = F_CONST / (R_CONST * cell.T)
        E = L3.eeq(cell, el, θ)
        il, _ = L3.iloc(cell, el, θ, cell.cl_ref, E + η, 0.0)
        @test isapprox(il, i0ref * (exp(el.aa * f * η) - exp(-el.ac * f * η)); rtol = 1e-9)
        # continuity at the window edges (first-order extrapolation)
        for xe in (el.xwin, 1 - el.xwin)
            a, _ = L3.iloc(cell, el, xe * (1 - 1e-12), 1000.0, 3.9, 0.0)
            b, _ = L3.iloc(cell, el, xe * (1 + 1e-12), 1000.0, 3.9, 0.0)
            @test isapprox(a, b; rtol = 1e-6, atol = 1e-9)
        end
    end
end

function perturbed(ctx, s)
    u = L3.initial_guess(ctx)
    return [u[j] + 1e-3 * sin(s * j) * max(abs(u[j]), 1e-2) for j in eachindex(u)]
end

@testset "exact Jacobians (AD = central differences)" begin
    cell = build_cell(pt)
    m = build_mesh(cell; Nneg = 3, Nsep = 2, Npos = 3, qneg = 1.5, qpos = 1.5, Nr_neg = 4, Nr_pos = 4)
    for model in (:fv, :fe), (kin, pin) in ((:secondary, false), (:secondary, true), (:primary, true)), mode in (L3.CC_DCH, L3.CV_CH)
        ctx = make_ctx(model, cell, m; fe = model === :fe ? fe_ops(m) : nothing)
        ctx.mode = mode; ctx.kin = kin; ctx.pin = pin
        u = perturbed(ctx, 0.7)
        ctx.pinvals .= u .* 0.999
        ctx.dt = 2.0; ctx.a = (1.5, -2.0, 0.5); ctx.Sn .= L3.storage(ctx, u) .* 0.99; ctx.Snm1 .= L3.storage(ctx, u) .* 0.98
        f! = (F, x) -> L3.residual!(F, x, ctx)
        plan = L3.jac_plan(f!, [perturbed(ctx, 1.3), perturbed(ctx, 2.1)], length(u))
        worst, _ = L3.check_jacobian(f!, u, plan)
        @test worst < 1e-5
    end
end

@testset "OCV residual and conservation" begin
    cell = build_cell(pt)
    m = build_mesh(cell; Nneg = 4, Nsep = 2, Npos = 4, Nr_neg = 5, Nr_pos = 5)
    for model in (:fv, :fe)
        ctx = make_ctx(model, cell, m; fe = model === :fe ? fe_ops(m) : nothing)
        ctx.mode = L3.OC_DCH
        u = L3.initial_guess(ctx); ctx.Sn .= L3.storage(ctx, u); ctx.dt = 1.0; ctx.a = (1.0, -1.0, 0.0)
        F = zeros(length(u)); L3.residual!(F, u, ctx)
        @test maximum(abs, F) <= (model === :fv ? 0.0 : 1e-20)     # FV exact; FE to the round-off of its quadrature
    end
    # a short discharge: lithium and charge balances (FV exact up to the Newton tolerance)
    ctx = make_ctx(:fv, cell, m)
    it = Integrator(ctx; rtol_newton = 1e-12)
    spec = RunSpec("test", :replay, 1e-4, [30.0], collect(0.0:10.0:30.0), Float64[], 1.0, 60.0, mktempdir())
    recs, _ = run_cycle!(it, spec; verbose = false)
    @test maximum(abs(r.Li_rel) for r in recs) < 1e-11
    @test maximum(abs(r.q_neg) for r in recs if r.tag != "primary") < 1e-9
    @test maximum(abs(r.q_pos) for r in recs if r.tag != "primary") < 1e-9
end

@testset "lumped thermal (Stage 2)" begin
    cell = build_cell(pt; THERMAL = true)
    th = cell.th
    @test th.mixing === :approx                                         # A27, the user's decision of 14 October 2026
    @test 900 < L3.heat_capacity(th, 293.15) < 1100                     # J/K, the whole cell
    @test th.hA ≈ pval(pt, "ht/hf1:h") * 0.051824 rtol = 1e-4           # A_ext from the decoded mesh
    # AD Jacobian with the temperature unknown (a dense row, filled outside the colouring)
    m = build_mesh(cell; Nneg = 3, Nsep = 2, Npos = 3, qneg = 1.5, qpos = 1.5, Nr_neg = 4, Nr_pos = 4)
    for sw in ((;), (ETHERM_SIGN = :documented,), (MIX_POS = :off,), (DUDT_NEG = :sw2003,))
        c2 = build_cell(pt; THERMAL = true, sw...)
        ctx = make_ctx(:fv, c2, m)
        u = perturbed(ctx, 0.7)
        ctx.dt = 2.0; ctx.a = (1.5, -2.0, 0.5); ctx.Sn .= L3.storage(ctx, u) .* 0.99; ctx.Snm1 .= L3.storage(ctx, u) .* 0.98
        f! = (F, x) -> L3.residual!(F, x, ctx)
        plan = L3.jac_plan(f!, [perturbed(ctx, 1.3), perturbed(ctx, 2.1)], length(u); dense = 20)
        @test plan.dense_rows == [ctx.ly.T]
        # h = 1e-5: the energy row carries terms of 1e5 W/K s, so smaller differences drown in round-off
        worst, _ = L3.check_jacobian(f!, u, plan; h = 1e-5)
        @test worst < 1e-5
    end
    # energy closure and the balances on a short thermal discharge
    m = build_mesh(cell; Nneg = 4, Nsep = 2, Npos = 4, Nr_neg = 5, Nr_pos = 5)
    ctx = make_ctx(:fv, cell, m)
    it = Integrator(ctx; rtol_newton = 1e-12)
    spec = RunSpec("test", :replay, 1e-4, [30.0], collect(0.0:10.0:30.0), Float64[], 1.0, 60.0, mktempdir())
    recs, _ = run_cycle!(it, spec; verbose = false)
    body = [r for r in recs if r.tag in ("init", "step", "pre")]
    @test maximum(abs(r.closure_rel) for r in body) < 1e-9
    @test maximum(abs(r.Li_rel) for r in recs) < 1e-11
    @test body[end].T > body[1].T                                        # discharge heats the cell
end

@testset "reduced 3D (Stage 4)" begin
    # the external-temperature hook: Text = the thermal unknown gives the Stage-2 rows (energy row aside)
    c2 = build_cell(pt; THERMAL = true)
    m = build_mesh(c2; Nneg = 3, Nsep = 2, Npos = 3, qneg = 1.5, qpos = 1.5, Nr_neg = 4, Nr_pos = 4)
    ctx2 = make_ctx(:fv, c2, m)
    u2 = perturbed(ctx2, 0.7); u2[ctx2.ly.T] = 301.3
    ctx2.dt = 2.0; ctx2.a = (1.5, -2.0, 0.5); ctx2.Sn .= L3.storage(ctx2, u2) .* 0.99; ctx2.Snm1 .= L3.storage(ctx2, u2) .* 0.98
    F2 = zeros(length(u2)); L3.residual!(F2, u2, ctx2)
    c1 = build_cell(pt)
    ctx1 = make_ctx(:fv, c1, m)
    u1 = u2[1:ctx1.ly.n]
    ctx1.dt = 2.0; ctx1.a = ctx2.a; ctx1.Sn .= ctx2.Sn[1:end-1]; ctx1.Snm1 .= ctx2.Snm1[1:end-1]
    F1 = zeros(length(u1)); L3.residual_fv!(F1, u1, ctx1; Text = 301.3)
    @test F1 == F2[1:ctx1.ly.n]
    # per-node heat sums to the Stage-2 heat components, every option
    for sw in ((MIXING_HEAT = :approx,), (MIXING_HEAT = :none,), (ETHERM_SIGN = :documented, MIXING_HEAT = :approx),
               (MIX_POS = :off, MIXING_HEAT = :approx))
        th = L3.build_thermal(pt; sw...)
        cc = build_cell(pt; THERMAL = true, sw...)
        ctx = make_ctx(:fv, cc, m)
        hc = L3.heat_components(ctx, u2)
        qn = zeros(m.nn); L3.node_heat!(qn, u1, ctx1, 301.3, th)
        tot = hc.joule_l + hc.joule_s + hc.irr + hc.rev + hc.mix_neg + hc.mix_pos
        @test isapprox(sum(qn), tot; rtol = 1e-12)
    end
    # the unrolled sheet: the paired local cells cover the paired positive area of the half cell, every piece
    # joined in spiral order, B cells only where the next winding exists
    G = L3.build_sheet_geo(pt; ds = 0.03, ntab = 3)
    seq = L3.spiral_order(G)
    @test length(unique(seq)) == length(seq)
    zf = L3.z_faces_roll(G, 2, 1.0)
    cells, idx, fa, fb, fG, zall = L3.build_sheet_network(G, pt, zf; ntabz = 2)
    cols = L3.build_columns(G, pt, zf, idx)
    Apair = sum(c.area for c in cols)
    cell = build_cell(pt)
    @test isapprox(Apair, cell.A_pos / 2; rtol = 1e-8)      # the decoded intop3 volume carries 7-digit domain volumes
    @test count(c -> c.kind == :B && c.piece in (:UR, :annR) && c.unit < 2, cols) == 0
    @test all(c -> 1 <= c.unit <= 8, cols)
    # graded along-grid: the tab edges are breakpoints and the cells grow away from them
    x = L3.graded_line(0.0, 0.075, [0.04, 0.058, 0.062], 0.01, [0.04, 0.058], 0.001, 1.3)
    @test any(abs.(x .- 0.04) .< 1e-14) && any(abs.(x .- 0.058) .< 1e-14) && maximum(diff(x)) <= 0.01 + 1e-12
    @test minimum(diff(x)) < 0.0015
end

@testset "2D cross-section engine (Stage 3)" begin
    cell = build_cell(pt)
    m1 = build_mesh(cell; Nneg = 4, Nsep = 2, Npos = 4, Nr_neg = 5, Nr_pos = 5)
    xy, conn, reg, core, ground, term, Lp = L3.strip_mesh(cell, m1; ncol = 2, w = 1e-3)
    m = L3.build_mesh2d(cell, xy, conn, reg, core, Tuple{Int,NTuple{4,Float64}}[]; Nr_neg = 5, Nr_pos = 5, Lp,
                        ground_nodes = ground, term_nodes = term)
    ctx = L3.make_ctx2d(cell, m; pt)
    u0 = L3.initial_guess(ctx)
    u = [u0[j] + 1e-3 * sin(0.7j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
    ctx.dt = 2.0; ctx.a = (1.5, -2.0, 0.5); ctx.Sn .= L3.storage(ctx, u) .* 0.99; ctx.Snm1 .= L3.storage(ctx, u) .* 0.98
    plan = L3.build_plan(ctx, u)
    F = zeros(ctx.ly.n)
    J = L3.jacobian2d!(F, u, ctx, plan)
    # AD (coloured, structural pattern, raw rows combined) against central differences
    worst = 0.0
    for j in 1:ctx.ly.n
        δ = 1e-7 * max(1, abs(u[j])); up = copy(u); up[j] += δ; um = copy(u); um[j] -= δ
        Fp = zeros(ctx.ly.n); Fm = zeros(ctx.ly.n); L3.residual!(Fp, up, ctx); L3.residual!(Fm, um, ctx)
        fd = (Fp .- Fm) ./ (2δ); col = Vector(J[:, j])
        worst = max(worst, maximum(abs, col .- fd) / max(maximum(abs, fd), maximum(abs, col), 1e-30))
    end
    @test worst < 1e-5
    # the two condensations agree, and the condensed solve solves the full system
    a = L3.condense(J, plan.cd); b = L3.condense_fast(J, plan.cd)
    @test maximum(abs, a[4] .- b[4]) <= 1e-12 * maximum(abs, a[4])
    x = L3.CondensedLU(J, plan.cd) \ F
    @test norm(J * x .- F) <= 1e-10 * norm(F)
    # threads change nothing (run with julia -t 4)
    L3.TFOR_MIN[] = 1
    res = Dict{Bool,Any}()
    for th in (false, true)
        L3.THREAD3D[] = th
        Fth = zeros(ctx.ly.n); Jth = L3.jacobian2d!(Fth, u, ctx, plan)
        res[th] = (Fth, nonzeros(Jth))
    end
    L3.THREAD3D[] = true; L3.TFOR_MIN[] = 256
    @test res[true] == res[false]
end

@testset "structured cross-section mesh (Stage 3)" begin
    xy2, conn2, reg2, core2, _ = L3.structured_xsec(pt; Nneg = 3, Nsep = 1, Npos = 3, hs = 10e-3, ncore = 4, msub = 2)
    ar(xy, conn, e) = (P = xy[:, conn[e]]; n = size(P, 2); sum(P[1, k] * P[2, mod1(k + 1, n)] - P[1, mod1(k + 1, n)] * P[2, k] for k in 1:n) / 2)
    Ar = material_areas(build_roll(pt); nseg = (8, 6))
    @test isapprox(sum(ar(xy2, conn2, e) for e in eachindex(conn2) if reg2[e] == L3.REG_POS), Ar[:pos]; rtol = 1e-10)   # chords split: same polygon
    xy, conn, reg, core, tabs = L3.structured_xsec(pt; Nneg = 3, Nsep = 1, Npos = 3, hs = 10e-3, ncore = 4)
    area(e) = (P = xy[:, conn[e]]; n = size(P, 2); sum(P[1, k] * P[2, mod1(k + 1, n)] - P[1, mod1(k + 1, n)] * P[2, k] for k in 1:n) / 2)
    @test all(area(e) > 0 for e in eachindex(conn))
    A = material_areas(build_roll(pt); nseg = (8, 6))
    for (r, m) in ((L3.REG_NEG, :neg), (L3.REG_POS, :pos), (L3.REG_CU, :Cu), (L3.REG_AL, :Al))
        @test isapprox(sum(area(e) for e in eachindex(conn) if reg[e] == r), A[m]; rtol = 1e-10)
    end
    @test isapprox(sum(area(e) for e in eachindex(conn) if reg[e] == L3.REG_SEP && !core[e]), A[:sep]; rtol = 1e-10)
    @test isapprox(sum(area(e) for e in eachindex(conn) if core[e]), A[:core]; rtol = 1e-10)
    # every tab footprint holds foil nodes of its own foil
    cell = build_cell(pt)
    m = L3.build_mesh2d(cell, xy, conn, reg, core, tabs; Nr_neg = 5, Nr_pos = 5, Lp = L3.paired_length(cell, pt))
    @test count(m.ground) > 0 && count(m.term) > 0
end

@testset "3D elements (Stage 5)" begin
    # distorted elements of every type in COMSOL's local order
    Xh = Float64[0 1 0 1 0 1 0 1; 0 0 1 1 0 0 1 1; 0 0 0 0 1 1 1 1] .* [1.0, 0.7, 0.5] .+ 0.05 .* sin.(reshape(1:24, 3, 8))
    Xp = Float64[0 1 0 0 1 0; 0 0 1 0 0 1; 0 0 0 1 1 1] .* [1.0, 0.8, 0.6] .+ 0.04 .* cos.(reshape(1:18, 3, 6))
    Xy = Float64[0 1 0 1 0.5; 0 0 1 1 0.5; 0 0 0 0 0.8] .+ 0.03 .* sin.(reshape(2:16, 3, 5))
    Xt = Float64[0 1 0 0.2; 0 0 1 0.3; 0 0 0 0.9]
    tv(a, b, c, d) = abs(det(hcat(b .- a, c .- a, d .- a))) / 6
    vol = Dict(4 => tv(Xt[:, 1], Xt[:, 2], Xt[:, 3], Xt[:, 4]))
    # planar faces (affine images of the reference elements): the weights sum to the volume
    Aff = [1.0 0.2 0.1; -0.1 0.9 0.3; 0.05 -0.2 1.1]
    for (Xr, V) in ((Float64[0 1 0 1 0 1 0 1; 0 0 1 1 0 0 1 1; 0 0 0 0 1 1 1 1], 1.0),
                    (Float64[0 1 0 0 1 0; 0 0 1 0 0 1; 0 0 0 1 1 1], 0.5),
                    (Float64[0 1 0 1 0.5; 0 0 1 1 0.5; 0 0 0 0 1], 1 / 3))
        _, w = L3.element_matrices3d(Aff * Xr, collect(1:size(Xr, 2)))
        @test sum(w) ≈ V * det(Aff) rtol = 1e-12
    end
    g = [0.3, -1.1, 0.7]
    for X in (Xh, Xp, Xy, Xt)
        k = size(X, 2)
        K, w = L3.element_matrices3d(X, collect(1:k))
        @test maximum(abs, sum(K, dims = 2)) <= 1e-12 * maximum(abs, K)       # constants carry no flux
        @test K == K'
        u = vec(g' * X)
        haskey(vol, k) && @test sum(w) ≈ vol[k] rtol = 1e-12
        @test u' * K * u ≈ sum(w) * sum(abs2, g) rtol = 1e-10                 # linear fields: ∫|∇u|² dV exactly
    end
end

"Two stacked Al blocks meeting on a non-matching interface (lower 2×2, upper 3×3 hexahedra): the slaves of the pair."
function two_blocks()
    X = zeros(3, 0); id = Dict{NTuple{3,Int},Int}(); conn = Vector{Vector{Int}}()
    node!(p) = (X = hcat(X, collect(p)); size(X, 2))
    lower = Dict((i, j, k) => node!((i / 2 * 1e-3, j / 2 * 1e-3, k * 0.5e-3)) for i in 0:2, j in 0:2, k in 0:2)
    upper = Dict((i, j, k) => node!((i / 3 * 1e-3, j / 3 * 1e-3, 1e-3 + k * 0.5e-3)) for i in 0:3, j in 0:3, k in 0:2)
    hexes(D, n) = [[D[(i, j, k)], D[(i + 1, j, k)], D[(i, j + 1, k)], D[(i + 1, j + 1, k)],
                    D[(i, j, k + 1)], D[(i + 1, j, k + 1)], D[(i, j + 1, k + 1)], D[(i + 1, j + 1, k + 1)]]
                   for i in 0:n-1 for j in 0:n-1 for k in 0:1]
    conn = vcat(hexes(lower, 2), hexes(upper, 3))
    role = fill(L3.R3_PCON, length(conn))
    slaves = Tuple{Int,Vector{Int},Vector{Float64}}[]
    for i in 0:3, j in 0:3
        s = upper[(i, j, 0)]; x, y = i / 3, j / 3
        a, b = min(floor(Int, x * 2), 1), min(floor(Int, y * 2), 1)
        ξ, η = 2x - a, 2y - b
        ms = [lower[(a, b, 2)], lower[(a + 1, b, 2)], lower[(a, b + 1, 2)], lower[(a + 1, b + 1, 2)]]
        ws = [(1 - ξ) * (1 - η), ξ * (1 - η), (1 - ξ) * η, ξ * η]
        keep = ws .> 1e-14
        push!(slaves, (s, ms[keep], ws[keep] ./ sum(ws[keep])))
    end
    ground = [lower[(i, j, 0)] for i in 0:2 for j in 0:2]; term = [upper[(i, j, 2)] for i in 0:3 for j in 0:3]
    conv = [[upper[(0, j, k)], upper[(0, j + 1, k)], upper[(0, j, k + 1)], upper[(0, j + 1, k + 1)]] for j in 0:2 for k in 0:1]
    return X, conn, role, ground, term, conv, slaves
end

function fd_check(ctx, u; cols = 1:ctx.ly.n)
    plan = L3.build_plan(ctx, u)
    F = zeros(ctx.ly.n)
    J = L3.jacobian3d!(F, u, ctx, plan)
    worst = 0.0
    for j in cols
        δ = 1e-7 * max(1, abs(u[j])); up = copy(u); up[j] += δ; um = copy(u); um[j] -= δ
        Fp = zeros(ctx.ly.n); Fm = zeros(ctx.ly.n); L3.residual!(Fp, up, ctx); L3.residual!(Fm, um, ctx)
        fd = (Fp .- Fm) ./ (2δ); col = Vector(J[:, j])
        worst = max(worst, maximum(abs, col .- fd) / max(maximum(abs, fd), maximum(abs, col), 1e-30))
    end
    return worst, J, F, plan
end

@testset "3D engine (Stage 5)" begin
    # the pair: two non-matching blocks, potential and temperature, AD = central differences; conservation
    cell = build_cell(pt; MIXING_HEAT = :none)                    # monolithic thermal 3D: mixing heat off
    X, conn, role, ground, term, conv, slaves = two_blocks()
    m = L3.build_mesh3d(cell, pt, X, conn, role; ground_nodes = ground, term_nodes = term, conv_faces = conv, slaves,
                        Apaired = 1e-6, Nr_neg = 3, Nr_pos = 3)
    ctx = L3.make_ctx3d(cell, m; pt)
    u0 = L3.initial_guess(ctx)
    u = [u0[j] + 1e-3 * sin(0.7j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
    ctx.dt = 2.0; ctx.a = (1.5, -2.0, 0.5); ctx.Sn .= L3.storage(ctx, u) .* 0.999; ctx.Snm1 .= L3.storage(ctx, u) .* 0.998
    worst, J, F, plan = fd_check(ctx, u)
    @test worst < 1e-5
    # the lean column-wise structure equals the element-by-element pattern
    S = L3.pattern3d(ctx)
    @test all(sort(rowvals(S)[nzrange(S, j)]) == plan.rawrow[plan.rawptr[j]:plan.rawptr[j+1]-1] for j in 1:ctx.ly.n)
    x = L3.CondensedLU(J, plan.cd) \ F
    @test norm(J * x .- F) <= 1e-9 * norm(F)
    # a uniform temperature at T_ext and a uniform potential: no flux anywhere (the pair passes constants)
    v = copy(u0); v[[ctx.ly.Tn[i] for i in 1:m.nn if ctx.ly.Tn[i] > 0]] .= ctx.T_ext
    v[[ctx.ly.phis[i] for i in 1:m.nn if ctx.ly.phis[i] > 0]] .= 0.0
    ctx.Sn .= L3.storage(ctx, v); ctx.Snm1 .= ctx.Sn; ctx.a = (1.0, -1.0, 0.0)
    Fv = zeros(ctx.ly.nraw); L3.residual3d_raw!(Fv, v, ctx)
    @test maximum(abs, Fv[[ctx.ly.Tn[i] for i in 1:m.nn if ctx.ly.Tn[i] > 0]]) <= 1e-12
    @test maximum(abs, Fv[[ctx.ly.srow[i] for i in 1:m.nn if ctx.ly.srow[i] > 0 && ctx.ly.srow[i] != ctx.ly.E]]) <= 1e-12
    # a linear potential through both blocks: the slaves carry it exactly, so the rows of the masters on the pair
    # balance to O(h²) of the non-matching faces and every other interior row exactly
    w = copy(v)
    for i in 1:m.nn
        ctx.ly.phis[i] > 0 && ctx.ly.phis[i] != ctx.ly.E && (w[ctx.ly.phis[i]] = 0.1 * X[3, i] / 2e-3)
    end
    w[ctx.ly.E] = 0.1
    Fw = zeros(ctx.ly.nraw); L3.residual3d_raw!(Fw, w, ctx)
    inner = [i for i in 1:m.nn if ctx.ly.srow[i] > 0 && ctx.ly.srow[i] <= ctx.ly.n && ctx.ly.srow[i] != ctx.ly.E &&
             !(abs(X[3, i] - 1e-3) < 1e-12)]
    scale = maximum(abs, Fw[[ctx.ly.srow[i] for i in 1:m.nn if ctx.ly.srow[i] > 0]])
    @test maximum(abs, Fw[[ctx.ly.srow[i] for i in inner]]) <= 1e-10 * scale

    # the electrochemical strip with the temperature field: AD = central differences
    m1 = build_mesh(cell; Nneg = 3, Nsep = 2, Npos = 3, Nr_neg = 3, Nr_pos = 3)
    X, conn, role, ground, term, A = L3.strip_mesh3d(m1; ny = 1, nz = 1)
    m3 = L3.build_mesh3d(cell, pt, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = 3, Nr_pos = 3,
                         conv_faces = [[conn[e][1], conn[e][2], conn[e][5], conn[e][6]] for e in eachindex(conn)])
    c3 = L3.make_ctx3d(cell, m3; pt)
    u0 = L3.initial_guess(c3)
    u = [u0[j] + 1e-3 * sin(0.7j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
    c3.dt = 2.0; c3.a = (1.5, -2.0, 0.5); c3.Sn .= L3.storage(c3, u) .* 0.999; c3.Snm1 .= L3.storage(c3, u) .* 0.998
    w3, _, _, plan3 = fd_check(c3, u)
    @test w3 < 1e-5
    S = L3.pattern3d(c3)
    @test all(sort(rowvals(S)[nzrange(S, j)]) == plan3.rawrow[plan3.rawptr[j]:plan3.rawptr[j+1]-1] for j in 1:c3.ly.n)
end

@testset "3D flat strip: Stage 1 and Stage 2 limits (N20)" begin
    m1 = build_mesh(build_cell(pt); Nneg = 4, Nsep = 2, Npos = 4, qneg = 1.25, qpos = 1.25, Nr_neg = 5, Nr_pos = 5)
    X, conn, role, ground, term, A = L3.strip_mesh3d(m1; ny = 2, nz = 1)
    function steps!(it, u, n, dt)
        c = it.ctx; out = Float64[]
        for _ in 1:n
            L3.set_bdf!(c, dt, 1, NaN); c.Sn .= L3.storage(c, u)
            r = L3.solve!(it, u); r.converged || error("step failed")
            push!(out, u[L3.E_index(c)])
        end
        return out
    end
    # isothermal: the 3D strip is the Stage-1 cell per unit area
    c1 = build_cell(pt; MIXING_HEAT = :none)
    ctx1 = make_ctx(:fv, c1, m1); it1 = Integrator(ctx1)
    _, u1, _ = L3.initialise(it1)
    m3 = L3.build_mesh3d(c1, pt, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = 5, Nr_pos = 5)
    ctx3 = L3.make_ctx3d(c1, m3; pt, THERMAL = false); it3 = Integrator(ctx3)
    _, u3, _ = L3.initialise(it3)
    @test abs(u3[ctx3.ly.E] - L3.cell_voltage(ctx1, u1)) <= 1e-11
    e1 = steps!(it1, u1, 3, 20.0); e3 = steps!(it3, u3, 3, 20.0)
    @test maximum(abs, e1 .- e3) <= 1e-11
    # the temperature field with very large conductivities, the heat capacity and convection of the whole cell scaled
    # to the strip's area: the lumped Stage-2 cell
    c2 = build_cell(pt; THERMAL = true, MIXING_HEAT = :none)
    ctx2 = make_ctx(:fv, c2, m1); it2 = Integrator(ctx2)
    _, u2, _ = L3.initialise(it2)
    m4 = L3.build_mesh3d(c1, pt, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = 5, Nr_pos = 5)
    th = c2.th; s = A / c2.A_pos
    wn = zeros(m4.nn)
    for e in eachindex(conn)
        wn[conn[e]] .+= m4.w[e]
    end
    m4.Cth .= th.C_const * s .* wn ./ sum(wn); m4.Vair .= th.V_air * s .* wn ./ sum(wn)
    m4.Aconv .= th.hA / pval(pt, "ht/hf1:h") * s .* wn ./ sum(wn); m4.kth .= 1e7
    ctx4 = L3.make_ctx3d(c1, m4; pt, THERMAL = true); it4 = Integrator(ctx4)
    _, u4, _ = L3.initialise(it4)
    @test abs(u4[ctx4.ly.E] - L3.cell_voltage(ctx2, u2)) <= 1e-10
    e2 = steps!(it2, u2, 3, 20.0); e4 = steps!(it4, u4, 3, 20.0)
    T4 = [u4[ctx4.ly.Tn[i]] for i in 1:m4.nn]
    @test maximum(abs, e2 .- e4) <= 1e-8
    @test maximum(abs, T4 .- u2[ctx2.ly.T]) <= 1e-6
    @test T4[1] != c1.T                                          # the cell heats
end

@testset "sheet coordinates s(x, y), P(s)" begin
    R = build_roll(pt)
    g(id) = pval(pt, "P." * id)
    Wst = g("W_roll") / 2 - g("Th_roll") / 2; yp = g("y_postion"); Th = g("Th_roll"); Lu = g("L_unit")
    # every layer piece's centre maps back to its own piece, unit and layer
    for p in R.pieces
        x, y = p.shape === :rect ? ((p.x0 + p.x1) / 2, (p.y0 + p.y1) / 2) :
               (p.x0 + p.side * (p.r0 + p.r1) / 2 * cos(0.3), p.y0 + (p.r0 + p.r1) / 2 * sin(0.3))
        q = L3.sheet_position(R, pt, x, y)
        @test q !== nothing && q.layer == p.layer
    end
    # s is continuous where the pieces of a unit meet: LL → annL at x = -Wst (bottom), annL → UL (top)
    for u in 1:8
        ybot = yp - Th / 2 + (u - 1) * Lu + Lu / 2; ytop = 2yp - ybot
        @test L3.sheet_s(pt, :LL, u, -Wst, ybot) ≈ L3.sheet_s(pt, :annL, u, -Wst, ybot) atol = 1e-12
        @test L3.sheet_s(pt, :annL, u, -Wst, ytop) ≈ L3.sheet_s(pt, :UL, u, -Wst, ytop) atol = 1e-12
    end
    # one winding: two straight lengths each way and the two half-circles
    P = L3.sheet_period(pt, :LL, 3, -0.03, 0.0)
    @test P ≈ 4Wst + π * (L3.unit_radius(pt, :annL, 3) + L3.unit_radius(pt, :annR, 4)) rtol = 1e-12
end


@testset "3D assembly: threads change nothing (Stage 5)" begin
    # run with julia -t 4: the threaded residual and Jacobian equal the serial ones bit for bit
    cell = build_cell(pt; MIXING_HEAT = :none)                    # monolithic thermal 3D: mixing heat off
    m1 = build_mesh(cell; Nneg = 3, Nsep = 2, Npos = 3, Nr_neg = 3, Nr_pos = 3)
    X, conn, role, ground, term, A = L3.strip_mesh3d(m1; ny = 4, nz = 3)
    m3 = L3.build_mesh3d(cell, pt, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = 3, Nr_pos = 3,
                         conv_faces = [[conn[e][1], conn[e][2], conn[e][5], conn[e][6]] for e in eachindex(conn)])
    @test all(length(unique(vcat(conn[col]...))) == 8length(col) for col in m3.ecolors)    # colours share no node
    c3 = L3.make_ctx3d(cell, m3; pt)
    u0 = L3.initial_guess(c3)
    u = [u0[j] + 1e-3 * sin(0.7j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
    c3.dt = 2.0; c3.a = (1.5, -2.0, 0.5); c3.Sn .= L3.storage(c3, u) .* 0.999; c3.Snm1 .= L3.storage(c3, u) .* 0.998
    plan = L3.build_plan(c3, u)
    L3.TFOR_MIN[] = 1
    out = Dict{Bool,Any}()
    for th in (false, true)
        L3.THREAD3D[] = th
        F = zeros(c3.ly.n)
        J = L3.jacobian3d!(F, u, c3, plan)
        Fr = zeros(c3.ly.nraw); L3.residual3d_raw!(Fr, u, c3)
        S = L3.condense_fast(J, plan.cd)[4]
        out[th] = (F, J, Fr, S)
    end
    L3.THREAD3D[] = true; L3.TFOR_MIN[] = 256
    @test Threads.nthreads() > 1                                  # the comparison only means something with threads
    @test out[true][1] == out[false][1]
    @test out[true][3] == out[false][3]
    @test nonzeros(out[true][2]) == nonzeros(out[false][2])
    @test out[true][4] == out[false][4]
end


@testset "3D segregated temperature (Stage 5)" begin
    cell = build_cell(pt; MIXING_HEAT = :none)                    # monolithic thermal 3D: mixing heat off
    # the phases' Jacobians: AD = central differences on the columns each phase solves for (two blocks with the pair)
    X, conn, role, ground, term, conv, slaves = two_blocks()
    m = L3.build_mesh3d(cell, pt, X, conn, role; ground_nodes = ground, term_nodes = term, conv_faces = conv, slaves,
                        Apaired = 1e-6, Nr_neg = 3, Nr_pos = 3)
    ctx = L3.make_ctx3d(cell, m; pt, SEGREGATED = true)
    u0 = L3.initial_guess(ctx)
    u = [u0[j] + 1e-3 * sin(0.7j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
    ctx.dt = 2.0; ctx.a = (1.5, -2.0, 0.5); ctx.Sn .= L3.storage(ctx, u) .* 0.999; ctx.Snm1 .= L3.storage(ctx, u) .* 0.998
    for (ph, keep) in ((:A, j -> ctx.ly.block[j] != 6), (:B, j -> ctx.ly.block[j] == 6))
        ctx.phase = ph; ctx.frozen .= u .+ 1e-4
        @test fd_check(ctx, u; cols = filter(keep, 1:ctx.ly.n))[1] < 1e-5
    end
    ctx.phase = :full
    # the electrochemical strip: initialisation and three steps, segregated against monolithic
    m1 = build_mesh(cell; Nneg = 3, Nsep = 2, Npos = 3, Nr_neg = 3, Nr_pos = 3)
    X, conn, role, ground, term, A = L3.strip_mesh3d(m1; ny = 2, nz = 1)
    faces = [[conn[e][1], conn[e][2], conn[e][5], conn[e][6]] for e in eachindex(conn)]
    res = Dict{Symbol,Any}()
    for (cfg, seg, mn) in ((:mono, false, false), (:seg, true, false), (:mn, true, true), (:mnaa, true, true))
        m3 = L3.build_mesh3d(cell, pt, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = 3,
                             Nr_pos = 3, conv_faces = faces)
        m3.Cth .*= 1e-3                                           # a small heat capacity: the temperature moves visibly
        c3 = L3.make_ctx3d(cell, m3; pt, SEGREGATED = seg, MNEWTON = mn, mn_opts = cfg === :mnaa ? (aa = 3,) : (;))
        it = Integrator(c3)
        _, v, _ = L3.initialise(it)
        # steps of changing size (the modified Newton keeps its factorisations across them, refreshing by its rule)
        for dt in (20.0, 20.0, 30.0, 5.0)
            L3.set_bdf!(c3, dt, 1, NaN); c3.Sn .= L3.storage(c3, v)
            r = L3.solve!(it, v); @test r.converged
        end
        res[cfg] = (v, c3)
    end
    v0, c0 = res[:mono]
    Ti = [c0.ly.Tn[i] for i in 1:c0.mesh.nn]
    for cfg in (:seg, :mn, :mnaa)
        v1 = res[cfg][1]
        @test maximum(abs, v1[Ti] .- v0[Ti]) <= 1e-7                # K
        @test abs(v1[c0.ly.E] - v0[c0.ly.E]) <= 1e-9                # V
    end
    @test maximum(v0[Ti]) - c0.cell.T > 1e-3                         # the cell did heat
    for cfg in (:mn, :mnaa)
        st = res[cfg][2].mn
        @test st.fallbacks == 0 && st.sweeps > 0                     # the modified Newton took every step itself
    end
end

@testset "3D consistent particle mass (switch PARTICLE_MASS)" begin
    cell = build_cell(pt; MIXING_HEAT = :none)                    # monolithic thermal 3D: mixing heat off
    m1 = build_mesh(cell; Nneg = 3, Nsep = 2, Npos = 3, Nr_neg = 4, Nr_pos = 4)
    X, conn, role, ground, term, A = L3.strip_mesh3d(m1; ny = 2, nz = 1)
    faces = [[conn[e][1], conn[e][2], conn[e][5], conn[e][6]] for e in eachindex(conn)]
    m3 = L3.build_mesh3d(cell, pt, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = 4,
                         Nr_pos = 4, conv_faces = faces)
    c3 = L3.make_ctx3d(cell, m3; pt, PARTICLE_MASS = :consistent)
    # the consistent mass is the 1D FE mirror's (2-point Gauss), its row sums the lumped masses
    @test c3.fe.MX[1] ≈ L3.particle_fe(m3.Xr[1], ((1 - 1 / sqrt(3)) / 2, (1 + 1 / sqrt(3)) / 2), (0.5, 0.5))[1]
    @test maximum(abs, vec(sum(c3.fe.MX[2]; dims = 2)) .- m3.Mr[2]) < 1e-15
    u0 = L3.initial_guess(c3)
    u = [u0[j] + 1e-3 * sin(0.7j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
    c3.dt = 2.0; c3.a = (1.5, -2.0, 0.5); c3.Sn .= L3.storage(c3, u) .* 0.999; c3.Snm1 .= L3.storage(c3, u) .* 0.998
    @test fd_check(c3, u)[1] < 1e-5                                   # AD = central differences
    # lithium conserved to round-off over steps; the answer moves from the lumped one, but only slightly
    res = Dict{Symbol,Any}()
    for pm in (:lumped, :consistent)
        c = L3.make_ctx3d(cell, m3; pt, PARTICLE_MASS = pm); it = Integrator(c)
        _, v, _ = L3.initialise(it)
        L0 = sum(L3.lithium_total(c, v))
        for _ in 1:4
            L3.set_bdf!(c, 30.0, 1, NaN); c.Sn .= L3.storage(c, v)
            r = L3.solve!(it, v); @test r.converged
        end
        @test abs(sum(L3.lithium_total(c, v)) - L0) <= 1e-12 * L0
        res[pm] = v[c.ly.E]
    end
    @test 0 < abs(res[:consistent] - res[:lumped]) < 5e-3
end

@testset "1D consistent particle mass (switch PARTICLE_MASS)" begin
    cell = build_cell(pt)
    m1 = build_mesh(cell; Nneg = 3, Nsep = 2, Npos = 3, Nr_neg = 4, Nr_pos = 4)
    c1 = make_ctx(:fv, cell, m1; PARTICLE_MASS = :consistent)
    @test maximum(abs, vec(sum(c1.fe.MX[1]; dims = 2)) .- m1.Mr[1]) < 1e-15
    u0 = L3.initial_guess(c1)
    u = [u0[j] + 1e-3 * sin(0.7j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
    c1.dt = 2.0; c1.a = (1.5, -2.0, 0.5); c1.Sn .= L3.storage(c1, u) .* 0.999; c1.Snm1 .= L3.storage(c1, u) .* 0.998
    f! = (F, x) -> L3.residual!(F, x, c1)
    plan = L3.jac_plan(f!, [perturbed(c1, 1.3), perturbed(c1, 2.1)], length(u))
    @test L3.check_jacobian(f!, u, plan)[1] < 1e-5                    # AD = central differences
    # the 1D cell is the 3D strip with the same switch, step for step; lithium conserved
    X, conn, role, ground, term, A = L3.strip_mesh3d(m1; ny = 2, nz = 1)
    m3 = L3.build_mesh3d(cell, pt, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = 4, Nr_pos = 4)
    c3 = L3.make_ctx3d(cell, m3; pt, THERMAL = false, PARTICLE_MASS = :consistent)
    it1 = Integrator(c1); it3 = Integrator(c3)
    _, v1, _ = L3.initialise(it1); _, v3, _ = L3.initialise(it3)
    L0 = sum(L3.lithium_total(c1, v1))
    for _ in 1:3
        for (c, it, v) in ((c1, it1, v1), (c3, it3, v3))
            L3.set_bdf!(c, 20.0, 1, NaN); c.Sn .= L3.storage(c, v); @test L3.solve!(it, v).converged
        end
        @test abs(v3[c3.ly.E] - L3.cell_voltage(c1, v1)) <= 1e-11
    end
    @test abs(sum(L3.lithium_total(c1, v1)) - L0) <= 1e-12 * L0
    # the default is the lumped mass, bit for bit
    @test make_ctx(:fv, cell, m1).fe === nothing
end

@testset "3D approximate heat of mixing (switch MIXING_HEAT)" begin
    cm = build_cell(pt; MIXING_HEAT = :approx)
    m1 = build_mesh(cm; Nneg = 4, Nsep = 2, Npos = 4, qneg = 1.25, qpos = 1.25, Nr_neg = 5, Nr_pos = 5)
    X, conn, role, ground, term, A = L3.strip_mesh3d(m1; ny = 2, nz = 1)
    mk() = L3.build_mesh3d(cm, pt, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = 5, Nr_pos = 5)
    @test_throws ErrorException L3.make_ctx3d(cm, mk(); pt, THERMAL = true)          # monolithic: refused
    @test L3.make_ctx3d(build_cell(pt), mk(); pt, SEGREGATED = true).mixing == 1     # the default (A27, 14 Oct 2026)
    @test_throws ErrorException L3.make_ctx3d(build_cell(pt), mk(); pt)              # monolithic thermal: refused
    @test L3.make_ctx3d(build_cell(pt), mk(); pt, THERMAL = false).mixing == 0       # isothermal: no heat equation
    @test L3.make_ctx3d(build_cell(pt; MIXING_HEAT = :none), mk(); pt).mixing == 0   # the switch, monolithic
    # phase B's Jacobian (the energy rows, where the term sits) is exact
    m4 = mk()
    c4 = L3.make_ctx3d(cm, m4; pt, SEGREGATED = true)
    @test c4.mixing == 1 && c4.mix_pos
    u0 = L3.initial_guess(c4)
    u = [u0[j] + 1e-3 * sin(0.7j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
    c4.dt = 2.0; c4.a = (1.5, -2.0, 0.5); c4.Sn .= L3.storage(c4, u) .* 0.999; c4.Snm1 .= L3.storage(c4, u) .* 0.998
    c4.phase = :B; c4.frozen .= u .+ 1e-4
    @test fd_check(c4, u; cols = filter(j -> c4.ly.block[j] == 6, 1:c4.ly.n))[1] < 1e-5
    c4.phase = :full
    # the strip with the lumped cell's heat capacity and convection is the Stage-2 cell with the same term (N20)
    c2 = build_cell(pt; THERMAL = true, MIXING_HEAT = :approx)
    ctx2 = make_ctx(:fv, c2, m1); it2 = Integrator(ctx2)
    _, u2, _ = L3.initialise(it2)
    m5 = mk()
    th = c2.th; s = A / c2.A_pos
    wn = zeros(m5.nn)
    for e in eachindex(conn)
        wn[conn[e]] .+= m5.w[e]
    end
    m5.Cth .= th.C_const * s .* wn ./ sum(wn); m5.Vair .= th.V_air * s .* wn ./ sum(wn)
    m5.Aconv .= th.hA / pval(pt, "ht/hf1:h") * s .* wn ./ sum(wn); m5.kth .= 1e7
    c5 = L3.make_ctx3d(cm, m5; pt, THERMAL = true, SEGREGATED = true); it5 = Integrator(c5)
    _, u5, _ = L3.initialise(it5)
    e2 = Float64[]; e5 = Float64[]
    for _ in 1:3
        L3.set_bdf!(ctx2, 20.0, 1, NaN); ctx2.Sn .= L3.storage(ctx2, u2); @test L3.solve!(it2, u2).converged
        L3.set_bdf!(c5, 20.0, 1, NaN); c5.Sn .= L3.storage(c5, u5); @test L3.solve!(it5, u5).converged
        push!(e2, L3.cell_voltage(ctx2, u2)); push!(e5, u5[c5.ly.E])
    end
    T5 = [u5[c5.ly.Tn[i]] for i in 1:m5.nn]
    @test maximum(abs, e2 .- e5) <= 1e-8
    @test maximum(abs, T5 .- u2[ctx2.ly.T]) <= 1e-6
    hc = L3.heat_components(ctx2, u2)
    @test hc.mix_neg != 0 && hc.mix_pos != 0                          # the term acts in both electrodes
end

@testset "3D run checkpoint and resume (bit for bit)" begin
    cell = build_cell(pt)
    m1 = build_mesh(cell; Nneg = 3, Nsep = 2, Npos = 3, Nr_neg = 3, Nr_pos = 3)
    X, conn, role, ground, term, A = L3.strip_mesh3d(m1; ny = 2, nz = 1)
    sw = L3.reference_switch_times(); stops = collect(0.0:60.0:7980.0)
    function go(dir, tend; ck)
        m3 = L3.build_mesh3d(cell, pt, X, conn, role; ground_nodes = ground, term_nodes = term, Apaired = A, Nr_neg = 3,
                             Nr_pos = 3)
        c = L3.make_ctx3d(cell, m3; pt, THERMAL = false); it = Integrator(c)
        spec = RunSpec("ck", :replay, 1e-3, sw, stops, Float64[], 1.0, 60.0, dir)
        recs, _ = run_cycle!(it, spec; verbose = false, t_end = tend, checkpoint = ck)
        return recs, c.ly.n
    end
    d1, d2 = mktempdir(), mktempdir()
    go(d1, 130.0; ck = true)
    @test L3.read_checkpoint(d1) !== nothing
    r1, n = go(d1, 300.0; ck = true)                                   # resumes at the checkpoint
    r2, _ = go(d2, 300.0; ck = false)                                  # straight through
    @test length(r1) == length(r2) && [r.t for r in r1] == [r.t for r in r2]
    @test read(joinpath(d1, "states.bin")) == read(joinpath(d2, "states.bin"))
end
