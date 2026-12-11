# Stage 4 (guide 2.4, 14.6): the reduced 3D cell, half cell.
#   julia --project=. -t <threads> scripts/run_stage4.jl <task> [<task> ...]
# tasks:
#   geom          geometry and mesh summary of the production model (docs/stage4/geometry_summary.csv)
#   smoke         a coarse sheet run to 120 s (every piece exercised)
#   limit_iso     N20: FOIL=ideal, THERMAL=off reproduces the Stage-1 production run per area (states compared)
#   limit_lumped  N20: FOIL=ideal, THERMAL=lumped reproduces the Stage-2 run (MIXING_HEAT=none, A27)
#   sigma         foil conductivity scaled 1, 1e2, 1e4 (THERMAL=off, to 600 s) against FOIL=ideal: the sheet limit
#   prod          the full 1C cycle, replay mode, production sheet and thermal mesh (resumable from its cache)
# Every run caches its states (output_stage4/<run>/states.bin); summaries go to docs/stage4/.

using LiIon3D, Printf, SparseArrays, LinearAlgebra, ForwardDiff, SHA, Dates
const L3 = LiIon3D

const OUT = joinpath(L3.REPO, "output_stage4")
const DOC = joinpath(L3.REPO, "docs", "stage4")
mkpath(OUT); mkpath(DOC)
include(joinpath(@__DIR__, "stage_common.jl"))

# the production model: mesh m2 of the t = 0 study (docs/stage4/mesh_init.csv; E(0) within 0.3 mV of the
# Richardson value, under the 0.5 mV acceptance of guide 15.4): along the sheet ≤ 10 mm in the strips, graded to 2 mm
# at the tab edges (growth 1.3), the decoded chords in the annuli, 8 cells up the roll graded 3:1 toward the tabs,
# 3 across and 2 up each tab; hexes ≤ 4 mm in x and ≤ 1 mm in y
const PROD3D = (ds = 0.010, Nz = 8, qz = 3.0, h_edge = 0.002, r_edge = 1.3, ntab = 3, ntabz = 2, m_annulus = 1, dx = 0.004, dy = 0.001)
const COARSE3D = (ds = 0.075, Nz = 1, qz = 1.0, ntab = 3, ntabz = 2, m_annulus = 1, dx = 0.006, dy = 0.0015)
const MIX = :none                                       # A27 (user decision): no approximate heat of mixing

nthreads_info() = @printf("   threads: %d (BLAS %d)\n", Threads.nthreads(), BLAS.get_num_threads())

function describe(M)
    nh = M.hex === nothing ? 0 : length(M.hex.ijk)
    @printf("   local cells %d (A %d, B %d), unknowns %d (per cell %d), sheet cells %d, connector hexes %d, hexes %d, T unknowns %d\n",
            M.ncol, count(c -> c.kind == :A, M.cols), count(c -> c.kind == :B, M.cols), M.n, M.n1, length(M.sheet),
            M.nc, nh, M.nT)
    @printf("   paired area %.9f m² (half of A_pos %.9f m²: rel. diff %.2e), I_1C(half) %.6f A\n", M.opts[:Apair],
            M.cell.A_pos / 2, M.opts[:Apair] / (M.cell.A_pos / 2) - 1, M.I1C)
    flush(stdout)
end

function spec3d(name; t_end = Inf, rtol_t = 1e-4, protocol = :replay)
    return Spec3D(name, protocol, rtol_t, SWITCH_T, STOPS, t_end, 1.0, 60.0, joinpath(OUT, name))
end

function task_geom()
    M = build_model3d(PT; PROD3D..., MIXING_HEAT = MIX)
    describe(M)
    hm = M.hex
    C = sum(L3.hex_C(M, h, M.th.T_ext) for h in eachindex(hm.ijk))
    Cl = L3.heat_capacity(M.th, M.th.T_ext) / 2
    Aconv = sum(hm.conv_A); hA = sum(hm.conv_A) * hm.h_eff
    G = M.G
    tabs = [(s.foil, s.unit, s.X, s.Y) for s in M.sheet if s.k == M.Nz + 1]
    open(joinpath(DOC, "geometry_summary.csv"), "w") do f
        println(f, "quantity,value,unit")
        @printf(f, "local cells,%d,-\nlocal cells A,%d,-\nlocal cells B,%d,-\n", M.ncol, count(c -> c.kind == :A, M.cols), count(c -> c.kind == :B, M.cols))
        @printf(f, "unknowns per local cell,%d,-\nunknowns total,%d,-\nsheet cells,%d,-\nconnector hexes,%d,-\nhexes,%d,-\n", M.n1, M.n,
                length(M.sheet), M.nc, length(hm.ijk))
        @printf(f, "hex grid,%d x %d x %d,-\n", length(hm.xb) - 1, length(hm.yb) - 1, length(hm.zb) - 1)
        @printf(f, "paired positive area (half cell),%.12g,m^2\nA_pos/2 (Stage 1),%.12g,m^2\n", M.opts[:Apair], M.cell.A_pos / 2)
        @printf(f, "I_1C half cell,%.9f,A\n", M.I1C)
        @printf(f, "heat capacity 3D mesh at T_ext,%.9f,J/K\nheat capacity Stage 2 / 2,%.9f,J/K\n", C, Cl)
        @printf(f, "convective area of the mesh (half),%.9g,m^2\nh_eff (matched to the decoded area),%.9f,W/(m^2 K)\nhA 3D,%.9f,W/K\nhA Stage 2 / 2,%.9f,W/K\n",
                Aconv, hm.h_eff, hA, M.th.hA / 2)
        @printf(f, "sheet faces,%d,-\nconnector faces,%d,-\nterminal faces,%d,-\ntab-top contacts,%d,-\n", length(M.sfa), length(M.cfa),
                length(M.term), length(M.tabc))
        for (fo, u, X, Y) in sort(unique(tabs))
        end
    end
    @printf("   C_3D %.6f J/K vs Stage 2/2 %.6f J/K (rel %.1e); hA 3D %.6f vs %.6f W/K; h_eff %.4f\n", C, Cl, C / Cl - 1, hA,
            M.th.hA / 2, hm.h_eff)
    # each piece and unit: cells and areas
    for p in L3.PIECES
        cs = [c for c in M.cols if c.piece == p]
        @printf("   %-5s %4d cells, area %.6f m²\n", p, length(cs), sum(c.area for c in cs; init = 0.0))
    end
    flush(stdout)
end

"Run a 3D case, return the run directory."
function run3d(name, M; t_end = Inf, rtol_t = 1e-4, resume = true, protocol = :replay)
    describe(M)
    S = L3.S4Solver(M)
    R = L3.Run3D(S)
    st = run_cycle3d!(R, spec3d(name; t_end, rtol_t, protocol); resume)
    open(joinpath(OUT, name, "manifest.toml"), "w") do f
        println(f, "run = \"$name\"\nwritten = \"$(now())\"\nparameters_sha256 = \"$PARAM_SHA\"")
        println(f, "foil = \"$(M.foil)\"\nthermal = \"$(M.thermal)\"\nunknowns = $(M.n)\nlocal_cells = $(M.ncol)\nn1 = $(M.n1)")
        println(f, "global_offset = $(M.G0)\niE = $(M.iE)\niI = $(M.iI)\niT0 = $(M.iT0)\nnT = $(M.nT)\nis0 = $(M.is0)\nns = $(M.ns)\nic0 = $(M.ic0)\nnc = $(M.nc)")
        println(f, "states = $(st.states)\nwall_s = $(round(st.wall; digits = 1))\nnewton_iterations = $(st.newton)\nrejected = $(st.rejected)")
        println(f, "state_layout = \"Float64 vectors of length $(M.n), one per row of steps.csv, in states.bin\"")
        println(f, "[options]"); for (k, v) in M.opts; println(f, "$k = \"$v\""); end
    end
    return joinpath(OUT, name)
end

read_steps(file) = begin
    lines = readlines(file); hdr = split(lines[1], ',')
    rows = [split(l, ',') for l in lines[2:end]]
    Dict(Symbol(h) => [r[k] for r in rows] for (k, h) in enumerate(hdr))
end
num(v) = parse.(Float64, v)

"Compare a 3D limit run with the 1D reference: E at every stored state, and every local cell's state vector."
function compare_limit(dir3, dir1, n1, ncol, n3; thermal = false, iT = 0)
    s3 = read_steps(joinpath(dir3, "steps.csv")); s1 = read_steps(joinpath(dir1, "steps.csv"))
    t3 = num(s3[:t]); t1 = num(s1[:t]); E3 = num(s3[:E]); E1 = num(s1[:E])
    nrec = min(length(t3), length(t1))
    # Stage 1's steps.csv prints t to 12 significant digits, ours to 1e-9 s: compare within that print precision
    dtmax = length(t3) == length(t1) ? maximum(abs.(t3 .- t1)) : Inf
    same_t = dtmax <= 1e-11 * maximum(abs, t1) + 1e-9
    dE = maximum(abs.(E3[1:nrec] .- E1[1:nrec]))
    # states
    io3 = open(joinpath(dir3, "states.bin")); io1 = open(joinpath(dir1, "states.bin"))
    worst = 0.0; worstT = 0.0
    for r in 1:nrec
        u3 = read!(io3, zeros(n3)); u1 = read!(io1, zeros(n1 + (thermal ? 1 : 0)))
        for k in 1:ncol
            d = maximum(abs.(u3[(k-1)*n1+1:k*n1] .- u1[1:n1]) ./ max.(abs.(u1[1:n1]), 1.0))
            worst = max(worst, d)
        end
        thermal && (worstT = max(worstT, abs(u3[iT] - u1[n1+1])))
    end
    close(io3); close(io1)
    return (records3 = length(t3), records1 = length(t1), same_times = same_t, max_dt_s = dtmax, max_dE_V = dE,
            max_state_rel = worst, max_dT_K = worstT)
end

function task_limit_iso()
    sm1 = run_one("s4_ref_stage1_replay"; mesh = PROD)
    M = build_model3d(PT; COARSE3D..., FOIL = :ideal, THERMAL = :off, MIXING_HEAT = MIX)
    dir = run3d("s4_limit_iso", M; resume = false)
    c = compare_limit(dir, joinpath(OUT, "s4_ref_stage1_replay"), M.n1, M.ncol, M.n)
    @printf("   N20 isothermal, ideal foils vs Stage 1: records %d vs %d, same times %s, max |ΔE| %.2e V, max state rel. diff %.2e\n",
            c.records3, c.records1, c.same_times, c.max_dE_V, c.max_state_rel)
    open(joinpath(DOC, "limit_iso.csv"), "w") do f
        println(f, "check,records_3d,records_1d,same_times,max_dE_V,max_state_rel")
        println(f, "FOIL=ideal THERMAL=off vs Stage-1 production replay,$(c.records3),$(c.records1),$(c.same_times),$(c.max_dE_V),$(c.max_state_rel)")
    end
end

function task_limit_lumped()
    sm2 = run_one("s4_ref_stage2_replay"; mesh = PROD, sw = (THERMAL = true, MIXING_HEAT = MIX))
    M = build_model3d(PT; COARSE3D..., FOIL = :ideal, THERMAL = :lumped, MIXING_HEAT = MIX)
    dir = run3d("s4_limit_lumped", M; resume = false)
    c = compare_limit(dir, joinpath(OUT, "s4_ref_stage2_replay"), M.n1 - 0, M.ncol, M.n; thermal = true, iT = M.iT0 + 1)
    @printf("   N20 lumped, ideal foils vs Stage 2: records %d vs %d, same times %s, max |ΔE| %.2e V, max state rel. diff %.2e, max |ΔT| %.2e K\n",
            c.records3, c.records1, c.same_times, c.max_dE_V, c.max_state_rel, c.max_dT_K)
    open(joinpath(DOC, "limit_lumped.csv"), "w") do f
        println(f, "check,records_3d,records_1d,same_times,max_dE_V,max_state_rel,max_dT_K")
        println(f, "FOIL=ideal THERMAL=lumped vs Stage-2 replay (MIXING_HEAT=none),$(c.records3),$(c.records1),$(c.same_times),$(c.max_dE_V),$(c.max_state_rel),$(c.max_dT_K)")
    end
end

function task_smoke()
    M = build_model3d(PT; COARSE3D..., FOIL = :sheet, THERMAL = :hex, MIXING_HEAT = MIX)
    run3d("s4_smoke", M; t_end = 120.0, resume = false)
end

function task_sigma()
    rows = []
    t_end = 600.0
    M = build_model3d(PT; COARSE3D..., FOIL = :ideal, THERMAL = :off, MIXING_HEAT = MIX)
    d0 = run3d("s4_sigma_ideal", M; t_end, resume = false)
    s0 = read_steps(joinpath(d0, "steps.csv"))
    for sc in (1.0, 1e2, 1e4)
        M = build_model3d(PT; COARSE3D..., FOIL = :sheet, THERMAL = :off, SIGMA_SCALE = sc, MIXING_HEAT = MIX)
        d = run3d(@sprintf("s4_sigma_%g", sc), M; t_end, resume = false)
        s = read_steps(joinpath(d, "steps.csv"))
        t = num(s[:t]); E = num(s[:E]); t0 = num(s0[:t]); E0 = num(s0[:E])
        dEs = Float64[]
        for (k, tk) in enumerate(t)
            j = findfirst(x -> abs(x - tk) < 1e-9, t0); j === nothing && continue
            s[:tag][k] == s0[:tag][j] || continue
            push!(dEs, E[k] - E0[j])
        end
        push!(rows, (scale = sc, n_common = length(dEs), max_abs_dE_mV = 1e3 * maximum(abs, dEs),
                     dE_end_mV = 1e3 * dEs[end], cu_span_mV = num(s[:cu_max])[end] - num(s[:cu_min])[end],
                     al_span_mV = num(s[:al_max])[end] - num(s[:al_min])[end]))
        @printf("   σ × %g: max |E - E_ideal| %.4f mV over %d states; Cu span %.4f mV, Al span %.4f mV at %.0f s\n", sc,
                rows[end].max_abs_dE_mV, length(dEs), rows[end].cu_span_mV, rows[end].al_span_mV, t[end])
        flush(stdout)
    end
    write_summary("sigma_limit.csv", rows)
end

"""Mesh study at t = 0 (N17, first part): the consistent initial state (concentrations pinned, so the particle
resolution does not enter) on a sequence of sheet meshes refined in s, z and toward the tab edges together;
E(0) and the foil potential ranges."""
function task_meshinit()
    rows = []
    meshes = [("m1", (ds = 0.020, Nz = 6, qz = 2.0, h_edge = 0.0)),
              ("m2", (ds = 0.010, Nz = 8, qz = 3.0, h_edge = 0.002)),
              ("m3", (ds = 0.006, Nz = 12, qz = 4.0, h_edge = 0.001)),
              ("m4", (ds = 0.004, Nz = 16, qz = 6.0, h_edge = 0.0005))]
    for (lab, ms) in meshes
        t0 = time()
        M = build_model3d(PT; ms..., ntab = 3, ntabz = 2, dx = 0.004, dy = 0.001, FOIL = :sheet, THERMAL = :off,
                          MIXING_HEAT = MIX, mesh = (; PROD..., Nr_neg = 4, Nr_pos = 4))
        describe(M)
        R = L3.Run3D(L3.S4Solver(M))
        L3.set_mode!(M, L3.CC_DCH)
        up, u, ir = L3.initialise3d!(R)
        sm = L3.state_summary(M, u); sp = L3.state_summary(M, up)
        push!(rows, (mesh = lab, ds = ms.ds, Nz = ms.Nz, qz = ms.qz, h_edge = ms.h_edge, local_cells = M.ncol, sheet_cells = length(M.sheet),
                     E0_primary = sp[:E], E0 = sm[:E], cu_min_mV = sm[:cu_min], cu_max_mV = sm[:cu_max], al_min_mV = sm[:al_min],
                     al_max_mV = sm[:al_max], cu_span_mV = sm[:cu_max] - sm[:cu_min], al_span_mV = sm[:al_max] - sm[:al_min],
                     Q_joule_cc_W = sm[:Q_joule_cc], wall_s = time() - t0))
        @printf("   %s: E0 %.6f V (primary %.6f), Cu %.4f..%.4f mV, Al %.4f..%.4f mV (vs E), conductor Joule %.4f W, %.0f s\n",
                lab, sm[:E], sp[:E], sm[:cu_min], sm[:cu_max], sm[:al_min], sm[:al_max], sm[:Q_joule_cc], time() - t0)
        flush(stdout)
        write_summary("mesh_init.csv", rows)
        M = nothing; R = nothing; GC.gc()
    end
end

"""Field extracts of the production run at the stored times nearest to 60, 3060, 6120 s (and the last state):
temperature per hex, foil potentials per sheet cell, average stoichiometries per local cell (docs/stage4/field_*.csv)."""
function task_extract()
    M = build_model3d(PT; PROD3D..., FOIL = :sheet, THERMAL = :hex, MIXING_HEAT = MIX)
    dir = joinpath(OUT, "s4_prod_replay")
    st = read_steps(joinpath(dir, "steps.csv"))
    t = num(st[:t]); tags = st[:tag]
    nrec = length(t)
    want = [0.0, 60.0, 3060.0, SWITCH_T[1], 6120.0, t[end]]       # SWITCH_T[1]: the end of the discharge (pre)
    io = open(joinpath(dir, "states.bin"))
    for tw in want
        j = findlast(k -> abs(t[k] - tw) < 1e-6 && tags[k] in ("step", "pre", "init"), 1:nrec)
        j === nothing && continue
        seek(io, (j - 1) * M.n * 8)
        u = read!(io, zeros(M.n))
        lab = @sprintf("%.0f", t[j])
        open(joinpath(DOC, "field_T_$lab.csv"), "w") do f
            println(f, "X_m,Y_m,Z_m,dX,dY,dZ,T_K,frac_roll,frac_lam,frac_core,frac_conn,frac_air,frac_steel,frac_rubber")
            hm = M.hex
            for h in eachindex(hm.ijk)
                i, jj, k = hm.ijk[h]
                @printf(f, "%.6g,%.6g,%.6g,%.4g,%.4g,%.4g,%.6f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", (hm.xb[i] + hm.xb[i+1]) / 2,
                        (hm.yb[jj] + hm.yb[jj+1]) / 2, (hm.zb[k] + hm.zb[k+1]) / 2, hm.xb[i+1] - hm.xb[i], hm.yb[jj+1] - hm.yb[jj],
                        hm.zb[k+1] - hm.zb[k], u[M.iT0+h], hm.fr[:lam][h] + hm.fr[:core][h], hm.fr[:lam][h], hm.fr[:core][h],
                        hm.fr[:pos_connector][h] + hm.fr[:neg_connector][h], hm.fr[:air][h], hm.fr[:steel][h], hm.fr[:rubber][h])
            end
        end
        # position along the unrolled foil (spiral order from the outer end), per foil
        spos = Dict{Tuple{Int,Symbol,Int,Int},Float64}()
        for fo in 1:2
            acc = 0.0
            for (p, uu, jj) in L3.spiral_order(M.G)
                k1 = findfirst(sc -> sc.foil == fo && sc.piece == p && sc.unit == uu && sc.j == jj, M.sheet)
                k1 === nothing && continue
                spos[(fo, p, uu, jj)] = acc + M.sheet[k1].len / 2; acc += M.sheet[k1].len
            end
        end
        open(joinpath(DOC, "field_sheet_$lab.csv"), "w") do f
            println(f, "foil,piece,unit,j,k,s_m,X_m,Y_m,Z_m,len_m,dz_m,phi_mV")
            E = u[M.iE]
            for (i, sc) in enumerate(M.sheet)
                @printf(f, "%d,%s,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.4g,%.4g,%.6f\n", sc.foil, sc.piece, sc.unit, sc.j, sc.k,
                        get(spos, (sc.foil, sc.piece, sc.unit, sc.j), NaN), sc.X, sc.Y, sc.Z, sc.len, sc.dz,
                        1e3 * (u[M.is0+i] - (sc.foil == 2 ? E : 0.0)))
            end
        end
        open(joinpath(DOC, "field_conn_$lab.csv"), "w") do f                  # plates, rivets, poles (φ; Al side vs E)
            println(f, "polarity,X_m,Y_m,Z_m,phi_mV")
            E = u[M.iE]; hm = M.hex
            for (a, h) in enumerate(M.con_hex)
                i, jj, k = hm.ijk[h]
                @printf(f, "%d,%.6g,%.6g,%.6g,%.6f\n", M.con_pol[a], (hm.xb[i] + hm.xb[i+1]) / 2, (hm.yb[jj] + hm.yb[jj+1]) / 2,
                        (hm.zb[k] + hm.zb[k+1]) / 2, 1e3 * (u[M.ic0+a] - (M.con_pol[a] == 2 ? E : 0.0)))
            end
        end
        open(joinpath(DOC, "field_cells_$lab.csv"), "w") do f
            println(f, "kind,piece,unit,j,k,X_m,Y_m,Z_m,area_m2,iapp_A_m2,x_avg_min,x_avg_max,y_avg_min,y_avg_max,",
                    "eta_neg_min_mV,eta_neg_max_mV,eta_pos_min_mV,eta_pos_max_mV,iloc_neg_min,iloc_neg_max,iloc_pos_min,iloc_pos_max,T_K,qmax_W_m3,",
                    "xsurf_min,xsurf_max,ysurf_min,ysurf_max,cl_min,cl_max,x0_m,x1_m")
            iapp = M.ctxs[1].ly.iapp
            for (k, c) in enumerate(M.cols)
                ctx = M.ctxs[k]; uk = u[(k-1)*M.n1+1:k*M.n1]; m = ctx.mesh; ly = ctx.ly
                xa = [3 * sum(m.Mr[1] .* uk[ly.th[i]]) for i in 1:m.nn if m.elec[i] == 1]
                ya = [3 * sum(m.Mr[2] .* uk[ly.th[i]]) for i in 1:m.nn if m.elec[i] == 2]
                bt = L3.bT(M, k); Tk = bt == 0 ? M.cell.T : u[bt]
                ηs = ([Inf, -Inf], [Inf, -Inf]); is = ([Inf, -Inf], [Inf, -Inf])
                for i in 1:m.nn
                    e = m.elec[i]; e == 0 && continue
                    il, η = L3.iloc(M.cell, L3.electrode(M.cell, e), uk[last(ly.th[i])], exp(uk[ly.c[i]]), L3.phis_val(uk, ly, i),
                                    uk[ly.phil[i]], Tk)
                    ηs[e][1] = min(ηs[e][1], 1e3 * η); ηs[e][2] = max(ηs[e][2], 1e3 * η)
                    is[e][1] = min(is[e][1], il); is[e][2] = max(is[e][2], il)
                end
                # largest volumetric heat source in the cell (T16): node heat over the node's dual length
                qn = zeros(m.nn); L3.node_heat!(qn, uk, ctx, Tk, M.th)
                dl = zeros(m.nn); for e in 1:m.nn-1; dl[e] += m.h[e] / 2; dl[e+1] += m.h[e] / 2; end
                qv = maximum(qn ./ dl)
                θn = L3.surface_theta(ctx, uk, 1); θp = L3.surface_theta(ctx, uk, 2); cl = L3.cl_values(ctx, uk)
                ac = M.G.cells[c.piece][c.j]
                @printf(f, "%s,%s,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6f,%.6f,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,%.5f,%.6g,%.6g,%.6g,%.6g,%.5f,%.6g,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.6g,%.6g\n",
                        c.kind, c.piece, c.unit, c.j, c.k, c.X, c.Y, c.Z, c.area, uk[iapp], minimum(xa), maximum(xa), minimum(ya),
                        maximum(ya), ηs[1]..., ηs[2]..., is[1]..., is[2]..., Tk, qv, minimum(θn), maximum(θn), minimum(θp), maximum(θp),
                        minimum(cl), maximum(cl), ac.x0, ac.x1)
            end
        end
        @printf("   extracted t = %.3f s (record %d)\n", t[j], j); flush(stdout)
    end
    close(io)
end

function task_prod()
    M = build_model3d(PT; PROD3D..., FOIL = :sheet, THERMAL = :hex, MIXING_HEAT = MIX)
    run3d("s4_prod_replay", M; resume = true)
end

"""Symmetry check (decision 4, guide 29.4): the half cell with its mirror plane against the full cell (both rolls) on a
coarse mesh, replay mode to 3700 s (CC discharge, the switch, the rest, the start of the charge): E_cell within 0.1 mV
and T within 0.05 K at every stored time (both images of every half-cell hex compared)."""
function task_symmetry()
    ms = (ds = 0.04, Nz = 4, qz = 2.0, h_edge = 0.0, ntab = 3, ntabz = 2, dx = 0.006, dy = 0.0015)
    t_end = 3700.0
    Mh = build_model3d(PT; ms..., FOIL = :sheet, THERMAL = :hex, MIXING_HEAT = MIX)
    dh = run3d("s4_sym_half", Mh; t_end, resume = true)
    Mf = build_model3d(PT; ms..., FOIL = :sheet, THERMAL = :hex, MIXING_HEAT = MIX, FULL_CELL = true)
    df = run3d("s4_sym_full", Mf; t_end, resume = true)
    sh = read_steps(joinpath(dh, "steps.csv")); sf = read_steps(joinpath(df, "steps.csv"))
    th = num(sh[:t]); tf = num(sf[:t])
    # hex map: each half hex to its two images in the full mesh
    hm, fm = Mh.hex, Mf.hex
    img = [(L3.hex_at(fm, (hm.xb[i] + hm.xb[i+1]) / 2, (hm.yb[j] + hm.yb[j+1]) / 2, (hm.zb[k] + hm.zb[k+1]) / 2),
            L3.hex_at(fm, (hm.xb[i] + hm.xb[i+1]) / 2, 2 * Mh.G.Y0 - (hm.yb[j] + hm.yb[j+1]) / 2, (hm.zb[k] + hm.zb[k+1]) / 2))
           for (i, j, k) in hm.ijk]
    any(x -> x[1] == 0 || x[2] == 0, img) && error("a half-cell hex has no image in the full mesh")
    ioh = open(joinpath(dh, "states.bin")); iof = open(joinpath(df, "states.bin"))
    rows = []
    for r in 1:min(length(th), length(tf))
        uh = read!(ioh, zeros(Mh.n)); uf = read!(iof, zeros(Mf.n))
        abs(th[r] - tf[r]) < 1e-6 && sh[:tag][r] == sf[:tag][r] || continue
        Th = uh[Mh.iT0+1:Mh.iT0+Mh.nT]; Tf = uf[Mf.iT0+1:Mf.iT0+Mf.nT]
        dT = maximum(max(abs(Tf[a] - Th[h]), abs(Tf[b] - Th[h])) for (h, (a, b)) in enumerate(img))
        asym = maximum(abs(Tf[a] - Tf[b]) for (a, b) in img)
        push!(rows, (t = th[r], tag = sh[:tag][r], dE_mV = 1e3 * (uf[Mf.iE] - uh[Mh.iE]), I_full_over_2I_half = uf[Mf.iI] / (2 * uh[Mh.iI]),
                     max_dT_K = dT, max_asym_full_K = asym))
    end
    close(ioh); close(iof)
    write_summary("symmetry_check.csv", rows)
    mdE = maximum(abs(r.dE_mV) for r in rows); mdT = maximum(r.max_dT_K for r in rows)
    open(joinpath(DOC, "symmetry_summary.csv"), "w") do f
        println(f, "states_compared,max_abs_dE_mV,max_dT_K,max_asymmetry_full_K,pass_E_0.1mV,pass_T_0.05K,records_half,records_full")
        println(f, "$(length(rows)),$mdE,$mdT,$(maximum(r.max_asym_full_K for r in rows)),$(mdE <= 0.1),$(mdT <= 0.05),$(length(th)),$(length(tf))")
    end
    @printf("   symmetry: %d states compared, max |ΔE| %.3e mV, max |ΔT| %.3e K (tolerances 0.1 mV, 0.05 K)\n", length(rows), mdE, mdT)
end

"The full cycle in events mode (exact crossings, 500 s rests), on the coarse mesh m1 of the t = 0 study."
function task_events_coarse()
    M = build_model3d(PT; ds = 0.020, Nz = 6, qz = 2.0, h_edge = 0.0, ntab = 3, ntabz = 2, dx = 0.004, dy = 0.001,
                      FOIL = :sheet, THERMAL = :hex, MIXING_HEAT = MIX)
    run3d("s4_m1_events", M; resume = true, protocol = :events)
end

"The full cycle in replay mode on the coarse mesh m1 (the first level of the full-cycle mesh study, N17)."
function task_replay_coarse()
    M = build_model3d(PT; ds = 0.020, Nz = 6, qz = 2.0, h_edge = 0.0, ntab = 3, ntabz = 2, dx = 0.004, dy = 0.001,
                      FOIL = :sheet, THERMAL = :hex, MIXING_HEAT = MIX)
    run3d("s4_m1_replay", M; resume = true)
end

tasks = isempty(ARGS) ? ["geom"] : ARGS
println("== Stage 4: ", now(), "; tasks ", join(tasks, ", "), "; parameters.csv sha256 ", PARAM_SHA[1:12])
nthreads_info()
for t in tasks
    println("-- task $t: ", now()); flush(stdout)
    t == "geom" && task_geom()
    t == "smoke" && task_smoke()
    t == "limit_iso" && task_limit_iso()
    t == "limit_lumped" && task_limit_lumped()
    t == "sigma" && task_sigma()
    t == "prod" && task_prod()
    t == "meshinit" && task_meshinit()
    t == "extract" && task_extract()
    t == "events_coarse" && task_events_coarse()
    t == "symmetry" && task_symmetry()
    t == "replay_coarse" && task_replay_coarse()
end
println("== done ", now())
