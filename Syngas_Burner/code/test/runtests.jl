# Test suite (guide §16.2), run on [workstation] before every commit that changes code (scripts/remote/remote_test.sh).
# Stage 0: the parameter reader, NASA and Fuller evaluation, the mixture relations, the mesh and layout, the flame A readers,
# the derived quantities (G0.1), the cache format. Thresholds come from test/gates.toml.

using Test
using SyngasJet
using SyngasJet: NASA9, nasa_cp_h, nasa_Cp_H_molar, cp_species, h_species, cp_mix, h_mix, T_from_h, cp_ratio,
                 D_binary, D_mix, kays_crawford, Sc_T, Pr_T, mu_turb, molar_mass, mass_to_mole, mole_to_mass, density,
                 element_fractions, bilger_beta, mixture_fraction, z_stoich, fuel_inlet_Y, coflow_inlet_Y,
                 complete_products, bs_Y, bs_h, bs_T, graded, q_from_hmin, cell_volume, area_z, area_r, block,
                 p_idx, uN_idx, vE_idx, T_idx, lk_idx, lw_idx, lY_idx, layout_counts, Layout1D, nunknowns,
                 nasa_checks, comsol_table_checks, bilger_checks, bs_checks, read_csv, split_csv_line, gauss_legendre,
                 I_CO, I_O2, I_CO2, I_H2, I_H2O, I_N2, E_C, E_H, E_O, E_N, NELEMENTS, mesh_id64, params_sha256
using ForwardDiff
using TOML
using SparseArrays, LinearAlgebra, Random

const ROOT = normpath(joinpath(@__DIR__, ".."))
const GATES = TOML.parsefile(joinpath(@__DIR__, "gates.toml"))
const P = read_parameters()
const TH = Thermo(P)
const CH = Chemistry(P, TH.nasa)

@testset "SyngasJet" begin

@testset "CSV and parameters" begin
    @test split_csv_line("a,\"b,c\",d") == ["a", "b,c", "d"]
    @test split_csv_line("x,\"say \"\"hi\"\"\",") == ["x", "say \"hi\"", ""]
    print_status_counts(stdout, P)
    counts = Dict(status_counts(P))
    @test sum(values(counts)) == length(P.rows)
    @test length(P.rows) == 137                       # 121 rows of guide-v1.0 + 3 added in Stage 0 (F0-3, F0-5) + guard_dY (F2-8) + kcap_relax_exp (F3-4), cfl_easy_growth, cfl_easy_iters, cfl_easy_theta (F3-5) + ScT_sens, PrT_sens (Stage 5b) + six kw06_* rows (TURB_MODEL = :wilcox2006, 2026-11-29)
    @test P.D == 4.58e-3 && P.U_jet == 76.0 && P.R_NASA == 8.314510 && P.R_gas == 8.314462618
    @test P.T_ref_formation == 298.15
    # Y_O2_air is derived (Stage-0 gate answer, F1-1): O2/N2 = 21/79 by mole with the model's molar masses, rounded to 3 digits
    MO2, MN2 = TH.nasa.M[I_O2], TH.nasa.M[I_N2]
    @test round(0.21 * MO2 / (0.21 * MO2 + 0.79 * MN2); digits = 3) == P.Y_O2_air
    @test SyngasJet.param_row(P, :Y_O2_air).status == "derived"
    # overrides: numerics only
    Po = read_parameters(; overrides = Dict(:smoothmin_n => 64.0))
    @test Po.smoothmin_n == 64.0 && Po.EDM_A == P.EDM_A
    @test_throws ErrorException read_parameters(; overrides = Dict(:EDM_A => 5.0))
    @test_throws ErrorException read_parameters(; overrides = Dict(:no_such_row => 1.0))
    @test length(P.sha256) == 64 && P.sha256 == params_sha256()
    # switches
    sw0 = resolve_switches(0, Dict{String,Any}())
    @test sw0.REACTIONS === :not_applicable && sw0.WF_FORM === :blended && sw0.WALL_TREATMENT === :wallfunction
    @test_throws ErrorException resolve_switches(2, Dict{String,Any}())                       # REACTIONS, ENERGY required
    @test_throws ErrorException resolve_switches(2, Dict{String,Any}("REACTIONS" => "off"))
    sw2 = resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen"))
    @test sw2.REACTIONS === :off && sw2.ENERGY === :frozen && sw2.COFLOW_O2 === :reference
    @test_throws ErrorException resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen",
                                                                     "RADIATION" => "optically_thin"))   # not built
    @test_throws ErrorException resolve_switches(0, Dict{String,Any}("NO_SUCH" => "x"))
    run = read_run(joinpath(ROOT, "runs", "stage0_default.toml"))
    @test run.stage == 0 && run.name == "default"
end

@testset "NASA thermodynamics (G0.2)" begin
    g = GATES["G0_2"]
    Ts = vcat(g["ad_test_T"], collect(200.0:50.0:6000.0))
    nc = nasa_checks(TH, Ts)
    @test maximum(r.rel for r in nc.ad) <= g["ad_rel_tol"]
    @test maximum(r.rel_mass for r in nc.ad) <= g["ad_rel_tol"]
    for r in nc.hf
        if String(r.species) in g["dHf_rel_species"]
            @test r.reldiff <= g["dHf_rel_tol"]
        else
            @test r.absdiff <= g["dHf_abs_tol_Jmol"]
        end
    end
    for r in nc.jumps
        println("  jump at $(r.Tmid) K, $(r.species): cp $(r.cp_rel), h $(r.h_rel), s $(r.s_rel)")
        @test isfinite(r.cp_rel) && isfinite(r.h_rel) && isfinite(r.s_rel)
    end
    @test_throws DomainError nasa_cp_h(TH.nasa, 1, 199.0)
    @test_throws DomainError nasa_cp_h(TH.nasa, 1, 6001.0)
    # T(h) inversion round trip and AD through it
    Yf = fuel_inlet_Y(P, CH)
    for T in (292.0, 800.0, 999.9999999, 1000.0, 1000.0000001, 1500.0, 2242.0, 3000.0)
        h = h_mix(TH, Yf, T)
        Tb, it = T_from_h(TH, P, Yf, h)
        @test abs(Tb - T) <= 2e-6                                       # the 1000 K gap bounds the error (F0-7)
        abs(T - 1000) > 1e-3 && @test abs(Tb - T) <= 1e-11 * T
        @test it <= P.Th_maxit
    end
    dTdh = ForwardDiff.derivative(h -> T_from_h(TH, P, Yf, h)[1], h_mix(TH, Yf, 1200.0))
    @test isapprox(dTdh, 1 / cp_mix(TH, Yf, 1200.0); rtol = 1e-10)
end

@testset "PROPS_CP = :comsol_ratio (diagnostic)" begin
    thc = with_mode(TH, :comsol_ratio)
    cc = comsol_table_checks(P, TH)
    @test cc.exact && cc.n == 6
    for s in 1:NSPECIES
        # the ratio reproduces the reference's table at its two temperatures
        @test isapprox(cp_species(thc, s, TH.ratio_T[1]) * TH.nasa.M[s], TH.comsol_cp[s][1]; rtol = 1e-13)
        @test isapprox(cp_species(thc, s, TH.ratio_T[2]) * TH.nasa.M[s], TH.comsol_cp[s][2]; rtol = 1e-13)
        @test h_species(thc, s, P.T_ref_formation) == h_species(TH, s, P.T_ref_formation)
        # dh/dT of the quadrature matches c_p^C away from the kinks (quadrature accuracy)
        for T in (250.0, 650.0, 1500.0, 2500.0)
            d = ForwardDiff.derivative(t -> h_species(thc, s, t), T)
            @test isapprox(d, cp_species(thc, s, T); rtol = 1e-9)
        end
    end
    x, w = gauss_legendre(8)
    @test isapprox(sum(w), 2.0; rtol = 1e-14) && isapprox(sum(w .* x .^ 14), 2 / 15; rtol = 1e-12)
end

@testset "transport closures" begin
    tr = Transport(P, TH.nasa)
    for i in 1:NSPECIES, k in 1:NSPECIES
        i == k && continue
        @test D_binary(tr, i, k, 1000.0) == D_binary(tr, k, i, 1000.0)
    end
    # magnitudes quoted in guide §5.3 (derived with these volumes): D(H2–N2) = 7.3e-5 at 292 K, D(O2–N2) = 2.0e-5
    @test round(D_binary(tr, I_H2, I_N2, 292.0); sigdigits = 2) == 7.3e-5
    @test round(D_binary(tr, I_O2, I_N2, 292.0); sigdigits = 2) == 2.0e-5
    @test round(D_binary(tr, I_H2, I_N2, 2000.0); sigdigits = 2) == 2.1e-3
    Yf = fuel_inlet_Y(P, CH); xf = mass_to_mole(CH, Yf)
    Dm = D_mix(tr, Yf, xf, P.T0)
    @test all(>(0), Dm)
    @test round(Dm[I_H2]; sigdigits = 2) == 1.0e-4                     # §5.3: D_H2^m = 1.0e-4 in the fuel at 292 K
    rhoF = density(P, CH, Yf, P.T0)
    @test round(P.mu_mix / (rhoF * Dm[I_H2]); sigdigits = 2) == 0.12    # Sc_H2 = 0.12
    # Kays–Crawford: limits and accuracy against BigFloat over Pe ∈ [1e-3, 1e6]
    @test isapprox(kays_crawford(1e-8, 0.85, 0.3), 1.7; rtol = 1e-6)
    @test isapprox(kays_crawford(1e6, 0.85, 0.3), 0.85; rtol = 1e-5)
    kc_big(Pe) = (c = big(0.3) * Pe; s = sqrt(big(0.85));
                  inv(1 / (2 * big(0.85)) + c / s - c^2 * (-expm1(-1 / (c * s)))))
    errmax = maximum(abs(kays_crawford(Pe, 0.85, 0.3) - Float64(kc_big(big(Pe)))) / Float64(kc_big(big(Pe)))
                     for Pe in exp10.(range(-3, 6; length = 400)))
    println("  Kays–Crawford, max relative error against BigFloat over Pe ∈ [1e-3, 1e6]: ", errmax)
    @test errmax <= 1e-10
    @test Sc_T(tr, :constant, 1e-3, 1.0, 1e-5) == P.ScT_inf
    @test Pr_T(tr, :constant, 1e-3, 1000.0) == P.PrT_inf
    @test mu_turb(1.2, 2.0, 4.0) == 0.6
    # derivative finite at a large Pe (AD-safety)
    @test isfinite(ForwardDiff.derivative(p -> kays_crawford(p, 0.85, 0.3), 1e5))
end

@testset "mixture, Bilger, Burke–Schumann (G0.4, G0.5)" begin
    # atomic weights imply the molar masses (§5.5: element balances close to round-off)
    for s in 1:NSPECIES
        @test isapprox(sum(CH.a[e, s] * CH.W[e] for e in 1:NELEMENTS), CH.M[s]; rtol = 1e-14)
    end
    # reactions are element-balanced
    for j in axes(CH.nu, 2), e in 1:NELEMENTS
        @test sum(CH.a[e, s] * CH.nu[s, j] for s in 1:NSPECIES) == 0
    end
    Yf = fuel_inlet_Y(P, CH)
    @test sum(Yf) ≈ 1 atol = 1e-15
    @test Yf[I_O2] == P.Y_trace && Yf[I_CO2] == P.Y_trace && Yf[I_H2O] == P.Y_trace
    @test mole_to_mass(CH, mass_to_mole(CH, Yf)) ≈ Yf rtol = 1e-14
    g4 = GATES["G0_4"]
    bc = bilger_checks(P, CH)
    _, dref = SyngasJet.read_derived_csv(P)
    for tag in ("ref", "air")
        @test abs(bc["Z_fuel_$tag"] - 1) <= g4["tol"]
        @test abs(bc["Z_coflow_$tag"]) <= g4["tol"]
    end
    @test abs(bc["Z_st_ref"] - dref[g4["Z_st_ref_row"]].value) <= g4["tol"]
    @test abs(bc["Z_st_air"] - dref[g4["Z_st_air_row"]].value) <= g4["tol"]
    @test round(bc["Z_st_TNF_table2"]; digits = 4) == parse(Float64, g4["TNF_Z_st_table2_shown"])
    g5 = GATES["G0_5"]
    for (o2, shown) in ((:reference, g5["T_ad_ref_shown"]), (:air, g5["T_ad_air_shown"]))
        bs = BurkeSchumann(CH, TH, Yf, coflow_inlet_Y(P; o2 = o2), P.T0)
        r = bs_checks(P, TH, CH, bs, GATES["G0_1"]["bs_grid_n"])
        @test r.elem_err <= g5["tol"]
        @test r.sum_err <= g5["tol"]
        @test abs(r.O2_at_Zst) <= g5["tol"]
        @test r.max_at_Zst && r.dTdZ_left > 0 && r.dTdZ_right < 0
        @test round(r.Tad; digits = 1) == parse(Float64, shown)
    end
    # mass fractions of a complete-products state conserve elements
    Ymix = 0.3 .* Yf .+ 0.7 .* coflow_inlet_Y(P)
    @test element_fractions(CH, complete_products(CH, Ymix)) ≈ element_fractions(CH, Ymix) rtol = 1e-13
end

@testset "graded lines and meshes (G0.6)" begin
    for fine in (:right, :left), (N, q) in ((20, 4.0), (200, 250.0), (7, 3.0))
        f = graded(N, 0.37; q = q, fine = fine)
        w = diff(f)
        @test length(f) == N + 1 && f[1] == 0.0 && f[end] == 0.37 && all(w .> 0)
        @test isapprox(maximum(w) / minimum(w), q; rtol = 1e-10)       # widths are differences of faces (round-off)
        @test fine === :right ? argmin(w) == N : argmin(w) == 1
    end
    f = graded(20, 0.88e-3; q = 8.0, fine = :both); w = diff(f)
    @test isapprox(w[1], w[end]; rtol = 1e-12) && isapprox(maximum(w) / minimum(w), 8.0; rtol = 1e-12) && f[end] == 0.88e-3
    @test isapprox(f[11], 0.44e-3; rtol = 1e-15)
    # q from h_min (rule N17)
    for (N, L, h, fine) in ((48, 2.29e-3, 4e-6, :right), (40, 0.88e-3, 4e-6, :both), (240, 0.5496, 4e-6, :left))
        q = q_from_hmin(N, L, h, fine)
        @test isapprox(minimum(diff(graded(N, L; q = q, fine = fine))), h; rtol = 1e-12)
    end
    g6 = GATES["G0_6"]
    for (id, nexp) in g6["fluid_cells"]
        id == "M0x4" && continue                                 # large; checked by run_stage0.jl
        m = build_mesh(P, id)
        c = mesh_checks(m)
        @test c.nfluid == nexp
        @test c.vol_relerr <= g6["volume_rel_tol"]
        @test c.walls_on_gridlines && c.increasing
        @test c.isolated == 0 && c.max_walls_per_cell <= 1
        Nj, Nl, Nc = block(m, :jet).N, block(m, :lip).N, block(m, :coflow).N
        Np, Nd = block(m, :pipe).N, block(m, :downstream).N
        k = c.kinds
        @test k[:fuel_inlet] == Nj && k[:coflow_inlet] == Nc && k[:outlet] == m.nr
        @test k[:axis] == m.nz && k[:slip] == m.nz
        @test k[:wall_inner] == Np && k[:wall_outer] == Np && k[:wall_liptop] == Nl
        # layouts: decode round trip, counts
        for has_T in (false, true)
            ly = Layout(m; has_T = has_T)
            @test ly.ncell == nexp
            cnt = layout_counts(ly)
            @test cnt.u == count(==(:interior), m.zkind) + m.nr       # interior axial faces + outlet faces
            @test cnt.v == count(==(:interior), m.rkind)
            @test ly.N == ly.ncell * (8 + has_T) + cnt.u + cnt.v
            for c in (1, ly.ncell ÷ 2, ly.ncell)
                i, j = ly.cell_i[c], ly.cell_j[c]
                @test decode(ly, p_idx(ly, c)) == (i, j, :p)
                @test decode(ly, lk_idx(ly, c)) == (i, j, :lk)
                @test decode(ly, lw_idx(ly, c)) == (i, j, :lw)
                @test decode(ly, lY_idx(ly, c, 5)) == (i, j, :lY_H2O)
                uN_idx(ly, c) > 0 && @test decode(ly, uN_idx(ly, c)) == (i, j, :u)
                vE_idx(ly, c) > 0 && @test decode(ly, vE_idx(ly, c)) == (i, j, :v)
                has_T && @test decode(ly, T_idx(ly, c)) == (i, j, :T)
            end
            if id == "T12x16"            # every unknown decodes, in order
                fields = [decode(ly, k) for k in 1:ly.N]
                @test length(unique(fields)) == ly.N
            end
        end
    end
    l1 = Layout1D(20)
    @test nunknowns(l1) == 61 && SyngasJet.G1_idx(l1) == 61 && SyngasJet.lw1_idx(l1, 20) == 60
end

@testset "flame A data (G0.8 row counts)" begin
    files = read_flameA(P)
    want = GATES["G0_8"]["rows"]
    @test Set(f.name for f in files) == Set(keys(want))
    for f in files
        @test size(f.data, 1) == want[f.name]
        @test all(isfinite, f.data)
        @test f.z ≈ P.Lpipe .+ f.z_exp
        @test f.statistic === (startswith(f.name, "favre") ? :favre : :reynolds)
    end
    cl = only(filter(f -> f.name == "favre_centerline", files))
    @test isapprox(cl.z_exp[1] / P.D, 20.0; rtol = 1e-3) && isapprox(cl.z_exp[end] / P.D, 75.0; rtol = 1e-3)
end

@testset "derived quantities (G0.1)" begin
    g = GATES["G0_1"]
    rows = derived_check(P; rel_tol = g["rel_tol"], abs_tol = g["abs_tol"], abs_below = g["abs_below"],
                         bs_grid_n = g["bs_grid_n"])
    for r in rows
        r.pass || println("  G0.1 FAIL: $(r.name): csv $(r.csv) julia $(r.julia) rel $(r.reldiff)")
        @test r.pass
    end
    println("  G0.1: $(count(r -> r.pass, rows)) of $(length(rows)) rows pass; worst relative difference ",
            maximum(r.reldiff for r in rows if !occursin("abs", r.criterion)))
end

@testset "cache format" begin
    dir = mktempdir()
    u = randn(1000)
    fn = save_state!(dir, "t.bin", u; stage = 2, mesh_id = mesh_id64("0123456789abcdef0123"), ptc_step = 7, cfl = 3.5, mu = 1e-3)
    v, h = load_state(fn)
    @test v == u && h.stage == 2 && h.ptc_step == 7 && h.cfl == 3.5 && h.mu == 1e-3 && h.N == 1000
    @test filesize(fn) == 48 + 8 * 1000
end

@testset "Stage 1: wall functions (§14.3 task 2)" begin
    ko = KOmega(P)
    @test isapprox(ko.CR, P.wf_CR; rtol = 1e-15)
    rho, mu = 0.8436, P.mu_mix
    g = GATES["wallfunction_unit"]
    for form in (:blended, :log)
        # τ_w reproduces Reichardt's law on a uniform row (k set so that u_k = u_τ)
        for (utau, yp) in ((4.17, 9.24), (4.17, 4.64), (1.0, 0.3), (2.0, 150.0))
            yP = yp * mu / (rho * utau)
            k = utau^2 / sqrt(ko.beta0s)
            upar = utau * reichardt(ko, yp)
            wf = wall_function(ko, form, rho, k, upar, yP, mu)
            @test isapprox(wf.tau_w, rho * utau^2; rtol = 1e-13)
            @test isapprox(wf.yplus, yp; rtol = 1e-13)
        end
        # finite values and AD derivatives at u_par = 0 and at k = 1e-10
        for (k, upar) in ((1e-10, 1.0), (10.0, 0.0), (g["k_small"], 0.0))
            f(x) = (wf = wall_function(ko, form, rho, x[1], x[2], 2.6e-5, mu);
                    [wf.tau_w, wf.omega_wf, wall_production(ko, form, wf, rho * x[1] / 1e4, mu, rho, 2.6e-5)])
            v = f([k, upar]); J = ForwardDiff.jacobian(f, [k, upar])
            @test all(isfinite, v) && all(isfinite, J)
        end
    end
    # :blended limits: ω_wf → ω_log for y+ ≥ 100 and → ω_vis for y+ ≤ 1 within 1 %; P_wf → |τ_w| u_τ/(κ y_P) for
    # μ_T = ρ κ u_τ y_P only where μ_T ≫ μ: the ratio is (μ_T/(μ + μ_T))² exactly, within 1 % from y+ ≈ 490 (finding F1-2)
    utau = 4.17
    for yp in (100.0, 300.0, 1000.0, 1.0, 0.5, 0.1)
        yP = yp * mu / (rho * utau); k = utau^2 / sqrt(ko.beta0s)
        wf = wall_function(ko, :blended, rho, k, utau * reichardt(ko, yp), yP, mu)
        if yp >= g["yplus_log"]
            @test abs(wf.omega_wf / wf.omega_log - 1) <= g["rel_tol"]
        else
            @test abs(wf.omega_wf / wf.omega_vis - 1) <= g["rel_tol"]
        end
        muT = rho * ko.kappa * utau * yP
        Pwf = wall_production(ko, :blended, wf, muT, mu, rho, yP)
        Plog = abs(wf.tau_w) * utau / (ko.kappa * yP)
        @test isapprox(Pwf / Plog, (muT / (mu + muT))^2; rtol = 1e-12)
        yp >= 500 && @test abs(Pwf / Plog - 1) <= g["rel_tol"]
    end
end

@testset "Stage 1: persistent LU, MMS, AD, a pipe solve" begin
    # §11.10 step 1
    A = sprand(MersenneTwister(3), 60, 60, 0.08) + 10I
    b = randn(MersenneTwister(4), 60)
    plu = AffineLU()
    x1, ok1 = factor_solve!(plu, A, b); x2, ok2 = factor_solve!(plu, A, b); x3 = resolve(plu, b)
    @test ok1 && ok2 && plu.n_symbolic == 1 && plu.n_numeric == 1 && x1 ≈ A \ b && x3 == x1
    # the :pardiso backend (O-24): the same solution, Pardiso's analysis reused, GMRES to its tolerance, no fallback
    plp = AffineLU(:pardiso)
    y1, okp1 = factor_solve!(plp, A, b); y2, okp2 = factor_solve!(plp, A, b); y3 = resolve(plp, b)
    @test okp1 && okp2 && plp.n_symbolic == 1 && plp.n_numeric == 1 && plp.n_fallback == 0 && plp.live === :pardiso
    @test maximum(abs, y1 - A \ b) <= 1e-10 * maximum(abs, A \ b) && maximum(abs, y3 - y1) <= 1e-10 * maximum(abs, y1)
    @test plp.last_linres <= 1e-10
    SyngasJet.release!(plp); SyngasJet.release!(plu)
    @test plp.ps === nothing && plu.F === nothing
    @test_throws ErrorException AffineLU(:superlu)
    # G1.3: MMS order 2 ± 0.1 on the finest pair, uniform and graded
    for q in (1.0, 4.0)
        e = [pipe_mms(N, P.D / 2, P.mu_mix, P.U_jet; q = q)[4] for N in (16, 32, 64, 128)]
        p = log(e[3] / e[4]) / log(2)
        println("  MMS q = $q: L∞ errors $e, finest order $p")
        @test abs(p - GATES["G1_3"]["order"]) <= GATES["G1_3"]["order_tol"]
    end
    # a pipe solve on M0 (the default case); the balances G1.1, G1.2 and the final Newton iterations G1.9
    m = build_mesh(P, "M0")
    sw = resolve_switches(1, Dict{String,Any}())
    rhoF = SyngasJet.density(P, CH, fuel_inlet_Y(P, CH), P.T0)
    pb = PipeProblem(P, m, sw; rho = rhoF, mu = P.mu_mix)
    u0, _ = pipe_initial(pb)
    dir = mktempdir()
    u, hist, status, final = ptc_solve!(pb, copy(u0), P; outdir = dir, label = "test M0", io = devnull, cfl0 = P.cfl0)
    @test status === :converged
    d = pipe_diagnostics(pb, u; yplus_lo = 30.0, yplus_hi_frac = 0.2)
    println("  test M0 pipe: $(count(h -> h.accepted, hist)) pseudo-steps, final $(final.iterations) it; f = $(d.f), U_c/U_b = $(d.Uc_over_Ub), " *
            "momentum budget $(d.momentum_budget_rel), bulk $(d.bulk_rel)")
    @test d.momentum_budget_rel <= GATES["G1_1"]["rel_tol"]
    @test d.bulk_rel <= GATES["G1_2"]["rel_tol"]
    @test final.iterations <= GATES["G1_9"]["newton_final_max_iter"]
    @test isfile(joinpath(dir, "steady.bin")) && isfile(joinpath(dir, "ptc", "n00001.bin"))
    us, h = load_state(joinpath(dir, "steady.bin"))
    @test us == u && h.stage == 1
    # AD against central differences at the converged state, perturbed (guide §9.4: "at a mild converged state"; at the
    # constructed initial state the wall cell's ω row is dominated by the penalty term and the central difference itself
    # loses digits by round-off, finding F2-1)
    up = u .* (1 .+ 1e-3 .* randn(MersenneTwister(5), length(u)))
    for pseudo in (false, true)
        pseudo && SyngasJet.ptc_on!(pb, u, 1.0)
        fr = (F, x) -> SyngasJet.residual!(pb, F, x; pseudo = pseudo)
        J = Matrix(SyngasJet.DenseADJacobian(fr, length(up))(up))
        w, _ = SyngasJet.ad_spot_check(fr, J, up; h_rel = P.fd_spot_h, h_log = P.fd_spot_h,
                                       is_log = j -> SyngasJet.is_log_unknown(pb, j), columns = 1:length(up))
        @test w <= P.fd_spot_tol
        SyngasJet.ptc_off!(pb)
    end
    # WALL_TREATMENT = :integrate (the 1D wall-resolved check): AD against central differences, a converged solve, balances
    swi = resolve_switches(1, Dict{String,Any}("WALL_TREATMENT" => "integrate"))
    Pi = read_parameters(; overrides = Dict(:cfl0 => 100.0, :max_iter_ptc => 40.0, :omega_wall_factor => 10.0))
    rfi = graded(48, P.D / 2; q = SyngasJet.q_from_hmin(48, P.D / 2, 4e-6, :right), fine = :right)
    pbi = PipeProblem(Pi, rfi, swi; rho = rhoF, mu = P.mu_mix, id = "W48")
    ui0, _ = SyngasJet.pipe_initial_wallresolved(pbi)
    ui, hi, sti, fi = ptc_solve!(pbi, copy(ui0), Pi; outdir = mktempdir(), label = "test W48", io = devnull, cfl0 = Pi.cfl0)
    @test sti === :converged
    # AD of the :integrate wall terms against central differences, on the M0 jet block (wall cell 26 µm): on W48 the wall
    # cell's ω ≈ 1e9 s⁻¹ makes the central difference itself round-off limited (its error falls as 1/h; finding F2-1)
    pbm = PipeProblem(Pi, build_mesh(P, "M0"), swi; rho = rhoF, mu = P.mu_mix)
    um0, _ = SyngasJet.pipe_initial_wallresolved(pbm)
    upi = um0 .* (1 .+ 1e-3 .* randn(MersenneTwister(6), length(um0)))
    fri = (F, x) -> SyngasJet.residual!(pbm, F, x; pseudo = false)
    Ji = Matrix(SyngasJet.DenseADJacobian(fri, length(upi))(upi))
    wi, _ = SyngasJet.ad_spot_check(fri, Ji, upi; h_rel = P.fd_spot_h, h_log = P.fd_spot_h,
                                    is_log = j -> SyngasJet.is_log_unknown(pbm, j), columns = 1:length(upi))
    println("  AD check of the :integrate wall terms on M0: $wi")
    @test wi <= P.fd_spot_tol
    di = pipe_diagnostics(pbi, ui; yplus_lo = 30.0, yplus_hi_frac = 0.2)
    println("  test W48 (:integrate): f = $(di.f), U_c/U_b = $(di.Uc_over_Ub), first y+ $(di.yplus[end])")
    @test di.yplus[end] <= GATES["G1_5"]["yplus_max"]
    @test di.momentum_budget_rel <= GATES["G1_1"]["rel_tol"] && di.bulk_rel <= GATES["G1_2"]["rel_tol"]
    @test_throws ErrorException read_parameters(; overrides = Dict(:kw_alpha => 0.5))      # physical rows stay refused
    # richardson and observed order helpers
    @test richardson2(1.0, 1.1, 2.0, 1.0).yinf ≈ 1.2
    @test isapprox(observed_order(1.0 + 0.25, 1.0 + 1.0, 1.0 + 4.0, 2.0, 2.0), 2.0; rtol = 1e-10)
end

@testset "Stage 2: exact identities, sparse AD against dense AD (T12x16)" begin
    m = build_mesh(P, "T12x16")
    ij = m.range[:jet]; R = P.D / 2
    prof = (P.U_jet .* 1.22 .* (1 .- m.rc[ij] ./ R) .^ (1 / 7), fill(21.66, length(ij)), fill(5.3e4, length(ij)))
    Yo = coflow_inlet_Y(P); ko = SyngasJet.KOmega(P)
    kcf = 1.5 * (P.I_T_cf * P.U_cf)^2; wcf = sqrt(kcf) / (ko.beta0s^(1 / 4) * P.L_T_cf)
    sws(extra...) = resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen", extra...))
    @test sws().SPECIES_VAR === :y && resolve_switches(3, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "frozen")).SPECIES_VAR === :log
    for spv in ("y", "log")                             # F2-8: the species in Y (Stage 2) and in ln Y (the guide's §3.6)
        sw2 = sws("SPECIES_VAR" => spv); sw2a = sws("SPECIES_VAR" => spv, "TKE_IN_STRESS" => "off")
        # (a) uniform flow without the pipe
        jpa = JetProblem(P, "T12x16", sw2a; no_pipe = true, inlet_data = prof, inlet_override = (u = P.U_cf, Y = Yo, k = kcf, w = wcf))
        ua = zeros(jpa.ly.N); lya = jpa.ly
        for c in 1:jpa.nc
            SyngasJet.uN_idx(lya, c) > 0 && (ua[SyngasJet.uN_idx(lya, c)] = P.U_cf)
            ua[SyngasJet.lk_idx(lya, c)] = log(kcf); ua[SyngasJet.lw_idx(lya, c)] = log(wcf)
            for q in 1:NSOLVED
                ua[SyngasJet.lY_idx(lya, c, q)] = SyngasJet.yunk(jpa, Yo[q])
            end
        end
        ea = SyngasJet.identity_residuals(jpa, ua, :a)
        println("  [$spv] identity (a), T12x16 without the pipe: $ea")
        @test ea <= GATES["G2_1"]["rel_tol"]
        # (b) a uniform composition with an arbitrary velocity field (the pipe present)
        Ys = 0.5 .* fuel_inlet_Y(P, CH) .+ 0.5 .* Yo
        jpb = JetProblem(P, "T12x16", sw2; inlet_data = prof, inlet_override = (u = nothing, Y = Ys, k = kcf, w = wcf))
        rng = MersenneTwister(7)
        ub = jet_initial(jpb); lyb = jpb.ly
        for c in 1:jpb.nc
            SyngasJet.uN_idx(lyb, c) > 0 && (ub[SyngasJet.uN_idx(lyb, c)] = 30 * randn(rng))
            SyngasJet.vE_idx(lyb, c) > 0 && (ub[SyngasJet.vE_idx(lyb, c)] = 3 * randn(rng))
            ub[SyngasJet.p_idx(lyb, c)] = 100 * randn(rng)
            ub[SyngasJet.lk_idx(lyb, c)] += randn(rng); ub[SyngasJet.lw_idx(lyb, c)] += randn(rng)
            for q in 1:NSOLVED
                ub[SyngasJet.lY_idx(lyb, c, q)] = SyngasJet.yunk(jpb, Ys[q])
            end
        end
        for conv in (:upwind1, :vanalbada)
            jpb.convection = conv
            eb = SyngasJet.identity_residuals(jpb, ub, :b; Ystar = Ys)
            println("  [$spv] identity (b), T12x16, $conv: $eb")
            @test eb <= GATES["G2_1"]["rel_tol"]
        end
        # (d) element telescoping at an arbitrary state (with :y it holds small negative mass fractions: properties stay defined)
        jpd = JetProblem(P, "T12x16", sw2; inlet_data = prof)
        ud = jet_initial(jpd) .* (1 .+ 0.05 .* randn(MersenneTwister(8), jpd.ly.N)) .+ 0.01 .* randn(MersenneTwister(9), jpd.ly.N)
        ed = SyngasJet.identity_residuals(jpd, ud, :d)
        println("  [$spv] identity (d), T12x16: $ed (smallest Y in the state: $(minimum(SyngasJet.cell_states(jpd, ud).Y)))")
        @test ed <= GATES["G2_1"]["rel_tol"]
        # G2.3: the sparse colored AD Jacobian equals the dense AD Jacobian, and the pattern holds every dense nonzero, at three states
        J = SparseADJacobian(jpd)
        println("  [$spv] sparse AD on T12x16: $(J.ncolors) colours, nnz $(nnz(J.pattern)) of $(jpd.ly.N)^2")
        for (k, us) in enumerate((jet_initial(jpd), ud, jet_initial(jpd) .* (1 .+ 0.05 .* randn(MersenneTwister(10), jpd.ly.N))))
            for pseudo in (false, true)
                pseudo ? SyngasJet.ptc_on!(jpd, us, 1.0) : SyngasJet.ptc_off!(jpd)
                Js = Matrix(J(us))
                Jd = ForwardDiff.jacobian((F, x) -> SyngasJet.residual!(jpd, F, x), zeros(jpd.ly.N), us)
                inpat = all(Jd[i, j] == 0 || J.pattern[i, j] != 0 for i in axes(Jd, 1), j in axes(Jd, 2))
                dif = maximum(abs.(Js .- Jd)) / maximum(abs.(Jd))
                k == 1 && !pseudo && println("  [$spv] dense vs sparse at state $k: max diff $(dif), pattern holds every dense nonzero: $inpat")
                @test inpat
                @test dif <= 1e-12
            end
        end
        # the :pardiso backend with the row swap on a Stage-2 pseudo-time Jacobian (the default since 2026-11-19): UMFPACK's
        # solution of a Newton step, no fallback
        SyngasJet.ptc_on!(jpd, ud, 3.0)
        J2 = J(ud); b2 = zeros(jpd.ly.N); SyngasJet.residual!(jpd, b2, ud); b2 .*= -1
        pu2 = AffineLU(:umfpack); pp2 = AffineLU(:pardiso); pp2.rp = SyngasJet.static_pivot_rows(jpd)
        xu2, oku2 = factor_solve!(pu2, J2, b2); xp2, okp2 = factor_solve!(pp2, J2, b2)
        d2 = maximum(abs, xp2 - xu2) / maximum(abs, xu2)
        println("  [$spv] linear solver, Stage 2 T12x16: Pardiso + GMRES ($(pp2.last_gmres) iterations, fallbacks $(pp2.n_fallback)) against UMFPACK: $d2")
        # the answer is UMFPACK's either way; in the production form (species in Y, F2-8) without the fallback. In the ln Y form,
        # at this random state, GMRES did not converge with Pardiso's factors and the fallback to UMFPACK answered (test run
        # 20261119-default): the reason the fallback exists
        @test oku2 && okp2 && d2 <= 1e-8
        spv == "y" && @test pp2.n_fallback == 0 && pp2.live === :pardiso && pp2.last_gmres <= 5
        SyngasJet.release!(pu2); SyngasJet.release!(pp2); SyngasJet.ptc_off!(jpd)
        SyngasJet.ptc_off!(jpd)
        # prolongation by overlap onto the same mesh is the identity (a state with every Y ≥ Y_trace, the floor of initial states, §3.6)
        upd = copy(ud)
        for c in 1:jpd.nc, q in 1:NSOLVED
            k = SyngasJet.lY_idx(jpd.ly, c, q); upd[k] = SyngasJet.yunk(jpd, max(SyngasJet.yval(jpd, upd[k]), P.Y_trace))
        end
        upr = prolong(jpd, upd, jpd)
        dpr = maximum(abs.(upr .- upd) ./ max.(abs.(upd), 1.0))
        println("  [$spv] same-mesh prolongation: max relative change $dpr")
        @test dpr <= 1e-12
        if spv == "y"                                   # F2-8: the Y step guard |ΔY_i| ≤ ΔY_max; no update map, no rescaling
            dY = zeros(jpd.ly.N); dY[SyngasJet.lY_idx(jpd.ly, 3, 1)] = 5 * P.guard_dY
            @test SyngasJet.step_guard(jpd, dY, jet_initial(jpd))[1] ≈ 0.2
            @test SyngasJet.step_retraction(jpd) === nothing && SyngasJet.correction_rescale(jpd) === nothing
            @test !SyngasJet.has_local_dtau(jpd)
        end
    end
    # F2-5: the outlet flux split carries ṁ in total, the cell value out with ṁ⁺ ≥ 0 and the ambient value in with ṁ⁻ ≤ 0
    for mf in (-3.0, -1e-6, 0.0, 1e-6, 2.5)
        @test isapprox(SyngasJet.split_flux(mf, 1e-3, 1.0, 1.0), mf; atol = 1e-15 * max(abs(mf), 1e-3))
        @test SyngasJet.split_flux(mf, 1e-3, 1.0, 0.0) >= 0 && SyngasJet.split_flux(mf, 1e-3, 0.0, 1.0) <= 0
    end
    # F2-4 and F2-6 (path devices for SPECIES_VAR = :log, off by default): the trace update map and the per-cell factors
    jpl = JetProblem(P, "T12x16", sws("SPECIES_VAR" => "log", "TRACE_UPDATE" => "log1p", "LOCAL_DTAU" => "factors"); inlet_data = prof)
    @test SyngasJet.step_retraction(JetProblem(P, "T12x16", sws("SPECIES_VAR" => "log"); inlet_data = prof)) === nothing
    ud = jet_initial(jpl) .* (1 .+ 0.05 .* randn(MersenneTwister(8), jpl.ly.N)) .+ 0.01 .* randn(MersenneTwister(9), jpl.ly.N)
    rt = SyngasJet.step_retraction(jpl)
    kt = SyngasJet.lY_idx(jpl.ly, 1, 2)                 # O₂ on the axis at the fuel inlet: a trace
    ut = copy(ud); ut[kt] = log(P.Y_trace)
    dut = 1e-3 .* randn(MersenneTwister(11), jpl.ly.N); dut[kt] = 1e17
    utr = rt(similar(ut), ut, dut, 0.5)
    @test isapprox(exp(utr[kt]), P.Y_trace * (1 + 0.5e17); rtol = 1e-12)
    isYk = falses(jpl.ly.N)
    for c in 1:jpl.nc, q in 1:NSOLVED
        isYk[SyngasJet.lY_idx(jpl.ly, c, q)] = true
    end
    @test all(utr[j] == ut[j] + 0.5 * dut[j] for j in eachindex(ut) if !(isYk[j] && ut[j] < log(P.guard_Yguard)))
    dut[kt] = -1e17                                     # a falling trace: Y/(1 + α|Δℓ|), positive
    utr = rt(similar(ut), ut, dut, 0.5)
    @test isapprox(exp(utr[kt]), P.Y_trace / (1 + 0.5e17); rtol = 1e-12)
    @test SyngasJet.step_guard(jpl, dut, ut)[1] > 1e-3
    dut[kt] = 1e17
    @test SyngasJet.step_guard(jpl, dut, ut)[1] > 1e-3
    @test SyngasJet.has_local_dtau(jpl)
    @test SyngasJet.local_dtau_iterate(jpl)                 # :factors: also from the rejected iterate (the Stage-4 adjustment)
    jpls = JetProblem(P, "T12x16", sws("SPECIES_VAR" => "log", "TRACE_UPDATE" => "log1p", "LOCAL_DTAU" => "factors_start"); inlet_data = prof)
    @test SyngasJet.has_local_dtau(jpls) && !SyngasJet.local_dtau_iterate(jpls)
    dut[SyngasJet.lw_idx(jpl.ly, 5)] = 10.0              # ω of cell 5: five times the guard limit
    ff = SyngasJet.local_dtau_factor(jpl, dut, ut)
    @test all(0 .< ff .<= 1) && ff[5] ≈ 0.2
    @test SyngasJet.local_dtau_factor(jpl, zeros(jpl.ly.N), ut) == ones(jpl.nc)
    # §7.4 step 3: θ_lim = 0 reproduces :upwind1 and θ_lim = 1 the limited scheme, bit for bit
    jv = JetProblem(P, "T12x16", sws(); inlet_data = prof); ju = JetProblem(P, "T12x16", sws("CONVECTION" => "upwind1"); inlet_data = prof)
    uv = jet_initial(jv) .* (1 .+ 0.05 .* randn(MersenneTwister(12), jv.ly.N))
    F1 = zeros(jv.ly.N); F0 = zeros(jv.ly.N); Fu = zeros(jv.ly.N)
    SyngasJet.residual!(jv, F1, uv); SyngasJet.residual!(ju, Fu, uv)
    jv.theta_lim = 0.0; SyngasJet.residual!(jv, F0, uv); jv.theta_lim = 1.0
    @test maximum(abs.(F0 .- Fu)) <= 1e-12 * maximum(abs, Fu)
    Fb = zeros(jv.ly.N); SyngasJet.residual!(jv, Fb, uv); @test Fb == F1
    # F2-6b (DTAU_SOURCE = :kgrowth): the k-growth cap only shortens Δτ_c
    jg = JetProblem(P, "T12x16", sws(); inlet_data = prof); jk = JetProblem(P, "T12x16", sws("DTAU_SOURCE" => "kgrowth"); inlet_data = prof)
    u0 = jet_initial(jg)
    SyngasJet.ptc_on!(jg, u0, 1.0); SyngasJet.ptc_on!(jk, u0, 1.0)
    @test all(jk.dtau .<= jg.dtau) && any(jk.dtau .< jg.dtau)
    println("  k-growth cap on T12x16 at the initial state: Δτ shortened in $(count(jk.dtau .< jg.dtau)) of $(jg.nc) cells, by up to $(minimum(jk.dtau ./ jg.dtau))")
    @test jk.ncap == count(jk.dtau .< jg.dtau)
    # F3-4 (DTAU_SOURCE = :kgrowth_relax): at the start (μ_0/μ_n = 1) the cap of F2-6b exactly; relaxed by (μ_0/μ_n)^p_cap, never
    # beyond the uncapped Δτ; with :kgrowth the progress has no effect
    jx = JetProblem(P, "T12x16", sws("DTAU_SOURCE" => "kgrowth_relax"); inlet_data = prof)
    SyngasJet.merit_progress!(jx, 1.0); SyngasJet.ptc_on!(jx, u0, 1.0); @test jx.dtau == jk.dtau
    SyngasJet.merit_progress!(jx, 1e3); SyngasJet.ptc_on!(jx, u0, 1.0)
    @test all(jk.dtau .<= jx.dtau .<= jg.dtau) && jx.ncap < jk.ncap && jx.kcap_fac == 1e3^P.kcap_relax_exp
    @test all(isapprox.(min.(jg.dtau, 1e3 .* jk.dtau), jx.dtau; rtol = 1e-12))
    SyngasJet.merit_progress!(jk, 1e3); SyngasJet.ptc_on!(jk, u0, 1.0); @test jk.kcap_fac == 1.0 && all(jk.dtau .<= jx.dtau)
    # O-35 (DTAU_INFLOW = :on): the convective part of Δτ_c's denominator is max(Σ outflow, Σ inflow), so Δτ_c is never longer;
    # at rest (every face velocity 0, B6) the cells behind the inlets get the inflow's time scale instead of the diffusive one
    @test jg.sw.DTAU_INFLOW === :off
    ji = JetProblem(P, "T12x16", sws("DTAU_INFLOW" => "on"); inlet_data = prof)
    SyngasJet.ptc_on!(ji, u0, 1.0)
    @test all(ji.dtau .<= jg.dtau)
    ur = copy(u0)
    for c in 1:jg.nc
        jg.ly.has_uN[c] && (ur[SyngasJet.uN_idx(jg.ly, c)] = 0.0)
        jg.ly.has_vE[c] && (ur[SyngasJet.vE_idx(jg.ly, c)] = 0.0)
    end
    SyngasJet.ptc_on!(jg, ur, 1.0); SyngasJet.ptc_on!(ji, ur, 1.0)
    # at rest only the cells behind an inlet have a flow (in, none out): there 1/Δτ_c grows by exactly ρ u_in A/(ρ V) = u_in/Δz₁
    # at CFL 1; every other cell keeps the guide's Δτ_c
    cin = [(i, jg.cid[i, 1]) for i in 1:jg.nr if jg.zk[i, 1] in (SyngasJet.FK_FUEL, SyngasJet.FK_COFLOW)]
    @test all(isapprox(1 / ji.dtau[c] - 1 / jg.dtau[c], jg.uval[i, 1] / jg.dz[1]; rtol = 1e-10) for (i, c) in cin)
    other = setdiff(1:jg.nc, last.(cin))
    @test ji.dtau[other] == jg.dtau[other]
    rin = [jg.dtau[c] / ji.dtau[c] for (i, c) in cin if jg.zk[i, 1] == SyngasJet.FK_FUEL]
    println("  DTAU_INFLOW at rest on T12x16 (the test state's k, ω): Δτ of the fuel-inlet cells shortened by $(round(minimum(rin), sigdigits = 3))–$(round(maximum(rin), sigdigits = 3))×, of the $(length(cin)) inlet cells; the other $(length(other)) unchanged")
    # O-35 (INLET_RAMP = :on): the inlet row's prescribed velocities at θ_u = min(1, n/N), N = ⌈max u_in/(Δu_max/2)⌉; θ_u = 1
    # restores them bit for bit; off: N = 0 and nothing changes
    @test jg.ramp_n == 0 && SyngasJet.inlet_ramp!(jg, 1) == 1.0
    jr = JetProblem(P, "T12x16", sws("INLET_RAMP" => "on"); inlet_data = prof)
    u1 = copy(jr.uval[:, 1])
    @test jr.ramp_n == ceil(Int, maximum(abs, u1) / (P.guard_du / 2)) && jr.ramp_n > 1 && maximum(abs, u1) / jr.ramp_n <= P.guard_du / 2
    @test SyngasJet.inlet_ramp!(jr, 1) == 1 / jr.ramp_n && jr.uval[:, 1] == (1 / jr.ramp_n) .* u1 && jr.uval[:, 2:end] == jg.uval[:, 2:end]
    @test SyngasJet.inlet_ramp!(jr, typemax(Int)) == 1.0 && jr.uval[:, 1] == u1 == jg.uval[:, 1]
    println("  INLET_RAMP on T12x16: $(jr.ramp_n) pseudo-steps for the inlet's $(round(maximum(abs, u1), sigdigits = 3)) m/s")
    # O-35 (PTC_STEP = :linear_clip, off by default): each unknown clipped to its own guard limit; a correction within the limits
    # is untouched; the clipped correction passes the uniform guard of §9.10 at the full step
    @test SyngasJet.ptc_step_mode(jg) === :converged
    jc = JetProblem(P, "T12x16", sws("SPECIES_VAR" => "log", "TRACE_UPDATE" => "log1p", "PTC_STEP" => "linear_clip"); inlet_data = prof)
    @test SyngasJet.ptc_step_mode(jc) === :linear_clip
    dsm = 1e-3 .* randn(MersenneTwister(21), jc.ly.N); dsm0 = copy(dsm)
    @test SyngasJet.clip_correction!(jc, dsm, ut)[1] == 0 && dsm == dsm0
    dbig = 1e3 .* randn(MersenneTwister(22), jc.ly.N); dbig[kt] = 1e17; dbig0 = copy(dbig)
    ncl, amn, iwc = SyngasJet.clip_correction!(jc, dbig, ut)
    @test ncl > 0 && 0 <= amn < 1 && iwc > 0
    @test all(abs.(dbig) .<= abs.(dbig0)) && all(dbig[j] == 0 || sign(dbig[j]) == sign(dbig0[j]) for j in eachindex(dbig))
    @test all(abs(dbig[SyngasJet.lk_idx(jc.ly, c)]) <= P.guard_dlnk && abs(dbig[SyngasJet.lw_idx(jc.ly, c)]) <= P.guard_dlnk for c in 1:jc.nc)
    @test all(abs(dbig[k]) <= P.guard_du for c in 1:jc.nc for k in (SyngasJet.uN_idx(jc.ly, c), SyngasJet.vE_idx(jc.ly, c)) if k > 0)
    @test SyngasJet.step_guard(jc, dbig, ut)[1] >= 1 - 1e-12
    kfl = [k for c in 1:jc.nc for k in (SyngasJet.uN_idx(jc.ly, c), SyngasJet.vE_idx(jc.ly, c), SyngasJet.p_idx(jc.ly, c)) if k > 0]
    sfl = P.guard_du / maximum(abs(dbig0[k]) for c in 1:jc.nc for k in (SyngasJet.uN_idx(jc.ly, c), SyngasJet.vE_idx(jc.ly, c)) if k > 0)
    @test sfl < 1 && dbig[kfl] == sfl .* dbig0[kfl]            # the flow block by one common factor
    unew = SyngasJet.step_retraction(jc)(similar(ut), ut, dbig, 1.0)
    yN2c(v, c) = 1 - sum(exp(v[SyngasJet.lY_idx(jc.ly, c, q)]) for q in 1:NSOLVED)
    @test all(isfinite, unew) && all(yN2c(unew, c) >= (1 - P.guard_tau) * yN2c(ut, c) * (1 - 1e-12) for c in 1:jc.nc)
    println("  PTC_STEP = :linear_clip on T12x16: $(ncl) of $(jc.ly.N) unknowns clipped in a correction of size 1e3")
    # O-35 (PTC_STEP = :segregated): the groups partition the unknowns; each group's block of the Jacobian is square and regular
    jsg = JetProblem(P, "T12x16", sws("PTC_STEP" => "segregated"); inlet_data = prof)
    gs = SyngasJet.sweep_groups(jsg)
    @test SyngasJet.ptc_step_mode(jsg) === :segregated && [g.name for g in gs] == [:flow, :species, :turbulence]
    @test sort(reduce(vcat, [g.idx for g in gs])) == collect(1:jsg.ly.N)
    usg = jet_initial(jsg) .* (1 .+ 0.02 .* randn(MersenneTwister(31), jsg.ly.N))
    SyngasJet.ptc_on!(jsg, usg, 1.0)
    Jsg = SyngasJet.jacobian_fn(jsg)(usg)
    for g in gs
        Jb = Jsg[g.idx, g.idx]; xb = randn(MersenneTwister(32), length(g.idx))
        xs, okb = SyngasJet.factor_solve!(SyngasJet.AffineLU(:umfpack), Jb, Jb * xb)
        @test okb && maximum(abs, xs .- xb) <= 1e-5 * maximum(abs, xb)
    end
    # the sweeps' settings from a run file's [ptc] table; unknown seg_ keys refused
    seg0 = (SyngasJet.SEG_CFL_MAX[], SyngasJet.SEG_JAC[], SyngasJet.SEG_PROBE[])
    SyngasJet.seg_settings!(Dict{String,Any}("seg_cfl_max" => 200, "seg_jac" => "sweep", "seg_probe" => 5, "other" => 1))
    @test (SyngasJet.SEG_CFL_MAX[], SyngasJet.SEG_JAC[], SyngasJet.SEG_PROBE[]) == (200.0, :sweep, 5)
    @test_throws ErrorException SyngasJet.seg_settings!(Dict{String,Any}("seg_unknown" => 1))
    @test_throws ErrorException SyngasJet.seg_settings!(Dict{String,Any}("seg_jac" => "never"))
    SyngasJet.seg_reset!()
    @test (SyngasJet.SEG_CFL_MAX[], SyngasJet.SEG_JAC[], SyngasJet.SEG_PROBE[]) == seg0 == (50.0, :group, 0)
    # one sweep with the Jacobian per group and per sweep: the first group's update is the same, the later groups' not
    Ssg = SyngasJet.kernel_services(jsg, SyngasJet.AffineLU()); rsg = SyngasJet.step_retraction(jsg)
    function sweep_with(md)
        SyngasJet.SEG_JAC[] = md; v = copy(usg)
        info = SyngasJet.segregated_sweep!(v, jsg, Ssg, rsg, gs, [SyngasJet.AffineLU(:umfpack) for _ in gs])
        SyngasJet.SEG_JAC[] = seg0[2]
        return v, info
    end
    (vgr, igr) = sweep_with(:group); (vsw, isw) = sweep_with(:sweep)
    @test igr.converged && isw.converged && igr.iterations == isw.iterations == sum(g.iterations for g in gs)
    @test vgr[gs[1].idx] == vsw[gs[1].idx] && vgr != vsw && all(isfinite, vsw) && vgr != usg
    println("  PTC_STEP = :segregated on T12x16: one sweep with the Jacobian per sweep differs from per group by ",
            maximum(abs, vgr .- vsw), " (largest update ", maximum(abs, vgr .- usg), ")")
    # SEG_DIAG = :transport: the transport part of a scalar row's diagonal is the row's negative entries for the same unknown in
    # other cells, each divided by its column's φ and multiplied by the row's (ln Y: Y); other unknowns and positive entries
    # do not count; nothing for the flow group. A sweep with it leaves the flow group's update as it was.
    k1 = SyngasJet.lY_idx(jsg.ly, 5, 1); k2 = SyngasJet.lY_idx(jsg.ly, 6, 1); k3 = SyngasJet.lk_idx(jsg.ly, 5); k4 = SyngasJet.lY_idx(jsg.ly, 7, 1)
    gt = (name = :species, idx = [k1, k2, k3, k4])
    Jt4 = sparse([1.0 -2.0 -5.0 3.0; -3.0 1.0 0.0 -4.0; -7.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0])
    scf(k) = SyngasJet.is_log_unknown(jsg, k) ? exp(usg[k]) : 1.0          # the species of this problem are in Y, ln k is a logarithm
    tpd = SyngasJet.sweep_transport_diag(jsg, Jt4, gt, usg); y1, y2, y4 = scf(k1), scf(k2), scf(k4)
    @test tpd ≈ [2.0 / y2 * y1, (3.0 / y1 + 4.0 / y4) * y2, 0.0, 0.0] rtol = 1e-12
    k5 = SyngasJet.lk_idx(jsg.ly, 6); kk5, kk6 = exp(usg[k3]), exp(usg[k5])
    @test SyngasJet.is_log_unknown(jsg, k3) && kk5 != kk6
    @test SyngasJet.sweep_transport_diag(jsg, sparse([1.0 -2.0; -3.0 1.0]), (name = :turbulence, idx = [k3, k5]), usg) ≈ [2.0 / kk6 * kk5, 3.0 / kk5 * kk6] rtol = 1e-12
    @test SyngasJet.sweep_transport_diag(jsg, Jsg[gs[1].idx, gs[1].idx], gs[1], usg) === nothing
    SyngasJet.seg_settings!(Dict{String,Any}("seg_diag" => "transport")); @test SyngasJet.SEG_DIAG[] === :transport
    (vtd, itd) = sweep_with(:group)
    @test_throws ErrorException SyngasJet.seg_settings!(Dict{String,Any}("seg_diag" => "none"))
    SyngasJet.seg_reset!(); @test SyngasJet.SEG_DIAG[] === :dtau
    @test itd.converged && all(isfinite, vtd) && vtd[gs[1].idx] == vgr[gs[1].idx]
    println("  SEG_DIAG = :transport on T12x16: one sweep differs from the pseudo-time floor's by ", maximum(abs, vtd .- vgr))
    # SEG_CHORD = :scaled: a logarithm's reused correction times φ(u_J)/φ(u); other unknowns as solved; off by default
    ucs = copy(usg); ucs[k3] += 2.0; ucs[k1] += 0.3
    @test SyngasJet.sweep_chord_scale!(jsg, [1.0, 1.0, 1.0, 1.0], gt, usg, ucs) ≈ [1.0, 1.0, exp(-2.0), 1.0] rtol = 1e-12
    SyngasJet.seg_settings!(Dict{String,Any}("seg_chord" => "scaled")); @test SyngasJet.SEG_CHORD[] === :scaled
    (vcs, ics) = sweep_with(:group)
    @test_throws ErrorException SyngasJet.seg_settings!(Dict{String,Any}("seg_chord" => "never"))
    SyngasJet.seg_reset!(); @test SyngasJet.SEG_CHORD[] === :plain
    @test ics.converged && all(isfinite, vcs) && vcs[gs[1].idx] == vgr[gs[1].idx] && vcs != vgr
    # SEG_SCALE = :columns: φ for a logarithm, 1 otherwise, nothing for the flow group; the sweep is the same up to round-off
    @test SyngasJet.sweep_column_scale(jsg, gt, usg) ≈ [1.0, 1.0, exp(usg[k3]), 1.0] rtol = 1e-12
    @test SyngasJet.sweep_column_scale(jsg, gs[1], usg) === nothing
    SyngasJet.seg_settings!(Dict{String,Any}("seg_scale" => "columns")); @test SyngasJet.SEG_SCALE[] === :columns
    (vsc, isc) = sweep_with(:group)
    SyngasJet.seg_settings!(Dict{String,Any}("seg_chord" => "scaled")); (vsc2, isc2) = sweep_with(:group)
    @test_throws ErrorException SyngasJet.seg_settings!(Dict{String,Any}("seg_scale" => "rows"))
    SyngasJet.seg_reset!(); @test SyngasJet.SEG_SCALE[] === :none
    @test isc.converged && maximum(abs, vsc .- vgr) <= 1e-7 * maximum(abs, vgr .- usg)
    @test isc2.converged && maximum(abs, vsc2 .- vcs) <= 1e-7 * maximum(abs, vcs .- usg)
    println("  SEG_SCALE = :columns on T12x16: one sweep differs by ", maximum(abs, vsc .- vgr), " (with SEG_CHORD = :scaled by ", maximum(abs, vsc2 .- vcs), ")")
    # SEG_BOUNDS = :dtau: a cell whose corrected species leave [0, 1] gets `add` times the pseudo-time part on its species rows'
    # diagonals (over the column scale), the others nothing; nothing for the other groups; a sweep with it runs
    gsp = gs[2]; Jbd0 = Jsg[gsp.idx, gsp.idx]; Jbd = copy(Jbd0); dbd = zeros(length(gsp.idx))
    lsp(c, q) = findfirst(==(SyngasJet.lY_idx(jsg.ly, c, q)), gsp.idx)
    dbd[lsp(7, 2)] = 2.0                                                  # species 2 of cell 7 above 1 (this problem's species are in Y)
    dtb = collect(range(1.0, 2.0; length = jsg.ly.N)); scb = fill(4.0, length(gsp.idx))
    @test SyngasJet.sweep_bound_cells!(jsg, Jbd, gsp, dbd, usg, dtb, scb, 9.0) == 1
    @test all(Jbd[lsp(7, q), lsp(7, q)] ≈ Jbd0[lsp(7, q), lsp(7, q)] + 9.0 * dtb[SyngasJet.lY_idx(jsg.ly, 7, q)] / 4.0 for q in 1:NSOLVED)
    Jbd[diagind(Jbd)] .= 0; Jbd1 = copy(Jbd0); Jbd1[diagind(Jbd1)] .= 0
    @test Jbd == Jbd1 && Jbd0[lsp(8, 1), lsp(8, 1)] == Jsg[gsp.idx, gsp.idx][lsp(8, 1), lsp(8, 1)]
    Jbd2 = copy(Jbd0); @test SyngasJet.sweep_bound_cells!(jsg, Jbd2, gsp, dbd, usg, dtb, nothing, 9.0) == 1
    @test Jbd2[lsp(7, 1), lsp(7, 1)] ≈ Jbd0[lsp(7, 1), lsp(7, 1)] + 9.0 * dtb[SyngasJet.lY_idx(jsg.ly, 7, 1)] && Jbd2[lsp(8, 2), lsp(8, 2)] == Jbd0[lsp(8, 2), lsp(8, 2)]
    @test SyngasJet.sweep_bound_cells!(jsg, Jsg[gs[1].idx, gs[1].idx], gs[1], zeros(length(gs[1].idx)), usg, dtb, nothing, 9.0) == 0
    SyngasJet.seg_settings!(Dict{String,Any}("seg_bounds" => "dtau")); @test SyngasJet.SEG_BOUNDS[] === :dtau
    (vbd, ibd) = sweep_with(:group)
    @test_throws ErrorException SyngasJet.seg_settings!(Dict{String,Any}("seg_bounds" => "all"))
    SyngasJet.seg_reset!(); @test SyngasJet.SEG_BOUNDS[] === :none
    @test ibd.converged && all(isfinite, vbd) && vbd[gs[1].idx] == vgr[gs[1].idx]
    # the sweeps' pseudo-time step: as with DTAU_SOURCE = :kgrowth and DTAU_INFLOW = :on during the sweeps, the switches' after
    jki = JetProblem(P, "T12x16", sws("DTAU_SOURCE" => "kgrowth", "DTAU_INFLOW" => "on"); inlet_data = prof)
    jdf = JetProblem(P, "T12x16", sws(); inlet_data = prof)
    @test !jsg.sweeping
    SyngasJet.sweep_phase!(jsg, true); SyngasJet.ptc_on!(jsg, usg, 3.0); SyngasJet.ptc_on!(jki, usg, 3.0); SyngasJet.ptc_on!(jdf, usg, 3.0)
    @test jsg.sweeping && jsg.dtau == jki.dtau && jsg.dtau != jdf.dtau
    SyngasJet.sweep_phase!(jsg, false); SyngasJet.ptc_on!(jsg, usg, 3.0)
    @test jsg.dtau == jdf.dtau
    SyngasJet.ptc_on!(jsg, usg, 1.0)
    # the sweeps' mixing-length limit: only after the turbulence group, only where √k/ω > W/10
    upj = copy(usg); upj[SyngasJet.lw_idx(jsg.ly, 9)] = -20.0
    @test SyngasJet.sweep_project!(jsg, upj, :flow) == 0 && upj[SyngasJet.lw_idx(jsg.ly, 9)] == -20.0
    @test SyngasJet.sweep_project!(jsg, upj, :turbulence) == 1
    @test upj[SyngasJet.lw_idx(jsg.ly, 9)] ≈ 0.5 * upj[SyngasJet.lk_idx(jsg.ly, 9)] - log(P.W_domain / 10)
    @test all(upj[j] == usg[j] for j in eachindex(usg) if j != SyngasJet.lw_idx(jsg.ly, 9))
    # the sweeps' non-conservative rows: F′ = E F, J′ = E J − D against central differences of F′ in a few scalar columns
    Fsg = zeros(jsg.ly.N); SyngasJet.residual!(jsg, Fsg, usg)
    Esg, Dsg, dtsg = SyngasJet.sweep_rowops(jsg, usg, Fsg)
    @test all(all(dtsg[g.idx] .> 0) for g in gs[2:end]) && all(dtsg[gs[1].idx] .== 0)
    Jp = Esg * Jsg - SyngasJet.Diagonal(Dsg)
    Fprime(x) = (f = zeros(jsg.ly.N); SyngasJet.residual!(jsg, f, x); SyngasJet.sweep_rowops(jsg, x, f)[1] * f)
    cols = [SyngasJet.lk_idx(jsg.ly, 7), SyngasJet.lw_idx(jsg.ly, 30), SyngasJet.lY_idx(jsg.ly, 12, 1), SyngasJet.lY_idx(jsg.ly, 50, 3)]
    for kc in cols
        h = 1e-6 * max(abs(usg[kc]), 1e-3); ep = copy(usg); em = copy(usg); ep[kc] += h; em[kc] -= h
        fd = (Fprime(ep) .- Fprime(em)) ./ (2h)
        @test maximum(abs, fd .- Vector(Jp[:, kc])) <= 1e-5 * maximum(abs, fd)
    end
    @test Esg[SyngasJet.p_idx(jsg.ly, 5), :] == SyngasJet.sparse([1], [SyngasJet.p_idx(jsg.ly, 5)], [1.0], 1, jsg.ly.N)[1, :]   # the flow rows untouched
    SyngasJet.ptc_off!(jsg)
    SyngasJet.ptc_on!(jg, u0, 1.0)
    # F3-5: CFL_GROWTH (off by default)
    @test !SyngasJet.cfl_easy(jg) && SyngasJet.cfl_easy(JetProblem(P, "T12x16", sws("CFL_GROWTH" => "easy"); inlet_data = prof))
end

@testset "TURB_MODEL = :wilcox2006 (S20; 2026-11-29)" begin
    ko8 = SyngasJet.KOmega(P); ko6 = SyngasJet.KOmega(P, :wilcox2006)
    @test ko8.model === :wilcox1998 && SyngasJet.KOmega(P, resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen"))).model === :wilcox1998
    @test (ko6.beta0, ko6.sigmas, ko6.fb_a, ko6.fb_b, ko6.sigmad0, ko6.clim) == (0.0708, 0.6, 85.0, 100.0, 0.125, 0.875)
    @test (ko6.alpha, ko6.beta0s, ko6.sigma) == (ko8.alpha, ko8.beta0s, ko8.sigma)                    # S20 Eq. (10)
    @test (ko8.beta0, ko8.sigmas, ko8.fb_a, ko8.fb_b) == (P.kw_beta0, P.kw_sigmas, P.kw_fb_a, P.kw_fb_b)
    # the stress limiter (S20 Eq. (6)) and the cross diffusion (Eqs. (9), (11))
    @test SyngasJet.omega_limited(ko6, 10.0, 0.0) == 10.0
    @test SyngasJet.omega_limited(ko6, 1.0, 1e6) ≈ 0.875 * sqrt(1e6 / 0.09)
    @test SyngasJet.omega_limited(ko6, 1.0, 1e6, true) ≈ 1.0 + 0.875 * sqrt(1e6 / 0.09)
    @test SyngasJet.cross_diffusion(ko6, 1.2, 50.0, 3.0) ≈ 0.125 * 1.2 * 3.0 / 50.0
    @test SyngasJet.cross_diffusion(ko6, 1.2, 50.0, -3.0) == 0.0 && SyngasJet.cross_diffusion(ko6, 1.2, 50.0, -3.0, true) ≈ 0.125 * 1.2 * -3.0 / 50.0
    # on T12x16: the default is the 1998 model bit for bit; the 2006 model changes the residual; sparse AD = dense AD
    m = build_mesh(P, "T12x16"); ij = m.range[:jet]; R = P.D / 2
    prof = (P.U_jet .* 1.22 .* (1 .- m.rc[ij] ./ R) .^ (1 / 7), fill(21.66, length(ij)), fill(5.3e4, length(ij)))
    sws(extra...) = resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen", extra...))
    jd = JetProblem(P, "T12x16", sws(); inlet_data = prof)
    j8 = JetProblem(P, "T12x16", sws("TURB_MODEL" => "wilcox1998"); inlet_data = prof)
    j6 = JetProblem(P, "T12x16", sws("TURB_MODEL" => "wilcox2006"); inlet_data = prof)
    ud = jet_initial(jd) .* (1 .+ 0.05 .* randn(MersenneTwister(8), jd.ly.N)) .+ 0.01 .* randn(MersenneTwister(9), jd.ly.N)
    Fd = zeros(jd.ly.N); F8 = similar(Fd); F6 = similar(Fd)
    SyngasJet.residual!(jd, Fd, ud); SyngasJet.residual!(j8, F8, ud); SyngasJet.residual!(j6, F6, ud)
    @test Fd == F8
    @test maximum(abs, F6 .- Fd) > 0
    st8 = SyngasJet.cell_states(jd, ud); st6 = SyngasJet.cell_states(j6, ud)
    @test st8.muTd == st8.muT && st6.muTd == st8.muT && all(st6.muT .<= st6.muTd)
    nlim = count(st6.muT .< st6.muTd)
    println("  TURB_MODEL = :wilcox2006 on T12x16 at a perturbed initial state: the limiter acts in $nlim of $(j6.nc) cells")
    J = SparseADJacobian(j6)
    for us in (jet_initial(j6), ud)
        for pseudo in (false, true)
            pseudo ? SyngasJet.ptc_on!(j6, us, 1.0) : SyngasJet.ptc_off!(j6)
            Js = Matrix(J(us))
            Jdn = ForwardDiff.jacobian((F, x) -> SyngasJet.residual!(j6, F, x), zeros(j6.ly.N), us)
            @test all(Jdn[i, k] == 0 || J.pattern[i, k] != 0 for i in axes(Jdn, 1), k in axes(Jdn, 2))
            @test maximum(abs.(Js .- Jdn)) / maximum(abs.(Jdn)) <= 1e-12
        end
    end
    SyngasJet.ptc_off!(j6)
    # the pipe (Stage 1, the inlet profile of inlet_from_pipe): a 2006 solve on M0 converges, its balances hold, AD is exact
    m0 = build_mesh(P, "M0")
    rhoF = SyngasJet.density(P, CH, fuel_inlet_Y(P, CH), P.T0)
    pb6 = PipeProblem(P, m0, resolve_switches(1, Dict{String,Any}("TURB_MODEL" => "wilcox2006")); rho = rhoF, mu = P.mu_mix)
    u60, _ = pipe_initial(pb6)
    u6, _, st6p, _ = ptc_solve!(pb6, copy(u60), P; outdir = mktempdir(), label = "test M0 pipe 2006", io = devnull, cfl0 = P.cfl0)
    @test st6p === :converged
    d6 = pipe_diagnostics(pb6, u6; yplus_lo = 30.0, yplus_hi_frac = 0.2)
    println("  test M0 pipe, TURB_MODEL = :wilcox2006: f = $(d6.f), U_c/U_b = $(d6.Uc_over_Ub)")
    @test d6.momentum_budget_rel <= GATES["G1_1"]["rel_tol"] && d6.bulk_rel <= GATES["G1_2"]["rel_tol"]
    up6 = u6 .* (1 .+ 1e-3 .* randn(MersenneTwister(5), length(u6)))
    fr6 = (F, x) -> SyngasJet.residual!(pb6, F, x; pseudo = false)
    J6 = Matrix(SyngasJet.DenseADJacobian(fr6, length(up6))(up6))
    w6, _ = SyngasJet.ad_spot_check(fr6, J6, up6; h_rel = P.fd_spot_h, h_log = P.fd_spot_h,
                                    is_log = k -> SyngasJet.is_log_unknown(pb6, k), columns = 1:length(up6))
    @test w6 <= P.fd_spot_tol
    @test_throws ErrorException SyngasJet.KOmega(P, :sst)
end

@testset "Stage 3: the eddy-dissipation rate (§4.5, §14.5 task 1)" begin
    smin = SyngasJet.smooth_min_log
    rng = MersenneTwister(21)
    for _ in 1:200
        la = 10 .* randn(rng, 3)
        @test smin(32.0, la...) <= minimum(la) + 1e-14
        @test smin(16.0, la...) <= smin(32.0, la...) + 1e-14 <= smin(64.0, la...) + 2e-14          # → min as n grows
        @test isapprox(smin(32.0, (la .+ log(2.0))...), smin(32.0, la...) + log(2.0); atol = 1e-12)   # m_n(2a) = 2 m_n(a)
    end
    @test isapprox(smin(32.0, 0.3, 0.3, 0.3), 0.3 - log(3.0) / 32; atol = 1e-14)                     # 3^(−1/n) at three equal
    @test isapprox(smin(32.0, log(1e-300), 0.0, 1.0), log(1e-300); atol = 1e-10)                      # → 0 with any argument
    g = ForwardDiff.gradient(x -> smin(32.0, x...), [log(1e-300), -1.0, 2.0]); @test all(isfinite, g)
    g = ForwardDiff.gradient(x -> smin(32.0, x...), [0.3, 0.3, 0.3]); @test all(isfinite, g) && isapprox(sum(g), 1.0; atol = 1e-12)
    # the half-stoichiometry form (ν/2, so every a_k doubles and r_j halves) gives the same ω̇: m_n is homogeneous of degree 1
    la = [log(0.2 / (2 * 0.028)), log(0.1 / 0.032), log(0.5 * 0.01 / (2 * 0.044))]
    @test isapprox(2 * exp(smin(32.0, la...)), exp(smin(32.0, (la .+ log(2.0))...)); rtol = 1e-13)
    # on T12x16 with REACTIONS = :on (species in ℓ): identity (d) (element conservation of the sources, Σ_i a_ei ω̇_i/M_i = 0
    # per cell), θ_r = 0 ≡ REACTIONS = :off bit for bit (residual and Jacobian), the Y form refused, sparse = dense AD
    m = build_mesh(P, "T12x16"); ij = m.range[:jet]; R = P.D / 2
    prof = (P.U_jet .* 1.22 .* (1 .- m.rc[ij] ./ R) .^ (1 / 7), fill(21.66, length(ij)), fill(5.3e4, length(ij)))
    sw3(extra...) = resolve_switches(3, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "frozen", extra...))
    @test sw3().SPECIES_VAR === :log
    @test_throws ErrorException JetProblem(P, "T12x16", sw3("SPECIES_VAR" => "y"); inlet_data = prof)
    jr = JetProblem(P, "T12x16", sw3(); inlet_data = prof)
    jo = JetProblem(P, "T12x16", resolve_switches(3, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen")); inlet_data = prof)
    u0 = jet_initial(jr)
    for c in 1:jr.nc, q in 1:NSOLVED                     # mixed compositions so that every argument is active somewhere
        k = SyngasJet.lY_idx(jr.ly, c, q); u0[k] = log(max(exp(u0[k]), 1e-3 * (1 + rand(rng))))
    end
    ur = u0 .* (1 .+ 0.02 .* randn(MersenneTwister(22), jr.ly.N))
    ed = SyngasJet.identity_residuals(jr, ur, :d)
    println("  identity (d) with reactions, T12x16: $ed")
    @test ed <= GATES["G2_1"]["rel_tol"]
    Rr = zeros(2, jr.nc); SyngasJet.residual!(jr, zeros(jr.ly.N), ur; pseudo = false, rates = Rr)
    @test all(Rr .>= 0) && maximum(Rr) > 0
    jr.theta_r = 0.0
    Fa = zeros(jr.ly.N); Fb = zeros(jr.ly.N)
    SyngasJet.residual!(jr, Fa, ur; pseudo = false); SyngasJet.residual!(jo, Fb, ur; pseudo = false)
    @test Fa == Fb
    Ja = SparseADJacobian(jr); Jb = SparseADJacobian(jo)
    @test Ja.pattern == Jb.pattern && Ja(ur) == Jb(ur)
    jr.theta_r = 1.0
    Js = SparseADJacobian(jr)
    Jd = ForwardDiff.jacobian((F, x) -> SyngasJet.residual!(jr, F, x; pseudo = false), zeros(jr.ly.N), ur)
    @test all(Jd[i, j] == 0 || Js.pattern[i, j] != 0 for i in axes(Jd, 1), j in axes(Jd, 2))
    @test maximum(abs.(Matrix(Js(ur)) .- Jd)) <= 1e-12 * maximum(abs.(Jd))
    # F3-1: the Y-equivalent weights of the ℓ species (off by default; a trace weighs ≫ 1, a major species ≈ 1)
    @test SyngasJet.weight_modifier(jr) === nothing
    jw = JetProblem(P, "T12x16", sw3("SPECIES_NORM" => "yequiv"); inlet_data = prof)
    wm = SyngasJet.weight_modifier(jw); wv = ones(jw.ly.N); wm(wv, jet_initial(jw))
    kt = SyngasJet.lY_idx(jw.ly, 1, 2); kM = SyngasJet.lY_idx(jw.ly, 1, 1)          # O₂ trace and CO (fuel) on the axis
    @test wv[kt] > 1e10 && 1 <= wv[kM] < 1.01 && wv[SyngasJet.p_idx(jw.ly, 1)] == 1.0
    # F3-3: the SER merit with the species rows on the mass-flux scale (off by default: §12.3's merit exactly); the residual and
    # the relative residuals of the gates are unchanged
    um = jet_initial(jr) .+ 1e-3 .* randn(MersenneTwister(11), jr.ly.N)
    q0 = SyngasJet.relative_residuals(jr, um)
    @test SyngasJet.merit(jr, um)[1] == sqrt(sum(abs2, q0) / length(q0))
    jm = JetProblem(P, "T12x16", sw3("MERIT_SCALE" => "massflux"); inlet_data = prof)
    @test SyngasJet.relative_residuals(jm, um) == q0
    Fm = zeros(jm.ly.N); Gm = zeros(jm.ly.N); SyngasJet.residual!(jm, Fm, um; gross = Gm, pseudo = false); SyngasJet.merit_gross!(jm, Gm)
    qm = [Gm[i] > 0 ? abs(Fm[i]) / Gm[i] : abs(Fm[i]) for i in eachindex(Fm)]
    ksp = [SyngasJet.lY_idx(jm.ly, c, q) for c in 1:jm.nc for q in 1:NSOLVED]
    @test SyngasJet.merit(jm, um)[1] ≈ sqrt(sum(abs2, qm) / length(qm)) && all(qm[ksp] .<= q0[ksp]) && all(qm[k] == q0[k] for k in eachindex(qm) if !(k in ksp))
    @test all(Gm[k] >= Gm[SyngasJet.p_idx(jm.ly, c)] for c in 1:jm.nc for k in (SyngasJet.lY_idx(jm.ly, c, q) for q in 1:NSOLVED))
    # the Stage-3 initial state from a Stage-2 (Y-form) state: ℓ of the Burke–Schumann composition, floored at Y_trace
    j2 = JetProblem(P, "T12x16", resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen")); inlet_data = prof)
    u3 = jet_initial_reacting(jr, j2, jet_initial(j2))
    @test all(isfinite, u3) && minimum(u3[[SyngasJet.lY_idx(jr.ly, c, q) for c in 1:jr.nc for q in 1:NSOLVED]]) >= log(P.Y_trace) - 1e-12
end

@testset "Stage 4: energy (ENERGY = :solve)" begin
    m = build_mesh(P, "T12x16"); ij = m.range[:jet]; R = P.D / 2
    prof = (P.U_jet .* 1.22 .* (1 .- m.rc[ij] ./ R) .^ (1 / 7), fill(21.66, length(ij)), fill(5.3e4, length(ij)))
    sw3(extra...) = resolve_switches(3, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "frozen", extra...))
    sw4(extra...) = resolve_switches(4, Dict{String,Any}("REACTIONS" => "on", "ENERGY" => "solve", extra...))
    j3 = JetProblem(P, "T12x16", sw3(); inlet_data = prof); j4 = JetProblem(P, "T12x16", sw4(); inlet_data = prof)
    @test j4.ly.has_T && j4.ly.N == j3.ly.N + j3.nc && j4.energy && !j3.energy
    @test_throws ErrorException JetProblem(P, "T12x16", sw4("SPECIES_VAR" => "y"); inlet_data = prof)
    # a mixed Stage-3 state (every EDM argument active somewhere) and its copy into the Stage-4 layout
    rng4 = MersenneTwister(41)
    u3 = jet_initial(j3)
    for c in 1:j3.nc, q in 1:NSOLVED
        k = SyngasJet.lY_idx(j3.ly, c, q); u3[k] = log(max(exp(u3[k]), 1e-3 * (1 + rand(rng4))))
    end
    u3 = u3 .* (1 .+ 0.02 .* randn(MersenneTwister(42), j3.ly.N))
    l3, l4 = j3.ly, j4.ly
    pairs = Tuple{Int,Int}[]
    for c in 1:j3.nc
        for f in (SyngasJet.p_idx, SyngasJet.uN_idx, SyngasJet.vE_idx, SyngasJet.lk_idx, SyngasJet.lw_idx)
            f(l3, c) > 0 && push!(pairs, (f(l3, c), f(l4, c)))
        end
        for q in 1:NSOLVED
            push!(pairs, (SyngasJet.lY_idx(l3, c, q), SyngasJet.lY_idx(l4, c, q)))
        end
    end
    @test length(pairs) == l3.N
    u4 = zeros(l4.N)
    for (a, b) in pairs
        u4[b] = u3[a]
    end
    for c in 1:j4.nc
        u4[SyngasJet.T_idx(l4, c)] = P.T0
    end
    # switch-off regression (G4.1): at T ≡ T₀ every non-energy row of the ENERGY = :solve residual equals the ENERGY = :frozen row
    F3 = zeros(l3.N); F4 = zeros(l4.N)
    SyngasJet.residual!(j3, F3, u3; pseudo = false); SyngasJet.residual!(j4, F4, u4; pseudo = false)
    dreg = maximum(abs(F4[b] - F3[a]) for (a, b) in pairs) / maximum(abs, F3)
    println("  [energy] non-energy rows at T ≡ T₀ against ENERGY = :frozen: max relative difference $dreg")
    @test dreg <= 1e-14
    # identity (c) of §9.8: any velocity, arbitrary composition, T ≡ T₀, REACTIONS = :off, VISC_DISS = :off, ENTHALPY_DIFFUSION = :on
    for conv in ("vanalbada", "upwind1")
        jc = JetProblem(P, "T12x16", resolve_switches(4, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "solve", "VISC_DISS" => "off",
                                                                           "CONVECTION" => conv)); inlet_data = prof)
        ec = SyngasJet.identity_residuals(jc, u4, :c)
        println("  [energy] identity (c), T12x16, $conv: $ec")
        @test ec <= 1e-12
    end
    # a hot, varied state: identity (d) with energy; sparse AD equals dense AD (with and without the pseudo-time terms)
    # O-35 (PTC_STEP = :segregated): the energy row in temperature form, J′ = E J − D against central differences in T columns
    u4s = copy(u4)
    for c in 1:j4.nc
        u4s[SyngasJet.T_idx(l4, c)] = P.T0 * (1 + 0.5 * rand(rng4))
    end
    SyngasJet.ptc_on!(j4, u4s, 1.0)
    u4p = u4s .* (1 .+ 0.01 .* randn(MersenneTwister(43), l4.N))
    F4s = zeros(l4.N); SyngasJet.residual!(j4, F4s, u4p)
    E4, D4, dt4 = SyngasJet.sweep_rowops(j4, u4p, F4s)
    J4p = E4 * SyngasJet.jacobian_fn(j4)(u4p) - SyngasJet.Diagonal(D4)
    F4prime(x) = (f = zeros(l4.N); SyngasJet.residual!(j4, f, x); SyngasJet.sweep_rowops(j4, x, f)[1] * f)
    for kc in (SyngasJet.T_idx(l4, 9), SyngasJet.T_idx(l4, 77), SyngasJet.lY_idx(l4, 40, 2))
        h = 1e-6 * max(abs(u4p[kc]), 1e-3); ep = copy(u4p); em = copy(u4p); ep[kc] += h; em[kc] -= h
        fd = (F4prime(ep) .- F4prime(em)) ./ (2h)
        @test maximum(abs, fd .- Vector(J4p[:, kc])) <= 1e-5 * maximum(abs, fd)
    end
    @test all(dt4[SyngasJet.T_idx(l4, c)] > 0 for c in 1:j4.nc) && [g.name for g in SyngasJet.sweep_groups(j4)] == [:flow, :species, :temperature, :turbulence]
    SyngasJet.ptc_off!(j4)
    u4v = copy(u4)
    for c in 1:j4.nc
        u4v[SyngasJet.T_idx(l4, c)] = P.T0 + 1600 * rand(rng4)
    end
    ed = SyngasJet.identity_residuals(j4, u4v, :d)
    println("  [energy] identity (d), hot state: $ed")
    @test ed <= 1e-12
    j4.jac = SparseADJacobian(j4)
    for pseudo in (false, true)
        pseudo && SyngasJet.ptc_on!(j4, u4v .* (1 .+ 1e-3 .* randn(MersenneTwister(43), l4.N)), 3.0)
        Js = j4.jac(u4v)
        Jd = ForwardDiff.jacobian((F, x) -> SyngasJet.residual!(j4, F, x; pseudo = pseudo), zeros(l4.N), u4v)
        dif = maximum(abs.(Matrix(Js) .- Jd)) / maximum(abs, Jd)
        println("  [energy] sparse vs dense AD (pseudo $pseudo): $dif; nnz $(nnz(j4.jac.pattern)), $(j4.jac.ncolors) colours")
        @test dif <= 1e-13
    end
    # the :pardiso backend on a Stage-4 pseudo-time Jacobian (zero diagonals in the continuity rows, log unknowns, the T rows):
    # the solution of UMFPACK to the kernel's accuracy, without a fallback; the right-hand side of a Newton step (−F), as in
    # production (a random b on this badly row-scaled matrix leaves ‖Jx − b‖∞/‖b‖∞ at 2.9e-4 for UMFPACK too)
    J4 = j4.jac(u4v); b4 = zeros(l4.N); SyngasJet.residual!(j4, b4, u4v); b4 .*= -1
    pu = AffineLU(:umfpack); pp = AffineLU(:pardiso); pp.rp = SyngasJet.static_pivot_rows(j4)
    @test sort(pp.rp) == 1:l4.N && all(pp.rp[pp.rp] .== 1:l4.N)          # a permutation made of swaps
    xu, oku = factor_solve!(pu, J4, b4); xp, okp = factor_solve!(pp, J4, b4)
    dsol = maximum(abs, xp - xu) / maximum(abs, xu)
    println("  [linear solver] T12x16 Stage 4 (row swap): Pardiso + GMRES ($(pp.last_gmres) iterations, linres $(pp.last_linres)) against UMFPACK (linres $(pu.last_linres)): $dsol")
    @test oku && okp && pp.n_fallback == 0 && pp.live === :pardiso && dsol <= 1e-8
    @test pp.last_linres <= max(10 * pu.last_linres, 1e-12)
    @test pp.last_gmres <= 5
    SyngasJet.release!(pu); SyngasJet.release!(pp)
    # the chunk width (src/jacobian_sparse.jl): the Jacobian of a 12-direction chunking and of a 5-direction chunking
    Jw12 = SyngasJet.with_chunk_width(j4.jac, 12)(u4v); Jw5 = SyngasJet.with_chunk_width(j4.jac, 5)(u4v)
    dw = maximum(abs, Jw12.nzval .- Jw5.nzval) / maximum(abs, Jw12.nzval)
    println("  [jacobian] chunk 12 against chunk 5: bit-identical $(Jw12.nzval == Jw5.nzval), max relative difference $dw")
    @test dw <= 1e-15
    @test j4.jac.nd == 12 && all(length(ch) <= 12 for ch in j4.jac.chunks)
    SyngasJet.ptc_off!(j4)
    # Q_vd is exported and non-negative-definite in its viscous part (Φ ≥ 0 up to the −(2/3)(∇·u)² term)
    qv = zeros(j4.nc); SyngasJet.residual!(j4, zeros(l4.N), u4v; pseudo = false, qvd = qv)
    @test any(!iszero, qv) && all(isfinite, qv)
    # Stage 5b, case B: SCT_MODEL = PRT_MODEL = :sensitivity give D_T = μ_T/(ρ Sc_T^sens) and λ_eff = λ + c_p μ_T/Pr_T^sens exactly;
    # the defaults are untouched (the same residual as before the switch value existed is G5b's regression, scripts/g5b_regression.jl)
    @test P.ScT_sens == 0.7 && P.PrT_sens == 0.7 && P.ScT_inf == 0.85 && P.PrT_inf == 0.85
    jsb = JetProblem(P, "T12x16", sw4("SCT_MODEL" => "sensitivity", "PRT_MODEL" => "sensitivity"); inlet_data = prof)
    stb = SyngasJet.cell_states(jsb, u4v)
    @test all(stb.DT[s, c] ≈ stb.muT[c] / (stb.rho[c] * P.ScT_sens) for s in 1:NSPECIES, c in 1:jsb.nc)
    @test all(stb.lam[c] ≈ P.lambda_mix + stb.cp[c] * stb.muT[c] / P.PrT_sens for c in 1:jsb.nc)
    @test_throws ErrorException SyngasJet.Sc_T(SyngasJet.Transport(P, SyngasJet.Thermo(P).nasa), :sensitivity, 1e-3, 1.0, 1e-5)
    # the fuel-viscosity inlet profile exists for the production meshes (Stage 5b, cases A and A2; run s1_all_mufuel_20261102-1842)
    for mid in ("M0", "M0x2")
        @test isfile(joinpath(P.datadir, "inlet_profiles", "$(mid)_fuel_value.csv"))
    end
    # the Stage-4 initial state (§7.3): T from the adiabatic mixing enthalpy, between T₀ and T_ad + 30 K
    j2 = JetProblem(P, "T12x16", resolve_switches(2, Dict{String,Any}("REACTIONS" => "off", "ENERGY" => "frozen")); inlet_data = prof)
    ui = jet_initial_energy(j4, j3, jet_initial_reacting(j3, j2, jet_initial(j2)))
    Ti = [ui[SyngasJet.T_idx(l4, c)] for c in 1:j4.nc]
    println("  [energy] adiabatic-enthalpy initial state on T12x16: T in [$(minimum(Ti)), $(maximum(Ti))] K")
    @test minimum(Ti) >= P.T0 - 1e-6 && maximum(Ti) <= 2272.0
    # the heat-release homotopy θ_h (§7.3): θ_h = 1 is the model bit for bit; θ_h = 0 removes the formation enthalpies, so at
    # T ≡ T₀ (where the sensible parts cancel against the inlets) the reaction contributes nothing to the energy rows
    F1 = zeros(l4.N); SyngasJet.residual!(j4, F1, u4v; pseudo = false)
    j4.theta_h = 1.0; Fb = zeros(l4.N); SyngasJet.residual!(j4, Fb, u4v; pseudo = false); @test Fb == F1
    j4.theta_h = 0.0; F0h = zeros(l4.N); SyngasJet.residual!(j4, F0h, u4v; pseudo = false); j4.theta_h = 1.0
    kTs = [SyngasJet.T_idx(l4, c) for c in 1:j4.nc]; kn = setdiff(1:l4.N, kTs)
    @test F0h[kn] == F1[kn] && F0h[kTs] != F1[kTs]
    # same-mesh prolongation of an energy state reproduces it (ρh averaged, T recovered from h)
    up = SyngasJet.prolong(j4, ui, j4)
    @test maximum(abs(up[SyngasJet.T_idx(l4, c)] - ui[SyngasJet.T_idx(l4, c)]) for c in 1:j4.nc) <= 1e-8
    # the T step guard: never past the fraction to boundary of the NASA range, and |ΔT| ≤ ΔT_max
    du = zeros(l4.N); kT = SyngasJet.T_idx(l4, 1); du[kT] = -1e5
    s, gi = SyngasJet.step_guard(j4, du, ui)
    @test gi == kT && ui[kT] + s * du[kT] >= j4.Tlim[1] + (1 - P.guard_tau) * (ui[kT] - j4.Tlim[1]) - 1e-9 && s * 1e5 <= P.guard_dT + 1e-9
end

end # testset
