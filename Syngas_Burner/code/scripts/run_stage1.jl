# Stage 1 driver (guide §14.3): fully developed turbulent pipe flow in 1D, k-ω with wall functions, on the jet blocks of
# M0, M0x2, M0x4 and the sensitivity cases of the run file; every case from the initial state of §7.3 through the
# pseudo-time march and the steady solve, every accepted pseudo-step cached; then the manufactured solutions (G1.3), the AD
# spot check and the persistent-LU check (§11.10), the mesh estimate (G1.4), the wall-function gates (G1.5w), the expected
# magnitudes (G1.6), the exit-profile validation (G1.7), the verification V0 against the reference's fuel-inlet lines (G1.8),
# positivity and the final Newton iterations (G1.9), and the inlet profiles for Stage 2. Exits (never starts Stage 2).
#
#   julia --project -t <threads> scripts/run_stage1.jl runs/stage1_default.toml
#
# Runs on [workstation] only (guide §16.3).

using SyngasJet
using SyngasJet: write_csv, fmt17, graded, fuel_inlet_Y, density, pipe_fields, u1_idx, lk1_idx, lw1_idx, G1_idx, jacobian_fn,
                 ptc_on!, ptc_off!, residual!, step_guard, is_log_unknown, nunknowns, interp_lin, block, mesh_id64,
                 print_switches, ad_spot_check, comsol_col, decode_str, KOmega, kays_crawford
using Printf, TOML, Dates, LinearAlgebra, Random, SparseArrays

const ROOT = normpath(joinpath(@__DIR__, ".."))
const T_START = time()

passfail(b::Bool) = b ? "pass" : "FAIL"

function main(runfile)
    run = read_run(runfile)
    run.stage == 1 || error("run_stage1.jl needs a stage-1 run file")
    gates = TOML.parsefile(joinpath(ROOT, "test", "gates.toml"))
    P0 = read_parameters(; overrides = run.numerics)
    st = run.stage_table
    outdir = joinpath(ROOT, "output_stage1", run.mesh, run.name)
    ex(name) = joinpath(outdir, "exports", name)
    mkpath(joinpath(outdir, "exports"))
    println("="^110)
    println("Stage 1 — fully developed turbulent pipe flow, 1D, k-ω with wall functions (guide §14.3)")
    println("run file: $(runfile)   started $(Dates.now())   host $(gethostname())   julia $(VERSION), $(Threads.nthreads()) threads")
    println("git commit: ", SyngasJet.git_commit())
    print_status_counts(stdout, P0)
    th = Thermo(P0); ch = Chemistry(P0, th.nasa)
    Yf = fuel_inlet_Y(P0, ch)
    rhoF = density(P0, ch, Yf, P0.T0)
    @printf("fuel density at T0: %.15g kg/m3; mdot_jet/(2π) = %.15g kg/s/rad\n", rhoF, rhoF * P0.U_jet * (P0.D / 2)^2 / 2)
    gate_rows = Vector{Vector{Any}}()
    addgate!(g, item, value, crit, res) = push!(gate_rows, Any[g, item, value, crit, res])

    # ------------------------------------------------------------------------------------------------------------ cases
    base_sw = Dict{String,Any}(String(k) => v for (k, v) in TOML.parse(run.text)["switches"])
    results = Dict{String,Any}()
    case_rows = Vector{Vector{Any}}()
    for c in st["cases"]
        cname = c["name"]
        line = get(c, "line", nothing)           # a wall-resolved radial line (N, h_min) instead of a 2D mesh's jet block
        mid = line === nothing ? c["mesh"] : "W$(Int(line["N"]))"
        key = "$(mid)/$(cname)"
        swd = merge(base_sw, Dict{String,Any}(get(c, "switches", Dict{String,Any}())))
        sw = resolve_switches(1, swd)
        nov = merge(Dict{Symbol,Float64}(run.numerics), Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in get(c, "numerics", Dict())))
        Pc = read_parameters(; overrides = nov)
        mu = sw.MU_MODEL === :constant ? Pc.mu_mix : Pc.TNF_nu * rhoF
        diag = get(c, "diagnostic", Dict{String,Any}())
        shear = Symbol(get(diag, "shear_face_mean", "arithmetic"))
        if line === nothing
            m = build_mesh(Pc, mid)
            pb = PipeProblem(Pc, m, sw; rho = rhoF, mu = mu, shear_mean = shear)
            msha = m.sha256
        else
            NL = Int(line["N"]); hL = Float64(line["h_min"]); RL = Pc.D / 2
            rfL = graded(NL, RL; q = SyngasJet.q_from_hmin(NL, RL, hL, :right), fine = :right)
            pb = PipeProblem(Pc, rfL, sw; rho = rhoF, mu = mu, shear_mean = shear, id = mid)
            m = (sha256 = string(pb.mesh_id, base = 16), line = (N = NL, h_min = hL))
            msha = m.sha256
        end
        u, init = pb.wall === :integrate ? SyngasJet.pipe_initial_wallresolved(pb) : pipe_initial(pb)   # F2-2
        cdir = joinpath(ROOT, "output_stage1", mid, cname)
        mkpath(cdir)
        write_manifest(cdir; stage = 1, run = run, P = Pc, sw = sw, meshes = Dict(mid => msha),
                       solver = Dict{String,Any}("linear" => "umfpack", "jacobian" => "dense ForwardDiff, chunk 12",
                                                 "julia_threads" => Threads.nthreads()),
                       extra = Dict{String,Any}("case" => cname, "layout_N" => nunknowns(pb), "mu_Pa_s" => mu,
                                                "rho_fuel" => rhoF, "shear_face_mean" => String(shear),
                                                "diagnostic_only" => shear !== :arithmetic))
        println("-"^110)
        @printf("case %s: N = %d cells (h_min %.4g µm at the wall), %d unknowns, μ = %.6g Pa s, WF_FORM %s, Γ_pen %.0e μ, F_BETA_STAR %s, CFL0 %g, shear face mean %s\n",
                key, pb.N, 1e6 * pb.dr[end], nunknowns(pb), mu, sw.WF_FORM, Pc.gamma_pen, sw.F_BETA_STAR, Pc.cfl0, shear)
        @printf("  initial state: c/U_b = %.6f, k0 = %.6g m2/s2, ω0 = %.6g 1/s, Blasius f = %.6g (Re %.6g)\n",
                init.c_over_Ub, init.k0, init.omega0, init.f_blasius, init.Re)
        t0 = time()
        u, hist, status, final = ptc_solve!(pb, u, Pc; outdir = cdir, label = "s1 $(mid) $(cname)", cfl0 = Pc.cfl0)
        wall = time() - t0
        polished = false
        if status === :converged
            grp = group_residuals(pb, u)
            worst = maximum(v[1] for v in values(grp))
            if worst > gates["G1_1"]["rel_tol"]
                cp(joinpath(cdir, "steady.bin"), joinpath(cdir, "steady_prepolish.bin"); force = true)
                plu = AffineLU(); S = SyngasJet.kernel_services(pb, plu)
                pol = newton_affine!(u, (F, x) -> residual!(pb, F, x), S; rtol = Pc.polish_rtol, max_iter = Int(Pc.polish_iter),
                                     alpha_init = 1.0, afrac = Pc.afrac, alpha_min = Pc.alpha_min, final_correction = true,
                                     guard = (du, x) -> step_guard(pb, du, x))
                save_state!(cdir, "steady.bin", u; stage = 1, mesh_id = pb.mesh_id, cfl = Inf)
                polished = true
                @printf("  polish (worst relative residual %.2e > %.0e): %s in %d it\n", worst, gates["G1_1"]["rel_tol"],
                        pol.reason, pol.iterations)
            end
        end
        grp = group_residuals(pb, u)
        d = pipe_diagnostics(pb, u; yplus_lo = Float64(gates["G1_6"]["yplus_fit_lo"]),
                             yplus_hi_frac = Float64(gates["G1_6"]["yplus_fit_hi_over_Rplus"]))
        nacc = count(h -> h.accepted, hist); nrej = count(h -> !h.accepted, hist)
        @printf("  %s: %d pseudo-steps (%d rejected), final solve %s it, %.2f s; f = %.6f, U_c/U_b = %.6f, y_P+ = %.4f, ω_P/ω_log = %.4f, ω_P/ω_vis = %.4f\n",
                status, nacc, nrej, final === nothing ? "-" : string(final.iterations), wall, d.f, d.Uc_over_Ub, d.yP_plus,
                d.omega_P_over_log, d.omega_P_over_vis)
        @printf("  momentum budget %.2e, bulk flow %.2e; worst relative residual per group: %s\n", d.momentum_budget_rel,
                d.bulk_rel, join(["$(g) $(@sprintf("%.1e", v[1]))" for (g, v) in sort(collect(grp); by = first)], ", "))
        # exports of the case (from the converged state and from the cached pseudo-steps)
        write_csv(ex("profile_$(mid)_$(cname).csv"), ["r_m", "r_over_R", "u_ms", "k_m2s2", "omega_1s", "muT_over_mu", "yplus", "uplus"],
                  [[pb.rc[i], pb.rc[i] / pb.R, d.U[i], d.k[i], d.omega[i], d.muT_over_mu[i], d.yplus[i], d.uplus[i]] for i in 1:pb.N])
        write_csv(ex("history_$(mid)_$(cname).csv"), ["n", "cfl", "mu", "iterations", "err_est", "theta", "alpha", "worst_rel",
                                                       "worst_row", "linres", "accepted", "reason"],
                  [[h.n, h.cfl, h.mu, h.iterations, h.err_est, h.theta, h.alpha, h.worst_rel,
                    h.worst_row > 0 ? decode_str(pb, h.worst_row) : "", h.linres, h.accepted, h.reason] for h in hist])
        brows = Vector{Vector{Any}}()
        for h in hist
            h.accepted || continue
            uc, _ = load_state(joinpath(cdir, "ptc", @sprintf("n%05d.bin", h.n)))
            dd = pipe_diagnostics(pb, uc; yplus_lo = 30.0, yplus_hi_frac = 0.2)
            push!(brows, Any[h.n, dd.momentum_budget_rel, dd.bulk_rel, dd.f, dd.Uc_over_Ub])
        end
        write_csv(ex("balances_$(mid)_$(cname).csv"), ["n", "momentum_budget_rel", "bulk_rel", "f", "Uc_over_Ub"], brows)
        results[key] = (pb = pb, u = u, d = d, status = status, final = final, hist = hist, wall = wall, sw = sw, P = Pc,
                        grp = grp, polished = polished, mesh = m)
        gr(gsym) = haskey(grp, gsym) ? grp[gsym][1] : NaN
        push!(case_rows, Any[mid, cname, status, nacc, nrej, final === nothing ? -1 : final.iterations, wall, polished,
                             pb.N, pb.dr[end], mu, d.f, d.Uc_over_Ub, d.tau_w, d.utau, d.G, d.yP_plus, d.yP_plus_uk,
                             d.omega_P_over_log, d.omega_P_over_vis, d.kmax_over_utau2, d.uplus30, d.uplus100, d.Rplus,
                             d.B_cells, d.B_min, d.B_mean, d.B_max, d.momentum_budget_rel, d.bulk_rel,
                             gr(:u), gr(:k), gr(:w), gr(:G), minimum(d.k), minimum(d.omega)])
    end
    write_csv(ex("cases.csv"), ["mesh", "case", "status", "pseudo_steps", "rejected", "final_iterations", "wall_s", "polished",
                                "N", "h_min_m", "mu_Pa_s", "f", "Uc_over_Ub", "tau_w_Pa", "u_tau_ms", "G_Pa_m", "yP_plus",
                                "yP_plus_uk", "omegaP_over_log", "omegaP_over_vis", "kmax_over_utau2", "uplus_30",
                                "uplus_100", "Rplus", "B_cells", "B_min", "B_mean", "B_max", "momentum_budget_rel",
                                "bulk_rel", "relres_u", "relres_k", "relres_w", "relres_G", "k_min", "omega_min"], case_rows)
    conv(k) = haskey(results, k) && results[k].status === :converged
    def = ["M0/default", "M0x2/default", conv("M0x4/default") ? "M0x4/default" : "M0x4/cfl0-100"]
    fbl = P0.init_blasius_a * (rhoF * P0.U_jet * P0.D / P0.mu_mix)^(-P0.init_blasius_b)      # Blasius f at Re 29,363
    # path independence: the same case from the default march and from CFL0 = 100 (a path device, §12.4)
    for mid in ("M0", "M0x2")
        a, b = "$mid/default", "$mid/cfl0-100"
        (conv(a) && conv(b)) || continue
        ra, rb = results[a], results[b]
        du = maximum(abs.(ra.d.U .- rb.d.U)) / maximum(abs.(ra.d.U))
        dk = maximum(abs.(log.(ra.d.k) .- log.(rb.d.k))); dw = maximum(abs.(log.(ra.d.omega) .- log.(rb.d.omega)))
        addgate!("path", "$mid converged state from CFL0 = 1 and CFL0 = 100", @sprintf("max rel Δu %.1e; max |Δ ln k| %.1e; max |Δ ln ω| %.1e; f %.10f vs %.10f",
                 du, dk, dw, ra.d.f, rb.d.f), "reported (same steady state to the Newton tolerance)", (du < 1e-8 && dk < 1e-7 && dw < 1e-7) ? "pass" : "FAIL")
    end

    # ------------------------------------------------------------------------------------------------- G1.1, G1.2, G1.9
    for k in sort(collect(keys(results)))
        r = results[k]
        if r.status !== :converged
            addgate!("§12.4", "$k march (CFL0 $(r.P.cfl0), $(Int(r.P.max_iter_ptc)) Newton iterations per step)", string(r.status),
                     "converged", "FAIL")
            continue
        end
        addgate!("G1.1", "$k momentum budget G R²/2 = R τ_w", @sprintf("%.2e", r.d.momentum_budget_rel),
                 "<= $(gates["G1_1"]["rel_tol"])", passfail(r.d.momentum_budget_rel <= gates["G1_1"]["rel_tol"]))
        addgate!("G1.2", "$k bulk flow Σ ρ u r Δr = ṁ/(2π)", @sprintf("%.2e", r.d.bulk_rel), "<= $(gates["G1_2"]["rel_tol"])",
                 passfail(r.d.bulk_rel <= gates["G1_2"]["rel_tol"]))
        ok9 = minimum(r.d.k) > 0 && minimum(r.d.omega) > 0 && r.final.iterations <= gates["G1_9"]["newton_final_max_iter"]
        addgate!("G1.9", "$k positivity; final Newton iterations",
                 @sprintf("k_min %.3g, ω_min %.3g; %d it", minimum(r.d.k), minimum(r.d.omega), r.final.iterations),
                 "> 0; <= $(gates["G1_9"]["newton_final_max_iter"])", passfail(ok9))
    end

    # ------------------------------------------------------------------------------------------------------- G1.3 MMS
    g3 = gates["G1_3"]
    mrows = Vector{Vector{Any}}()
    for q in st["mms_q"]
        errs = Float64[]
        for N in st["mms_N"]
            _, _, _, e = pipe_mms(Int(N), P0.D / 2, P0.mu_mix, P0.U_jet; q = Float64(q))
            push!(errs, e)
            ordr = length(errs) > 1 ? log(errs[end-1] / errs[end]) / log(2) : NaN
            push!(mrows, Any[q, N, e, ordr])
        end
        pfin = log(errs[end-1] / errs[end]) / log(2)
        addgate!("G1.3", "MMS L∞ order, q = $(q) (N $(st["mms_N"][end-1]) → $(st["mms_N"][end]))",
                 @sprintf("%.4f (all pairs: %s)", pfin, join([@sprintf("%.3f", log(errs[i] / errs[i+1]) / log(2)) for i in 1:length(errs)-1], ", ")),
                 "$(g3["order"]) ± $(g3["order_tol"])", passfail(abs(pfin - g3["order"]) <= g3["order_tol"]))
    end
    write_csv(ex("mms.csv"), ["q", "N", "Linf_error_ms", "order_vs_previous"], mrows)

    # ----------------------------------------------------------------------- §11.10 steps 1 and 5: LU reuse; AD spot check
    if conv("M0/default")
        r = results["M0/default"]; pb = r.pb
        jf = jacobian_fn(pb)
        J = jf(r.u)
        plu = AffineLU()
        b = randn(MersenneTwister(1), size(J, 1))
        x1, ok1 = factor_solve!(plu, J, b)
        x2, ok2 = factor_solve!(plu, J, b)
        x3 = resolve(plu, b)
        lu_ok = ok1 && ok2 && plu.n_symbolic == 1 && plu.n_numeric == 1 && x1 == x2 && x3 == x1
        addgate!("§11.10-1", "persistent LU: second factorisation reuses the symbolic analysis; resolve without refactorising",
                 "symbolic $(plu.n_symbolic), numeric $(plu.n_numeric), linres $(@sprintf("%.1e", plu.last_linres))",
                 "1, 1, identical solutions (linres reported: random b, cond(J) ~ 1e14)", passfail(lu_ok))
        rng = MersenneTwister(Int(st["ad_check_seed"]))
        up = r.u .* (1 .+ st["ad_check_perturbation"] .* randn(rng, length(r.u)))
        f_off = (F, x) -> residual!(pb, F, x; pseudo = false)
        Joff = Matrix(SyngasJet.DenseADJacobian(f_off, length(up))(up))
        w_off, c_off = ad_spot_check(f_off, Joff, up; h_rel = P0.fd_spot_h, h_log = P0.fd_spot_h,
                                     is_log = j -> is_log_unknown(pb, j), columns = 1:length(up))
        ptc_on!(pb, r.u, 1.0)
        f_on = (F, x) -> residual!(pb, F, x)
        Jon = Matrix(SyngasJet.DenseADJacobian(f_on, length(up))(up))
        w_on, c_on = ad_spot_check(f_on, Jon, up; h_rel = P0.fd_spot_h, h_log = P0.fd_spot_h,
                                   is_log = j -> is_log_unknown(pb, j), columns = 1:length(up))
        ptc_off!(pb)
        addgate!("§11.10-5", "AD against central differences, all $(length(up)) columns, perturbed converged M0 state",
                 @sprintf("worst %.1e (column %s) steady; %.1e (%s) with the pseudo-time terms", w_off, decode_str(pb, c_off),
                          w_on, decode_str(pb, c_on)), "<= $(P0.fd_spot_tol)", passfail(max(w_off, w_on) <= P0.fd_spot_tol))
        for k in ("M0/default", "M0x2/default")
            conv(k) || continue
            Jd = Matrix(jacobian_fn(results[k].pb)(results[k].u))
            sv = svdvals(Jd)
            addgate!("§9.9", "$k singular values of the steady Jacobian", @sprintf("σ_max %.3e, σ_min %.3e, cond %.3e",
                     maximum(sv), minimum(sv), maximum(sv) / minimum(sv)), "reported", "reported")
        end
    end

    # ------------------------------------------------------------------------------------------------ G1.4 mesh estimate
    gb = gates["budget"]
    rr = Vector{Vector{Any}}()
    if all(conv, def)
        dm = [results[k].d for k in def]
        hs = [results[k].pb.dr[end] for k in def]
        for (name, sym) in (("f", :f), ("U_c/U_b", :Uc_over_Ub), ("u+ at y+ = 30", :uplus30), ("u+ at y+ = 100", :uplus100),
                            ("max k/u_tau^2", :kmax_over_utau2))
            y = [getproperty(x, sym) for x in dm]
            r1 = richardson2(y[1], y[2], gb["richardson_r_min"], gb["richardson_p_budget"])
            r2 = richardson2(y[1], y[2], gb["richardson_r_min"], gb["richardson_p_reported"])
            po = observed_order(y[3], y[2], y[1], hs[2] / hs[3], hs[1] / hs[2])
            push!(rr, Any[name, y[1], y[2], y[3], r1.yinf, r1.E, r2.yinf, r2.E, po])
            ptxt = isnan(po) ? "not convergent (|y_M0 − y_M0x2| ≤ |y_M0x2 − y_M0x4|)" : @sprintf("%.3f", po)
            addgate!("G1.4", "two-level estimate of $name (M0, M0x2; r = $(gb["richardson_r_min"])); M0x4 from $(def[3])",
                     @sprintf("M0 %.6g, M0x2 %.6g, M0x4 %.6g; y∞ (p=1) %.6g, E_ours %.3g (%.3f %%); y∞ (p=2) %.6g; observed order (3 levels): %s",
                              y[1], y[2], y[3], r1.yinf, r1.E, 100 * r1.E / abs(y[2]), r2.yinf, ptxt),
                     "reported (no threshold; ≤ 0.25 % pre-paper, O-28)", "reported")
        end
        write_csv(ex("richardson.csv"), ["quantity", "M0", "M0x2", "M0x4", "yinf_p1", "E_ours_p1", "yinf_p2", "E_p2", "observed_order"], rr)
    end

    # ----------------------------------------------------------------------------------------------- G1.5w wall functions
    g5 = gates["G1_5w"]
    for mid in ("M0", "M0x2")       # the default Γ_pen is 1e4 μ since the Stage-1 gate (F1-5); the gate pair is 1e4 → 1e5 μ
        a, b = "$mid/default", "$mid/gpen-1e5"
        (conv(a) && conv(b)) || continue
        df = abs(results[b].d.f - results[a].d.f) / results[a].d.f
        addgate!("G1.5w", "$mid Γ_pen $(@sprintf("%.0e", results[a].P.gamma_pen)) → $(@sprintf("%.0e", results[b].P.gamma_pen)) μ: change of f",
                 @sprintf("%.2e (f %.8f → %.8f)", df, results[a].d.f, results[b].d.f), "<= $(g5["f_rel_change"])",
                 passfail(df <= g5["f_rel_change"]))
        c3 = "$mid/gpen-1e3"
        if conv(c3)
            d3 = abs(results[c3].d.f - results[a].d.f) / results[a].d.f
            addgate!("G1.5w", "$mid Γ_pen 1e3 (the guide-v1.0 value) → default: change of f", @sprintf("%.2e (f %.8f → %.8f)", d3,
                     results[c3].d.f, results[a].d.f), "reported (failed G1.5w at the Stage-1 gate; F1-5)", "reported")
        end
    end
    # the diagnostic harmonic face viscosity (F1-4): what the arithmetic corner mean costs on these meshes
    for mid in ("M0", "M0x2", "M0x4")
        a = mid == "M0x4" ? def[3] : "$mid/default"; b = "$mid/harmonic-shear"
        (conv(a) && conv(b)) || continue
        addgate!("F1-4", "$mid shear face mean arithmetic (model) vs harmonic (diagnostic)",
                 @sprintf("f %.6f vs %.6f (Blasius %+.2f %% vs %+.2f %%); U_c/U_b %.5f vs %.5f; B mean %.3f vs %.3f; u+(30) %.3f vs %.3f",
                          results[a].d.f, results[b].d.f, 100 * (results[a].d.f / fbl - 1), 100 * (results[b].d.f / fbl - 1),
                          results[a].d.Uc_over_Ub, results[b].d.Uc_over_Ub, results[a].d.B_mean, results[b].d.B_mean,
                          results[a].d.uplus30, results[b].d.uplus30), "diagnostic (reported)", "reported")
    end
    for form in ("default", "wf-log")
        for mid in ("M0", "M0x2")
            k = "$mid/$form"; conv(k) || continue
            d = results[k].d
            addgate!("G1.5w", "$k wall cell (WF_FORM $(results[k].sw.WF_FORM))",
                     @sprintf("y_P+ %.4f (u_k scale %.4f); ω_P/ω_log %.4f; ω_P/ω_vis %.4f; f %.6f; U_c/U_b %.6f", d.yP_plus,
                              d.yP_plus_uk, d.omega_P_over_log, d.omega_P_over_vis, d.f, d.Uc_over_Ub), "reported (O-27)", "reported")
        end
        if conv("M0/$form") && conv("M0x2/$form")
            d0 = results["M0/$form"].d; d2 = results["M0x2/$form"].d
            addgate!("G1.5w", "M0 → M0x2 change ($form)", @sprintf("f %+.3f %%, U_c/U_b %+.3f %%", 100 * (d2.f / d0.f - 1),
                     100 * (d2.Uc_over_Ub / d0.Uc_over_Ub - 1)), "reported (O-27)", "reported")
        end
    end

    # ------------------------------------------- G1.5 and the 1D wall-resolved check (Stage-1 gate answer, item 5; reports only)
    g15 = gates["G1_5"]
    wr = sort([k for k in keys(results) if startswith(k, "W") && endswith(k, "/integrate")]; by = k -> results[k].pb.N)
    if conv("W48/integrate") && conv("W48/integrate-cfl1")        # path independence of the wall-resolved state (F2-2)
        ra, rb = results["W48/integrate"], results["W48/integrate-cfl1"]
        du = maximum(abs.(ra.d.U .- rb.d.U)) / maximum(abs.(ra.d.U))
        dk = maximum(abs.(log.(ra.d.k) .- log.(rb.d.k))); dw = maximum(abs.(log.(ra.d.omega) .- log.(rb.d.omega)))
        addgate!("path", "W48 :integrate from CFL0 = 100 and CFL0 = 1", @sprintf("max rel Δu %.1e; max |Δ ln k| %.1e; max |Δ ln ω| %.1e",
                 du, dk, dw), "reported (same steady state to the Newton tolerance)", (du < 1e-8 && dk < 1e-7 && dw < 1e-7) ? "pass" : "FAIL")
    end
    wrows = Vector{Vector{Any}}()
    for k in wr
        r = results[k]; conv(k) || (addgate!("G1.5", "$k converged", string(r.status), "converged", "FAIL"); continue)
        d = r.d; yp1 = d.yplus[end]
        push!(wrows, Any[k, r.pb.N, r.pb.dr[end], yp1, d.f, d.f / fbl - 1, d.Uc_over_Ub, d.B_min, d.B_mean, d.B_max, d.B_cells,
                         maximum(d.k), r.pb.rc[argmax(d.k)] / r.pb.R, d.k[1], d.omega[1]])
        addgate!("G1.5", "$k first cell centre y+ (u_τ from the wall shear)", @sprintf("%.4f", yp1), "<= $(g15["yplus_max"])",
                 yp1 <= g15["yplus_max"] ? "pass" : "reported (above 1: not a G1.5 level)")
        addgate!("wall-resolved", "$k (:integrate, C_w $(r.P.omega_wall_factor)): f, B, U_c/U_b",
                 @sprintf("f %.6f (%+.2f %% against Blasius); B %.3f … %.3f (mean %.3f, %d cells); U_c/U_b %.5f; k max %.3f at r/R %.3f",
                          d.f, 100 * (d.f / fbl - 1), d.B_min, d.B_max, d.B_mean, d.B_cells, d.Uc_over_Ub, maximum(d.k),
                          r.pb.rc[argmax(d.k)] / r.pb.R), "reported (check only; the model keeps wall functions)", "reported")
    end
    write_csv(ex("wall_resolved.csv"), ["case", "N", "h_min_m", "yplus_first_centre", "f", "f_rel_blasius", "Uc_over_Ub", "B_min",
                                        "B_mean", "B_max", "B_cells", "k_max", "r_over_R_kmax", "k_axis", "omega_axis"], wrows)
    for k in wr
        k2 = replace(k, "/integrate" => "/integrate-cw20")
        (conv(k) && conv(k2)) || continue
        dcw = abs(results[k2].d.f - results[k].d.f) / results[k].d.f
        addgate!("G1.5", "$(split(k, "/")[1]) C_w 10 → 20: change of f", @sprintf("%.2e (f %.8f → %.8f)", dcw, results[k].d.f, results[k2].d.f),
                 "<= $(g15["f_rel_change"])", passfail(dcw <= g15["f_rel_change"]))
    end
    lv = [k for k in wr if conv(k) && results[k].d.yplus[end] <= g15["yplus_max"]]
    if length(lv) >= 3
        a, b, c3 = lv[end], lv[end-1], lv[end-2]                    # finest, medium, coarsest of the y+ ≤ 1 levels
        ha, hb, hc = results[a].pb.dr[end], results[b].pb.dr[end], results[c3].pb.dr[end]
        for (nm, sym) in (("f", :f), ("U_c/U_b", :Uc_over_Ub), ("B mean", :B_mean))
            ya, yb, yc = getproperty(results[a].d, sym), getproperty(results[b].d, sym), getproperty(results[c3].d, sym)
            po = observed_order(ya, yb, yc, hb / ha, hc / hb)
            rx = richardson2(yb, ya, hb / ha, isnan(po) ? 2.0 : po)
            addgate!("wall-resolved", "$nm over $(c3), $(b), $(a)", @sprintf("%.6g, %.6g, %.6g; observed order %s; y∞ %.6g",
                     yc, yb, ya, isnan(po) ? "not convergent" : @sprintf("%.3f", po), rx.yinf), "reported", "reported")
        end
    end
    # the k and ω profiles of the finest wall-resolved line against the wall functions (M0x2) and the reference's inlet line
    if !isempty(lv) && conv("M0x2/default")
        a = lv[end]; pa = results[a].pb; da = results[a].d
        ka(x) = x <= pa.rc[1] ? da.k[1] : interp_lin(pa.rc, da.k, x)
        wa(x) = x <= pa.rc[1] ? da.omega[1] : interp_lin(pa.rc, da.omega, x)
        ua(x) = x <= pa.rc[1] ? da.U[1] : interp_lin(pa.rc, da.U, x)
        pw = results["M0x2/default"].pb; dw = results["M0x2/default"].d
        rel = [(ka(pw.rc[i]) / dw.k[i] - 1, wa(pw.rc[i]) / dw.omega[i] - 1, ua(pw.rc[i]) - dw.U[i]) for i in 1:pw.N if pw.rc[i] <= pa.rc[end]]
        rmsx(v) = sqrt(sum(abs2, v) / length(v))
        addgate!("wall-resolved", "$a against M0x2 wall functions at the M0x2 cell centres",
                 @sprintf("k RMS %.1f %%, ω RMS %.1f %%, u RMS %.3f m/s; axis k %.3f vs %.3f, ω %.4g vs %.4g, U_c %.3f vs %.3f m/s",
                          100 * rmsx(first.(rel)), 100 * rmsx(getindex.(rel, 2)), rmsx(last.(rel)), da.k[1], dw.k[1], da.omega[1],
                          dw.omega[1], da.U[1], dw.U[1]), "reported", "reported")
        refp = joinpath(ROOT, "comsol_reference", "exports", "refine2", "fuel_inlet.txt")
        if isfile(refp)
            names, D = read_comsol_export(refp)
            ir, iw, ik, io = comsol_col(names, "r"), comsol_col(names, "w"), comsol_col(names, "k"), comsol_col(names, "om")
            sel = [j for j in axes(D, 1) if D[j, ir] <= pa.rc[end]]
            dk = [ka(D[j, ir]) / D[j, ik] - 1 for j in sel]; dwm = [wa(D[j, ir]) / D[j, io] - 1 for j in sel]
            du = [ua(D[j, ir]) - D[j, iw] for j in sel]
            addgate!("wall-resolved", "$a against refine2/fuel_inlet.txt ($(length(sel)) nodes inside our last cell centre)",
                     @sprintf("k RMS %.1f %%, ω RMS %.1f %%, u RMS %.3f m/s; axis k %.3f vs %.3f, ω %.4g vs %.4g, U_c %.3f vs %.3f m/s",
                              100 * rmsx(dk), 100 * rmsx(dwm), rmsx(du), da.k[1], D[argmin(D[:, ir]), ik], da.omega[1],
                              D[argmin(D[:, ir]), io], da.U[1], D[argmin(D[:, ir]), iw]), "reported", "reported")
        end
    end

    # ------------------------------------------------------------------------------------------ G1.6 expected magnitudes
    g6 = gates["G1_6"]
    for k in def
        conv(k) || continue
        d = results[k].d
        okf = abs(d.f / fbl - 1) <= g6["f_blasius_rel"]
        oku = g6["Uc_over_Ub"][1] <= d.Uc_over_Ub <= g6["Uc_over_Ub"][2]
        okb = d.B_cells > 0 && g6["B_log_range"][1] <= d.B_min && d.B_max <= g6["B_log_range"][2]
        addgate!("G1.6", "$k f against Blasius $(round(fbl; digits = 5))", @sprintf("%.6f (%+.2f %%)", d.f, 100 * (d.f / fbl - 1)),
                 "within ±$(100 * g6["f_blasius_rel"]) %", passfail(okf))
        addgate!("G1.6", "$k U_c/U_b", @sprintf("%.5f", d.Uc_over_Ub), "in $(g6["Uc_over_Ub"])", passfail(oku))
        addgate!("G1.6", "$k log-law intercept B over $(g6["yplus_fit_lo"]) ≤ y+ ≤ $(g6["yplus_fit_hi_over_Rplus"]) R+ (R+ = $(round(d.Rplus; digits = 1)))",
                 @sprintf("%d cells: B %.3f … %.3f (mean %.3f)", d.B_cells, d.B_min, d.B_max, d.B_mean), "in $(g6["B_log_range"])",
                 passfail(okb))
    end

    # -------------------------------------------------------------------------------------------- G1.7 LDV exit profile
    if conv("M0x2/mu-fuel")
        r = results["M0x2/mu-fuel"]; pb = r.pb
        fl = only(filter(f -> f.name == "ldv_d00", read_flameA(P0)))
        uz = fl.data[:, findfirst(==("uz"), fl.columns)]
        ic = argmin(abs.(fl.r)); Ucd = uz[ic]
        Ucm = r.d.U[1]
        lrows = Vector{Vector{Any}}(); dpos = Float64[]; dneg = Float64[]
        for i in eachindex(uz)
            a = abs(fl.r[i])
            um = a <= pb.rc[1] ? r.d.U[1] : interp_lin(pb.rc, r.d.U, a)
            isnan(um) && (push!(lrows, Any[fl.r[i], a / pb.R, uz[i] / Ucd, NaN, NaN, "excluded (beyond the last cell centre)"]); continue)
            dlt = um / Ucm - uz[i] / Ucd
            push!(fl.r[i] >= 0 ? dpos : dneg, dlt)
            push!(lrows, Any[fl.r[i], a / pb.R, uz[i] / Ucd, um / Ucm, dlt, fl.r[i] >= 0 ? "r>=0" : "r<0"])
        end
        write_csv(ex("ldv_exit_g17.csv"), ["r_m", "abs_r_over_R", "data_u_over_Uc", "model_u_over_Uc", "difference", "side"], lrows)
        rms(v) = isempty(v) ? NaN : sqrt(sum(abs2, v) / length(v))
        addgate!("G1.7", "MU_MODEL = :fuel_value (Re $(round(rhoF * P0.U_jet * P0.D / r.pb.mu; digits = 0))) u/U_c against ldv_d00 (u/U_c of each)",
                 @sprintf("RMS %.4f (r ≥ 0: %.4f over %d; r < 0: %.4f over %d); U_c model %.2f m/s (U_c/U_b %.4f), data %.2f m/s",
                          rms(vcat(dpos, dneg)), rms(dpos), length(dpos), rms(dneg), length(dneg), Ucm, Ucm / P0.U_jet, Ucd),
                 "reported (data: U_c/U_b ≈ 1.32, bulk 79–80 m/s)", "reported")
    end

    # ------------------------------------------------------------------------------------- G1.8 verification V0 (COMSOL)
    g8 = gates["G1_8"]
    vrows = Vector{Vector{Any}}()
    refdir = joinpath(ROOT, "comsol_reference", "exports")
    if all(conv, ["M0/default", "M0x2/default", "M0x2/gpen-1e5"]) && isdir(refdir)
        lines = Dict{String,Any}()
        for v in ("original", "refine2")
            names, D = read_comsol_export(joinpath(refdir, v, "fuel_inlet.txt"))
            ir, iw, ik, io = comsol_col(names, "r"), comsol_col(names, "w"), comsol_col(names, "k"), comsol_col(names, "om")
            o = sortperm(D[:, ir])
            lines[v] = (r = D[o, ir], w = D[o, iw], k = D[o, ik], om = D[o, io])
            write_csv(ex("comsol_fuel_inlet_$v.csv"), ["r_m", "w_axial_ms", "k_m2s2", "omega_1s"],
                      [[D[j, ir], D[j, iw], D[j, ik], D[j, io]] for j in o]; comments = ["comsol_reference/exports/$v/fuel_inlet.txt (COMSOL's w is axial)"])
        end
        names, D = read_comsol_export(joinpath(refdir, "original", "radial_0D.txt"))
        ir, iw = comsol_col(names, "r"), comsol_col(names, "w")
        exitc = D[argmin(D[:, ir]), iw]
        uc0 = results["M0/default"].d.U[1]; uc2 = results["M0x2/default"].d.U[1]; ucs = results["M0x2/gpen-1e5"].d.U[1]
        uref = lines["refine2"].w[1]                                    # the node at r = 0 (smallest r)
        Eo = abs(uc2 - uc0) / (gb["richardson_r_min"]^gb["richardson_p_budget"] - 1)
        Ei = g8["E_refiter_rel"] * abs(uref)
        Es = abs(ucs - uc2)
        budget = Eo + g8["E_refdisc_u"] + Ei + g8["E_props"] + Es
        diff8 = abs(uc2 - uref)
        push!(vrows, Any["V0 centerline u (M0x2) vs refine2 fuel_inlet (r = 0)", uc2, uref, uc2 - uref, Eo, g8["E_refdisc_u"], Ei,
                         g8["E_props"], Es, 0.0, budget, passfail(diff8 <= budget)])
        addgate!("G1.8", "V0: M0x2 centerline u against refine2/fuel_inlet.txt (r = 0)",
                 @sprintf("ours %.4f, ref %.4f, |diff| %.4f m/s; budget %.4f = E_ours %.4f + E_refdisc %.1f + E_refiter %.4f + E_props %.1f + E_smooth %.4f + E_wall 0",
                          uc2, uref, diff8, budget, Eo, g8["E_refdisc_u"], Ei, g8["E_props"], Es), "|diff| <= budget",
                 passfail(diff8 <= budget))
        push!(vrows, Any["M0 centerline u vs original fuel_inlet (r = 0)", uc0, lines["original"].w[1], uc0 - lines["original"].w[1],
                         NaN, NaN, NaN, NaN, NaN, NaN, NaN, "reported"])
        push!(vrows, Any["M0 centerline u vs original exit centerline (radial_0D)", uc0, exitc, uc0 - exitc, NaN, NaN, NaN, NaN,
                         NaN, NaN, NaN, "reported"])
        addgate!("G1.8", "M0 centerline u against original (inlet; exit radial_0D)",
                 @sprintf("ours %.4f; ref inlet %.4f (%+.4f); exit %.4f (%+.4f); U_c/U_b ours %.4f, ref exit %.4f", uc0,
                          lines["original"].w[1], uc0 - lines["original"].w[1], exitc, uc0 - exitc, uc0 / P0.U_jet, exitc / P0.U_jet),
                 "reported", "reported")
        for (k, v) in (("M0/default", "original"), ("M0x2/default", "refine2"))
            pb = results[k].pb; d = results[k].d; L = lines[v]
            du = Float64[]; dk = Float64[]; dw = Float64[]; nx = 0
            for j in eachindex(L.r)
                a = L.r[j]
                if a > pb.rc[end]
                    nx += 1; continue
                end
                um = a <= pb.rc[1] ? d.U[1] : interp_lin(pb.rc, d.U, a)
                km = a <= pb.rc[1] ? d.k[1] : interp_lin(pb.rc, d.k, a)
                wm = a <= pb.rc[1] ? d.omega[1] : interp_lin(pb.rc, d.omega, a)
                push!(du, um - L.w[j]); push!(dk, km / L.k[j] - 1); push!(dw, wm / L.om[j] - 1)
            end
            rmsv(x) = sqrt(sum(abs2, x) / length(x))
            push!(vrows, Any["$k u-profile RMS vs $v fuel_inlet (m/s); k, ω relative RMS", rmsv(du), rmsv(dk), rmsv(dw),
                             NaN, NaN, NaN, NaN, NaN, NaN, NaN, "reported ($(length(du)) nodes, $nx beyond the last cell centre)"])
            addgate!("G1.8", "$k profiles against $v/fuel_inlet.txt ($(length(du)) nodes; $nx beyond our last cell centre excluded)",
                     @sprintf("u RMS %.3f m/s (max |Δ| %.3f); k RMS %.1f %%; ω RMS %.1f %%; axis k ours %.3f ref %.3f, ω ours %.4g ref %.4g",
                              rmsv(du), maximum(abs, du), 100 * rmsv(dk), 100 * rmsv(dw), d.k[1], L.k[1], d.omega[1], L.om[1]),
                     "reported (no target for k, ω)", "reported")
        end
    else
        addgate!("G1.8", "V0", "not available (a case did not converge or the exports are missing)", "", "not available")
    end
    write_csv(ex("v0.csv"), ["comparison", "ours", "reference", "difference", "E_ours", "E_refdisc", "E_refiter", "E_props",
                              "E_smooth", "E_wall", "budget", "result"], vrows)

    # ---------------------------------------------------------------------------------------- task 9: the inlet profiles
    # the default (MU_MODEL = :constant) profile per mesh, and the MU_MODEL = :fuel_value profile of a "mu-fuel" case (Stage 5b)
    for mid in st["inlet_profile_meshes"], (cn, suffix, mum) in (("default", "", "constant"), ("mu-fuel", "_fuel_value", "fuel_value"))
        k = "$mid/$cn"; conv(k) || continue
        pb = results[k].pb; d = results[k].d
        write_csv(ex("inlet_profiles/$(mid)$(suffix).csv"), ["r_m", "u_ms", "k_m2s2", "omega_1s"],
                  [[pb.rc[i], d.U[i], d.k[i], d.omega[i]] for i in 1:pb.N];
                  comments = ["Fuel-inlet profile for Stages 2-5 on the jet block of mesh $mid (guide §6.2, §14.3 task 9): cell centres r,",
                              "axial velocity u, k, omega of the converged Stage-1 state (fully developed pipe flow, wall functions WF_FORM = blended,",
                              "MU_MODEL = $mum). Run $(get(ENV, "SYNGAS_RUN_NAME", "(see MANIFEST)")), commit $(SyngasJet.git_commit()),",
                              "parameters sha256 $(P0.sha256), mesh sha256 $(results[k].mesh.sha256).",
                              @sprintf("Bulk flow sum(rho u r dr) = mdot_jet/(2 pi) to %.1e relative; rho_fuel = %.15g kg/m3.", d.bulk_rel, pb.rho)])
    end

    # ------------------------------------------------------------------------------------------- manifest, gates, summary
    write_manifest(outdir; stage = 1, run = run, P = P0, sw = resolve_switches(1, base_sw),
                   meshes = Dict{String,String}(k => results[k].mesh.sha256 for k in keys(results)),
                   extra = Dict{String,Any}("cases" => sort(collect(keys(results)))))
    write_csv(joinpath(outdir, "gates_stage1.csv"), ["gate", "item", "value", "criterion", "result"], gate_rows)
    nf = count(r -> r[5] == "FAIL", gate_rows)
    wall = time() - T_START
    write_csv(joinpath(outdir, "summary.csv"), ["key", "value"],
              [["stage", 1], ["cases", length(results)], ["cases_converged", count(r -> r.status === :converged, values(results))],
               ["gate_items", length(gate_rows)], ["gate_items_failed", nf], ["wall_time_s", wall],
               ["julia_threads", Threads.nthreads()], ["host", gethostname()], ["params_sha256", P0.sha256]])
    println("="^110)
    println("GATE TABLE (Stage 1)")
    for r in gate_rows
        @printf("%-9s %-9s %s | %s | %s\n", r[1], r[5], r[2], r[3], r[4])
    end
    println("="^110)
    @printf("Stage 1 done in %.1f s; %d cases, %d gate items, %d FAIL. Outputs: %s\n", wall, length(results), length(gate_rows), nf, outdir)
    return nf
end

nf = main(length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "runs", "stage1_default.toml"))
exit(nf == 0 ? 0 : 1)
