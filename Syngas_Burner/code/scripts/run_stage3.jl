# Stage 3 driver (guide §14.5): eddy-dissipation reactions at frozen temperature (REACTIONS = :on, ENERGY = :frozen; the
# species in ℓ = ln Y). Each case is solved from its start: the converged Stage-2 state of the same mesh with the
# Burke–Schumann composition (§7.3, "stage2:<mesh>/<case>"), or the converged state of another Stage-3 case ("case:…"), with the
# pseudo-time march, the steady solve, and the recorded path devices (Stage-2 gate, item 3). Then the gates of §14.5 (G3.2–G3.6,
# G3.7 not available; G3.1 by scripts/remote/g31.sh; G3.8 deferred, Stage-2 gate item 6), the branch gates B1 and B2 (§7.5), the
# key outputs, the lip window against the burning reference (stalled), and the exports for the plots. Exits (never starts Stage 4).
#
#   julia --project -t <threads> scripts/run_stage3.jl runs/stage3_<name>.toml
#
# Runs on [workstation] only (guide §16.3).

using SyngasJet
using SyngasJet: write_csv, residual!, ptc_off!, interp_lin, decode_str, group_residuals, read_comsol_export, comsol_col,
                 identity_residuals, axis_line, radial_line, min_column_max, ad_spot_check, is_log_unknown, lY_idx, AffineLU,
                 kernel_services, step_guard, newton_affine!, save_state!, load_state, PTCStep, richardson2
using Printf, TOML, Dates, LinearAlgebra, Random, SparseArrays

const ROOT = normpath(joinpath(@__DIR__, ".."))
const T_START = time()
passfail(b::Bool) = b ? "pass" : "FAIL"

"""
A case's cached steady state stands in for its solve only if its manifest has the same parameter file, switches and numerics
rows, and src/ (except the post-processing in src/post2d.jl), data/ and the package files are unchanged since its commit.
"""
function reusable(cdir, sw, Pc)
    fs = joinpath(cdir, "steady.bin"); fm = joinpath(cdir, "MANIFEST.toml")
    (isfile(fs) && isfile(fm)) || return false, ""
    man = TOML.parsefile(fm)
    get(man, "params_sha256", "") == Pc.sha256 || return false, "parameter file differs"
    all(get(man["switches"], String(k), String(SyngasJet.SWITCH_REGISTRY[k].default)) == String(v) for (k, v) in pairs(sw)) || return false, "switches differ"
    all(get(man["numerics"], String(r.id), NaN) == getproperty(Pc, r.id) for r in Pc.rows if r.group == "numerics") ||
        return false, "numerics rows differ"
    old = String(get(man, "git_commit", "none"))
    ok = try
        success(`git -C $ROOT diff --quiet $old HEAD -- src data Project.toml Manifest.toml ':(exclude)src/post2d.jl' ':(exclude)src/linsolve.jl'`)
    catch
        false
    end
    ok || return false, "src, data or the package files differ from commit $old"
    return true, old
end

"Move a case directory's previous contents to previous/<its manifest's creation time>/ (nothing is deleted)."
function archive_case!(cdir)
    items = filter(!=("previous"), readdir(cdir))
    isempty(items) && return ""
    fm = joinpath(cdir, "MANIFEST.toml")
    tag = isfile(fm) ? replace(String(get(TOML.parsefile(fm), "created", "unknown")), ":" => "") : "unknown"
    dst = joinpath(cdir, "previous", tag); k = 1
    while ispath(dst)
        dst = joinpath(cdir, "previous", "$(tag)_$k"); k += 1
    end
    mkpath(dst)
    for it in items
        mv(joinpath(cdir, it), joinpath(dst, it))
    end
    return dst
end

"The Stage-2 problem a Stage-2 cached state belongs to (species in Y, the Stage-2 switches of its manifest)."
function stage2_problem(P, mesh, cdir2)
    man = TOML.parsefile(joinpath(cdir2, "MANIFEST.toml"))
    sw2 = resolve_switches(2, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
    return JetProblem(P, mesh, sw2), sw2
end

function main(runfile)
    run = read_run(runfile)
    run.stage == 3 || error("run_stage3.jl needs a stage-3 run file")
    gates = TOML.parsefile(joinpath(ROOT, "test", "gates.toml"))
    P0 = read_parameters(; overrides = run.numerics)
    st3 = run.stage_table
    CM = String(get(st3, "coarse", "M0")); FM = String(get(st3, "fine", "M0x2"))
    outdir = joinpath(ROOT, "output_stage3", run.mesh, run.name)
    ex(name) = joinpath(outdir, "exports", name)
    mkpath(joinpath(outdir, "exports"))
    println("="^110)
    println("Stage 3 — eddy-dissipation reactions at frozen temperature (guide §14.5)")
    println("run file: $(runfile)   started $(Dates.now())   host $(gethostname())   julia $(VERSION), $(Threads.nthreads()) threads")
    println("git commit: ", SyngasJet.git_commit())
    print_status_counts(stdout, P0)
    gate_rows = Vector{Vector{Any}}()
    addgate!(g, item, value, crit, res) = push!(gate_rows, Any[g, item, value, crit, res])
    base_sw = Dict{String,Any}(String(k) => v for (k, v) in TOML.parse(run.text)["switches"])
    D = P0.D
    results = Dict{String,Any}()
    case_rows = Vector{Vector{Any}}()
    relres_tol = Dict{Symbol,Float64}(); relres_src = Ref("")
    conv(k) = haskey(results, k) && results[k].status === :converged
    keyset = ["YCO2_20D", "YCO2_50D", "YH2O_20D", "YH2O_50D", "L_f", "z_b", "u_axis_20D", "u_axis_50D", "Z_axis_20D", "Z_axis_50D",
              "L_rec", "h_rec", "u_min_lip"]

    for c in st3["cases"]
        cname = c["name"]; mid = c["mesh"]; key = "$(mid)/$(cname)"
        # the linear solver (src/linsolve.jl): the case's `linear`, else the run file's [solver] table, else Pardiso (the default
        # for Stages 2–4 since 2026-11-19, Researcher B; the first build's states were solved with UMFPACK)
        SyngasJet.LINEAR_SOLVER[] = Symbol(get(c, "linear", get(run.solver, "linear", "pardiso")))
        sw = resolve_switches(3, merge(base_sw, Dict{String,Any}(get(c, "switches", Dict{String,Any}()))))
        nov = merge(Dict{Symbol,Float64}(run.numerics), Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in get(c, "numerics", Dict())))
        Pc = read_parameters(; overrides = nov)
        cdir = joinpath(ROOT, "output_stage3", mid, cname)
        mkpath(cdir)
        println("-"^110)
        reuse, why = get(st3, "reuse_steady", false) ? reusable(cdir, sw, Pc) : (false, "")
        if !reuse
            arch = archive_case!(cdir)
            isempty(arch) || println("case $key: the previous contents of its directory moved to $(relpath(arch, cdir))")
        end
        jp = JetProblem(Pc, mid, sw)
        start = get(c, "start", "")
        t0 = time(); jp.jac = SparseADJacobian(jp)
        @printf("pattern of %s: probed in %.1f s; nnz %d, %d colours\n", key, time() - t0, nnz(jp.jac.pattern), jp.jac.ncolors)
        if startswith(start, "stage2:")
            src = start[8:end]; cdir2 = joinpath(ROOT, "output_stage2", src)
            jp2, _ = stage2_problem(Pc, mid, cdir2)
            u2, _ = load_state(joinpath(cdir2, "steady.bin"))
            # a march from a converged (Stage-2) state: the guide's continuation CFL0 (§7.4; cfl0_continuation)
            u = jet_initial_reacting(jp, jp2, u2); cfl0 = Pc.cfl0_continuation; first_step = true
            println("case $key: initial state from the Stage-2 state $src with the Burke–Schumann composition (§7.3)")
        elseif startswith(start, "prolong:")
            # §7.3 row 5 (finer mesh): a converged coarser state of the same case and branch, prolonged by overlap; CFL₀ 10
            srckey = start[9:end]
            if !conv(srckey)
                println("case $key: its start $start has not converged; skipped"); push!(case_rows, Any[mid, cname, "skipped"]); continue
            end
            u = prolong(results[srckey].jp, results[srckey].u, jp); cfl0 = Pc.cfl0_continuation; first_step = false
            println("case $key: initial state prolonged from $srckey (§7.3, finer mesh)")
        elseif startswith(start, "case:")
            srckey = start[6:end]
            if !conv(srckey)
                println("case $key: its start $start has not converged; skipped"); push!(case_rows, Any[mid, cname, "skipped"]); continue
            end
            u = copy(results[srckey].u); cfl0 = Pc.cfl0_continuation; first_step = false
        else
            error("start $start")
        end
        haskey(c, "cfl0") && (cfl0 = Float64(c["cfl0"]))
        reuse || write_manifest(cdir; stage = 3, run = run, P = Pc, sw = sw, meshes = Dict(mid => jp.m.sha256),
                                solver = Dict{String,Any}("linear" => String(SyngasJet.LINEAR_SOLVER[]), "jacobian" => "colored sparse ForwardDiff, chunk $(jp.jac.nd)",
                                                          "colours" => jp.jac.ncolors, "julia_threads" => Threads.nthreads()),
                                extra = Dict{String,Any}("case" => cname, "start" => start, "layout_N" => jp.ly.N))
        @printf("case %s: %d cells, %d unknowns; start %s (CFL0 %g); CONVECTION %s, SPECIES_VAR %s, n %g, RATE_REG %s, TAU_T %s, SEEDS %s; LOCAL_DTAU %s, DTAU_SOURCE %s\n",
                key, jp.nc, jp.ly.N, start, cfl0, sw.CONVECTION, sw.SPECIES_VAR, Pc.smoothmin_n, sw.RATE_REG, sw.TAU_T, sw.COFLOW_SEEDS,
                sw.LOCAL_DTAU, sw.DTAU_SOURCE)
        isempty(why) || println("  cached steady state: ", reuse ? "reused (converged at commit $why)" : "not reused ($why)")
        flush(stdout)
        t0 = time()
        if reuse
            u, hdr = load_state(joinpath(cdir, "steady.bin")); hist = PTCStep[]; status = :converged; final = nothing
        else
            # a homotopy ladder: θ_r (§12.4's Stage-3 fallback) or θ_lim (§7.4 step 3's blend after a failed second-order jump)
            lpar = haskey(c, "theta_lim_ladder") ? :theta_lim : :theta_r
            ladder = Float64.(get(c, lpar === :theta_lim ? "theta_lim_ladder" : "theta_r_ladder", Float64[]))
            if isempty(ladder)
                u, hist, status, final = ptc_solve!(jp, u, Pc; outdir = cdir, label = "s3 $(mid) $(cname)", cfl0 = cfl0, first_step_of_stage = first_step)
            else
                # the ladder (§9.10, N15): each rung a march from the previous state, every rung cached
                hist = PTCStep[]; status = :converged; final = nothing
                pn = String(lpar)
                for (kr, thv) in enumerate(ladder)
                    setproperty!(jp, lpar, thv)
                    println("  $(pn) = $thv")
                    u, h2, status, final = ptc_solve!(jp, u, Pc; outdir = joinpath(cdir, "$(pn)_$(thv)"), label = "s3 $(mid) $(cname) $(pn)=$(thv)",
                                                      cfl0 = kr == 1 ? cfl0 : Pc.cfl0_continuation, first_step_of_stage = kr == 1 && first_step)
                    append!(hist, h2)
                    if status === :stagnation && get(st3, "steady_after_stagnation", false)
                        plu5 = AffineLU(); S5 = kernel_services(jp, plu5); ptc_off!(jp)
                        fin5 = newton_affine!(u, (F, x) -> residual!(jp, F, x), S5; rtol = Pc.rtol_newton, max_iter = Int(Pc.max_iter_final),
                                              alpha_init = 1.0, afrac = Pc.afrac, alpha_min = Pc.alpha_min, final_correction = true,
                                              guard = (du, x) -> step_guard(jp, du, x), retract! = SyngasJet.step_retraction(jp),
                                              rescale! = SyngasJet.correction_rescale(jp))
                        status = fin5.converged ? :converged : :stagnation
                        @printf("  %s = %g: steady solve after stagnation %s in %d it\n", pn, thv, fin5.reason, fin5.iterations)
                    end
                    status === :converged || break
                    save_state!(cdir, "$(pn)_$(thv).bin", u; stage = 3, mesh_id = jp.mesh_id, cfl = Inf)
                end
                setproperty!(jp, lpar, 1.0)
                status === :converged && ladder[end] == 1.0 && save_state!(cdir, "steady.bin", u; stage = 3, mesh_id = jp.mesh_id, cfl = Inf)
                (status === :converged && ladder[end] != 1.0) && (status = :failed)    # a ladder short of θ_r = 1 is not the model
            end
            if status === :stagnation && get(st3, "steady_after_stagnation", false)      # device 5
                println("  stagnation: the end-of-march steady solve of §12.4 from the last accepted state (device 5)")
                plu5 = AffineLU(); S5 = kernel_services(jp, plu5); ptc_off!(jp)
                fin5 = newton_affine!(u, (F, x) -> residual!(jp, F, x), S5; rtol = Pc.rtol_newton, max_iter = Int(Pc.max_iter_final),
                                      alpha_init = 1.0, afrac = Pc.afrac, alpha_min = Pc.alpha_min, final_correction = true,
                                      guard = (du, x) -> step_guard(jp, du, x), retract! = SyngasJet.step_retraction(jp),
                                      rescale! = SyngasJet.correction_rescale(jp))
                if fin5.converged
                    save_state!(cdir, "steady.bin", u; stage = 3, mesh_id = jp.mesh_id, cfl = Inf); status = :converged
                    final = (iterations = fin5.iterations, err_est = fin5.err_est)
                    @printf("  steady solve after stagnation: converged in %d it, err %.1e\n", fin5.iterations, fin5.err_est)
                else
                    save_state!(joinpath(cdir, "failed"), "steady_after_stagnation.bin", u; stage = 3, mesh_id = jp.mesh_id)
                    @printf("  steady solve after stagnation: %s after %d it\n", fin5.reason, fin5.iterations)
                end
            end
            # §7.4 step 3: if the jump from a converged :upwind1 state to :vanalbada fails, blend the face reconstruction,
            # φ_f = φ_up + θ_lim (limited correction), θ_lim = 0.25, 0.5, 0.75, 1, each a march from the previous rung, cached
            if status !== :converged && isempty(ladder) && jp.convection === :vanalbada && startswith(start, "case:") &&
               results[start[6:end]].sw.CONVECTION === :upwind1 && get(c, "theta_lim_fallback", true)
                println("  θ_lim ladder (§7.4 step 3; the direct jump failed): 0.25, 0.5, 0.75, 1")
                u = copy(results[start[6:end]].u)
                for thv in (0.25, 0.5, 0.75, 1.0)
                    jp.theta_lim = thv
                    u, h2, status, final = ptc_solve!(jp, u, Pc; outdir = joinpath(cdir, "theta_lim_$(thv)"), label = "s3 $(mid) $(cname) θ_lim=$(thv)",
                                                      cfl0 = Pc.cfl0_continuation, first_step_of_stage = false)
                    append!(hist, h2)
                    if status === :stagnation && get(st3, "steady_after_stagnation", false)
                        plu5 = AffineLU(); S5 = kernel_services(jp, plu5); ptc_off!(jp)
                        fin5 = newton_affine!(u, (F, x) -> residual!(jp, F, x), S5; rtol = Pc.rtol_newton, max_iter = Int(Pc.max_iter_final),
                                              alpha_init = 1.0, afrac = Pc.afrac, alpha_min = Pc.alpha_min, final_correction = true,
                                              guard = (du, x) -> step_guard(jp, du, x), retract! = SyngasJet.step_retraction(jp),
                                              rescale! = SyngasJet.correction_rescale(jp))
                        status = fin5.converged ? :converged : :stagnation
                        @printf("  θ_lim = %g: steady solve after stagnation %s in %d it\n", thv, fin5.reason, fin5.iterations)
                    end
                    status === :converged || break
                    save_state!(cdir, "theta_lim_$(thv).bin", u; stage = 3, mesh_id = jp.mesh_id, cfl = Inf)
                end
                jp.theta_lim = 1.0
                status === :converged && save_state!(cdir, "steady.bin", u; stage = 3, mesh_id = jp.mesh_id, cfl = Inf)
            end
        end
        # §11.3, §11.7: a state converged with F3-1's Y-equivalent weights is polished with the guide's own weights (|ℓ| + a_frac
        # rms ℓ, no reweighting), so that the species far below Y_guard, whose ℓ-corrections F3-1 does not see (ΔY = Y Δℓ ≈ 0),
        # also meet the residual assertion before REL_RES_TOL is measured. It changes the convergence measure, not the solution.
        if status === :converged && get(sw, :SPECIES_NORM, :guide) === :yequiv
            wq = q -> maximum(v[1] for (g, v) in q if startswith(String(g), "lY_"))
            q0 = group_residuals(jp, u)
            plg = AffineLU(); Sg = merge(kernel_services(jp, plg), (reweight! = nothing,)); ptc_off!(jp)
            ug = copy(u)
            fing = newton_affine!(ug, (F, x) -> residual!(jp, F, x), Sg; rtol = Pc.rtol_newton, max_iter = Int(Pc.max_iter_final),
                                  alpha_init = 1.0, afrac = Pc.afrac, alpha_min = Pc.alpha_min, final_correction = true,
                                  guard = (du, x) -> step_guard(jp, du, x), retract! = SyngasJet.step_retraction(jp),
                                  rescale! = SyngasJet.correction_rescale(jp))
            q1 = group_residuals(jp, ug)
            @printf("  polish in the guide's weights (§11.3): %s in %d it, err %.1e; worst species relative residual %.1e → %.1e\n",
                    fing.reason, fing.iterations, get(fing, :err_est, NaN), wq(q0), wq(q1))
            if fing.converged
                isfile(joinpath(cdir, "steady_yequiv.bin")) || cp(joinpath(cdir, "steady.bin"), joinpath(cdir, "steady_yequiv.bin"))
                u = ug; save_state!(cdir, "steady.bin", u; stage = 3, mesh_id = jp.mesh_id, cfl = Inf)
            else
                save_state!(joinpath(cdir, "failed"), "polish_guide_weights.bin", ug; stage = 3, mesh_id = jp.mesh_id)
            end
        end
        wall = time() - t0
        grp = group_residuals(jp, u); bal = balances2d(jp, u); polished = false
        if status === :converged
            if isempty(relres_tol)
                for (g, v) in grp
                    relres_tol[g] = 10 * v[1]
                end
                relres_src[] = key
                println("  REL_RES_TOL measured on $key (10 × the group maxima): ",
                        join(["$(g) $(@sprintf("%.1e", v))" for (g, v) in sort(collect(relres_tol); by = first)], ", "))
            end
            tolb = gates["G3_2"]["mass_element_rel"]
            if any(v[1] > get(relres_tol, g, Inf) for (g, v) in grp) || bal.mass > tolb || any(>(tolb), bal.elements)
                cp(joinpath(cdir, "steady.bin"), joinpath(cdir, "steady_prepolish.bin"); force = true)
                plu = AffineLU(); S = kernel_services(jp, plu)
                pol = newton_affine!(u, (F, x) -> residual!(jp, F, x), S; rtol = Pc.polish_rtol, max_iter = Int(Pc.polish_iter),
                                     alpha_init = 1.0, afrac = Pc.afrac, alpha_min = Pc.alpha_min, final_correction = true,
                                     guard = (du, x) -> step_guard(jp, du, x), retract! = SyngasJet.step_retraction(jp),
                                     rescale! = SyngasJet.correction_rescale(jp))
                save_state!(cdir, "steady.bin", u; stage = 3, mesh_id = jp.mesh_id, cfl = Inf); polished = true
                @printf("  polish (§11.7): %s in %d it\n", pol.reason, pol.iterations)
                grp = group_residuals(jp, u); bal = balances2d(jp, u)
            end
        end
        cf = cell_fields(jp, u)
        ko, lw = key_outputs(jp, u, cf; gates = gates)
        ro = reacting_outputs(jp, u, cf)
        for k in ("YCO2_20D", "YCO2_50D", "YH2O_20D", "YH2O_50D", "L_f", "z_b")
            ko[k] = getproperty(ro, Symbol(k))
        end
        nacc = count(h -> h.accepted, hist); nrej = count(h -> !h.accepted, hist); nit = sum((h.iterations for h in hist); init = 0)
        @printf("  %s: %d pseudo-steps (%d rejected), %d Newton iterations in the march; %.1f s\n", status, nacc, nrej, nit, wall)
        @printf("  key outputs: Y_CO2,c 20D %.5f, 50D %.5f; Y_H2O,c 20D %.5f, 50D %.5f; L_f %.3f D; z_b %.3f D; u_c 20D %.3f, 50D %.3f m/s; Z_c 20D %.4f, 50D %.4f; L_rec %.3f mm, bubble %.3f mm, u_min,lip %.3f m/s\n",
                ko["YCO2_20D"], ko["YCO2_50D"], ko["YH2O_20D"], ko["YH2O_50D"], ko["L_f"] / D, ko["z_b"] / D, ko["u_axis_20D"],
                ko["u_axis_50D"], ko["Z_axis_20D"], ko["Z_axis_50D"], 1e3 * ko["L_rec"], 1e3 * ko["h_rec"], ko["u_min_lip"])
        @printf("  balances: mass %.2e, elements C %.2e H %.2e O %.2e N %.2e; fuel out %.3e kg/s; Q_f %.1f W; smallest rate %.2e\n",
                bal.mass, bal.elements..., ro.fuel_out, ro.Q_f, ro.rate_min)
        flush(stdout)
        # exports
        names = ["u", "v", "p", "k", "omega", "muT_over_mu", "Z", "rho", ["Y_$(s)" for s in SPECIES]..., "r1", "r2"]
        cols = Dict("u" => cf.u, "v" => cf.v, "p" => cf.p, "k" => cf.k, "omega" => cf.w, "muT_over_mu" => cf.muTmu, "Z" => cf.Z,
                    "rho" => cf.rho, "r1" => ro.rates[1, :], "r2" => ro.rates[2, :])
        for q in 1:NSPECIES
            cols["Y_$(SPECIES[q])"] = cf.Y[q, :]
        end
        za, _ = axis_line(jp, cf.u)
        write_csv(ex("axis_$(mid)_$(cname).csv"), vcat(["z_exp_m", "z_over_D"], names),
                  [vcat(za[j], za[j] / D, [axis_line(jp, cols[n])[2][j] for n in names]) for j in 1:jp.nz])
        for n in (5, 10, 20, 30, 40, 50, 60, 75)
            vals = Dict(nm => radial_line(jp, cols[nm], jp.m.Lp + n * D)[2] for nm in names)
            write_csv(ex("radial_$(n)D_$(mid)_$(cname).csv"), vcat(["r_m", "r_over_D"], names),
                      [vcat(jp.rc[i], jp.rc[i] / D, [vals[nm][i] for nm in names]) for i in 1:jp.nr])
        end
        write_csv(ex("Rprime_$(mid)_$(cname).csv"), ["z_exp_m", "z_over_D", "Rprime_mol_s_m_rad"],
                  [[jp.zc[j] - jp.m.Lp, (jp.zc[j] - jp.m.Lp) / D, ro.Rz[j]] for j in 1:jp.nz])
        if get(c, "export_fields", false)
            write_csv(ex("fields_$(mid)_$(cname).csv"), ["r_m", "z_m", "u", "v", "k", "omega", "Z", "Y_CO2", "Y_H2O", "Y_O2", "r1", "r2"],
                      [[jp.rc[jp.ly.cell_i[q]], jp.zc[jp.ly.cell_j[q]], cf.u[q], cf.v[q], cf.k[q], cf.w[q], cf.Z[q], cf.Y[3, q], cf.Y[5, q],
                        cf.Y[2, q], ro.rates[1, q], ro.rates[2, q]] for q in 1:jp.nc])
            lr = Vector{Vector{Any}}()
            for q in 1:jp.nc
                i, j = jp.ly.cell_i[q], jp.ly.cell_j[q]
                (abs(jp.rc[i] - (jp.m.R + jp.m.tw / 2)) <= 2D && jp.m.Lp - D <= jp.zc[j] <= jp.m.Lp + 4D) || continue
                push!(lr, Any[jp.rc[i], jp.zc[j], cf.u[q], cf.v[q], cf.k[q], cf.w[q], cf.Z[q], cf.Y[3, q], ro.rates[1, q] + ro.rates[2, q]])
            end
            write_csv(ex("lipzoom_$(mid)_$(cname).csv"), ["r_m", "z_m", "u", "v", "k", "omega", "Z", "Y_CO2", "rate"], lr)
        end
        write_csv(ex("history_$(mid)_$(cname).csv"), ["n", "cfl", "mu", "iterations", "err_est", "worst_rel", "worst_row", "accepted", "reason"],
                  [[h.n, h.cfl, h.mu, h.iterations, h.err_est, h.worst_rel, h.worst_row > 0 ? decode_str(jp, h.worst_row) : "", h.accepted, h.reason]
                   for h in hist])
        results[key] = (jp = jp, u = u, cf = cf, ko = ko, lw = lw, ro = ro, bal = bal, status = status, hist = hist, wall = wall,
                        sw = sw, P = Pc, grp = grp, polished = polished)
        push!(case_rows, Any[mid, cname, status, nacc, nrej, nit, wall, polished, jp.ly.N, [ko[k] for k in keyset]...,
                             bal.mass, bal.elements..., ro.fuel_out, ro.Q_f, ro.rate_min, minimum(cf.Y[NSPECIES, :])])
        write_csv(ex("cases.csv"), vcat(["mesh", "case", "status", "pseudo_steps", "rejected", "newton_its", "wall_s", "polished", "N"], keyset,
                                        ["mass_rel", "C_rel", "H_rel", "O_rel", "N_rel", "fuel_out_kgs", "Q_f_W", "rate_min", "YN2_min"]), case_rows)
    end

    # ----------------------------------------------------------------------------------------------------- per-case gates
    for k in sort(collect(keys(results)))
        r = results[k]
        if r.status !== :converged
            addgate!("G3.2", "$k converged", string(r.status), "converged", "FAIL"); continue
        end
        g2 = gates["G3_2"]["mass_element_rel"]
        okr = all(v[1] <= get(relres_tol, g, Inf) for (g, v) in r.grp)
        wg = argmax(g -> r.grp[g][1] / get(relres_tol, g, Inf), collect(keys(r.grp)))
        addgate!("G3.2", "$k converged; relative residual per row group against REL_RES_TOL (measured on $(relres_src[]))$(r.polished ? "; polished" : "")",
                 @sprintf("worst group %s: %.1e (tolerance %.1e)", wg, r.grp[wg][1], get(relres_tol, wg, NaN)), "<= REL_RES_TOL", passfail(okr))
        okb = r.bal.mass <= g2 && all(<=(g2), r.bal.elements)
        addgate!("G3.2", "$k balances: mass; elements C, H, O, N; Q_f (information at frozen T)",
                 @sprintf("%.1e; %.1e %.1e %.1e %.1e; Q_f %.1f W", r.bal.mass, r.bal.elements..., r.ro.Q_f), "<= $g2", passfail(okb))
        gb1 = gates["B1"]; R = r.jp.m.R; tw = r.jp.m.tw
        rlo, rhi = R + gb1["r_window_tw"][1] * tw, R + gb1["r_window_tw"][2] * tw
        ok1 = r.ro.z_b <= gb1["z_b_max_D"] * D && rlo <= r.ro.r_YCO2max_025D <= rhi
        addgate!("G3.3/B1", "$k attached: flame base z_b; r of the Y_CO2 maximum on z = L_p + 0.25 D",
                 @sprintf("z_b %.3f D; r %.3f mm (window %.2f–%.2f mm)", r.ro.z_b / D, 1e3 * r.ro.r_YCO2max_025D, 1e3 * rlo, 1e3 * rhi),
                 "z_b <= $(gb1["z_b_max_D"]) D; r in [R − t_w, R + 2 t_w]", passfail(ok1))
        addgate!("G3.3/B2", "$k burning: CO + H₂ leaving through the outlet (convective, × 2π)", @sprintf("%.3e kg/s", r.ro.fuel_out),
                 "<= $(gates["B2"]["total_kg_s"]) kg/s", passfail(r.ro.fuel_out <= gates["B2"]["total_kg_s"]))
        yn2 = minimum(r.cf.Y[NSPECIES, :]); minl = minimum(r.u[lY_idx(r.jp.ly, q, s)] for q in 1:r.jp.nc for s in 1:NSOLVED)
        A = r.jp.jac(r.u); mcm = min_column_max(A)
        addgate!("G3.4", "$k positivity: Y_i > 0 (ℓ form; N₂ by closure), the rates ≥ 0; smallest ln Y; Jacobian columns",
                 @sprintf("Y_N2,min %.4f; smallest rate %.2e; smallest ln Y %.1f; smallest column max %.2e", yn2, r.ro.rate_min, minl, mcm),
                 "> 0; >= 0; > $(P0.ell_stop); >= 1e-300", passfail(yn2 > 0 && r.ro.rate_min >= 0 && minl > P0.ell_stop && mcm >= 1e-300))
        addgate!("drift", "$k the worst rows of the last accepted pseudo-steps (a drift behind the outer lip corner? Stage-2 gate item 2)", isempty(r.hist) ? "reused" :
                 join(unique([decode_str(r.jp, h.worst_row) for h in r.hist[max(1, end - 4):end] if h.accepted && h.worst_row > 0]), ", "), "reported", "reported")
    end
    # G3.2 identity (d) with reactions at a perturbed converged state
    if conv("$(CM)/default")
        r = results["$(CM)/default"]
        ed = identity_residuals(r.jp, r.u .* (1 .+ 1e-3 .* randn(MersenneTwister(3), r.jp.ly.N)), :d)
        addgate!("G3.2", "identity (d) with reactions, $CM, a perturbed converged state", @sprintf("%.1e", ed), "<= $(gates["G2_1"]["rel_tol"])",
                 passfail(ed <= gates["G2_1"]["rel_tol"]))
        A = r.jp.jac(r.u)
        cols = rand(MersenneTwister(6), 1:r.jp.ly.N, gates["ad_spot"]["n_columns"])
        w, wc = ad_spot_check((F, x) -> residual!(r.jp, F, x; pseudo = false), A, r.u; h_rel = P0.fd_spot_h, h_log = P0.fd_spot_h,
                              is_log = j -> is_log_unknown(r.jp, j), columns = cols)
        addgate!("§11.10-5", "$CM/default sparse AD against central differences, 50 random columns, the converged state",
                 @sprintf("worst %.1e (column %s)", w, decode_str(r.jp, wc)), "<= $(P0.fd_spot_tol)", w <= P0.fd_spot_tol ? "pass" : "reported (F2-1)")
    end
    # G3.5 smoothing: n = 16, 32, 64
    if conv("$(CM)/default") && conv("$(CM)/n64")
        ks = ["YCO2_20D", "YCO2_50D", "YH2O_20D", "YH2O_50D", "L_f"]
        a = results["$(CM)/default"].ko; b = results["$(CM)/n64"].ko
        chg = [abs(b[k] / a[k] - 1) for k in ks]
        addgate!("G3.5", "$CM n = 32 → 64: largest change of Y_CO2,c, Y_H2O,c (20, 50 D), L_f",
                 @sprintf("%.2e (%s)", maximum(chg), ks[argmax(chg)]), "<= $(gates["G3_5"]["key_output_rel_change"])",
                 passfail(maximum(chg) <= gates["G3_5"]["key_output_rel_change"]))
        if conv("$(CM)/n16")
            c16 = results["$(CM)/n16"].ko
            for k in ks                                             # extrapolation in 1/n from 32 and 64 (linear), 16 reported
                yinf = b[k] + (b[k] - a[k]) * (1 / 64) / (1 / 32 - 1 / 64)
                addgate!("G3.5", "$CM $k against 1/n", @sprintf("n=16 %.6g, 32 %.6g, 64 %.6g; extrapolated (1/n → 0) %.6g", c16[k], a[k], b[k], yinf),
                         "reported", "reported")
            end
        end
    end
    # G3.6 mesh
    gb = gates["budget"]
    if conv("$(CM)/default") && conv("$(FM)/default")
        for kk in keyset
            y1 = results["$(CM)/default"].ko[kk]; y2 = results["$(FM)/default"].ko[kk]
            r1 = richardson2(y1, y2, gb["richardson_r_min"], gb["richardson_p_budget"])
            addgate!("G3.6", "two-level estimate of $kk", @sprintf("%s %.6g, %s %.6g; y∞ (p=1) %.6g, E_ours %.3g (%.2f %%)", CM, y1, FM, y2,
                     r1.yinf, r1.E, 100 * r1.E / abs(y2)), "reported (≤ 0.25 % pre-paper, O-28)", "reported")
        end
    end
    addgate!("G3.7", "verification", "no frozen-temperature re-solve exists (§29.3)", "", "not available")
    addgate!("G3.8", "sensitivities RATE_REG, TAU_T, COFLOW_SEEDS", "deferred until after Tuesday (Stage-2 gate, item 6)", "reported", "deferred")
    # the lip window against the burning reference (stalled; there is no frozen-T reference): u_min,lip, L_rec, bubble height
    refdir = joinpath(ROOT, "comsol_reference", "exports")
    fn = joinpath(refdir, "simplified_unconverged", "field_nodes.txt")
    if isfile(fn)
        names, Dn = read_comsol_export(fn)
        ir, iz, iw = comsol_col(names, "r"), comsol_col(names, "z"), comsol_col(names, "w")
        R = P0.D / 2; Rt = R + P0.Pth; Lp = P0.Lpipe
        sel = [q for q in axes(Dn, 1) if R <= Dn[q, ir] <= Rt && Lp < Dn[q, iz] <= Lp + gates["key_outputs"]["lip_window_D"] * D]
        qm = sel[argmin(Dn[sel, iw])]; neg = [q for q in sel if Dn[q, iw] < 0]
        hrec = isempty(neg) ? 0.0 : maximum(Dn[neg, iz]) - Lp
        col = sort([q for q in sel if abs(Dn[q, ir] - Dn[qm, ir]) <= 1e-6 * D]; by = q -> Dn[q, iz])
        Lrec = NaN; k0 = findfirst(==(qm), col)
        for k in k0:length(col)-1
            a, b = col[k], col[k+1]
            if Dn[a, iw] < 0 && Dn[b, iw] >= 0
                Lrec = Dn[a, iz] - Lp + (0 - Dn[a, iw]) * (Dn[b, iz] - Dn[a, iz]) / (Dn[b, iw] - Dn[a, iw]); break
            end
        end
        for mid in (CM, FM)
            k = "$mid/default"; conv(k) || continue
            lw = results[k].lw
            addgate!("lip", "$k lip window against the burning reference (simplified_unconverged: stalled at a turbulence error estimate of 2×10⁻³, E_refiter = 2e-3 |y_ref|; burning, not frozen T: a comparison, not a gate)",
                     @sprintf("ours u_min,lip %.3f m/s, L_rec %.3f mm, bubble height %.3f mm, ω_max,lip %.3g 1/s; reference u_min,lip %.3f ± %.3f m/s (E_refiter), L_rec %.3f mm, bubble height %.3f mm (nodal)",
                              lw.u_min, 1e3 * lw.L_rec, 1e3 * lw.h_rec, lw.omega_max, Dn[qm, iw], 2e-3 * abs(Dn[qm, iw]), 1e3 * Lrec, 1e3 * hrec),
                     "reported", "reported")
        end
    end
    # manifest, gates, summary
    write_manifest(outdir; stage = 3, run = run, P = P0, sw = resolve_switches(3, base_sw),
                   meshes = Dict{String,String}(k => results[k].jp.m.sha256 for k in keys(results)),
                   extra = Dict{String,Any}("cases" => sort(collect(keys(results)))))
    write_csv(joinpath(outdir, "gates_stage3.csv"), ["gate", "item", "value", "criterion", "result"], gate_rows)
    nf = count(r -> startswith(string(r[5]), "FAIL"), gate_rows)
    wall = time() - T_START
    write_csv(joinpath(outdir, "summary.csv"), ["key", "value"],
              [["stage", 3], ["cases", length(results)], ["cases_converged", count(r -> r.status === :converged, values(results))],
               ["gate_items", length(gate_rows)], ["gate_items_failed", nf], ["wall_time_s", wall],
               ["julia_threads", Threads.nthreads()], ["host", gethostname()], ["params_sha256", P0.sha256]])
    println("="^110)
    println("GATE TABLE (Stage 3)")
    for r in gate_rows
        @printf("%-15s %-9s %s | %s | %s\n", r[1], r[5], r[2], r[3], r[4])
    end
    println("="^110)
    @printf("Stage 3 done in %.1f s; %d cases, %d gate items, %d FAIL. Outputs: %s\n", wall, length(results), length(gate_rows), nf, outdir)
    return nf
end

nf = main(length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "runs", "stage3_default.toml"))
exit(nf == 0 ? 0 : 1)
