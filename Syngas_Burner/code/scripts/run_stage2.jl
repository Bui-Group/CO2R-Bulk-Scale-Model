# Stage 2 driver (guide §14.4): the cold jet in 2D (flow, k-ω with wall functions, species mixing; REACTIONS = :off,
# ENERGY = :frozen). Each case of the run file is solved from its start (the §7.3 initial state, the converged state of another
# case on the same mesh, or a coarser case prolonged), with the pseudo-time march and the steady solve; every accepted
# pseudo-step cached. Then the gates of §14.4 (G2.1, G2.3–G2.12; the MMS G2.2 by its own test), the ablation table, the
# verification against the reference's cold re-solves (stalled states stated with their E_refiter), the round-jet benchmarks
# and the lip recirculation. Exits (never starts Stage 3).
#
#   julia --project -t <threads> scripts/run_stage2.jl runs/stage2_<name>.toml
#
# Runs on [workstation] only (guide §16.3).

using SyngasJet
using SyngasJet: write_csv, fmt17, residual!, ptc_on!, ptc_off!, nunknowns, interp_lin, decode_str, group_residuals,
                 read_comsol_export, comsol_col, identity_residuals, lip_window, axis_line, radial_line, crossing_r,
                 min_column_max, ad_spot_check, is_log_unknown, fuel_inlet_Y, coflow_inlet_Y, p_idx, uN_idx, vE_idx,
                 lk_idx, lw_idx, lY_idx, AffineLU, kernel_services, step_guard, print_switches, newton_affine!, save_state!, bilger_beta, density, load_state, PTCStep
using Printf, TOML, Dates, LinearAlgebra, Random, SparseArrays

const ROOT = normpath(joinpath(@__DIR__, ".."))
const T_START = time()
passfail(b::Bool) = b ? "pass" : "FAIL"

"""
A case's cached steady state may stand in for its solve (post-processing re-runs, `reuse_steady = true` in [stage2]) only if
its manifest has the same parameter file, switches and numerics rows, and src/ (except the post-processing in src/post2d.jl),
data/ and the package files are unchanged between its commit and this one; the residual check of G2.4 then applies to it.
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

"""
Move a case directory's previous contents to previous/<its manifest's creation time>/ before a new solve writes there
(caches, failed states and logs are never deleted; the case directories are shared by the runs of a mesh and case).
"""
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

function main(runfile)
    run = read_run(runfile)
    run.stage == 2 || error("run_stage2.jl needs a stage-2 run file")
    gates = TOML.parsefile(joinpath(ROOT, "test", "gates.toml"))
    P0 = read_parameters(; overrides = run.numerics)
    st2 = run.stage_table
    CM = String(get(st2, "coarse", "M0")); FM = String(get(st2, "fine", "M0x2"))      # the two meshes of G2.6 (a smoke run: T12x16)
    outdir = joinpath(ROOT, "output_stage2", run.mesh, run.name)
    ex(name) = joinpath(outdir, "exports", name)
    mkpath(joinpath(outdir, "exports"))
    println("="^110)
    println("Stage 2 — the cold jet (guide §14.4)")
    println("run file: $(runfile)   started $(Dates.now())   host $(gethostname())   julia $(VERSION), $(Threads.nthreads()) threads")
    println("git commit: ", SyngasJet.git_commit())
    print_status_counts(stdout, P0)
    gate_rows = Vector{Vector{Any}}()
    addgate!(g, item, value, crit, res) = push!(gate_rows, Any[g, item, value, crit, res])
    base_sw = Dict{String,Any}(String(k) => v for (k, v) in TOML.parse(run.text)["switches"])
    D = P0.D
    results = Dict{String,Any}()
    patterns = Dict{String,Any}()          # one probed pattern per case
    case_rows = Vector{Vector{Any}}()
    relres_tol = Dict{Symbol,Float64}(); relres_src = Ref("")
    conv(k) = haskey(results, k) && results[k].status === :converged

    # ------------------------------------------------------------------------------------------------------------ cases
    for c in st2["cases"]
        cname = c["name"]; mid = c["mesh"]; kmid = get(c, "alias", mid); key = "$(kmid)/$(cname)"   # alias: a smoke run's "fine" mesh
        # the linear solver (src/linsolve.jl): the case's `linear`, else the run file's [solver] table, else Pardiso (the default
        # for Stages 2–4 since 2026-11-19, Researcher B; the first build's states were solved with UMFPACK)
        SyngasJet.LINEAR_SOLVER[] = Symbol(get(c, "linear", get(run.solver, "linear", "pardiso")))
        sw = resolve_switches(2, merge(base_sw, Dict{String,Any}(get(c, "switches", Dict{String,Any}()))))
        nov = merge(Dict{Symbol,Float64}(run.numerics), Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in get(c, "numerics", Dict())))
        Pc = read_parameters(; overrides = nov)
        prof = get(c, "inlet_profile", "")
        cdir = joinpath(ROOT, "output_stage2", kmid, cname)
        mkpath(cdir)
        println("-"^110)
        reuse, why = get(st2, "reuse_steady", false) ? reusable(cdir, sw, Pc) : (false, "")
        if !reuse
            arch = archive_case!(cdir)
            isempty(arch) || println("case $key: the previous contents of its directory moved to $(relpath(arch, cdir))")
        end
        idata = nothing
        if get(c, "inlet_from_pipe", false)     # the fuel-inlet profile from a Stage-1 pipe solve with this case's switches
            thc = Thermo(Pc; mode = sw.PROPS_CP); chc = Chemistry(Pc, thc.nasa)
            rhoF = density(Pc, chc, fuel_inlet_Y(Pc, chc), Pc.T0)
            pb = PipeProblem(Pc, build_mesh(Pc, mid), sw; rho = rhoF, mu = sw.MU_MODEL === :constant ? Pc.mu_mix : Pc.TNF_nu * rhoF)
            u1, _ = pipe_initial(pb)
            # Stage 1's path for the pipe (the parameter file's CFL0; device 4's CFL0 = 100 is for the 2D start from §7.3)
            cfl0_pipe = SyngasJet.param_row(Pc, :cfl0).value
            u1, _, st1, _ = ptc_solve!(pb, u1, Pc; outdir = joinpath(cdir, reuse ? "pipe_recomputed" : "pipe"), label = "s2 pipe $(mid) $(cname)",
                                       cfl0 = cfl0_pipe)
            if st1 !== :converged
                println("case $key: the pipe solve for its inlet profile did not converge ($st1); case skipped")
                push!(case_rows, vcat(Any[kmid, cname, "skipped (inlet profile)"], fill("", 27))); continue
            end
            d1 = pipe_diagnostics(pb, u1; yplus_lo = Float64(gates["G1_6"]["yplus_fit_lo"]),
                                  yplus_hi_frac = Float64(gates["G1_6"]["yplus_fit_hi_over_Rplus"]))
            idata = (d1.U, d1.k, d1.omega)
            write_csv(ex("inlet_profile_$(kmid)_$(cname).csv"), ["r_m", "u_ms", "k_m2s2", "omega_1s"],
                      [[pb.rc[i], d1.U[i], d1.k[i], d1.omega[i]] for i in 1:pb.N];
                      comments = ["Fuel-inlet profile of case $key: the Stage-1 pipe problem on $(mid)'s jet block with the case's switches",
                                  "(SHEAR_FACE_MEAN $(sw.SHEAR_FACE_MEAN), WF_FORM $(sw.WF_FORM)); f = $(d1.f), U_c/U_b = $(d1.Uc_over_Ub)."])
            @printf("inlet profile of %s from the pipe problem: f = %.6f, U_c/U_b = %.6f, U_c = %.4f m/s, k_axis = %.4f m2/s2\n",
                    key, d1.f, d1.Uc_over_Ub, d1.U[1], d1.k[1])
        end
        if haskey(c, "jet_scale")              # continuation in the jet velocity (a path state; only jet_scale = 1 is the model)
            fsc = Float64(c["jet_scale"])
            if idata === nothing
                ij0 = build_mesh(Pc, mid).range[:jet]
                pth = isempty(prof) ? joinpath(Pc.datadir, "inlet_profiles", "$(mid).csv") : joinpath(ROOT, prof)
                idata = Tuple(SyngasJet.read_inlet_profile(pth, build_mesh(Pc, mid).rc[ij0]))
            end
            idata = (idata[1] .* fsc, idata[2] .* fsc^2, idata[3] .* fsc)
            @printf("case %s: jet inlet scaled by %.6g (u × s, k × s², ω × s): a continuation state\n", key, fsc)
        end
        jp = JetProblem(Pc, mid, sw; inlet_profile = isempty(prof) ? "" : joinpath(ROOT, prof), inlet_data = idata)
        start = get(c, "start", "initial")
        # every case probes its own pattern: the switches change the stencil (the van Albada reconstruction reaches the LL and RR
        # neighbours that :upwind1 does not; runs 0029 and 0055 reused the :upwind1 pattern for M0/default and lost those entries)
        t0 = time()
        pj = SparseADJacobian(jp)
        patterns[key] = pj
        @printf("pattern of %s: probed in %.1f s; %d unknowns, nnz %d (%.1f per row), %d colours\n", key, time() - t0,
                jp.ly.N, nnz(pj.pattern), nnz(pj.pattern) / jp.ly.N, pj.ncolors)
        jp.jac = pj
        srckey = startswith(start, "case:") ? start[6:end] : startswith(start, "prolong:") ? start[9:end] : ""
        if !isempty(srckey) && !conv(srckey)
            println("case $key: its start $start has not converged; skipped")
            push!(case_rows, vcat(Any[kmid, cname, "skipped"], fill("", 27))); continue
        end
        if start == "initial"
            u = jet_initial(jp); cfl0 = Pc.cfl0; first_step = true
        elseif startswith(start, "case:")
            u = copy(results[srckey].u); cfl0 = Pc.cfl0_continuation; first_step = false
        elseif startswith(start, "prolong:")
            u = prolong(results[srckey].jp, results[srckey].u, jp); cfl0 = Pc.cfl0_continuation; first_step = false
        else
            error("start $start")
        end
        haskey(c, "cfl0") && (cfl0 = Float64(c["cfl0"]))
        if !reuse
            write_manifest(cdir; stage = 2, run = run, P = Pc, sw = sw, meshes = Dict(mid => jp.m.sha256),
                           solver = Dict{String,Any}("linear" => String(SyngasJet.LINEAR_SOLVER[]), "jacobian" => "colored sparse ForwardDiff, chunk $(patterns[key].nd)",
                                                     "colours" => patterns[key].ncolors, "julia_threads" => Threads.nthreads(),
                                                     "blas_threads" => LinearAlgebra.BLAS.get_num_threads()),
                           extra = Dict{String,Any}("case" => cname, "start" => start, "layout_N" => jp.ly.N,
                                                    "inlet_profile" => idata !== nothing ? "pipe solve with the case's switches" :
                                                                       isempty(prof) ? "data/inlet_profiles/$(mid).csv" : prof))
        end
        @printf("case %s: %d cells, %d unknowns; start %s (CFL0 %g); CONVECTION %s, WF_FORM %s, SHEAR_FACE_MEAN %s, F_BETA %s, CHI_W %s, TKE %s, SCT %s, COFLOW_O2 %s; SPECIES_VAR %s, TRACE_UPDATE %s, OUTLET_SCALAR %s, LOCAL_DTAU %s, DTAU_SOURCE %s\n",
                key, jp.nc, jp.ly.N, start, cfl0, sw.CONVECTION, sw.WF_FORM, sw.SHEAR_FACE_MEAN, sw.F_BETA, sw.CHI_W_TENSOR,
                sw.TKE_IN_STRESS, sw.SCT_MODEL, sw.COFLOW_O2, sw.SPECIES_VAR, sw.TRACE_UPDATE, sw.OUTLET_SCALAR, sw.LOCAL_DTAU, sw.DTAU_SOURCE)
        isempty(why) || println("  cached steady state: ", reuse ? "reused (converged at commit $why; src, data and the package files unchanged since)" : "not reused ($why)")
        flush(stdout)
        t0 = time()
        if reuse
            u, hdr = load_state(joinpath(cdir, "steady.bin"))
            hdr.mesh_id == jp.mesh_id && hdr.N == jp.ly.N || error("cached steady state of $key: mesh or size differs")
            hist = PTCStep[]; status = :converged; final = nothing
        else
            ladder = Float64.(get(c, "theta_ladder", Float64[]))
            if isempty(ladder)
                u, hist, status, final = ptc_solve!(jp, u, Pc; outdir = cdir, label = "s2 $(mid) $(cname)", cfl0 = cfl0, first_step_of_stage = first_step)
            else
                hist = PTCStep[]; status = :converged; final = nothing
            end
            # device 5: a march that stagnates with every pseudo-step converging in a few iterations is stationary in
            # pseudo-time at the capped Δτ of device 2, short of the §12.4 thresholds (μ ≤ 1e-6 or CFL ≥ 1e6); try the
            # end-of-march steady solve of §12.4 from it (no pseudo-time; the steady state does not depend on the path)
            if status === :stagnation && get(st2, "steady_after_stagnation", false)
                println("  stagnation: the end-of-march steady solve of §12.4 from the last accepted state (device 5)")
                plu5 = AffineLU(); S5 = kernel_services(jp, plu5); ptc_off!(jp)
                fin5 = newton_affine!(u, (F, x) -> residual!(jp, F, x), S5; rtol = Pc.rtol_newton, max_iter = Int(Pc.max_iter_final),
                                      alpha_init = 1.0, afrac = Pc.afrac, alpha_min = Pc.alpha_min, final_correction = true,
                                      guard = (du, x) -> step_guard(jp, du, x), retract! = SyngasJet.step_retraction(jp),
                                      rescale! = SyngasJet.correction_rescale(jp))
                if fin5.converged
                    save_state!(cdir, "steady.bin", u; stage = 2, mesh_id = jp.mesh_id, cfl = Inf)
                    status = :converged
                    final = (iterations = fin5.iterations, err_est = fin5.err_est, theta = fin5.theta)
                    @printf("  steady solve after stagnation: converged in %d it, err %.1e, linres %.1e\n", fin5.iterations, fin5.err_est, plu5.max_linres)
                else
                    save_state!(joinpath(cdir, "failed"), "steady_after_stagnation.bin", u; stage = 2, mesh_id = jp.mesh_id)
                    @printf("  steady solve after stagnation: %s after %d it\n", fin5.reason, fin5.iterations)
                end
            end
            # §7.4 step 3: if the jump to :vanalbada fails (or the run file names the ladder), blend the face reconstruction,
            # φ_f = φ_up + θ_lim (limited correction), θ_lim = 0.25, 0.5, 0.75, 1, each a march from the previous state
            if (status === :failed && jp.convection === :vanalbada && startswith(start, "case:")) || !isempty(ladder)
                isempty(ladder) && (ladder = [0.25, 0.5, 0.75, 1.0])
                println("  θ_lim ladder (§7.4 step 3): ", join(ladder, ", "), isempty(get(c, "theta_ladder", Float64[])) ? " (the direct jump failed)" : " (named by the run file)")
                u = copy(results[srckey].u)
                for thv in ladder
                    jp.theta_lim = thv
                    u, h2, status, final = ptc_solve!(jp, u, Pc; outdir = joinpath(cdir, "theta_$(thv)"), label = "s2 $(mid) $(cname) θ=$(thv)",
                                                      cfl0 = Pc.cfl0_continuation, first_step_of_stage = false)
                    append!(hist, h2)
                    status === :converged || break
                end
                jp.theta_lim = 1.0
                status === :converged && save_state!(cdir, "steady.bin", u; stage = 2, mesh_id = jp.mesh_id, cfl = Inf)
            end
        end
        wall = time() - t0
        grp = group_residuals(jp, u)
        bal = balances2d(jp, u)
        polished = false
        if status === :converged
            if isempty(relres_tol)              # §11.7: REL_RES_TOL per row group, ten times the first clean converged state's maximum
                for (g, v) in grp
                    relres_tol[g] = 10 * v[1]
                end
                relres_src[] = key
                println("  REL_RES_TOL measured on $key (10 × the group maxima): ",
                        join(["$(g) $(@sprintf("%.1e", v))" for (g, v) in sort(collect(relres_tol); by = first)], ", "))
            end
            tolb = gates["G2_4"]["mass_element_rel"]
            if any(v[1] > get(relres_tol, g, Inf) for (g, v) in grp) || bal.mass > tolb || any(>(tolb), bal.elements) ||
               bal.momentum_z > gates["G2_4"]["momentum_z_rel"]
                cp(joinpath(cdir, "steady.bin"), joinpath(cdir, "steady_prepolish.bin"); force = true)
                plu = AffineLU(); S = kernel_services(jp, plu)
                pol = newton_affine!(u, (F, x) -> residual!(jp, F, x), S; rtol = Pc.polish_rtol, max_iter = Int(Pc.polish_iter),
                                     alpha_init = 1.0, afrac = Pc.afrac, alpha_min = Pc.alpha_min, final_correction = true,
                                     guard = (du, x) -> step_guard(jp, du, x), retract! = SyngasJet.step_retraction(jp),
                                     rescale! = SyngasJet.correction_rescale(jp))
                save_state!(cdir, "steady.bin", u; stage = 2, mesh_id = jp.mesh_id, cfl = Inf)
                polished = true
                @printf("  polish (§11.7; worst relative residual or a balance over its tolerance): %s in %d it\n", pol.reason, pol.iterations)
                grp = group_residuals(jp, u); bal = balances2d(jp, u)
            end
        end
        cf = cell_fields(jp, u)
        ko, lw = key_outputs(jp, u, cf; gates = gates)
        ws = wall_stats(jp, u)
        nacc = count(h -> h.accepted, hist); nrej = count(h -> !h.accepted, hist); nit = sum((h.iterations for h in hist); init = 0)
        @printf("  %s: %d pseudo-steps (%d rejected), %d Newton iterations in the march, final %s; %.1f s\n", status, nacc, nrej, nit,
                final === nothing ? "-" : "$(final.iterations) it", wall)
        @printf("  key outputs: u_axis 20D %.4f, 50D %.4f m/s; Z_axis 20D %.5f, 50D %.5f; r_1/2 50D %.4f mm; ṁ_e 50D %.5g kg/s; L_rec %.4f mm (bubble height %.4f mm, mid-line %.4f mm); u_min,lip %.4f m/s; ω_max,lip %.4g 1/s\n",
                ko["u_axis_20D"], ko["u_axis_50D"], ko["Z_axis_20D"], ko["Z_axis_50D"], 1e3 * ko["half_width_50D"], ko["entrained_50D"],
                1e3 * ko["L_rec"], 1e3 * ko["h_rec"], 1e3 * ko["L_rec_mid"], ko["u_min_lip"], ko["omega_max_lip"])
        @printf("  balances: mass %.2e, elements C %.2e H %.2e O %.2e N %.2e, axial momentum %.2e; backflow %.2e; worst relative residual per group: %s\n",
                bal.mass, bal.elements..., bal.momentum_z, bal.backflow_rel, join(["$(g) $(@sprintf("%.1e", v[1]))" for (g, v) in sort(collect(grp); by = first)], ", "))
        flush(stdout)
        # exports
        za, ua = axis_line(jp, cf.u)
        cols = Dict("u" => cf.u, "v" => cf.v, "p" => cf.p, "k" => cf.k, "omega" => cf.w, "muT_over_mu" => cf.muTmu, "Z" => cf.Z,
                    "rho" => cf.rho)
        for q in 1:NSPECIES
            cols["Y_$(SPECIES[q])"] = cf.Y[q, :]
        end
        names = ["u", "v", "p", "k", "omega", "muT_over_mu", "Z", "rho", ["Y_$(s)" for s in SPECIES]...]
        write_csv(ex("axis_$(kmid)_$(cname).csv"), vcat(["z_exp_m", "z_over_D", "r_axis_m"], names),
                  [vcat(za[j], za[j] / D, jp.rc[1], [axis_line(jp, cols[n])[2][j] for n in names]) for j in 1:jp.nz])
        for n in (0, 5, 10, 20, 30, 40, 50, 60, 75, 100)
            z = jp.m.Lp + n * D
            vals = Dict(nm => radial_line(jp, cols[nm], z)[2] for nm in names)
            write_csv(ex("radial_$(n)D_$(kmid)_$(cname).csv"), vcat(["r_m", "r_over_D"], names),
                      [vcat(jp.rc[i], jp.rc[i] / D, [vals[nm][i] for nm in names]) for i in 1:jp.nr])
        end
        if get(c, "export_fields", false)
            write_csv(ex("fields_$(kmid)_$(cname).csv"), ["r_m", "z_m", "u", "v", "p", "k", "omega", "muT_over_mu", "Z"],
                      [[jp.rc[jp.ly.cell_i[q]], jp.zc[jp.ly.cell_j[q]], cf.u[q], cf.v[q], cf.p[q], cf.k[q], cf.w[q], cf.muTmu[q], cf.Z[q]]
                       for q in 1:jp.nc])
            # the lip window's axial-face velocities and cell values (P7)
            lr = Vector{Vector{Any}}()
            for q in 1:jp.nc
                i, j = jp.ly.cell_i[q], jp.ly.cell_j[q]
                (abs(jp.rc[i] - (jp.m.R + jp.m.tw / 2)) <= 2D && jp.m.Lp - D <= jp.zc[j] <= jp.m.Lp + 4D) || continue
                push!(lr, Any[jp.rc[i], jp.zc[j], cf.u[q], cf.v[q], cf.k[q], cf.w[q], cf.Z[q]])
            end
            write_csv(ex("lipzoom_$(kmid)_$(cname).csv"), ["r_m", "z_m", "u", "v", "k", "omega", "Z"], lr)
        end
        write_csv(ex("history_$(kmid)_$(cname).csv"), ["n", "cfl", "mu", "iterations", "err_est", "theta", "alpha", "worst_rel",
                                                       "worst_row", "linres", "accepted", "reason"],
                  [[h.n, h.cfl, h.mu, h.iterations, h.err_est, h.theta, h.alpha, h.worst_rel,
                    h.worst_row > 0 ? decode_str(jp, h.worst_row) : "", h.linres, h.accepted, h.reason] for h in hist])
        results[key] = (jp = jp, u = u, cf = cf, ko = ko, lw = lw, bal = bal, ws = ws, status = status, final = final,
                        hist = hist, wall = wall, sw = sw, P = Pc, grp = grp, polished = polished)
        push!(case_rows, Any[kmid, cname, status, nacc, nrej, nit, final === nothing ? -1 : final.iterations, wall, polished, jp.ly.N,
                             ko["u_axis_20D"], ko["u_axis_50D"], ko["Z_axis_20D"], ko["Z_axis_50D"], ko["half_width_50D"],
                             ko["entrained_50D"], ko["L_rec"], ko["u_min_lip"], ko["omega_max_lip"], lw.omega_top_row, lw.omega_diag,
                             bal.mass, bal.elements..., bal.momentum_z, bal.backflow_rel, ko["h_rec"], ko["L_rec_mid"]])
        write_csv(ex("cases.csv"), ["mesh", "case", "status", "pseudo_steps", "rejected", "newton_its", "final_its", "wall_s", "polished", "N",
                                    "u_axis_20D", "u_axis_50D", "Z_axis_20D", "Z_axis_50D", "half_width_50D_m", "entrained_50D_kgs",
                                    "L_rec_m", "u_min_lip", "omega_max_lip", "omega_lip_top_row", "omega_diag", "mass_rel",
                                    "C_rel", "H_rel", "O_rel", "N_rel", "momentum_z_rel", "backflow_rel", "h_rec_m", "L_rec_mid_m"], case_rows)
    end

    # ------------------------------------------------------------------------------------------ G2.1 identities on M0
    if get(st2, "identities", true) && haskey(results, "$(CM)/default")
        jp0 = results["$(CM)/default"].jp
        sw2a = resolve_switches(2, merge(base_sw, Dict{String,Any}("TKE_IN_STRESS" => "off")))
        Yo = coflow_inlet_Y(P0); ko_ = jp0.ko
        kcf = 1.5 * (P0.I_T_cf * P0.U_cf)^2; wcf = sqrt(kcf) / (ko_.beta0s^(1 / 4) * P0.L_T_cf)
        ijj = jp0.m.range[:jet]; idat = (jp0.uval[ijj, 1], jp0.kin[ijj], jp0.win[ijj])
        jpa = JetProblem(P0, CM, sw2a; no_pipe = true, inlet_data = idat, inlet_override = (u = P0.U_cf, Y = Yo, k = kcf, w = wcf))
        ua = zeros(jpa.ly.N)
        for q in 1:jpa.nc
            uN_idx(jpa.ly, q) > 0 && (ua[uN_idx(jpa.ly, q)] = P0.U_cf)
            ua[lk_idx(jpa.ly, q)] = log(kcf); ua[lw_idx(jpa.ly, q)] = log(wcf)
            for s in 1:NSOLVED
                ua[lY_idx(jpa.ly, q, s)] = SyngasJet.yunk(jpa, Yo[s])
            end
        end
        ea = identity_residuals(jpa, ua, :a)
        Ys = 0.5 .* jp0.Yin[:, 1] .+ 0.5 .* Yo
        jpb = JetProblem(P0, CM, resolve_switches(2, base_sw); inlet_data = idat, inlet_override = (u = nothing, Y = Ys, k = kcf, w = wcf))
        ub = copy(results["$(CM)/default"].u)
        for q in 1:jpb.nc, s in 1:NSOLVED
            ub[lY_idx(jpb.ly, q, s)] = SyngasJet.yunk(jpb, Ys[s])
        end
        eb = identity_residuals(jpb, ub, :b; Ystar = Ys)
        jpb.convection = :upwind1
        eb1 = identity_residuals(jpb, ub, :b; Ystar = Ys)
        ed = identity_residuals(jp0, results["$(CM)/default"].u .* (1 .+ 1e-3 .* randn(MersenneTwister(3), jp0.ly.N)), :d)
        g = gates["G2_1"]["rel_tol"]
        addgate!("G2.1", "identity (a) uniform flow, $CM without the pipe", @sprintf("%.1e", ea), "<= $g", passfail(ea <= g))
        addgate!("G2.1", "identity (b) uniform composition, $CM, the converged velocity field (vanalbada; upwind1)", @sprintf("%.1e; %.1e", eb, eb1),
                 "<= $g", passfail(max(eb, eb1) <= g))
        addgate!("G2.1", "identity (d) element telescoping, $CM, a perturbed converged state", @sprintf("%.1e", ed), "<= $g", passfail(ed <= g))
    end
    # ------------------------------------------------------------------------- §11.10 step 5: AD against central differences
    if haskey(results, "$(CM)/default")
        r = results["$(CM)/default"]; jp0 = r.jp
        for (lab, us) in (("perturbed initial state", jet_initial(jp0) .* (1 .+ 1e-3 .* randn(MersenneTwister(4), jp0.ly.N))),
                          ("perturbed converged state", r.u .* (1 .+ 1e-3 .* randn(MersenneTwister(5), jp0.ly.N))))
            A = jp0.jac(us)
            cols = rand(MersenneTwister(6), 1:jp0.ly.N, gates["ad_spot"]["n_columns"])
            w, wc = ad_spot_check((F, x) -> residual!(jp0, F, x; pseudo = false), A, us; h_rel = P0.fd_spot_h, h_log = P0.fd_spot_h,
                                  is_log = j -> is_log_unknown(jp0, j), columns = cols)
            addgate!("§11.10-5", "$CM sparse AD against central differences, $(length(cols)) random columns, $lab",
                     @sprintf("worst %.1e (column %s)", w, decode_str(jp0, wc)), "<= $(P0.fd_spot_tol)",
                     w <= P0.fd_spot_tol ? "pass" : "reported (F2-1: check the h-scan before reading it as an AD error)")
        end
    end
    # -------------------------------------------------------------------------------------------- G2.4, G2.8, G2.9 per case
    for k in sort(collect(keys(results)))
        r = results[k]
        if r.status !== :converged
            addgate!("G2.4", "$k converged", string(r.status), "converged", "FAIL"); continue
        end
        g4 = gates["G2_4"]
        okr = all(v[1] <= get(relres_tol, g, Inf) for (g, v) in r.grp)
        wg = argmax(g -> r.grp[g][1] / get(relres_tol, g, Inf), collect(keys(r.grp)))
        addgate!("G2.4", "$k converged; relative residual per row group against REL_RES_TOL (§11.7, measured on $(relres_src[]))$(r.polished ? "; polished" : "")",
                 @sprintf("worst group %s: %.1e (tolerance %.1e, row %s)", wg, r.grp[wg][1], get(relres_tol, wg, NaN), decode_str(r.jp, r.grp[wg][2])),
                 "<= REL_RES_TOL", passfail(okr))
        okb = r.bal.mass <= g4["mass_element_rel"] && all(<=(g4["mass_element_rel"]), r.bal.elements)
        addgate!("G2.4", "$k balances: mass; elements C, H, O, N", @sprintf("%.1e; %.1e %.1e %.1e %.1e", r.bal.mass, r.bal.elements...),
                 "<= $(g4["mass_element_rel"])", passfail(okb))
        addgate!("G2.4", "$k axial momentum over the union of the u-CVs (sum of the u rows / their gross terms)", @sprintf("%.1e", r.bal.momentum_z),
                 "<= $(g4["momentum_z_rel"])", passfail(r.bal.momentum_z <= g4["momentum_z_rel"]))
        addgate!("G2.8", "$k outlet backflow", @sprintf("%.2e", r.bal.backflow_rel), "<= $(gates["G2_8"]["backflow_rel"])",
                 passfail(r.bal.backflow_rel <= gates["G2_8"]["backflow_rel"]))
        A = r.jp.jac(r.u)
        mcm = min_column_max(A)
        yn2 = minimum(r.cf.Y[NSPECIES, :])
        if r.jp.yvar                                   # F2-8: the minimum Y_i of the state; below zero beyond round-off fails
            ymins = [minimum(r.cf.Y[q, :]) for q in 1:NSPECIES]; ylim = gates["G2_9"]["y_min_roundoff"]
            addgate!("G2.9", "$k positivity (k, ω); smallest column max of the Jacobian; smallest Y_i per species (SPECIES_VAR = :y)",
                     @sprintf("k_min %.3g, ω_min %.3g; %.2e; ", minimum(r.cf.k), minimum(r.cf.w), mcm) *
                     join(["$(SPECIES[q]) $(@sprintf("%.2e", ymins[q]))" for q in 1:NSPECIES], ", "),
                     "> 0; >= $(gates["G2_9"]["min_column_max"]); Y_i >= $(ylim)",
                     passfail(minimum(r.cf.k) > 0 && mcm >= gates["G2_9"]["min_column_max"] && all(>=(ylim), ymins)))
        else
            minl = minimum(r.u[lY_idx(r.jp.ly, q, s)] for q in 1:r.jp.nc for s in 1:NSOLVED)
            addgate!("G2.9", "$k positivity (k, ω, Y_N2 by closure); smallest column max of the Jacobian; smallest ln Y",
                     @sprintf("k_min %.3g, ω_min %.3g, Y_N2,min %.4g; %.2e; %.1f", minimum(r.cf.k), minimum(r.cf.w), yn2, mcm, minl),
                     "> 0; >= $(gates["G2_9"]["min_column_max"]); > $(P0.ell_stop)",
                     passfail(minimum(r.cf.k) > 0 && yn2 > 0 && mcm >= gates["G2_9"]["min_column_max"] && minl > P0.ell_stop))
        end
        for (wname, s) in r.ws
            addgate!("O-27", "$k wall $(wname) ($(s.n) cells)", @sprintf("y_P+ %.3g … %.3g; ω_P/ω_log %.3g … %.3g; ω_P/ω_vis %.3g … %.3g",
                     s.yplus..., s.omega_log..., s.omega_vis...), "reported", "reported")
        end
    end
    # -------------------------------------------------------------------------------------------- G2.5 the pipe vs Stage 1
    for mid in (CM, FM)
        k = "$mid/default"; conv(k) || continue
        r = results[k]; jp = r.jp
        j = argmin(abs.(jp.zc .- jp.m.Lp / 2))
        dev = 0.0
        for i in jp.m.range[:jet]
            q = jp.cid[i, j]
            dev = max(dev, abs(r.cf.u[q] / jp.uval[i, 1] - 1), abs(r.cf.k[q] / jp.kin[i] - 1), abs(r.cf.w[q] / jp.win[i] - 1))
        end
        addgate!("G2.5", "$k pipe cells at z = L_p/2 against the Stage-1 profile (u, k, ω)", @sprintf("max rel %.2e (z = %.2f mm)", dev, 1e3 * jp.zc[j]),
                 "<= $(gates["G2_5"]["rel_tol"])", passfail(dev <= gates["G2_5"]["rel_tol"]))
    end
    # ---------------------------------------------------------------------------------------- G2.6 mesh, G2.7 smoothing
    gb = gates["budget"]
    keyset = ["u_axis_20D", "u_axis_50D", "Z_axis_20D", "Z_axis_50D", "half_width_50D", "entrained_50D", "L_rec", "h_rec", "u_min_lip"]
    if conv("$(CM)/default") && conv("$(FM)/default")
        for kk in keyset
            y1 = results["$(CM)/default"].ko[kk]; y2 = results["$(FM)/default"].ko[kk]
            r1 = richardson2(y1, y2, gb["richardson_r_min"], gb["richardson_p_budget"])
            r2 = richardson2(y1, y2, gb["richardson_r_min"], gb["richardson_p_reported"])
            addgate!("G2.6", "two-level estimate of $kk", @sprintf("%s %.6g, %s %.6g; y∞ (p=1) %.6g, E_ours %.3g (%.2f %%); y∞ (p=2) %.6g",
                     CM, y1, FM, y2, r1.yinf, r1.E, 100 * r1.E / abs(y2), r2.yinf), "reported (≤ 0.25 % pre-paper, O-28)", "reported")
        end
    end
    for (cn, lab) in (("eps-up", "ε_up 1e-3 → 1e-4"), ("eps-lim", "ε_lim 1e-3 → 1e-4"), ("eps-chi", "ε_χ 1e-6 → 1e-8"),
                      ("gpen-1e5", "Γ_pen 1e4 → 1e5 μ"))
        k = "$(CM)/$cn"; (conv(k) && conv("$(CM)/default")) || continue
        ks = [kk for kk in keyset if results["$(CM)/default"].ko[kk] != 0]
        chgs = [abs(results[k].ko[kk] / results["$(CM)/default"].ko[kk] - 1) for kk in ks]
        chg = maximum(chgs)
        addgate!("G2.7", "$CM $lab: largest change of the key outputs", @sprintf("%.2e (%s)", chg, ks[argmax(chgs)]), "<= $(gates["G2_7"]["key_output_rel_change"])",
                 passfail(chg <= gates["G2_7"]["key_output_rel_change"]))
    end
    # ------------------------------------------------------------------------------------------------ the ablation table
    abl = Vector{Vector{Any}}()
    if conv("$(CM)/default")
        for k in sort(collect(keys(results)))
            startswith(k, "$(CM)/") || continue
            (endswith(k, "upwind1") || endswith(k, "-u1")) && continue          # first-order path states, not ablations
            push!(abl, vcat(Any[k], [results[k].ko[kk] for kk in keyset], [results[k].ko[kk] / results["$(CM)/default"].ko[kk] - 1 for kk in keyset]))
        end
        write_csv(ex("ablation.csv"), vcat(["case"], keyset, ["rel_" * kk for kk in keyset]), abl)
    end
    # ------------------------------------------------------------------------------------------- G2.12 lip recirculation
    # the reference's lip window from its nodes (field_nodes.txt): u_min,lip; the recirculation length along the node column of
    # the minimum (crossing to positive above it, linear interpolation); the bubble height (the highest node with w < 0)
    refdir = joinpath(ROOT, "comsol_reference", "exports")
    function ref_lip(vname)
        fn = joinpath(refdir, vname, "field_nodes.txt")
        isfile(fn) || return (u_min = NaN, L_rec = NaN, h_rec = NaN)
        names, Dn = read_comsol_export(fn)
        ir, iz, iw = comsol_col(names, "r"), comsol_col(names, "z"), comsol_col(names, "w")
        R = P0.D / 2; Rt = R + P0.Pth; Lp = P0.Lpipe
        sel = [q for q in axes(Dn, 1) if R <= Dn[q, ir] <= Rt && Lp < Dn[q, iz] <= Lp + gates["key_outputs"]["lip_window_D"] * D]
        isempty(sel) && return (u_min = NaN, L_rec = NaN, h_rec = NaN)
        qm = sel[argmin(Dn[sel, iw])]
        neg = [q for q in sel if Dn[q, iw] < 0]
        hrec = isempty(neg) ? 0.0 : maximum(Dn[neg, iz]) - Lp
        col = sort([q for q in sel if abs(Dn[q, ir] - Dn[qm, ir]) <= 1e-6 * D]; by = q -> Dn[q, iz])
        Lrec = NaN
        k0 = findfirst(==(qm), col)
        for k in k0:length(col)-1
            a, b = col[k], col[k+1]
            if Dn[a, iw] < 0 && Dn[b, iw] >= 0
                Lrec = Dn[a, iz] - Lp + (0 - Dn[a, iw]) * (Dn[b, iz] - Dn[a, iz]) / (Dn[b, iw] - Dn[a, iw]); break
            end
        end
        return (u_min = Dn[qm, iw], L_rec = Lrec, h_rec = hrec, r_umin = Dn[qm, ir], ncol = length(col))
    end
    lr = ref_lip("simplified_cold_refine2_unconverged")
    lipref = lr.u_min
    for mid in (CM, FM)
        k = "$mid/default"; conv(k) || continue
        lw = results[k].lw
        ok = lw.u_min < gates["G2_12"]["u_min_lip_below"] && lipref < gates["G2_12"]["u_min_lip_below"]
        addgate!("G2.12", "$k lip recirculation (u_min,lip < 0 in ours and in the reference)",
                 @sprintf("ours u_min,lip %.3f m/s (r/D %.3f), L_rec %.3f mm, bubble height %.3f mm (mid-line L_rec %.3f mm), ω_max,lip %.3g 1/s (top row %.3g, diagonal cells %.3g); reference (simplified_cold_refine2_unconverged, stalled at a turbulence error estimate ≈ 7e-3, E_refiter = 7e-3 |y_ref|): u_min,lip %.3f m/s, L_rec %.3f mm, bubble height %.3f mm (nodal)",
                          lw.u_min, lw.r_umin / D, 1e3 * lw.L_rec, 1e3 * lw.h_rec, 1e3 * lw.L_rec_mid, lw.omega_max, lw.omega_top_row,
                          lw.omega_diag, lr.u_min, 1e3 * lr.L_rec, 1e3 * lr.h_rec), "both < 0", passfail(ok))
    end
    # -------------------------------------------------------------------- G2.10 verification against the cold re-solves
    # §19.5: |y_ours − y_ref| ≤ E_ours + E_refdisc + E_refiter + E_props + E_smooth (+ E_geom), pointwise on the reference's
    # nodes along the line; ours is M0×2 (M0 if M0×2 did not converge, then without E_ours). E_smooth: ε_up, ε_lim, Γ_pen.
    best = conv("$(FM)/default") ? "$(FM)/default" : (conv("$(CM)/default") ? "$(CM)/default" : "")
    vrows = Vector{Vector{Any}}()
    if !isempty(best) && isdir(refdir)
        g10 = gates["G2_10"]
        rb = results[best]
        rM0 = conv("$(CM)/default") ? results["$(CM)/default"] : nothing
        rprops = conv("$(CM)/diff-scale") ? results["$(CM)/diff-scale"] : nothing
        smooth_cases = [results["$(CM)/$c"] for c in ("eps-up", "eps-lim", "gpen-1e5") if conv("$(CM)/$c")]
        has_Eo = best == "$(FM)/default" && rM0 !== nothing
        fieldof(r, nm) = nm == "w" ? r.cf.u : nm == "k" ? r.cf.k : nm == "Z" ? r.cf.Z : r.cf.Y[findfirst(==(Symbol(nm[2:end])), SPECIES), :]
        function our_line(r, kind, nm, x)
            fld = fieldof(r, nm)
            if kind == :axis
                za, fa = axis_line(r.jp, fld); return interp_lin(za, fa, x)
            end
            rr, fr = radial_line(r.jp, fld, r.jp.m.Lp + kind * D)
            return x <= rr[1] ? fr[1] : interp_lin(rr, fr, x)
        end
        bfu = bilger_beta(rb.jp.ch, rb.jp.Yin[:, 1]); box = bilger_beta(rb.jp.ch, rb.jp.Yamb)
        function ref_line(vname, file)               # x (z_exp on the axis, r on a radial line), sorted; columns; Z from the Y's
            names, Dr = read_comsol_export(joinpath(refdir, vname, file))
            ir, iz = comsol_col(names, "r"), comsol_col(names, "z")
            x = file == "axis.txt" ? Dr[:, iz] .- P0.Lpipe : Dr[:, ir]
            o = sortperm(x)
            out = Dict{String,Vector{Float64}}(nm => Dr[o, comsol_col(names, nm)] for nm in ("w", "k", ("w" * String(s) for s in SPECIES)...))
            out["Z"] = [(bilger_beta(rb.jp.ch, [out["w"*String(s)][q] for s in SPECIES]) - box) / (bfu - box) for q in eachindex(o)]
            return x[o], out
        end
        quantities = vcat([("w", g10["E_refdisc_u"], true)], [("w" * String(s), g10["E_refdisc_Y"], true) for s in SPECIES],
                          [("k", 0.0, false), ("Z", 0.0, false)])           # k and Z reported (no E_refdisc set for them)
        refs = [("simplified_cold_refine2_unconverged", g10["E_refiter_rel_stalled_cold"], :gate,
                 "approximate reference: stalled at a turbulence error estimate of 7×10⁻³"),
                ("simplified_cold_unconverged", g10["E_refiter_rel_stalled_cold_coarse"], :report,
                 "approximate reference: stalled at a turbulence error estimate of 5–6×10⁻³ (the reference's mesh counts)"),
                ("cold", g10["E_refiter_rel_converged"], :geom, "original geometry, converged; E_geom = |simplified_cold_refine2_unconverged − cold| added")]
        for (vname, eit, mode, label) in refs
            isdir(joinpath(refdir, vname)) || continue
            nline = 0; npass = 0; worst_all = 0.0
            for (kind, file) in ((:axis, "axis.txt"), (20, "radial_20D.txt"), (50, "radial_50D.txt"))
                x, ref = ref_line(vname, file)
                xg, refg = mode == :geom ? ref_line("simplified_cold_refine2_unconverged", file) : (x, ref)
                kzrow = String[]
                for (nm, Erd, gated) in quantities
                    worst = 0.0; nfail = 0; ninc = 0; npts = 0; maxdiff = 0.0; maxbud = 0.0; nskip = 0
                    for q in eachindex(x)
                        kind == :axis && x[q] < g10["z_exp_min_D"] * D && continue
                        kind != :axis && x[q] > P0.W_domain && continue
                        yref = ref[nm][q]; yo = our_line(rb, kind, nm, x[q])
                        isnan(yo) && continue
                        npts += 1
                        Eo = has_Eo ? abs(yo - our_line(rM0, kind, nm, x[q])) / (gb["richardson_r_min"]^gb["richardson_p_budget"] - 1) : 0.0
                        Ep = rprops === nothing ? 0.0 : abs(our_line(rprops, kind, nm, x[q]) - our_line(rM0, kind, nm, x[q]))
                        Es = isempty(smooth_cases) ? 0.0 : sum(abs(our_line(sc, kind, nm, x[q]) - our_line(rM0, kind, nm, x[q])) for sc in smooth_cases)
                        Eg = mode == :geom ? abs(interp_lin(xg, refg[nm], x[q]) - yref) : 0.0
                        isnan(Eg) && (Eg = 0.0)
                        budget = Eo + Erd + eit * abs(yref) + Ep + Es + Eg
                        if isnan(budget)                     # a point beyond the M0 line's last cell (r near W): not testable
                            npts -= 1; nskip += 1; continue
                        end
                        d = abs(yo - yref); maxdiff = max(maxdiff, d); maxbud = max(maxbud, budget)
                        worst = max(worst, d / budget)
                        if d > budget
                            nfail += 1
                            d <= budget + gb["inconclusive_factor"] * eit * abs(yref) && (ninc += 1)
                        end
                    end
                    npts == 0 && continue
                    lab = kind == :axis ? "centreline (z_exp ≥ $(Int(g10["z_exp_min_D"])) D)" : "radial $(kind) D"
                    res = nfail == 0 ? "pass" : (ninc == nfail ? "FAIL (within 3 × E_refiter of a stalled reference: inconclusive)" : "FAIL")
                    gated || (res = "reported (" * res * " against the budget without E_refdisc)")
                    mode == :gate || (res = "reported (" * res * ")")
                    push!(vrows, Any[vname, lab, nm, best, npts, maxdiff, maxbud, worst, nfail, ninc, res, has_Eo, rprops !== nothing,
                                     length(smooth_cases), eit])
                    if gated
                        nline += 1; nfail == 0 && (npass += 1); worst_all = max(worst_all, worst)
                    end
                    if mode == :gate && gated
                        addgate!("G2.10", "$best vs $vname: $lab $(nm == "w" ? "axial velocity" : nm)",
                                 @sprintf("%d points (%d beyond the M0 line skipped); max |Δ| %.4g; worst |Δ|/budget %.3f; %d over budget (%s; E_refiter = %.0e |y_ref| in the budget)",
                                          npts, nskip, maxdiff, worst, nfail, label, eit), "|Δ| <= E_ours + E_refdisc + E_refiter + E_props + E_smooth", res)
                    elseif mode == :gate
                        push!(kzrow, @sprintf("%s max |Δ| %.4g (worst |Δ|/(E_ours+E_refiter+E_props+E_smooth) %.2f)", nm, maxdiff, worst))
                    end
                end
                if mode == :gate && !isempty(kzrow)
                    lab = kind == :axis ? "centreline (z_exp ≥ $(Int(g10["z_exp_min_D"])) D)" : "radial $(kind) D"
                    addgate!("G2.10", "$best vs $vname: $lab k and Z", join(kzrow, "; ") * " ($label)", "reported", "reported")
                end
            end
            mode == :gate || addgate!("G2.10", "$best vs $vname (u and the six mass fractions on the centreline and at 20 D, 50 D)",
                                      @sprintf("%d of %d line-quantities within the budget; worst |Δ|/budget %.3f (%s; E_refiter = %.0e |y_ref|)",
                                               npass, nline, worst_all, label, eit), "reported", "reported")
        end
        write_csv(ex("verification.csv"), ["reference", "line", "quantity", "ours", "points", "max_abs_diff", "max_budget",
                                           "worst_ratio_to_budget", "points_over_budget", "inconclusive", "result", "E_ours_in",
                                           "E_props_in", "n_smoothing_terms", "E_refiter_rel"], vrows)
        # the near field (z_exp < 20 D): reported as approximate, no pass/fail
        for vname in ("simplified_cold_refine2_unconverged", "simplified_cold_unconverged")
            isdir(joinpath(refdir, vname)) || continue
            x, ref = ref_line(vname, "axis.txt")
            dd = Float64[]; zz = Float64[]
            for q in eachindex(x)
                0 <= x[q] < g10["z_exp_min_D"] * D || continue
                yo = our_line(rb, :axis, "w", x[q]); isnan(yo) && continue
                push!(dd, yo - ref["w"][q]); push!(zz, x[q])
            end
            isempty(dd) && continue
            kmax = argmax(abs.(dd))
            addgate!("G2.10", "$best vs $vname: centreline u for z_exp < 20 D (near field)",
                     @sprintf("max |Δ| %.3f m/s at %.1f D over %d points (stalled reference, E_refiter %.0e; the two COMSOL cold states differ by up to 4.4 m/s at 10 D)",
                              abs(dd[kmax]), zz[kmax] / D, length(dd), vname == "simplified_cold_unconverged" ? g10["E_refiter_rel_stalled_cold_coarse"] : g10["E_refiter_rel_stalled_cold"]),
                     "reported as approximate (no pass/fail)", "reported")
        end
    end
    # ------------------------------------------------------------------------------------- G2.11 round-jet benchmarks (V9–V11)
    function jet_fits(zexpD, uax, halfw_z, halfw)    # decay: U_b/(u − U_cf) = (z/D − z0/D)/B; spreading: dr½/dz
        sel = [q for q in eachindex(zexpD) if 30 <= zexpD[q] <= 100]
        sel2 = [q for q in eachindex(halfw_z) if 30 <= halfw_z[q] <= 100 && !isnan(halfw[q])]
        (length(sel) >= 3 && length(sel2) >= 3) || return NaN, NaN, NaN
        x = zexpD[sel]; y = P0.U_jet ./ (uax[sel] .- P0.U_cf)
        A = hcat(x, ones(length(x))); cdec = A \ y
        Bdec = 1 / cdec[1]; z0 = -cdec[2] * Bdec
        A2 = hcat(halfw_z[sel2] .* D, ones(length(sel2))); cs = A2 \ halfw[sel2]
        return Bdec, z0, cs[1]
    end
    for k in ("$(CM)/default", "$(FM)/default")
        conv(k) || continue
        r = results[k]; jp = r.jp
        za, ua = axis_line(jp, r.cf.u)
        zs = Float64[]; hw = Float64[]
        for j in 1:jp.nz
            zexp = jp.zc[j] - jp.m.Lp; 25D <= zexp <= 105D || continue
            ur = [jp.fluid[i, j] ? r.cf.u[jp.cid[i, j]] : NaN for i in 1:jp.nr]
            push!(zs, zexp / D); push!(hw, crossing_r(jp.rc, ur .- P0.U_cf, 0.5 * (ur[1] - P0.U_cf)))
        end
        B, z0, S = jet_fits(za ./ D, ua, zs, hw)
        addgate!("G2.11", "$k round jet: decay constant B, virtual origin z0, spreading rate S (30–100 D)",
                 @sprintf("B %.3f, z0 %.2f D, S %.4f; ṁ_e(50 D) %.4g kg/s", B, z0, S, r.ko["entrained_50D"]), "reported (S ≈ 0.09–0.10 for a free round jet, S17 a lead)", "reported")
    end
    if isdir(joinpath(refdir, "simplified_cold_refine2_unconverged"))
        names, Dr = read_comsol_export(joinpath(refdir, "simplified_cold_refine2_unconverged", "axis.txt"))
        iz, iw = comsol_col(names, "z"), comsol_col(names, "w")
        o = sortperm(Dr[:, iz]); zr = (Dr[o, iz] .- P0.Lpipe) ./ D; wr = Dr[o, iw]
        zs = Float64[]; hw = Float64[]
        for n in (30, 40, 50, 60, 75, 100)
            f = joinpath(refdir, "simplified_cold_refine2_unconverged", "radial_$(n)D.txt"); isfile(f) || continue
            nm, Dl = read_comsol_export(f); ir2, iw2 = comsol_col(nm, "r"), comsol_col(nm, "w")
            o2 = sortperm(Dl[:, ir2])
            push!(zs, n); push!(hw, crossing_r(Dl[o2, ir2], Dl[o2, iw2] .- P0.U_cf, 0.5 * (Dl[o2[1], iw2] - P0.U_cf)))
        end
        B, z0, S = jet_fits(zr, wr, zs, hw)
        addgate!("G2.11", "reference simplified_cold_refine2_unconverged (stalled, ≈ 7e-3): B, z0, S (30–100 D)",
                 @sprintf("B %.3f, z0 %.2f D, S %.4f", B, z0, S), "reported", "reported")
    end
    # ------------------------------------------------------------------------- SHEAR_FACE_MEAN sensitivity (Stage-1 gate item 1)
    if conv("$(CM)/default") && conv("$(CM)/shear-harmonic")
        a = results["$(CM)/default"]; b = results["$(CM)/shear-harmonic"]
        ja = a.jp; jb = b.jp
        za, ua = axis_line(ja, a.cf.u); _, ub_ = axis_line(jb, b.cf.u)
        _, ka = axis_line(ja, a.cf.k); _, kb = axis_line(jb, b.cf.k)
        nfz = [j for j in 1:ja.nz if 0 <= za[j] <= 10D]
        lipk(r) = maximum(r.cf.k[r.jp.cid[i, j]] for i in r.jp.m.range[:lip] for j in first(r.jp.m.range[:downstream]):r.jp.nz if r.jp.zc[j] <= r.jp.m.Lp + 2D)
        addgate!("SHEAR_FACE_MEAN", "$CM harmonic (sensitivity) vs arithmetic (model): inlet profile",
                 @sprintf("U_c %.4f vs %.4f m/s (%+.2f %%); k on the axis %.3f vs %.3f m²/s² (%+.1f %%)", jb.uval[1, 1], ja.uval[1, 1],
                          100 * (jb.uval[1, 1] / ja.uval[1, 1] - 1), jb.kin[1], ja.kin[1], 100 * (jb.kin[1] / ja.kin[1] - 1)), "reported", "reported")
        addgate!("SHEAR_FACE_MEAN", "$CM harmonic vs arithmetic: centreline near field (z_exp 0–10 D)",
                 @sprintf("max |Δu| %.3f m/s, max |Δk| %.3f m²/s²; u at 5 D %.3f vs %.3f, 10 D %.3f vs %.3f", maximum(abs.(ub_[nfz] .- ua[nfz])),
                          maximum(abs.(kb[nfz] .- ka[nfz])), interp_lin(za, ub_, 5D), interp_lin(za, ua, 5D), interp_lin(za, ub_, 10D),
                          interp_lin(za, ua, 10D)), "reported", "reported")
        addgate!("SHEAR_FACE_MEAN", "$CM harmonic vs arithmetic: k at the lip (window max) and the lip recirculation",
                 @sprintf("k max %.3f vs %.3f m²/s²; u_min,lip %.3f vs %.3f m/s; L_rec %.3f vs %.3f mm; bubble height %.3f vs %.3f mm", lipk(b), lipk(a),
                          b.lw.u_min, a.lw.u_min, 1e3 * b.lw.L_rec, 1e3 * a.lw.L_rec, 1e3 * b.lw.h_rec, 1e3 * a.lw.h_rec), "reported", "reported")
    end
    # ------------------------------------------------------------------------------------------- linear solver timing (M0x2)
    for k in ("$(CM)/default", "$(FM)/default")
        conv(k) || continue
        r = results[k]
        t0 = time(); A = r.jp.jac(r.u); tj = time() - t0
        b = randn(MersenneTwister(1), size(A, 1))
        plu = AffineLU(); t0 = time(); x, ok = SyngasJet.factor_solve!(plu, A, b); tf = time() - t0
        t0 = time(); x2, ok2 = SyngasJet.factor_solve!(plu, A, b); tf2 = time() - t0
        F = plu.F
        addgate!("linear", "$k Jacobian and UMFPACK (nnz $(nnz(A)), $(r.jp.ly.N) unknowns)",
                 @sprintf("Jacobian %.2f s; first factorisation + solve %.2f s, refresh %.2f s; L+U nnz %.3g; true residual %.1e (random b)",
                          tj, tf, tf2, nnz(F.L) + nnz(F.U), plu.last_linres), "reported (Pardiso not installed: benchmark not available)", "reported")
    end

    # ------------------------------------------------------------------------------------------- manifest, gates, summary
    write_manifest(outdir; stage = 2, run = run, P = P0, sw = resolve_switches(2, base_sw),
                   meshes = Dict{String,String}(k => results[k].jp.m.sha256 for k in keys(results)),
                   extra = Dict{String,Any}("cases" => sort(collect(keys(results)))))
    write_csv(joinpath(outdir, "gates_stage2.csv"), ["gate", "item", "value", "criterion", "result"], gate_rows)
    nf = count(r -> startswith(string(r[5]), "FAIL"), gate_rows)
    wall = time() - T_START
    write_csv(joinpath(outdir, "summary.csv"), ["key", "value"],
              [["stage", 2], ["cases", length(results)], ["cases_converged", count(r -> r.status === :converged, values(results))],
               ["gate_items", length(gate_rows)], ["gate_items_failed", nf], ["wall_time_s", wall],
               ["julia_threads", Threads.nthreads()], ["host", gethostname()], ["params_sha256", P0.sha256]])
    println("="^110)
    println("GATE TABLE (Stage 2)")
    for r in gate_rows
        @printf("%-15s %-9s %s | %s | %s\n", r[1], r[5], r[2], r[3], r[4])
    end
    println("="^110)
    @printf("Stage 2 done in %.1f s; %d cases, %d gate items, %d FAIL. Outputs: %s\n", wall, length(results), length(gate_rows), nf, outdir)
    return nf
end

nf = main(length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "runs", "stage2_m0.toml"))
exit(nf == 0 ? 0 : 1)
