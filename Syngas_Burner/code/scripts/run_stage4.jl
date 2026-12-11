# Stage 4 driver (guide §14.6): heat release and variable density, the full model (REACTIONS = :on, ENERGY = :solve; species in
# ℓ = ln Y, T per cell). Each case is solved from its start: the converged Stage-3 state of the same mesh with T from the
# adiabatic mixing enthalpy (§7.3, "stage3:<mesh>/<case>", CFL₀ = cfl0_stage4 unless the case names one), the converged state of
# another Stage-4 case ("case:…"), or a coarser Stage-4 state prolonged ("prolong:…"), with the pseudo-time march, the steady
# solve, the polish in the guide's weights, and the path devices approved for Stage 4 (Stage-3 gate, item 1). Then the gates of
# §14.6 (G4.2–G4.6, G4.8; G4.1 by the tests; G4.7 by scripts/verify_stage4.jl), the branch gates B1–B4 (§7.5), the key outputs
# and the exports for the plots. Exits (never starts Stage 5).
#
#   julia --project -t <threads> scripts/run_stage4.jl runs/stage4_<name>.toml
#
# Runs on [workstation] only (guide §16.3).

using SyngasJet
using SyngasJet: read_derived_csv, bilger_beta, write_csv, residual!, ptc_off!, interp_lin, decode_str, group_residuals, read_comsol_export, comsol_col,
                 identity_residuals, axis_line, radial_line, min_column_max, ad_spot_check, is_log_unknown, lY_idx, AffineLU,
                 kernel_services, step_guard, newton_affine!, save_state!, load_state, PTCStep, richardson2
using Printf, TOML, Dates, LinearAlgebra, Random, SparseArrays

const ROOT = normpath(joinpath(@__DIR__, ".."))
const T_START = time()
passfail(b::Bool) = b ? "pass" : "FAIL"

"""
A case's cached steady state stands in for its solve only if its manifest has the same switches and numerics rows and the same
parameter values (rows added since are allowed), and src/ (except the post-processing in src/post2d.jl, the pseudo-time march
in src/ptc.jl and the linear solver in src/linsolve.jl), data/ and the package files are unchanged since its commit. The march
and the linear solver are the path: they cannot change a converged state beyond the Newton tolerance (the march's exemption
added at Stage 4, when F3-5 and F2-6 were adjusted for M0×2 after the M0 states had converged; the solver's on 2026-11-09,
with the :pardiso backend, O-24); data/validation/
(the flame A uncertainties, Stage 5) is read by no Julia code. Returns (reuse, why, soft): `soft` marks a refusal that only
code, data or added rows caused, which the case loop may lift by verification (Stage 5b, F5b-1): the cached state is reused
when every row group's relative residual under the current code is within gates G4_2.reuse_relres. Every reused state is
re-checked by G4.2 in the run that reuses it.
"""
function reusable(cdir, sw, Pc)
    fs = joinpath(cdir, "steady.bin"); fm = joinpath(cdir, "MANIFEST.toml")
    (isfile(fs) && isfile(fm)) || return false, "", false
    man = TOML.parsefile(fm)
    # the parameter values, not the file's bytes: a change of provenance text (status, source) does not force a re-solve
    vm = get(man, "params_sha256", "") == Pc.sha256 ? :equal : same_values(cdir, Pc)
    vm === :differs && return false, "parameter values differ", false
    all(get(man["switches"], String(k), String(SyngasJet.SWITCH_REGISTRY[k].default)) == String(v) for (k, v) in pairs(sw)) || return false, "switches differ", false
    all(get(man["numerics"], String(r.id), NaN) == getproperty(Pc, r.id) for r in Pc.rows if r.group == "numerics") ||
        return false, "numerics rows differ", false
    old = String(get(man, "git_commit", "none"))
    ok = try
        success(`git -C $ROOT diff --quiet $old HEAD -- src data Project.toml Manifest.toml ':(exclude)src/post2d.jl' ':(exclude)src/ptc.jl' ':(exclude)src/linsolve.jl' ':(exclude)data/validation'`)
    catch
        false
    end
    ok || return false, "src, data or the package files differ from commit $old" * (vm === :added ? "; parameter rows added since" : ""), true
    vm === :added && return false, "parameter rows added since commit $old", true
    return true, old, false
end

"""
The cached case's parameter values (its params.txt) against the current file: :equal (same rows, same values), :added (every
cached row present with its value, rows added since), or :differs.
"""
function same_values(cdir, Pc)
    f = joinpath(cdir, "params.txt"); isfile(f) || return :differs
    vals = Dict{String,Float64}()
    for ln in eachline(f)
        startswith(ln, "#") && continue
        t = split(ln); length(t) >= 2 || continue
        v = tryparse(Float64, t[2]); v === nothing || (vals[String(t[1])] = v)
    end
    cur = Dict(String(r.id) => Float64(getproperty(Pc, r.id)) for r in Pc.rows)
    all(haskey(cur, k) && cur[k] == v for (k, v) in vals) || return :differs
    return length(vals) == length(cur) ? :equal : :added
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
    run.stage == 4 || error("run_stage4.jl needs a stage-4 run file")
    gates = TOML.parsefile(joinpath(ROOT, "test", "gates.toml"))
    P0 = read_parameters(; overrides = run.numerics)
    SyngasJet.seg_settings!(run.ptc)                       # the settings of PTC_STEP = :segregated, if the run file gives any (O-35); checked here, set per case
    isempty(run.ptc) || println("[ptc] settings of the run file: ", run.ptc)
    st3 = run.stage_table
    CM = String(get(st3, "coarse", "M0")); FM = String(get(st3, "fine", "M0x2"))
    FC = String(get(st3, "fine_case", "default"))          # the fine mesh's production case (default; "prolonged" if that path is used)
    outdir = joinpath(ROOT, "output_stage4", run.mesh, run.name)
    ex(name) = joinpath(outdir, "exports", name)
    mkpath(joinpath(outdir, "exports"))
    println("="^110)
    println("Stage 4 — heat release and variable density (guide §14.6)")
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
    keyset = ["T_max", "r_Tmax", "z_Tmax", "Tc_20D", "Tc_40D", "Tc_60D", "Tc_peak", "z_Tc_peak", "Q_f", "Q_T",
              "YCO2_20D", "YCO2_50D", "YH2O_20D", "YH2O_50D", "L_f", "z_b", "u_axis_20D", "u_axis_50D", "Z_axis_20D", "Z_axis_50D",
              "L_rec", "h_rec", "u_min_lip"]
    dq = read_derived_csv(P0)[2]; Tad = dq["T_ad_Zst_ref"].value; Qfuel = dq["Q_release_complete"].value

    for c in st3["cases"]
        cname = c["name"]; mid = c["mesh"]; key = "$(mid)/$(cname)"
        # the linear solver (src/linsolve.jl): the case's `linear`, else the run file's [solver] table, else Pardiso (the default
        # for Stages 2–4 since 2026-11-19, Researcher B; the first build's states were solved with UMFPACK)
        SyngasJet.LINEAR_SOLVER[] = Symbol(get(c, "linear", get(run.solver, "linear", "pardiso")))
        # the sweeps' settings (PTC_STEP = :segregated, O-35): the defaults, then the run file's [ptc] table, then the case's `ptc`
        SyngasJet.seg_reset!(); SyngasJet.seg_settings!(run.ptc); SyngasJet.seg_settings!(Dict{String,Any}(get(c, "ptc", Dict{String,Any}())))
        haskey(c, "ptc") && println("case $key: [ptc] settings of the case: ", c["ptc"])
        sw = resolve_switches(4, merge(base_sw, Dict{String,Any}(get(c, "switches", Dict{String,Any}()))))
        nov = merge(Dict{Symbol,Float64}(run.numerics), Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in get(c, "numerics", Dict())))
        Pc = read_parameters(; overrides = nov)
        cdir = joinpath(ROOT, "output_stage4", mid, cname)
        mkpath(cdir)
        println("-"^110)
        reuse, why, soft = get(st3, "reuse_steady", false) ? reusable(cdir, sw, Pc) : (false, "", false)
        if !reuse && soft
            # verified reuse (F5b-1): only code, data or added parameter rows changed since the state's commit; the cached state
            # is reused if it solves the current equations, every row group within gates G4_2.reuse_relres (before any polish)
            jpv = JetProblem(Pc, mid, sw); uv, _ = load_state(joinpath(cdir, "steady.bin"))
            qv = group_residuals(jpv, uv); gw, vw = argmax(p -> p[2][1], collect(qv))
            if vw[1] <= gates["G4_2"]["reuse_relres"]
                why = "$why; verified: worst row-group relative residual $(@sprintf("%.1e", vw[1])) ($(gw)) under the current code"
                reuse = true
            else
                why = "$why; verification failed: $(gw) at $(@sprintf("%.1e", vw[1]))"
            end
        end
        if !reuse && (get(st3, "reuse_only", false) || get(c, "reuse_only", false))     # per case too (Stage 5b: never re-solve it)
            # the gate assembly: a case that cannot be reused is recorded as not converged (its own run's record), never re-solved
            println("case $key: not reusable ($why); recorded as not converged (reuse_only), not solved")
            results[key] = (status = :not_converged, hist = PTCStep[], sw = sw)
            push!(case_rows, Any[mid, cname, "not converged (cached run)"]); continue
        end
        if !reuse
            arch = archive_case!(cdir)
            isempty(arch) || println("case $key: the previous contents of its directory moved to $(relpath(arch, cdir))")
        end
        jp = JetProblem(Pc, mid, sw)
        start = get(c, "start", "")
        t0 = time(); jp.jac = SparseADJacobian(jp)
        @printf("pattern of %s: probed in %.1f s; nnz %d, %d colours\n", key, time() - t0, nnz(jp.jac.pattern), jp.jac.ncolors)
        if startswith(start, "resume:")
            # resume a march from one of its cached accepted pseudo-steps (§13: every accepted step is cached), at the CFL recorded
            # in the cache's header, or at the CFL given after '@' (the CFL at which that step was accepted, when the header holds
            # the next step's grown CFL); the per-cell Δτ factors of F2-6 restart from 1 (a path device)
            spec = split(start[8:end], '@')
            f = joinpath(ROOT, "output_stage4", spec[1])
            u, hdr = load_state(f)
            (hdr.mesh_id == jp.mesh_id && hdr.N == jp.ly.N) || error("resume: $f is on another mesh or layout")
            cfl0 = length(spec) > 1 ? parse(Float64, spec[2]) : hdr.cfl; first_step = false
            @printf("case %s: resumed from the cached pseudo-step %d (%s; header CFL %.3g) at CFL %.3g, μ %.3g\n", key, hdr.ptc_step,
                    spec[1], hdr.cfl, cfl0, hdr.mu)
        elseif startswith(start, "stage3T0:")
            # B5 / the §7.3 fallback: the converged Stage-3 state with T = T₀ everywhere, the start of the θ_h homotopy at θ_h = 0
            src = start[10:end]; cdir3 = joinpath(ROOT, "output_stage3", src)
            man3 = TOML.parsefile(joinpath(cdir3, "MANIFEST.toml"))
            jp3 = JetProblem(Pc, mid, resolve_switches(3, Dict{String,Any}(k => v for (k, v) in man3["switches"] if v != "not_applicable")))
            u3, _ = load_state(joinpath(cdir3, "steady.bin"))
            u = jet_initial_energy(jp, jp3, u3)
            for q in 1:jp.nc
                u[SyngasJet.T_idx(jp.ly, q)] = jp.T0
            end
            cfl0 = Pc.cfl0_continuation; first_step = true
            println("case $key: initial state from the Stage-3 state $src with T = T₀ (the θ_h homotopy's start, §7.3 fallback, B5)")
        elseif start == "coflow" || start == "coflow-k0"
            # O-35 (2026-11-20): B6's state at rest with the coflow's own composition everywhere (its 1e-5 seeds of CO, CO₂, H₂,
            # H₂O instead of Y_trace = 1e-20; the reference starts them at 0, which ln Y cannot hold): from B6's state the march
            # rejected its first step on the ln Y guard in the coflow inlet's first row, where the seeds rise from 1e-20 to 1e-5
            # (run s4_all_restM0_20261120-1556). "coflow-k0": with §7.3's initial k₀ = 1.5 (I₀ U_b)², ω₀ = k₀^½/(β₀*^¼ l₀ R) in
            # every cell instead of the coflow's (k_cf, ω_cf: the reference's default k and ω are not in our inputs, and both are
            # stand-ins): from k_cf, ω_cf the first step stalled on ln k above the pipe exit at every CFL down to 0.008, where the
            # flow continuity sets up within the step strains the lip corner at S²/ω_cf ≈ 10⁹ s⁻¹ (run s4_all_restM0_20261120-1605)
            k0 = start == "coflow-k0" ? 1.5 * (Pc.stage1_init_I * Pc.U_jet)^2 : jp.kamb
            w0 = start == "coflow-k0" ? sqrt(k0) / (jp.ko.beta0s^(1 / 4) * Pc.stage1_init_l * Pc.D / 2) : jp.wamb
            u = zeros(jp.ly.N)
            for q in 1:jp.nc
                u[SyngasJet.lk_idx(jp.ly, q)] = log(k0); u[SyngasJet.lw_idx(jp.ly, q)] = log(w0)
                for s_ in 1:NSOLVED
                    u[lY_idx(jp.ly, q, s_)] = log(max(jp.Yamb[s_], Pc.Y_trace))
                end
                u[SyngasJet.T_idx(jp.ly, q)] = jp.T0
            end
            cfl0 = Pc.cfl0; first_step = true
            @printf("case %s: at rest with the coflow's composition (seeds included) everywhere, T₀, k %.3g m²/s², ω %.3g 1/s (start %s, O-35)\n", key, k0, w0, start)
        elseif startswith(start, "air")
            # B6 (§7.5): the reference's initial state on M0: u = v = p = 0, air without products (Y_O2 of the coflow, the other
            # solved species at Y_trace, N₂ the balance), T = T₀, k = k_cf, ω = ω_cf; the seeds enter only through the coflow inlet
            # "air-k0" (2026-11-23): the same with §7.3's initial k₀, ω₀ in every cell, as "coflow-k0" (k_cf and ω_cf stand in for
            # the reference's default initial k and ω, which are not in our inputs)
            u = zeros(jp.ly.N); iO2 = SyngasJet.species_index(:O2)
            ka = start == "air-k0" ? 1.5 * (Pc.stage1_init_I * Pc.U_jet)^2 : jp.kamb
            wa = start == "air-k0" ? sqrt(ka) / (jp.ko.beta0s^(1 / 4) * Pc.stage1_init_l * Pc.D / 2) : jp.wamb
            for q in 1:jp.nc
                u[SyngasJet.lk_idx(jp.ly, q)] = log(ka); u[SyngasJet.lw_idx(jp.ly, q)] = log(wa)
                for s_ in 1:NSOLVED
                    u[lY_idx(jp.ly, q, s_)] = log(s_ == iO2 ? jp.Yamb[iO2] : Pc.Y_trace)
                end
                u[SyngasJet.T_idx(jp.ly, q)] = jp.T0
            end
            cfl0 = Pc.cfl0; first_step = true
            @printf("case %s: the reference's initial state (B6): fluid at rest, air without products, T₀, k %.3g m²/s², ω %.3g 1/s (start %s)\n", key, ka, wa, start)
        elseif startswith(start, "stage3:")
            # §7.3 Stage 4: the converged Stage-3 state of the same mesh, T from the adiabatic mixing enthalpy; CFL₀ = cfl0_stage4
            src = start[8:end]; cdir3 = joinpath(ROOT, "output_stage3", src)
            man3 = TOML.parsefile(joinpath(cdir3, "MANIFEST.toml"))
            jp3 = JetProblem(Pc, mid, resolve_switches(3, Dict{String,Any}(k => v for (k, v) in man3["switches"] if v != "not_applicable")))
            u3, _ = load_state(joinpath(cdir3, "steady.bin"))
            u = jet_initial_energy(jp, jp3, u3); cfl0 = Pc.cfl0_stage4; first_step = true
            Ti = [u[SyngasJet.T_idx(jp.ly, q)] for q in 1:jp.nc]
            @printf("case %s: initial state from the Stage-3 state %s with T from the adiabatic mixing enthalpy (§7.3): T %.1f–%.1f K\n",
                    key, src, minimum(Ti), maximum(Ti))
        elseif startswith(start, "stage2:")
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
        reuse || write_manifest(cdir; stage = 4, run = run, P = Pc, sw = sw, meshes = Dict(mid => jp.m.sha256),
                                solver = Dict{String,Any}("linear" => String(SyngasJet.LINEAR_SOLVER[]), "jacobian" => "colored sparse ForwardDiff, chunk $(jp.jac.nd)",
                                                          "colours" => jp.jac.ncolors, "julia_threads" => Threads.nthreads()),
                                extra = Dict{String,Any}("case" => cname, "start" => start, "layout_N" => jp.ly.N))
        @printf("case %s: %d cells, %d unknowns; start %s (CFL0 %g); CONVECTION %s, SPECIES_VAR %s, n %g, RATE_REG %s, TAU_T %s, SEEDS %s; LOCAL_DTAU %s, DTAU_SOURCE %s\n",
                key, jp.nc, jp.ly.N, start, cfl0, sw.CONVECTION, sw.SPECIES_VAR, Pc.smoothmin_n, sw.RATE_REG, sw.TAU_T, sw.COFLOW_SEEDS,
                sw.LOCAL_DTAU, sw.DTAU_SOURCE)
        isempty(why) || println("  cached steady state: ", reuse ? (soft ? "reused by verification ($why)" : "reused (converged at commit $why)") : "not reused ($why)")
        flush(stdout)
        t0 = time()
        if reuse
            u, hdr = load_state(joinpath(cdir, "steady.bin")); hist = PTCStep[]; status = :converged; final = nothing
        else
            # a homotopy ladder: θ_r (§12.4's Stage-3 fallback) or θ_lim (§7.4 step 3's blend after a failed second-order jump)
            lpar = haskey(c, "theta_h_ladder") ? :theta_h : haskey(c, "theta_lim_ladder") ? :theta_lim : :theta_r
            ladder = Float64.(get(c, lpar === :theta_h ? "theta_h_ladder" : lpar === :theta_lim ? "theta_lim_ladder" : "theta_r_ladder", Float64[]))
            if isempty(ladder)
                u, hist, status, final = ptc_solve!(jp, u, Pc; outdir = cdir, label = "s4 $(mid) $(cname)", cfl0 = cfl0, first_step_of_stage = first_step)
            else
                # the ladder (§9.10, N15): each rung a march from the previous state, every rung cached
                hist = PTCStep[]; status = :converged; final = nothing
                pn = String(lpar)
                for (kr, thv) in enumerate(ladder)
                    setproperty!(jp, lpar, thv)
                    println("  $(pn) = $thv")
                    u, h2, status, final = ptc_solve!(jp, u, Pc; outdir = joinpath(cdir, "$(pn)_$(thv)"), label = "s4 $(mid) $(cname) $(pn)=$(thv)",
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
                    save_state!(cdir, "$(pn)_$(thv).bin", u; stage = 4, mesh_id = jp.mesh_id, cfl = Inf)
                end
                setproperty!(jp, lpar, 1.0)
                status === :converged && ladder[end] == 1.0 && save_state!(cdir, "steady.bin", u; stage = 4, mesh_id = jp.mesh_id, cfl = Inf)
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
                    save_state!(cdir, "steady.bin", u; stage = 4, mesh_id = jp.mesh_id, cfl = Inf); status = :converged
                    final = (iterations = fin5.iterations, err_est = fin5.err_est)
                    @printf("  steady solve after stagnation: converged in %d it, err %.1e\n", fin5.iterations, fin5.err_est)
                else
                    save_state!(joinpath(cdir, "failed"), "steady_after_stagnation.bin", u; stage = 4, mesh_id = jp.mesh_id)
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
                    u, h2, status, final = ptc_solve!(jp, u, Pc; outdir = joinpath(cdir, "theta_lim_$(thv)"), label = "s4 $(mid) $(cname) θ_lim=$(thv)",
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
                    save_state!(cdir, "theta_lim_$(thv).bin", u; stage = 4, mesh_id = jp.mesh_id, cfl = Inf)
                end
                jp.theta_lim = 1.0
                status === :converged && save_state!(cdir, "steady.bin", u; stage = 4, mesh_id = jp.mesh_id, cfl = Inf)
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
                u = ug; save_state!(cdir, "steady.bin", u; stage = 4, mesh_id = jp.mesh_id, cfl = Inf)
            else
                save_state!(joinpath(cdir, "failed"), "polish_guide_weights.bin", ug; stage = 4, mesh_id = jp.mesh_id)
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
            tolb = gates["G4_2"]["mass_element_rel"]
            if any(v[1] > get(relres_tol, g, Inf) for (g, v) in grp) || bal.mass > tolb || any(>(tolb), bal.elements)
                cp(joinpath(cdir, "steady.bin"), joinpath(cdir, "steady_prepolish.bin"); force = true)
                plu = AffineLU(); S = kernel_services(jp, plu)
                pol = newton_affine!(u, (F, x) -> residual!(jp, F, x), S; rtol = Pc.polish_rtol, max_iter = Int(Pc.polish_iter),
                                     alpha_init = 1.0, afrac = Pc.afrac, alpha_min = Pc.alpha_min, final_correction = true,
                                     guard = (du, x) -> step_guard(jp, du, x), retract! = SyngasJet.step_retraction(jp),
                                     rescale! = SyngasJet.correction_rescale(jp))
                save_state!(cdir, "steady.bin", u; stage = 4, mesh_id = jp.mesh_id, cfl = Inf); polished = true
                @printf("  polish (§11.7): %s in %d it\n", pol.reason, pol.iterations)
                grp = group_residuals(jp, u); bal = balances2d(jp, u)
            end
        end
        cf = cell_fields(jp, u)
        ko, lw = key_outputs(jp, u, cf; gates = gates)
        ro = reacting_outputs(jp, u, cf)
        for k in ("YCO2_20D", "YCO2_50D", "YH2O_20D", "YH2O_50D", "L_f", "z_b", "Q_f", "Q_T")
            ko[k] = getproperty(ro, Symbol(k))
        end
        to = temperature_outputs(jp, cf)
        for k in ("T_max", "r_Tmax", "z_Tmax", "Tc_20D", "Tc_40D", "Tc_60D", "Tc_peak", "z_Tc_peak")
            ko[k] = getproperty(to, Symbol(k))
        end
        eb = energy_balance(jp, u)
        nacc = count(h -> h.accepted, hist); nrej = count(h -> !h.accepted, hist); nit = sum((h.iterations for h in hist); init = 0)
        @printf("  %s: %d pseudo-steps (%d rejected), %d Newton iterations in the march; %.1f s\n", status, nacc, nrej, nit, wall)
        @printf("  key outputs: Y_CO2,c 20D %.5f, 50D %.5f; Y_H2O,c 20D %.5f, 50D %.5f; L_f %.3f D; z_b %.3f D; u_c 20D %.3f, 50D %.3f m/s; Z_c 20D %.4f, 50D %.4f; L_rec %.3f mm, bubble %.3f mm, u_min,lip %.3f m/s\n",
                ko["YCO2_20D"], ko["YCO2_50D"], ko["YH2O_20D"], ko["YH2O_50D"], ko["L_f"] / D, ko["z_b"] / D, ko["u_axis_20D"],
                ko["u_axis_50D"], ko["Z_axis_20D"], ko["Z_axis_50D"], 1e3 * ko["L_rec"], 1e3 * ko["h_rec"], ko["u_min_lip"])
        @printf("  balances: mass %.2e, elements C %.2e H %.2e O %.2e N %.2e; energy %.2e (in %.1f W, out %.1f W, Q_vd %.2f W); fuel out %.3e kg/s; Q_f %.1f W (boundary identity %.1f W), Q_T %.1f W; smallest rate %.2e\n",
                bal.mass, bal.elements..., eb.rel, eb.inflow, eb.outflow, eb.Qvd, ro.fuel_out, ro.Q_f, ro.Q_f_bnd, ro.Q_T, ro.rate_min)
        @printf("  temperature: T_max %.1f K at r %.3f mm, z_exp %.2f D; T_min %.3f K; centreline T 20D %.1f, 40D %.1f, 60D %.1f K, peak %.1f K at %.1f D\n",
                to.T_max, 1e3 * to.r_Tmax, to.z_Tmax / D, to.T_min, to.Tc_20D, to.Tc_40D, to.Tc_60D, to.Tc_peak, to.z_Tc_peak / D)
        flush(stdout)
        # exports
        names = ["u", "v", "p", "k", "omega", "muT_over_mu", "Z", "rho", "T", ["Y_$(s)" for s in SPECIES]..., "r1", "r2"]
        cols = Dict("u" => cf.u, "v" => cf.v, "p" => cf.p, "k" => cf.k, "omega" => cf.w, "muT_over_mu" => cf.muTmu, "Z" => cf.Z,
                    "rho" => cf.rho, "T" => cf.T, "r1" => ro.rates[1, :], "r2" => ro.rates[2, :])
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
            write_csv(ex("fields_$(mid)_$(cname).csv"), ["r_m", "z_m", "u", "v", "k", "omega", "Z", "Y_CO2", "Y_H2O", "Y_O2", "r1", "r2", "T", "rho"],
                      [[jp.rc[jp.ly.cell_i[q]], jp.zc[jp.ly.cell_j[q]], cf.u[q], cf.v[q], cf.k[q], cf.w[q], cf.Z[q], cf.Y[3, q], cf.Y[5, q],
                        cf.Y[2, q], ro.rates[1, q], ro.rates[2, q], cf.T[q], cf.rho[q]] for q in 1:jp.nc])
            lr = Vector{Vector{Any}}()
            for q in 1:jp.nc
                i, j = jp.ly.cell_i[q], jp.ly.cell_j[q]
                (abs(jp.rc[i] - (jp.m.R + jp.m.tw / 2)) <= 2D && jp.m.Lp - D <= jp.zc[j] <= jp.m.Lp + 4D) || continue
                push!(lr, Any[jp.rc[i], jp.zc[j], cf.u[q], cf.v[q], cf.k[q], cf.w[q], cf.Z[q], cf.Y[3, q], ro.rates[1, q] + ro.rates[2, q], cf.T[q]])
            end
            write_csv(ex("lipzoom_$(mid)_$(cname).csv"), ["r_m", "z_m", "u", "v", "k", "omega", "Z", "Y_CO2", "rate", "T"], lr)
        end
        write_csv(ex("history_$(mid)_$(cname).csv"), ["n", "cfl", "mu", "iterations", "err_est", "worst_rel", "worst_row", "accepted", "reason"],
                  [[h.n, h.cfl, h.mu, h.iterations, h.err_est, h.worst_rel, h.worst_row > 0 ? decode_str(jp, h.worst_row) : "", h.accepted, h.reason]
                   for h in hist])
        results[key] = (jp = jp, u = u, cf = cf, ko = ko, lw = lw, ro = ro, bal = bal, status = status, hist = hist, wall = wall,
                        sw = sw, P = Pc, grp = grp, polished = polished, to = to, eb = eb)
        push!(case_rows, Any[mid, cname, status, nacc, nrej, nit, wall, polished, jp.ly.N, [ko[k] for k in keyset]...,
                             bal.mass, bal.elements..., eb.rel, ro.fuel_out, ro.Q_f_bnd, ro.rate_min, minimum(cf.Y[NSPECIES, :]), to.T_min,
                             bal.backflow_rel])
        write_csv(ex("cases.csv"), vcat(["mesh", "case", "status", "pseudo_steps", "rejected", "newton_its", "wall_s", "polished", "N"], keyset,
                                        ["mass_rel", "C_rel", "H_rel", "O_rel", "N_rel", "energy_rel", "fuel_out_kgs", "Q_f_bnd_W", "rate_min",
                                         "YN2_min", "T_min", "backflow_rel"]), case_rows)
    end

    # ----------------------------------------------------------------------------------------------------- per-case gates
    for k in sort(collect(keys(results)))
        r = results[k]
        if r.status !== :converged
            addgate!("G4.2", "$k converged", string(r.status), "converged", "FAIL"); continue
        end
        g2 = gates["G4_2"]["mass_element_rel"]
        okr = all(v[1] <= get(relres_tol, g, Inf) for (g, v) in r.grp)
        wg = argmax(g -> r.grp[g][1] / get(relres_tol, g, Inf), collect(keys(r.grp)))
        addgate!("G4.2", "$k converged; relative residual per row group against REL_RES_TOL (measured on $(relres_src[]))$(r.polished ? "; polished" : "")",
                 @sprintf("worst group %s: %.1e (tolerance %.1e)", wg, r.grp[wg][1], get(relres_tol, wg, NaN)), "<= REL_RES_TOL", passfail(okr))
        okb = r.bal.mass <= g2 && all(<=(g2), r.bal.elements)
        addgate!("G4.2", "$k balances: mass; elements C, H, O, N", @sprintf("%.1e; %.1e %.1e %.1e %.1e", r.bal.mass, r.bal.elements...),
                 "<= $g2", passfail(okb))
        ge = gates["G4_2"]["enthalpy_rel"]
        addgate!("G4.2", "$k total enthalpy: inlets − outlet + Σ V Q_vd, relative to the boundary fluxes",
                 @sprintf("%.1e (in %.2f W, out %.2f W, Q_vd %.3f W)", r.eb.rel, r.eb.inflow, r.eb.outflow, r.eb.Qvd), "<= $ge", passfail(r.eb.rel <= ge))
        gb1 = gates["B1"]; R = r.jp.m.R; tw = r.jp.m.tw
        rlo, rhi = R + gb1["r_window_tw"][1] * tw, R + gb1["r_window_tw"][2] * tw
        ok1 = r.ro.z_b <= gb1["z_b_max_D"] * D && rlo <= r.ro.r_YCO2max_025D <= rhi
        addgate!("G4.3/B1", "$k attached: flame base z_b; r of the Y_CO2 maximum on z = L_p + 0.25 D",
                 @sprintf("z_b %.3f D; r %.3f mm (window %.2f–%.2f mm)", r.ro.z_b / D, 1e3 * r.ro.r_YCO2max_025D, 1e3 * rlo, 1e3 * rhi),
                 "z_b <= $(gb1["z_b_max_D"]) D; r in [R − t_w, R + 2 t_w]", passfail(ok1))
        addgate!("G4.3/B2", "$k burning: CO + H₂ leaving through the outlet (convective, × 2π)", @sprintf("%.3e kg/s", r.ro.fuel_out),
                 "<= $(gates["B2"]["total_kg_s"]) kg/s", passfail(r.ro.fuel_out <= gates["B2"]["total_kg_s"]))
        gb3 = gates["B3"]; idr = abs(r.ro.Q_f - r.ro.Q_f_bnd) / abs(r.ro.Q_f_bnd); ratio = r.ro.Q_f / Qfuel
        addgate!("G4.4/B3", "$k Q_f against Σ_i Δ_fh_i (in − out) through every boundary",
                 @sprintf("Q_f %.2f W, boundary %.2f W: %.1e", r.ro.Q_f, r.ro.Q_f_bnd, idr), "<= $(gb3["identity_rel"])", passfail(idr <= gb3["identity_rel"]))
        addgate!("G4.4/B3", "$k Q_f/(ṁ_jet LHV) (ṁ_jet LHV = $(round(Qfuel; digits = 1)) W); Q_T",
                 @sprintf("%.4f (Q_f %.1f W); Q_T %.1f W (%.2f %% below Q_f)", ratio, r.ro.Q_f, r.ro.Q_T, 100 * (1 - r.ro.Q_T / r.ro.Q_f)),
                 "in $(gb3["ratio_range"])", passfail(gb3["ratio_range"][1] <= ratio <= gb3["ratio_range"][2]))
        gb4 = gates["B4"]
        Tadk = r.sw.COFLOW_O2 === :air ? dq["T_ad_Zst_air"].value : Tad          # T_ad(Z_st) of the case's own coflow (Stage 5b)
        ok4 = gb4["T_max_min"] <= r.to.T_max <= Tadk + gb4["T_above_Tad"] && gb4["L_f_D"][1] * D <= r.ro.L_f <= gb4["L_f_D"][2] * D
        addgate!("G4.3/B4", "$k plausibility: T_max in [1900 K, T_ad + 30 K]; L_f (centreline Z = Z_st) in [30, 100] D",
                 @sprintf("T_max %.1f K at r %.2f mm, z_exp %.2f D; L_f %.2f D (T_ad %.1f K)", r.to.T_max, 1e3 * r.to.r_Tmax, r.to.z_Tmax / D,
                          r.ro.L_f / D, Tadk), "B4 of §7.5", passfail(ok4))
        g6 = gates["G4_6"]
        yn2 = minimum(r.cf.Y[NSPECIES, :]); minl = minimum(r.u[lY_idx(r.jp.ly, q, s)] for q in 1:r.jp.nc for s in 1:NSOLVED)
        okT = r.to.T_min >= r.jp.T0 - g6["T_below_T0"] && r.to.T_max <= Tadk + g6["T_above_Tad"]
        A = r.jp.jac(r.u); mcm = min_column_max(A)
        addgate!("G4.6", "$k positivity and range: T in [T₀ − 0.1 K, T_ad + 30 K]; Y_N2 > 0; rates ≥ 0; smallest ln Y; Jacobian columns",
                 @sprintf("T %.3f–%.1f K; Y_N2,min %.4f; smallest rate %.2e; smallest ln Y %.1f; smallest column max %.2e", r.to.T_min, r.to.T_max,
                          yn2, r.ro.rate_min, minl, mcm), "as stated; > $(P0.ell_stop); >= 1e-300",
                 passfail(okT && yn2 > 0 && r.ro.rate_min >= 0 && minl > P0.ell_stop && mcm >= 1e-300))
        addgate!("G4.6", "$k outlet backflow relative to the outflow", @sprintf("%.1e", r.bal.backflow_rel), "<= $(g6["backflow_rel"])",
                 passfail(r.bal.backflow_rel <= g6["backflow_rel"]))
        addgate!("drift", "$k the worst rows of the last accepted pseudo-steps (behind the outer lip corner?)", isempty(r.hist) ? "reused" :
                 join(unique([decode_str(r.jp, h.worst_row) for h in r.hist[max(1, end - 4):end] if h.accepted && h.worst_row > 0]), ", "), "reported", "reported")
        addgate!("lip", "$k our lip window (no reference value: F3-6 corrected; the bubble height is compared in the review)",
                 @sprintf("u_min,lip %.3f m/s, L_rec %.3f mm, bubble height %.3f mm, ω_max,lip %.3g 1/s", r.lw.u_min, 1e3 * r.lw.L_rec,
                          1e3 * r.lw.h_rec, r.lw.omega_max), "reported", "reported")
    end
    # G4.1 at the converged M0 state: identity (d) with energy at a perturbed state; the AD spot check
    if conv("$(CM)/default")
        r = results["$(CM)/default"]
        ed = identity_residuals(r.jp, r.u .* (1 .+ 1e-3 .* randn(MersenneTwister(3), r.jp.ly.N)), :d)
        addgate!("G4.1", "identity (d) with reactions and energy, $CM, a perturbed converged state", @sprintf("%.1e", ed), "<= $(gates["G2_1"]["rel_tol"])",
                 passfail(ed <= gates["G2_1"]["rel_tol"]))
        A = r.jp.jac(r.u)
        cols = rand(MersenneTwister(6), 1:r.jp.ly.N, gates["ad_spot"]["n_columns"])
        w, wc = ad_spot_check((F, x) -> residual!(r.jp, F, x; pseudo = false), A, r.u; h_rel = P0.fd_spot_h, h_log = P0.fd_spot_h,
                              is_log = j -> is_log_unknown(r.jp, j), columns = cols)
        addgate!("§11.10-5", "$CM/default sparse AD against central differences, 50 random columns, the converged state",
                 @sprintf("worst %.1e (column %s)", w, decode_str(r.jp, wc)), "<= $(P0.fd_spot_tol)", w <= P0.fd_spot_tol ? "pass" : "reported (F2-1)")
    end
    # B5 (§7.5): the attached solution reached also from the θ_h homotopy path (M0/thetah); the two agree to the Newton tolerance
    if haskey(results, "$(CM)/thetah")
        if conv("$(CM)/default") && conv("$(CM)/thetah")
            a = results["$(CM)/default"]; b = results["$(CM)/thetah"]
            w = ones(a.jp.ly.N); SyngasJet.build_weights!(w, a.u, SyngasJet.weight_blocks(a.jp), P0.afrac)
            dn = maximum(abs.(b.u .- a.u) ./ w)
            dk = maximum(abs(b.ko[k] / a.ko[k] - 1) for k in ("T_max", "Tc_20D", "Tc_40D", "Tc_60D", "L_f", "Q_f"))
            addgate!("G4.3/B5", "$CM: the θ_h homotopy path (θ_h 0 → 1 from the Stage-3 state at T₀) against the direct path",
                     @sprintf("largest weighted difference of the states %.1e; largest relative change of T_max, T_c(20/40/60 D), L_f, Q_f %.1e", dn, dk),
                     "<= $(P0.rtol_newton) (the Newton tolerance)", passfail(dn <= 10 * P0.rtol_newton))
        else
            addgate!("G4.3/B5", "$CM: the θ_h homotopy path", "$(results["$(CM)/thetah"].status)", "converged", "FAIL")
        end
    end
    # B6 (§7.5, diagnostic, once): the reference's path from air at rest on M0 (M0/air)
    if haskey(results, "$(CM)/air")
        r = results["$(CM)/air"]
        cref = r.sw.CONVECTION === :upwind1 ? "$(CM)/upwind1" : "$(CM)/default"      # the state of the same scheme
        same = r.status === :converged && conv(cref) && begin       # a case recorded from its own run (reuse_only) holds no state
            a = results[cref]; w = ones(a.jp.ly.N); SyngasJet.build_weights!(w, a.u, SyngasJet.weight_blocks(a.jp), P0.afrac)
            maximum(abs.(r.u .- a.u) ./ w) <= 1e-6
        end
        txt = r.status === :converged ? @sprintf("converged in %d pseudo-steps; z_b %.3f D, fuel out %.2e kg/s, T_max %.1f K, L_f %.2f D; %s the branch of %s (state difference ≤ 10⁻⁶ in the kernel's weights)",
                                                 count(h -> h.accepted, r.hist), r.ro.z_b / D, r.ro.fuel_out, r.to.T_max, r.ro.L_f / D,
                                                 same ? "on" : "not on", cref) :
              "$(r.status) after $(count(h -> h.accepted, r.hist)) accepted pseudo-steps"
        addgate!("G4.3/B6", "$CM: the reference's initial state (fluid at rest, air, T₀): does it ignite, and on which branch", txt, "reported", "reported")
    end
    # G4.5 smoothing (n, ε_up, ε_lim, Γ_pen) on M0, against M0/default
    g5 = gates["G4_5"]["key_output_rel_change"]
    smk = ["T_max", "Tc_20D", "Tc_40D", "Tc_60D", "z_Tc_peak", "L_f", "Q_f", "YCO2_20D", "YCO2_50D", "u_axis_20D", "u_axis_50D"]
    for (cn, lab) in (("n64", "n = 32 → 64"), ("eps-up", "ε_up 10⁻³ → 10⁻⁴"), ("eps-lim", "ε_lim 10⁻³ → 10⁻⁴"), ("gpen-1e3", "Γ_pen 10⁴ → 10³ μ"),
                      ("gpen-1e5", "Γ_pen 10⁴ → 10⁵ μ"))
        (conv("$(CM)/default") && conv("$(CM)/$(cn)")) || continue
        a = results["$(CM)/default"].ko; b = results["$(CM)/$(cn)"].ko
        chg = [abs(b[k] / a[k] - 1) for k in smk]
        addgate!("G4.5", "$CM $lab: largest change of the key outputs", @sprintf("%.2e (%s)", maximum(chg), smk[argmax(chg)]), "<= $g5",
                 passfail(maximum(chg) <= g5))
    end
    # G4.5 mesh: two-level Richardson
    gb = gates["budget"]
    if conv("$(CM)/default") && conv("$(FM)/$(FC)")
        for kk in keyset
            y1 = results["$(CM)/default"].ko[kk]; y2 = results["$(FM)/$(FC)"].ko[kk]
            r1 = richardson2(y1, y2, gb["richardson_r_min"], gb["richardson_p_budget"])
            addgate!("G4.5", "two-level estimate of $kk", @sprintf("%s %.6g, %s %.6g; y∞ (p=1) %.6g, E_ours %.3g (%.2f %%)", CM, y1, FM, y2,
                     r1.yinf, r1.E, 100 * r1.E / abs(y2)), "reported (≤ 0.25 % pre-paper, O-28)", "reported")
        end
    else                                                   # CLAUDE.md: a gate that cannot be evaluated is "not available"
        addgate!("G4.5", "two-level estimate $(CM) → $(FM) (§15.4)", "$(FM)/$(FC) not converged in this run's states", "reported (≤ 0.25 % pre-paper, O-28)",
                 "not available")
    end
    # G4.8 ablation table (M0, one switch at a time against M0/default)
    abl = ["enthalpy-diffusion-off", "visc-diss-off", "tau-beta0", "fbeta-off", "chiw-shat", "prt-const", "sct-const", "rate-reg-damp",
           "tke-off", "wf-log"]
    abrows = Vector{Vector{Any}}()
    for cn in abl
        haskey(results, "$(CM)/$(cn)") || continue
        r = results["$(CM)/$(cn)"]
        if !conv("$(CM)/$(cn)") || !conv("$(CM)/default")
            addgate!("G4.8", "$CM/$cn", string(r.status), "converged", "FAIL"); continue
        end
        a = results["$(CM)/default"].ko; b = r.ko
        push!(abrows, Any[cn, b["T_max"], b["r_Tmax"], b["z_Tmax"], b["L_f"], b["Q_f"], b["Tc_20D"], b["Tc_40D"], b["Tc_60D"],
                          [b[k] / a[k] - 1 for k in ("T_max", "z_Tmax", "L_f", "Q_f", "Tc_20D", "Tc_40D", "Tc_60D")]...])
        addgate!("G4.8", "$CM/$cn against default: ΔT_max, Δz_Tmax, ΔL_f, ΔQ_f, ΔT_c(20/40/60 D)",
                 @sprintf("%+.1f K, %+.2f D, %+.2f D, %+.1f W, %+.1f/%+.1f/%+.1f K", b["T_max"] - a["T_max"], (b["z_Tmax"] - a["z_Tmax"]) / D,
                          (b["L_f"] - a["L_f"]) / D, b["Q_f"] - a["Q_f"], b["Tc_20D"] - a["Tc_20D"], b["Tc_40D"] - a["Tc_40D"], b["Tc_60D"] - a["Tc_60D"]),
                 "reported", "reported")
    end
    isempty(abrows) || write_csv(ex("ablation.csv"), ["case", "T_max", "r_Tmax", "z_Tmax", "L_f", "Q_f", "Tc_20D", "Tc_40D", "Tc_60D",
                                                      "rel_T_max", "rel_z_Tmax", "rel_L_f", "rel_Q_f", "rel_Tc_20D", "rel_Tc_40D", "rel_Tc_60D"], abrows)
    # -------------------------------------------------------------------- G4.7 verification against the burning re-solves
    # §19.5: |y_ours − y_ref| ≤ E_ours + E_refdisc + E_refiter + E_props + E_smooth (+ E_geom), pointwise on the reference's nodes
    # (centreline T, u and the six mass fractions; the radial lines at 20 D and 50 D), and as one number for the z of the
    # centreline T peak; ours is M0×2 (M0 if M0×2 did not converge, then without E_ours). E_props: PROPS_CP = :comsol_ratio and
    # diff_scale 1.1 on M0; E_smooth: n 32 → 64, ε_up, ε_lim, Γ_pen on M0. The 50 D lines carry the far field's 5 % two-mesh band
    # (accepted at the Stage-3 gate; it is E_ours).
    refdir = joinpath(ROOT, "comsol_reference", "exports")
    best = conv("$(FM)/$(FC)") ? "$(FM)/$(FC)" : (conv("$(CM)/default") ? "$(CM)/default" : "")
    vrows = Vector{Vector{Any}}()
    if !isempty(best) && isdir(refdir)
        g7 = gates["G4_7"]
        rb = results[best]
        rM0 = conv("$(CM)/default") ? results["$(CM)/default"] : nothing
        props_cases = [results["$(CM)/$c"] for c in ("props-comsol", "diff-scale") if conv("$(CM)/$c")]
        smooth_cases = [results["$(CM)/$c"] for c in ("n64", "eps-up", "eps-lim", "gpen-1e5") if conv("$(CM)/$c")]
        has_Eo = best == "$(FM)/$(FC)" && rM0 !== nothing
        has_Eo || addgate!("G4.7", "E_ours (the two-level estimate, §19.5)", "$(FM)/$(FC) not converged: every budget below excludes E_ours (compared: $best)",
                           "E_ours in every budget", "not available")
        fieldof(r, nm) = nm == "w" ? r.cf.u : nm == "T" ? r.cf.T : nm == "Z" ? r.cf.Z : r.cf.Y[findfirst(==(Symbol(nm[2:end])), SPECIES), :]
        function our_line(r, kind, nm, x)
            fld = fieldof(r, nm)
            if kind == :axis
                za, fa = axis_line(r.jp, fld); return interp_lin(za, fa, x)
            end
            rr, fr = radial_line(r.jp, fld, r.jp.m.Lp + kind * D)
            return x <= rr[1] ? fr[1] : interp_lin(rr, fr, x)
        end
        bfu = bilger_beta(rb.jp.ch, rb.jp.Yin[:, 1]); box = bilger_beta(rb.jp.ch, rb.jp.Yamb)
        function ref_line(vname, file)
            names, Dr = read_comsol_export(joinpath(refdir, vname, file))
            ir, iz = comsol_col(names, "r"), comsol_col(names, "z")
            x = file == "axis.txt" ? Dr[:, iz] .- P0.Lpipe : Dr[:, ir]
            o = sortperm(x)
            out = Dict{String,Vector{Float64}}(nm => Dr[o, comsol_col(names, nm)] for nm in ("w", "T", ("w" * String(s) for s in SPECIES)...))
            out["Z"] = [(bilger_beta(rb.jp.ch, [out["w"*String(s)][q] for s in SPECIES]) - box) / (bfu - box) for q in eachindex(o)]
            return x[o], out
        end
        Eoof(yo, ym0) = has_Eo ? abs(yo - ym0) / (gb["richardson_r_min"]^gb["richardson_p_budget"] - 1) : 0.0
        quantities = vcat([("T", g7["E_refdisc_T"]), ("w", g7["E_refdisc_u"])], [("w" * String(s), g7["E_refdisc_Y"]) for s in SPECIES])
        refs = [("simplified_unconverged", g7["E_refiter_rel_stalled_burning"], :gate,
                 "approximate reference: stalled at a turbulence error estimate of 2×10⁻³"),
                ("refine2", g7["E_refiter_rel_converged"], :geom,
                 "original geometry, converged; E_geom = |simplified_unconverged − original| added")]
        for (vname, eit, mode, label) in refs
            isdir(joinpath(refdir, vname)) || continue
            for (kind, file) in ((:axis, "axis.txt"), (20, "radial_20D.txt"), (50, "radial_50D.txt"))
                x, ref = ref_line(vname, file)
                if mode == :geom
                    xs, rs = ref_line("simplified_unconverged", file); xo, ro_ = ref_line("original", file)
                end
                for (nm, Erd) in quantities
                    worst = 0.0; nfail = 0; ninc = 0; npts = 0; maxdiff = 0.0; maxbud = 0.0; nskip = 0
                    for q in eachindex(x)
                        kind == :axis && x[q] < 0 && continue
                        kind != :axis && x[q] > P0.W_domain && continue
                        yref = ref[nm][q]; yo = our_line(rb, kind, nm, x[q])
                        isnan(yo) && continue
                        ym0 = rM0 === nothing ? yo : our_line(rM0, kind, nm, x[q])
                        Eo = Eoof(yo, ym0)
                        Ep = isempty(props_cases) ? 0.0 : sum(abs(our_line(pc, kind, nm, x[q]) - ym0) for pc in props_cases)
                        Es = isempty(smooth_cases) ? 0.0 : sum(abs(our_line(sc, kind, nm, x[q]) - ym0) for sc in smooth_cases)
                        Eg = mode == :geom ? abs(interp_lin(xs, rs[nm], x[q]) - interp_lin(xo, ro_[nm], x[q])) : 0.0
                        isnan(Eg) && (Eg = 0.0)
                        budget = Eo + Erd + eit * abs(yref) + Ep + Es + Eg
                        if isnan(budget)
                            nskip += 1; continue
                        end
                        npts += 1
                        d = abs(yo - yref); maxdiff = max(maxdiff, d); maxbud = max(maxbud, budget)
                        worst = max(worst, d / budget)
                        if d > budget
                            nfail += 1
                            d <= budget + gb["inconclusive_factor"] * eit * abs(yref) && (ninc += 1)
                        end
                    end
                    npts == 0 && continue
                    lab = kind == :axis ? "centreline" : "radial $(kind) D"
                    res = nfail == 0 ? "pass" : (ninc == nfail ? "FAIL (within 3 × E_refiter of a stalled reference: inconclusive)" : "FAIL")
                    mode == :gate || (res = "reported (" * res * ")")
                    push!(vrows, Any[vname, lab, nm, best, npts, maxdiff, maxbud, worst, nfail, ninc, res, has_Eo, length(props_cases),
                                     length(smooth_cases), eit])
                    addgate!("G4.7", "$best vs $vname: $lab $(nm == "w" ? "axial velocity" : nm)",
                             @sprintf("%d points (%d skipped); max |Δ| %.4g; worst |Δ|/budget %.3f; %d over budget (%s; E_refiter = %.0e |y_ref|)",
                                      npts, nskip, maxdiff, worst, nfail, label, eit),
                             "|Δ| <= E_ours + E_refdisc + E_refiter + E_props + E_smooth" * (mode == :geom ? " + E_geom" : ""), res)
                end
            end
            # the z of the centreline T peak (V1, V2), V6 L_f and V2 T_max (reported), V7 is ours only
            x, ref = ref_line(vname, "axis.txt")
            kp = argmax([x[q] > 0 ? ref["T"][q] : -Inf for q in eachindex(x)]); zref = x[kp]
            zo = rb.to.z_Tc_peak; zm0 = rM0 === nothing ? zo : rM0.to.z_Tc_peak
            Ep = isempty(props_cases) ? 0.0 : sum(abs(pc.to.z_Tc_peak - zm0) for pc in props_cases)
            Es = isempty(smooth_cases) ? 0.0 : sum(abs(sc.to.z_Tc_peak - zm0) for sc in smooth_cases)
            budget = Eoof(zo, zm0) + g7["E_refdisc_zpeak_D"] * D + eit * abs(zref) + Ep + Es
            d = abs(zo - zref)
            res = d <= budget ? "pass" : (d <= budget + gb["inconclusive_factor"] * eit * abs(zref) ? "FAIL (within 3 × E_refiter of a stalled reference: inconclusive)" : "FAIL")
            mode == :gate || (res = "reported (" * res * ")")
            addgate!("G4.7", "$best vs $vname: z of the centreline T peak (V1, V2)",
                     @sprintf("ours %.2f D (%.1f K), reference %.2f D (%.1f K); |Δ| %.2f D, budget %.2f D (%s)", zo / D, rb.to.Tc_peak, zref / D, ref["T"][kp],
                              d / D, budget / D, label), "|Δ| <= budget (single number)", res)
            Zref = ref["Z"]; Lref = NaN
            for q in 1:length(x)-1
                if x[q] > 0 && Zref[q] >= rb.ro.Zst && Zref[q+1] < rb.ro.Zst
                    Lref = x[q] + (rb.ro.Zst - Zref[q]) * (x[q+1] - x[q]) / (Zref[q+1] - Zref[q]); break
                end
            end
            names, Dn = read_comsol_export(joinpath(refdir, vname, "field_nodes.txt"))
            iT = comsol_col(names, "T"); km = argmax(Dn[:, iT])
            addgate!("G4.7", "$best vs $vname: T_max and its position (V2); L_f (V6); Q (V7, ours)",
                     @sprintf("T_max ours %.1f K at (r %.2f mm, z %.2f D), reference %.1f K at (r %.2f mm, z %.2f D); L_f ours %.2f D, reference %.2f D; Q_f ours %.1f W, Q_T %.1f W (%s)",
                              rb.to.T_max, 1e3 * rb.to.r_Tmax, rb.to.z_Tmax / D, Dn[km, iT], 1e3 * Dn[km, comsol_col(names, "r")],
                              (Dn[km, comsol_col(names, "z")] - P0.Lpipe) / D, rb.ro.L_f / D, Lref / D, rb.ro.Q_f, rb.ro.Q_T, label), "reported", "reported")
        end
        write_csv(ex("verification.csv"), ["reference", "line", "quantity", "ours", "points", "max_abs_diff", "max_budget",
                                           "worst_ratio_to_budget", "points_over_budget", "inconclusive", "result", "E_ours_in",
                                           "n_props_terms", "n_smoothing_terms", "E_refiter_rel"], vrows)
    end
    # manifest, gates, summary
    write_manifest(outdir; stage = 4, run = run, P = P0, sw = resolve_switches(4, base_sw),
                   meshes = Dict{String,String}(k => results[k].jp.m.sha256 for k in keys(results) if hasproperty(results[k], :jp)),
                   extra = Dict{String,Any}("cases" => sort(collect(keys(results)))))
    write_csv(joinpath(outdir, "gates_stage4.csv"), ["gate", "item", "value", "criterion", "result"], gate_rows)
    nf = count(r -> startswith(string(r[5]), "FAIL"), gate_rows)
    wall = time() - T_START
    write_csv(joinpath(outdir, "summary.csv"), ["key", "value"],
              [["stage", 4], ["cases", length(results)], ["cases_converged", count(r -> r.status === :converged, values(results))],
               ["gate_items", length(gate_rows)], ["gate_items_failed", nf], ["wall_time_s", wall],
               ["julia_threads", Threads.nthreads()], ["host", gethostname()], ["params_sha256", P0.sha256]])
    println("="^110)
    println("GATE TABLE (Stage 4)")
    for r in gate_rows
        @printf("%-15s %-9s %s | %s | %s\n", r[1], r[5], r[2], r[3], r[4])
    end
    println("="^110)
    @printf("Stage 4 done in %.1f s; %d cases, %d gate items, %d FAIL. Outputs: %s\n", wall, length(results), length(gate_rows), nf, outdir)
    return nf
end

nf = main(length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "runs", "stage3_default.toml"))
exit(nf == 0 ? 0 : 1)
