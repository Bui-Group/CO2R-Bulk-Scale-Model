# Stage 2 (guide 14.4): the Stage-1 cell with one temperature for the whole cell (lumped energy balance).
#   julia --project=. scripts/run_stage2.jl <task> [<task> ...]
# tasks: regression (THERMAL off reproduces Stage 1 bit for bit), main (replay and events), alt (heat-source
# alternatives: no mixing heat, documented E_th sign (A22, R4), no mixing heat in the positive (A23), the negative's
# entropic coefficient (R7)), conv (finer thickness, particle and time resolution with the thermal model), info
# (heat capacity and convective area), all.
# Every run caches its states (output_stage2/<run>/states.bin); summaries go to docs/stage2/.

using LiIon3D, Printf, SparseArrays, LinearAlgebra, ForwardDiff, SHA, Dates
const L3 = LiIon3D

const OUT = joinpath(L3.REPO, "output_stage2")
const DOC = joinpath(L3.REPO, "docs", "stage2")
mkpath(OUT); mkpath(DOC)
include(joinpath(@__DIR__, "stage_common.jl"))

# The Stage-2 gate runs used the printed mixing heat; since the user's decision (A27, 13 October 2026) the default is
# MIXING_HEAT=:none, so the printed form is named here to keep these runs reproducible.
const TH = (THERMAL = true, MIXING_HEAT = :approx)

"N20: with the thermal model off the code reproduces the Stage-1 production run bit for bit (states.bin compared)."
function task_regression()
    run_one("s2_regression_isothermal"; mesh = PROD)
    a = read(joinpath(OUT, "s2_regression_isothermal", "states.bin"))
    ref = joinpath(L3.REPO, "output_stage1", "s1_fv_prod_replay", "states.bin")
    isfile(ref) || error("the Stage-1 cache $ref is missing")
    b = read(ref)
    same = a == b
    nd = same ? 0 : count(a[k] != b[k] for k in 1:min(length(a), length(b)))
    @printf("   regression: %d bytes vs %d bytes, identical: %s (%d bytes differ)\n", length(a), length(b), same, nd)
    open(joinpath(DOC, "regression.csv"), "w") do f
        println(f, "check,stage2_bytes,stage1_bytes,identical,bytes_differing")
        println(f, "THERMAL=false production replay vs Stage 1 s1_fv_prod_replay,$(length(a)),$(length(b)),$(same),$(nd)")
    end
    same || error("N20 regression failed: the isothermal run differs from Stage 1")
end

function task_main()
    rows = []
    push!(rows, run_one("s2_thermal_replay"; mesh = PROD, sw = TH))
    push!(rows, run_one("s2_thermal_events"; mesh = PROD, sw = TH, protocol = :events))
    write_summary("main_runs.csv", rows)
end

function task_alt()
    rows = []
    for (lab, sw) in (("reference", TH), ("mixing_none", (; TH..., MIXING_HEAT = :none)),
                      ("A22_R4_etherm_documented", (; TH..., ETHERM_SIGN = :documented)),
                      ("A23_mix_pos_off", (; TH..., MIX_POS = :off)), ("R7_dudt_neg_sw2003", (; TH..., DUDT_NEG = :sw2003)))
        for protocol in (:replay, :events)
            push!(rows, run_one("s2_alt_$(lab)_$(protocol)"; mesh = PROD, sw, protocol))
        end
    end
    write_summary("alternative_runs.csv", rows)
end

function task_conv()
    rows = [run_one("s2_conv_prod"; mesh = PROD, sw = TH),
            run_one("s2_conv_x32"; mesh = (Nneg = 32, Nsep = 12, Npos = 32, qneg = 1.12, qpos = 1.12, Nr_neg = 40, Nr_pos = 40), sw = TH),
            run_one("s2_conv_r80"; mesh = (; PROD..., Nr_neg = 80, Nr_pos = 80), sw = TH),
            run_one("s2_conv_t5"; mesh = PROD, sw = TH, rtol_t = 1e-5)]
    write_summary("convergence_runs.csv", rows)
end

function task_info()
    cell = build_cell(PT; TH...)
    th = cell.th
    open(joinpath(DOC, "thermal_capacity.csv"), "w") do f
        println(f, "# Lumped heat capacity (rho c_p V per domain role, J/K, air at T_ext) and convection of the Stage-2 cell")
        println(f, "quantity,value,unit")
        for (k, v) in th.parts
            @printf(f, "rhocpV_%s,%.6f,J/K\n", k, v)
        end
        @printf(f, "C_th_total_at_Text,%.6f,J/K\n", L3.heat_capacity(th, th.T_ext))
        @printf(f, "hA,%.6f,W/K\n", th.hA)
        @printf(f, "A_paired,%.6f,m^2\n", cell.A_pos)
        @printf(f, "time_constant_C_over_hA,%.1f,s\n", L3.heat_capacity(th, th.T_ext) / th.hA)
    end
    @printf("   C_th = %.3f J/K, hA = %.5f W/K, C/hA = %.0f s\n", L3.heat_capacity(th, th.T_ext), th.hA,
            L3.heat_capacity(th, th.T_ext) / th.hA)
    # the energy-closure identity and the AD Jacobian with the temperature unknown, on a small mesh
    m = build_mesh(cell; Nneg = 3, Nsep = 2, Npos = 3, qneg = 1.5, qpos = 1.5, Nr_neg = 4, Nr_pos = 4)
    ctx = make_ctx(:fv, cell, m)
    u0 = L3.initial_guess(ctx)
    pert(s) = [u0[j] + 1e-3 * sin(s * j) * max(abs(u0[j]), 1e-2) for j in eachindex(u0)]
    u = pert(0.7)
    ctx.dt = 2.0; ctx.a = (1.5, -2.0, 0.5); ctx.Sn .= L3.storage(ctx, u) .* 0.99; ctx.Snm1 .= L3.storage(ctx, u) .* 0.98
    f! = (F, x) -> L3.residual!(F, x, ctx)
    plan = L3.jac_plan(f!, [pert(1.3), pert(2.1)], length(u))
    worst, _ = L3.check_jacobian(f!, u, plan)
    @printf("   AD Jacobian with T against central differences: %.1e\n", worst)
end

tasks = isempty(ARGS) ? ["main"] : ARGS
"all" in tasks && (tasks = ["info", "regression", "main", "alt", "conv"])
println("== Stage 2: ", now(), "; tasks ", join(tasks, ", "), "; parameters.csv sha256 ", PARAM_SHA[1:12])
for t in tasks
    t == "info" && task_info()
    t == "regression" && task_regression()
    t == "main" && task_main()
    t == "alt" && task_alt()
    t == "conv" && task_conv()
end
println("== done ", now())
