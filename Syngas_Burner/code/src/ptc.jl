# Pseudo-transient continuation (guide §12): implicit-Euler pseudo-time terms in the physical conserved quantities, local
# pseudo-time steps from a CFL number (frozen per pseudo-step, computed from the previous accepted state), switched
# evolution relaxation on the relative steady residual, the march ended by a steady solve (rtol 1e-8), rejection by CFL
# halving with the failing state saved, a stagnation stop, every accepted pseudo-step cached.
#
# A problem type implements (multiple dispatch):
#   residual!(prob, F, u; gross = nothing)     steady residual + pseudo-time terms if prob's PTC is active; gross[i] += |term|
#   jacobian_fn(prob)                          a callable u -> SparseMatrixCSC (the exact Jacobian of residual!)
#   ptc_on!(prob, uold, cfl), ptc_off!(prob)   freeze Δτ from uold at this CFL / switch the pseudo-time terms off
#   step_guard(prob, du, u) -> (s, index)      the uniform step factor of §9.10
#   weight_blocks(prob)                        index blocks of the kernel's weights (§3.6)
#   row_group(prob, k), decode_str(prob, k)    for the relative residual per group and the logs
#   cache_id(prob) -> (stage, mesh_id::UInt64)
abstract type AbstractProblem end

"Relative residual of each row |F_i|/G_i (G_i the sum of the magnitudes of the row's terms; |F_i| where G_i = 0), steady."
function relative_residuals(prob::AbstractProblem, u::Vector{Float64})
    n = length(u); F = zeros(n); G = zeros(n)
    residual!(prob, F, u; gross = G, pseudo = false)
    return [G[i] > 0 ? abs(F[i]) / G[i] : abs(F[i]) for i in 1:n]
end

"Hook (F3-4): the march's progress μ_0/μ_n after every accepted pseudo-step (and 1 at the start); by default nothing."
merit_progress!(prob::AbstractProblem, ratio::Float64) = prob
"Hook: a problem's note appended to the march's log line; by default none."
ptc_note(prob::AbstractProblem) = ""
"Hook (F3-5): grow the CFL by g_easy on easy pseudo-steps; by default SER only (§12.3)."
cfl_easy(prob::AbstractProblem) = false

"Hook (F3-3): a problem may floor the gross terms of some rows in the SER merit only; by default the merit is §12.3's."
merit_gross!(prob::AbstractProblem, G::Vector{Float64}) = G

"SER merit μ = RMS of the relative residuals (guide §12.3; the gross terms through `merit_gross!`); also the worst row and its value."
function merit(prob::AbstractProblem, u::Vector{Float64})
    n = length(u); F = zeros(n); G = zeros(n)
    residual!(prob, F, u; gross = G, pseudo = false)
    merit_gross!(prob, G)
    q = [G[i] > 0 ? abs(F[i]) / G[i] : abs(F[i]) for i in 1:n]
    iw = argmax(q)
    return sqrt(sum(abs2, q) / length(q)), q[iw], iw
end

"Worst relative residual per row group."
function group_residuals(prob::AbstractProblem, u::Vector{Float64})
    q = relative_residuals(prob, u)
    out = Dict{Symbol,Tuple{Float64,Int}}()
    for i in eachindex(q)
        g = row_group(prob, i)
        (!haskey(out, g) || q[i] > out[g][1]) && (out[g] = (q[i], i))
    end
    return out
end

"Hook (O-24): the a priori row order for static pivoting (the :pardiso backend); by default none."
static_pivot_rows(prob::AbstractProblem) = nothing

"Kernel services bound to one live factorisation."
function kernel_services(prob::AbstractProblem, plu::AffineLU)
    plu.rp = static_pivot_rows(prob)
    jf = jacobian_fn(prob)
    return (jac! = jf, factor_solve! = (J, b) -> factor_solve!(plu, J, b), resolve = b -> resolve(plu, b),
            blocks = weight_blocks(prob), reweight! = weight_modifier(prob))
end

"A problem's modification of the kernel's weights after §11.3's (nothing: the weights as built; finding F3-1)."
weight_modifier(prob::AbstractProblem) = nothing

struct PTCStep
    n::Int; cfl::Float64; mu::Float64; iterations::Int; err_est::Float64; theta::Float64; alpha::Float64
    worst_rel::Float64; worst_row::Int; linres::Float64; accepted::Bool; reason::Symbol
end

"The update map of the Newton kernel (nothing: u + α du); a problem may provide its own (finding F2-4)."
step_retraction(prob::AbstractProblem) = nothing
"The companion of step_retraction: a simplified correction expressed at the trial point (nothing: unchanged)."
correction_rescale(prob::AbstractProblem) = nothing

"""
Per-cell pseudo-time factors (finding F2-6) from a Newton correction du at u°: f_c = min(1, limit/|Δ|) over the cell's guarded
unknowns, or nothing for a problem without them (then a rejection only halves the CFL).
"""
local_dtau_factor(prob::AbstractProblem, du, u) = nothing
has_local_dtau(prob::AbstractProblem) = false
"Whether a rejection also takes the factors from the correction at the rejected iterate (F2-6 as adjusted at Stage 4); by default yes."
local_dtau_iterate(prob::AbstractProblem) = true

"""
The pseudo-step of the march (PTC_STEP, O-35): `:converged`, the guide's (implicit Euler solved by the kernel under the uniform
step guard, rejected if it does not converge), or `:linear_clip`: one linearised step from the step's start state, the
correction of every unknown clipped to its own guard limit (`clip_correction!`), accepted whenever the residual can be evaluated
at the new state. The steady solve that ends the march is the kernel's in both.
"""
ptc_step_mode(prob::AbstractProblem) = :converged
"Clip a correction du at u component by component to the problem's guard limits, in place; returns (number clipped, smallest kept fraction, its index)."
clip_correction!(prob::AbstractProblem, du, u) = (0, 1.0, 0)

"""
The groups of `PTC_STEP = :segregated` (O-35): a vector of (name, idx, damping, iterations), the unknowns of each group (its
rows are the rows of the same indices), the fixed damping of its corrections and the number of its iterations per sweep;
nothing for a problem without them.
"""
sweep_groups(prob::AbstractProblem) = nothing
"""
Row operations of the sweeps (`PTC_STEP = :segregated`): (E, D, d_τ) with the swept residual F′ = E F, its Jacobian
J′ = E J − Diagonal(D) and the least diagonal d_τ the sweep keeps where it is positive, or nothing (the rows as they are). For a problem whose scalar rows are conservative, E subtracts the
cell value times the cell's continuity row (the non-conservative form), so that the mass imbalance left between the groups of
a sweep is not a source of the scalars. At a converged state the continuity rows vanish and F′ = F.
"""
sweep_rowops(prob::AbstractProblem, u, F) = nothing
"The merit below which the segregated march hands over to the coupled march (`PTC_STEP = :segregated`)."
const SEG_HANDOVER = Ref(1.0e-2)
"CFL growth per accepted sweep of the segregated march while the merit falls (a fixed factor, not the SER's) and its factor after a sweep whose merit rose."
const SEG_CFL_GROWTH = Ref(1.3)
const SEG_CFL_CUT = Ref(0.7)
"The largest CFL of the segregated march (run s4_all_restsegM0_20261121-1259: the sweeps contracted to CFL ≈ 40 and the turbulence group left the solution's scales between CFL 170 and 680)."
const SEG_CFL_MAX = Ref(50.0)
"The least CFL of the segregated march (run s4_all_restsegM0_20261123-1458: once the merit stopped falling at 0.026 the × 0.7 rule took the CFL to 1e-7 in 60 sweeps, the state all but frozen)."
const SEG_CFL_MIN = Ref(1.0)
"A rise of the merit the segregated march tolerates without cutting the CFL (relative)."
const SEG_RISE_TOL = Ref(0.02)
"The Jacobian of a sweep's blocks: `:group` (evaluated at the current state before every group) or `:sweep` (once, at the sweep's start state; the residuals are current in both)."
const SEG_JAC = Ref(:group)
"The direct solver of the sweeps' blocks: `:umfpack` or `:pardiso` (on M0 at 16 threads the four factorisations take 1.15 s and 0.17 s; scripts/diag/sweep_profile.jl)."
const SEG_LINEAR = Ref(:umfpack)
"The CFL at which the coupled march starts at the hand-over."
const SEG_HANDOVER_CFL = Ref(1.0)
"Every this many sweeps, the probe of the hand-over (0: never): the coupled correction at the current state with the pseudo-time terms at `SEG_HANDOVER_CFL`, measured against the step limits by `local_dtau_factor`."
const SEG_PROBE = Ref(0)
"The hand-over by the probe: the largest fraction of cells whose coupled correction exceeds the step limits (negative: the merit threshold only)."
const SEG_PROBE_FRAC = Ref(-1.0)
"The largest fraction of the unknowns the last sweep may have limited at a hand-over (1: no condition). The merit does not see a few hundred cells running away (M0×2 from rest, run s4_all_restoneM0x2x2js200_20261123-2215), and sweeps that limit thousands of unknowns hand over a state the coupled march cannot use (run s4_all_restseqM0x2t_20261123-2337)."
const SEG_HANDOVER_CLIP = Ref(1.0)
"The largest fraction of the unknowns a sweep may have limited for the CFL to grow after it (1: no condition; for sweeps that smooth a state near the solution, a prolonged one: from rest the sweeps limit thousands of unknowns for their first 60 sweeps and must grow the CFL all the same). Run s4_all_restseqM0x2t_20261123-2359: sweeps accepted at CFL 10–18 on the prolonged state limited 1,700 to 13,000 unknowns each and did not settle."
const SEG_GROWTH_CLIP = Ref(1.0)
"The fewest sweeps before the first hand-over (a start whose merit is already below `SEG_HANDOVER`, a prolonged state for one, is swept this many times first)."
const SEG_MIN_SWEEPS = Ref(0)
"Returns to the sweeps allowed when the coupled march fails after a hand-over, and the sweeps taken before the next hand-over."
const SEG_RETURNS = Ref(2)
const SEG_RETURN_SWEEPS = Ref(20)
"Rejections (per-cell Δτ reductions and CFL halvings) since the hand-over after which the coupled march returns to the sweeps, from its last accepted state (the hand-over scan of 2026-11-23: the marches that converged had 1 to 3, those from sweeps 70 and 100 had 13 and more by CFL 1e4)."
const SEG_RETURN_REJECTS = Ref(6)
"The least diagonal of a scalar row in a group's block: `:dtau` (default), the row's pseudo-time part; `:transport`, that plus the row's transport part (`sweep_transport_diag`)."
const SEG_DIAG = Ref(:dtau)
"A group's iterations after its first reuse the first's factors: `:plain` (default), the correction as solved; `:scaled`, taken to the current state's variables first (`sweep_chord_scale!`)."
const SEG_CHORD = Ref(:plain)
"A group's block is solved as it is (`:none`, default) or with its columns in the problem's transported variables (`:columns`, `sweep_column_scale`)."
const SEG_SCALE = Ref(:none)
"`:dtau`: after a group's first solve, the cells whose correction leaves the transported variables' range get a pseudo-time step ten times smaller in the block, which is solved again, up to three times (`sweep_bound_cells!`); `:none` (default): the solution as it is."
const SEG_BOUNDS = Ref(:none)

"""
The settings of the segregated march from a run file's `[ptc]` table (keys `seg_handover`, `seg_cfl_growth`, `seg_cfl_cut`,
`seg_cfl_max`, `seg_cfl_min`, `seg_min_sweeps`, `seg_rise_tol`, `seg_jac`, `seg_linear`, `seg_diag`, `seg_chord`, `seg_scale`, `seg_bounds`, `seg_handover_cfl`, `seg_handover_clip`, `seg_growth_clip`, `seg_probe`, `seg_probe_frac`, `seg_returns`,
`seg_return_sweeps`, `seg_return_rejects`); the run file is kept in the manifest. Unknown `seg_` keys are refused.
"""
function seg_settings!(t::AbstractDict)
    refs = Dict("seg_handover" => SEG_HANDOVER, "seg_cfl_growth" => SEG_CFL_GROWTH, "seg_cfl_cut" => SEG_CFL_CUT,
                "seg_cfl_max" => SEG_CFL_MAX, "seg_cfl_min" => SEG_CFL_MIN, "seg_rise_tol" => SEG_RISE_TOL,
                "seg_handover_cfl" => SEG_HANDOVER_CFL, "seg_probe_frac" => SEG_PROBE_FRAC,
                "seg_handover_clip" => SEG_HANDOVER_CLIP, "seg_growth_clip" => SEG_GROWTH_CLIP)
    ints = Dict("seg_min_sweeps" => SEG_MIN_SWEEPS, "seg_probe" => SEG_PROBE, "seg_returns" => SEG_RETURNS, "seg_return_sweeps" => SEG_RETURN_SWEEPS,
                "seg_return_rejects" => SEG_RETURN_REJECTS)
    for (k, v) in t
        startswith(k, "seg_") || continue
        if haskey(refs, k)
            refs[k][] = Float64(v)
        elseif haskey(ints, k)
            ints[k][] = Int(v)
        elseif k == "seg_jac"
            Symbol(v) in (:group, :sweep) || error("[ptc] seg_jac must be \"group\" or \"sweep\"")
            SEG_JAC[] = Symbol(v)
        elseif k == "seg_linear"
            Symbol(v) in (:umfpack, :pardiso) || error("[ptc] seg_linear must be \"umfpack\" or \"pardiso\"")
            SEG_LINEAR[] = Symbol(v)
        elseif k == "seg_diag"
            Symbol(v) in (:dtau, :transport) || error("[ptc] seg_diag must be \"dtau\" or \"transport\"")
            SEG_DIAG[] = Symbol(v)
        elseif k == "seg_chord"
            Symbol(v) in (:plain, :scaled) || error("[ptc] seg_chord must be \"plain\" or \"scaled\"")
            SEG_CHORD[] = Symbol(v)
        elseif k == "seg_scale"
            Symbol(v) in (:none, :columns) || error("[ptc] seg_scale must be \"none\" or \"columns\"")
            SEG_SCALE[] = Symbol(v)
        elseif k == "seg_bounds"
            Symbol(v) in (:none, :dtau) || error("[ptc] seg_bounds must be \"none\" or \"dtau\"")
            SEG_BOUNDS[] = Symbol(v)
        else
            error("[ptc]: unknown key '$k'")
        end
    end
    return nothing
end
"The start (true) and the end (false) of the sweeps of `PTC_STEP = :segregated`, for a problem whose pseudo-time step differs between the sweeps and the coupled march. Nothing by default."
sweep_phase!(prob::AbstractProblem, on::Bool) = nothing
"The settings of the segregated march back at their defaults (a driver calls it before each case's own settings)."
function seg_reset!()
    SEG_HANDOVER[] = 1.0e-2; SEG_CFL_GROWTH[] = 1.3; SEG_CFL_CUT[] = 0.7; SEG_CFL_MAX[] = 50.0; SEG_CFL_MIN[] = 1.0
    SEG_RISE_TOL[] = 0.02; SEG_JAC[] = :group; SEG_LINEAR[] = :umfpack; SEG_HANDOVER_CFL[] = 1.0; SEG_PROBE[] = 0
    SEG_PROBE_FRAC[] = -1.0; SEG_HANDOVER_CLIP[] = 1.0; SEG_GROWTH_CLIP[] = 1.0; SEG_MIN_SWEEPS[] = 0; SEG_RETURNS[] = 2; SEG_RETURN_SWEEPS[] = 20; SEG_RETURN_REJECTS[] = 6
    SEG_DIAG[] = :dtau; SEG_CHORD[] = :plain; SEG_SCALE[] = :none; SEG_BOUNDS[] = :none
    return nothing
end
"""
`SEG_DIAG[] = :transport`: for each row of a group's block `Jg` (rows and columns `g.idx`, state `u`), the transport part of its
diagonal: what the row's couplings to the same unknown in other cells put on it. `nothing` (default): the least diagonal is the
pseudo-time part alone.
"""
sweep_transport_diag(prob::AbstractProblem, Jg, g, u) = nothing
"""
`SEG_CHORD[] = :scaled`: a correction `dg` of the group `g` solved with factors taken at the state `uj`, made a correction at the
current state `u`, in place (a problem whose unknowns are functions of the transported quantities; nothing by default).
"""
sweep_chord_scale!(prob::AbstractProblem, dg, g, uj, u) = dg
"""
`SEG_SCALE[] = :columns`: for the group `g` at the state `u`, the derivative of each unknown's transported variable by the unknown
(φ for ln φ, 1 for φ itself), or `nothing` for a group solved as it is (default). The block's columns are divided by it and the
solution is the correction of the transported variables; the sweep divides it back.
"""
sweep_column_scale(prob::AbstractProblem, g, u) = nothing
"""
`SEG_BOUNDS[] = :dtau`: given a solution `d` of the group `g` (a correction of the unknowns at the state `u`), adds `add` times
the pseudo-time part `dtau` of the diagonal (over the column scale `sc`, if any) to the rows of each cell whose corrected
transported variables leave their range, in the block `Jg`, in place; returns the number of such cells (0 by default: the
block is not solved again).
"""
sweep_bound_cells!(prob::AbstractProblem, Jg, g, d, u, dtau, sc, add) = 0
"A projection of the state after a group's update in the sweeps (`PTC_STEP = :segregated`), in place; returns the number of unknowns it moved. None by default."
sweep_project!(prob::AbstractProblem, u, group::Symbol) = 0

"""
One sweep of `PTC_STEP = :segregated` (pseudo-time terms on, frozen at the sweep's start state): for each group in turn, with
every other unknown frozen at its current value, `iterations` damped linearised steps of the group's own block of the coupled
Jacobian (its rows and columns; the Jacobian evaluated at the current state once per group, or once per sweep at its start
state with `SEG_JAC[] = :sweep`; the residual at every iteration),
each limited by `clip_correction!`. u is replaced only if every group's linear system is solved and the residual can be
evaluated after every update.
"""
function segregated_sweep!(u::Vector{Float64}, prob::AbstractProblem, S, retract, groups, glu::Vector{AffineLU})
    fail(r) = (converged = false, iterations = 1, reason = r, guard_index = 0, err_est = NaN, theta = NaN, alpha_final = NaN, nclip = 0)
    N = length(u); F = zeros(N); d = zeros(N); utr = similar(u); v = copy(u)
    nclip = 0; amin = 1.0; iw = 0; its = 0
    Jp = nothing; dtau = nothing                           # the swept Jacobian J′ and its least diagonal
    Fcur = false                                           # F is the residual at v (left by the last update's trial evaluation)
    for (gi, (g, plu)) in enumerate(zip(groups, glu))
        Fcur || residual!(prob, F, v)
        all(isfinite, F) || return fail(:residual)
        ops = sweep_rowops(prob, v, F)
        if gi == 1 || SEG_JAC[] === :group
            J = S.jac!(v)
            Jp = ops === nothing ? J : ops[1] * J - Diagonal(ops[2])
            dtau = ops === nothing ? nothing : ops[3]
        end
        Jg = Jp[g.idx, g.idx]
        if dtau !== nothing                                # no positive feedback of a source on its own unknown (d_τ the least diagonal)
            tp = SEG_DIAG[] === :transport ? sweep_transport_diag(prob, Jg, g, v) : nothing
            for (l, k) in enumerate(g.idx)
                lo = tp === nothing ? dtau[k] : dtau[k] + tp[l]
                dtau[k] > 0 && Jg[l, l] < lo && (Jg[l, l] = lo)
            end
        end
        vj = g.iterations > 1 && SEG_CHORD[] === :scaled ? copy(v) : v          # the state the group's own unknowns were linearised at
        sc = SEG_SCALE[] === :columns ? sweep_column_scale(prob, g, v) : nothing
        sc === nothing || (Jg = Jg * Diagonal(1 ./ sc))
        for it in 1:g.iterations
            if it > 1
                Fcur || residual!(prob, F, v)
                all(isfinite, F) || return fail(:residual)
                ops = sweep_rowops(prob, v, F)
            end
            bg = ops === nothing ? -F[g.idx] : -(ops[1] * F)[g.idx]
            dg, ok = it == 1 ? factor_solve!(plu, Jg, bg) : (resolve(plu, bg), true)
            (ok && all(isfinite, dg)) || return fail(Symbol(:linear_solve_, g.name))
            nb = maximum(abs, bg)
            maximum(abs, Jg * dg .- bg) <= 1e-6 * (nb > 0 ? nb : 1.0) || return fail(Symbol(:linear_residual_, g.name))
            if it == 1 && SEG_BOUNDS[] === :dtau && dtau !== nothing
                for pass in 1:3                             # Δτ/10, /100, /1000 in the cells still out of range
                    sweep_bound_cells!(prob, Jg, g, sc === nothing ? dg : dg ./ sc, v, dtau, sc, 9.0 * 10.0^(pass - 1)) > 0 || break
                    dg, ok = factor_solve!(plu, Jg, bg)
                    (ok && all(isfinite, dg)) || return fail(Symbol(:linear_solve_, g.name))
                    maximum(abs, Jg * dg .- bg) <= 1e-6 * (nb > 0 ? nb : 1.0) || return fail(Symbol(:linear_residual_, g.name))
                end
            end
            if sc !== nothing                              # back to the unknowns: at the current state (:scaled) or at the factors' state
                dg = dg ./ (it > 1 && SEG_CHORD[] === :scaled ? sweep_column_scale(prob, g, v) : sc)
            elseif it > 1 && SEG_CHORD[] === :scaled
                sweep_chord_scale!(prob, dg, g, vj, v)
            end
            fill!(d, 0.0); d[g.idx] .= dg
            nc, am, ic = clip_correction!(prob, d, v)
            nclip += nc; am < amin && (amin = am; iw = ic)
            d .*= g.damping
            retract === nothing ? (utr .= v .+ d) : retract(utr, v, d, 1.0)
            okr = try residual!(prob, F, utr); all(isfinite, F) catch e; e isa DomainError || rethrow(); false end
            okr || return fail(:trial_residual)
            copyto!(v, utr); its += 1
            np = sweep_project!(prob, v, g.name)
            nclip += np; Fcur = np == 0                    # a projection moves v away from the state F was evaluated at
        end
    end
    copyto!(u, v)
    return (converged = true, iterations = its, reason = :segregated, guard_index = iw, err_est = NaN, theta = NaN, alpha_final = amin,
            nclip = nclip)
end

"One pseudo-step of `PTC_STEP = :linear_clip` (pseudo-time terms on, frozen at u): u is replaced only if the step is accepted."
function linear_clip_step!(u::Vector{Float64}, prob::AbstractProblem, S, retract)
    fail(r) = (converged = false, iterations = 1, reason = r, guard_index = 0, err_est = NaN, theta = NaN, alpha_final = NaN, nclip = 0)
    F = zeros(length(u))
    residual!(prob, F, u)                                  # at the step's start state the pseudo-time terms vanish
    all(isfinite, F) || return fail(:residual)
    J = S.jac!(u)
    d, ok = S.factor_solve!(J, -F)
    (ok && all(isfinite, d)) || return fail(:linear_solve)
    # an unchecked step must at least solve its linear system (run s4_all_restlinM0_20261121-1139: a step taken with a linear
    # residual of 0.78 where the relaxed k-growth cap had made the pseudo-time Jacobian singular)
    nF = maximum(abs, F)
    maximum(abs, J * d .+ F) <= 1e-6 * (nF > 0 ? nF : 1.0) || return fail(:linear_residual)
    d = copy(d)
    nclip, amin, iw = clip_correction!(prob, d, u)
    utr = similar(u)
    retract === nothing ? (utr .= u .+ d) : retract(utr, u, d, 1.0)
    okr = try residual!(prob, F, utr); all(isfinite, F) catch e; e isa DomainError || rethrow(); false end
    okr || return fail(:trial_residual)
    copyto!(u, utr)
    return (converged = true, iterations = 1, reason = :linear_clip, guard_index = iw, err_est = NaN, theta = NaN, alpha_final = amin,
            nclip = nclip)
end

"A ramp of the boundary data over the first pseudo-steps (INLET_RAMP, O-35): set it for step n, return θ ∈ (0, 1]; none by default."
inlet_ramp!(prob::AbstractProblem, n::Int) = 1.0

"""
    ptc_solve!(prob, u, P; outdir, label, io, cfl0, first_step_of_stage = true) -> (u, history, status, final)

The march of guide §12 and the final steady solve; every accepted pseudo-step cached in outdir/ptc/, the steady state in
outdir/steady.bin, failures in outdir/failed/. `status` ∈ (:converged, :failed, :stagnation).
"""
function ptc_solve!(prob::AbstractProblem, u::Vector{Float64}, P::Params; kwargs...)
    plu = AffineLU()
    glu = AffineLU[]                                       # the sweeps' block factorisations (PTC_STEP = :segregated)
    try
        return _ptc_solve!(prob, u, P, plu, glu; kwargs...)
    finally
        release!(plu)                                      # the factorisations' memory is outside Julia's GC accounting
        foreach(release!, glu)
        inlet_ramp!(prob, typemax(Int))                    # the boundary data back at θ = 1 whatever the march's outcome
        sweep_phase!(prob, false)
    end
end

function _ptc_solve!(prob::AbstractProblem, u::Vector{Float64}, P::Params, plu::AffineLU, glu::Vector{AffineLU}; outdir::AbstractString,
                     label::AbstractString, io::IO = stdout, cfl0::Float64, first_step_of_stage::Bool = true)
    stage, mid = cache_id(prob)
    S = kernel_services(prob, plu)
    rf = (F, x) -> residual!(prob, F, x)
    guard = (du, x) -> step_guard(prob, du, x)
    retract = step_retraction(prob)
    rescale = correction_rescale(prob)
    hist = PTCStep[]
    save_state!(outdir, "init.bin", u; stage = stage, mesh_id = mid)
    mu_prev, wr, iw = merit(prob, u)
    @printf(io, "%s init: mu %.3e  worst rel.res %.2e (%s)\n", label, mu_prev, wr, decode_str(prob, iw))
    flush(io)
    mus = [mu_prev]
    merit_progress!(prob, 1.0)
    cfl = cfl0; cap = Inf; mu_target = 0.0
    n = 0; halvings = 0; n_steady = 0; nlocal = 0
    final = nothing
    cellfac = nothing                                      # per-cell Δτ factors (F2-6), relaxed after every accepted step
    mode = ptc_step_mode(prob)                             # O-35: :converged (the guide's), :linear_clip, :segregated
    linear = mode !== :converged                           # unchecked pseudo-steps: no per-cell factors, no rejection but a failed solve
    groups = mode === :segregated ? sweep_groups(prob) : nothing
    mode === :segregated && groups === nothing && error("PTC_STEP = :segregated: the problem defines no groups")
    groups === nothing || append!(glu, [AffineLU(SEG_LINEAR[]) for _ in groups])
    # the hand-over of the segregated march: the step it happened at (−1: not yet), the sweeps' CFL then, the rejections of the
    # coupled march since, the returns to the sweeps and the first step a hand-over may follow
    n_ho = -1; cfl_seg = cfl0; ho_rej = 0; returns = 0; n_min_ho = SEG_MIN_SWEEPS[]; ho_trial = false
    mode === :segregated && sweep_phase!(prob, true)
    while true
        th_ramp = inlet_ramp!(prob, n + 1)                 # 1 unless INLET_RAMP is ramping (O-35)
        uold = copy(u)
        ptc_on!(prob, uold, min(cfl, cap); fac = cellfac)
        plu.max_linres = 0.0; plu.max_gmres = 0
        a0 = (n == 0 && first_step_of_stage) ? P.alpha_init_first : P.alpha_init
        info = mode === :segregated ? segregated_sweep!(u, prob, S, retract, groups, glu) :
               linear ? linear_clip_step!(u, prob, S, retract) :
               newton_affine!(u, rf, S; rtol = P.rtol_ptc, max_iter = Int(P.max_iter_ptc), alpha_init = a0, afrac = P.afrac,
                              alpha_min = P.alpha_min, final_correction = false, guard = guard, retract! = retract, rescale! = rescale)
        ok = info.converged && all(isfinite, u)
        if !ok
            save_state!(joinpath(outdir, "failed"), @sprintf("fail_n%05d.bin", n + 1), copy(u); stage = stage, mesh_id = mid,
                        ptc_step = n + 1, cfl = cfl)
            save_state!(joinpath(outdir, "failed"), @sprintf("last_accepted_n%05d.bin", n), uold; stage = stage, mesh_id = mid,
                        ptc_step = n, cfl = cfl)
            ufail = copy(u)
            copyto!(u, uold)
            # F2-6: first reduce Δτ_c in the cells whose Newton correction at u° exceeds the guard limits, at the same CFL
            # (not at the rejection that returns a handed-over march to the sweeps, below)
            if !linear && has_local_dtau(prob) && nlocal < P.max_halvings &&
               !(ho_trial && returns < SEG_RETURNS[] && ho_rej + 1 >= SEG_RETURN_REJECTS[])
                ptc_on!(prob, uold, min(cfl, cap); fac = cellfac)
                F0 = zeros(length(u)); residual!(prob, F0, uold)
                d0, okd = S.factor_solve!(S.jac!(uold), -F0)
                fnew = okd ? local_dtau_factor(prob, d0, uold) : nothing
                # F2-6 adjusted at Stage 4: also the cells whose correction at the rejected iterate exceeds the limits (same
                # pseudo-time terms). On M0×2 the corrections at u° stopped flagging new cells (smallest factor 0.05 → 0.045) while
                # the iterate's correction asked Δ ln k of −5 … −18 in the outer shear layer above the lip (run s4_all_m0x2r_20261102-0105)
                if fnew !== nothing && local_dtau_iterate(prob) && all(isfinite, ufail)
                    F1 = zeros(length(u))
                    ok1 = try residual!(prob, F1, ufail); all(isfinite, F1) catch e; e isa DomainError || rethrow(); false end
                    if ok1
                        d1, ok1 = S.factor_solve!(S.jac!(ufail), -F1)
                        ok1 && (fnew = min.(fnew, local_dtau_factor(prob, d1, ufail)))
                    end
                end
                fnew === nothing || (fnew = max.(fnew, P.cfl_cut_min))           # at most the SER's smallest factor per retry
                if fnew !== nothing && minimum(fnew) < 1
                    # the correction d0 was computed with the current factors, so the new ones multiply them
                    cellfac = cellfac === nothing ? fnew : cellfac .* fnew
                    nlocal += 1
                    ho_trial && (ho_rej += 1)
                    @printf(io, "%s n %4d  REJECTED (%s after %d it): local Δτ reduced in %d cells (smallest factor %.1e), CFL kept %.2e\n",
                            label, n + 1, info.reason, info.iterations, count(<(1), cellfac), minimum(cellfac), cfl)
                    flush(io)
                    push!(hist, PTCStep(n + 1, cfl, NaN, info.iterations, NaN, NaN, NaN, NaN, 0, plu.max_linres, false, info.reason))
                    continue
                end
            end
            if ho_trial && returns < SEG_RETURNS[] && (ho_rej += 1) >= SEG_RETURN_REJECTS[]
                # the coupled march is struggling from the sweeps' state: more sweeps from its last accepted state, then another hand-over
                returns += 1; n_min_ho = n + SEG_RETURN_SWEEPS[]
                @printf(io, "%s n %4d  REJECTED (%s after %d it): %d rejections since the hand-over at n %d; back to the sweeps for %d (return %d of %d)\n",
                        label, n + 1, info.reason, info.iterations, ho_rej, n_ho, SEG_RETURN_SWEEPS[], returns, SEG_RETURNS[])
                flush(io)
                push!(hist, PTCStep(n + 1, cfl, NaN, info.iterations, NaN, NaN, NaN, NaN, 0, plu.max_linres, false, info.reason))
                mode = :segregated; linear = true; ho_trial = false; cfl = cfl_seg; halvings = 0; nlocal = 0; cellfac = nothing
                sweep_phase!(prob, true)
                continue
            end
            halvings += 1
            gtxt = info.guard_index > 0 ? " guard " * decode_str(prob, info.guard_index) : ""
            wj = get(info, :worst_index, 0)
            wj > 0 && (gtxt *= "; largest simplified correction " * decode_str(prob, wj))
            @printf(io, "%s n %4d  REJECTED (%s after %d it%s): CFL %.2e -> %.2e (halving %d)\n", label, n + 1, info.reason,
                    info.iterations, gtxt, cfl, cfl / 2, halvings)
            flush(io)
            push!(hist, PTCStep(n + 1, cfl, NaN, info.iterations, NaN, NaN, NaN, NaN, 0, plu.max_linres, false, info.reason))
            cfl /= 2
            if halvings > P.max_halvings
                @printf(io, "%s: %d failed halvings: stop (failed states saved)\n", label, halvings - 1)
                flush(io)
                ptc_off!(prob)
                return u, hist, :failed, final
            end
            continue
        end
        halvings = 0; nlocal = 0
        n += 1
        ptc_off!(prob)
        cellfac === nothing || (cellfac .= min.(1.0, cellfac .* P.cfl_growth_max); all(==(1.0), cellfac) && (cellfac = nothing))
        mu_n, wr, iw = merit(prob, u)
        save_state!(joinpath(outdir, "ptc"), @sprintf("n%05d.bin", n), u; stage = stage, mesh_id = mid, ptc_step = n,
                    cfl = cfl, mu = mu_n)
        push!(hist, PTCStep(n, min(cfl, cap), mu_n, info.iterations, info.err_est, info.theta, info.alpha_final, wr, iw,
                            plu.max_linres, true, :accepted))
        push!(mus, mu_n)
        @printf(io, "%s n %4d  CFL %.2e  mu %.2e  it %2d  err %.1e  θ %.2f  α %.2f  linres %.1e  rel.res %.1e (%s)%s\n",
                label, n, min(cfl, cap), mu_n, info.iterations, info.err_est, info.theta, info.alpha_final, plu.max_linres,
                wr, decode_str(prob, iw), ptc_note(prob) * linsolve_note(plu) * (th_ramp < 1 ? @sprintf("  inlet ramp %.3f", th_ramp) : "") *
                (linear ? @sprintf("  clipped %d%s", info.nclip, info.guard_index > 0 ? " (most: " * decode_str(prob, info.guard_index) * ")" : "") : ""))
        merit_progress!(prob, mus[1] / mu_n)
        flush(io)
        # stagnation (guide §12.4)
        ns = Int(P.stagnation_steps)
        linear && (ns *= 4)                # the linearised march starts far from the solution and takes many cheap steps
        if length(mus) > ns && mus[end] > mus[end-ns] / 10
            @printf(io, "%s: stagnation (mu %.2e, %d steps ago %.2e): stop and diagnose\n", label, mus[end], ns, mus[end-ns])
            flush(io)
            return u, hist, :stagnation, final
        end
        # SER
        fac = clamp((mu_prev / mu_n)^P.ser_exponent, P.cfl_cut_min, P.cfl_growth_max)
        linear && (fac = info.nclip > 0 ? min(fac, 1.0) : fac)       # no CFL growth while any unknown is clipped
        # F3-5: an easy step (kernel converged at the full step in ≤ n_easy iterations, or with its last contraction estimate
        # θ ≤ θ_easy: nearly linear; the θ rule added at Stage 4, run s4_all_default_20261101-1826) grows the CFL by ≥ g_easy,
        # provided the merit did not rise (added at Stage 4: on M0×2 an easy step with μ rising 0.032 → 0.0375 doubled the CFL
        # to 254, where the march then rejected, run s4_all_m0x2_20261101-2211; SER alone would have cut it to ≈ 108)
        cfl_easy(prob) && info.alpha_final == 1.0 && mu_n <= mu_prev &&
            (info.iterations <= P.cfl_easy_iters || info.theta <= P.cfl_easy_theta) && (fac = max(fac, P.cfl_easy_growth))
        linear && (fac = min(fac, P.cfl_easy_growth))                 # unchecked steps: at most the easy growth per step
        # the segregated march: the CFL grows by a fixed factor per sweep while the merit falls, however slowly, and is cut when
        # it rises (run s4_all_restsegM0_20261121-1241 grew it through rises of up to 10 %: the merit fell 0.54 → 0.16 in 25
        # sweeps to CFL 100, then crept up to 0.28 while the CFL ran to 1e5)
        # (run s4_all_restsegM0_20261123-1458: the cut after every sweep without a fall took the CFL from 50 to 1e-7 once the
        # merit had levelled at 0.026: a rise within SEG_RISE_TOL keeps the CFL, and a cut does not take it below SEG_CFL_MIN)
        if mode === :segregated
            fac = mu_n < mu_prev ? SEG_CFL_GROWTH[] : mu_n > (1 + SEG_RISE_TOL[]) * mu_prev ? SEG_CFL_CUT[] : 1.0
            fac > 1 && info.nclip > SEG_GROWTH_CLIP[] * length(u) && (fac = 1.0)
            cfl = fac < 1 ? max(cfl * fac, min(cfl, SEG_CFL_MIN[])) : min(cfl * fac, max(cfl, SEG_CFL_MAX[]))
        else
            cfl *= fac
        end
        mu_prev = mu_n
        if mode === :segregated
            # the probe of the hand-over: does the coupled correction at this state, with the pseudo-time terms of the coupled
            # march's first step, stay within the step limits (what the uniform guard needs)?
            pfrac = NaN
            if SEG_PROBE[] > 0 && n % SEG_PROBE[] == 0 && has_local_dtau(prob)
                sweep_phase!(prob, false); merit_progress!(prob, 1.0)
                ptc_on!(prob, u, SEG_HANDOVER_CFL[])
                Fp = zeros(length(u)); residual!(prob, Fp, u)
                dp, okp = S.factor_solve!(S.jac!(u), -Fp)
                ptc_off!(prob)
                sweep_phase!(prob, true)
                if okp && all(isfinite, dp)
                    fp = local_dtau_factor(prob, dp, u)
                    pfrac = count(<(1), fp) / length(fp)
                    @printf(io, "%s n %4d  probe: the coupled correction at CFL %.1e exceeds the step limits in %d of %d cells (smallest factor %.1e)\n",
                            label, n, SEG_HANDOVER_CFL[], count(<(1), fp), length(fp), minimum(fp))
                else
                    @printf(io, "%s n %4d  probe: the coupled linear system was not solved\n", label, n)
                end
                flush(io)
            end
            if n >= n_min_ho && info.nclip <= SEG_HANDOVER_CLIP[] * length(u) &&
               (mu_n <= SEG_HANDOVER[] || (SEG_PROBE_FRAC[] >= 0 && pfrac <= SEG_PROBE_FRAC[]))
                @printf(io, "%s: hand-over from the segregated sweeps to the coupled march at n %d, mu %.2e, CFL %.2e -> %.2e\n",
                        label, n, mu_n, cfl, SEG_HANDOVER_CFL[])
                flush(io)
                n_ho = n; cfl_seg = cfl; cfl = SEG_HANDOVER_CFL[]; ho_rej = 0; ho_trial = true
                mode = :converged; linear = false; cellfac = nothing
                mus = [mu_n]                               # the stagnation test of the coupled march starts here
                sweep_phase!(prob, false); merit_progress!(prob, 1.0)   # and its pseudo-time step, as from a start at this state
            end
        end
        isfinite(cap) && mu_n <= mu_target && (cap = Inf)
        if th_ramp == 1.0 && (min(cfl, cap) >= P.cfl_drop || mu_n <= P.mu_drop)     # no steady solve while ramping
            # the steady solve ends the march (no pseudo-time term)
            n_steady += 1
            us = copy(u)
            plu.max_linres = 0.0; plu.max_gmres = 0
            fin = newton_affine!(u, rf, S; rtol = P.rtol_newton, max_iter = Int(P.max_iter_final), alpha_init = 1.0,
                                 afrac = P.afrac, alpha_min = P.alpha_min, final_correction = true, guard = guard,
                                 retract! = retract, rescale! = rescale)
            if fin.converged
                mu_f, wr, iw = merit(prob, u)
                save_state!(outdir, "steady.bin", u; stage = stage, mesh_id = mid, ptc_step = n, cfl = Inf, mu = mu_f)
                @printf(io, "%s steady: converged in %d it, err %.1e, θ %.2f, linres %.1e, mu %.2e, worst rel.res %.2e (%s)\n",
                        label, fin.iterations, fin.err_est, fin.theta, plu.max_linres, mu_f, wr, decode_str(prob, iw))
                flush(io)
                final = (iterations = fin.iterations, err_est = fin.err_est, theta = fin.theta, mu = mu_f, worst_rel = wr,
                         worst_row = iw, linres = plu.max_linres, n_steady_attempts = n_steady)
                return u, hist, :converged, final
            end
            save_state!(joinpath(outdir, "failed"), @sprintf("steady_fail_%d.bin", n_steady), copy(u); stage = stage,
                        mesh_id = mid, ptc_step = n)
            copyto!(u, us)
            cfl = min(cfl, P.cfl_drop) / 10; cap = P.cfl_wait_cap; mu_target = mu_n / 10
            @printf(io, "%s steady solve failed (%s after %d it): back to the march at CFL %.2e, cap %.1e until mu < %.2e\n",
                    label, fin.reason, fin.iterations, cfl, cap, mu_target)
            flush(io)
        end
    end
end
