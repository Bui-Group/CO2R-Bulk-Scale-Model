# The affine-covariant, error-oriented damped Newton kernel (guide §11.3; Deuflhard 2011, S12, NLEQ-ERR; S12 NOT yet
# opened). ONE copy for all stages. No residual norm anywhere in the kernel: damping by the monotonicity of the simplified
# correction, termination by the estimated remaining error. The step guard caps the damping factor (α ≤ s); Δu stays the full
# Newton correction (the correction to the template kernel, guide §11.3).

"Weights w_j = |u_j| + afrac · rms(|u| over j's block); a block that is identically zero gets unit weights (guide §11.3)."
function build_weights!(w::Vector{Float64}, u::Vector{Float64}, blocks, afrac::Float64)
    for b in blocks
        isempty(b) && continue
        s = 0.0
        @inbounds for j in b
            s += u[j]^2
        end
        rms = sqrt(s / length(b))
        if rms == 0
            @inbounds for j in b
                w[j] = 1.0
            end
        else
            @inbounds for j in b
                w[j] = abs(u[j]) + afrac * rms
            end
        end
    end
    return w
end

"‖d‖_w = √(Σ (d_j/w_j)²/N)."
function wnorm(d::Vector{Float64}, w::Vector{Float64})
    s = 0.0
    @inbounds for j in eachindex(d)
        s += (d[j] / w[j])^2
    end
    return sqrt(s / length(d))
end

"The trial point u + α du (the default update map; `retract!` replaces it, finding F2-4)."
function trial_point!(utr::Vector{Float64}, u::Vector{Float64}, du::Vector{Float64}, alpha::Float64, retract!)
    if retract! === nothing
        @inbounds for j in eachindex(u)
            utr[j] = u[j] + alpha * du[j]
        end
    else
        retract!(utr, u, du, alpha)
    end
    return utr
end

"""
    newton_affine!(u, rf, S; rtol, max_iter, alpha_init, afrac, alpha_min, final_correction, guard, trial_hook!, retract!)

`rf(F, u)` evaluates the residual; `S` provides `jac!(u)`, `factor_solve!(J, b)`, `resolve(b)` (bound to one live
factorisation) and `blocks`. `guard(du, u) -> (s, index)` caps α. `retract!(utr, u, du, α)`, if given, is the update map
(default u + α du; it must agree with u + α du to first order in α du). Returns a NamedTuple with `converged`, `reason`,
`iterations`, and on convergence `err_est`, `theta`, `alpha_final`, `residual` (max |F|, for the log only).
`rescale!(db, u, utr)`, if given, expresses a simplified correction (computed with the Jacobian at u) at the trial point utr.
"""
function newton_affine!(u::Vector{Float64}, rf, S; rtol = 1e-8, max_iter = 40, alpha_init = 1.0, afrac = 1e-3,
                        alpha_min = 1e-8, final_correction = true, guard = (du, u) -> (1.0, 0), trial_hook! = nothing,
                        retract! = nothing, rescale! = nothing)
    N = length(u); w = ones(N)
    F = zeros(N); Ftr = zeros(N); utr = zeros(N); scr = zeros(N)
    du = zeros(N); dub = zeros(N); dub_prev = zeros(N)
    trial_hook! === nothing || trial_hook!(u)
    rf(F, u); all(isfinite, F) || return (converged = false, reason = :nonfinite_initial_residual, iterations = 0, guard_index = 0)
    alpha = alpha_init; alpha_prev = alpha_init; du_prev_n = NaN; dub_n = NaN
    alphas = Float64[]
    for it in 1:max_iter
        J = S.jac!(u)
        d, ok = S.factor_solve!(J, -F)
        ok || return (converged = false, reason = :linear_solve_failed, iterations = it, guard_index = 0)
        copyto!(du, d)
        s, gidx = guard(du, u)                                            # caps α (§9.10); du stays the full correction
        build_weights!(w, u, S.blocks, afrac)
        rw = get(S, :reweight!, nothing); rw === nothing || rw(w, u)
        du_n = wnorm(du, w)
        du_n == 0.0 && return (converged = true, reason = :exact_step, iterations = it, err_est = 0.0, theta = 0.0,
                               alpha_final = 1.0, residual = maximum(abs, F), guard_index = 0)
        if it > 1 && isfinite(du_prev_n) && isfinite(dub_n)               # a-priori damping
            @inbounds for j in 1:N
                scr[j] = dub_prev[j] - du[j]
            end
            den = wnorm(scr, w) * du_n
            den > 0 && (alpha = min(1.0, du_prev_n * dub_n / den * alpha_prev))
        end
        s < alpha_min && return (converged = false, reason = :guard_stalled, iterations = it, guard_index = gidx)
        alpha = clamp(it == 1 ? min(alpha_init, s) : alpha, alpha_min, min(1.0, s))
        accepted = false
        worst_j = 0                                                       # the largest weighted simplified correction (log)
        while alpha >= alpha_min
            trial_point!(utr, u, du, alpha, retract!)
            trial_hook! === nothing || trial_hook!(utr)
            ok_eval = try rf(Ftr, utr); true catch e; e isa DomainError || rethrow(); false end   # out-of-range T: reject
            if ok_eval && all(isfinite, Ftr)
                db = S.resolve(-Ftr)                                     # back-substitution only
                rescale! === nothing || rescale!(db, u, utr)            # the companion of retract! (F2-4)
                all(isfinite, db) && (worst_j = argmax(abs.(db) ./ w))
                if all(isfinite, db) && wnorm(db, w) <= (1 - alpha / 2) * du_n
                    copyto!(dub, db); accepted = true
                    # a-posteriori estimate and one retry with a larger factor (guide §11.3 step 5)
                    if alpha < min(1.0, s)
                        @inbounds for j in 1:N
                            scr[j] = dub[j] - (1 - alpha) * du[j]
                        end
                        h = 2 * wnorm(scr, w) / (alpha^2 * du_n)
                        apost = min(1.0, s, h > 0 ? 1 / h : 1.0)
                        if apost >= 4alpha
                            ut2 = trial_point!(similar(u), u, du, apost, retract!)
                            trial_hook! === nothing || trial_hook!(ut2)
                            F2 = similar(Ftr)
                            ok2 = try rf(F2, ut2); true catch e; e isa DomainError || rethrow(); false end
                            if ok2 && all(isfinite, F2)
                                db2 = S.resolve(-F2)
                                rescale! === nothing || rescale!(db2, u, ut2)
                                if all(isfinite, db2) && wnorm(db2, w) <= (1 - apost / 2) * du_n
                                    copyto!(utr, ut2); copyto!(Ftr, F2); copyto!(dub, db2); alpha = apost
                                end
                            end
                        end
                    end
                    break
                end
            end
            alpha /= 2
        end
        accepted || return (converged = false, reason = :damping_stalled, iterations = it, guard_index = gidx, worst_index = worst_j)
        push!(alphas, alpha)
        copyto!(u, utr); copyto!(F, Ftr); dub_n = wnorm(dub, w)
        if dub_n <= rtol
            if final_correction                                      # guarded like any step (§9.10)
                sf, _ = guard(dub, u)
                trial_point!(utr, u, dub, min(1.0, sf), retract!)
                trial_hook! === nothing || trial_hook!(utr)
                ok_f = try rf(Ftr, utr); true catch e; e isa DomainError || rethrow(); false end
                ok_f && all(isfinite, Ftr) && (copyto!(u, utr); copyto!(F, Ftr))
            end
            return (converged = true, reason = :converged, iterations = it, err_est = dub_n, theta = dub_n / du_n,
                    alpha_final = alpha, residual = maximum(abs, F), guard_index = 0, alpha_min_used = minimum(alphas))
        end
        copyto!(dub_prev, dub); du_prev_n = du_n; alpha_prev = alpha
    end
    return (converged = false, reason = :max_iter, iterations = max_iter, guard_index = 0)
end
