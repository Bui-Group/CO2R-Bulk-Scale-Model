# The affine-covariant, error-oriented damped Newton kernel (Deuflhard, Newton Methods for Nonlinear Problems, 2011,
# section 3.3, NLEQ-ERR; guide 11.3): no residual norm inside the kernel; monotonicity test on the simplified
# correction against the still-live factorisation; termination on the estimated error of the iterate.

# ------------------------------------------------------------------------------------------------ profiling
# Wall-time accumulators (off by default; timing only, never the numbers): PROF[key] = (calls, seconds). The key is
# PROF_TAG (the segregated phase, set by the solver) joined to the operation, e.g. :A_jacobian, :B_solve.
const PROF = Dict{Symbol,Tuple{Int,Float64}}()
const PROF_ON = Ref(false)
const PROF_TAG = Ref(:x)
function prof_add!(k::Symbol, t::Float64)
    c, s = get(PROF, k, (0, 0.0))
    PROF[k] = (c + 1, s + t)
    return nothing
end
prof_key(op::Symbol) = Symbol(PROF_TAG[], :_, op)
"Times `ex` into PROF[prof_key(op)] when PROF_ON[] (the value of `ex` is returned unchanged)."
macro prof(op, ex)
    quote
        if PROF_ON[]
            local t0 = time_ns()
            local v = $(esc(ex))
            prof_add!(prof_key($(esc(op))), (time_ns() - t0) / 1e9)
            v
        else
            $(esc(ex))
        end
    end
end
"A one-line summary of the accumulators (and reset them)."
function prof_report!(; reset = true)
    ks = sort!(collect(keys(PROF)); by = k -> -PROF[k][2])
    s = join([@sprintf("%s %d×%.1fs", k, PROF[k][1], PROF[k][2]) for k in ks], ", ")
    reset && empty!(PROF)
    return s
end

mutable struct NewtonStats
    iterations::Int
    factorizations::Int
end

"Weights w_j = |u_j| + afrac * rms(|u| over j's block) (a block that is identically zero gets unit weights)."
function build_weights!(w::Vector{Float64}, u::Vector{Float64}, block::Vector{Int}, afrac::Float64)
    nb = maximum(block)
    rms = zeros(nb); cnt = zeros(Int, nb)
    for j in eachindex(u)
        rms[block[j]] += u[j]^2; cnt[block[j]] += 1
    end
    for b in 1:nb
        rms[b] = cnt[b] > 0 ? sqrt(rms[b] / cnt[b]) : 0.0
    end
    for j in eachindex(u)
        r = rms[block[j]]
        w[j] = r == 0.0 ? 1.0 : abs(u[j]) + afrac * r
    end
    return w
end

wnorm(d, w) = sqrt(sum(abs2, d ./ w) / length(d))

"""Solve F(u) = 0 in place. f! is the residual; plan the Jacobian plan; block the block ids for the weights.
Returns a NamedTuple (converged, reason, iterations, err_est, residual)."""
function newton_affine!(u::Vector{Float64}, f!::Function, plan, block::Vector{Int};
                        rtol = 1e-10, max_iter = 40, alpha_init = 1.0, afrac = 1e-3, alpha_min = 1e-8,
                        final_correction = true, stats = nothing, guard = nothing,
                        jac = nothing, factorize = lu, trace = false, fac_out = nothing)
    N = length(u); w = ones(N)
    F = zeros(N); Ftr = zeros(N); utr = zeros(N)
    du = zeros(N); dub = zeros(N); dub_prev = zeros(N)
    # the Jacobian: compressed AD into the plan's pattern (1D), or a plan-specific function (2D: raw rows combined)
    Jbuf = jac === nothing ? copy(plan.S) : nothing
    jfun = jac === nothing ? ((Fx, ux) -> (jacobian!(Jbuf, Fx, f!, ux, plan); Jbuf)) : jac
    @prof :residual f!(F, u)
    all(isfinite, F) || return (converged = false, reason = :nonfinite_initial_residual, iterations = 0, err_est = NaN, residual = NaN)
    alpha = alpha_init; alpha_prev = alpha_init; du_prev_n = NaN; dub_n = NaN
    for it in 1:max_iter
        J = @prof :jacobian jfun(F, u)
        stats === nothing || (stats.factorizations += 1; stats.iterations += 1)
        fac = try
            @prof :factorize factorize(J)
        catch err
            return (converged = false, reason = :singular_jacobian, iterations = it, err_est = NaN, residual = NaN)
        end
        du .= @prof :solve fac \ (-F)
        all(isfinite, du) || return (converged = false, reason = :linear_solve_failed, iterations = it, err_est = NaN, residual = NaN)
        if guard !== nothing
            s = guard(du, u)                          # ONE uniform factor for the whole step (never per component)
            s < 1.0 && (du .*= s)
        end
        build_weights!(w, u, block, afrac)
        du_n = wnorm(du, w)
        if du_n <= rtol
            # the ordinary correction is already below the tolerance (e.g. a re-initialisation from a consistent state):
            # x* = x + Δx (Deuflhard 2011, NLEQ-ERR termination); damping tests at the round-off floor are meaningless
            u .+= du; f!(F, u)
            fac_out === nothing || (fac_out[] = fac)
            return (converged = true, reason = :small_correction, iterations = it, err_est = du_n, residual = maximum(abs, F))
        end
        if it > 1 && isfinite(du_prev_n) && isfinite(dub_n)
            den = wnorm(dub_prev .- du, w) * du_n
            den > 0 && (alpha = min(1.0, du_prev_n * dub_n / den * alpha_prev))
        end
        alpha = clamp(alpha, alpha_min, 1.0)
        accepted = false
        while alpha >= alpha_min
            @. utr = u + alpha * du
            @prof :residual f!(Ftr, utr)
            if all(isfinite, Ftr)
                db = @prof :solve fac \ (-Ftr)
                if all(isfinite, db) && wnorm(db, w) <= (1 - alpha / 2) * du_n
                    dub .= db; accepted = true; break
                end
            end
            alpha /= 2
        end
        trace && (@printf("    newton %d: |du|_w %.3e alpha %.3e accepted %s |F|max %.3e\n", it, du_n, alpha, accepted, maximum(abs, F)); flush(stdout))
        accepted || return (converged = false, reason = :damping_stalled, iterations = it, err_est = NaN, residual = maximum(abs, F))
        u .= utr; F .= Ftr; dub_n = wnorm(dub, w)
        trace && (@printf("      |dubar|_w %.3e\n", dub_n); flush(stdout))
        if dub_n <= rtol
            if final_correction
                # simplified corrections against the live factorisation until they reach round-off: the error after
                # each one is about |Δu_k| times the previous one, so two or three take the state to round-off (this
                # is what makes the lithium and charge balances exact to round-off, not to the tolerance)
                u .+= dub; @prof :residual f!(F, u)
                prev = dub_n
                for _ in 1:4
                    db = @prof :solve fac \ (-F)
                    dn = wnorm(db, w)
                    (all(isfinite, db) && dn < prev) || break
                    u .+= db; @prof :residual f!(F, u); prev = dn
                    dn < 1e-15 && break
                end
            end
            fac_out === nothing || (fac_out[] = fac)
            return (converged = true, reason = :converged, iterations = it, err_est = dub_n, residual = maximum(abs, F))
        end
        dub_prev .= dub; du_prev_n = du_n; alpha_prev = alpha
    end
    return (converged = false, reason = :max_iter, iterations = max_iter, err_est = dub_n, residual = maximum(abs, F))
end
