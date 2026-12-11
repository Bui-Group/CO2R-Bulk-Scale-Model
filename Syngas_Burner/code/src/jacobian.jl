# Exact Jacobians by forward-mode AD (guide §9.4–9.5). Stage 1: dense `ForwardDiff.jacobian!` with a JacobianConfig built
# once (chunk 12), converted to sparse. Stages 2–5 (later): colored sparse AD on a structural pattern.

struct DenseADJacobian{Fn,C}
    f!::Fn                       # (F, u) -> residual; the same object the config was built for (one ForwardDiff tag)
    cfg::C
    J::Matrix{Float64}
    Fbuf::Vector{Float64}
end

function DenseADJacobian(f!, n::Int)
    cfg = ForwardDiff.JacobianConfig(f!, zeros(n), zeros(n), ForwardDiff.Chunk{min(12, n)}())
    return DenseADJacobian(f!, cfg, zeros(n, n), zeros(n))
end

"The AD Jacobian at u as a SparseMatrixCSC."
function (jac::DenseADJacobian)(u::Vector{Float64})
    ForwardDiff.jacobian!(jac.J, jac.f!, jac.Fbuf, u, jac.cfg)
    return sparse(jac.J)
end

"""
    ad_spot_check(f!, J, u; h_rel, h_log, is_log, columns) -> (worst, column)

Central differences against the AD Jacobian, column by column (unit seeds; guide §9.4): d = (F(u + h e_j) − F(u − h e_j))/(2h),
h = h_rel max(|u_j|, 1) (h_log for logarithmic unknowns), compared by max_i |J_ij − d_i| / max(max_i |J_ij|, 1e-300).
"""
function ad_spot_check(f!, J::AbstractMatrix, u::Vector{Float64}; h_rel::Float64, h_log::Float64, is_log, columns)
    n = length(u); Fp = zeros(n); Fm = zeros(n); up = copy(u)
    worst = 0.0; wcol = 0
    for j in columns
        h = is_log(j) ? h_log : h_rel * max(abs(u[j]), 1.0)
        up[j] = u[j] + h; f!(Fp, up)
        up[j] = u[j] - h; f!(Fm, up)
        up[j] = u[j]
        Jj = J[:, j]
        sc = max(maximum(abs, Jj), 1e-300)
        e = maximum(abs.(Jj .- (Fp .- Fm) ./ (2h))) / sc
        e > worst && (worst = e; wcol = j)
    end
    return worst, wcol
end
