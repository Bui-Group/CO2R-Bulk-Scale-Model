# Exact sparse Jacobians by forward-mode AD on the residual itself (guide 9.4-9.5, N-rules): the sparsity pattern is
# probed at a perturbed physical state (never at a symmetric initial state where entries vanish by accident), the
# columns are coloured greedily (no two columns of one colour share a row), and each colour group is evaluated as
# one chunk of Dual partials. check_jacobian compares with central differences.

using SparseArrays, LinearAlgebra

struct LiTag end
const CHUNK = 8

"Union of the nonzero patterns of J at the given states (probed with chunks of unit seeds, no dense matrix)."
function probe_pattern(f!::Function, states::Vector{Vector{Float64}}, n::Int)
    I = Int[]; Jc = Int[]
    D = ForwardDiff.Dual{LiTag,Float64,CHUNK}
    ud = Vector{D}(undef, n); Fd = Vector{D}(undef, n)
    for u in states
        for j0 in 1:CHUNK:n
            for j in 1:n
                p = ntuple(k -> (j == j0 + k - 1) ? 1.0 : 0.0, CHUNK)
                ud[j] = D(u[j], ForwardDiff.Partials(p))
            end
            f!(Fd, ud)
            kmax = min(CHUNK, n - j0 + 1)          # (a `break` in a two-variable for-loop would end both loops)
            for i in 1:n, k in 1:kmax
                ForwardDiff.partials(Fd[i])[k] != 0.0 && (push!(I, i); push!(Jc, j0 + k - 1))
            end
        end
    end
    append!(I, 1:n); append!(Jc, 1:n)                       # keep the diagonal structurally
    S = sparse(I, Jc, ones(length(I)), n, n, (a, b) -> 1.0)
    return S
end

"Greedy column colouring: columns sharing a row get different colours."
function color_columns(S::SparseMatrixCSC)
    n = size(S, 2)
    St = sparse(S')                                         # rows as columns: St[:, i] lists the columns of row i
    colors = zeros(Int, n); forbidden = zeros(Int, n + 1)
    rv = rowvals(S); rvt = rowvals(St)
    for j in 1:n
        for p in nzrange(S, j)
            i = rv[p]
            for q in nzrange(St, i)
                c = colors[rvt[q]]
                c > 0 && (forbidden[c] = j)
            end
        end
        c = 1
        while forbidden[c] == j
            c += 1
        end
        colors[j] = c
    end
    return colors, maximum(colors)
end

struct JacPlan
    S::SparseMatrixCSC{Float64,Int}
    colors::Vector{Int}
    ncolors::Int
    dense_rows::Vector{Int}     # rows left out of the colouring (N-rule: no dense rows in the colouring)
end

"""Pattern, colouring and dense rows. A row with more than `dense` nonzeros (the lumped energy balance of Stage 2
couples every unknown) would force every column into its own colour; it is left out of the colouring and filled by
a separate pass over unit seeds."""
function jac_plan(f!::Function, states::Vector{Vector{Float64}}, n::Int; dense::Int = max(64, n ÷ 4))
    S = probe_pattern(f!, states, n)
    rcount = zeros(Int, n)
    for i in rowvals(S)
        rcount[i] += 1
    end
    dr = findall(>(dense), rcount)
    Sc = copy(S)
    if !isempty(dr)
        isd = falses(n); isd[dr] .= true
        rv = rowvals(Sc); nz = nonzeros(Sc)
        for k in eachindex(rv)
            isd[rv[k]] && (nz[k] = 0.0)
        end
        dropzeros!(Sc)
    end
    colors, nc = color_columns(Sc)
    return JacPlan(S, colors, nc, dr)
end

"Fill J (same pattern as plan.S) with the exact Jacobian of f! at u; returns F(u) as well."
function jacobian!(J::SparseMatrixCSC{Float64,Int}, F::Vector{Float64}, f!::Function, u::Vector{Float64}, plan::JacPlan)
    n = length(u)
    D = ForwardDiff.Dual{LiTag,Float64,CHUNK}
    ud = Vector{D}(undef, n); Fd = Vector{D}(undef, n)
    rv = rowvals(J); nz = nonzeros(J)
    for c0 in 1:CHUNK:plan.ncolors
        for j in 1:n
            k = plan.colors[j] - c0 + 1
            p = ntuple(m -> m == k ? 1.0 : 0.0, CHUNK)
            ud[j] = D(u[j], ForwardDiff.Partials(p))
        end
        f!(Fd, ud)
        c0 == 1 && (F .= ForwardDiff.value.(Fd))
        for j in 1:n
            k = plan.colors[j] - c0 + 1
            (1 <= k <= CHUNK) || continue
            for p in nzrange(J, j)
                nz[p] = ForwardDiff.partials(Fd[rv[p]])[k]
            end
        end
    end
    if !isempty(plan.dense_rows)                       # dense rows: unit seeds, CHUNK columns per evaluation
        isd = falses(n); isd[plan.dense_rows] .= true
        for j0 in 1:CHUNK:n
            for j in 1:n
                k = j - j0 + 1
                ud[j] = D(u[j], ForwardDiff.Partials(ntuple(m -> m == k ? 1.0 : 0.0, CHUNK)))
            end
            f!(Fd, ud)
            for j in j0:min(n, j0 + CHUNK - 1), p in nzrange(J, j)
                isd[rv[p]] && (nz[p] = ForwardDiff.partials(Fd[rv[p]])[j - j0 + 1])
            end
        end
    end
    return J
end

"Largest relative difference between the AD Jacobian and central differences, column by column (a test)."
function check_jacobian(f!::Function, u::Vector{Float64}, plan::JacPlan; h = 1e-7)
    n = length(u)
    J = copy(plan.S); F = zeros(n)
    jacobian!(J, F, f!, u, plan)
    Fp = zeros(n); Fm = zeros(n); worst = 0.0; wj = 0
    for j in 1:n
        δ = h * max(1.0, abs(u[j]))
        up = copy(u); up[j] += δ; um = copy(u); um[j] -= δ
        f!(Fp, up); f!(Fm, um)
        fd = (Fp .- Fm) ./ (2δ)
        col = Vector(J[:, j])
        scale = max(maximum(abs, col), maximum(abs, fd), 1e-300)
        d = maximum(abs, col .- fd) / scale
        d > worst && (worst = d; wj = j)
    end
    return worst, wj
end
