# Persistent sparse LU workspace (guide §11.2): equilibration (rows by their largest entry, then columns), the symbolic
# analysis reused while the pattern is unchanged, the factorisation kept live for the kernel's simplified corrections,
# the relative linear residual of every solve logged.
#
# Two backends (`LINEAR_SOLVER`, a run setting recorded in the manifest; guide §11.2):
#   :umfpack (v1.0): UMFPACK with the unsymmetric strategy (F4-4), partial pivoting; one refinement step kept only if it
#     lowers the true residual by ≥ 10 %.
#   :pardiso (operator, 2026-11-09/10, O-24; scripts/diag/solver_bench.jl): MKL Pardiso, METIS nested dissection, parallel
#     numeric factorisation with static pivoting (no row exchanges), weighted matching and Pardiso's own scaling OFF (the
#     matrix is equilibrated above), and an a priori row permutation from the problem (`rp`, static_pivot_rows): in the
#     low-Mach form every continuity row has a zero diagonal (∂/∂p = 0), so static pivoting perturbed one pivot per cell
#     (12,348 of 12,800 on M0, 49,388 of 51,200 on M0×2) and the factors became a weak preconditioner (74–100+ GMRES
#     iterations on M0×2); swapping each continuity row with the momentum row of its cell's own face velocity puts the
#     pressure-gradient and mass-flux entries on the diagonal: no perturbed pivot, Pardiso's solve alone at 1e-15 on M0. MKL's
#     default weighted matching made it worse (linear residual 1e13 … 1e99). Every solve is GMRES on the equilibrated matrix
#     with the factors as right preconditioner, to GMRES_RTOL (1–2 iterations with the swap); a solve whose GMRES misses
#     GMRES_ACCEPT on the equilibrated system within GMRES_MAXIT iterations is redone with a UMFPACK factorisation of the
#     same matrix (counted in n_fallback). The test is GMRES's own relative residual, not ‖Jx − b‖∞/‖b‖∞ of the unscaled
#     system: on a badly row-scaled matrix the second can be large for UMFPACK too (2.9e-4 on T12x16 with a random b, test
#     run 20261110-pardiso), and it stays the logged accuracy measure of both backends.
# The linear solver cannot change a converged state beyond the Newton tolerance: the kernel's tests and the final residual
# gates are the same for both.

const LINEAR_SOLVER = Ref(:umfpack)
const GMRES_ACCEPT = 1e-10        # GMRES's relative 2-norm residual (equilibrated system) below which a :pardiso solve stands
const GMRES_RTOL = 1e-12          # GMRES's relative 2-norm tolerance on the equilibrated system (:pardiso)
const GMRES_RESTART = 40
const GMRES_MAXIT = 20             # 1–2 iterations with the row swap (M0, M0×2); more means the fallback

mutable struct AffineLU
    backend::Symbol
    F::Union{Nothing,SparseArrays.UMFPACK.UmfpackLU{Float64,Int}}
    ps::Union{Nothing,Pardiso.MKLPardisoSolver}
    live::Symbol                                    # the factorisation resolve() uses: :umfpack or :pardiso
    pattern_nnz::Int                                # of the live UMFPACK symbolic analysis
    pardiso_nnz::Int                                # of the live Pardiso analysis
    dr::Vector{Float64}; dc::Vector{Float64}       # row and column scalings of the last factorisation
    J::SparseMatrixCSC{Float64,Int}                 # the unscaled matrix (for the true residual)
    Js::SparseMatrixCSC{Float64,Int}                # the equilibrated matrix (GMRES's operator)
    Jf::SparseMatrixCSC{Float64,Int}                # the matrix Pardiso factorised: Js with its rows in the order rp
    rp::Union{Nothing,Vector{Int}}                  # the a priori row order for static pivoting (nothing: none)
    n_symbolic::Int                                 # factorisations with a new symbolic analysis
    n_numeric::Int                                  # numeric refreshes reusing it
    n_fallback::Int                                 # :pardiso solves redone with UMFPACK
    last_gmres::Int; max_gmres::Int                 # GMRES iterations of the last solve and the largest since the last reset
    last_linres::Float64                            # ‖Jx − b‖∞/‖b‖∞ of the last solve
    max_linres::Float64                             # the largest since the last reset
end
AffineLU(backend::Symbol = LINEAR_SOLVER[]) =
    (backend in (:umfpack, :pardiso) || error("LINEAR_SOLVER: unknown backend $backend");
     AffineLU(backend, nothing, nothing, backend, -1, -1, Float64[], Float64[], spzeros(0, 0), spzeros(0, 0), spzeros(0, 0),
              nothing, 0, 0, 0, 0, 0, NaN, 0.0))

"""
UMFPACK control with the unsymmetric strategy forced (finding F4-4): its automatic choice took the symmetric strategy for the
Stage-4 Jacobian (the T rows, with nonzero diagonals, make the pattern more symmetric), whose diagonal pivoting meets the zero
diagonal of the continuity rows and filled beyond 25 GB on M0; the unsymmetric strategy, which Stages 2 and 3 used by the
automatic choice, factors it in 14 s with 2.8×10⁸ nonzeros (scripts/diag/umf_s4.jl).
"""
function umfpack_control()
    ctrl = copy(SparseArrays.UMFPACK.get_umfpack_control(Float64, Int))
    ctrl[SparseArrays.LibSuiteSparse.UMFPACK_STRATEGY+1] = SparseArrays.LibSuiteSparse.UMFPACK_STRATEGY_UNSYMMETRIC
    return ctrl
end

"An MKL Pardiso solver for real nonsymmetric matrices with the settings above, on `nt` threads."
function pardiso_new(nt::Int)
    ps = Pardiso.MKLPardisoSolver()
    Pardiso.set_nprocs!(ps, nt)
    Pardiso.set_matrixtype!(ps, Pardiso.REAL_NONSYM)
    Pardiso.pardisoinit(ps)
    Pardiso.set_iparm!(ps, 1, 1)       # the values below, not MKL's defaults
    Pardiso.set_iparm!(ps, 2, 2)       # METIS nested dissection
    Pardiso.set_iparm!(ps, 8, 0)       # no stationary refinement (GMRES instead)
    Pardiso.set_iparm!(ps, 10, 13)     # pivot perturbation 1e-13 (MKL's default for nonsymmetric matrices)
    Pardiso.set_iparm!(ps, 11, 0)      # no scaling (equilibrated before)
    Pardiso.set_iparm!(ps, 12, 2)      # the CSC arrays are the CSR of the transpose: the transposed solve solves with A
    Pardiso.set_iparm!(ps, 13, 0)      # no weighted matching (see the header)
    Pardiso.set_msglvl!(ps, Pardiso.MESSAGE_LEVEL_OFF)
    return ps
end

function pardiso_release!(plu::AffineLU)
    plu.ps === nothing && return plu
    Pardiso.set_phase!(plu.ps, Pardiso.RELEASE_ALL); Pardiso.pardiso(plu.ps)
    plu.ps = nothing; plu.pardiso_nnz = -1
    return plu
end

"Free every factorisation held (UMFPACK's and Pardiso's memory is outside Julia's GC accounting; run s5bm0x2B's OOM)."
function release!(plu::AffineLU)
    plu.F === nothing || (finalize(plu.F); plu.F = nothing; plu.pattern_nnz = -1)
    pardiso_release!(plu)
    return plu
end

function umfpack_factor!(plu::AffineLU, Js)
    if plu.F === nothing || plu.pattern_nnz != nnz(Js)
        plu.F === nothing || finalize(plu.F)
        plu.F = lu(Js; control = umfpack_control()); plu.pattern_nnz = nnz(Js); plu.n_symbolic += 1
    else
        try
            lu!(plu.F, Js); plu.n_numeric += 1             # numeric refresh, symbolic analysis reused
        catch
            finalize(plu.F)
            plu.F = lu(Js; control = umfpack_control()); plu.pattern_nnz = nnz(Js); plu.n_symbolic += 1
        end
    end
    plu.live = :umfpack
    return plu
end

function pardiso_factor!(plu::AffineLU, Js)
    Jf = plu.rp === nothing ? Js : Js[plu.rp, :]
    n = size(Js, 1)
    if plu.ps === nothing || plu.pardiso_nnz != nnz(Js)
        pardiso_release!(plu)
        plu.ps = pardiso_new(Threads.nthreads())
        Pardiso.set_phase!(plu.ps, Pardiso.ANALYSIS); Pardiso.pardiso(plu.ps, zeros(n), Jf, zeros(n))
        plu.pardiso_nnz = nnz(Js); plu.n_symbolic += 1
    else
        plu.n_numeric += 1                                     # Pardiso's analysis reused (the pattern is unchanged)
    end
    Pardiso.set_phase!(plu.ps, Pardiso.NUM_FACT); Pardiso.pardiso(plu.ps, zeros(n), Jf, zeros(n))
    plu.Jf = Jf
    Pardiso.set_phase!(plu.ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    plu.live = :pardiso
    return plu
end

"Equilibrate, factorise reusing the symbolic analysis, solve J x = b. Returns (x, ok)."
function factor_solve!(plu::AffineLU, J::SparseMatrixCSC{Float64,Int}, b::Vector{Float64})
    dr = 1 ./ max.(vec(maximum(abs, J; dims = 2)), floatmin())
    Js = Diagonal(dr) * J
    dc = 1 ./ max.(vec(maximum(abs, Js; dims = 1)), floatmin())
    Js = Js * Diagonal(dc)
    plu.dr = dr; plu.dc = dc; plu.J = J; plu.Js = Js
    try
        plu.backend === :pardiso ? pardiso_factor!(plu, Js) : umfpack_factor!(plu, Js)
    catch
        try
            umfpack_factor!(plu, Js); plu.backend === :pardiso && (plu.n_fallback += 1)
        catch
            return (zeros(length(b)), false)
        end
    end
    x = resolve(plu, b)
    return (x, all(isfinite, x))
end

"Back-substitute against the live factorisation (UMFPACK: one refinement step kept only if it lowers the true residual by ≥ 10 %; Pardiso: GMRES)."
function resolve(plu::AffineLU, b::Vector{Float64})
    nb = maximum(abs, b); nb = nb > 0 ? nb : 1.0
    if plu.live === :pardiso
        x, its, rel = pardiso_gmres(plu, b)
        plu.last_gmres = its; plu.max_gmres = max(plu.max_gmres, its)
        lr = maximum(abs, b - plu.J * x) / nb
        if !(rel <= GMRES_ACCEPT && all(isfinite, x))          # the fallback: UMFPACK on the same matrix
            umfpack_factor!(plu, plu.Js); plu.n_fallback += 1
            return resolve(plu, b)
        end
        plu.last_linres = lr
        isfinite(lr) && (plu.max_linres = max(plu.max_linres, lr))
        return x
    end
    x = plu.dc .* (plu.F \ (plu.dr .* b))
    r = b - plu.J * x
    x2 = x + plu.dc .* (plu.F \ (plu.dr .* r))
    r2 = b - plu.J * x2
    keep2 = maximum(abs, r2) <= 0.9 * maximum(abs, r)
    plu.last_linres = (keep2 ? maximum(abs, r2) : maximum(abs, r)) / nb
    isfinite(plu.last_linres) && (plu.max_linres = max(plu.max_linres, plu.last_linres))
    return keep2 ? x2 : x
end

"GMRES(GMRES_RESTART) on the equilibrated system with the Pardiso factors as right preconditioner; returns (x, iterations, its relative 2-norm residual)."
function pardiso_gmres(plu::AffineLU, b::Vector{Float64})
    A = plu.Js; bs = plu.dr .* b
    n = length(bs); y = zeros(n); nb = norm(bs)
    nb == 0 && return (zeros(n), 0, 0.0)
    m = GMRES_RESTART
    V = [zeros(n) for _ in 1:m+1]; Z = [zeros(n) for _ in 1:m]
    H = zeros(m + 1, m); cs = zeros(m); sn = zeros(m); g = zeros(m + 1); w = zeros(n); tmp = zeros(n); rp = plu.rp
    its = 0
    while its < GMRES_MAXIT
        r = bs - A * y; β = norm(r)
        (β / nb <= GMRES_RTOL || !isfinite(β)) && break
        V[1] .= r ./ β; fill!(g, 0.0); g[1] = β; fill!(H, 0.0)
        j = 0; done = false
        for jj in 1:m
            j = jj; its += 1
            rp === nothing ? copyto!(tmp, V[j]) : (tmp .= view(V[j], rp))
            Pardiso.pardiso(plu.ps, Z[j], plu.Jf, tmp)                    # Z_j = M⁻¹ V_j (the rows of V_j in the order rp)
            mul!(w, A, Z[j])
            for i in 1:j
                H[i, j] = dot(V[i], w); w .-= H[i, j] .* V[i]
            end
            H[j+1, j] = norm(w); H[j+1, j] > 0 && (V[j+1] .= w ./ H[j+1, j])
            for i in 1:j-1
                t = cs[i] * H[i, j] + sn[i] * H[i+1, j]; H[i+1, j] = -sn[i] * H[i, j] + cs[i] * H[i+1, j]; H[i, j] = t
            end
            ρ = hypot(H[j, j], H[j+1, j]); cs[j] = H[j, j] / ρ; sn[j] = H[j+1, j] / ρ
            H[j, j] = ρ; H[j+1, j] = 0.0
            g[j+1] = -sn[j] * g[j]; g[j] = cs[j] * g[j]
            (abs(g[j+1]) / nb <= GMRES_RTOL || its >= GMRES_MAXIT) && (done = true; break)
        end
        coef = UpperTriangular(H[1:j, 1:j]) \ g[1:j]
        for i in 1:j
            y .+= coef[i] .* Z[i]
        end
        done && break
    end
    return plu.dc .* y, its, norm(bs - A * y) / nb
end

"The linear solver's note on a march's log line: GMRES iterations (the most in the step) and UMFPACK fallbacks (:pardiso only)."
linsolve_note(plu::AffineLU) = plu.backend === :pardiso ? @sprintf("  gmres ≤%d, fallbacks %d", plu.max_gmres, plu.n_fallback) : ""
