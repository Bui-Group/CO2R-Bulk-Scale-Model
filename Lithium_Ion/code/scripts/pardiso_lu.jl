# MKL Pardiso for the condensed systems (the solver decided by the Stage-3 benchmark, guide §29.2.6). Include this file
# in a driver on a machine with MKL ([workstation]) and call `use_pardiso!()`: every CondensedLU then factorises its Schur
# complement with Pardiso (nonsymmetric, no weighted matching as §11.11, scaling on, `threads` OpenMP threads).
#   include(joinpath(@__DIR__, "pardiso_lu.jl")); use_pardiso!(threads = 16)
# The symbolic analysis (ordering, fill) is done once per sparsity pattern and reused: a later matrix with the same
# pattern is only refactorised numerically (phase 22). One solver object per pattern (at most MAX_PATTERNS; the oldest
# is released): the Newton kernel uses only the factor of its current iteration on each pattern, and the segregated
# Stage-5 solve alternates two patterns (electrochemistry, temperature).
using Pardiso, SparseArrays, LinearAlgebra
import LiIon3D

mutable struct PardisoEntry
    ps::MKLPardisoSolver
    gen::Int                                                 # bumped at every numerical factorisation
    last::Int                                                # use stamp
    lu::Bool                                                 # L and U held (false after release_lu!)
end

mutable struct PardisoLU
    entry::PardisoEntry
    S::SparseMatrixCSC{Float64,Int}
    gen::Int
end

const PARDISO_ENTRIES = Dict{UInt,PardisoEntry}()
const PARDISO_COUNT = Ref(0)
const PARDISO_STATS = Dict(:analysis => 0, :factor => 0)
const MAX_PATTERNS = 3
"Pardiso's iterative-refinement limit iparm(8) at each solve (-1: Pardiso's default, two steps after perturbed pivots)."
const PARDISO_IR = Ref(-1)

"A checksum of the whole sparsity pattern (Base.hash samples large arrays, which could miss a changed row)."
function pattern_key(S::SparseMatrixCSC)
    h = UInt64(14695981039346656037)
    for v in S.colptr
        h = (h ⊻ UInt64(v)) * UInt64(1099511628211)
    end
    for v in S.rowval
        h = (h ⊻ UInt64(v)) * UInt64(1099511628211)
    end
    return hash((size(S), nnz(S), h))
end

function release!(e::PardisoEntry)
    set_phase!(e.ps, Pardiso.RELEASE_ALL); pardiso(e.ps)
    return nothing
end
release_pardiso!() = (foreach(release!, values(PARDISO_ENTRIES)); empty!(PARDISO_ENTRIES); nothing)

function PardisoLU(S::SparseMatrixCSC{Float64,Int}; threads = 16)
    key = pattern_key(S)
    x = zeros(size(S, 1)); b = zeros(size(S, 1))
    PARDISO_COUNT[] += 1
    e = get(PARDISO_ENTRIES, key, nothing)
    if e === nothing
        if length(PARDISO_ENTRIES) >= MAX_PATTERNS
            old = argmin(k -> PARDISO_ENTRIES[k].last, collect(keys(PARDISO_ENTRIES)))
            release!(PARDISO_ENTRIES[old]); delete!(PARDISO_ENTRIES, old)
        end
        ps = MKLPardisoSolver()
        set_nprocs!(ps, threads)
        set_matrixtype!(ps, Pardiso.REAL_NONSYM)
        pardisoinit(ps)
        fix_iparm!(ps, :N)
        set_iparm!(ps, 13, 0)                                # no weighted matching
        set_iparm!(ps, 11, 1)                                # scaling
        set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
        pardiso(ps, x, S, b)
        e = PardisoEntry(ps, 0, 0, true); PARDISO_ENTRIES[key] = e
        PARDISO_STATS[:analysis] += 1
    else
        set_phase!(e.ps, Pardiso.NUM_FACT)                    # the analysis is reused, also after release_lu!
        pardiso(e.ps, x, S, b)
        e.lu = true
    end
    e.gen += 1; e.last = PARDISO_COUNT[]; PARDISO_STATS[:factor] += 1
    return PardisoLU(e, S, e.gen)
end

function Base.:\(F::PardisoLU, b::AbstractVector)
    F.gen == F.entry.gen || error("this Pardiso factor has been replaced by a later one on the same pattern")
    x = zeros(length(b))
    PARDISO_IR[] >= 0 && set_iparm!(F.entry.ps, 8, PARDISO_IR[])
    set_phase!(F.entry.ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    pardiso(F.entry.ps, x, F.S, Vector{Float64}(b))
    # profiling only: the refinement steps Pardiso took (iparm(7)) and the perturbed pivots of the factor (iparm(14))
    LiIon3D.PROF_ON[] && (LiIon3D.prof_add!(:pardiso_ir_steps, Float64(get_iparm(F.entry.ps, 7)));
                          LiIon3D.prof_add!(:pardiso_perturbed, Float64(get_iparm(F.entry.ps, 14))))
    return x
end

"Frees the L and U of a factor's pattern now (phase 0), keeping the analysis for the next numerical factorisation."
function release_lu!(F::PardisoLU)
    e = F.entry
    e.lu || return nothing
    set_phase!(e.ps, Pardiso.RELEASE_LU_MNUM); pardiso(e.ps)
    e.lu = false; e.gen += 1                                 # the factor is gone: its users must refactorise
    return nothing
end
release_lu!(F) = nothing

function use_pardiso!(; threads = 16)
    LiIon3D.SCHUR_FACTORIZE[] = S -> PardisoLU(S; threads)
    LiIon3D.SCHUR_RELEASE[] = release_lu!
    return nothing
end

"""Pardiso's symbolic analysis only (phase 11): its own prediction of the memory (GB) of the numerical factorisation
and solve, before any factor is formed: (analysis peak, permanent, factorisation) from iparm(15:17), and nnz(L+U)."""
function pardiso_analysis(S::SparseMatrixCSC{Float64,Int}; threads = 16)
    ps = MKLPardisoSolver()
    set_nprocs!(ps, threads)
    set_matrixtype!(ps, Pardiso.REAL_NONSYM)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    set_iparm!(ps, 13, 0); set_iparm!(ps, 11, 1)
    set_phase!(ps, Pardiso.ANALYSIS)
    x = zeros(size(S, 1))
    t = @elapsed pardiso(ps, x, S, zeros(size(S, 1)))
    r = (analysis_peak_GB = get_iparm(ps, 15) / 1e6, permanent_GB = get_iparm(ps, 16) / 1e6,
         factor_GB = get_iparm(ps, 17) / 1e6, nnzLU = get_iparm(ps, 18), seconds = t)
    set_phase!(ps, Pardiso.RELEASE_ALL); pardiso(ps)
    return r
end
