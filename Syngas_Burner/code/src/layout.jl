# Global layout and index functions (guide §3.4). Fluid cells are numbered r-fastest (i = 1…N_r inside j = 1…N_z),
# skipping blocked cells. Each fluid cell owns the unknowns at its centre, the u on its north face (if that face is an
# unknown: interior or outlet) and the v on its east face (if interior). Within a cell:
#     p, u_N, v_E, T, ℓ_k, ℓ_ω, ℓ_CO, ℓ_O2, ℓ_CO2, ℓ_H2, ℓ_H2O        (absent entries skipped)

struct Layout
    nr::Int; nz::Int                       # cells in r and z (including blocked cells)
    fluid::BitMatrix                       # fluid[i, j]
    cell_id::Matrix{Int}                   # 0 for blocked cells, else 1..ncell (r-fastest numbering)
    cell_i::Vector{Int}; cell_j::Vector{Int}
    off::Vector{Int}                       # off[c] + k = global index of the k-th unknown of cell c
    has_uN::BitVector; has_vE::BitVector   # does cell c own an unknown u (north face), v (east face)?
    has_T::Bool                            # Stage 4 and later
    nspec::Int                             # 5 solved species
    ncell::Int                             # number of fluid cells
    N::Int                                 # total unknowns
end

function Layout(m::Mesh; has_T::Bool)
    cell_id = zeros(Int, m.nr, m.nz)
    ci = Int[]; cj = Int[]
    for j in 1:m.nz, i in 1:m.nr
        m.fluid[i, j] || continue
        push!(ci, i); push!(cj, j)
        cell_id[i, j] = length(ci)
    end
    nc = length(ci)
    has_uN = falses(nc); has_vE = falses(nc)
    off = zeros(Int, nc)
    n = 0
    for c in 1:nc
        i, j = ci[c], cj[c]
        has_uN[c] = m.zkind[i, j+1] in (:interior, :outlet)
        has_vE[c] = m.rkind[i+1, j] === :interior
        off[c] = n
        n += 1 + has_uN[c] + has_vE[c] + has_T + 2 + NSOLVED
    end
    return Layout(m.nr, m.nz, copy(m.fluid), cell_id, ci, cj, off, has_uN, has_vE, has_T, NSOLVED, nc, n)
end

@inline p_idx(ly, c)  = ly.off[c] + 1
@inline uN_idx(ly, c) = ly.has_uN[c] ? ly.off[c] + 2 : 0                     # 0 = not an unknown
@inline vE_idx(ly, c) = ly.has_vE[c] ? ly.off[c] + 2 + ly.has_uN[c] : 0
@inline base(ly, c)   = ly.off[c] + 1 + ly.has_uN[c] + ly.has_vE[c]          # last velocity slot
@inline T_idx(ly, c)  = ly.has_T ? base(ly, c) + 1 : 0
@inline lk_idx(ly, c) = base(ly, c) + ly.has_T + 1
@inline lw_idx(ly, c) = base(ly, c) + ly.has_T + 2
@inline lY_idx(ly, c, s) = base(ly, c) + ly.has_T + 2 + s                   # s = 1..5 (CO, O2, CO2, H2, H2O)

"Number of unknowns owned by cell c."
ncellunknowns(ly::Layout, c::Int) = (c < ly.ncell ? ly.off[c+1] : ly.N) - ly.off[c]

"""
    decode(ly, k) -> (i, j, field::Symbol)

The cell indices and the field of global unknown (or row) k: :p, :u (north face of (i, j)), :v (east face), :T, :lk, :lw,
:lY_CO, :lY_O2, :lY_CO2, :lY_H2, :lY_H2O.
"""
function decode(ly::Layout, k::Int)
    1 <= k <= ly.N || error("decode: index $k outside 1:$(ly.N)")
    c = searchsortedlast(ly.off, k - 1)                  # off[c] < k ≤ off[c+1]
    i, j = ly.cell_i[c], ly.cell_j[c]
    k == p_idx(ly, c) && return (i, j, :p)
    k == uN_idx(ly, c) && return (i, j, :u)
    k == vE_idx(ly, c) && return (i, j, :v)
    k == T_idx(ly, c) && return (i, j, :T)
    k == lk_idx(ly, c) && return (i, j, :lk)
    k == lw_idx(ly, c) && return (i, j, :lw)
    for s in 1:ly.nspec
        k == lY_idx(ly, c, s) && return (i, j, Symbol("lY_", SPECIES[s]))
    end
    error("decode: index $k not mapped (cell $c)")
end

"Unknown counts of a layout by field."
function layout_counts(ly::Layout)
    return (cells = ly.ncell, u = count(ly.has_uN), v = count(ly.has_vE), T = ly.has_T ? ly.ncell : 0, N = ly.N)
end

"Stage-1 layout (guide §3.4): [u, ℓ_k, ℓ_ω] per radial cell from the axis to the wall, then G."
struct Layout1D
    N::Int          # radial cells
end
@inline u1_idx(l::Layout1D, i) = 3(i - 1) + 1
@inline lk1_idx(l::Layout1D, i) = 3(i - 1) + 2
@inline lw1_idx(l::Layout1D, i) = 3(i - 1) + 3
@inline G1_idx(l::Layout1D) = 3l.N + 1
nunknowns(l::Layout1D) = 3l.N + 1
