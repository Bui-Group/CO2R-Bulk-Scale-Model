"""
    SyngasJet

An independent Julia implementation of the published physics of the round-jet syngas burner (Sandia/ETH CO/H₂/N₂ flame A):
steady, 2D axisymmetric RANS (Wilcox 1998 k-ω), six species, eddy-dissipation combustion, NASA thermodynamics, verified
against re-solves of the COMSOL Application Library model and validated against the TNF flame A data.
The specification is `SYNGAS_JET_FLAME_IMPLEMENTATION_GUIDE.md` (guide-v1.0). Every number comes from `data/`.

Stages 0–1: parameters, thermodynamics, transport closures, mixture and Burke–Schumann state relations, the mesh and the
unknown layout, the flame A readers, manifests and the binary cache format; the k-ω closures and wall functions, the persistent
LU, the affine-covariant Newton kernel, pseudo-transient continuation, and the 1D pipe flow of Stage 1.
"""
module SyngasJet

using ForwardDiff
using LinearAlgebra
using SparseArrays
using Printf
using SHA
using TOML
using Dates
using Random
import SparseMatrixColorings
import Pardiso

include("constants.jl")
include("units.jl")
include("csvio.jl")
include("params.jl")
include("thermo.jl")
include("transport.jl")
include("mixture.jl")
include("mesh.jl")
include("layout.jl")
include("data_flameA.jl")
include("cache.jl")
include("derived.jl")
include("stage0_checks.jl")
include("turbulence.jl")
include("linsolve.jl")
include("newton_affine.jl")
include("jacobian.jl")
include("ptc.jl")
include("residual_pipe.jl")
include("verification.jl")
include("fluxes.jl")
include("residual_2d.jl")
include("jacobian_sparse.jl")
include("post2d.jl")

# Stage 0 exports
export SPECIES, NSPECIES, NSOLVED, ELEMENTS, read_parameters, status_counts, print_status_counts, read_run,
       resolve_switches, SWITCH_REGISTRY, Thermo, with_mode, Transport, Chemistry, BurkeSchumann, build_mesh, mesh_checks,
       Layout, decode, read_flameA, write_manifest, save_state!, load_state, derived_check, derived_quantities
# Stage 1 exports
export KOmega, wall_function, wall_production, reichardt, PipeProblem, pipe_initial, pipe_diagnostics, pipe_mms, ptc_solve!,
       newton_affine!, AffineLU, factor_solve!, resolve, merit, group_residuals, relative_residuals, read_comsol_export,
       richardson2, observed_order
# Stage 2 exports
export JetProblem, jet_initial, SparseADJacobian, cell_fields, key_outputs, balances2d, wall_stats, prolong
# Stage 3 exports
export jet_initial_reacting, jet_initial_energy, reacting_outputs, energy_balance, temperature_outputs

end # module
