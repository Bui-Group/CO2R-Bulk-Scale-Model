"""
    LiIon3D

Independent Julia implementation of the porous-electrode model of the 3D prismatic cell in
`3D_prismatic_cell_compact.mph` (guide: LI_ION_3D_IMPLEMENTATION_GUIDE.md). Stage 0: parameters, tables, the
roll geometry. Stage 1: the 1D cell, isothermal: vertex-centred finite volumes (production) and the 1D
finite-element mirror, the affine-covariant Newton kernel, BDF2 with the reference's protocol. Stage 2: the lumped
energy balance. Stage 4: the reduced 3D cell (foil sheets, local cells condensed onto them, 3D heat).
"""
module LiIon3D

using LinearAlgebra, SparseArrays, Printf, Dates
using SHA
using ForwardDiff

include("constants.jl")
include("params.jl")
include("tables.jl")
include("geometry.jl")
include("cell1d.jl")
include("p2d_fv.jl")
include("p2d_fe.jl")
include("jacobian.jl")
include("newton.jl")
include("timeint.jl")
include("cvfe2d.jl")
include("meshgen2d.jl")
include("sheet3d.jl")
include("reduced3d.jl")
include("schur3d.jl")
include("timeint3d.jl")
include("cvfe3d.jl")

export F_CONST, R_CONST, load_param_table, pval, load_tables, build_roll, material_areas, volume_check,
       one_c_current, build_cell, build_mesh, make_ctx, fe_ops, Integrator, run_cycle!, RunSpec,
       build_model3d, S4Solver, Run3D, Spec3D, run_cycle3d!

end
