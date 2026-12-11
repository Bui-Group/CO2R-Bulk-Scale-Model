# Parameters (guide §8, §14 switch registry, §16 params.jl): every number of data/parameters.csv in one typed, immutable
# struct, read once; the provenance status counts printed at every start-up; the switches and numerics overrides of a run
# file (runs/<stage>_<name>.toml).

"Provenance status vocabulary (guide §8.2)."
const STATUS_VOCAB = ("verified", "reference setting", "derived", "primary source NOT yet opened", "guide choice",
                      "decision 2026-10-31", "decision 2026-11-01")

struct ParamRow
    id::Symbol
    group::String
    symbol::String
    value::Float64
    unit::String
    description::String
    source::String
    source_location::String
    status::String
    switch::String
    notes::String
end

"""
    Params

Every row of `data/parameters.csv` by id (`P.D`, `P.U_jet`, …; SI values), the rows with their provenance, the SHA-256 of
`data/parameters.csv` and `data/tables/*`, and the numerics overrides of the run file (if any).
"""
struct Params{NT<:NamedTuple}
    v::NT
    rows::Vector{ParamRow}
    sha256::String
    overrides::Dict{Symbol,Float64}
    datadir::String
end

const _PARAMS_FIELDS = (:v, :rows, :sha256, :overrides, :datadir)
# the comparisons fold at compile time for a constant name, so `P.x` is type-stable (`s in _PARAMS_FIELDS` did not fold)
Base.getproperty(P::Params, s::Symbol) =
    (s === :v || s === :rows || s === :sha256 || s === :overrides || s === :datadir) ? getfield(P, s) :
    getproperty(getfield(P, :v), s)
Base.propertynames(P::Params) = (keys(getfield(P, :v))..., _PARAMS_FIELDS...)
Base.haskey(P::Params, s::Symbol) = haskey(getfield(P, :v), s)

"The repository's data directory (src/../data)."
default_datadir() = normpath(joinpath(@__DIR__, "..", "data"))

"SHA-256 over data/parameters.csv and every file of data/tables/ (sorted by name; each file's name is hashed with it)."
function params_sha256(datadir::AbstractString = default_datadir())
    ctx = SHA.SHA256_CTX()
    files = [joinpath(datadir, "parameters.csv")]
    tdir = joinpath(datadir, "tables")
    append!(files, sort(filter(f -> isfile(f), joinpath.(tdir, readdir(tdir)))))
    for f in files
        SHA.update!(ctx, Vector{UInt8}(relpath(f, datadir)))
        SHA.update!(ctx, read(f))
    end
    return bytes2hex(SHA.digest!(ctx))
end

"""
    read_parameters(datadir = default_datadir(); overrides = Dict{Symbol,Float64}()) -> Params

Reads every row; refuses duplicate ids, unknown status words, non-finite values, and overrides of rows outside the
`numerics` group (a run file may change a numerical setting, never a physical parameter; CLAUDE.md, guide §14).
"""
function read_parameters(datadir::AbstractString = default_datadir(); overrides = Dict{Symbol,Float64}())
    path = joinpath(datadir, "parameters.csv")
    header, raw, _ = read_csv(path)
    want = ["id", "group", "symbol", "value", "unit", "description", "source", "source_location", "status", "switch", "notes"]
    header == want || error("parameters.csv header $(header) differs from $(want)")
    rows = ParamRow[]
    seen = Set{Symbol}()
    for f in raw
        id = Symbol(strip(f[1]))
        id in seen && error("parameters.csv: duplicate id $id")
        push!(seen, id)
        Base.isidentifier(id) || error("parameters.csv: id $id is not a valid identifier")
        status = strip(f[9])
        status in STATUS_VOCAB || error("parameters.csv: row $id has unknown status '$status'")
        val = tryparse(Float64, strip(f[4]))
        (val === nothing || !isfinite(val)) && error("parameters.csv: row $id has a non-numeric value '$(f[4])'")
        push!(rows, ParamRow(id, strip(f[2]), f[3], val, f[5], f[6], f[7], f[8], status, strip(f[10]), f[11]))
    end
    ovr = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in overrides)
    for (k, v) in ovr
        r = findfirst(x -> x.id == k, rows)
        r === nothing && error("override of unknown parameter $k")
        (rows[r].group == "numerics" || k in values(NUMERICS_SWITCH_ROWS)) ||
            error("override of $k refused: only rows of the numerics group (or of the guide's numerics switches) may be " *
                  "overridden by a run file (group of $k: $(rows[r].group))")
        isfinite(v) || error("override of $k is not finite")
    end
    ids = Tuple(r.id for r in rows)
    vals = Tuple(get(ovr, r.id, r.value) for r in rows)
    return Params(NamedTuple{ids}(vals), rows, params_sha256(datadir), ovr, String(datadir))
end

"Number of rows per provenance status (in the order of STATUS_VOCAB)."
function status_counts(P::Params)
    return [(s, count(r -> r.status == s, P.rows)) for s in STATUS_VOCAB]
end

function print_status_counts(io::IO, P::Params)
    @printf(io, "parameters: %d rows (data/parameters.csv), sha256 %s\n", length(P.rows), P.sha256)
    for (s, n) in status_counts(P)
        @printf(io, "  %-32s %4d\n", s, n)
    end
    isempty(P.overrides) || println(io, "  numerics overrides of the run file: ", P.overrides)
    return nothing
end

"Parameter row by id (with provenance)."
param_row(P::Params, id::Symbol) = (k = findfirst(r -> r.id == id, P.rows); k === nothing && error("no row $id"); P.rows[k])

# ------------------------------------------------------------------------------------------------------------------------
# Switch registry (guide §14). Every default is the reference's choice (decision 1). REACTIONS and ENERGY have no default:
# every run file from Stage 2 on states both, and the driver refuses one that does not.

const SWITCH_REGISTRY = (
    REACTIONS          = (values = (:off, :on),                 default = :required, from_stage = 2),
    ENERGY             = (values = (:frozen, :solve),           default = :required, from_stage = 2),
    CONVECTION         = (values = (:vanalbada, :upwind1),      default = :vanalbada, from_stage = 2),
    WALL_TREATMENT     = (values = (:wallfunction, :integrate), default = :wallfunction, from_stage = 1),
    WF_FORM            = (values = (:blended, :log),            default = :blended, from_stage = 1),
    F_BETA             = (values = (:on, :off),                 default = :on, from_stage = 1),
    F_BETA_STAR        = (values = (:on, :off),                 default = :on, from_stage = 1),
    CHI_W_TENSOR       = (values = (:S, :Shat),                 default = :S, from_stage = 2),
    # 2026-11-29 (Researcher B: try the 2006 k-ω on the cold jet): Wilcox's 2006 k-ω (S20, Eqs. (4)–(13)): σ* = 3/5, β₀ = 0.0708,
    # f_β = (1 + 85χ_ω)/(1 + 100χ_ω) with χ_ω on Ŝ, no f_β*, cross diffusion σ_d (ρ/ω) ∇k·∇ω, the stress limiter C_lim = 7/8
    TURB_MODEL         = (values = (:wilcox1998, :wilcox2006),  default = :wilcox1998, from_stage = 1),
    TAU_T              = (values = (:beta_star, :beta0_star),   default = :beta_star, from_stage = 3),
    TKE_IN_STRESS      = (values = (:on, :off),                 default = :on, from_stage = 2),
    # :sensitivity (Stage 5b, case B): the constant rows ScT_sens, PrT_sens; :constant keeps ScT_inf, PrT_inf (0.85)
    SCT_MODEL          = (values = (:kays_crawford, :constant, :sensitivity), default = :kays_crawford, from_stage = 2),
    PRT_MODEL          = (values = (:kays_crawford, :constant, :sensitivity), default = :kays_crawford, from_stage = 4),
    ENTHALPY_DIFFUSION = (values = (:on, :off),                 default = :on, from_stage = 4),
    VISC_DISS          = (values = (:on, :off),                 default = :on, from_stage = 4),
    RATE_REG           = (values = (:off, :damp),               default = :off, from_stage = 3),
    COFLOW_O2          = (values = (:reference, :air),          default = :reference, from_stage = 2),
    COFLOW_SEEDS       = (values = (:on, :off),                 default = :on, from_stage = 2),
    MU_MODEL           = (values = (:constant, :fuel_value),    default = :constant, from_stage = 1),   # :mixture not built (O-18)
    LAMBDA_MODEL       = (values = (:constant,),                default = :constant, from_stage = 4),   # :mixture not built
    RADIATION          = (values = (:off,),                     default = :off, from_stage = 5),        # not built (O-18)
    CHEMISTRY          = (values = (:complete,),                default = :complete, from_stage = 5),   # not built (O-18)
    PROPS_CP           = (values = (:nasa, :comsol_ratio),      default = :nasa, from_stage = 0),
    SHEAR_FACE_MEAN    = (values = (:arithmetic, :harmonic),    default = :arithmetic, from_stage = 1),   # Stage-1 gate, item 1 (F1-4)
    SPECIES_VAR        = (values = (:y, :log),                  default = :by_stage, from_stage = 2),     # F2-8 (Researcher B, 22:1x): Y in Stage 2, ℓ = ln Y from Stage 3 (§3.6)
    TRACE_UPDATE       = (values = (:log, :log1p),              default = :log, from_stage = 2),          # F2-4 (a path device for SPECIES_VAR = :log; off)
    OUTLET_SCALAR      = (values = (:split, :blend),            default = :split, from_stage = 2),        # F2-5: outlet convective flux of k, ω, Y (§6.6)
    LOCAL_DTAU         = (values = (:guide, :factors, :factors_start), default = :guide, from_stage = 2), # F2-6: per-cell Δτ factors (a path device; off); :factors_start: from the correction at the step's start state only (F2-6 before its Stage-4 adjustment)
    SPECIES_NORM       = (values = (:guide, :yequiv),           default = :guide, from_stage = 2),        # F3-1: the kernel's weights of the ℓ species
    DTAU_SOURCE        = (values = (:guide, :kgrowth, :kgrowth_relax), default = :guide, from_stage = 2), # F2-6b: k growth rate in Δτ; F3-4: relaxed with μ (path devices; off)
    CFL_GROWTH         = (values = (:ser, :easy),               default = :ser, from_stage = 2),          # F3-5: CFL growth on easy pseudo-steps (a path device; off)
    MERIT_SCALE        = (values = (:row, :massflux),           default = :row, from_stage = 2),          # F3-3: species rows of the SER merit on the mass-flux scale (a path device; off)
    DTAU_INFLOW        = (values = (:off, :on),                 default = :off, from_stage = 2),          # O-35: the inflow in the local Δτ (a path device; off)
    INLET_RAMP         = (values = (:off, :on),                 default = :off, from_stage = 2),          # O-35: the inlet velocities ramped over the first pseudo-steps from rest (a path device; off)
    PTC_STEP           = (values = (:converged, :linear_clip, :segregated), default = :converged, from_stage = 2),    # O-35: one linearised step per pseudo-step, each unknown clipped to its own guard limit, no rejection (a path device; off)
)

"Numerics switches of the registry and the parameter rows that carry them (overridable by [numerics] in a run file)."
const NUMERICS_SWITCH_ROWS = (SMOOTHMIN_N = :smoothmin_n, UPWIND_EPS = :upwind_eps, LIMITER_EPS = :limiter_eps,
                              FBETA_EPS = :fbeta_eps, GAMMA_PEN = :gamma_pen, OMEGA_WALL_FACTOR = :omega_wall_factor)

"""
    resolve_switches(stage, given::AbstractDict) -> NamedTuple

Every registry switch with its value: the given value (validated) or the default. For stage ≥ 2, REACTIONS and ENERGY must be
given; below stage 2 they do not apply (`:not_applicable`). Unknown switch names are refused.
"""
function resolve_switches(stage::Integer, given::AbstractDict)
    for k in keys(given)
        Symbol(k) in keys(SWITCH_REGISTRY) || error("unknown switch $k (registry: $(keys(SWITCH_REGISTRY)))")
    end
    vals = Symbol[]
    for (name, spec) in pairs(SWITCH_REGISTRY)
        g = get(given, String(name), nothing)
        if g === nothing && spec.default === :by_stage          # SPECIES_VAR: :y in Stage 2, :log from Stage 3 (F2-8)
            push!(vals, stage <= 2 ? :y : :log)
        elseif g === nothing
            if spec.default === :required
                stage >= spec.from_stage && error("run file must state switch $name for stage $stage (no default; guide §14)")
                push!(vals, :not_applicable)
            else
                push!(vals, spec.default)
            end
        else
            v = Symbol(g)
            v in spec.values || error("switch $name = $v is not one of $(spec.values) (values not built are refused)")
            push!(vals, v)
        end
    end
    return NamedTuple{keys(SWITCH_REGISTRY)}(Tuple(vals))
end

struct RunConfig
    path::String
    text::String
    stage::Int
    mesh::String
    name::String
    switches::NamedTuple
    numerics::Dict{Symbol,Float64}
    initial::Dict{String,Any}
    ptc::Dict{String,Any}
    stage_table::Dict{String,Any}     # the [stage<N>] table of stage-specific settings, if any
    solver::Dict{String,Any}          # the [solver] table: `linear` = "umfpack" (default) or "pardiso" (src/linsolve.jl)
end

const _RUN_KEYS = ("stage", "mesh", "name", "switches", "numerics", "initial", "ptc", "solver")

"""
    read_run(path) -> RunConfig

Reads one run file (guide §14 "Run configuration"); unknown top-level keys are refused, except one table `[stage<N>]` for
the stage's own settings.
"""
function read_run(path::AbstractString)
    text = read(path, String)
    t = TOML.parse(text)
    stage = Int(get(t, "stage", -1))
    stage in 0:5 || error("$path: stage must be 0..5")
    stkey = "stage$(stage)"
    for k in keys(t)
        (k in _RUN_KEYS || k == stkey) || error("$path: unknown key '$k'")
    end
    sw = resolve_switches(stage, get(t, "switches", Dict{String,Any}()))
    num = Dict{Symbol,Float64}()
    for (k, v) in get(t, "numerics", Dict{String,Any}())
        num[Symbol(k)] = Float64(v)
    end
    return RunConfig(String(path), text, stage, String(get(t, "mesh", "")), String(get(t, "name", "default")), sw, num,
                     Dict{String,Any}(get(t, "initial", Dict{String,Any}())), Dict{String,Any}(get(t, "ptc", Dict{String,Any}())),
                     Dict{String,Any}(get(t, stkey, Dict{String,Any}())), Dict{String,Any}(get(t, "solver", Dict{String,Any}())))
end

function print_switches(io::IO, sw::NamedTuple)
    println(io, "switches:")
    for (k, v) in pairs(sw)
        @printf(io, "  %-20s %s\n", k, v)
    end
end
