# Readers for the TNF flame A data (data/flameA/*.csv, converted from the TNF archives; guide §8.4): z_exp (distance from the
# nozzle exit) → model z = L_p + z_exp; signed r (both sides of the axis kept); the statistic labelled (the scalars are Favre
# means, the LDV velocities Reynolds means; hazard 8: never compare them as if identical without saying so).

struct FlameAFile
    name::String                 # file name without extension
    kind::Symbol                 # :favre_centerline, :favre_radial, :ldv_radial, :ldv_axial
    statistic::Symbol            # :favre or :reynolds
    station_D::Float64           # nominal station z_exp/D of a radial file (NaN otherwise)
    columns::Vector{String}
    data::Matrix{Float64}        # rows × columns, as in the file
    z_exp::Vector{Float64}       # m, from the nozzle exit
    z::Vector{Float64}           # m, model coordinate
    r::Vector{Float64}           # m, signed
    comments::Vector{String}
end

function parse_value(s::AbstractString)
    v = tryparse(Float64, strip(s))
    v === nothing && error("flame A data: non-numeric field '$s'")
    return v
end

"""
    read_flameA(P; dir = joinpath(P.datadir, "flameA")) -> Vector{FlameAFile}

Every file of data/flameA: favre_centerline (first column z_mm: axial distance from the exit, not a radius), favre_radial_dNN
(signed r_mm at the station NN D), ldv_dNN and ldv_axial (signed x and axial z in mm from the exit).
"""
function read_flameA(P::Params; dir::AbstractString = joinpath(P.datadir, "flameA"))
    out = FlameAFile[]
    D = P.D; Lp = P.Lpipe
    for fn in sort(filter(f -> endswith(f, ".csv"), readdir(dir)))
        name = splitext(fn)[1]
        header, rows, comments = read_csv(joinpath(dir, fn))
        data = [parse_value(rows[r][c]) for r in eachindex(rows), c in eachindex(header)]
        n = length(rows)
        if name == "favre_centerline"
            kind, stat, st = :favre_centerline, :favre, NaN
            zexp = data[:, column(header, "z_mm")] .* MM_TO_M
            r = zeros(n)
        elseif startswith(name, "favre_radial_d")
            kind, stat = :favre_radial, :favre
            st = parse(Float64, name[length("favre_radial_d")+1:end])
            zexp = fill(st * D, n)
            r = data[:, column(header, "r_mm")] .* MM_TO_M
        elseif name == "ldv_axial"
            kind, stat, st = :ldv_axial, :reynolds, NaN
            zexp = data[:, column(header, "z")] .* MM_TO_M
            r = data[:, column(header, "x")] .* MM_TO_M
        elseif startswith(name, "ldv_d")
            kind, stat = :ldv_radial, :reynolds
            st = parse(Float64, name[length("ldv_d")+1:end])
            zexp = data[:, column(header, "z")] .* MM_TO_M
            r = data[:, column(header, "x")] .* MM_TO_M
        else
            error("flame A data: unknown file $fn")
        end
        push!(out, FlameAFile(name, kind, stat, st, header, data, zexp, Lp .+ zexp, r, comments))
    end
    return out
end
