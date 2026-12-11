# Parameter reader: data/parameters.csv (the reference's values with provenance) and data/register_alternatives.csv
# (the primary sources' values where the reference differs; read only when a switch selects them).
# One source of truth: no physical value is typed into the code (CLAUDE.md).

const REPO = normpath(joinpath(@__DIR__, ".."))
datapath(parts...) = joinpath(REPO, "data", parts...)

"Split one CSV line (RFC 4180 quotes, doubled quotes inside)."
function csv_split(line::AbstractString)
    out = String[]; buf = IOBuffer(); inq = false; i = firstindex(line)
    while i <= lastindex(line)
        ch = line[i]
        if inq
            if ch == '"'
                nx = nextind(line, i)
                if nx <= lastindex(line) && line[nx] == '"'
                    write(buf, '"'); i = nx
                else
                    inq = false
                end
            else
                write(buf, ch)
            end
        else
            if ch == '"'
                inq = true
            elseif ch == ','
                push!(out, String(take!(buf)))
            else
                write(buf, ch)
            end
        end
        i = nextind(line, i)
    end
    push!(out, String(take!(buf)))
    return out
end

"Read a commented CSV (lines starting with # skipped): header and rows as Dicts."
function read_csv_dicts(path::AbstractString)
    lines = [l for l in eachline(path) if !isempty(strip(l)) && !startswith(l, "#")]
    hdr = csv_split(lines[1])
    rows = Dict{String,String}[]
    for l in lines[2:end]
        f = csv_split(l)
        length(f) == length(hdr) || error("$(path): $(length(f)) fields, header has $(length(hdr)): $l")
        push!(rows, Dict(zip(hdr, f)))
    end
    return hdr, rows
end

struct ParamTable
    rows::Dict{String,Dict{String,String}}
    alt::Dict{String,Dict{String,String}}
end

function load_param_table()
    _, rows = read_csv_dicts(datapath("parameters.csv"))
    _, alt = read_csv_dicts(datapath("register_alternatives.csv"))
    return ParamTable(Dict(r["id"] => r for r in rows), Dict(r["id"] => r for r in alt))
end

"Numeric SI value of a parameter row (error if the row has no plain number)."
function pval(pt::ParamTable, id::AbstractString)
    haskey(pt.rows, id) || error("parameter $id not in data/parameters.csv")
    s = strip(pt.rows[id]["value_SI"])
    isempty(s) && error("parameter $id has no numeric value_SI (expression: $(pt.rows[id]["expression_in_mph"]))")
    return parse(Float64, s)
end
pexpr(pt::ParamTable, id::AbstractString) = pt.rows[id]["expression_in_mph"]
pstatus(pt::ParamTable, id::AbstractString) = pt.rows[id]["status"]
function aval(pt::ParamTable, id::AbstractString)
    haskey(pt.alt, id) || error("alternative $id not in data/register_alternatives.csv")
    return parse(Float64, strip(pt.alt[id]["value_SI"]))
end

"""The two numbers in the Qcell expression `intop3(21190[mol/m^3]*(0.9 - 0.01))*F_const*epss_pos`:
returns (c_cap, Δsoc) = (21190, 0.89). Parsed, not typed, so the CSV stays the only source."""
function qcell_numbers(pt::ParamTable)
    e = pexpr(pt, "report:Qcell_21190")
    m = match(r"intop3\(\s*([0-9.eE+-]+)\[mol/m\^3\]\s*\*\s*\(\s*([0-9.eE+-]+)\s*-\s*([0-9.eE+-]+)\s*\)\s*\)", e)
    m === nothing && error("cannot parse the Qcell expression: $e")
    return parse(Float64, m[1]), parse(Float64, m[2]) - parse(Float64, m[3])
end

"Element count of the reference's particle mesh and the kinetic window (settings rows)."
nel_particle(pt::ParamTable, el::Symbol) = round(Int, pval(pt, el === :neg ? "liion2/pce1/pin1:Nel" : "liion2/pce2/pin1:Nel"))

"""Provenance count of data/parameters.csv: rows per status class (Stage-0 gate)."""
function provenance_count(pt::ParamTable)
    cnt = Dict{String,Int}()
    for (_, r) in pt.rows
        s = r["status"]
        key = startswith(s, "verified") ? (occursin("DIFFERS", s) ? "verified, DIFFERS (model kept)" : "verified") :
              occursin("sourced to the reference model", s) ? "sourced to the reference model" :
              occursin("NOT yet opened", s) ? "primary source NOT yet opened" : s
        cnt[key] = get(cnt, key, 0) + 1
    end
    return cnt
end
