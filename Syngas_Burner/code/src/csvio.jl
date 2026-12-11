# Minimal CSV reading for the files of data/: '#' comment lines, a header line, comma-separated fields with optional
# double quotes (a quoted field may contain commas; "" inside quotes is a literal quote).

"Split one CSV line into fields, honouring double quotes."
function split_csv_line(line::AbstractString)
    fields = String[]
    buf = IOBuffer()
    inq = false
    chars = collect(line)
    k = 1
    while k <= length(chars)
        ch = chars[k]
        if inq
            if ch == '"'
                if k < length(chars) && chars[k+1] == '"'
                    write(buf, '"'); k += 1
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
                push!(fields, String(take!(buf)))
            else
                write(buf, ch)
            end
        end
        k += 1
    end
    inq && error("unterminated quote in CSV line: $line")
    push!(fields, String(take!(buf)))
    return fields
end

"""
    read_csv(path) -> (header::Vector{String}, rows::Vector{Vector{String}}, comments::Vector{String})

Comment lines start with '#'; blank lines are skipped; every data row must have as many fields as the header.
"""
function read_csv(path::AbstractString)
    comments = String[]
    header = String[]
    rows = Vector{Vector{String}}()
    for (ln, raw) in enumerate(eachline(path))
        line = rstrip(raw, ['\r', '\n'])
        isempty(strip(line)) && continue
        if startswith(line, "#")
            push!(comments, line)
            continue
        end
        f = split_csv_line(line)
        if isempty(header)
            header = String.(strip.(f))
        else
            length(f) == length(header) ||
                error("$(basename(path)) line $ln: $(length(f)) fields, header has $(length(header))")
            push!(rows, f)
        end
    end
    isempty(header) && error("$(path): no header line")
    return header, rows, comments
end

column(header::AbstractVector{<:AbstractString}, name::AbstractString) =
    (k = findfirst(==(name), header); k === nothing && error("column $name not found in $(header)"); k)

"Format a Float64 with 17 significant digits (round-trip exact)."
fmt17(x::Real) = @sprintf("%.17g", x)

"""
    matches_shown(v, shown::AbstractString) -> Bool

True if `v` rounds to the decimal number written in `shown` ("20.21", "0.030", "1.2521e-3", "29363"): |v − shown| is at
most half a unit of the last digit written (plus 1e-12 of it, for the binary representation of the decimal).
"""
function matches_shown(v::Real, shown::AbstractString)
    s = strip(shown)
    sv = parse(Float64, s)
    mant, e10 = occursin(r"[eE]", s) ? (split(s, r"[eE]")[1], parse(Int, split(s, r"[eE]")[2])) : (s, 0)
    nd = occursin(".", mant) ? length(split(mant, ".")[2]) : 0
    half = 0.5 * 10.0^(e10 - nd)
    return abs(v - sv) <= half * (1 + 1e-12)
end

"One CSV field: floats with 17 significant digits; a field containing a comma or a quote is quoted (RFC 4180)."
function csvfield(x)
    s = x isa AbstractFloat ? fmt17(x) : (x isa Bool ? (x ? "true" : "false") : string(x))
    return (occursin(',', s) || occursin('"', s)) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s
end

"Write a CSV file: optional '#' comment lines, a header, rows of values."
function write_csv(path::AbstractString, header::Vector{String}, rows; comments::Vector{String} = String[])
    mkpath(dirname(path))
    open(path, "w") do io
        for c in comments
            println(io, "# ", c)
        end
        println(io, join(csvfield.(header), ","))
        for r in rows
            println(io, join([csvfield(x) for x in r], ","))
        end
    end
    return path
end
