# Verification helpers (guide §15.4, §19): the COMSOL re-solve exports (read at the verification gates only; COMSOL's u is
# radial and w axial), the two-level Richardson estimate of the agreement budget, the observed order of three levels.

"""
    read_comsol_export(path) -> (names::Vector{String}, data::Matrix{Float64})

A COMSOL text export: '%' header lines, the last of which names the columns (separated by two or more spaces), then
whitespace-separated rows.
"""
function read_comsol_export(path::AbstractString)
    hdr = ""
    rows = Vector{Vector{Float64}}()
    for line in eachline(path)
        if startswith(line, "%")
            hdr = line
        elseif !isempty(strip(line))
            push!(rows, parse.(Float64, split(strip(line))))
        end
    end
    names = String.(split(strip(hdr[2:end]), r"\s{2,}"))
    length(names) == length(rows[1]) || error("$(path): $(length(names)) column names for $(length(rows[1])) columns")
    return names, permutedims(reduce(hcat, rows))
end

comsol_col(names::Vector{String}, prefix::AbstractString) =
    (k = findfirst(n -> n == prefix || startswith(n, prefix * " "), names); k === nothing && error("column $prefix not in $names"); k)

"""
Two-level Richardson estimate (guide §15.4, §19.5): y∞ = y₂ + (y₂ − y₁)/(r^p − 1) and E = |y₂ − y₁|/(r^p − 1), y₁ coarse,
y₂ fine, r the refinement ratio.
"""
richardson2(y1, y2, r, p) = (yinf = y2 + (y2 - y1) / (r^p - 1), E = abs(y2 - y1) / (r^p - 1))

"""
Observed order from three levels with unequal ratios (Celik et al. 2008, S22, NOT yet opened: the fixed-point form
p = |ln|ε₃₂/ε₂₁| + q(p)|/ln r₂₁, q(p) = ln((r₂₁^p − s)/(r₃₂^p − s)), s = sign(ε₃₂/ε₂₁)); y₁ fine, y₂ medium, y₃ coarse,
r₂₁ = h₂/h₁, r₃₂ = h₃/h₂. Returns NaN when the differences do not shrink on refinement (|ε₃₂| ≤ |ε₂₁|) or the
iteration fails.
"""
function observed_order(y1, y2, y3, r21, r32)
    e21 = y2 - y1; e32 = y3 - y2
    (e21 == 0 || e32 == 0) && return NaN
    abs(e32) <= abs(e21) && return NaN          # the differences do not shrink on refinement: no order is defined
    s = sign(e32 / e21)
    p = log(abs(e32 / e21)) / log(r21)
    for _ in 1:200
        qv = (r21^p - s) / (r32^p - s)
        qv <= 0 && return NaN
        pn = abs(log(abs(e32 / e21)) + log(qv)) / log(r21)
        abs(pn - p) < 1e-12 && return pn
        p = pn
    end
    return NaN
end
