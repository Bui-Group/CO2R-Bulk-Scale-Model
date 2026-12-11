# G3.1: compare two dumps of scripts/g31_dump.jl bit for bit.   julia scripts/g31_compare.jl <a.bin> <b.bin> <label>
function rd(fn)
    open(fn) do f
        n = read(f, Int64); F = Vector{Float64}(undef, n); read!(f, F)
        m = read(f, Int64); cp = Vector{Int64}(undef, m); read!(f, cp)
        z = read(f, Int64); rv = Vector{Int64}(undef, z); read!(f, rv); nz = Vector{Float64}(undef, z); read!(f, nz)
        return F, cp, rv, nz
    end
end
a = rd(ARGS[1]); b = rd(ARGS[2])
same = a[1] == b[1] && a[2] == b[2] && a[3] == b[3] && a[4] == b[4]
dF = length(a[1]) == length(b[1]) ? maximum(abs.(a[1] .- b[1])) : NaN
println("G3.1 $(ARGS[3]): residual ", a[1] == b[1] ? "bit-identical" : "differs (max |ΔF| $dF)", "; Jacobian ",
        (a[2] == b[2] && a[3] == b[3]) ? (a[4] == b[4] ? "bit-identical" : "same pattern, values differ") : "pattern differs",
        "; result ", same ? "pass" : "FAIL")
