# Diagnostic (operator, 2026-11-19): compare the files typestab_check.jl wrote for two code trees (tags old_<case>, new_<case>):
# bit-for-bit count and largest |difference| of F and of the Jacobian (values, column pointers, row indices).
#   julia compare_dumps.jl <out dir> <case tag>...
using Printf
dir, tags = ARGS[1], ARGS[2:end]
rd(f, T) = (n = filesize(f) ÷ sizeof(T); x = Vector{T}(undef, n); read!(f, x); x)
for t in tags
    for (part, T) in (("F", Float64), ("Jnz", Float64), ("Jcol", Int), ("Jrow", Int))
        a = rd(joinpath(dir, "old_$(t)_$(part).bin"), T); b = rd(joinpath(dir, "new_$(t)_$(part).bin"), T)
        if length(a) != length(b)
            @printf("%-10s %-4s LENGTH DIFFERS %d vs %d\n", t, part, length(a), length(b)); continue
        end
        nd = count(i -> !isequal(a[i], b[i]), eachindex(a))
        md = T === Float64 ? maximum(abs, a .- b; init = 0.0) : 0.0
        @printf("%-10s %-4s n %9d  not bit-identical %d  max|diff| %.3e\n", t, part, length(a), nd, md)
    end
end
