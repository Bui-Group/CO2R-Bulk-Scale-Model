# Diagnostic (Stage 3, §11.10-5 spot check): is the AD–central-difference mismatch of a column at the converged M0 state an
# AD error or round-off in the central difference? For the named columns: Y of the cell's species, the column's largest
# entry against the largest steady-residual term magnitude it touches, and the relative mismatch for h = 1e-8 … 1e-1 (an AD
# error is h-independent at small h; round-off falls as 1/h, truncation grows as h²).
# Usage: ad_column_s3.jl <case dir> <unknown name> <i> <j> [<unknown> <i> <j> …]
using SyngasJet, Printf, TOML, SparseArrays
using SyngasJet: residual!, load_state, lY_idx, lk_idx, p_idx, decode_str, NSOLVED, SPECIES
P = read_parameters()
d = ARGS[1]; man = TOML.parsefile(joinpath(d, "MANIFEST.toml"))
sw = resolve_switches(3, Dict{String,Any}(k => v for (k, v) in man["switches"] if v != "not_applicable"))
jp = JetProblem(P, "M0", sw); jp.jac = SparseADJacobian(jp)
u, _ = load_state(joinpath(d, "steady.bin")); N = jp.ly.N
J = jp.jac(u)
F0 = zeros(N); G0 = zeros(N); residual!(jp, F0, u; gross = G0, pseudo = false)
f!(F, x) = residual!(jp, F, x; pseudo = false)
for a in 2:3:length(ARGS)
    nm = ARGS[a]; i = parse(Int, ARGS[a+1]); j = parse(Int, ARGS[a+2]); c = jp.cid[i, j]
    k = startswith(nm, "lY_") ? lY_idx(jp.ly, c, findfirst(==(Symbol(nm[4:end])), SPECIES)) : nm == "lk" ? lk_idx(jp.ly, c) : p_idx(jp.ly, c)
    Jk = J[:, k]; rows = findall(!iszero, Jk)
    @printf("\ncolumn %s: u %.4g; Y in the cell: %s\n", decode_str(jp, k), u[k],
            join([@sprintf("%s %.2e", SPECIES[q], exp(u[lY_idx(jp.ly, c, q)])) for q in 1:NSOLVED], " "))
    @printf("  largest column entry %.3e; largest gross term of the rows it touches %.3e (ratio %.1e)\n", maximum(abs, Jk),
            maximum(G0[rows]), maximum(abs, Jk) / maximum(G0[rows]))
    for h in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
        up = copy(u); Fp = zeros(N); Fm = zeros(N)
        up[k] = u[k] + h; f!(Fp, up); up[k] = u[k] - h; f!(Fm, up)
        cd = (Fp .- Fm) ./ (2h)
        e = maximum(abs.(Jk .- cd)) / maximum(abs, Jk)
        @printf("  h %.0e: max |J − CD| / max |J| = %.2e\n", h, e)
    end
end
