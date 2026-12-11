# Diagnostic (G3.1): where the residual with REACTIONS = :on, θ_r = 0 differs from REACTIONS = :off on M0 (log form of the
# cached Stage-2 M0/default state), and stage 2 against stage 3 switch resolution with reactions off.
using SyngasJet
using SyngasJet: residual!, load_state, lY_idx, decode_str
P = read_parameters()
u, _ = load_state(joinpath(ARGS[1], "steady.bin"))
mk(stage, kv) = JetProblem(P, "M0", resolve_switches(stage, Dict{String,Any}("ENERGY" => "frozen", kv...)))
j2 = mk(2, ["REACTIONS" => "off", "SPECIES_VAR" => "log"]); j3o = mk(3, ["REACTIONS" => "off"]); j3r = mk(3, ["REACTIONS" => "on"])
for c in 1:j2.nc, q in 1:NSOLVED
    k = lY_idx(j2.ly, c, q); u[k] = log(max(u[k], P.Y_trace))
end
j3r.theta_r = 0.0
F2 = zeros(j2.ly.N); F3o = zeros(j2.ly.N); F3r = zeros(j2.ly.N)
residual!(j2, F2, u; pseudo = false); residual!(j3o, F3o, u; pseudo = false); residual!(j3r, F3r, u; pseudo = false)
for (lab, A, B, jp) in (("stage 2 off vs stage 3 off", F2, F3o, j2), ("stage 3 off vs stage 3 on θ_r = 0", F3o, F3r, j2))
    d = abs.(A .- B); k = argmax(d)
    println(lab, ": identical ", A == B, "; max |Δ| ", d[k], " at ", decode_str(jp, k), "; differing entries ", count(>(0), d))
end
for (k, v) in pairs(j3r.sw)
    v == getproperty(j2.sw, k) || println("switch ", k, ": stage-2 ", getproperty(j2.sw, k), ", stage-3 ", v)
end
println("edm ", j3r.edm)
