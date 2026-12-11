# Compare two cached states of the same case and mesh (reproducibility of a march): the largest absolute and relative
# difference over the unknowns, and whether they are bit-identical.
using SyngasJet
a, ha = load_state(ARGS[1]); b, hb = load_state(ARGS[2])
println("A: $(ARGS[1]) (N $(ha.N), mesh $(ha.mesh_id), step $(ha.ptc_step))")
println("B: $(ARGS[2]) (N $(hb.N), mesh $(hb.mesh_id), step $(hb.ptc_step))")
ha.N == hb.N && ha.mesh_id == hb.mesh_id || error("different layouts")
d = abs.(a .- b)
println("bit-identical: ", a == b, "; max |Δ| ", maximum(d), "; max |Δ|/max(|a|, 1) ", maximum(d ./ max.(abs.(a), 1.0)))
