# Index conventions only (guide, "Conventions used throughout"). No numbers: R, R_NASA and every other constant come from
# data/parameters.csv (rows R_gas, R_NASA, …), the tables from data/tables/.

"Species order of every composition vector: CO, O₂, CO₂, H₂, H₂O, N₂ (N₂ is the closure species)."
const SPECIES = (:CO, :O2, :CO2, :H2, :H2O, :N2)
const NSPECIES = length(SPECIES)
"The five solved species (their logarithms are unknowns); N₂ = 1 − Σ of these."
const NSOLVED = NSPECIES - 1
const I_CO, I_O2, I_CO2, I_H2, I_H2O, I_N2 = 1, 2, 3, 4, 5, 6

"Element order of every element vector."
const ELEMENTS = (:C, :H, :O, :N)
const NELEMENTS = length(ELEMENTS)
const E_C, E_H, E_O, E_N = 1, 2, 3, 4

species_index(s::Symbol) = (k = findfirst(==(s), SPECIES); k === nothing && error("unknown species $s"); k)
element_index(e::Symbol) = (k = findfirst(==(e), ELEMENTS); k === nothing && error("unknown element $e"); k)
