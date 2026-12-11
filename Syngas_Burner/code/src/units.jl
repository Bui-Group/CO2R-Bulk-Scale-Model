# Unit conversions (guide §18), applied when data are read, never inside the residual. These factors are exact unit
# definitions, not model parameters (every model number comes from data/parameters.csv or data/tables/; finding F0-4).

"mm → m"
const MM_TO_M = 1e-3
"g mol⁻¹ → kg mol⁻¹"
const GMOL_TO_KGMOL = 1e-3
"kJ → J"
const KJ_TO_J = 1e3
"standard atmosphere → Pa (definition)"
const ATM_TO_PA = 101325.0
