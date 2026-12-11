"""Derived quantities quoted in SYNGAS_JET_FLAME_IMPLEMENTATION_GUIDE.md (provenance tag "derived").

Usage: python3 -I scripts/derived_quantities.py <repo_dir>
Reads data/tables/nasa9_coefficients.csv, writes data/derived_quantities.csv. Pure Python (no packages), so it runs anywhere.
Written by the guide writer, 2026-10-31. Stage 0 recomputes every row in Julia (src/properties.jl) and must agree to 1e-10.
"""
import sys, os, math, csv

ROOT = sys.argv[1]
R = 8.314462618          # J/(mol K), CODATA 2018: ideal-gas law
R_NASA = 8.314510        # J/(mol K), the gas constant of the NASA fits (NASA/TP-2002-211556 p. 7)
P = 101325.0             # Pa, 1 atm (reference pressure of the model)
D = 4.58e-3; PTH = 0.88e-3; UJET = 76.0; UCF = 0.7; T0 = 292.0; MU = 1.0e-5
SP = ["CO", "O2", "CO2", "H2", "H2O", "N2"]

nasa = {}
for row in csv.reader(l for l in open(os.path.join(ROOT, "data/tables/nasa9_coefficients.csv")) if not l.startswith("#")):
    if row[0] == "species":
        continue
    s = row[0]
    nasa.setdefault(s, []).append([float(v) for v in row[1:12]] + [float(row[12])])
M = {s: nasa[s][0][11] * 1e-3 for s in SP}            # kg/mol

def coef(s, T):
    lo, hi = nasa[s]
    return lo if T < 1000.0 else hi

def cp_mol(s, T):
    c = coef(s, T); a = c[2:9]
    return R_NASA * (a[0] / T**2 + a[1] / T + a[2] + a[3] * T + a[4] * T**2 + a[5] * T**3 + a[6] * T**4)

def h_mol(s, T):
    c = coef(s, T); a = c[2:9]; b1 = c[9]
    return R_NASA * T * (-a[0] / T**2 + a[1] * math.log(T) / T + a[2] + a[3] * T / 2 + a[4] * T**2 / 3 + a[5] * T**3 / 4 + a[6] * T**4 / 5 + b1 / T)

def h_mass(Y, T):
    return sum(Y[s] * h_mol(s, T) / M[s] for s in SP)

def cp_mass(Y, T):
    return sum(Y[s] * cp_mol(s, T) / M[s] for s in SP)

def x_to_y(X):
    Mm = sum(X[s] * M[s] for s in SP)
    return {s: X[s] * M[s] / Mm for s in SP}, Mm

def mmix(Y):
    return 1.0 / sum(Y[s] / M[s] for s in SP)

# atomic weights implied by the NASA molecular weights (C from CO2 - O2, O from O2/2, H from H2/2, N from N2/2)
wO = M["O2"] / 2; wH = M["H2"] / 2; wN = M["N2"] / 2; wC = M["CO2"] - M["O2"]
EL = {"CO": {"C": 1, "O": 1}, "O2": {"O": 2}, "CO2": {"C": 1, "O": 2}, "H2": {"H": 2}, "H2O": {"H": 2, "O": 1}, "N2": {"N": 2}}
W = {"C": wC, "H": wH, "O": wO, "N": wN}

def elem(Y, e):
    return sum(Y[s] * EL[s].get(e, 0) * W[e] / M[s] for s in SP)

def bilger_beta(Y):
    return 2 * elem(Y, "C") / wC + elem(Y, "H") / (2 * wH) - elem(Y, "O") / wO

fuelX = {"CO": 0.4, "O2": 0.0, "CO2": 0.0, "H2": 0.3, "H2O": 0.0, "N2": 0.3}
YF, MF = x_to_y(fuelX)

def coflow(yo2, seed=1e-5):
    Y = {"CO": seed, "O2": yo2, "CO2": seed, "H2": seed, "H2O": seed}
    Y["N2"] = 1.0 - sum(Y.values())
    return Y

rows = []
def add(name, val, unit, formula):
    rows.append((name, "%.17g" % val, unit, formula))

add("M_fuel", MF * 1e3, "g/mol", "sum x_i M_i, x = 0.4/0.3/0.3 CO/H2/N2, M_i from NASA TP-2002-211556")
for s in ("CO", "H2", "N2"):
    add("Y_fuel_" + s, YF[s], "1", "x_i M_i / M_fuel")
rhoF = P * MF / (R * T0)
add("rho_fuel_292K", rhoF, "kg/m3", "p M/(R T), p = 101325 Pa, T = 292 K")
for tag, yo2, seed in (("ref", 0.21, 1e-5), ("air", 0.233, 1e-5), ("ref_noseed", 0.21, 0.0)):
    Y = coflow(yo2, seed); Mc = mmix(Y)
    add("M_coflow_" + tag, Mc * 1e3, "g/mol", "1/sum(Y_i/M_i); Y_O2 = %g by mass, seeds %g of CO, CO2, H2, H2O, N2 balance" % (yo2, seed))
    add("rho_coflow_" + tag, P * Mc / (R * T0), "kg/m3", "p M/(R T) at 292 K")
    bF, bO = bilger_beta(YF), bilger_beta(Y)
    zst = (0 - bO) / (bF - bO)
    add("Z_st_" + tag, zst, "1", "Bilger: beta = 2 Y_C/w_C + Y_H/(2 w_H) - Y_O/w_O; Z_st = -beta_ox/(beta_fuel - beta_ox)")
s_O2 = (YF["CO"] / M["CO"] * 0.5 + YF["H2"] / M["H2"] * 0.5) * M["O2"]
add("s_O2", s_O2, "kg O2/kg fuel", "stoichiometric O2 for complete oxidation of the fuel")
A_jet = math.pi * D**2 / 4
add("Q_jet", UJET * A_jet, "m3/s", "U_jet pi D^2/4 (the LDV header gives 0.00125209)")
mdot = rhoF * UJET * A_jet
add("mdot_jet", mdot, "kg/s", "rho_fuel Q_jet")
add("Re_jet_mu_const", rhoF * UJET * D / MU, "1", "rho_fuel U_jet D / mu_mix, mu_mix = 1e-5 Pa s")
add("Re_jet_TNF", UJET * D / 2.083e-5, "1", "U_jet D / nu, nu = 2.083e-5 m2/s (SANDchnDoc11 Table 1 footnote)")
add("mu_fuel_TNF", 2.083e-5 * rhoF, "Pa s", "nu_TNF rho_fuel")
Y0 = coflow(0.21)
mcf = P * mmix(Y0) / (R * T0) * UCF * math.pi * ((50 * D)**2 - (D / 2 + PTH)**2)
add("mdot_coflow_inlet", mcf, "kg/s", "rho_coflow U_cf pi ((50D)^2 - (D/2+Pth)^2)")
# lower heating value of the fuel stream (complete combustion to CO2 and H2O vapour at 298.15 K)
dh_CO = h_mol("CO2", 298.15) - h_mol("CO", 298.15) - 0.5 * h_mol("O2", 298.15)
dh_H2 = h_mol("H2O", 298.15) - h_mol("H2", 298.15) - 0.5 * h_mol("O2", 298.15)
add("dH_r1_298", dh_CO, "J/mol", "CO + 1/2 O2 -> CO2 at 298.15 K (NASA H)")
add("dH_r2_298", dh_H2, "J/mol", "H2 + 1/2 O2 -> H2O(g) at 298.15 K (NASA H)")
LHV = -(YF["CO"] / M["CO"] * dh_CO + YF["H2"] / M["H2"] * dh_H2)
add("LHV_fuel", LHV, "J/kg", "-(Y_CO/M_CO dH_r1 + Y_H2/M_H2 dH_r2)")
add("Q_release_complete", mdot * LHV, "W", "mdot_jet LHV_fuel")

def bs_state(Z, Yox):
    """Burke-Schumann (complete, irreversible) composition at mixture fraction Z: piecewise linear in Z through the
    complete-combustion products at Z_st (guide sec. 4.6). Only valid for the reference two-step chemistry."""
    bF, bO = bilger_beta(YF), bilger_beta(Yox)
    zst = -bO / (bF - bO)
    Ymix = {s: Z * YF[s] + (1 - Z) * Yox[s] for s in SP}
    Yst_mix = {s: zst * YF[s] + (1 - zst) * Yox[s] for s in SP}
    # complete products at Z_st: all CO -> CO2, all H2 -> H2O, O2 -> 0 (exactly, by the definition of Z_st)
    nCO, nH2 = Yst_mix["CO"] / M["CO"], Yst_mix["H2"] / M["H2"]
    Yst = dict(Yst_mix)
    Yst["CO"] = 0.0; Yst["H2"] = 0.0
    Yst["CO2"] = Yst_mix["CO2"] + nCO * M["CO2"]
    Yst["H2O"] = Yst_mix["H2O"] + nH2 * M["H2O"]
    Yst["O2"] = Yst_mix["O2"] - (0.5 * nCO + 0.5 * nH2) * M["O2"]
    if Z <= zst:
        w = Z / zst
        return {s: (1 - w) * Yox[s] + w * Yst[s] for s in SP}, Ymix, Yst
    w = (Z - zst) / (1 - zst)
    return {s: (1 - w) * Yst[s] + w * YF[s] for s in SP}, Ymix, Yst

def T_from_h(Y, h, Tg=2000.0):
    T = Tg
    for _ in range(100):
        f = h_mass(Y, T) - h
        T -= f / cp_mass(Y, T)
        if abs(f) < 1e-13 * abs(h) + 1e-9:
            break
    return T

for tag, yo2 in (("ref", 0.21), ("air", 0.233)):
    Yox = coflow(yo2)
    bF, bO = bilger_beta(YF), bilger_beta(Yox)
    zst = -bO / (bF - bO)
    Ybs, Ymix, Yst = bs_state(zst, Yox)
    add("Y_O2_at_Zst_check_" + tag, Yst["O2"], "1", "O2 left in the complete products at Z_st (must be ~0: checks Z_st)")
    hmix = zst * h_mass(YF, T0) + (1 - zst) * h_mass(Yox, T0)
    Tad = T_from_h(Ybs, hmix)
    add("T_ad_Zst_" + tag, Tad, "K", "h(T_ad, Y_BS(Z_st)) = Z_st h_F(292) + (1-Z_st) h_ox(292); complete combustion, no dissociation")
    best = (0, 0)
    for i in range(1, 2000):
        Z = i / 2000
        Yb, _, _ = bs_state(Z, Yox)
        Tz = T_from_h(Yb, Z * h_mass(YF, T0) + (1 - Z) * h_mass(Yox, T0))
        if Tz > best[1]:
            best = (Z, Tz)
    add("T_BS_max_" + tag, best[1], "K", "max over Z of the Burke-Schumann T(Z) (grid of 2000)")
    add("Z_at_T_BS_max_" + tag, best[0], "1", "argmax of the Burke-Schumann T(Z)")
for s in SP:
    add("cp_%s_300K" % s, cp_mol(s, 300.0), "J/(mol K)", "NASA eq. 1 (compare reference doc Table 2)")
    add("cp_%s_2000K" % s, cp_mol(s, 2000.0), "J/(mol K)", "NASA eq. 1 (compare reference doc Table 2)")
    add("Hf_%s_298K" % s, h_mol(s, 298.15) * 1e-3, "kJ/mol", "NASA eq. 2 at 298.15 K (compare reference doc Table 1)")
f = 0.316 * (rhoF * UJET * D / MU)**-0.25
add("f_Blasius_mu_const", f, "1", "0.316 Re^-1/4 at Re_jet_mu_const")
utau = UJET * math.sqrt(f / 8)
add("u_tau_pipe", utau, "m/s", "U_bulk sqrt(f/8)")
add("nu_over_utau", MU / rhoF / utau, "m", "viscous length nu/u_tau")
q = 4.0; n = 20
w1 = (D / 2) * (q**(1 / (n - 1)) - 1) / (q**(n / (n - 1)) - 1)
add("ref_pipe_first_cell", w1, "m", "smallest of 20 cells across D/2 with exponential ratio 4 (reference Distribution 1, if fine at the wall)")
add("ref_pipe_first_cell_yplus", w1 * utau / (MU / rhoF), "1", "w1 u_tau/nu (first node off the wall)")
# review pass (2026-10-31): the wall cell of our cell-centred meshes sits at half the first cell (guide sec. 6.3, 9.1)
for tag, n in (("M0", 20), ("M0x2", 40), ("M0x4", 80)):
    wn = (D / 2) * (q**(1 / (n - 1)) - 1) / (q**(n / (n - 1)) - 1)
    add("pipe_first_cell_" + tag, wn, "m", "smallest of %d cells across D/2 with ratio 4, fine at the wall (jet block of %s)" % (n, tag))
    add("wall_cell_yplus_" + tag, 0.5 * wn * utau / (MU / rhoF), "1", "(w1/2) u_tau/nu: the wall-cell centre of %s" % tag)
    add("node_yplus_" + tag, wn * utau / (MU / rhoF), "1", "w1 u_tau/nu: the first node of a vertex-based mesh with the same counts (%s)" % tag)
k0 = 1.5 * (0.01 * UCF)**2
add("k_coflow_inlet", k0, "m2/s2", "3/2 (I U)^2, I = 0.01, U = U_cf")
om0 = math.sqrt(k0) / (0.09**0.25 * 0.1 * D)
add("omega_coflow_inlet", om0, "1/s", "k^1/2/(beta0*^(1/4) L_T), L_T = 0.1 D")
add("nuT_over_nu_coflow_inlet", (k0 / om0) / (MU / (P * mmix(Y0) / (R * T0))), "1", "(k/omega)/(mu/rho)")
add("d_eff_cold", D * math.sqrt(rhoF / (P * mmix(Y0) / (R * T0))), "m", "Thring-Newby effective diameter D sqrt(rho_j/rho_inf)")
with open(os.path.join(ROOT, "data/derived_quantities.csv"), "w") as fo:
    fo.write("# Derived quantities (scripts/derived_quantities.py, guide writer, 2026-10-31). Stage 0 recomputes them in Julia.\n")
    fo.write("name,value,unit,formula\n")
    for r_ in rows:
        fo.write(",".join([r_[0], r_[1], r_[2], '"' + r_[3] + '"']) + "\n")
for r_ in rows:
    print("%-28s %-16s %-14s %s" % r_)
