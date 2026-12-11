#!/usr/bin/env python3
"""Derived quantities the guide quotes, computed from data/ (never typed by hand).

Every number the implementation guide labels "derived" comes from this script, so
a change of a parameter changes the guide's numbers in one place. Inputs are
data/parameters.csv, data/tables/*.csv, data/geometry_domains.csv and the decoded
COMSOL probe table. Output: data/derived_quantities.csv (quantity, value, unit,
formula) and a plot of the tables (docs/figures/tables_overview.png).

Usage:
    python3 scripts/derived_quantities.py data docs/figures
Needs numpy, scipy, matplotlib.
"""
import csv
import math
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

F = 96485.33212  # C/mol (CODATA 2018 exact value of N_A e)
R = 8.314462618  # J/(mol K) (CODATA 2018)


def read_csv(path):
    with open(path) as f:
        rows = [r for r in csv.reader(l for l in f if not l.startswith("#"))]
    return rows[0], rows[1:]


def params(data):
    h, rows = read_csv(os.path.join(data, "parameters.csv"))
    i_name, i_si = h.index("comsol_name"), h.index("value_SI")
    i_id = h.index("id")
    out = {}
    for r in rows:
        key = r[i_id]
        try:
            out[key] = float(r[i_si])
        except ValueError:
            out[key] = r[h.index("expression_in_mph")]
    return out


def table(data, name):
    _, rows = read_csv(os.path.join(data, "tables", name))
    a = np.array([[float(x) for x in r] for r in rows])
    return a[:, 0], a[:, 1]


def main():
    data, figdir = sys.argv[1], sys.argv[2]
    os.makedirs(figdir, exist_ok=True)
    p = params(data)
    g = lambda k: p["P." + k]
    out = []

    def add(q, v, unit, formula):
        out.append((q, f"{v:.6g}" if isinstance(v, float) else v, unit, formula))

    eps_s_n, eps_s_p = g("epss_neg"), g("epss_pos")
    eps_l_n, eps_l_p = g("epsl_neg"), g("epsl_pos")
    rn, rp = g("rp_neg"), g("rp_pos")
    b = g("brugg")
    add("a_v negative", 3 * eps_s_n / rn, "1/m", "3 eps_s/r_p")
    add("a_v positive", 3 * eps_s_p / rp, "1/m", "3 eps_s/r_p")
    add("kappa_eff/kappa negative", eps_l_n ** b, "1", "eps_l^brugg")
    add("kappa_eff/kappa positive", eps_l_p ** b, "1", "eps_l^brugg")
    add("kappa_eff/kappa separator (COMSOL Bruggeman option)", 0.4 ** 1.5, "1", "eps_l^1.5, documented in the BDM User's Guide 6.4 pp. 251-252 (A4)")
    D = p["mat4/def:diffusion"]
    add("particle diffusion time negative", rn ** 2 / g("Ds_neg"), "s", "r_p^2/D_s")
    add("particle diffusion time positive", rp ** 2 / g("Ds_pos"), "s", "r_p^2/D_s")
    add("electrolyte diffusion time across negative", eps_l_n * g("L_neg") ** 2 / (D * eps_l_n ** b), "s", "eps L^2/(D eps^brugg)")
    add("electrolyte diffusion time across positive", eps_l_p * g("L_pos") ** 2 / (D * eps_l_p ** b), "s", "eps L^2/(D eps^brugg)")
    # capacity per area and 1C current density (one positive coating)
    q_vol = 21190 * (0.9 - 0.01) * F * eps_s_p
    add("capacity density used by Qcell", q_vol, "C/m^3", "21190 mol/m^3 x (0.9-0.01) x F x eps_s,pos (expression of Qcell)")
    add("1C current density per positive coating", q_vol * g("L_pos") / 3600, "A/m^2", "q_vol L_pos/3600 s")
    # geometry: volumes from the decoded mesh
    h, rows = read_csv(os.path.join(data, "geometry_domains.csv"))
    vol = {}
    for r in rows:
        vol[r[1]] = vol.get(r[1], 0.0) + float(r[4])
    add("positive electrode volume (all domains)", vol["pos"], "m^3", "sum over role pos")
    add("positive coating area (all domains, one-sided sum)", vol["pos"] / g("L_pos"), "m^2", "V_pos/L_pos")
    v_int3 = 1.1461275859999937e-4  # m^3, sum of the 374 intop3 domains in geometry_domains.csv (scripts/build_data.py check)
    add("Qcell/3600 with intop3 volume 1.1461e-4 m^3", v_int3 * q_vol / 3600, "A", "1C current; slide 12 '~17 A'")
    add("paired positive-coating area A_pos (intop3 volume / L_pos)", v_int3 / g("L_pos"), "m^2", "V_intop3/L_pos")
    add("1C current density on A_pos", v_int3 * q_vol / 3600 / (v_int3 / g("L_pos")), "A/m^2", "I_1C/A_pos")
    # theoretical (full-range) loadings, mol Li per m^2 of one coating
    add("negative full-range loading", g("csmax_neg") * eps_s_n * g("L_neg"), "mol/m^2", "csmax eps_s L")
    add("positive full-range loading", 22860 * eps_s_p * g("L_pos"), "mol/m^2", "cEeqref eps_s L")
    add("initial stoichiometry negative x0", g("cs0_neg") / g("csmax_neg"), "1", "cs0/csmax")
    add("initial stoichiometry positive y0", g("cs0_pos") / 22860, "1", "cs0/cEeqref")
    # initial OCV
    xn, En = table(data, "Eeq_neg.csv")
    xp, Ep = table(data, "Eeq_pos_LMO.csv")
    xd, dEd = table(data, "dEeqdT_pos_LMO.csv")
    sn = CubicSpline(xn, En)
    sp = PchipInterpolator(xp, Ep, extrapolate=False)
    x0 = g("cs0_neg") / g("csmax_neg")
    y0 = g("cs0_pos") / 22860
    # COMSOL "Linear" extrapolation continues the interpolant with its end value and end slope (C1; Reference Manual,
    # Interpolation function); "Piecewise cubic" is the shape-preserving Hermite form (PCHIP); dE/dT is piecewise cubic
    # too (corrected 2026-10-13: the secant slope and linear dE/dT used before gave 4.2108 V)
    slope = float(sp.derivative()(xp[0]))
    Ep0 = Ep[0] + slope * (y0 - xp[0]) if y0 < xp[0] else float(sp(y0))
    dE0 = float(PchipInterpolator(xd, dEd)(y0))
    T0 = p["ht/init1:Tinit"]
    ocv0 = Ep0 + dE0 * (T0 - 298.0) - float(sn(x0))
    add("initial OCV estimate at T0", ocv0, "V", "Eeq_pos(y0) (C1 linear extrapolation below 0.175) + dE/dT(y0, pchip) (T0-298) - Eeq_neg(x0) (cubic spline, not-a-knot); "
        "COMSOL probe at t=0 under load: 4.0786 V")
    # laminate thermal properties of one wound unit
    t = {"sep": 2 * g("L_sep"), "neg": 2 * g("L_neg"), "cu": g("L_neg_cc"), "pos": 2 * g("L_pos"), "al": g("L_pos_cc")}
    k = {"sep": p["ht/solid2:k"], "neg": p["ht/solid3:k"], "pos": p["ht/solid4:k"],
         "cu": p["mat6/def:thermalconductivity"], "al": p["mat5/def:thermalconductivity"]}
    rc = {"sep": p["ht/solid2:rho"] * p["ht/solid2:Cp"], "neg": p["ht/solid3:rho"] * p["ht/solid3:Cp"],
          "pos": p["ht/solid4:rho"] * p["ht/solid4:Cp"],
          "cu": p["mat6/def:density"] * p["mat6/def:heatcapacity"], "al": p["mat5/def:density"] * p["mat5/def:heatcapacity"]}
    L = sum(t.values())
    kpar = sum(k[m] * t[m] for m in t) / L
    kper = L / sum(t[m] / k[m] for m in t)
    rcp = sum(rc[m] * t[m] for m in t) / L
    add("unit thickness check", L, "m", "sum of layer thicknesses (= L_unit)")
    add("laminate k in-plane", kpar, "W/(m K)", "sum k_i t_i / sum t_i")
    add("laminate k through-plane", kper, "W/(m K)", "sum t_i / sum (t_i/k_i)")
    add("laminate anisotropy ratio", kpar / kper, "1", "k_par/k_perp")
    add("laminate rho*cp", rcp, "J/(m^3 K)", "sum rho_i cp_i t_i / sum t_i")
    add("thermal diffusion time across half a roll (Th_roll/2)", (g("Th_roll") / 2) ** 2 * rcp / kper, "s", "(Th/2)^2 rho cp/k_perp")
    # electronic: foil sheet resistances (one foil, per square)
    add("Al foil sheet conductance", p["mat5/def:electricconductivity"] * g("L_pos_cc"), "S (per square)", "sigma t")
    add("Cu foil sheet conductance", p["mat6/def:electricconductivity"] * g("L_neg_cc"), "S (per square)", "sigma t")
    add("Al foil sheet resistance", 1 / (p["mat5/def:electricconductivity"] * g("L_pos_cc")), "ohm/sq", "1/(sigma t)")
    add("Cu foil sheet resistance", 1 / (p["mat6/def:electricconductivity"] * g("L_neg_cc")), "ohm/sq", "1/(sigma t)")
    add("thermal voltage RT0/F", R * T0 / F, "V", "at Tinit")
    # slope of the reference voltage at the end of discharge (two stored points before the 2.8 V crossing)
    _, rows_v = read_csv(os.path.join(data, "comsol_reference", "comsol_cell_voltage_probe.csv"))
    tv_ = np.array([[float(x) for x in r] for r in rows_v])
    i_end = int(np.where(np.isclose(tv_[:, 0], 3059.190514))[0][0])
    add("reference end-of-discharge voltage slope", (tv_[i_end, 1] - tv_[i_end - 1, 1]) / (tv_[i_end, 0] - tv_[i_end - 1, 0]),
        "V/s", "decoded probe table, points at 3008.24 s and 3059.19 s")
    with open(os.path.join(data, "derived_quantities.csv"), "w", newline="") as f:
        f.write("# Derived quantities computed by scripts/derived_quantities.py from data/ (CODATA 2018 F and R).\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["quantity", "value", "unit", "formula"])
        w.writerows(out)
    for r in out:
        print(f"{r[0]:62s} {r[1]:>14s} {r[2]}")

    # overview figure of the tables
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.5))
    xx = np.linspace(xn[0], xn[-1], 300)
    ax[0, 0].plot(xn, En, "o", ms=3, color="k")
    ax[0, 0].plot(xx, sn(xx), color="C0")
    ax[0, 0].set(xlabel="x = c_s/c_s,max (negative)", ylabel="E_eq (V vs Li)", title="Eeq_neg (cubic spline)")
    yy = np.linspace(xp[0], xp[-1], 300)
    ax[0, 1].plot(xp, Ep, "o", ms=3, color="k")
    ax[0, 1].plot(yy, sp(yy), color="C3")
    ax[0, 1].set(xlabel="y = c_s/22860 (LMO)", ylabel="E_eq (V vs Li)", title="Eeq_pos at 298 K (pchip)")
    ax[1, 0].plot(xd, dEd * 1e3, "o-", ms=3, color="C3")
    ax[1, 0].axhline(0, color="0.6", lw=0.8)
    ax[1, 0].set(xlabel="y (LMO)", ylabel="dE_eq/dT (mV/K)", title="LMO entropic coefficient")
    xc, kc = table(data, "electrolyte_conductivity.csv")
    ax[1, 1].plot(xc, kc, "o-", ms=3, color="C2")
    ax[1, 1].set(xlabel="c / 1000 mol m$^{-3}$", ylabel="kappa (S/m)", title="electrolyte conductivity")
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.suptitle("Tables in 3D_prismatic_cell_compact.mph (sources: data/tables/*.csv headers)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "tables_overview.png"), dpi=130)
    # COMSOL reference voltage
    _, rows = read_csv(os.path.join(data, "comsol_reference", "comsol_cell_voltage_probe.csv"))
    tv = np.array([[float(x) for x in r] for r in rows])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(tv[:, 0], tv[:, 1], color="C0", lw=1.4)
    for tt, lab in ((3079.165, "end CC discharge"), (3584.165, "end rest"), (6143.434, "4.2 V: CC to CV"),
                    (7297.849, "I < C/20: end CV"), (7802.849, "end rest")):
        ax.axvline(tt, color="0.6", lw=0.8, ls="--")
        ax.text(tt, 2.85, lab, rotation=90, fontsize=7, va="bottom", ha="right")
    ax.set(xlabel="t (s)", ylabel="E_cell (V)", title="COMSOL reference: cell voltage probe (decoded tabledata1.mphbin)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "comsol_reference_voltage.png"), dpi=130)


if __name__ == "__main__":
    main()
