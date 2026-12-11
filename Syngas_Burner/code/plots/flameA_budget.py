"""Flame A diagnosis: the budget, from the tables of items 1-4 (no new number is made here; this script only does the arithmetic).

Temperature. The difference between the model's centerline T peak and flame A's (1919 K at 40 D) is split by a telescoping chain
whose every link is measured separately, so the links add up to the difference exactly:

  T_model,peak - T~_data,peak =  [T_model,peak - T_cs,model(Z_st)]        the model's own mean-composition shortfall (EDM)
                               + [T_cs,model(Z_st) - T_cs,exp(Z_st)]        the model's coflow against the experiment's streams
                               + [T_cs,exp,peak - T_eq,exp,peak]            dissociation (item 2: complete against equilibrium)
                               + [T_eq,exp,peak - max <T|Z>_40D]            the measured flame below adiabatic equilibrium
                               + [max <T|Z>_40D - T~_data,peak]             smearing by Z fluctuations (item 1)
  (cs: complete combustion, the model's state relation; exp: the experiment's streams of SANDchnDoc11 Table 2.)

Flame length. The spreading's worth is estimated by interpolating the flame length linearly between F_BETA on and off with the
fraction of the way from on to off at which flame A's own LDV data sit (centerline u at 50 D, r_1/2 at 50 D): an estimate that
assumes the flame length moves monotonically and linearly with the spreading between the two states (M0, one switch).

    python3 plots/flameA_budget.py <record Stage-4 exports>      writes docs/flameA_diagnosis/budget_K.csv and budget_D.csv
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read  # noqa: E402
from stage5_tables import D  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "flameA_diagnosis")


def rows(path):
    return list(csv.DictReader(ln for ln in open(path) if not ln.startswith("#")))


def main(rec):
    es = {r["coflow"]: r for r in rows(os.path.join(OUT, "equilibrium_summary.csv"))}
    cd = {int(r["station_D"]): r for r in rows(os.path.join(OUT, "conditional.csv"))}
    pk = {r["source"]: r for r in rows(os.path.join(ROOT, "docs", "stage5b", "peaks.csv"))}
    T_data = float(pk["flame A (Favre)"]["Tc_peak_parabola_K"])
    cond = float(cd[40]["T_cond_peak_K"])
    cs_exp, eq_exp = float(es["tnf"]["T_complete_peak_K"]), float(es["tnf"]["T_eq9_peak_K"])
    out = []
    for lab, src, cof in (("record M0x2", "record M0×2", "reference"), ("record M0", "record M0", "reference"),
                          ("A M0x2 (experiment's inputs)", "A M0×2", "air"), ("A M0", "A M0", "air")):
        Tm = float(pk[src]["Tc_peak_parabola_K"]); cs_m = float(es[cof]["T_complete_at_Zst_K"])
        links = [Tm - cs_m, cs_m - cs_exp, cs_exp - eq_exp, eq_exp - cond, cond - T_data]
        assert abs(sum(links) - (Tm - T_data)) < 1e-9
        out.append([lab, f"{Tm:.1f}", f"{T_data:.1f}", f"{Tm - T_data:.1f}"] + [f"{x:.1f}" for x in links])
        print(lab, f"gap {Tm - T_data:.1f} K =", " + ".join(f"({x:.1f})" for x in links))
    with open(os.path.join(OUT, "budget_K.csv"), "w", newline="") as f:
        f.write("# Flame A diagnosis: the telescoping chain of the centerline T peak (plots/flameA_budget.py); the links sum to the gap exactly.\n"
                "# EDM: T_model,peak - T_complete(Z_st) of the model's coflow; coflow: T_complete(Z_st) model - experiment's streams; dissociation:\n"
                "# complete - equilibrium peaks (9 species, experiment's streams); below_equilibrium: equilibrium peak - max <T|Z> at 40 D; smearing:\n"
                "# max <T|Z> at 40 D - the data's axis Favre peak.\n")
        w = csv.writer(f)
        w.writerow(["case", "T_model_peak_K", "T_data_peak_K", "gap_K", "EDM_shortfall_K", "coflow_K", "dissociation_K",
                    "below_equilibrium_K", "smearing_K"])
        w.writerows(out)

    # flame length: the spreading, interpolated between F_BETA on and off at flame A's own LDV values
    ax_on, ax_off = read(os.path.join(rec, "axis_M0_default.csv")), read(os.path.join(rec, "axis_M0_fbeta-off.csv"))
    ldv = read(os.path.join(ROOT, "data", "flameA", "ldv_axial.csv"))
    sp = {(r["flow"], r["mesh/case"], r["source"]): r for r in rows(os.path.join(OUT, "spreading.csv"))}
    Lon = float(pk["record M0"]["z_at_Z_0.295_D"]); Loff = float(pk['record M0, F_BETA = :off (Stage 4)']["z_at_Z_0.295_D"])
    est = []
    for n in (40, 50, 60):
        u_on = np.interp(n * D, ax_on["z_exp_m"], ax_on["u"]); u_off = np.interp(n * D, ax_off["z_exp_m"], ax_off["u"])
        u_d = float(ldv["uz"][np.argmin(np.abs(ldv["z_over_D"] - n))])
        fr = (u_on - u_d) / (u_on - u_off)
        est.append([f"axis u at {n} D", f"{u_on:.2f}", f"{u_off:.2f}", f"{u_d:.2f}", f"{fr:.3f}", f"{fr * (Loff - Lon):.2f}"])
    for n in (40, 50, 60):
        def r12(case):
            r = read(os.path.join(rec, f"radial_{n}D_M0_{case}.csv"))
            from flameA_spreading import crossing_r, UCF
            return crossing_r(r["r_m"], r["u"] - UCF, 0.5 * (r["u"][0] - UCF))
        from flameA_spreading import ldv_halfwidth
        h_on, h_off, h_d = r12("default"), r12("fbeta-off"), ldv_halfwidth(n)[0]
        fr = (h_d - h_on) / (h_off - h_on)
        est.append([f"r_1/2 at {n} D", f"{1e3 * h_on:.2f}", f"{1e3 * h_off:.2f}", f"{1e3 * h_d:.2f}", f"{fr:.3f}", f"{fr * (Loff - Lon):.2f}"])
    for e in est:
        print("spreading's worth from", e[0], ": on", e[1], "off", e[2], "data", e[3], "fraction", e[4], "-> dL_f", e[5], "D")
    with open(os.path.join(OUT, "budget_D.csv"), "w", newline="") as f:
        f.write("# Flame A diagnosis: the spreading's worth in flame length, interpolated between F_BETA on (L_f %.2f D) and off (%.2f D) on M0 at the\n"
                "# fraction at which flame A's LDV value sits (an estimate; u in m/s, r_1/2 in mm; model Favre, LDV Reynolds).\n" % (Lon, Loff))
        w = csv.writer(f)
        w.writerow(["measure", "F_BETA_on", "F_BETA_off", "flame_A", "fraction_on_to_off", "dL_f_D"])
        w.writerows(est)


if __name__ == "__main__":
    main(sys.argv[1])
