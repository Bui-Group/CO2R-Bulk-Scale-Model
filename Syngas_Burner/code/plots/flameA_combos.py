"""Flame A diagnosis, item 4: the combinations never run (M0), beside the single switches of Stage 4 and 5b.

For every source: the z where the axis Z falls through 0.295 (flame A's Z_st, SANDchnDoc11 p. 5) and through the case's own
Z_st, and the centerline T peak with its position (a parabola through the cell of the maximum and its two neighbours), exactly as
plots/stage5b_tables.py computes docs/stage5b/peaks.csv (its functions are imported); the radial T and Z at 20 and 50 D against the
flame A Favre data, and the axis u against the LDV data, with the metrics of plots/stage5_tables.py (RMS over the data's range,
points within the systematic uncertainty of SANDchnDoc11 Table 3). Before anything is reported the reproduction case fa-ref-default
must reproduce the record's M0 values of docs/stage5b/peaks.csv (58.36 D, 2144.1 K at 59.65 D).

    python3 plots/flameA_combos.py fa=<this item's Stage-4 exports> fac=<its fallback run's exports> record=<the run of record's exports> A=<Stage-5b A exports>
           B=<Stage-5b B exports> A12=<Stage-5b A1/A2 exports>
writes docs/flameA_diagnosis/combos.csv, combos_profiles.csv, figures/F4_combos.{svg,png}
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, grid, save  # noqa: E402
from stage5_tables import Ours, crossing, metrics, uncertainty, D, P  # noqa: E402
from stage5b_tables import peak_parabola  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "flameA_diagnosis")
FIG = os.path.join(OUT, "figures")
DATA = os.path.join(ROOT, "data", "flameA")
ZST_DATA = P["TNF_Zst"]

# (label, run key, case, coflow, switches relative to the record)
SOURCES = [
    ("record", "record", "default", "reference", "the model of record (Stage 4)"),
    ("fbeta-off", "record", "fbeta-off", "reference", "F_BETA = :off (Stage 4)"),
    ("A1", "A12", "coflow-air", "air", "COFLOW_O2 = :air (Stage 5b A1)"),
    ("A2", "A12", "mu-fuel", "reference", "MU_MODEL = :fuel_value (Stage 5b A2)"),
    ("A", "A", "exp-inputs", "air", "A = A1 + A2, the experiment's inputs (Stage 5b)"),
    ("B", "B", "exp-inputs-sct07", "air", "B = A + Sc_T = Pr_T = 0.7 (Stage 5b)"),
    ("ref-default", "fa", "fa-ref-default", "reference", "reproduction of the record (this item)"),
    ("A+fboff", "fa", "fa-A-fboff", "air", "A + F_BETA = :off (this item; from the record's M0/default)"),
    ("A+fboff (route 2)", "fac", "fa-A-fboff-r", "air", "A + F_BETA = :off (this item; from the record's M0/fbeta-off)"),
    ("A+fboff+sct07 (route 1)", "fa", "fa-A-fboff-sct07", "air", "A + F_BETA = :off + Sc_T = Pr_T = 0.7 (this item; from M0/default)"),
    ("A+fboff+sct07", "fac", "fa-A-fboff-sct07-c", "air", "A + F_BETA = :off + Sc_T = Pr_T = 0.7 (this item; from fa-A-fboff)"),
]
COL = {"record": "#003DA5", "fbeta-off": "#69B3E7", "A": "#002855", "B": "#9BCBEB", "A+fboff": "#00857C", "A+fboff+sct07": "#2CA02C"}
LS = {"record": "-", "fbeta-off": "--", "A": "-.", "B": (0, (5, 1, 1, 1, 1, 1)), "A+fboff": "-", "A+fboff+sct07": "-"}
LW = {"A+fboff": 1.6, "A+fboff+sct07": 1.6}


def g42_of(ex, case):
    """The run's own G4.2 residual line for the case (gates_stage4.csv beside the exports folder)."""
    f = os.path.join(os.path.dirname(os.path.normpath(ex)), "gates_stage4.csv")
    if not os.path.isfile(f):
        return ""
    for r in csv.DictReader(open(f)):
        if r["gate"] == "G4.2" and r["item"].startswith(f"M0/{case} converged"):
            return f"{r['result']}: {r['value']}"
    return ""


def status_of(ex, case):
    f = os.path.join(ex, "cases.csv")
    if not os.path.isfile(f):
        return "?"
    for r in csv.DictReader(ln for ln in open(f) if not ln.startswith("#")):
        if r["mesh"] == "M0" and r["case"] == case:
            return r["status"]
    return "absent"


def main(args):
    os.makedirs(FIG, exist_ok=True)
    kw = dict(a.split("=", 1) for a in args)
    dq = {r["name"]: float(r["value"]) for r in csv.DictReader(ln for ln in open(os.path.join(ROOT, "data", "derived_quantities.csv")) if not ln.startswith("#"))}
    zst = {"reference": dq["Z_st_ref"], "air": dq["Z_st_air"]}
    band = uncertainty()
    fc = read(os.path.join(DATA, "favre_centerline.csv")); zd = fc["z_mm"] * 1e-3
    data_Lf = crossing(zd, fc["Z_bilger"], ZST_DATA)
    rows, prof_rows, got = [], [], {}
    for lab, rk, case, cof, desc in SOURCES:
        ex = kw.get(rk)
        if not ex or not os.path.isfile(os.path.join(ex, f"axis_M0_{case}.csv")):
            continue
        st = status_of(ex, case)
        o = Ours(ex)
        a = o._get(f"axis_M0_{case}.csv"); z, T, Z = a["z_exp_m"], a["T"], a["Z"]
        zv, Tv, zc, Tc, dz = peak_parabola(z, T)
        Lf = crossing(z, Z, ZST_DATA); Lown = crossing(z, Z, zst[cof])
        got[lab] = (o, case, a, st)
        row = [lab, desc, case, st, g42_of(ex, case), f"{Lf / D:.2f}", f"{zst[cof]:.4f}", f"{Lown / D:.2f}", f"{Tv:.1f}", f"{zv / D:.2f}", f"{dz / D:.2f}"]
        # radial T and Z at 20 and 50 D, the axis u against LDV
        for n in (20, 50):
            dd = read(os.path.join(DATA, f"favre_radial_d{n}.csv")); r = dd["r_mm"] * 1e-3
            for q, col in (("T", "T(K)"), ("Z", "Z_bilger")):
                y = o.radial(n, "M0", case, q, r); unc, _ = band(q)
                m = metrics(y, dd[col], unc)
                row += [f"{m['rms_over_range']:.3f}", f"{m['bias']:+.4g}"]
                for ri, yi, di in zip(r, y, dd[col]):
                    prof_rows.append([lab, n, q, f"{ri * 1e3:.2f}", f"{yi:.5g}", f"{di:.5g}"])
        ldax = read(os.path.join(DATA, "ldv_axial.csv"))
        um = o.axis("M0", case, "u", ldax["z_over_D"] * D)
        s = ldax["z_over_D"] >= 10
        mu = metrics(um[s], ldax["uz"][s], None)
        row += [f"{mu['rms_over_range']:.3f}", f"{mu['bias']:+.2f}"]
        rows.append(row)
        print(" | ".join(str(x) for x in row[:11]))
    # the reproduction check
    if "ref-default" in got and "record" in got:
        r0 = next(r for r in rows if r[0] == "record"); r1 = next(r for r in rows if r[0] == "ref-default")
        print(f"reproduction: record M0 {r0[5]} D, {r0[8]} K at {r0[9]} D; fa-ref-default {r1[5]} D, {r1[8]} K at {r1[9]} D")
        assert abs(float(r0[5]) - float(r1[5])) < 0.01 and abs(float(r0[8]) - float(r1[8])) < 0.1, "the record is not reproduced"
        a0 = got["record"][2]; a1 = got["ref-default"][2]
        print(f"   axis T max |difference| {np.max(np.abs(a0['T'] - a1['T'])):.2e} K; axis Z {np.max(np.abs(a0['Z'] - a1['Z'])):.2e}")
    # additivity: each combination against the sum of its single switches' shifts (from the record)
    def g(lab, k):
        return float(next(r for r in rows if r[0] == lab)[k]) if lab in got else np.nan
    base = g("record", 5)
    add = []
    if "A+fboff" in got:
        pred = base + (g("A", 5) - base) + (g("fbeta-off", 5) - base)
        add.append(["A+fboff", f"{pred:.2f}", f"{g('A+fboff', 5):.2f}", f"{g('A+fboff', 5) - pred:+.2f}"])
    if "A+fboff+sct07" in got:
        pred = base + (g("B", 5) - base) + (g("fbeta-off", 5) - base)
        add.append(["A+fboff+sct07", f"{pred:.2f}", f"{g('A+fboff+sct07', 5):.2f}", f"{g('A+fboff+sct07', 5) - pred:+.2f}"])
    for a_ in add:
        print("additivity (z at Z = 0.295, D): predicted from single shifts", a_[1], "run", a_[2], "difference", a_[3])
    hdr = ["source", "description", "case", "status", "G4.2 (the run's own gate)", "z_at_Z_0.295_D", "own_Z_st", "z_at_own_Z_st_D", "Tc_peak_K", "z_Tc_peak_D",
           "cell_width_D", "T_20D_rms_over_range", "T_20D_bias_K", "Z_20D_rms_over_range", "Z_20D_bias", "T_50D_rms_over_range",
           "T_50D_bias_K", "Z_50D_rms_over_range", "Z_50D_bias", "u_axis_LDV_rms_over_range", "u_axis_LDV_bias_ms"]
    with open(os.path.join(OUT, "combos.csv"), "w", newline="") as f:
        f.write("# Flame A diagnosis, item 4 (plots/flameA_combos.py). M0 only. Tests of hypotheses, not findings. Flame A: Z = 0.295 at "
                f"{data_Lf / D:.2f} D; T peak 1919 K at 40 D.\n# Profiles: model Favre against Favre data (T, Z); axis u: model Favre against "
                "LDV Reynolds means (not the same average). Bias = mean(model - data).\n")
        if add:
            f.write("# additivity of the z at Z = 0.295 (D): " + "; ".join(f"{a_[0]} predicted {a_[1]}, run {a_[2]} ({a_[3]})" for a_ in add) + "\n")
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    with open(os.path.join(OUT, "combos_profiles.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source", "station_D", "quantity", "r_mm", "model", "data"]); w.writerows(prof_rows)

    # figure: a) axis Z; b) axis T; c) radial T at 20 D; d) radial T at 50 D
    fig, axs = grid(1, 4, (9.6, 2.6), gridspec_kw={"wspace": 0.42})
    show = [k for k in ("record", "fbeta-off", "A", "B", "A+fboff", "A+fboff+sct07") if k in got]
    for lab in show:
        o, case, a, st = got[lab]
        ls = LS[lab] if st == "converged" else ":"
        lw = LW.get(lab, 1.1) if st == "converged" else 0.8
        lb = lab if st == "converged" else f"{lab} (NOT converged)"
        axs[0, 0].plot(a["z_exp_m"] / D, a["Z"], color=COL[lab], lw=lw, ls=ls, label=lb)
        axs[0, 1].plot(a["z_exp_m"] / D, a["T"], color=COL[lab], lw=lw, ls=ls, label=lb)
        for k, n in enumerate((20, 50)):
            rr = np.linspace(0, 6 * D, 200)
            axs[0, 2 + k].plot(rr / D, o.radial(n, "M0", case, "T", rr), color=COL[lab], lw=lw, ls=ls, label=lb)
    axs[0, 0].plot(zd / D, fc["Z_bilger"], color="#231F20", marker="o", mfc="white", lw=0, ms=3.5, label="flame A")
    axs[0, 0].axhline(ZST_DATA, color="#6B7280", lw=0.6, ls=":")
    axs[0, 1].errorbar(zd / D, fc["T(K)"], yerr=0.02 * fc["T(K)"], color="#231F20", marker="o", mfc="white", lw=0, ms=3.5,
                       elinewidth=0.7, capsize=1.5, label="flame A ± 2 %")
    for k, n in enumerate((20, 50)):
        dd = read(os.path.join(DATA, f"favre_radial_d{n}.csv"))
        axs[0, 2 + k].errorbar(np.abs(dd["r_mm"]) * 1e-3 / D, dd["T(K)"], yerr=0.02 * dd["T(K)"], color="#231F20", marker="o",
                               mfc="white", lw=0, ms=3, elinewidth=0.7, capsize=1.5, label="flame A ± 2 %")
        axs[0, 2 + k].set_xlabel("r/D"); axs[0, 2 + k].set_ylabel("T (K)"); axs[0, 2 + k].set_xlim(0, 6)
        axs[0, 2 + k].set_title(f"Radial T at {n} D", fontsize=7)
    axs[0, 0].set_xlim(0, 100); axs[0, 0].set_xlabel("z/D"); axs[0, 0].set_ylabel("Z on the axis"); axs[0, 0].set_title("Axis Z (M0)", fontsize=7)
    axs[0, 1].set_xlim(0, 100); axs[0, 1].set_xlabel("z/D"); axs[0, 1].set_ylabel("T (K)"); axs[0, 1].set_title("Axis T (M0)", fontsize=7)
    axs[0, 0].legend(frameon=True, fontsize=5, loc="upper right")
    axs[0, 3].legend(frameon=True, fontsize=5, loc="upper right")
    fig.text(0.5, -0.08, "M0 only; model Favre means against flame A Favre means (SANDchnDoc11 Table 3: T ± 2 %). Every state shown ended "
             "its march as converged; B and both combinations miss G4.2 (combos.csv).", ha="center", fontsize=6, style="italic", color="#37474F")
    save(fig, "F4_combos", FIG)


if __name__ == "__main__":
    main(sys.argv[1:])
