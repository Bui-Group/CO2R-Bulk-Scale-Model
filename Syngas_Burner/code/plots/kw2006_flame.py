"""Wilcox's 2006 k-omega in the flame (Stage 4, M0; TURB_MODEL = :wilcox2006, 2026-11-29): length, peak and spreading.

For each case of the run kw06-flame: the z where the axis Z falls through 0.295 (flame A's Z_st) and through the case's own Z_st,
the centreline T peak (a parabola through the cell of the maximum and its two neighbours, plots/stage5b_tables.py), and the
velocity half-width slope over the LDV stations 20-60 D from the radial lines (r_1/2 where u - U_cf = (u_axis - U_cf)/2), as the
Flame A diagnosis computed them (plots/flameA_spreading.py on branch flameA-diagnosis); the axis u at 30-60 D. Flame A: the Favre
centreline (Z = 0.295 at 42.84 D by interpolation; 44 D in Barlow et al. 2000, Fig. 4) and the ETH LDV (Reynolds means; coflow
0.65 m/s). The model's u is a Favre mean (hazard 8).

    python3 plots/kw2006_flame.py <exports dir of the run>
writes docs/kw2006/flame.csv and docs/kw2006/figures/K2_flame.{svg,png}
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, grid, save, params  # noqa: E402
from stage5b_tables import peak_parabola  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "kw2006"); FIG = os.path.join(OUT, "figures")
P = params()
D, UCF, UCF_LDV = P["D"], P["U_cf"], P["TNF_Ucf_ETH"]
ZST = {"reference": 0.27475853626569907, "air": 0.29595370779379715}      # data/derived_quantities.csv Z_st_ref, Z_st_air
CASES = (("kw06-ref-default", "1998, reference inputs (record; control)", "reference"),
         ("kw06-flame", "2006, reference inputs", "reference"),
         ("kw06-flame-v", "2006, reference inputs (other route)", "reference"),
         ("kw06-flame-A", "2006, experiment's inputs", "air"))
STATIONS = (20, 30, 40, 50, 60)


def crossing(x, y, level):
    for k in range(len(x) - 1):
        if x[k] > 0 and y[k] >= level > y[k + 1]:
            return x[k] + (level - y[k]) * (x[k + 1] - x[k]) / (y[k + 1] - y[k])
    return np.nan


def crossing_r(r, y, level):
    for i in range(len(r) - 1):
        if np.isfinite(y[i]) and np.isfinite(y[i + 1]) and y[i] >= level > y[i + 1]:
            return r[i] + (level - y[i]) * (r[i + 1] - r[i]) / (y[i + 1] - y[i])
    return np.nan


def ldv_halfwidth(n):
    d = read(os.path.join(ROOT, "data", "flameA", f"ldv_d{n:02d}.csv"))
    x, u = d["x"] * 1e-3, d["uz"]; out = []
    for side in (1, -1):
        k = (side * x) >= -1e-9
        o = np.argsort(side * x[k]); r = side * x[k][o]; uu = u[k][o]
        uc = np.interp(0.0, r, uu) if r[0] > 0 else uu[0]
        out.append(crossing_r(r, uu - UCF_LDV, 0.5 * (uc - UCF_LDV)))
    return float(np.nanmean(out))


def case_metrics(ex, case, cof):
    a = os.path.join(ex, f"axis_M0_{case}.csv")
    if not os.path.isfile(a):
        return None
    ax = read(a); z = ax["z_exp_m"]
    zv, Tv, _, _, _ = peak_parabola(z, ax["T"])
    hw = []
    for n in STATIONS:
        r = read(os.path.join(ex, f"radial_{n}D_M0_{case}.csv"))
        hw.append(crossing_r(r["r_m"], r["u"] - UCF, 0.5 * (r["u"][0] - UCF)))
    hw = np.array(hw)
    S = np.polyfit(np.array(STATIONS) * D, hw, 1)[0]
    return dict(L295=crossing(z, ax["Z"], 0.295) / D, Lown=crossing(z, ax["Z"], ZST[cof]) / D, zT=zv / D, T=Tv, S=S, hw=hw,
                uax={n: float(np.interp(n * D, z, ax["u"])) for n in (30, 40, 50, 60)}, z=z, Tax=ax["T"], Zax=ax["Z"], uaxis=ax["u"])


def main(ex):
    os.makedirs(FIG, exist_ok=True)
    res = {c: case_metrics(ex, c, cof) for c, _, cof in CASES}
    fc = read(os.path.join(ROOT, "data", "flameA", "favre_centerline.csv"))
    zd = fc["z_mm"] * 1e-3; kd = int(np.argmax(fc["T(K)"]))
    hl = np.array([ldv_halfwidth(n) for n in STATIONS]); Sl = np.polyfit(np.array(STATIONS) * D, hl, 1)[0]
    lda = read(os.path.join(ROOT, "data", "flameA", "ldv_axial.csv"))
    with open(os.path.join(OUT, "flame.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "model", "z at Z = 0.295 (D)", "z at own Z_st (D)", "T peak (K)", "z of T peak (D)",
                    "r_half slope 20-60 D", "r_half (mm) at 20/30/40/50/60 D", "u_axis (m/s) at 30/40/50/60 D"])
        for c, lab, _ in CASES:
            r = res[c]
            if r is None:
                w.writerow([c, lab, "not exported (not converged or not run)"] + [""] * 6); continue
            w.writerow([c, lab, f"{r['L295']:.2f}", f"{r['Lown']:.2f}", f"{r['T']:.1f}", f"{r['zT']:.2f}", f"{r['S']:.4f}",
                        " / ".join(f"{1e3 * h:.2f}" for h in r["hw"]), " / ".join(f"{r['uax'][n]:.1f}" for n in (30, 40, 50, 60))])
            print(f"{c:18s} Z=0.295 at {r['L295']:.2f} D (own Z_st {r['Lown']:.2f} D); T peak {r['T']:.1f} K at {r['zT']:.2f} D; "
                  f"r_half slope {r['S']:.4f}")
        w.writerow(["flame A", "Favre centreline; ETH LDV", f"{crossing(zd, fc['Z_bilger'], 0.295) / D:.2f} (44 in Barlow et al. 2000)", "",
                    f"{fc['T(K)'][kd]:.0f}", f"{zd[kd] / D:.1f}", f"{Sl:.4f}", " / ".join(f"{1e3 * h:.2f}" for h in hl),
                    " / ".join(f"{float(np.interp(n, lda['z_over_D'], lda['uz'])):.1f}" for n in (30, 40, 50, 60))])
        print(f"flame A: r_half slope {Sl:.4f}")
    fig, axg = grid(1, 3, (10.5, 2.8)); axs = list(axg.flat)
    cols = {"kw06-ref-default": "#1F4E79", "kw06-flame": "#2A9D8F", "kw06-flame-v": "#7FB77E", "kw06-flame-A": "#3A7D44"}
    for c, lab, _ in CASES:
        r = res[c]
        if r is None:
            continue
        ls = "--" if c == "kw06-flame-v" else "-"
        axs[0].plot(r["z"] / D, r["Tax"], ls, color=cols[c], lw=1.2, label=lab)
        axs[1].plot(r["z"] / D, r["Zax"], ls, color=cols[c], lw=1.2)
        axs[2].plot(STATIONS, 1e3 * r["hw"], "o" + ls, color=cols[c], lw=1.2, ms=3)
    axs[0].plot(zd / D, fc["T(K)"], "s", color="#263238", ms=3, label="flame A (Favre T and Z; LDV half-width in c)")
    axs[1].plot(zd / D, fc["Z_bilger"], "s", color="#263238", ms=3); axs[1].axhline(0.295, color="#9E9E9E", lw=0.8)
    axs[2].plot(STATIONS, 1e3 * hl, "s", color="#263238", ms=3)
    axs[0].set_xlabel("z_exp / D"); axs[0].set_ylabel("T on the axis (K)"); axs[0].set_xlim(0, 100)
    axs[1].set_xlabel("z_exp / D"); axs[1].set_ylabel("Z on the axis"); axs[1].set_xlim(0, 100)
    axs[2].set_xlabel("z_exp / D"); axs[2].set_ylabel("velocity half-width (mm)")
    axs[0].legend(frameon=False, fontsize=6.5)
    save(fig, "K2_flame", FIG)


if __name__ == "__main__":
    main(sys.argv[1])
