"""Wilcox's 2006 k-omega on the Stage-2 cold jet (TURB_MODEL = :wilcox2006, 2026-11-29): spreading and decay against the 1998 model.

For each case of the run kw06-coldjet with fields exported: the decay constant B and virtual origin z0 from the least-squares
line U_b/(u_axis - U_cf) = (z_exp - z0)/(B D) over 30-100 D (V9), and the spreading rate S = dr_1/2/dz_exp, the least-squares
slope of the velocity half-width over 30-100 D (V10), computed as scripts/run_stage2.jl's G2.11 does (r_1/2 on every cell row,
linear interpolation of u - U_cf = (u_axis - U_cf)/2; the axis u on the first cell column). The same slope over 20-60 D is given
beside it (the range the Flame A diagnosis read in the flame, and the range where the coflow's omega stays below 1 % of the
jet's in the 1998 cold jet, guide O-1).

    python3 plots/kw2006_spreading.py <exports dir of the run>
writes docs/kw2006/spreading.csv and docs/kw2006/figures/K1_spreading.{svg,png}
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, grid, save, params  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "kw2006")
FIG = os.path.join(OUT, "figures")
P = params()
D, LP, UB, UCF = P["D"], P["Lpipe"], P["U_jet"], P["U_cf"]
CASES = (("kw06-ref-default", "1998 (model of record; control)"), ("kw06", "2006, record's pipe inlet"),
         ("kw06-d", "2006, direct from the control"), ("kw06-pipe", "2006 with its own 2006 pipe inlet"))


def crossing_r(r, y, level):
    for i in range(len(r) - 1):
        if np.isfinite(y[i]) and np.isfinite(y[i + 1]) and y[i] >= level > y[i + 1]:
            return r[i] + (level - y[i]) * (r[i + 1] - r[i]) / (y[i + 1] - y[i])
    return np.nan


def case_fits(ex, case):
    f = os.path.join(ex, f"fields_M0_{case}.csv"); a = os.path.join(ex, f"axis_M0_{case}.csv")
    if not (os.path.isfile(f) and os.path.isfile(a)):
        return None
    d = read(f); ax = read(a)
    rs, zs = np.unique(d["r_m"]), np.unique(d["z_m"])
    U = np.full((zs.size, rs.size), np.nan)
    U[np.searchsorted(zs, d["z_m"]), np.searchsorted(rs, d["r_m"])] = d["u"]
    zrow, hw = [], []
    for j, z in enumerate(zs):
        ze = z - LP
        if not (15 * D <= ze <= 105 * D):
            continue
        ur = U[j]
        zrow.append(ze / D); hw.append(crossing_r(rs, ur - UCF, 0.5 * (ur[0] - UCF)))
    zrow, hw = np.array(zrow), np.array(hw)
    zD, uax = ax["z_exp_m"] / D, ax["u"]
    s = (zD >= 30) & (zD <= 100)
    c = np.polyfit(zD[s], UB / (uax[s] - UCF), 1); B = 1 / c[0]; z0 = -c[1] * B
    def slope(lo, hi):
        m = (zrow >= lo) & (zrow <= hi) & np.isfinite(hw)
        return np.polyfit(zrow[m] * D, hw[m], 1)[0]
    at = {n: float(np.interp(n, zrow, hw) / D) for n in (20, 40, 60, 100)}
    ua = {n: float(np.interp(n, zD, uax)) for n in (20, 40, 60, 100)}
    return dict(B=B, z0=z0, S=slope(30, 100), S2060=slope(20, 60), hw=at, uax=ua, zrow=zrow, hwrow=hw, zD=zD, uaxis=uax)


def main(ex):
    os.makedirs(FIG, exist_ok=True)
    res = {c: case_fits(ex, c) for c, _ in CASES}
    with open(os.path.join(OUT, "spreading.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "model", "B (30-100 D)", "z0/D", "S = dr_half/dz (30-100 D)", "S (20-60 D)",
                    "r_half/D at 20/40/60/100 D", "u_axis (m/s) at 20/40/60/100 D"])
        for c, lab in CASES:
            r = res[c]
            if r is None:
                w.writerow([c, lab, "not exported (not converged or not run)"] + [""] * 5); continue
            w.writerow([c, lab, f"{r['B']:.3f}", f"{r['z0']:.2f}", f"{r['S']:.4f}", f"{r['S2060']:.4f}",
                        " / ".join(f"{r['hw'][n]:.2f}" for n in (20, 40, 60, 100)),
                        " / ".join(f"{r['uax'][n]:.1f}" for n in (20, 40, 60, 100))])
            print(f"{c:18s} B {r['B']:.3f}  z0 {r['z0']:.2f} D  S(30-100) {r['S']:.4f}  S(20-60) {r['S2060']:.4f}")
    fig, axg = grid(1, 2, (7.0, 2.8)); axs = list(axg.flat)
    cols = {"kw06-ref-default": "#1F4E79", "kw06": "#2A9D8F", "kw06-d": "#7FB77E", "kw06-pipe": "#3A7D44"}
    for c, lab in CASES:
        r = res[c]
        if r is None:
            continue
        ls = "--" if c == "kw06-d" else "-"
        axs[0].plot(r["zrow"], r["hwrow"] / D, ls, color=cols[c], lw=1.2, label=lab)
        axs[1].plot(r["zD"], UB / (r["uaxis"] - UCF), ls, color=cols[c], lw=1.2, label=lab)
    axs[0].axvspan(30, 100, color="#E8EEF4", zorder=0)
    rc = res["kw06-ref-default"]
    if rc is not None:                    # the measured free round jet, 0.086-0.096 (S20 Table 1), drawn through the control at 30 D
        y30 = float(np.interp(30, rc["zrow"], rc["hwrow"])) / D; zz = np.array([30.0, 100.0])
        axs[0].fill_between(zz, y30 + 0.086 * (zz - 30), y30 + 0.096 * (zz - 30), color="#9E9E9E", alpha=0.35, lw=0,
                            label="measured free round jet, 0.086-0.096 (Wilcox 2008, Table 1)")
    axs[0].set_xlabel("z_exp / D"); axs[0].set_ylabel("r_1/2 / D"); axs[0].set_xlim(0, 105)
    axs[1].set_xlabel("z_exp / D"); axs[1].set_ylabel("U_b / (u_axis - U_cf)"); axs[1].set_xlim(0, 105)
    axs[0].legend(frameon=False, fontsize=7)
    save(fig, "K1_spreading", FIG)


if __name__ == "__main__":
    main(sys.argv[1])
