"""Flame A diagnosis, item 3: the spreading rate, on the cold jet and in the flame.

Cold jet (Stage 2, M0): the decay constant B and virtual origin z0 from the least-squares line U_b/(u_axis - U_cf) =
(z_exp - z0)/(B D) over 30-100 D (V9), and the spreading rate S = dr_1/2/dz_exp, the least-squares slope of the velocity
half-width over 30-100 D (V10), as scripts/run_stage2.jl's G2.11 computes them: r_1/2 on every cell row from the fields export
(cell-centred u, linear interpolation of the crossing of u - U_cf = (u_axis - U_cf)/2), the axis u on the first cell column.
The same fit on the radial lines at 30, 40, 50, 60, 75, 100 D (the reference's form) is given beside it. The script first
reproduces G2.11 of the record's Stage-2 run for M0/default from that run's exports (B 6.161, z0 3.76 D, S 0.0737).

Flame (Stage 4, M0, from the record's exports; no run): r_1/2(z) and u_axis(z) with F_BETA on and off against the flame A LDV
data (ETH, Reynolds means; U_cf = 0.65 m/s for the LDV coflow, SANDchnDoc11 p. 2): the flame's own spreading, measured.

    python3 plots/flameA_spreading.py s2rec=<record Stage-2 exports> s4rec=<record Stage-4 exports> [fa=<this item's Stage-2 exports>]
           [s2stag=<the first build's Stage-2 exports holding the stagnated M0/fbeta-off>]
writes docs/flameA_diagnosis/spreading.csv, spreading_halfwidth.csv and figures/F3_spreading.{svg,png}
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, grid, save  # noqa: E402
import flameA_equilibrium as EQ  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "flameA_diagnosis")
FIG = os.path.join(OUT, "figures")
P = EQ.params()
D, LP, UB, UCF = P["D"], P["Lpipe"], P["U_jet"], P["U_cf"]
UCF_LDV = P["TNF_Ucf_ETH"]
STATIONS = (30, 40, 50, 60, 75, 100)


def crossing_r(r, y, level):
    """The first r where y falls through level (linear interpolation), as scripts/run_stage2.jl's crossing_r."""
    for i in range(len(r) - 1):
        if np.isfinite(y[i]) and np.isfinite(y[i + 1]) and y[i] >= level > y[i + 1]:
            return r[i] + (level - y[i]) * (r[i + 1] - r[i]) / (y[i + 1] - y[i])
    return np.nan


def fits(zD, uax, zs, hw):
    s = (zD >= 30) & (zD <= 100)
    s2 = (zs >= 30) & (zs <= 100) & np.isfinite(hw)
    y = UB / (uax[s] - UCF)
    c = np.polyfit(zD[s], y, 1)
    B = 1 / c[0]; z0 = -c[1] * B
    S = np.polyfit(zs[s2] * D, hw[s2], 1)[0]
    return B, z0, S


def from_fields(ex, mesh, case):
    f = os.path.join(ex, f"fields_{mesh}_{case}.csv")
    a = os.path.join(ex, f"axis_{mesh}_{case}.csv")
    if not (os.path.isfile(f) and os.path.isfile(a)):
        return None
    d = read(f); ax = read(a)
    rs, zs = np.unique(d["r_m"]), np.unique(d["z_m"])
    U = np.full((zs.size, rs.size), np.nan)
    U[np.searchsorted(zs, d["z_m"]), np.searchsorted(rs, d["r_m"])] = d["u"]
    zrow, hw = [], []
    for j, z in enumerate(zs):
        ze = z - LP
        if not (25 * D <= ze <= 105 * D):
            continue
        ur = U[j]
        zrow.append(ze / D); hw.append(crossing_r(rs, ur - UCF, 0.5 * (ur[0] - UCF)))
    B, z0, S = fits(ax["z_exp_m"] / D, ax["u"], np.array(zrow), np.array(hw))
    return B, z0, S, ax, (np.array(zrow), np.array(hw))


def from_lines(ex, mesh, case, stations=STATIONS):
    a = os.path.join(ex, f"axis_{mesh}_{case}.csv")
    if not os.path.isfile(a):
        return None
    ax = read(a); zs, hw = [], []
    for n in stations:
        f = os.path.join(ex, f"radial_{n}D_{mesh}_{case}.csv")
        if not os.path.isfile(f):
            continue
        r = read(f)
        zs.append(n); hw.append(crossing_r(r["r_m"], r["u"] - UCF, 0.5 * (r["u"][0] - UCF)))
    if len(zs) < 3:
        return None
    B, z0, S = fits(ax["z_exp_m"] / D, ax["u"], np.array(zs, dtype=float), np.array(hw))
    return B, z0, S, ax, (np.array(zs, dtype=float), np.array(hw))


def ldv_halfwidth(n):
    d = read(os.path.join(ROOT, "data", "flameA", f"ldv_d{n:02d}.csv"))
    x, u = d["x"] * 1e-3, d["uz"]
    out = []
    for side in (1, -1):
        k = (side * x) >= -1e-9
        o = np.argsort(side * x[k]); r = side * x[k][o]; uu = u[k][o]
        uc = np.interp(0.0, r, uu) if r[0] > 0 else uu[0]
        out.append(crossing_r(r, uu - UCF_LDV, 0.5 * (uc - UCF_LDV)))
    return np.nanmean(out), abs(out[0] - out[1]), out


def main(args):
    os.makedirs(FIG, exist_ok=True)
    kw = dict(a.split("=", 1) for a in args)
    rows = []
    # reproduce G2.11 of the record's Stage-2 run (M0/default) before reporting anything
    rec = from_fields(kw["s2rec"], "M0", "default")
    B, z0, S = rec[:3]
    print(f"record Stage-2 M0/default from its fields: B {B:.3f}, z0 {z0:.2f} D, S {S:.4f} (G2.11 of the record: B 6.161, z0 3.76 D, S 0.0737)")
    assert abs(B - 6.161) < 5e-4 and abs(z0 - 3.76) < 5e-3 and abs(S - 0.0737) < 5e-5, "G2.11 not reproduced"
    rows.append(["cold", "record Stage 2 (G2.11 reproduced)", "M0/default", "on", "converged", f"{B:.3f}", f"{z0:.2f}", f"{S:.4f}", "fields"])
    rl = from_lines(kw["s2rec"], "M0", "default")
    rows.append(["cold", "record Stage 2, radial lines", "M0/default", "on", "converged", f"{rl[0]:.3f}", f"{rl[1]:.2f}", f"{rl[2]:.4f}", "lines 30-100 D"])
    cold = {"on (record)": rec}
    if "s2stag" in kw:
        st = from_lines(kw["s2stag"], "M0", "fbeta-off")
        if st:
            rows.append(["cold", "first build, stagnated (NOT converged, F2-10)", "M0/fbeta-off", "off", "stagnation (not converged)",
                         f"{st[0]:.3f}", f"{st[1]:.2f}", f"{st[2]:.4f}", "lines 30-100 D"])
            cold["off, stagnated (not converged)"] = st
    if "fa" in kw:
        cs = {r["case"]: r for r in csv.DictReader(ln for ln in open(os.path.join(kw["fa"], "cases.csv")) if not ln.startswith("#"))}
        for case, fb in (("fa-default", "on"), ("fa-fbeta-off", "off"), ("fa-fbeta-off-d", "off"), ("fa-fbeta-off-u1", "off (upwind1)")):
            if case not in cs:
                continue
            res = from_fields(kw["fa"], "M0", case) or from_lines(kw["fa"], "M0", case)
            if res is None:
                continue
            stt = cs[case]["status"]
            rows.append(["cold", "this item", f"M0/{case}", fb, stt, f"{res[0]:.3f}", f"{res[1]:.2f}", f"{res[2]:.4f}",
                         "fields" if os.path.isfile(os.path.join(kw["fa"], f"fields_M0_{case}.csv")) else "lines 30-100 D"])
            cold[f"{fb}, {case} ({stt})"] = res
    # the flame (Stage 4 record, M0) against the LDV data
    flame = {}
    for case, fb in (("default", "on"), ("fbeta-off", "off")):
        res = from_lines(kw["s4rec"], "M0", case, stations=(20, 30, 40, 50, 60))
        flame[fb] = res
        # the spreading of the flame over the LDV stations 20-60 D (not V10's range: the data stop at 60 D)
        zs, hw = res[4]
        Sf = np.polyfit(zs * D, hw, 1)[0]
        rows.append(["flame", "record Stage 4 (M0)", f"M0/{case}", fb, "converged", "", "", f"{Sf:.4f}", "r_1/2 slope 20-60 D (LDV stations)"])
    ld = [(n,) + ldv_halfwidth(n)[:2] for n in (20, 30, 40, 50, 60)]
    zl = np.array([x[0] for x in ld], dtype=float); hl = np.array([x[1] for x in ld]); al = np.array([x[2] for x in ld])
    Sl = np.polyfit(zl * D, hl, 1)[0]
    rows.append(["flame", "flame A LDV (Reynolds means, ETH)", "", "", "data", "", "", f"{Sl:.4f}", "r_1/2 slope 20-60 D; both sides averaged"])
    for n, h, a in ld:
        print(f"LDV {n} D: r_1/2 {1e3 * h:.2f} mm (sides differ by {1e3 * a:.2f} mm)")
    for fb in ("on", "off"):
        zs, hw = flame[fb][4]
        print(f"flame F_BETA {fb}: r_1/2 " + ", ".join(f"{int(z)} D {1e3 * h:.2f} mm" for z, h in zip(zs, hw)))
    ldax = read(os.path.join(ROOT, "data", "flameA", "ldv_axial.csv"))
    for fb in ("on", "off"):
        ax = flame[fb][3]
        um = np.interp(ldax["z_over_D"] * D, ax["z_exp_m"], ax["u"])
        print(f"flame F_BETA {fb}: axis u against LDV at " + ", ".join(f"{z:.0f} D {u:.1f}/{d:.1f}" for z, u, d in zip(ldax["z_over_D"], um, ldax["uz"]) if z >= 10))
    with open(os.path.join(OUT, "spreading.csv"), "w", newline="") as f:
        f.write("# Flame A diagnosis, item 3 (plots/flameA_spreading.py). Cold jet: V9/V10 fits over 30-100 D (B, z0, S); flame: the slope of the\n"
                "# velocity half-width over the LDV stations 20-60 D. Model: Favre means; LDV: Reynolds means (hazard 8). M0 only.\n")
        w = csv.writer(f)
        w.writerow(["flow", "source", "mesh/case", "F_BETA", "status", "B", "z0_D", "S", "method"])
        w.writerows(rows)
    for r in rows:
        print(" | ".join(str(x) for x in r))
    with open(os.path.join(OUT, "spreading_halfwidth.csv"), "w", newline="") as f:
        f.write("# Flame A diagnosis, item 3: the velocity half-width r_1/2(z) behind the fits of spreading.csv (model: M0 cells or radial lines;\n"
                "# flame A: LDV, both sides averaged).\n")
        w = csv.writer(f); w.writerow(["flow", "case", "z_D", "r_half_mm"])
        for lab, res in cold.items():
            for z, h in zip(*res[4]):
                w.writerow(["cold", lab, f"{z:.3f}", f"{1e3 * h:.4f}"])
        for fb in ("on", "off"):
            for z, h in zip(*flame[fb][4]):
                w.writerow(["flame", f"F_BETA {fb} (record Stage 4, M0)", f"{z:.1f}", f"{1e3 * h:.4f}"])
        for z, h in zip(zl, hl):
            w.writerow(["flame", "flame A LDV", f"{z:.1f}", f"{1e3 * h:.4f}"])

    # figure: a) cold r_1/2(z); b) cold U_b/(u_axis - U_cf); c) flame r_1/2 against LDV; d) flame axis u against LDV
    fig, axs = grid(1, 4, (9.6, 2.5), gridspec_kw={"wspace": 0.42})
    cols = ["#003DA5", "#00857C", "#69B3E7", "#2CA02C", "#002855"]
    figcold = {k: v for k, v in cold.items() if "fa-default" in k or "fa-fbeta-off-d" in k} or cold
    for k, (lab, res) in enumerate(figcold.items()):
        zs, hw = res[4]
        lab = lab.replace("stagnation", "NOT converged")
        ls = "--" if "stagnat" in lab or "NOT" in lab else "-"
        axs[0, 0].plot(zs, hw / D, color=cols[k % 5], lw=1.2, ls=ls, label=f"F_BETA {lab.split(',')[0]}: S {res[2]:.3f}" + (" (not converged)" if ls == "--" else ""))
        ax = res[3]; s = (ax["z_exp_m"] / D >= 5)
        axs[0, 1].plot(ax["z_exp_m"][s] / D, UB / (ax["u"][s] - UCF), color=cols[k % 5], lw=1.2, ls=ls, label=f"B {res[0]:.2f}, z0 {res[1]:.1f} D")
    for a_ in (axs[0, 0], axs[0, 1]):
        a_.axvspan(30, 100, color="#B9D9EB", alpha=0.35, lw=0)
    axs[0, 0].set_xlabel("z/D"); axs[0, 0].set_ylabel("r½/D"); axs[0, 0].set_title("Cold jet (Stage 2, M0): half-width", fontsize=7)
    axs[0, 0].axhline(np.nan); zz = np.array([30, 100]); axs[0, 0].plot(zz, 0.086 * (zz - zz[0]) + figcold[next(iter(figcold))][4][1][np.searchsorted(figcold[next(iter(figcold))][4][0], 30)] / D,
                                                         color="#6B7280", lw=0.8, ls=":", label="slope 0.086 (Pope 1978, p. 280)")
    axs[0, 0].legend(frameon=True, fontsize=5, loc="upper left")
    axs[0, 1].set_xlabel("z/D"); axs[0, 1].set_ylabel("U_b/(u_axis − U_cf)"); axs[0, 1].set_title("Cold jet: centerline decay", fontsize=7)
    axs[0, 1].legend(frameon=True, fontsize=5, loc="upper left")
    for k, fb in enumerate(("on", "off")):
        zs, hw = flame[fb][4]
        axs[0, 2].plot(zs, hw / D, color=cols[k], lw=1.3, marker="", label=f"model, F_BETA {fb}")
        ax = flame[fb][3]
        axs[0, 3].plot(ax["z_exp_m"] / D, ax["u"], color=cols[k], lw=1.3, label=f"model, F_BETA {fb}")
    axs[0, 2].errorbar(zl, hl / D, yerr=al / 2 / D, color="#002855", marker="o", mfc="white", lw=0, elinewidth=0.8, capsize=2,
                       label="flame A LDV (± half the side difference)")
    axs[0, 2].set_xlabel("z/D"); axs[0, 2].set_ylabel("r½/D"); axs[0, 2].set_title("Flame (Stage 4, M0): half-width", fontsize=7)
    axs[0, 2].legend(frameon=True, fontsize=5, loc="upper left")
    axs[0, 3].plot(ldax["z_over_D"], ldax["uz"], color="#002855", marker="o", mfc="white", lw=0, label="flame A LDV (Reynolds)")
    axs[0, 3].set_xlim(0, 80); axs[0, 3].set_xlabel("z/D"); axs[0, 3].set_ylabel("u_axis (m/s)")
    axs[0, 3].set_title("Flame: centerline velocity", fontsize=7); axs[0, 3].legend(frameon=True, fontsize=5, loc="upper right")
    fig.text(0.5, -0.08, "Model: Favre means, M0; the cold fits over 30–100 D (shaded). Flame A LDV: ETH, Reynolds means, coflow 0.65 m/s "
             "(SANDchnDoc11 p. 2).", ha="center", fontsize=6, style="italic", color="#37474F")
    save(fig, "F3_spreading", FIG)


if __name__ == "__main__":
    main(sys.argv[1:])
