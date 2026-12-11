"""Flame A diagnosis, item 1: fluctuations, from the data alone (no model run).

The model computes the mean temperature from the mean composition. The TNF archive's conditional means <T|Z> (the .cnd files:
"conditional averages (mean and rms) of all data at that axial location", SANDchnDoc11 p. 5, i.e. every radial position of the
station's traverse, binned in Bilger Z with FSTEP = 0.02) give the temperature of the flame at a given mixture; the Favre mean on
the axis is that temperature averaged over the mixture-fraction fluctuations. Their difference at the stations that bracket the
flame tip (30, 40, 50 D; 20 D beside them) is the smearing by fluctuations, measured.

Two estimates beside the measurement, both labelled estimates:
  beta   the axis Favre mean predicted from the axis Favre mean and rms of Z by a presumed beta PDF, applied (i) to the measured
         <T|Z> of the station (a check of the presumed PDF against the measured Favre mean) and (ii) to the model's own state
         relation T_BS(Z) (complete combustion, the reference coflow: what the measured fluctuations would do to the model's
         temperature if its state relation held);
  split  the conditional state's departure from adiabatic equilibrium, split with the data's own conditional composition into a
         composition part (T_eq(Z) - T(h_ad(Z), <Y|Z>)) and an enthalpy part (T(h_ad(Z), <Y|Z>) - <T|Z>): the temperature the
         measured mean composition would have at the adiabatic mixing enthalpy. Its uncertainty is the species' systematic one.

Inputs: the archive folder chnAstatY (git-ignored: pass its path), docs/flameA_diagnosis/equilibrium.csv (item 2), the model's
axis exports of the run of record (optional: the folder holding axis_M0x2_default.csv).

    python3 plots/flameA_conditional.py <chnAstatY folder> [<record exports folder>]
writes docs/flameA_diagnosis/conditional.csv, conditional_axis.csv and figures/F1_conditional.{svg,png}
"""
import csv
import os
import sys

import numpy as np
from scipy import stats
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, grid, save, TEXT  # noqa: E402,F401
import flameA_equilibrium as EQ  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "flameA_diagnosis")
FIG = os.path.join(OUT, "figures")
D_MM = 4.58
STATIONS = (20, 30, 40, 50)
COL = {20: "#9BCBEB", 30: "#69B3E7", 40: "#003DA5", 50: "#002855"}      # lab blue ramp (Pantone 290-296 C)
TEAL, GREEN, GREY = "#00857C", "#2CA02C", "#6B7280"


def read_cnd(path):
    lines = [ln.split() for ln in open(path)]
    hdr = lines[2]
    rows = [ln for ln in lines[3:] if ln]
    return {h: np.array([float(r[k]) for r in rows]) for k, h in enumerate(hdr)}


def read_fav(path):
    lines = [ln.split() for ln in open(path)]
    hdr = lines[3]
    rows = [ln for ln in lines[4:] if ln]
    return {h: np.array([float(r[k]) for r in rows]) for k, h in enumerate(hdr)}


def beta_mean(f, zm, zrms, n=4001):
    """Favre mean of f(Z) under a beta PDF with Favre mean zm and rms zrms."""
    g = zm * (1 - zm) / zrms**2 - 1.0
    a, b = zm * g, (1 - zm) * g
    z = np.linspace(0.0, 1.0, n)
    p = stats.beta.pdf(z, a, b)
    p[~np.isfinite(p)] = 0.0
    w = p / np.trapezoid(p, z)
    return np.trapezoid(f(z) * w, z), (a, b)


def cond_fun(c, nmin=40):
    """<T|Z> as a function: linear interpolation of the bins with at least nmin samples; outside, the line through the last
    four bins at each end (reported with the PDF mass outside)."""
    k = c["Nave"] >= nmin
    z, t = c["Fmass"][k], c["Tray"][k]
    lo = np.polyfit(z[:4], t[:4], 1)
    hi = np.polyfit(z[-4:], t[-4:], 1)

    def f(x):
        x = np.asarray(x, dtype=float)
        y = np.interp(x, z, t)
        y = np.where(x < z[0], np.polyval(lo, x), y)
        return np.where(x > z[-1], np.polyval(hi, x), y)
    return f, (z[0], z[-1])


def peak_of(z, t):
    k = int(np.argmax(t))
    if 0 < k < len(t) - 1:
        z0, z1, z2 = z[k - 1:k + 2]; t0, t1, t2 = t[k - 1:k + 2]
        A = np.array([[z0**2, z0, 1], [z1**2, z1, 1], [z2**2, z2, 1]])
        a, b, c = np.linalg.solve(A, [t0, t1, t2])
        return -b / (2 * a), c - b**2 / (4 * a), z1, t1
    return z[k], t[k], z[k], t[k]


def main(arch, rec=None):
    os.makedirs(FIG, exist_ok=True)
    P = EQ.params()
    Zst = P["TNF_Zst"]
    eq = read(os.path.join(OUT, "equilibrium.csv"))
    sel = {}
    for c in ("reference", "air", "tnf"):
        k = np.flatnonzero([x == c for x in eq["coflow"]])
        sel[c] = k[np.argsort(eq["Z"][k], kind="stable")]       # the Z_st point is appended after the grid: sort by Z
    Tbs = {c: (lambda zz, c=c: np.interp(zz, eq["Z"][sel[c]], eq["T_complete_K"][sel[c]])) for c in sel}
    Teq9 = {c: (lambda zz, c=c: np.interp(zz, eq["Z"][sel[c]], eq["T_eq9_K"][sel[c]])) for c in sel}
    cl = read_fav(os.path.join(arch, "chnAclY.fav"))
    zcl = cl["r(mm)"] / D_MM                                   # the first column holds the axial distance (scripts/convert_tnf.py)

    # the experiment's streams for the adiabatic mixing enthalpy of the data's Z (item 2's tnf streams)
    Yf, cfs = EQ.streams(P)
    Yo, Tcf, _ = cfs["tnf"]
    hZ = lambda Z: Z * EQ.h_mass(Yf, P["T0"]) + (1 - Z) * EQ.h_mass(Yo, Tcf)
    spmap = {"O2": "O2", "N2": "N2", "H2": "H2", "H2O": "H2O", "CO": "CO", "CO2": "CO2", "OH": "OH"}

    rows, cond = [], {}
    for n in STATIONS:
        c = read_cnd(os.path.join(arch, f"chnAd{n}Y.cnd"))
        fv = read_fav(os.path.join(arch, f"chnAd{n}Y.fav"))
        cond[n] = c
        f, rng = cond_fun(c)
        k = c["Nave"] >= 40
        zpk, tpk, zcell, tcell = peak_of(c["Fmass"][k], c["Tray"][k])
        t_st = float(f(Zst))
        n_st = int(np.interp(Zst, c["Fmass"], c["Nave"]))
        # axis values: the radial traverse at r = 0 and the centerline file at the same z
        i0 = int(np.argmin(np.abs(fv["r(mm)"])))
        zr, zrr, tr, trr = fv["Fblgr"][i0], fv["Frms"][i0], fv["T(K)"][i0], fv["Trms"][i0]
        j = int(np.argmin(np.abs(zcl - n)))
        zc_, zcr, tc_ = cl["Fblgr"][j], cl["Frms"][j], cl["T(K)"][j]
        t_at_zm = float(f(zc_))                                # <T|Z> at the axis mean Z (no fluctuations)
        bm, (a, b) = beta_mean(f, zc_, zcr)
        out_mass = stats.beta.cdf(rng[0], a, b) + stats.beta.sf(rng[1], a, b)
        bm_bs, _ = beta_mean(Tbs["reference"], zc_, zcr)
        # the split of <T|Z_st> below equilibrium: composition part and enthalpy part, from the conditional composition
        Ycond = {}
        for s, col in spmap.items():
            Ycond[s] = float(np.interp(Zst, c["Fmass"], c[col]))
        ssum = sum(Ycond.values())
        Yn = {s: v / ssum for s, v in Ycond.items()}
        T_ad_meas = brentq(lambda T: EQ.h_mass(Yn, T) - hZ(Zst), 300.0, 4000.0)
        t_eq = float(Teq9["tnf"](Zst))
        # what a mean-composition closure cannot reproduce even with the exact Favre mean composition and enthalpy: T from the
        # beta-PDF means of <Y|Z> and of h(<T|Z>, <Y|Z>), against the beta-PDF mean of <T|Z> (the same PDF, so only the
        # nonlinearity of T(h, Y) is left: c_p's dependence on T and composition)
        kk = c["Nave"] >= 40
        zb = c["Fmass"][kk]
        Yb = [{s: c[col][kk][i] / sum(c[cc][kk][i] for cc in spmap.values()) for s, col in spmap.items()} for i in range(kk.sum())]
        hb = np.array([EQ.h_mass(Yb[i], c["Tray"][kk][i]) for i in range(kk.sum())])
        lin = lambda arr: (lambda x: np.interp(x, zb, arr))
        Ym = {s: beta_mean(lin(np.array([y[s] for y in Yb])), zc_, zcr)[0] for s in spmap}
        hm = beta_mean(lin(hb), zc_, zcr)[0]
        Tm = beta_mean(lin(c["Tray"][kk]), zc_, zcr)[0]
        T_mc = brentq(lambda T: EQ.h_mass(Ym, T) - hm, 300.0, 4000.0)
        # the same with the measured axis Favre composition (centerline file) and the beta-PDF enthalpy
        Yax = {s: cl["Y" + s][j] for s in spmap}
        sax = sum(Yax.values()); Yax = {s: v / sax for s, v in Yax.items()}
        T_mc_meas = brentq(lambda T: EQ.h_mass(Yax, T) - hm, 300.0, 4000.0)
        print(f"   mean-composition test: beta T~ {Tm:.1f}, T(h~, Y~) {T_mc:.1f} (difference {Tm - T_mc:+.1f} K);"
              f" with the measured axis Y~: {T_mc_meas:.1f} against the measured T~ {tc_:.0f}")
        rows.append([n, f"{zr:.4f}", f"{zrr:.4f}", f"{tr:.0f}", f"{trr:.0f}", f"{zc_:.4f}", f"{zcr:.4f}", f"{tc_:.0f}",
                     f"{t_st:.1f}", n_st, f"{tpk:.1f}", f"{zpk:.3f}", f"{t_at_zm:.1f}", f"{t_at_zm - tc_:.1f}",
                     f"{tpk - tc_:.1f}", f"{bm:.1f}", f"{bm - tc_:.1f}", f"{out_mass:.3f}",
                     f"{float(Tbs['reference'](zc_)):.1f}", f"{bm_bs:.1f}", f"{float(Tbs['reference'](zc_)) - bm_bs:.1f}",
                     f"{ssum:.4f}", f"{T_ad_meas:.1f}", f"{t_eq:.1f}", f"{t_eq - T_ad_meas:.1f}", f"{T_ad_meas - t_st:.1f}",
                     f"{Ycond['CO']:.4f}", f"{Ycond['OH']:.5f}", f"{Tm:.1f}", f"{T_mc:.1f}", f"{Tm - T_mc:.1f}",
                     f"{T_mc_meas:.1f}", f"{T_mc_meas - tc_:.1f}"])
        print(f"{n} D: axis Z {zc_:.3f} rms {zcr:.3f}, T~ {tc_:.0f} K (r = 0 traverse: {tr:.0f}); <T|Z_st> {t_st:.0f} K"
              f" (N {n_st}); max <T|Z> {tpk:.0f} K at Z {zpk:.3f}; <T|Z~> {t_at_zm:.0f}: smearing {t_at_zm - tc_:.0f} K;"
              f" beta(<T|Z>) {bm:.0f} ({bm - tc_:+.0f} against the data; PDF mass outside the bins {out_mass:.3f});"
              f" model T_BS(Z~) {float(Tbs['reference'](zc_)):.0f} -> beta {bm_bs:.0f};"
              f" split at Z_st: T_eq9 {t_eq:.0f}, T_ad(<Y|Z>) {T_ad_meas:.0f} (sum Y {ssum:.3f})")
    hdr = ["station_D", "Z_axis_traverse", "Zrms_axis_traverse", "T_axis_traverse_K", "Trms_axis_traverse_K",
           "Z_axis_centerline", "Zrms_axis_centerline", "T_axis_centerline_K", "T_cond_at_Zst_K", "N_samples_at_Zst",
           "T_cond_peak_K", "Z_cond_peak", "T_cond_at_Zaxis_K", "smearing_at_Zaxis_K", "cond_peak_minus_axis_K",
           "beta_estimate_of_axis_T_from_cond_K", "beta_minus_measured_K", "beta_mass_outside_bins",
           "model_T_BS_ref_at_Zaxis_K", "beta_estimate_model_T_BS_ref_K", "beta_smearing_of_model_T_BS_K",
           "sum_Y_cond_at_Zst", "T_ad_of_cond_composition_at_Zst_K", "T_eq9_tnf_at_Zst_K", "composition_part_K",
           "enthalpy_part_K", "Y_CO_cond_at_Zst", "Y_OH_cond_at_Zst", "beta_T_from_cond_bins_K",
           "T_of_beta_mean_composition_and_enthalpy_K", "mean_composition_error_K", "T_of_measured_axis_Y_and_beta_h_K",
           "mean_composition_error_with_measured_Y_K"]
    with open(os.path.join(OUT, "conditional.csv"), "w", newline="") as fo:
        fo.write("# Flame A diagnosis, item 1 (plots/flameA_conditional.py). Data: TNF SANDchnAY archive (.cnd conditional means over the\n"
                 "# station's whole traverse; .fav Favre means); Z_st = 0.295 (SANDchnDoc11 p. 5). The axis values from the centerline file\n"
                 "# are the ones used in the differences; the r = 0 point of the radial traverse is a second measurement of the same point.\n"
                 "# beta_*: presumed-beta-PDF estimates (labelled estimates). T_eq9_tnf: item 2, the experiment's streams. Temperatures: Rayleigh.\n")
        w = csv.writer(fo); w.writerow(hdr); w.writerows(rows)

    # the axis profile: measured T~ and Z~, the two beta estimates, and (optional) the model of record
    ax_rows = []
    f40, _ = cond_fun(cond[40])
    for j in range(len(zcl)):
        zm, zr_ = cl["Fblgr"][j], cl["Frms"][j]
        b40, _ = beta_mean(f40, zm, zr_)
        bbs, _ = beta_mean(Tbs["reference"], zm, zr_)
        beq, _ = beta_mean(Teq9["tnf"], zm, zr_)
        ax_rows.append([f"{zcl[j]:.1f}", f"{zm:.4f}", f"{zr_:.4f}", f"{cl['T(K)'][j]:.0f}", f"{float(f40(zm)):.1f}", f"{b40:.1f}",
                        f"{float(Tbs['reference'](zm)):.1f}", f"{bbs:.1f}", f"{float(Teq9['tnf'](zm)):.1f}", f"{beq:.1f}"])
    with open(os.path.join(OUT, "conditional_axis.csv"), "w", newline="") as fo:
        fo.write("# Flame A diagnosis, item 1: the centerline (chnAclY.fav) with presumed-beta-PDF estimates from its own Favre mean and rms of Z.\n"
                 "# cond40: the measured <T|Z> of the 40 D station; T_BS_ref: the model's complete-combustion state relation (reference coflow);\n"
                 "# T_eq9_tnf: adiabatic equilibrium of the experiment's streams (item 2). *_at_Zmean: no fluctuations; beta_*: with them.\n")
        w = csv.writer(fo)
        w.writerow(["z_D", "Z_mean", "Z_rms", "T_measured_K", "cond40_at_Zmean_K", "beta_cond40_K", "T_BS_ref_at_Zmean_K",
                    "beta_T_BS_ref_K", "T_eq9_tnf_at_Zmean_K", "beta_T_eq9_tnf_K"])
        w.writerows(ax_rows)

    model = None
    if rec:
        a = read(os.path.join(rec, "axis_M0x2_default.csv"))
        model = (a["z_exp_m"] / (D_MM * 1e-3), a["T"], a["Z"])
        s = a["z_exp_m"] > 0
        kk = np.flatnonzero(s)[int(np.argmax(a["T"][s]))]
        print(f"model of record M0x2: axis T peak {a['T'][kk]:.1f} K at {a['z_exp_m'][kk] / (D_MM * 1e-3):.2f} D, where its Z = {a['Z'][kk]:.4f};"
              f" T_BS_ref(Z) there {float(Tbs['reference'](a['Z'][kk])):.1f} K; max over the axis of T_BS_ref(Z) - T:"
              f" at the peak {float(Tbs['reference'](a['Z'][kk])) - a['T'][kk]:.1f} K")

    # figure
    fig, axs = grid(1, 2, (7.4, 3.0), gridspec_kw={"wspace": 0.32})
    ax = axs[0, 0]
    zz = np.linspace(0.0, 0.7, 701)
    ax.plot(zz, Tbs["tnf"](zz), color=GREY, lw=1.0, ls="--", label="complete, adiabatic (experiment's streams)")
    ax.plot(zz, Teq9["tnf"](zz), color=TEAL, lw=1.3, label="equilibrium, adiabatic (9 species)")
    ax.plot(zz, Tbs["reference"](zz), color=GREY, lw=1.0, ls=":", label="model's state relation (coflow 0.21)")
    for n in STATIONS:
        c = cond[n]; k = c["Nave"] >= 40
        ax.plot(c["Fmass"][k], c["Tray"][k], color=COL[n], lw=1.1, marker="o", ms=2.6, mfc="white", mec=COL[n],
                label=f"<T|Z> {n} D")
        j = int(np.argmin(np.abs(zcl - n)))
        ax.errorbar([cl["Fblgr"][j]], [cl["T(K)"][j]], xerr=[cl["Frms"][j]], color=COL[n], marker="s", ms=4, mfc=COL[n],
                    lw=0.8, capsize=2)
    ax.axvline(Zst, color=GREY, lw=0.6, ls=":")
    ax.set_xlim(0, 0.7); ax.set_ylim(800, 2450)
    ax.set_xlabel("Z (Bilger)"); ax.set_ylabel("T (K)")
    ax.set_title("Conditional means and the axis Favre means (squares, ± rms of Z)", fontsize=7)
    ax.legend(frameon=True, loc="lower center", fontsize=5.5, ncol=2)
    ax = axs[0, 1]
    zc = np.array([float(r[0]) for r in ax_rows]); Tm = np.array([float(r[3]) for r in ax_rows])
    ax.fill_between(zc, Tm * 0.98, Tm * 1.02, color="#B9D9EB", lw=0, label="flame A ± 2 % (Table 3)")
    ax.plot(zc, Tm, color="#003DA5", marker="o", ms=3.5, mfc="white", lw=0, label="flame A, axis Favre T")
    ax.plot(zc, [float(r[4]) for r in ax_rows], color=GREY, lw=1.0, ls="--", label="<T|Z> (40 D) at the axis mean Z (no fluctuations)")
    ax.plot(zc, [float(r[5]) for r in ax_rows], color=TEAL, lw=1.3, label="β-PDF of <T|Z> (40 D) (estimate)")
    ax.plot(zc, [float(r[6]) for r in ax_rows], color=GREY, lw=1.0, ls=":", label="model's T_BS at the axis mean Z")
    ax.plot(zc, [float(r[7]) for r in ax_rows], color=GREEN, lw=1.3, label="β-PDF of the model's T_BS (estimate)")
    if model is not None:
        ax.plot(model[0], model[1], color="#002855", lw=1.4, label="model of record, M0×2")
    ax.set_xlim(15, 80); ax.set_ylim(800, 2450)
    ax.set_xlabel("z/D"); ax.set_ylabel("T (K)")
    ax.set_title("Axis: the data, and the measured Z fluctuations applied", fontsize=7)
    ax.legend(frameon=True, loc="lower right", fontsize=5.3)
    fig.text(0.5, -0.06, "Data: TNF SANDchnAY (Barlow et al., Release 1.1, 2002); <T|Z> over each station's whole traverse, bins of 0.02 with "
             "≥ 40 samples. Equilibrium and complete-combustion curves: item 2 (NASA/TP-2002-211556).", ha="center", fontsize=6,
             style="italic", color="#37474F")
    save(fig, "F1_conditional", FIG)
    print("written docs/flameA_diagnosis/conditional.csv, conditional_axis.csv, figures/F1_conditional.*")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
