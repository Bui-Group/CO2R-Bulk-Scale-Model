"""Stage-1 plots (guide §14.3 STOP gate, §15.7): P1 (convergence), P3 (pipe flow: u/U_b, k, ω, μ_T/μ against r/R; u+ against
y+ with the log law; the LDV exit profile; the reference's fuel-inlet lines), P8 (balances against the pseudo-step), P9 (the
mesh study), P10 (the wall penalty Γ_pen). Every curve is read from the CSV exports of the [workstation] run (its own exports,
made from its caches). Style as plots/stage0_plots.py (the lab's figure style; model solid, the reference dashed, data open
symbols).

    python3 plots/stage1_plots.py <run dir>        (writes docs/stage1/figures/P*.svg and .png)
"""
import csv
import math
import os
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, params, grid, save, RAMP, TAB  # noqa: E402  (shared style and helpers)

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MESHCOL = {"M0": RAMP(0.35), "M0x2": RAMP(0.65), "M0x4": RAMP(0.95)}
MLAB = {"M0": "M0 (y_P⁺ 9.9)", "M0x2": "M0×2 (y_P⁺ 4.9)", "M0x4": "M0×4 (y_P⁺ 2.6)"}


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(ln for ln in f if not ln.startswith("#")))


def m4case(ex):
    st = {r["mesh"] + "/" + r["case"]: r["status"] for r in rows(os.path.join(ex, "cases.csv"))}
    return "M0x4_default" if st.get("M0x4/default") == "converged" else "M0x4_cfl0-100"


def derived(name):
    for r in rows(os.path.join(ROOT, "data", "derived_quantities.csv")):
        if r["name"] == name:
            return float(r["value"])
    raise KeyError(name)


def p1(ex, outdir):
    fig, axs = grid(2, 2, (6.5, 5.6), gridspec_kw={"hspace": 0.42, "wspace": 0.35})
    cases = [("M0_default", MESHCOL["M0"], "-", "M0"), ("M0x2_default", MESHCOL["M0x2"], "-", "M0×2"),
             ("M0x4_cfl0-100", MESHCOL["M0x4"], "-", "M0×4 (CFL₀ 100)"), ("M0x4_default", "#B11F29", "--", "M0×4 (CFL₀ 1: stagnated)")]
    for c, col, ls, lab in cases:
        h = [r for r in rows(os.path.join(ex, f"history_{c}.csv")) if r["accepted"] == "true"]
        n = [int(r["n"]) for r in h]
        axs[0, 0].semilogy(n, [float(r["mu"]) for r in h], color=col, ls=ls, lw=1.2, label=lab)
        axs[0, 1].semilogy(n, [float(r["cfl"]) for r in h], color=col, ls=ls, lw=1.2)
        axs[1, 0].plot(n, [int(r["iterations"]) for r in h], color=col, ls=ls, lw=1.0, marker="o", ms=2)
        axs[1, 1].semilogy(n, [float(r["worst_rel"]) for r in h], color=col, ls=ls, lw=1.2)
    axs[0, 0].set_ylabel("merit μ_n (RMS relative residual)"); axs[0, 1].set_ylabel("CFL_n")
    axs[1, 0].set_ylabel("Newton iterations per pseudo-step"); axs[1, 1].set_ylabel("worst relative residual")
    for ax in axs.flat:
        ax.set_xlabel("accepted pseudo-step")
    axs[0, 0].legend(frameon=True, fontsize=6)
    axs[0, 0].set_title("Merit"); axs[0, 1].set_title("CFL (SER)"); axs[1, 0].set_title("Newton iterations")
    axs[1, 1].set_title("Worst row")
    fig.text(0.5, 0.0, "Each march ends with a steady solve at rtol 1e-8 (1 iteration in every converged case). Source: "
             "exports/history_*.csv.", ha="center", fontsize=6.5, style="italic", color="#37474F")
    save(fig, "P1_convergence", outdir)


def p3(ex, outdir, P):
    Ub = P["U_jet"]; R = P["D"] / 2
    m4 = m4case(ex)
    fig, axs = grid(2, 3, (7.4, 5.4), gridspec_kw={"hspace": 0.45, "wspace": 0.42})
    prof = {m: read(os.path.join(ex, f"profile_{m}_default.csv")) for m in ("M0", "M0x2")}
    prof["M0x4"] = read(os.path.join(ex, f"profile_{m4}.csv"))
    ref = {v: read(os.path.join(ex, f"comsol_fuel_inlet_{v}.csv")) for v in ("original", "refine2")}
    for m, d in prof.items():
        axs[0, 0].plot(d["r_over_R"], d["u_ms"] / Ub, color=MESHCOL[m], lw=1.3, label=MLAB[m])
        axs[0, 1].plot(d["r_over_R"], d["k_m2s2"], color=MESHCOL[m], lw=1.3)
        axs[0, 2].semilogy(d["r_over_R"], d["omega_1s"], color=MESHCOL[m], lw=1.3)
        axs[1, 0].plot(d["r_over_R"], d["muT_over_mu"], color=MESHCOL[m], lw=1.3)
        axs[1, 1].semilogx(d["yplus"], d["uplus"], color=MESHCOL[m], lw=1.3, marker="o", ms=2)
    for v, ls in (("original", "--"), ("refine2", (0, (5, 2, 1, 2)))):
        r = ref[v]
        lab = f"COMSOL {v}"
        axs[0, 0].plot(r["r_m"] / R, r["w_axial_ms"] / Ub, color="#FA4616", lw=1.0, ls=ls, label=lab)
        axs[0, 1].plot(r["r_m"] / R, r["k_m2s2"], color="#FA4616", lw=1.0, ls=ls)
        axs[0, 2].semilogy(r["r_m"] / R, r["omega_1s"], color="#FA4616", lw=1.0, ls=ls)
    yp = np.logspace(-0.5, 3, 200)
    kap, B = P["kappa_vk"], P["B_log"]
    CR = B - math.log(kap) / kap
    axs[1, 1].semilogx(yp, np.log(yp) / kap + B, color="#6B7280", lw=0.8, ls=":", label="log law (κ 0.41, B 5.2)")
    axs[1, 1].semilogx(yp, np.log(1 + kap * yp) / kap + CR * (1 - np.exp(-yp / 11) - (yp / 11) * np.exp(-yp / 3)),
                       color="black", lw=0.8, ls="--", label="Reichardt")
    hm = read(os.path.join(ex, "profile_M0x2_harmonic-shear.csv"))
    axs[1, 1].semilogx(hm["yplus"], hm["uplus"], color="#327D3D", lw=0.9, ls="-", marker="^", ms=2.5,
                       label="M0×2, harmonic face μ (diagnostic)")
    wr = read(os.path.join(ex, "profile_W192_integrate.csv"))
    axs[1, 1].semilogx(wr["yplus"], wr["uplus"], color="#98177E", lw=0.9, ls="-", label="W192, integrated to the wall")
    axs[1, 1].set_xlim(1, 1000); axs[1, 1].set_ylim(0, 25)
    # G1.7: the exit profile at the experiment's Reynolds number against the LDV data (each normalised by its own U_c)
    g = rows(os.path.join(ex, "ldv_exit_g17.csv"))
    mf = read(os.path.join(ex, "profile_M0x2_mu-fuel.csv"))
    axs[1, 2].plot(mf["r_over_R"], mf["u_ms"] / mf["u_ms"][0], color=MESHCOL["M0x2"], lw=1.3, label="model, μ = ν_TNF ρ_F (Re 16,711)")
    rp = [abs(float(x["abs_r_over_R"])) for x in g if x["side"] in ("r>=0",) or (x["side"].startswith("excluded") and float(x["r_m"]) >= 0)]
    up_ = [float(x["data_u_over_Uc"]) for x in g if x["side"] in ("r>=0",) or (x["side"].startswith("excluded") and float(x["r_m"]) >= 0)]
    rn = [abs(float(x["abs_r_over_R"])) for x in g if x["side"] == "r<0" or (x["side"].startswith("excluded") and float(x["r_m"]) < 0)]
    un = [float(x["data_u_over_Uc"]) for x in g if x["side"] == "r<0" or (x["side"].startswith("excluded") and float(x["r_m"]) < 0)]
    axs[1, 2].plot(rp, up_, ls="none", marker="s", mfc="white", mec="black", ms=3.5, label="LDV, r > 0 (Reynolds)")
    axs[1, 2].plot(rn, un, ls="none", marker="^", mfc="white", mec="black", ms=3.5, label="LDV, r < 0")
    axs[1, 2].set_xlim(0, 1.1)
    axs[0, 0].set_ylabel("u/U_b"); axs[0, 1].set_ylabel("k (m² s⁻²)"); axs[0, 2].set_ylabel("ω (s⁻¹)")
    axs[1, 0].set_ylabel("μ_T/μ"); axs[1, 1].set_ylabel("u⁺ = u/u_τ"); axs[1, 2].set_ylabel("u/U_c")
    for ax in (axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 0], axs[1, 2]):
        ax.set_xlabel("r/R")
    axs[1, 1].set_xlabel("y⁺ = (R − r) u_τ/ν")
    axs[0, 0].set_title("Axial velocity"); axs[0, 1].set_title("k"); axs[0, 2].set_title("ω")
    axs[1, 0].set_title("Eddy viscosity"); axs[1, 1].set_title("Law of the wall"); axs[1, 2].set_title("Exit profile (G1.7)")
    axs[0, 0].legend(frameon=True, fontsize=5.5, loc="lower left")
    axs[1, 1].legend(frameon=True, fontsize=5.5, loc="lower right")
    axs[1, 2].legend(frameon=True, fontsize=5.5, loc="lower left")
    fig.text(0.5, 0.0, "Wall functions (:blended), μ = 10⁻⁵ Pa s, jet blocks of M0, M0×2, M0×4; reference: comsol_reference/exports/"
             "{original,refine2}/fuel_inlet.txt (COMSOL's w); data: ldv_d00 (SANDchnAV).", ha="center", fontsize=6.3,
             style="italic", color="#37474F")
    save(fig, "P3_pipe_flow", outdir)


def p8_p9_p10(ex, outdir, P):
    fig, axs = grid(1, 3, (7.4, 2.5), gridspec_kw={"wspace": 0.45})
    for c, col, lab in (("M0_default", MESHCOL["M0"], "M0"), ("M0x2_default", MESHCOL["M0x2"], "M0×2"),
                        ("M0x4_cfl0-100", MESHCOL["M0x4"], "M0×4")):
        b = read(os.path.join(ex, f"balances_{c}.csv"))
        mb = np.maximum(b["momentum_budget_rel"], 1e-17); bk = np.maximum(b["bulk_rel"], 1e-17)
        axs[0, 0].semilogy(b["n"], mb, color=col, lw=1.2, label=f"{lab}: momentum budget")
        axs[0, 0].semilogy(b["n"], bk, color=col, lw=0.8, ls="--")
    axs[0, 0].set_xlabel("accepted pseudo-step"); axs[0, 0].set_ylabel("relative error")
    axs[0, 0].set_title("P8 balances (- - bulk)"); axs[0, 0].legend(frameon=True, fontsize=5.5)
    cases = {r["mesh"] + "/" + r["case"]: r for r in rows(os.path.join(ex, "cases.csv"))}
    fbl = derived("f_Blasius_mu_const")
    ax = axs[0, 1]
    for series, col, mk, lab in ((["M0/default", "M0x2/default", "M0x4/cfl0-100"], "#003DA5", "o", "model (arithmetic face μ)"),
                                 (["M0/harmonic-shear", "M0x2/harmonic-shear", "M0x4/harmonic-shear"], "#327D3D", "^",
                                  "harmonic face μ (diagnostic)")):
        h = [float(cases[k]["h_min_m"]) * 1e6 for k in series]; f = [float(cases[k]["f"]) for k in series]
        ax.semilogx(h, f, color=col, marker=mk, mfc="white", lw=1.2, label=lab)
    ax.axhline(fbl, color="#6B7280", lw=0.8, ls=":")
    ax.axhspan(fbl * 0.93, fbl * 1.07, color="#E4F4FC", zorder=0)
    ax.text(30, fbl * 0.94, "Blasius ± 7 % (G1.6)", fontsize=5.8, color="#37474F")
    ax.set_xlabel("wall-cell width h_min (µm)"); ax.set_ylabel("Darcy f"); ax.set_title("P9 mesh study")
    ax.legend(frameon=True, fontsize=5.5, loc="upper left")
    ax = axs[0, 2]
    for m, col in (("M0", MESHCOL["M0"]), ("M0x2", MESHCOL["M0x2"])):
        g = [1e3, 1e4, 1e5]; f = [float(cases[f"{m}/{c}"]["f"]) for c in ("gpen-1e3", "default", "gpen-1e5")]   # default: 1e4
        ax.semilogx(g, [100 * (x / f[-1] - 1) for x in f], color=col, marker="o", mfc="white", lw=1.2, label=m.replace("x2", "×2"))
    ax.axhspan(-0.1, 0.1, color="#E4F4FC", zorder=0)
    ax.set_xlabel("Γ_pen / μ"); ax.set_ylabel("f relative to Γ_pen = 10⁵ μ (%)"); ax.set_title("P10 wall penalty")
    ax.legend(frameon=True, fontsize=6)
    fig.text(0.5, -0.08, "Source: exports/balances_*.csv, cases.csv.", ha="center", fontsize=6.3, style="italic", color="#37474F")
    save(fig, "P8_P9_P10_balances_mesh_penalty", outdir)


def p_wallresolved(ex, outdir, P):
    """The 1D wall-resolved check (Stage-1 gate answer, item 5): f against the first-centre y+, the k and ω profiles."""
    Ub = P["U_jet"]; R = P["D"] / 2
    cases = {r["mesh"] + "/" + r["case"]: r for r in rows(os.path.join(ex, "cases.csv"))}
    fbl = derived("f_Blasius_mu_const")
    fig, axs = grid(1, 3, (7.4, 2.6), gridspec_kw={"wspace": 0.42})
    ax = axs[0, 0]
    for keys, col, mk, lab in ((["M0/default", "M0x2/default", "M0x4/cfl0-100"], "#003DA5", "o", "wall functions (:blended)"),
                               (["W24/integrate", "W48/integrate", "W96/integrate", "W192/integrate"], "#98177E", "s", "integrated to the wall"),
                               (["W48/integrate-cw20", "W96/integrate-cw20"], "#98177E", "^", "integrated, C_w = 20")):
        y = [float(cases[k]["yP_plus"]) for k in keys if k in cases]; f = [float(cases[k]["f"]) for k in keys if k in cases]
        ax.semilogx(y, f, color=col, marker=mk, mfc="white", lw=1.1, ls="-" if "20" not in lab else ":", label=lab)
    ax.axhline(fbl, color="#6B7280", lw=0.8, ls=":"); ax.axhspan(fbl * 0.93, fbl * 1.07, color="#E4F4FC", zorder=0)
    ax.axvline(1.0, color="#6B7280", lw=0.6, ls="--")
    ax.set_xlabel("first cell centre y⁺"); ax.set_ylabel("Darcy f"); ax.set_title("f against the wall cell")
    ax.legend(frameon=True, fontsize=5.3, loc="upper left")
    ref = read(os.path.join(ex, "comsol_fuel_inlet_refine2.csv"))
    for name, col, lab in (("profile_M0x2_default.csv", "#003DA5", "M0×2, wall functions"),
                           ("profile_W192_integrate.csv", "#98177E", "W192, integrated")):
        d = read(os.path.join(ex, name))
        axs[0, 1].plot(d["r_over_R"], d["k_m2s2"], color=col, lw=1.2, label=lab)
        axs[0, 2].semilogy(d["r_over_R"], d["omega_1s"], color=col, lw=1.2)
    axs[0, 1].plot(ref["r_m"] / R, ref["k_m2s2"], color="#FA4616", lw=1.0, ls="--", label="COMSOL refine2")
    axs[0, 2].semilogy(ref["r_m"] / R, ref["omega_1s"], color="#FA4616", lw=1.0, ls="--")
    axs[0, 1].set_xlabel("r/R"); axs[0, 1].set_ylabel("k (m² s⁻²)"); axs[0, 1].set_title("k"); axs[0, 1].legend(frameon=True, fontsize=5.5)
    axs[0, 2].set_xlabel("r/R"); axs[0, 2].set_ylabel("ω (s⁻¹)"); axs[0, 2].set_title("ω")
    fig.text(0.5, -0.08, "WALL_TREATMENT = :integrate on radial lines (N, h_min) = (24, 8), (48, 4), (96, 2), (192, 1 µm); reports only "
             "(the model keeps wall functions). Source: exports/cases.csv, profile_*.csv.", ha="center", fontsize=6.2, style="italic",
             color="#37474F")
    save(fig, "P3w_wall_resolved_check", outdir)


def main(run):
    P = params()
    ex = os.path.join(run, "exports")
    outdir = os.path.join(ROOT, "docs", "stage1", "figures")
    os.makedirs(outdir, exist_ok=True)
    p1(ex, outdir)
    p3(ex, outdir, P)
    p8_p9_p10(ex, outdir, P)
    p_wallresolved(ex, outdir, P)
    print("figures written to", outdir)


if __name__ == "__main__":
    main(sys.argv[1])
