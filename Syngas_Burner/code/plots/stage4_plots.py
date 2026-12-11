"""Stage-4 plots (guide §14.6 STOP gate, §15.7): P1 (convergence), P4 (T, ρ, Y_CO2, Y_H2O, Y_O2, Z, r₁ + r₂), P5 (centreline T, u, Z
and mass fractions against the reference's burning re-solves and the flame A data), P6 (radial T, u, Y_CO2, Z at 20 and 50 D, and
the data at 30, 40, 60 D), P7 (the lip window: u with u = 0, T, Y_CO2, the rate; the reference by its bubble height), P8 (balances,
energy included), P9 (mesh study), P10 (smoothing study), P11 (R′(z), z_b, L_f; T against Z). Model curves are read from the CSV
exports of the [workstation] run (made from its caches); the reference curves from comsol_reference/exports/ (burning:
simplified_unconverged, stalled at ≈ 2×10⁻³, our geometry; original and refine2, the original geometry, converged; dashed); the
flame A data from data/flameA/ (open markers; Favre means for T, Z and Y; Reynolds means for the LDV velocity). The 50 D curves
carry the far field's 5 % two-mesh band (accepted at the Stage-3 gate).

    python3 plots/stage4_plots.py <run dir> [run dirs holding the histories of reused cases …]   (writes docs/stage4/figures/)
"""
import os
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, params, grid, save, RAMP, LAB_RAMP  # noqa: E402
from stage2_plots import rows, have, comsol, cases, field_grid, MCOL, REF, ref_Z  # noqa: E402
from stage3_plots import p1, lab  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.path.join(ROOT, "data", "flameA")
REFS4 = [("simplified_unconverged", "COMSOL, our geometry (stalled, ≈ 2×10⁻³)", "--", "#B11F29"),
         ("original", "COMSOL, original geometry (converged)", "-.", "#6D6E71"),
         ("refine2", "COMSOL, original geometry, refined (converged)", ":", "#E07B39")]
SPC = {"Y_CO2": "#B11F29", "Y_H2O": "#1F5FA8", "Y_O2": "#2E8B57", "Y_CO": "#E07B39", "Y_H2": "#7A4FA0"}


def best(ex):
    c = cases(ex)
    return [m for m in ("M0", "M0x2") if c.get(f"{m}/default", {}).get("status") == "converged"]


def ref_line(var, file, P):
    p = os.path.join(REF, var, file)
    if not os.path.isfile(p):
        return None
    d = comsol(p)
    d["Z"] = ref_Z(d, var)
    if file == "axis.txt":
        o = np.argsort(d["z"]); x = (d["z"][o] - P["Lpipe"]) / P["D"]
    else:
        o = np.argsort(d["r"]); x = d["r"][o] / P["D"]
    return x, {k: v[o] for k, v in d.items()}


def data(name):
    p = os.path.join(DATA, name)
    return read(p) if os.path.isfile(p) else None


def p4(ex, outdir, P):
    m = "M0x2" if have(ex, "fields_M0x2_default.csv") else "M0"
    if not have(ex, f"fields_{m}_default.csv"):
        return
    d = read(os.path.join(ex, f"fields_{m}_default.csv"))
    d["rate"] = d["r1"] + d["r2"]
    r, z, arr = field_grid(d)
    D, Lp = P["D"], P["Lpipe"]
    qs = [("T", "T (K)", None), ("rho", "ρ (kg m⁻³)", None), ("Y_CO2", "Y_CO2", None), ("Y_H2O", "Y_H2O", None),
          ("Y_O2", "Y_O2", None), ("Z", "Z (Bilger)", None), ("rate", "r₁ + r₂ (kmol m⁻³ s⁻¹)", "log")]
    fig, axs = grid(1, 7, (11.5, 6.2), gridspec_kw={"wspace": 0.55})
    for ax, (q, t, sc) in zip(axs.flat, qs):
        a = np.ma.masked_invalid(arr(q))
        norm = None
        if sc == "log":
            a = np.ma.masked_less_equal(a, np.nanmax(a) * 1e-4); norm = LogNorm(vmin=np.nanmax(a) * 1e-4, vmax=np.nanmax(a))
        pc = ax.pcolormesh(r / D, (z - Lp) / D, a, shading="nearest", cmap=LAB_RAMP, norm=norm, rasterized=True)
        ax.set_xlim(0, 8); ax.set_ylim(-2, 120); ax.set_xlabel("r/D"); ax.set_title(t, fontsize=6.5)
        cb = fig.colorbar(pc, ax=ax, orientation="horizontal", pad=0.08, fraction=0.04); cb.ax.tick_params(labelsize=5)
    axs[0, 0].set_ylabel("z_exp/D")
    fig.suptitle(f"Stage 4 (the full model), {lab(m)}, r ≤ 8 D; rates below 10⁻⁴ of their maximum blank", fontsize=8)
    save(fig, "P4_fields", outdir)


def p5(ex, outdir, P):
    ms = best(ex)
    fc = data("favre_centerline.csv"); la = data("ldv_axial.csv")
    fig, axs = grid(2, 3, (10.0, 6.4), gridspec_kw={"wspace": 0.35, "hspace": 0.4})
    panels = [("T", "centreline T (K)", "T", "T(K)"), ("u", "centreline u (m s⁻¹)", "w", None), ("Z", "centreline Z", "Z", "Z_bilger"),
              ("Y_CO", "centreline Y_CO", "wCO", "YCO"), ("Y_CO2", "centreline Y_CO2", "wCO2", "YCO2"), ("Y_O2", "centreline Y_O2", "wO2", "YO2")]
    for ax, (q, t, rq, dq) in zip(axs.flat, panels):
        for m in ms:
            a = read(os.path.join(ex, f"axis_{m}_default.csv"))
            ax.plot(a["z_over_D"], a[q], color=MCOL[m], lw=1.4 if m == "M0x2" else 0.9, label=f"ours, {lab(m)}")
        for var, l_, ls, col in REFS4:
            rl = ref_line(var, "axis.txt", P)
            if rl is not None:
                ax.plot(rl[0], rl[1][rq], ls=ls, color=col, lw=0.9, label=l_)
        if dq is not None and fc is not None:
            ax.plot(fc["z_over_D"], fc[dq], "o", mfc="none", mec="k", ms=3.5, label="flame A (Favre)")
        if q == "u" and la is not None:
            sel = np.abs(la["r_over_D"]) < 0.1
            ax.plot(la["z_over_D"][sel], la["uz"][sel], "s", mfc="none", mec="k", ms=3, label="flame A LDV (Reynolds)")
        ax.set_xlabel("z_exp/D"); ax.set_ylabel(t); ax.set_xlim(-5, 120)
    axs[0, 0].legend(frameon=True, fontsize=5)
    save(fig, "P5_centreline", outdir)


def p6(ex, outdir, P):
    ms = best(ex)
    fig, axs = grid(2, 4, (12.0, 6.0), gridspec_kw={"wspace": 0.35, "hspace": 0.42})
    for row, n in enumerate((20, 50)):
        fr = data(f"favre_radial_d{n}.csv"); lr = data(f"ldv_d{n}.csv")
        for ax, (q, t, rq, dq) in zip(axs[row], (("T", "T (K)", "T", "T(K)"), ("u", "u (m s⁻¹)", "w", None),
                                                  ("Y_CO2", "Y_CO2", "wCO2", "YCO2"), ("Z", "Z", "Z", "Z_bilger"))):
            for m in ms:
                a = read(os.path.join(ex, f"radial_{n}D_{m}_default.csv"))
                ax.plot(a["r_over_D"], a[q], color=MCOL[m], lw=1.4 if m == "M0x2" else 0.9, label=f"ours, {lab(m)}")
            for var, l_, ls, col in REFS4:
                rl = ref_line(var, f"radial_{n}D.txt", P)
                if rl is not None:
                    ax.plot(rl[0], rl[1][rq], ls=ls, color=col, lw=0.9, label=l_)
            if dq is not None and fr is not None:
                ax.plot(np.abs(fr["r_over_D"]), fr[dq], "o", mfc="none", mec="k", ms=3, label="flame A (Favre; |r|)")
            if q == "u" and lr is not None:
                ax.plot(np.abs(lr["r_over_D"]), lr["uz"], "s", mfc="none", mec="k", ms=3, label="flame A LDV (|r|)")
            ax.set_xlabel("r/D"); ax.set_ylabel(f"{t} at {n} D" + (" (± 5 % two-mesh band)" if n == 50 else ""), fontsize=6.5)
            ax.set_xlim(0, 6 if n == 20 else 10)
    axs[0, 0].legend(frameon=True, fontsize=5)
    save(fig, "P6_radial", outdir)


def p7(ex, outdir, P):
    D, R, tw, Lp = P["D"], P["D"] / 2, P["Pth"], P["Lpipe"]
    xc = (R + tw / 2) / D
    ms = [m for m in best(ex) if have(ex, f"lipzoom_{m}_default.csv")]
    if not ms:
        return
    fig, axs = grid(len(ms), 5, (13.0, 3.2 * len(ms)), gridspec_kw={"wspace": 0.5, "hspace": 0.45})
    norm = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=60)
    for row, m in enumerate(ms):
        d = read(os.path.join(ex, f"lipzoom_{m}_default.csv"))
        r, z, arr = field_grid(d)
        u = np.ma.masked_invalid(arr("u"))
        for k, q in enumerate(("u", "T", "Y_CO2", "rate")):
            ax = axs[row, k]
            a = np.ma.masked_invalid(arr(q))
            if q == "u":
                pc = ax.pcolormesh(r / D, (z - Lp) / D, a, shading="nearest", cmap=LAB_RAMP, norm=norm, rasterized=True)
            elif q == "rate":
                a = np.ma.masked_less_equal(a, np.nanmax(a) * 1e-4)
                pc = ax.pcolormesh(r / D, (z - Lp) / D, a, shading="nearest", cmap=LAB_RAMP, rasterized=True,
                                   norm=LogNorm(vmin=np.nanmax(a) * 1e-4, vmax=np.nanmax(a)))
            else:
                pc = ax.pcolormesh(r / D, (z - Lp) / D, a, shading="nearest", cmap=LAB_RAMP, rasterized=True)
            ax.contour(r / D, (z - Lp) / D, u, levels=[0], colors="k", linewidths=0.7)
            ax.fill_between([R / D, (R + tw) / D], [-1, -1], [0, 0], color="#909AA7", lw=0, zorder=3)
            ax.set_xlim(xc - 0.6, xc + 0.6); ax.set_ylim(-0.1, 1.0); ax.set_xlabel("r/D"); ax.set_ylabel("z_exp/D")
            ax.set_title(f"ours {lab(m)}: " + {"u": "axial velocity", "T": "T (K)", "Y_CO2": "Y_CO2", "rate": "r₁ + r₂"}[q], fontsize=6.5)
            cb = fig.colorbar(pc, ax=ax, pad=0.03); cb.ax.tick_params(labelsize=5)
        axs[row, 4].axis("off")
    gates = rows(os.path.join(os.path.dirname(ex), "gates_stage4.csv")) if os.path.isfile(os.path.join(os.path.dirname(ex), "gates_stage4.csv")) else []
    # each lip row labelled by its case (mesh/case), the production states first
    lips = [(g["item"].split(" ")[0], g["value"]) for g in gates if g["gate"] == "lip"]
    prod = ("M0/default", "M0x2/default", "M0x2/prolonged", "M0/upwind1")
    lips.sort(key=lambda t: (prod.index(t[0]) if t[0] in prod else len(prod), t[0]))
    txt = [f"{c}: {v}" for c, v in lips]
    try:
        from ref_lip import bubble_text
        txt += bubble_text(P)
    except Exception as e:
        txt.append(f"(reference bubble height not computed: {e})")
    txt.append("Only the bubble height is compared with the reference (F3-6: its nodal u_min,lip is a corner oscillation of the "
               "normal velocity, not a flow value).")
    axs[0, 4].text(0, 1, "Lip window (L_p < z ≤ L_p + 2 D):\n\n" + "\n\n".join(txt), fontsize=5.3, va="top", wrap=True,
                   transform=axs[0, 4].transAxes)
    save(fig, "P7_lip", outdir)


def p8(ex, outdir):
    cs = [(k, r) for k, r in cases(ex).items() if r["status"] == "converged"]
    if not cs:
        return
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    labs = ["mass_rel", "C_rel", "H_rel", "O_rel", "N_rel", "energy_rel", "backflow_rel"]
    w = 0.8 / len(labs)
    for j, l in enumerate(labs):
        v = [max(abs(float(r[l])), 1e-18) if r.get(l, "") not in ("", "NaN") else np.nan for _, r in cs]
        ax.bar(np.arange(len(cs)) + j * w, v, w, label=l.replace("_rel", ""), color=RAMP(0.12 + 0.12 * j))
    ax.axhline(1e-10, color="#F0493E", lw=0.8, ls="--"); ax.text(len(cs) - 0.5, 1.4e-10, "10⁻¹⁰ (G4.2)", fontsize=6, color="#F0493E", ha="right")
    ax.set_yscale("log"); ax.set_xticks(np.arange(len(cs)) + 0.4); ax.set_xticklabels([k for k, _ in cs], rotation=40, fontsize=6, ha="right")
    ax.set_ylabel("relative balance (zero plotted as 10⁻¹⁸)"); ax.legend(frameon=True, fontsize=5.5, ncol=4)
    save(fig, "P8_balances", outdir)


KEYS = ["T_max", "z_Tmax", "Tc_20D", "Tc_40D", "Tc_60D", "z_Tc_peak", "L_f", "Q_f", "YCO2_20D", "YCO2_50D", "u_axis_20D", "u_axis_50D"]


def p9_p10(ex, outdir, P):
    c = cases(ex)
    if all(c.get(f"{m}/default", {}).get("status") == "converged" for m in ("M0", "M0x2")):
        gb = 1.90
        fig, axs = grid(2, 6, (12.0, 4.6), gridspec_kw={"wspace": 0.6, "hspace": 0.55})
        for ax, k in zip(axs.flat, KEYS):
            y1, y2 = float(c["M0/default"][k]), float(c["M0x2/default"][k])
            ax.plot([1.0, 1 / gb], [y1, y2], "o", color=MCOL["M0x2"], ms=4)
            for p, ls in ((1, "--"), (2, ":")):
                yinf = y2 + (y2 - y1) / (gb ** p - 1)
                hh = np.linspace(0, 1, 30)
                ax.plot(hh, yinf + (y1 - yinf) * hh ** p, ls=ls, color="#6D6E71", lw=0.8, label=f"p = {p}")
            ax.set_xlabel("h/h_M0"); ax.set_title(k, fontsize=6.5); ax.set_xlim(0, 1.05)
        axs[0, 0].legend(fontsize=5.5)
        save(fig, "P9_mesh", outdir)
    sm = [k for k in ("n64", "eps-up", "eps-lim", "gpen-1e5", "props-comsol", "diff-scale") if c.get(f"M0/{k}", {}).get("status") == "converged"]
    if sm and c.get("M0/default", {}).get("status") == "converged":
        fig, ax = plt.subplots(figsize=(8.0, 3.0))
        w = 0.8 / len(sm)
        for j, k in enumerate(sm):
            v = [100 * abs(float(c[f"M0/{k}"][q]) / float(c["M0/default"][q]) - 1) for q in KEYS]
            ax.bar(np.arange(len(KEYS)) + j * w, np.maximum(v, 1e-6), w, label=k, color=RAMP(0.15 + 0.14 * j))
        ax.axhline(0.25, color="#F0493E", lw=0.8, ls="--"); ax.text(0, 0.27, "0.25 % (G4.5)", fontsize=6, color="#F0493E")
        ax.set_yscale("log"); ax.set_xticks(np.arange(len(KEYS)) + 0.4); ax.set_xticklabels(KEYS, rotation=30, fontsize=6, ha="right")
        ax.set_ylabel("|change| against M0/default (%)"); ax.legend(frameon=True, fontsize=5.5, ncol=3)
        save(fig, "P10_smoothing", outdir)


def p11(ex, outdir, P):
    D = P["D"]; c = cases(ex)
    fig, axs = grid(1, 2, (10.0, 3.2), gridspec_kw={"wspace": 0.3})
    for m in best(ex):
        if have(ex, f"Rprime_{m}_default.csv"):
            a = read(os.path.join(ex, f"Rprime_{m}_default.csv"))
            axs[0, 0].plot(a["z_over_D"], a["Rprime_mol_s_m_rad"], color=MCOL[m], lw=1.2 if m == "M0x2" else 0.9, label=f"R′(z), {lab(m)}")
            zb, lf = float(c[f"{m}/default"]["z_b"]) / D, float(c[f"{m}/default"]["L_f"]) / D
            axs[0, 0].axvline(lf, color=MCOL[m], lw=0.6, ls="--")
            axs[0, 0].text(lf, 0.95, f" L_f {lf:.1f} D", fontsize=5.5, color=MCOL[m], transform=axs[0, 0].get_xaxis_transform(), va="top")
            axs[0, 0].text(zb + 1, 0.85, f" z_b {zb:.3f} D", fontsize=5.5, color=MCOL[m], transform=axs[0, 0].get_xaxis_transform(), va="top")
        if have(ex, f"fields_{m}_default.csv"):
            d = read(os.path.join(ex, f"fields_{m}_default.csv"))
            axs[0, 1].plot(d["Z"], d["T"], ".", ms=0.6, color=MCOL[m], alpha=0.4, label=f"cells, {lab(m)}")
    axs[0, 1].axhline(2242.0, color="#F0493E", lw=0.7, ls="--"); axs[0, 1].text(0.6, 2260, "T_ad(Z_st) 2242 K (derived)", fontsize=6, color="#F0493E")
    axs[0, 1].axvline(0.27476, color="#6D6E71", lw=0.6, ls="-."); axs[0, 1].set_xlabel("Z"); axs[0, 1].set_ylabel("T (K)")
    axs[0, 0].set_xlabel("z_exp/D"); axs[0, 0].set_ylabel("R′(z) (mol s⁻¹ m⁻¹ rad⁻¹)"); axs[0, 0].set_xlim(-2, 120)
    axs[0, 0].legend(frameon=True, fontsize=6); axs[0, 1].legend(frameon=True, fontsize=6, markerscale=10)
    save(fig, "P11_flame", outdir)


def main(run, hist_runs=()):
    P = params()
    ex = os.path.join(run, "exports")
    outdir = os.path.join(ROOT, "docs", "stage4", "figures")
    os.makedirs(outdir, exist_ok=True)
    hd = [os.path.join(h, "exports") for h in hist_runs]
    for fn in (lambda: p1(ex, outdir, hd), lambda: p4(ex, outdir, P), lambda: p5(ex, outdir, P), lambda: p6(ex, outdir, P),
               lambda: p7(ex, outdir, P), lambda: p8(ex, outdir), lambda: p9_p10(ex, outdir, P), lambda: p11(ex, outdir, P)):
        try:
            fn()
        except FileNotFoundError as e:
            print("skipped (missing export):", e)
    print("figures written to", outdir)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
