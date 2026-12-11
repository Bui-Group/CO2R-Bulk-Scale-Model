"""Stage-3 plots (guide §14.5 STOP gate, §15.7): P1 (convergence), P4 (Y_CO2, Y_H2O, Y_O2, Z, r₁, r₂), P5 (centreline species, u and
Z against Stage 2), P6 (radial species at 20 and 50 D), P7 (the lip window: axial velocity with u = 0, Y_CO2 and the rate; the
burning reference's velocity, stalled), P8 (balances), P9 (the mesh study), P10 (the smoothing study n = 16, 32, 64), P11 (R′(z),
the flame base and L_f). Every model curve is read from the CSV exports of the [workstation] run (made from its caches). No
frozen-temperature reference exists (G3.7): the Stage-2 curves are ours (the run of record), the reference only in P7, labelled
burning and stalled.

    python3 plots/stage3_plots.py <run dir> [run dirs holding the histories of reused cases …]   (writes docs/stage3/figures/)
"""
import os
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, params, grid, save, RAMP  # noqa: E402
from stage2_plots import rows, have, comsol, cases, field_grid, MCOL, REF  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
S2 = os.path.join(ROOT, "output_stage2", "all", "default", "s2_all_default_20261101-0743")
SPC = {"Y_CO2": "#B11F29", "Y_H2O": "#1F5FA8", "Y_O2": "#2E8B57", "Y_CO": "#E07B39", "Y_H2": "#7A4FA0"}


def best(ex):
    c = cases(ex)
    return [m for m in ("M0", "M0x2") if c.get(f"{m}/default", {}).get("status") == "converged"]


def lab(m):
    return m.replace("x2", "×2")


def history(k, dirs):
    """The march history of case k from the first export directory whose history file has rows (a reused case has none in
    the run that reused it: its history is in the run that solved it)."""
    for e in dirs:
        f = os.path.join(e, f"history_{k.replace('/', '_')}.csv")
        if os.path.isfile(f):
            h = rows(f)
            if h:
                return h
    return []


def p1(ex, outdir, hist_dirs=()):
    dirs = [ex] + list(hist_dirs)
    cs = list(cases(ex))
    fig, axs = grid(2, 2, (7.0, 5.8), gridspec_kw={"hspace": 0.42, "wspace": 0.35})
    main = {"M0/default": MCOL["M0"], "M0x2/default": MCOL["M0x2"], "M0/upwind1": RAMP(0.25), "M0x2/upwind1": RAMP(0.65)}
    for k in cs:
        h = history(k, dirs)
        acc = [x for x in h if x["accepted"] == "true"]
        if not acc:
            continue
        col = main.get(k, "#BBBDBF"); lw = 1.3 if k in main else 0.6
        n = [int(x["n"]) for x in acc]
        axs[0, 0].semilogy(n, [float(x["mu"]) for x in acc], color=col, lw=lw, label=k)
        axs[0, 1].semilogy(n, [float(x["cfl"]) for x in acc], color=col, lw=lw)
        axs[1, 0].plot(n, [int(x["iterations"]) for x in acc], color=col, lw=lw * 0.8, marker="o", ms=1.5)
        axs[1, 1].semilogy(n, [float(x["worst_rel"]) for x in acc], color=col, lw=lw)
        rej = [x for x in h if x["accepted"] != "true"]
        if rej:
            axs[0, 1].semilogy([int(x["n"]) for x in rej], [float(x["cfl"]) for x in rej], "x", color=col, ms=3)
    axs[0, 0].set_ylabel("merit μ_n"); axs[0, 1].set_ylabel("CFL_n (× rejected)")
    axs[1, 0].set_ylabel("Newton iterations per pseudo-step"); axs[1, 1].set_ylabel("worst relative residual")
    for ax in axs.flat:
        ax.set_xlabel("pseudo-step")
    axs[0, 0].legend(frameon=True, fontsize=5.5)
    save(fig, "P1_convergence", outdir)


def p4(ex, outdir, P):
    m = "M0x2" if have(ex, "fields_M0x2_default.csv") else "M0"
    d = read(os.path.join(ex, f"fields_{m}_default.csv"))
    r, z, arr = field_grid(d)
    D, Lp = P["D"], P["Lpipe"]
    qs = [("Y_CO2", "Y_CO2", None), ("Y_H2O", "Y_H2O", None), ("Y_O2", "Y_O2", None), ("Z", "Z (Bilger)", None),
          ("r1", "r₁ (CO + ½O₂; kmol m⁻³ s⁻¹)", "log"), ("r2", "r₂ (H₂ + ½O₂; kmol m⁻³ s⁻¹)", "log")]
    fig, axs = grid(1, 6, (10.0, 6.2), gridspec_kw={"wspace": 0.55})
    for ax, (q, t, sc) in zip(axs.flat, qs):
        a = np.ma.masked_invalid(arr(q))
        norm = LogNorm(vmin=np.nanmax(a) * 1e-4, vmax=np.nanmax(a)) if sc == "log" else None
        if sc == "log":
            a = np.ma.masked_less_equal(a, np.nanmax(a) * 1e-4)
        pc = ax.pcolormesh(r / D, (z - Lp) / D, a, shading="nearest", cmap=RAMP, norm=norm, rasterized=True)
        ax.set_xlim(0, 6); ax.set_ylim(-2, 80); ax.set_xlabel("r/D"); ax.set_title(t, fontsize=6.5)
        cb = fig.colorbar(pc, ax=ax, orientation="horizontal", pad=0.08, fraction=0.04); cb.ax.tick_params(labelsize=5)
    axs[0, 0].set_ylabel("z_exp/D")
    fig.suptitle(f"Stage 3 (EDM at frozen T), {lab(m)}, r ≤ 6 D; rates below 10⁻⁴ of their maximum blank", fontsize=8)
    save(fig, "P4_fields", outdir)


def p5_p6(ex, outdir, P, s2):
    ms = best(ex)
    e2 = os.path.join(s2, "exports")
    fig, axs = grid(1, 3, (9.6, 3.2), gridspec_kw={"wspace": 0.35})
    for m in ms:
        a = read(os.path.join(ex, f"axis_{m}_default.csv"))
        lw = 1.4 if m == "M0x2" else 0.9; ls = "-" if m == "M0x2" else "--"
        for q in ("Y_CO2", "Y_H2O", "Y_O2", "Y_CO", "Y_H2"):
            axs[0, 0].plot(a["z_over_D"], a[q], color=SPC[q], lw=lw, ls=ls, label=f"{q}, {lab(m)}")
        axs[0, 1].plot(a["z_over_D"], a["u"], color=MCOL[m], lw=lw, label=f"Stage 3, {lab(m)}")
        axs[0, 2].plot(a["z_over_D"], a["Z"], color=MCOL[m], lw=lw, label=f"Stage 3, {lab(m)}")
        if have(e2, f"axis_{m}_default.csv"):
            b = read(os.path.join(e2, f"axis_{m}_default.csv"))
            axs[0, 1].plot(b["z_over_D"], b["u"], color=MCOL[m], lw=0.8, ls=":", label=f"Stage 2 (cold), {lab(m)}")
            axs[0, 2].plot(b["z_over_D"], b["Z"], color=MCOL[m], lw=0.8, ls=":", label=f"Stage 2 (cold), {lab(m)}")
    axs[0, 2].axhline(P.get("Zst", 0.275), color="#6D6E71", lw=0.6, ls="-.")
    axs[0, 2].text(100, P.get("Zst", 0.275) * 1.05, "Z_st", fontsize=6, color="#6D6E71")
    for ax, t in zip(axs.flat, ("centreline mass fractions", "centreline u (m s⁻¹)", "centreline Z")):
        ax.set_xlabel("z_exp/D"); ax.set_ylabel(t); ax.set_xlim(-10, 120)
    for ax in axs.flat:
        ax.legend(frameon=True, fontsize=5)
    save(fig, "P5_centreline", outdir)
    fig, axs = grid(2, 3, (9.6, 6.0), gridspec_kw={"wspace": 0.35, "hspace": 0.42})
    for row, n in enumerate((20, 50)):
        for m in ms:
            a = read(os.path.join(ex, f"radial_{n}D_{m}_default.csv"))
            lw = 1.4 if m == "M0x2" else 0.9; ls = "-" if m == "M0x2" else "--"
            for q in ("Y_CO2", "Y_H2O", "Y_O2", "Y_CO", "Y_H2"):
                axs[row, 0].plot(a["r_over_D"], a[q], color=SPC[q], lw=lw, ls=ls, label=f"{q}, {lab(m)}")
            axs[row, 1].plot(a["r_over_D"], a["u"], color=MCOL[m], lw=lw, label=f"Stage 3, {lab(m)}")
            axs[row, 2].plot(a["r_over_D"], a["r1"] + a["r2"], color=MCOL[m], lw=lw, label=f"r₁ + r₂, {lab(m)}")
            if have(e2, f"radial_{n}D_{m}_default.csv"):
                b = read(os.path.join(e2, f"radial_{n}D_{m}_default.csv"))
                axs[row, 1].plot(b["r_over_D"], b["u"], color=MCOL[m], lw=0.8, ls=":", label=f"Stage 2 (cold), {lab(m)}")
        for ax, t in zip(axs[row], ("mass fractions", "u (m s⁻¹)", "r₁ + r₂ (kmol m⁻³ s⁻¹)")):
            ax.set_xlabel("r/D"); ax.set_ylabel(f"{t} at {n} D"); ax.set_xlim(0, 6 if n == 20 else 10)
        for ax in axs[row]:
            ax.legend(frameon=True, fontsize=5)
    save(fig, "P6_radial", outdir)


def p7(ex, outdir, P):
    D, R, tw, Lp = P["D"], P["D"] / 2, P["Pth"], P["Lpipe"]
    xc = (R + tw / 2) / D
    ms = [m for m in best(ex) if have(ex, f"lipzoom_{m}_default.csv")]
    fn = os.path.join(REF, "simplified_unconverged", "field_nodes.txt")
    cols = ["u", "Y_CO2", "rate"]
    nrow = len(ms) + (1 if os.path.isfile(fn) else 0)
    fig, axs = grid(max(nrow, 1), 4, (11.0, 3.2 * max(nrow, 1)), gridspec_kw={"wspace": 0.5, "hspace": 0.45})
    norm = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=60)
    for row, m in enumerate(ms):
        d = read(os.path.join(ex, f"lipzoom_{m}_default.csv"))
        r, z, arr = field_grid(d)
        u = np.ma.masked_invalid(arr("u"))
        for k, q in enumerate(cols):
            ax = axs[row, k]
            a = np.ma.masked_invalid(arr(q))
            if q == "u":
                pc = ax.pcolormesh(r / D, (z - Lp) / D, a, shading="nearest", cmap="RdBu_r", norm=norm, rasterized=True)
            elif q == "rate":
                a = np.ma.masked_less_equal(a, np.nanmax(a) * 1e-4)
                pc = ax.pcolormesh(r / D, (z - Lp) / D, a, shading="nearest", cmap=RAMP, rasterized=True,
                                   norm=LogNorm(vmin=np.nanmax(a) * 1e-4, vmax=np.nanmax(a)))
            else:
                pc = ax.pcolormesh(r / D, (z - Lp) / D, a, shading="nearest", cmap=RAMP, rasterized=True)
            ax.contour(r / D, (z - Lp) / D, u, levels=[0], colors="k", linewidths=0.7)
            ax.fill_between([R / D, (R + tw) / D], [-1, -1], [0, 0], color="#909AA7", lw=0, zorder=3)
            ax.set_xlim(xc - 0.6, xc + 0.6); ax.set_ylim(-0.1, 1.0); ax.set_xlabel("r/D"); ax.set_ylabel("z_exp/D")
            ax.set_title(f"ours {lab(m)}: " + {"u": "axial velocity (m s⁻¹)", "Y_CO2": "Y_CO2", "rate": "r₁ + r₂ (kmol m⁻³ s⁻¹)"}[q], fontsize=6.5)
            cb = fig.colorbar(pc, ax=ax, pad=0.03); cb.ax.tick_params(labelsize=5)
    if os.path.isfile(fn):
        row = len(ms)
        d = comsol(fn)
        sel = (np.abs(d["r"] / D - xc) <= 2) & (d["z"] >= Lp - D) & (d["z"] <= Lp + 4 * D)
        x, y = d["r"][sel] / D, (d["z"][sel] - Lp) / D
        for k, (q, t) in enumerate((("w", "axial velocity (m s⁻¹)"), ("wCO2", "Y_CO2"))):
            if q not in d:
                continue
            ax = axs[row, k]
            if q == "w":
                tc = ax.tricontourf(x, y, d[q][sel], levels=np.linspace(-6, 60, 67), cmap="RdBu_r", norm=norm, extend="both")
            else:                                           # mass fractions on [0, max]: the nodal interpolation undershoots
                tc = ax.tricontourf(x, y, np.clip(d[q][sel], 0, None), levels=np.linspace(0, np.nanmax(d[q][sel]), 30), cmap=RAMP)
            ax.tricontour(x, y, d["w"][sel], levels=[0], colors="k", linewidths=0.7)
            ax.fill_between([R / D, (R + tw) / D], [-1, -1], [0, 0], color="#909AA7", lw=0, zorder=3)
            ax.set_xlim(xc - 0.6, xc + 0.6); ax.set_ylim(-0.1, 1.0); ax.set_xlabel("r/D"); ax.set_ylabel("z_exp/D")
            ax.set_title("reference (burning; stalled ≈ 2×10⁻³):\n" + t, fontsize=6)
            cb = fig.colorbar(tc, ax=ax, pad=0.03); cb.ax.tick_params(labelsize=5)
        axs[row, 2].axis("off")
    for row in range(nrow):
        axs[row, 3].axis("off")
    gates = rows(os.path.join(os.path.dirname(ex), "gates_stage3.csv")) if os.path.isfile(os.path.join(os.path.dirname(ex), "gates_stage3.csv")) else []
    txt = [g["value"].split("; reference")[0] for g in gates if g["gate"] == "lip"]   # ours (F3-6: no reference u_min,lip or L_rec)
    try:
        from ref_lip import bubble_text
        txt += bubble_text(P)
    except Exception as e:                                  # the reference export is optional for the figure
        txt.append(f"(reference bubble height not computed: {e})")
    txt.append("The reference's nodal u_min,lip (−5.14 m/s) is a sign-alternating oscillation of the normal velocity at the lip-top "
               "nodes beside the inner corner, not a flow value (F3-6): only the bubble height is compared.")
    axs[0, 3].text(0, 1, "Lip window (L_p < z ≤ L_p + 2 D), ours at frozen T; the reference by its bubble height (a comparison, not a gate):\n\n"
                   + "\n\n".join(txt), fontsize=5.3, va="top", wrap=True,
                   transform=axs[0, 3].transAxes)
    save(fig, "P7_lip", outdir)


def p8(ex, outdir):
    cs = [(k, r) for k, r in cases(ex).items() if r["status"] == "converged"]
    if not cs:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    labs = ["mass_rel", "C_rel", "H_rel", "O_rel", "N_rel"]
    w = 0.8 / len(labs)
    for j, l in enumerate(labs):
        v = [max(abs(float(r[l])), 1e-18) for _, r in cs]
        ax.bar(np.arange(len(cs)) + j * w, v, w, label=l.replace("_rel", ""), color=RAMP(0.15 + 0.15 * j))
    ax.axhline(1e-10, color="#F0493E", lw=0.8, ls="--"); ax.text(len(cs) - 0.5, 1.4e-10, "10⁻¹⁰ (G3.2)", fontsize=6, color="#F0493E", ha="right")
    ax.set_yscale("log"); ax.set_xticks(np.arange(len(cs)) + 0.4); ax.set_xticklabels([k for k, _ in cs], rotation=30, fontsize=6, ha="right")
    ax.set_ylabel("relative balance (zero plotted as 10⁻¹⁸)"); ax.legend(frameon=True, fontsize=5.5, ncol=5)
    save(fig, "P8_balances", outdir)


KEYS = ["YCO2_20D", "YCO2_50D", "YH2O_20D", "YH2O_50D", "L_f", "z_b", "u_axis_20D", "u_axis_50D", "Z_axis_20D", "Z_axis_50D", "u_min_lip", "h_rec"]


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
    ns = [(16, "M0/n16"), (32, "M0/default"), (64, "M0/n64")]
    have_n = [(n, k) for n, k in ns if c.get(k, {}).get("status") == "converged"]
    if len(have_n) >= 2:
        ks = ["YCO2_20D", "YCO2_50D", "YH2O_20D", "YH2O_50D", "L_f"]
        fig, axs = grid(1, 5, (10.0, 2.6), gridspec_kw={"wspace": 0.6})
        for ax, k in zip(axs.flat, ks):
            x = [1 / n for n, _ in have_n]; y = [float(c[kk][k]) for _, kk in have_n]
            ax.plot(x, y, "o-", color=MCOL["M0"], ms=4)
            ax.set_xlabel("1/n"); ax.set_title(k, fontsize=6.5); ax.set_xlim(0, 0.07)
        save(fig, "P10_smoothing", outdir)


def p11(ex, outdir, P):
    D = P["D"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    c = cases(ex)
    for m in best(ex):
        if not have(ex, f"Rprime_{m}_default.csv"):
            continue
        a = read(os.path.join(ex, f"Rprime_{m}_default.csv"))
        ax.plot(a["z_over_D"], a["Rprime_mol_s_m_rad"], color=MCOL[m], lw=1.2 if m == "M0x2" else 0.9, label=f"R′(z), {lab(m)}")
        zb, lf = float(c[f"{m}/default"]["z_b"]) / D, float(c[f"{m}/default"]["L_f"]) / D
        ax.axvline(zb, color=MCOL[m], lw=0.6, ls=":"); ax.axvline(lf, color=MCOL[m], lw=0.6, ls="--")
        ax.text(lf, 0.95, f" L_f {lf:.1f} D", fontsize=5.5, color=MCOL[m], transform=ax.get_xaxis_transform(), va="top")
        ax.text(zb, 0.85, f" z_b {zb:.2f} D", fontsize=5.5, color=MCOL[m], transform=ax.get_xaxis_transform(), va="top")
    ax.set_xlabel("z_exp/D"); ax.set_ylabel("R′(z) (mol s⁻¹ m⁻¹ rad⁻¹)"); ax.set_xlim(-2, 120)
    ax.legend(frameon=True, fontsize=6)
    save(fig, "P11_flame", outdir)


def main(run, s2=S2, hist_runs=()):
    P = params()
    ex = os.path.join(run, "exports")
    hd = [os.path.join(h, "exports") for h in hist_runs]
    outdir = os.path.join(ROOT, "docs", "stage3", "figures")
    os.makedirs(outdir, exist_ok=True)
    for fn in (lambda: p1(ex, outdir, hd), lambda: p4(ex, outdir, P), lambda: p5_p6(ex, outdir, P, s2), lambda: p7(ex, outdir, P),
               lambda: p8(ex, outdir), lambda: p9_p10(ex, outdir, P), lambda: p11(ex, outdir, P)):
        try:
            fn()
        except FileNotFoundError as e:
            print("skipped (missing export):", e)
    print("figures written to", outdir)


if __name__ == "__main__":
    main(sys.argv[1], S2, sys.argv[2:])
