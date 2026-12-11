"""Stage-2 plots (guide §14.4 STOP gate, §15.7): P1 (convergence), P4 (field maps u, v, p, k, ω, μ_T/μ, Z), P5 (centreline
u, k, Z), P6 (radial u, k, Z at 20 and 50 D), P7 (the lip window against the reference), P8 (balances), P9 (the mesh study),
P10 (the smoothing study), P15 (jet self-similarity). P2 is the Stage-0 mesh figure (the meshes are unchanged). Every model
curve is read from the CSV exports of the [workstation] run (made from its caches); the reference curves from
comsol_reference/exports/ (stalled cold states labelled with their error estimate). Style as plots/stage0_plots.py.

    python3 plots/stage2_plots.py <run dir>        (writes docs/stage2/figures/P*.svg and .png)
"""
import csv
import os
import shutil
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, params, grid, save, RAMP, TAB, SPECIES  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REF = os.path.join(ROOT, "comsol_reference", "exports")
MCOL = {"M0": RAMP(0.45), "M0x2": RAMP(0.9)}
REFS = [("simplified_cold_refine2_unconverged", "COMSOL, our geometry, doubled mesh (stalled, ≈ 7×10⁻³)", "--", "#B11F29"),
        ("simplified_cold_unconverged", "COMSOL, our geometry, reference mesh (stalled, ≈ 6×10⁻³)", ":", "#E07B39"),
        ("cold", "COMSOL, original geometry (chamfered lip), converged", "-.", "#6D6E71")]


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(ln for ln in f if not ln.startswith("#")))


def have(ex, name):
    return os.path.isfile(os.path.join(ex, name))


def comsol(path):
    """A COMSOL text export: '%' header lines (the last names the columns, separated by two or more spaces)."""
    hdr = ""
    data = []
    with open(path) as f:
        for ln in f:
            if ln.startswith("%"):
                hdr = ln
            elif ln.strip():
                data.append([float(x) for x in ln.split()])
    import re
    names = [n.split(" (")[0].strip() for n in re.split(r"\s{2,}", hdr[1:].strip())]
    a = np.array(data)
    return {n: a[:, k] for k, n in enumerate(names)}


def elements():
    el = {r["species"]: r for r in rows(os.path.join(ROOT, "data", "tables", "species_elements.csv"))}
    M = {r["species"]: float(r["M_g_mol"]) for r in rows(os.path.join(ROOT, "data", "tables", "nasa9_coefficients.csv"))}
    return el, M


EL, MM = elements()
W = {"O": MM["O2"] / 2, "H": MM["H2"] / 2, "C": MM["CO2"] - MM["O2"]}


def bilger(Y):
    """Bilger's β = 2 Y_C/W_C + Y_H/(2 W_H) − Y_O/W_O from the six mass fractions (dict of arrays)."""
    Ye = {e: sum(Y[s] * float(EL[s][e]) * W[e] / MM[s] for s in SPECIES) for e in ("C", "H", "O")}
    return 2 * Ye["C"] / W["C"] + Ye["H"] / (2 * W["H"]) - Ye["O"] / W["O"]


def ref_Z(d, var):
    """Z of a reference line from its mass fractions, with β of its own fuel and coflow inlets."""
    Y = {s: d["w" + s] for s in SPECIES}
    fi = comsol(os.path.join(REF, var, "fuel_inlet.txt")); co = comsol(os.path.join(REF, var, "coflow_inlet.txt"))
    bf = bilger({s: fi["w" + s][:1] for s in SPECIES})[0]; bo = bilger({s: co["w" + s][-1:] for s in SPECIES})[-1]
    return (bilger(Y) - bo) / (bf - bo)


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


def cases(ex):
    return {r["mesh"] + "/" + r["case"]: r for r in rows(os.path.join(ex, "cases.csv"))}


def best(ex):
    c = cases(ex)
    return [m for m in ("M0", "M0x2") if c.get(f"{m}/default", {}).get("status") == "converged"]


# ---------------------------------------------------------------------------------------------------------------- P1
def p1(ex, outdir):
    cs = [(k, r) for k, r in cases(ex).items() if have(ex, f"history_{k.replace('/', '_')}.csv")]
    fig, axs = grid(2, 2, (7.0, 5.8), gridspec_kw={"hspace": 0.42, "wspace": 0.35})
    main = {"M0/upwind1": (RAMP(0.3), "-"), "M0/default": (MCOL["M0"], "-"), "M0x2/default": (MCOL["M0x2"], "-")}
    for k, r in cs:
        h = rows(os.path.join(ex, f"history_{k.replace('/', '_')}.csv"))
        acc = [x for x in h if x["accepted"] == "true"]
        if not acc:
            continue
        col, ls = main.get(k, ("#BBBDBF", "-"))
        lw = 1.3 if k in main else 0.6
        n = [int(x["n"]) for x in acc]
        lab = k if k in main else None
        axs[0, 0].semilogy(n, [float(x["mu"]) for x in acc], color=col, ls=ls, lw=lw, label=lab)
        axs[0, 1].semilogy(n, [float(x["cfl"]) for x in acc], color=col, ls=ls, lw=lw)
        axs[1, 0].plot(n, [int(x["iterations"]) for x in acc], color=col, ls=ls, lw=lw * 0.8, marker="o", ms=1.5)
        axs[1, 1].semilogy(n, [float(x["worst_rel"]) for x in acc], color=col, ls=ls, lw=lw)
        rej = [x for x in h if x["accepted"] != "true"]
        if rej and k in main:
            axs[0, 1].semilogy([int(x["n"]) for x in rej], [float(x["cfl"]) for x in rej], "x", color=col, ms=3)
    axs[0, 0].set_ylabel("merit μ_n"); axs[0, 1].set_ylabel("CFL_n (× rejected)")
    axs[1, 0].set_ylabel("Newton iterations per pseudo-step"); axs[1, 1].set_ylabel("worst relative residual")
    for ax in axs.flat:
        ax.set_xlabel("pseudo-step")
    axs[0, 0].legend(frameon=True, fontsize=6, title="grey: continuations", title_fontsize=6)
    save(fig, "P1_convergence", outdir)


# ---------------------------------------------------------------------------------------------------------------- P4
def field_grid(d):
    r = np.unique(d["r_m"]); z = np.unique(d["z_m"])
    ir = np.searchsorted(r, d["r_m"]); iz = np.searchsorted(z, d["z_m"])
    def arr(name):
        a = np.full((len(z), len(r)), np.nan)
        a[iz, ir] = d[name]
        return a
    return r, z, arr


def p4(ex, outdir, P):
    m = "M0x2" if have(ex, "fields_M0x2_default.csv") else "M0"
    d = read(os.path.join(ex, f"fields_{m}_default.csv"))
    r, z, arr = field_grid(d)
    D, Lp = P["D"], P["Lpipe"]
    qs = [("u", "u (m s⁻¹)", None), ("v", "v (m s⁻¹)", None), ("p", "p − p_ref (Pa)", None), ("k", "k (m² s⁻²)", "log"),
          ("omega", "ω (s⁻¹)", "log"), ("muT_over_mu", "μ_T/μ", "log"), ("Z", "Z (Bilger)", None)]
    fig, axs = grid(1, 7, (11.0, 6.2), gridspec_kw={"wspace": 0.55})
    for ax, (q, lab, sc) in zip(axs.flat, qs):
        a = np.ma.masked_invalid(arr(q))
        norm = LogNorm(vmin=max(np.nanmin(a), np.nanmax(a) * 1e-6), vmax=np.nanmax(a)) if sc == "log" else None
        pc = ax.pcolormesh(r / D, (z - Lp) / D, a, shading="nearest", cmap=RAMP if q not in ("v", "p") else "RdBu_r",
                           norm=norm, rasterized=True)
        ax.set_xlim(0, 8); ax.set_ylim(-2, 80)
        ax.set_xlabel("r/D"); ax.set_title(lab, fontsize=7)
        cb = fig.colorbar(pc, ax=ax, orientation="horizontal", pad=0.08, fraction=0.04); cb.ax.tick_params(labelsize=5)
    axs[0, 0].set_ylabel("z_exp/D")
    fig.suptitle(f"Cold jet, {m.replace('x2', '×2')} (CONVECTION vanalbada), r ≤ 8 D", fontsize=8)
    save(fig, "P4_fields", outdir)


# ---------------------------------------------------------------------------------------------------------- P5, P6
def p5_p6(ex, outdir, P):
    D, Ucf = P["D"], P["U_cf"]
    ms = best(ex)
    fig, axs = grid(1, 3, (9.6, 3.2), gridspec_kw={"wspace": 0.35})
    for m in ms:
        a = read(os.path.join(ex, f"axis_{m}_default.csv"))
        for ax, q in zip(axs.flat, ("u", "k", "Z")):
            ax.plot(a["z_over_D"], a[q], color=MCOL[m], lw=1.4 if m == "M0x2" else 0.9, label=f"ours, {m.replace('x2', '×2')}")
    for var, lab, ls, col in REFS:
        rl = ref_line(var, "axis.txt", P)
        if rl is None:
            continue
        x, d = rl
        for ax, q in zip(axs.flat, ("w", "k", "Z")):
            ax.plot(x, d[q], ls=ls, color=col, lw=1.0, label=lab)
    for ax, lab in zip(axs.flat, ("centreline u (m s⁻¹)", "centreline k (m² s⁻²)", "centreline Z")):
        ax.set_xlabel("z_exp/D"); ax.set_ylabel(lab); ax.set_xlim(-10, 120)
        ax.axvspan(-10, 20, color="#E6E7E8", zorder=0, lw=0)
    for ax in axs.flat:
        ax.text(5, 0.97, "near field:\nnot gated", fontsize=5.5, color="#6D6E71", transform=ax.get_xaxis_transform(), va="top")
    axs[0, 1].legend(frameon=True, fontsize=5.5, loc="upper right")
    save(fig, "P5_centreline", outdir)
    fig, axs = grid(2, 3, (9.6, 6.0), gridspec_kw={"wspace": 0.35, "hspace": 0.42})
    for row, n in enumerate((20, 50)):
        for m in ms:
            a = read(os.path.join(ex, f"radial_{n}D_{m}_default.csv"))
            for ax, q in zip(axs[row], ("u", "k", "Z")):
                ax.plot(a["r_over_D"], a[q], color=MCOL[m], lw=1.4 if m == "M0x2" else 0.9, label=f"ours, {m.replace('x2', '×2')}")
        for var, lab, ls, col in REFS:
            rl = ref_line(var, f"radial_{n}D.txt", P)
            if rl is None:
                continue
            x, d = rl
            for ax, q in zip(axs[row], ("w", "k", "Z")):
                ax.plot(x, d[q], ls=ls, color=col, lw=1.0, label=lab)
        for ax, q in zip(axs[row], ("u (m s⁻¹)", "k (m² s⁻²)", "Z")):
            ax.set_xlabel("r/D"); ax.set_ylabel(f"{q} at {n} D"); ax.set_xlim(0, 8 if n == 20 else 14)
    axs[0, 1].legend(frameon=True, fontsize=5.5, loc="upper right")
    save(fig, "P6_radial", outdir)


# ---------------------------------------------------------------------------------------------------------------- P7
def p7(ex, outdir, P):
    D, R, tw, Lp = P["D"], P["D"] / 2, P["Pth"], P["Lpipe"]
    xc = (R + tw / 2) / D
    ms = [m for m in best(ex) if have(ex, f"lipzoom_{m}_default.csv")]
    fn = os.path.join(REF, "simplified_cold_refine2_unconverged", "field_nodes.txt")
    panels = ms + (["ref"] if os.path.isfile(fn) else [])
    fig, axs = grid(1, len(panels) + 1, (3.0 * (len(panels) + 1), 3.6), gridspec_kw={"wspace": 0.45})
    norm = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=60)        # diverging about u = 0: the recirculation shows in red
    for ax, m in zip(axs.flat, panels):
        if m == "ref":
            d = comsol(fn)
            sel = (np.abs(d["r"] / D - xc) <= 2) & (d["z"] >= Lp - D) & (d["z"] <= Lp + 4 * D)
            x, y, u = d["r"][sel] / D, (d["z"][sel] - Lp) / D, d["w"][sel]
            tc = ax.tricontourf(x, y, u, levels=np.linspace(-6, 60, 67), cmap="RdBu_r", norm=norm, extend="both")
            ax.tricontour(x, y, u, levels=[0], colors="k", linewidths=0.8)
            ax.set_title("reference (stalled, ≈ 7×10⁻³)", fontsize=7)
        else:
            d = read(os.path.join(ex, f"lipzoom_{m}_default.csv"))
            r, z, arr = field_grid(d)
            u = np.ma.masked_invalid(arr("u"))
            tc = ax.pcolormesh(r / D, (z - Lp) / D, u, shading="nearest", cmap="RdBu_r", norm=norm, rasterized=True)
            ax.contour(r / D, (z - Lp) / D, u, levels=[0], colors="k", linewidths=0.8)
            ax.set_title(f"ours, {m.replace('x2', '×2')}", fontsize=7)
        ax.fill_between([R / D, (R + tw) / D], [-1, -1], [0, 0], color="#909AA7", lw=0, zorder=3)
        ax.set_xlim(xc - 0.3, xc + 0.3); ax.set_ylim(-0.1, 0.5); ax.set_xlabel("r/D"); ax.set_ylabel("z_exp/D")
    fig.colorbar(tc, ax=axs[0, len(panels) - 1], pad=0.03).set_label("axial velocity (m s⁻¹); black: u = 0", fontsize=6)
    ax = axs[0, len(panels)]
    gates = rows(os.path.join(os.path.dirname(ex), "gates_stage2.csv"))
    txt = [g["value"].split("; reference")[0] for g in gates if g["gate"] == "G2.12"]   # ours (F3-6: no reference u_min,lip or L_rec)
    try:
        from ref_lip import bubble_text
        txt += bubble_text(P)[:1]                           # the cold reference
    except Exception as e:
        txt.append(f"(reference bubble height not computed: {e})")
    txt.append("The reference's nodal u_min,lip (−5.05 m/s) is a sign-alternating oscillation of the normal velocity at the lip-top "
               "nodes beside the inner corner, not a flow value (F3-6, corrected at the Stage-3 gate): only the bubble height is compared.")
    ax.axis("off")
    ax.text(0, 1, "G2.12 (lip window, L_p < z ≤ L_p + 2 D):\n\n" + "\n\n".join(txt),
            fontsize=5.5, va="top", wrap=True, transform=ax.transAxes)
    save(fig, "P7_lip", outdir)


# ---------------------------------------------------------------------------------------------------------- P8–P10, P15
KEYS = ["u_axis_20D", "u_axis_50D", "Z_axis_20D", "Z_axis_50D", "half_width_50D_m", "entrained_50D_kgs", "L_rec_m", "u_min_lip"]


def p8(ex, outdir):
    cs = [(k, r) for k, r in cases(ex).items() if r["status"] == "converged"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    labs = ["mass_rel", "C_rel", "H_rel", "O_rel", "N_rel", "momentum_z_rel", "backflow_rel"]
    w = 0.8 / len(labs)
    for j, l in enumerate(labs):
        v = [max(float(r[l]), 1e-18) for _, r in cs]
        ax.bar(np.arange(len(cs)) + j * w, v, w, label=l.replace("_rel", ""), color=RAMP(0.15 + 0.12 * j))
    ax.axhline(1e-10, color="#F0493E", lw=0.8, ls="--"); ax.text(len(cs) - 0.5, 1.4e-10, "10⁻¹⁰ (G2.4)", fontsize=6, color="#F0493E", ha="right")
    ax.set_yscale("log"); ax.set_xticks(np.arange(len(cs)) + 0.4); ax.set_xticklabels([k for k, _ in cs], rotation=60, fontsize=6, ha="right")
    ax.set_ylabel("relative balance (zero plotted as 10⁻¹⁸)"); ax.legend(frameon=True, fontsize=5.5, ncol=4)
    save(fig, "P8_balances", outdir)


def p9_p10(ex, outdir, P):
    c = cases(ex)
    gb = 1.90
    if all(c.get(f"{m}/default", {}).get("status") == "converged" for m in ("M0", "M0x2")):
        fig, axs = grid(2, 4, (10.0, 4.8), gridspec_kw={"wspace": 0.55, "hspace": 0.55})
        for ax, k in zip(axs.flat, KEYS):
            y1, y2 = float(c["M0/default"][k]), float(c["M0x2/default"][k])
            h = np.array([1.0, 1 / gb])
            ax.plot(h, [y1, y2], "o", color=MCOL["M0x2"], ms=4)
            for p, ls in ((1, "--"), (2, ":")):
                yinf = y2 + (y2 - y1) / (gb ** p - 1)
                hh = np.linspace(0, 1, 30)
                ax.plot(hh, yinf + (y1 - yinf) * hh ** p, ls=ls, color="#6D6E71", lw=0.8, label=f"p = {p}")
            ax.set_xlabel("h/h_M0"); ax.set_title(k, fontsize=6.5); ax.set_xlim(0, 1.05)
        axs[0, 0].legend(fontsize=5.5)
        save(fig, "P9_mesh", outdir)
    abl = rows(os.path.join(ex, "ablation.csv")) if have(ex, "ablation.csv") else []
    sm = [a for a in abl if a["case"].split("/")[1] in ("eps-up", "eps-lim", "eps-chi", "gpen-1e5", "diff-scale")]
    if sm:
        keys = ["u_axis_20D", "u_axis_50D", "Z_axis_20D", "Z_axis_50D", "half_width_50D", "entrained_50D", "L_rec", "u_min_lip"]
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        w = 0.8 / len(sm)
        for j, a in enumerate(sm):
            v = [100 * abs(float(a["rel_" + k])) if a["rel_" + k] not in ("", "NaN", "nan") else np.nan for k in keys]
            ax.bar(np.arange(len(keys)) + j * w, v, w, label=a["case"], color=RAMP(0.2 + 0.18 * j))
        ax.axhline(0.25, color="#F0493E", lw=0.8, ls="--"); ax.text(0, 0.27, "0.25 % (G2.7)", fontsize=6, color="#F0493E")
        ax.set_yscale("log"); ax.set_xticks(np.arange(len(keys)) + 0.4); ax.set_xticklabels(keys, rotation=30, fontsize=6, ha="right")
        ax.set_ylabel("|change| of the key output (%)"); ax.legend(frameon=True, fontsize=5.5, ncol=3)
        save(fig, "P10_smoothing", outdir)


def p15(ex, outdir, P):
    D, Ub, Ucf = P["D"], P["U_jet"], P["U_cf"]
    fig, axs = grid(1, 3, (9.6, 3.0), gridspec_kw={"wspace": 0.35})
    for m in best(ex):
        a = read(os.path.join(ex, f"axis_{m}_default.csv"))
        sel = a["z_over_D"] > 0
        axs[0, 0].plot(a["z_over_D"][sel], Ub / (a["u"][sel] - Ucf), color=MCOL[m], label=f"ours, {m.replace('x2', '×2')}")
        axs[0, 1].plot(a["z_over_D"][sel], 1 / a["Z"][sel], color=MCOL[m])
        zs, hw = [], []
        for n in (5, 10, 20, 30, 40, 50, 60, 75, 100):
            if not have(ex, f"radial_{n}D_{m}_default.csv"):
                continue
            rr = read(os.path.join(ex, f"radial_{n}D_{m}_default.csv"))
            du = rr["u"] - Ucf; lvl = 0.5 * du[0]
            k = np.where((du[:-1] - lvl) * (du[1:] - lvl) <= 0)[0]
            if len(k):
                k = k[0]; zs.append(n); hw.append((rr["r_m"][k] + (lvl - du[k]) * (rr["r_m"][k + 1] - rr["r_m"][k]) / (du[k + 1] - du[k])) / D)
        axs[0, 2].plot(zs, hw, "o-", color=MCOL[m], ms=3)
    var, lab, ls, col = REFS[0]
    rl = ref_line(var, "axis.txt", P)
    if rl is not None:
        x, d = rl; sel = x > 0
        axs[0, 0].plot(x[sel], Ub / (d["w"][sel] - Ucf), ls=ls, color=col, label=lab)
        axs[0, 1].plot(x[sel], 1 / d["Z"][sel], ls=ls, color=col)
    axs[0, 0].set_ylabel("U_b/(u_c − U_cf)"); axs[0, 1].set_ylabel("1/Z_c"); axs[0, 2].set_ylabel("half-width r_½/D")
    for ax in axs.flat:
        ax.set_xlabel("z_exp/D"); ax.set_xlim(0, 120)
    axs[0, 0].legend(frameon=True, fontsize=5.5)
    save(fig, "P15_selfsimilarity", outdir)


def main(run):
    P = params()
    ex = os.path.join(run, "exports")
    outdir = os.path.join(ROOT, "docs", "stage2", "figures")
    os.makedirs(outdir, exist_ok=True)
    for f in ("P2_mesh.svg", "P2_mesh.png"):
        shutil.copy(os.path.join(ROOT, "docs", "stage0", "figures", f), os.path.join(outdir, f))
    for fn in (lambda: p1(ex, outdir), lambda: p4(ex, outdir, P), lambda: p5_p6(ex, outdir, P), lambda: p7(ex, outdir, P),
               lambda: p8(ex, outdir), lambda: p9_p10(ex, outdir, P), lambda: p15(ex, outdir, P)):
        try:
            fn()
        except FileNotFoundError as e:
            print("skipped (missing export):", e)
    print("figures written to", outdir)


if __name__ == "__main__":
    main(sys.argv[1])
