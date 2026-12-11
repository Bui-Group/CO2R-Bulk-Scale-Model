"""Stage-0 plots (guide §14.2 STOP gate, §15.7): P2 (meshes M0, M0x2 with the lip zoomed; cell-size and aspect-ratio
maps), P16 (properties), P17 (Burke–Schumann state relations), P18 (the flame A data overview). Every curve is read from
the CSV exports of the [workstation] run (its own exports, made from the model's functions); nothing is recomputed here.
Style: the lab's figure style (Lato, closed boxes, inward ticks, model solid, data open symbols), with the settings of
customplot.py reproduced (the lab's customplot folder is outside this build session's read scope).

    python3 plots/stage0_plots.py <run dir>        (writes docs/stage0/figures/P*.svg and .png)
"""
import csv
import os
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for f in ("~/Library/Fonts/FiraMath-Regular.otf",):
    p = os.path.expanduser(f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
mpl.rcParams.update({
    "svg.fonttype": "none", "text.usetex": False,
    "font.family": "sans-serif", "font.sans-serif": ["Lato", "Helvetica Neue", "Arial"],
    "mathtext.fontset": "custom", "mathtext.rm": "Fira Math",
    "mathtext.it": "Fira Math:italic", "mathtext.bf": "Fira Math:bold", "mathtext.sf": "Fira Math",
    "axes.linewidth": 1.25,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "axes.titlesize": 8, "axes.titleweight": "bold", "figure.dpi": 150, "savefig.dpi": 200,
})
TEXT = "#231F20"
BLUE_RAMP = ["#B9D9EB", "#9BCBEB", "#69B3E7", "#003DA5", "#002F6C", "#002855", "#041C2C"]   # Pantone 290-296 C
RAMP = LinearSegmentedColormap.from_list("pantone_blue", BLUE_RAMP)
# the lab ramp for every field map (Researcher B, Stage-4 gate): viridis from 0.05 to 0.75, dark blue → teal → green, no yellow
from matplotlib import colormaps  # noqa: E402
LAB_RAMP = LinearSegmentedColormap.from_list("lab_viridis", colormaps["viridis"](np.linspace(0.05, 0.75, 256)))
TAB = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B"]                     # tableau (6 species)
SPECIES = ["CO", "O2", "CO2", "H2", "H2O", "N2"]
SPLAB = {"CO": "CO", "O2": "O₂", "CO2": "CO₂", "H2": "H₂", "H2O": "H₂O", "N2": "N₂"}


def read(path):
    with open(path) as f:
        r = list(csv.reader(ln for ln in f if not ln.startswith("#")))
    hdr = r[0]
    cols = {h: [] for h in hdr}
    for row in r[1:]:
        for h, v in zip(hdr, row):
            cols[h].append(v)
    out = {}
    for h, v in cols.items():
        try:
            out[h] = np.array([float(x) for x in v])
        except ValueError:
            out[h] = v
    return out


def params():
    p = {}
    with open(os.path.join(ROOT, "data", "parameters.csv")) as f:
        for row in csv.reader(ln for ln in f if not ln.startswith("#")):
            if row and row[0] != "id":
                p[row[0]] = float(row[3])
    return p


def grid(nr, nc, size, **kw):
    fig, axs = plt.subplots(nr, nc, figsize=size, squeeze=False, **kw)
    for k, ax in enumerate(axs.flat):
        lab = chr(97 + k) if k < 26 else chr(96 + k // 26) + chr(97 + k % 26)       # a) … z), then aa), ab), …
        ax.text(-0.15, 1.1, f"{lab})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top", ha="left")
        ax.xaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))
    return fig, axs


def save(fig, name, outdir):
    fig.savefig(os.path.join(outdir, name + ".svg"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, name + ".png"), bbox_inches="tight")
    plt.close(fig)


def mesh_lines(ax, rf, zf, P, mirror=False, lw=0.25, color="#37474F"):
    R, tw, Lp = P["D"] / 2, P["Pth"], P["Lpipe"]
    D = P["D"]
    sgn = [1, -1] if mirror else [1]
    for s in sgn:
        ax.vlines(s * rf / D, zf[0] / D - 10 * 0, zf[-1] / D, color=color, lw=lw)
        ax.hlines((zf - Lp) / D, s * rf[0] / D, s * rf[-1] / D, color=color, lw=lw)
        ax.fill_between([s * R / D, s * (R + tw) / D], [-Lp / D, -Lp / D], [0, 0], color="#909AA7", zorder=3, lw=0)


def _fluid_mask(rf, zf, P):
    R, tw, Lp = P["D"] / 2, P["Pth"], P["Lpipe"]
    fluid = np.ones((len(zf) - 1, len(rf) - 1), dtype=bool)
    ir = (rf[:-1] >= R - 1e-15) & (rf[1:] <= R + tw + 1e-15)
    jz = zf[1:] <= Lp + 1e-15
    fluid[np.ix_(jz, ir)] = False
    return fluid


def p2_mesh(run, P, outdir):
    ex = os.path.join(run, "exports")
    D, R, tw, Lp, W, H = P["D"], P["D"] / 2, P["Pth"], P["Lpipe"], P["W_domain"], P["H_domain"]
    m = {k: (read(os.path.join(ex, f"mesh_{k}_rfaces.csv"))["r_face_m"], read(os.path.join(ex, f"mesh_{k}_zfaces.csv"))["z_face_m"])
         for k in ("M0", "M0x2")}
    fig, axs = grid(3, 3, (7.4, 8.2), gridspec_kw={"hspace": 0.5, "wspace": 0.75})
    rf, zf = m["M0"]
    ax = axs[0, 0]
    ax.vlines(rf / D, -Lp / D, (H - Lp) / D, color="#37474F", lw=0.15)
    ax.hlines((zf - Lp) / D, 0, W / D, color="#37474F", lw=0.15)
    ax.fill_between([R / D, (R + tw) / D], [-Lp / D] * 2, [0, 0], color="#909AA7", lw=0)
    ax.set_xlim(0, W / D); ax.set_ylim(-Lp / D, (H - Lp) / D)
    ax.set_xlabel("r/D"); ax.set_ylabel("z_exp/D = (z − L_p)/D")
    ax.set_title("M0, whole domain")
    xc = (R + tw / 2) / D
    for k, key in enumerate(("M0", "M0x2")):
        rf, zf = m[key]
        ax = axs[0, 1 + k]                                     # the guide's lip window (§15.7)
        mesh_lines(ax, rf, zf, P, mirror=True, lw=0.25)
        ax.set_xlim(xc - 2, xc + 2); ax.set_ylim(-1, 4)
        ax.set_xlabel("r/D (mirrored, r < 0)"); ax.set_ylabel("z_exp/D")
        ax.set_title(f"{key.replace('x2', '×2')}, lip window")
        ax.axvline(0, color="#F0493E", lw=0.6, ls="--")
        ax = axs[1, k]                                         # close-up of the square lip
        mesh_lines(ax, rf, zf, P, mirror=False, lw=0.35)
        ax.set_xlim(xc - 0.35, xc + 0.35); ax.set_ylim(-0.25, 0.35)
        ax.set_xlabel("r/D"); ax.set_ylabel("z_exp/D")
        ax.set_title(f"{key.replace('x2', '×2')}, the square lip")
        ax.set_aspect("equal")
    rf, zf = m["M0"]
    dr, dz = np.diff(rf), np.diff(zf)
    ar = np.maximum(np.outer(dz, 1 / dr), np.outer(1 / dz, dr))
    am = np.ma.array(ar, mask=~_fluid_mask(rf, zf, P))
    ax = axs[1, 2]
    pc = ax.pcolormesh(rf / D, (zf - Lp) / D, am, norm=LogNorm(vmin=1, vmax=am.max()), cmap=RAMP, shading="flat", rasterized=True)
    cb = fig.colorbar(pc, ax=ax, pad=0.03); cb.set_label("max(Δr/Δz, Δz/Δr)", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.set_xscale("symlog", linthresh=1.0); ax.set_xlim(0, W / D); ax.set_ylim(-Lp / D, (H - Lp) / D)
    ax.set_xlabel("r/D (linear below 1)"); ax.set_ylabel("z_exp/D"); ax.set_title("M0, aspect ratio")
    ax.text(0.97, 0.95, f"max {am.max():.0f}", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="white")
    for k, key in enumerate(("M0", "M0x2")):
        rf, zf = m[key]
        h = np.sqrt(np.outer(np.diff(zf), np.diff(rf)))
        hm = np.ma.array(h, mask=~_fluid_mask(rf, zf, P))
        ax = axs[2, k]
        pc = ax.pcolormesh(rf / D, (zf - Lp) / D, hm * 1e3, norm=LogNorm(vmin=hm.min() * 1e3, vmax=hm.max() * 1e3),
                           cmap=RAMP, shading="flat", rasterized=True)
        cb = fig.colorbar(pc, ax=ax, pad=0.03); cb.set_label("√(Δr Δz) (mm)", fontsize=7); cb.ax.tick_params(labelsize=6)
        ax.set_xscale("symlog", linthresh=1.0); ax.set_xlim(0, W / D); ax.set_ylim(-Lp / D, (H - Lp) / D)
        ax.set_xlabel("r/D (linear below 1)"); ax.set_ylabel("z_exp/D"); ax.set_title(f"{key.replace('x2', '×2')}, cell size")
    blocks = read(os.path.join(ex, "mesh_blocks.csv"))
    ax = axs[2, 2]
    ax.axis("off")
    for t in list(ax.texts):
        t.remove()
    lines = ["Blocks (N, q, h_min, h_max)"]
    for key in ("M0", "M0x2"):
        lines.append(key.replace("x2", "×2"))
        for i in range(len(blocks["mesh"])):
            if blocks["mesh"][i] == key:
                lines.append(f"  {blocks['block'][i]:<10s} {int(blocks['N'][i]):3d}  {blocks['q'][i]:5.0f}  "
                             f"{blocks['h_min_m'][i] * 1e6:6.1f} µm  {blocks['h_max_m'][i] * 1e3:6.2f} mm")
    ax.text(0.0, 1.05, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=6.3, family="monospace")
    fig.text(0.5, 0.03, "Pipe wall (blocked cells) in gray; red dashed line: the axis. Source: exports/mesh_*_faces.csv and "
             "mesh_blocks.csv of the Stage-0 run (data/tables/meshes.csv).", ha="center", fontsize=6.5, style="italic", color="#37474F")
    save(fig, "P2_mesh", outdir)
    return float(am.max())


def p16_properties(run, P, outdir):
    ex = os.path.join(run, "exports")
    cp = read(os.path.join(ex, "props_cp.csv")); dm = read(os.path.join(ex, "props_Dm.csv"))
    kc = read(os.path.join(ex, "props_KC.csv")); sc = read(os.path.join(ex, "props_ScT.csv"))
    fig, axs = grid(2, 2, (6.5, 6.0), gridspec_kw={"hspace": 0.38, "wspace": 0.32})
    ax = axs[0, 0]
    for k, s in enumerate(SPECIES):
        ax.plot(cp["T_K"], cp[f"cp_{s}_nasa_JkgK"] / 1e3, color=TAB[k], lw=1.2, label=SPLAB[s])
        ax.plot(cp["T_K"], cp[f"cp_{s}_comsolratio_JkgK"] / 1e3, color=TAB[k], lw=0.9, ls="--")
    ax.set_yscale("log"); ax.set_xlabel("T (K)"); ax.set_ylabel("c_p,i (kJ kg⁻¹ K⁻¹)")
    ax.set_title("c_p,i (dashed: :comsol_ratio)")
    ax.legend(ncol=3, frameon=True, loc="center right")
    ax = axs[0, 1]
    for k, s in enumerate(SPECIES):
        ax.plot(dm["T_K"], dm[f"Dm_{s}_fuel_m2s"] * 1e4, color=TAB[k], lw=1.2, label=SPLAB[s])
        ax.plot(dm["T_K"], dm[f"Dm_{s}_coflow_m2s"] * 1e4, color=TAB[k], lw=0.9, ls="--")
    ax.set_yscale("log"); ax.set_xlabel("T (K)"); ax.set_ylabel("mixture-averaged D_i (cm² s⁻¹), 1 atm")
    ax.set_title("D_i in fuel (dashed: coflow)")
    ax.legend(ncol=3, frameon=True, loc="lower right")
    ax = axs[1, 0]
    ax.plot(kc["Pe_t"], kc["PrT_kays_crawford"], color="#003DA5", lw=1.4, label="Pr_T (Pr_T∞ = 0.85)")
    ax.plot(kc["Pe_t"], kc["ScT_kays_crawford"], color="#FA4616", lw=1.0, ls="--", label="Sc_T (Sc_T∞ = 0.85)")
    ax.axhline(2 * P["PrT_inf"], color="#6B7280", lw=0.6, ls=":"); ax.axhline(P["PrT_inf"], color="#6B7280", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("Pe_t = (μ_T/μ) Pr  or  (μ_T/μ) Sc_i"); ax.set_ylabel("Pr_T, Sc_T")
    ax.set_title("Kays–Crawford (C = 0.3): 2X∞ → X∞"); ax.legend(frameon=True, loc="upper right")
    ax = axs[1, 1]
    for k, s in enumerate(SPECIES):
        ax.plot(sc["muT_over_mu"], sc[f"ScT_{s}_fuel"], color=TAB[k], lw=1.2, label=SPLAB[s])
        ax.plot(sc["muT_over_mu"], sc[f"ScT_{s}_coflow"], color=TAB[k], lw=0.9, ls="--")
    ax.set_xscale("log"); ax.set_xlabel("μ_T/μ"); ax.set_ylabel("Sc_T,i")
    ax.set_title("Sc_T,i at T₀ (dashed: coflow)"); ax.legend(ncol=3, frameon=True, loc="upper right")
    fig.text(0.5, 0.0, "μ = 10⁻⁵ Pa s, λ = 0.1 W m⁻¹ K⁻¹ (the reference's constants); Fuller diffusion volumes and the Kays–Crawford "
             "constants: primary sources not yet opened. Source: exports/props_*.csv.", ha="center", fontsize=6.5,
             style="italic", color="#37474F")
    save(fig, "P16_properties", outdir)


def p17_bs(run, P, outdir):
    ex = os.path.join(run, "exports")
    fig, axs = grid(1, 3, (7.2, 2.6), gridspec_kw={"wspace": 0.38})
    meta = {}
    for tag in ("ref", "air"):
        with open(os.path.join(ex, f"bs_{tag}.meta")) as f:
            meta[tag] = {ln.split("=")[0].strip(): float(ln.split("=")[1]) for ln in f if "=" in ln}
    for k, (tag, ttl) in enumerate((("ref", "Y_i^BS, coflow Y_O₂ = 0.21"), ("air", "Y_i^BS, air Y_O₂ = 0.233"))):
        b = read(os.path.join(ex, f"bs_{tag}.csv"))
        ax = axs[0, k]
        for j, s in enumerate(SPECIES):
            ax.plot(b["Z"], b[f"Y_{s}"], color=TAB[j], lw=1.2, label=SPLAB[s])
        ax.axvline(meta[tag]["Z_st"], color="#6B7280", lw=0.7, ls=":")
        ax.text(meta[tag]["Z_st"] + 0.02, 0.92, f"Z_st = {meta[tag]['Z_st']:.5f}", fontsize=6.5, color="#37474F")
        ax.set_xlabel("Z (Bilger)"); ax.set_ylabel("Y_i"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(ttl, fontsize=7)
        if k == 0:
            ax.legend(ncol=2, frameon=True, loc="center right")
    ax = axs[0, 2]
    for tag, col, ls in (("ref", "#003DA5", "-"), ("air", "#FA4616", "--")):
        b = read(os.path.join(ex, f"bs_{tag}.csv"))
        ax.plot(b["Z"], b["T_K"], color=col, lw=1.3, ls=ls,
                label=f"{'reference' if tag == 'ref' else 'air'}: T_ad = {meta[tag]['T_ad']:.1f} K")
        ax.plot([meta[tag]["Z_st"]], [meta[tag]["T_ad"]], marker="o", mfc="white", mec=col, ms=4)
    ax.set_xlabel("Z (Bilger)"); ax.set_ylabel("T^BS (K)"); ax.set_xlim(0, 1); ax.set_ylim(250, 2800)
    ax.set_title("T^BS(Z), mixing at T₀ = 292 K", fontsize=7); ax.legend(frameon=True, loc="upper right")
    fig.text(0.5, -0.06, "Complete, infinitely fast chemistry (initial states and bounds only, guide §4.6); NASA thermodynamics. "
             "Source: exports/bs_*.csv.", ha="center", fontsize=6.5, style="italic", color="#37474F")
    save(fig, "P17_burke_schumann", outdir)


def p18_data(run, P, outdir):
    rb = os.path.join(run, "exports", "flameA_readback")
    D = P["D"]
    fig, axs = grid(2, 2, (6.5, 6.0), gridspec_kw={"hspace": 0.4, "wspace": 0.42})
    cl = read(os.path.join(rb, "favre_centerline.csv"))
    ax = axs[0, 0]
    ax.plot(cl["z_exp_m"] / D, cl["T(K)"], ls="none", marker="s", mfc="white", mec="black", ms=4, label="Favre T")
    ax.set_xlabel("z_exp/D"); ax.set_ylabel("T (K), Favre mean")
    ax2 = ax.twinx(); ax2.tick_params(direction="in", labelsize=7)
    ax2.plot(cl["z_exp_m"] / D, cl["Z_bilger"], ls="none", marker="o", mfc="white", mec="#003DA5", ms=4, label="Favre Z")
    ax2.axhline(P["TNF_Zst"], color="#003DA5", lw=0.6, ls=":")
    ax2.set_ylabel("Z (Bilger, Fblgr)", color="#003DA5")
    ax.set_title("Centerline (Raman/Rayleigh/LIF)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, loc="upper right")
    stations = [20, 30, 40, 50, 60]
    norm = Normalize(vmin=0, vmax=60)
    for key, ax, ttl in (("T(K)", axs[0, 1], "Radial Favre T"), ("Z_bilger", axs[1, 0], "Radial Favre Z")):
        for st in stations:
            d = read(os.path.join(rb, f"favre_radial_d{st}.csv"))
            r = d["r_signed_m"] / D
            col = RAMP(norm(st))
            pos = r >= 0
            ax.plot(np.abs(r[pos]), d[key][pos], ls="-", lw=0.5, color=col, marker="o", mfc="white", mec=col, ms=3)
            ax.plot(np.abs(r[~pos]), d[key][~pos], ls="none", marker="^", mfc="white", mec=col, ms=3)
        ax.set_xlabel("|r|/D (circles r > 0, triangles r < 0)"); ax.set_ylabel(key.replace("Z_bilger", "Z (Bilger)").replace("T(K)", "T (K)"))
        ax.set_title(ttl)
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=RAMP), ax=ax, pad=0.02); cb.set_label("z_exp/D", fontsize=7)
        cb.ax.tick_params(labelsize=6)
    ax = axs[1, 1]
    for st in (0, 10, 20, 30, 40, 50, 60):
        d = read(os.path.join(rb, f"ldv_d{st:02d}.csv"))
        r = d["r_signed_m"] / D
        col = RAMP(norm(st))
        pos = r >= 0
        ax.plot(np.abs(r[pos]), d["uz"][pos], ls="-", lw=0.5, color=col, marker="o", mfc="white", mec=col, ms=2.5)
        ax.plot(np.abs(r[~pos]), d["uz"][~pos], ls="none", marker="^", mfc="white", mec=col, ms=2.5)
    ax.set_xlabel("|r|/D (circles r > 0, triangles r < 0)"); ax.set_ylabel("u_z (m s⁻¹), Reynolds mean (LDV)")
    ax.set_title("Radial LDV axial velocity")
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=RAMP), ax=ax, pad=0.02); cb.set_label("z_exp/D", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.text(0.5, 0.0, "TNF Sandia/ETH CO/H₂/N₂ flame A (SANDchnDoc11; archives SANDchnAY, SANDchnAV). Scalars are Favre means, "
             "velocities Reynolds means. Source: exports/flameA_readback/*.csv.", ha="center", fontsize=6.5, style="italic",
             color="#37474F")
    save(fig, "P18_flameA", outdir)


def main(run):
    P = params()
    outdir = os.path.join(ROOT, "docs", "stage0", "figures")
    os.makedirs(outdir, exist_ok=True)
    amax = p2_mesh(run, P, outdir)
    p16_properties(run, P, outdir)
    p17_bs(run, P, outdir)
    p18_data(run, P, outdir)
    print("figures written to", outdir, f"(M0 max aspect ratio {amax:.0f})")


if __name__ == "__main__":
    main(sys.argv[1])
