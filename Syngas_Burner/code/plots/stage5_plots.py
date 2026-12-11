"""Stage-5 paper figures (guide §14.7 task 5, §19.2–19.3): validation against flame A, from the caches. Model curves from the
Stage-4 run of record's exports (M0×2 solid, the band between M0 and M0×2 shaded); the reference's three states beside ours
(comsol_reference/exports/: simplified_unconverged on our geometry, stalled at ≈ 2×10⁻³; original and refine2 on the original
geometry, converged); the data as open black squares with the systematic uncertainty of SANDchnDoc11 Table 3 as bars (the
larger value of a range, as the source plots it; none where the source states none: Y_O2, Z, the LDV means). Scalars are Favre
means on both sides; the LDV velocities are Reynolds means against our Favre means (labelled). Radial profiles: ours and the
references mirrored to negative r, the data at their signed r (the asymmetry is part of the data's uncertainty).

    python3 plots/stage5_plots.py <Stage-4 run of record dir>    (writes docs/stage5/figures/)
"""
import os
import sys

import matplotlib as mpl
mpl.use("Agg")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, grid, save  # noqa: E402
from stage2_plots import MCOL, rows  # noqa: E402
from stage5_tables import Ours, Refs, uncertainty, crossing, D, LP, P, QD, STATIONS, LDV_STATIONS, DATA, DOC  # noqa: E402

REFSTY = [("simplified_unconverged", "COMSOL, our geometry (stalled, ≈ 2×10⁻³)", "--", "#B11F29"),
          ("original", "COMSOL, original geometry (converged)", "-.", "#6D707C"),
          ("refine2", "COMSOL, original geometry, refined (converged)", ":", "#E07B39")]
BAND = "#9BCBEB"
LAB = {"T": "T (K)", "Z": "Z (Bilger)", "u": "u (m s⁻¹)", "Y_CO": "Y_CO", "Y_H2": "Y_H₂", "Y_O2": "Y_O₂", "Y_CO2": "Y_CO₂",
       "Y_H2O": "Y_H₂O", "Y_N2": "Y_N₂"}


def data_bars(ax, x, y, q, band, **kw):
    unc, _ = band(q)
    yerr = None if unc is None else unc * np.abs(y)
    ax.errorbar(x, y, yerr=yerr, fmt="s", mfc="none", mec="k", ecolor="k", ms=3.2, elinewidth=0.6, capsize=1.5, lw=0, **kw)


def centreline(ex, outdir, ours, refs, band):
    fc = read(os.path.join(DATA, "favre_centerline.csv"))
    la = read(os.path.join(DATA, "ldv_axial.csv"))
    qs = ["T", "Z", "u", "Y_CO", "Y_H2", "Y_O2", "Y_CO2", "Y_H2O", "Y_N2"]
    fig, axs = grid(3, 3, (9.6, 8.4), gridspec_kw={"wspace": 0.34, "hspace": 0.36})
    for ax, q in zip(axs.flat, qs):
        a2 = ours._get("axis_M0x2_default.csv"); a0 = ours._get("axis_M0_default.csv")
        z2, z0 = a2["z_exp_m"] / D, a0["z_exp_m"] / D
        y0i = np.interp(z2, z0, a0[q])
        ax.fill_between(z2, np.minimum(a2[q], y0i), np.maximum(a2[q], y0i), color=BAND, lw=0, label="ours, M0 to M0×2")
        ax.plot(z2, a2[q], color=MCOL["M0x2"], lw=1.5, label="ours, M0×2")
        for var, lab, ls, col in REFSTY:
            x, d = refs.line(var, "axis.txt")
            ax.plot(x / D, d[{"T": "T", "Z": "Z", "u": "w"}.get(q, "w" + q[2:])], ls=ls, color=col, lw=0.9, label=lab)
        if q == "u":
            data_bars(ax, la["z"] / D * 1e-3, la["uz"], "u", band, label="flame A, LDV (Reynolds; up to 0.22 D off the axis)")
            ax.set_xlim(-2, 70)
        else:
            data_bars(ax, fc["z_over_D"], fc[QD[q]], q, band, label="flame A (Favre)")
            ax.set_xlim(0, 120)
        if q == "T":
            k = int(np.argmax(fc["T(K)"])); kk = int(np.argmax(np.where(z2 > 0, a2["T"], -1)))
            ax.annotate(f"flame A: {fc['T(K)'][k]:.0f} K at {fc['z_over_D'][k]:.0f} D", (fc["z_over_D"][k], fc["T(K)"][k]), (3, 2230),
                        fontsize=6, arrowprops=dict(arrowstyle="-", lw=0.5, color="k"))
            ax.annotate(f"ours (M0×2): {a2['T'][kk]:.0f} K at {z2[kk]:.1f} D", (z2[kk], a2["T"][kk]), (66, 2280), fontsize=6,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="k"))
            ax.set_ylim(250, 2400)
        if q == "Z":
            zst = float(next(r for r in rows(os.path.join(os.path.dirname(DATA), "derived_quantities.csv")) if list(r.values())[0] == "Z_st_ref")["value"])
            ax.axhline(P["TNF_Zst"], color="k", lw=0.5, ls=(0, (2, 2))); ax.axhline(zst, color=MCOL["M0x2"], lw=0.5, ls=(0, (2, 2)))
            ax.text(2, P["TNF_Zst"] + 0.015, "Z_st 0.295 (flame A)", ha="left", fontsize=5.5)
            ax.text(2, zst - 0.045, f"Z_st {zst:.3f} (ours, reference)", ha="left", fontsize=5.5, color=MCOL["M0x2"])
        ax.set_xlabel("z_exp/D"); ax.set_ylabel("centreline " + LAB[q])
    h, l = axs[0, 0].get_legend_handles_labels()
    axs[1, 0].legend(h, l, frameon=True, fontsize=5, loc="upper right")
    hc, lc = axs[0, 2].get_legend_handles_labels()
    axs[0, 2].legend([hc[-1]], [lc[-1]], frameon=True, fontsize=5, loc="lower left")
    save(fig, "V1_centreline", outdir)


def radial(ex, outdir, ours, refs, band, qs, name, size, leg=(0, 0), legloc="upper left"):
    fig, axs = grid(len(qs), len(STATIONS), size, gridspec_kw={"wspace": 0.38, "hspace": 0.42})
    axs = np.atleast_2d(axs)
    for j, n in enumerate(STATIONS):
        fr = read(os.path.join(DATA, f"favre_radial_d{n}.csv"))
        rmax = 1.15 * np.max(np.abs(fr["r_mm"])) * 1e-3 / D
        for i, q in enumerate(qs):
            ax = axs[i, j]
            a2 = ours._get(f"radial_{n}D_M0x2_default.csv"); a0 = ours._get(f"radial_{n}D_M0_default.csv")
            r2 = a2["r_m"] / D; y0i = np.interp(r2, a0["r_m"] / D, a0[q])
            for sgn in (1, -1):
                ax.fill_between(sgn * r2, np.minimum(a2[q], y0i), np.maximum(a2[q], y0i), color=BAND, lw=0,
                                label="ours, M0 to M0×2" if sgn == 1 else None)
                ax.plot(sgn * r2, a2[q], color=MCOL["M0x2"], lw=1.4, label="ours, M0×2" if sgn == 1 else None)
                for var, lab, ls, col in REFSTY:
                    x, d = refs.line(var, f"radial_{n}D.txt")
                    ax.plot(sgn * x / D, d[{"T": "T", "Z": "Z"}.get(q, "w" + q[2:])], ls=ls, color=col, lw=0.8, label=lab if sgn == 1 else None)
            data_bars(ax, fr["r_over_D"], fr[QD[q]], q, band, label="flame A (Favre)")
            ax.set_xlim(-rmax, rmax)
            if i == len(qs) - 1:
                ax.set_xlabel("r/D")
            if j == 0:
                ax.set_ylabel(LAB[q])
            if i == 0:
                ax.set_title(f"{n} D" + (" (± 5 % two-mesh band)" if n >= 50 else ""), fontsize=7)
    h, l = axs[0, 0].get_legend_handles_labels()
    if leg is None:
        fig.legend(h, l, frameon=True, fontsize=6, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.06))
    else:
        axs[leg].legend(h, l, frameon=True, fontsize=4.5, loc=legloc)
    save(fig, name, outdir)


def ldv(ex, outdir, ours, refs, band):
    fig, axs = grid(2, 4, (11.0, 5.6), gridspec_kw={"wspace": 0.34, "hspace": 0.4})
    for ax, n in zip(axs.flat, LDV_STATIONS):
        lr = read(os.path.join(DATA, f"ldv_d{n:02d}.csv"))
        rmax = 1.1 * np.max(np.abs(lr["x"])) * 1e-3 / D
        rr = np.linspace(0, rmax * D, 200)
        y2 = ours.exit_u("M0x2", rr) if n == 0 else ours.radial(n, "M0x2", "default", "u", rr)
        y0 = ours.exit_u("M0", rr) if n == 0 else ours.radial(n, "M0", "default", "u", rr)
        for sgn in (1, -1):
            ax.fill_between(sgn * rr / D, np.minimum(y2, y0), np.maximum(y2, y0), color=BAND, lw=0, label="ours, M0 to M0×2" if sgn == 1 else None)
            ax.plot(sgn * rr / D, y2, color=MCOL["M0x2"], lw=1.4, label="ours, M0×2 (Favre)" if sgn == 1 else None)
            for var, lab, ls, col in REFSTY:
                x, d = refs.line(var, f"radial_{n}D.txt")
                ax.plot(sgn * x / D, d["w"], ls=ls, color=col, lw=0.8, label=lab if sgn == 1 else None)
        data_bars(ax, lr["x"] * 1e-3 / D, lr["uz"], "u", band, label="flame A, LDV (Reynolds)")
        ax.set_xlim(-rmax, rmax); ax.set_xlabel("r/D"); ax.set_ylabel(f"u at {n} D (m s⁻¹)")
    ax = axs.flat[-1]
    la = read(os.path.join(DATA, "ldv_axial.csv"))
    a2 = ours._get("axis_M0x2_default.csv")
    ax.plot(a2["z_exp_m"] / D, a2["u"], color=MCOL["M0x2"], lw=1.4, label="ours, M0×2, axis")
    for var, lab, ls, col in REFSTY:
        x, d = refs.line(var, "axis.txt"); ax.plot(x / D, d["w"], ls=ls, color=col, lw=0.8)
    data_bars(ax, la["z"] * 1e-3 / D, la["uz"], "u", band, label="LDV traverse (≤ 0.22 D off the axis)")
    ax.set_xlim(-2, 70); ax.set_xlabel("z_exp/D"); ax.set_ylabel("centreline u (m s⁻¹)"); ax.legend(frameon=True, fontsize=5)
    h, l = axs.flat[0].get_legend_handles_labels()
    axs.flat[1].legend(h, l, frameon=True, fontsize=4.5, loc="upper left")
    save(fig, "V4_ldv", outdir)


def flame(outdir):
    pk = rows(os.path.join(DOC, "peaks.csv"))
    fig, axs = grid(1, 3, (9.0, 3.0), gridspec_kw={"wspace": 0.18})
    names = [r["source"].replace("COMSOL, ", "COMSOL ").replace(" (test of hypothesis 2)", " (hypothesis 2)") for r in pk]
    y = np.arange(len(pk))[::-1]
    for ax, key, lab in ((axs[0, 0], "Tc_peak_K", "centreline T peak (K)"), (axs[0, 1], "z_Tc_peak_D", "z of the centreline T peak (D)"),
                         (axs[0, 2], "z_at_Z_0.295_D", "z where the centreline Z = 0.295 (D)")):
        v = np.array([float(r[key]) if r[key] else np.nan for r in pk])
        for yy, vv, r in zip(y, v, pk):
            data = r["source"].startswith("flame A")
            ax.plot(vv, yy, "s" if data else "o", mfc="none" if data else MCOL["M0x2"], mec="k" if data else MCOL["M0x2"], ms=5)
        ax.axvline(v[0], color="k", lw=0.5, ls=(0, (2, 2)))
        ax.set_yticks(y); ax.set_yticklabels(names if ax is axs[0, 0] else [""] * len(y), fontsize=5.5); ax.set_xlabel(lab)
        ax.set_ylim(-0.6, len(pk) - 0.4)
    save(fig, "V5_flame_length", outdir)


def main(run):
    ex = os.path.join(run, "exports"); outdir = os.path.join(DOC, "figures"); os.makedirs(outdir, exist_ok=True)
    ours, refs, band = Ours(ex), Refs(), uncertainty()
    centreline(ex, outdir, ours, refs, band)
    radial(ex, outdir, ours, refs, band, ["T", "Z"], "V2_radial_TZ", (12.5, 5.0), leg=(1, 0), legloc="upper left")
    radial(ex, outdir, ours, refs, band, ["Y_CO", "Y_H2", "Y_CO2"], "V3a_radial_CO_H2_CO2", (12.5, 7.0), leg=None)
    radial(ex, outdir, ours, refs, band, ["Y_H2O", "Y_O2", "Y_N2"], "V3b_radial_H2O_O2_N2", (12.5, 7.0), leg=None)
    ldv(ex, outdir, ours, refs, band)
    flame(outdir)
    print(f"figures written to {outdir}")


if __name__ == "__main__":
    main(sys.argv[1])
