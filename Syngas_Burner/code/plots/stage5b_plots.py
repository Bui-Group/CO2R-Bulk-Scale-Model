"""Stage-5b figure: the centreline T and Z against z/D for the model of record (Stage 4), A (the experiment's inputs) and B (A with
Sc_T = Pr_T = 0.7, a sensitivity), each on M0×2 where it converged (else M0, labelled), against flame A (Favre; the systematic
uncertainty of SANDchnDoc11 Table 3 as bars, none stated for Z) and the reference's original state (COMSOL, converged). Model
lines in the lab ramp (viridis 0.05–0.75); data as open black squares. Writes docs/stage5b/figures/V6_centreline_variants.{svg,png}.

    python3 plots/stage5b_plots.py record=<run dir> A=<run dir> B=<run dir> [A2x=<run dir>] [B2x=<run dir>]
"""
import os
import sys

import matplotlib as mpl
mpl.use("Agg")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, grid, save, LAB_RAMP  # noqa: E402
from stage2_plots import rows  # noqa: E402
from stage5_tables import Ours, Refs, uncertainty, D, P, DATA  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "stage5b", "figures")


def pick(runs, fine, coarse, case):
    """The M0×2 state of a case if its run converged, else the M0 one: (exports dir, mesh)."""
    for rk, mesh in ((fine, "M0x2"), (coarse, "M0")):
        d = runs.get(rk)
        if not d:
            continue
        cs = {r["mesh"] + "/" + r["case"]: r for r in rows(os.path.join(d, "exports", "cases.csv"))}
        if cs.get(f"{mesh}/{case}", {}).get("status") == "converged":
            return os.path.join(d, "exports"), mesh
    return None, None


def main(args):
    runs = dict(a.split("=", 1) for a in args)
    os.makedirs(OUT, exist_ok=True)
    band = uncertainty()
    dq = {list(r.values())[0]: float(r["value"]) for r in rows(os.path.join(ROOT, "data", "derived_quantities.csv"))}
    lines = [("model of record (Stage 4)", "record", "record", "default", LAB_RAMP(0.0), "-", 1.6),
             ("A, the experiment's inputs (R1 + R3)", "A2x", "A", "exp-inputs", LAB_RAMP(0.5), "-", 1.4),
             ("B, A + Sc_T = Pr_T = 0.7 (sensitivity)", "B2x", "B", "exp-inputs-sct07", LAB_RAMP(1.0), "--", 1.4)]
    fc = read(os.path.join(DATA, "favre_centerline.csv"))
    x, ref = Refs().line("original", "axis.txt")
    fig, axs = grid(1, 2, (7.4, 3.2), gridspec_kw={"wspace": 0.32})
    for ax, q, dqk, lab in ((axs[0, 0], "T", "T(K)", "centreline T (K)"), (axs[0, 1], "Z", "Z_bilger", "centreline Z (Bilger)")):
        for name, fine, coarse, case, col, ls, lw in lines:
            ex, mesh = pick(runs, fine, coarse, case)
            if ex is None:
                continue
            a = read(os.path.join(ex, f"axis_{mesh}_{case}.csv"))
            ax.plot(a["z_exp_m"] / D, a[q], color=col, ls=ls, lw=lw, label=f"{name}, {mesh.replace('x2', '×2')}")
        ax.plot(x / D, ref[q], color="#6D707C", ls="-.", lw=0.9, label="COMSOL, original geometry (converged)")
        unc, _ = band(q)
        ax.errorbar(fc["z_over_D"], fc[dqk], yerr=None if unc is None else unc * np.abs(fc[dqk]), fmt="s", mfc="none", mec="k",
                    ecolor="k", ms=3.4, elinewidth=0.6, capsize=1.5, lw=0, label="flame A (Favre)")
        ax.set_xlim(0, 110); ax.set_xlabel("z_exp/D"); ax.set_ylabel(lab)
    axs[0, 0].set_ylim(250, 2450)
    for zst, txt, col in ((P["TNF_Zst"], "Z_st 0.295 (flame A)", "k"), (dq["Z_st_air"], None, LAB_RAMP(0.5)),
                          (dq["Z_st_ref"], f"Z_st {dq['Z_st_ref']:.3f} (reference coflow)", LAB_RAMP(0.0))):
        axs[0, 1].axhline(zst, color=col, lw=0.5, ls=(0, (2, 2)))
        if txt:
            axs[0, 1].text(2, zst + (0.012 if zst > 0.28 else -0.035), txt, ha="left", fontsize=5.5, color=col)
    axs[0, 1].text(2, dq["Z_st_air"] + 0.04, f"Z_st {dq['Z_st_air']:.3f} (air coflow, A and B)", ha="left", fontsize=5.5, color=LAB_RAMP(0.5))
    h, l = axs[0, 0].get_legend_handles_labels()
    axs[0, 0].legend(h, l, frameon=True, fontsize=5, loc="lower right")
    save(fig, "V6_centreline_variants", OUT)
    print(f"figure written to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
