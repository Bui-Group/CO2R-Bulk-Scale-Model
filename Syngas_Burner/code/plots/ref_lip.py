"""The lip-window metrics of a COMSOL reference field export (comsol_reference/exports/<variant>/field_nodes.txt), read for the
verification comparisons only: u_min,lip (smallest axial velocity over R ≤ r ≤ R + t_w, L_p < z ≤ L_p + 2 D, at the nodes), the
recirculation length L_rec along the column through u_min (the first upward zero of w, linear interpolation on the Delaunay
triangulation of the de-duplicated nodes) and the bubble height h_rec (the highest z above the lip top with w < 0 over the lip
columns, same interpolation). The interpolation is ours, not COMSOL's (its shape functions are second order).

    python3 plots/ref_lip.py [variant …]
"""
import os
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import params  # noqa: E402
from stage2_plots import comsol, REF  # noqa: E402


def bubble_text(P=None):
    """The lip comparison of F3-6 (corrected at the Stage-3 gate): the reference's bubble height only, with its stalled-state
    budget term; its nodal u_min,lip is a corner oscillation of the normal velocity at the lip-top nodes, not a flow value."""
    P = P or params()
    out = []
    for var, lab, eps in (("simplified_cold_refine2_unconverged", "cold refine2, stalled at ≈ 7×10⁻³", 7e-3),
                          ("simplified_unconverged", "burning, stalled at ≈ 2×10⁻³", 2e-3)):
        h = ref_lip(var, P)["h_rec"]
        out.append(f"reference ({lab}): bubble height {1e3 * h:.3f} mm ± {1e3 * eps * h:.3f} mm (E_refiter)")
    return out


def ref_lip(var, P=None, z0=0.0):
    """z0: the lowest height above the lip top admitted for u_min (0: every node, the wall nodes included; with wall
    functions COMSOL's wall nodes carry the slip velocity, so z0 = our first cell-centre height compares like with like)."""
    P = P or params()
    D, R, tw, Lp = P["D"], P["D"] / 2, P["Pth"], P["Lpipe"]
    d = comsol(os.path.join(REF, var, "field_nodes.txt"))
    sel = (d["r"] >= R - 0.5 * D) & (d["r"] <= R + tw + 0.5 * D) & (d["z"] >= Lp - 0.2 * D) & (d["z"] <= Lp + 2.2 * D)
    pts, idx = np.unique(np.column_stack([d["r"][sel], d["z"][sel]]), axis=0, return_index=True)
    w = d["w"][sel][idx]
    r, z = pts[:, 0], pts[:, 1]
    win = (r >= R) & (r <= R + tw) & (z > Lp + z0) & (z <= Lp + 2 * D)
    k = np.argmin(np.where(win, w, np.inf))
    f = LinearNDInterpolator(pts, w)
    zz = np.linspace(z[k], Lp + 2 * D, 6000); wz = f(np.full_like(zz, r[k]), zz)
    i = np.where((wz[:-1] < 0) & (wz[1:] >= 0))[0]
    Lrec = zz[i[0]] + (0 - wz[i[0]]) * (zz[i[0] + 1] - zz[i[0]]) / (wz[i[0] + 1] - wz[i[0]]) - Lp if len(i) else np.nan
    RG, ZG = np.meshgrid(np.linspace(R, R + tw, 300), np.linspace(Lp + 1e-7, Lp + 2 * D, 6000))
    WG = f(RG, ZG)
    neg = np.nan_to_num(WG, nan=1.0) < 0
    h = ZG[neg].max() - Lp if neg.any() else np.nan
    return dict(u_min=w[k], r_umin=r[k], z_umin=z[k] - Lp, L_rec=Lrec, h_rec=h)


if __name__ == "__main__":
    P = params()
    z1 = 3.0e-5                                      # just below M0's first cell centre above the lip top (z − L_p = 0.0302 mm)
    for var in (sys.argv[1:] or ["simplified_unconverged", "simplified_cold_refine2_unconverged"]):
      for z0 in (0.0, z1):
        m = ref_lip(var, P, z0)
        print(f"{var} (z − L_p ≥ {1e3 * z0:.3f} mm): u_min,lip {m['u_min']:.3f} m/s at r/D {m['r_umin'] / P['D']:.3f}, z − L_p {1e3 * m['z_umin']:.3f} mm; "
              f"L_rec {1e3 * m['L_rec']:.3f} mm; bubble height {1e3 * m['h_rec']:.3f} mm")
