"""
Stage 0: the reference's roll cross-section read from its decoded mesh, against our reconstruction.

    python3 scripts/stage0_crosssection.py            # writes data/decoded_cross_section.csv
    python3 scripts/stage0_crosssection.py --plot     # also docs/stage0/geometry_overlay.png (needs
                                                       # output_stage0/roll_pieces.csv from scripts/run_stage0.jl)

The top cross-section (z = 193.5 mm) of every roll element of the decoded mesh (scripts/decode_mesh_geometry.py)
is converted to work-plane coordinates (x = 87.5 mm - X, y = 13.25 mm - Y; guide 28.9). Areas are sums of the
straight-sided element faces over their vertices; the reference itself integrates with quadratic geometry shape
functions (solver log: "Geometry shape function: Quadratic Lagrange"), i.e. on the curved arcs. The number of
angular elements per half-annulus is counted here, so that the reconstruction can be compared polygon for polygon.
The .mph is read, never written.
"""
import csv
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import decode_mesh_geometry as dm  # noqa: E402

MPH = os.path.join(ROOT, "3D_prismatic_cell_compact.mph")
ROLL = ("neg", "pos", "sep", "neg_cc_foil", "pos_cc_foil", "roll_core_sep")
Z_TOP = 0.1935
X0, Y0 = 87.5, 13.25            # work-plane origin in global mm (data/geometry.csv)


def roles():
    out = {}
    with open(os.path.join(ROOT, "data", "geometry_domains.csv")) as f:
        for r in csv.DictReader(l for l in f if not l.startswith("#")):
            out[int(r["domain"])] = r["role"]
    return out


def cells():
    role = roles()
    with zipfile.ZipFile(MPH) as zf:
        b = zf.read("mesh1.mphbin")
    P = dm.read_vertices(b)
    polys, rl = [], []
    for name, want in (("hex", 4), ("prism", 3)):
        nodes, g = dm.element_block(b, name, dm.NDOM)
        keep = np.array([role.get(int(d)) in ROLL for d in g])
        nodes, g = nodes[keep], g[keep]
        top = np.abs(P[nodes][:, :, 2] - Z_TOP) < 1e-7
        sel = top.sum(1) == want
        for nd, tp, d in zip(nodes[sel], top[sel], g[sel]):
            xy = P[nd[tp]][:, :2] * 1e3
            c = xy.mean(0)
            xy = xy[np.argsort(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]))]
            polys.append(np.column_stack([X0 - xy[:, 0], Y0 - xy[:, 1]]))       # work plane, mm
            rl.append(role[int(d)])
    return polys, rl


def shoelace(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def main():
    polys, rl = cells()
    A = np.array([shoelace(p) for p in polys])
    cen = np.array([p.mean(0) for p in polys])
    rl = np.array(rl)
    upper = cen[:, 1] > 0                              # roll 1 (y_postion > 0); roll 2 is its mirror
    rows = []
    for r in ROLL:
        a1, a2 = A[upper & (rl == r)].sum(), A[~upper & (rl == r)].sum()
        rows.append((f"area_{r}_roll1", f"{a1 * 1e-6:.9e}", "m^2"))
        rows.append((f"area_{r}_roll2", f"{a2 * 1e-6:.9e}", "m^2"))
    # angular elements per half-annulus: distinct polar angles of the negative-electrode faces of roll 1
    for name, cx, cy, sel in (("left", -75.0, 5.75, cen[:, 0] < -75), ("right", 75.0, 6.008, cen[:, 0] > 75)):
        s = upper & sel & (rl == "neg")
        ang = np.round(np.degrees(np.arctan2(cen[s, 1] - cy, cen[s, 0] - cx)), 1)
        n = len(np.unique(np.round(ang / 2) * 2))          # merge the two rows of each element pair
        rows.append((f"angular_elements_{name}_half_annulus", str(n), "1"))
    out = os.path.join(ROOT, "data", "decoded_cross_section.csv")
    with open(out, "w", newline="\n") as f:
        f.write("# The reference's roll cross-section at z = 193.5 mm, from its decoded mesh (scripts/stage0_crosssection.py)\n")
        f.write("# areas: straight-sided element faces (vertices only); the reference integrates on curved (quadratic) elements\n")
        f.write("quantity,value,unit\n")
        for q in rows:
            f.write(",".join(q) + "\n")
    print("\n".join(",".join(q) for q in rows))
    if "--plot" in sys.argv:
        plot(polys, rl, cen)


def plot(polys, rl, cen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection, LineCollection
    from PIL import Image
    src = os.path.join(ROOT, "output_stage0", "roll_pieces.csv")
    pieces = {}
    with open(src) as f:
        for r in csv.DictReader(f):
            pieces.setdefault(int(r["piece"]), []).append((float(r["x_mm"]), float(r["y_mm"])))
    col = {"neg": "#5b8fd0", "pos": "#d9534f", "sep": "#f2d16b", "neg_cc_foil": "#b87333", "pos_cc_foil": "#9a9a9a",
           "roll_core_sep": "#f7ecc0"}
    up = cen[:, 1] > 0
    views = [("left roll end", (-80.8, -73.5), (0.0, 11.6)), ("right roll end and outer sheet end", (58.0, 80.6), (0.0, 11.6)),
             ("inner sheet end (x = 0, top)", (-1.2, 1.2), (6.9, 8.4)), ("left end, outer layers", (-80.6, -78.6), (4.6, 7.0))]
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15])
    for k, (title, xl, yl) in enumerate(views):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        sel = [i for i in range(len(polys)) if up[i] and xl[0] - 2 < cen[i, 0] < xl[1] + 2 and yl[0] - 1 < cen[i, 1] < yl[1] + 1]
        ax.add_collection(PolyCollection([polys[i] for i in sel], facecolors=[col[rl[i]] for i in sel], edgecolors="none"))
        segs = [np.array(p + [p[0]]) for p in pieces.values()]
        ax.add_collection(LineCollection(segs, colors="k", linewidths=0.35))
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal")
        ax.set_title(f"{title}: decoded reference mesh (fill) vs reconstruction (black outlines)", fontsize=9)
        ax.set_xlabel("work-plane x (mm)"); ax.set_ylabel("work-plane y (mm)")
    ax = fig.add_subplot(gs[2, 0])
    sel = [i for i in range(len(polys)) if up[i]]
    ax.add_collection(PolyCollection([polys[i] for i in sel], facecolors=[col[rl[i]] for i in sel], edgecolors="none"))
    ax.set_xlim(-82, 82); ax.set_ylim(-0.5, 12); ax.set_aspect(4)
    ax.set_title("roll 1, decoded reference mesh (y stretched 4x)", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in col.values()]
    ax.legend(handles, ["negative", "positive", "separator", "Cu foil", "Al foil", "core (separator)"], fontsize=7, ncol=3, loc="upper center")
    ax = fig.add_subplot(gs[2, 1])
    ax.imshow(Image.open(os.path.join(ROOT, "docs", "pptx", "media", "slide04_image12.png")))
    ax.set_axis_off(); ax.set_title("slide 4 of the reference's slide deck: same 8-segment left ends, no outer separator", fontsize=9)
    fig.tight_layout()
    out = os.path.join(ROOT, "docs", "stage0", "geometry_overlay.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
