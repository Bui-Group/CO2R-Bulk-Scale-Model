"""
Stage 3 input: the reference's own 2D mesh of one roll, the top layer of its decoded mesh (z = 193.5 mm), exported
for the 2D model (read-only on the .mph):

    python3 scripts/stage3_export_xsec.py      # writes data/xsec/roll1_nodes.csv, roll1_cells.csv, roll1_tabs.csv

Roll 1 is the roll at global Y < 13.25 mm (work-plane y > 0). Coordinates are global (m). Every cell is the top face of
a swept roll element (hexahedra give quadrilaterals, prisms triangles), with its domain and role; nodes are numbered
1..nn. Quadrilateral nodes are stored counter-clockwise. The tab footprints are the (x, y) boxes of the tab domains
(pos_tab, neg_tab) that stand on this roll: their foil nodes are the 2D terminals.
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
Y_SPLIT = 0.01325                     # the work-plane origin: roll 1 lies below it in global Y


def main():
    role, box = {}, {}
    with open(os.path.join(ROOT, "data", "geometry_domains.csv")) as f:
        for r in csv.DictReader(l for l in f if not l.startswith("#")):
            d = int(r["domain"]); role[d] = r["role"]
            box[d] = tuple(float(r[k]) for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"))
    with zipfile.ZipFile(MPH) as zf:
        b = zf.read("mesh1.mphbin")
    P = dm.read_vertices(b)
    cells = []
    for name, want in (("hex", 4), ("prism", 3)):
        nodes, g = dm.element_block(b, name, dm.NDOM)
        keep = np.array([role.get(int(d)) in ROLL for d in g])
        nodes, g = nodes[keep], g[keep]
        top = np.abs(P[nodes][:, :, 2] - Z_TOP) < 1e-7
        sel = top.sum(1) == want
        for nd, tp, d in zip(nodes[sel], top[sel], g[sel]):
            q = nd[tp]
            xy = P[q][:, :2]
            if xy[:, 1].mean() >= Y_SPLIT:
                continue
            c = xy.mean(0)
            q = q[np.argsort(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]))]       # counter-clockwise
            cells.append((q, int(d)))
    used = np.unique(np.concatenate([c[0] for c in cells]))
    remap = {int(u): i + 1 for i, u in enumerate(used)}
    out = os.path.join(ROOT, "data", "xsec"); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "roll1_nodes.csv"), "w", newline="\n") as f:
        f.write("# Nodes of the reference's top-layer mesh of roll 1 (z = 193.5 mm), global coordinates (m); scripts/stage3_export_xsec.py\n")
        f.write("node,x,y\n")
        for u in used:
            f.write(f"{remap[int(u)]},{P[u, 0]:.12e},{P[u, 1]:.12e}\n")
    with open(os.path.join(out, "roll1_cells.csv"), "w", newline="\n") as f:
        f.write("# Cells (top faces of the roll elements): domain, role, nodes counter-clockwise (n4 = 0 for triangles)\n")
        f.write("cell,domain,role,n1,n2,n3,n4\n")
        for k, (q, d) in enumerate(cells):
            ids = [remap[int(v)] for v in q] + ([0] if len(q) == 3 else [])
            f.write(f"{k + 1},{d},{role[d]},{ids[0]},{ids[1]},{ids[2]},{ids[3]}\n")
    tabs = [(d, role[d], box[d]) for d in sorted(box) if role[d] in ("pos_tab", "neg_tab") and box[d][3] <= Y_SPLIT + 1e-9]
    with open(os.path.join(out, "roll1_tabs.csv"), "w", newline="\n") as f:
        f.write("# Tab domains standing on roll 1: their (x, y) boxes are the terminal footprints of the 2D model\n")
        f.write("domain,role,xmin,xmax,ymin,ymax\n")
        for d, r, bx in tabs:
            f.write(f"{d},{r},{bx[0]:.12e},{bx[1]:.12e},{bx[2]:.12e},{bx[3]:.12e}\n")
    nq = sum(1 for c in cells if len(c[0]) == 4)
    print(f"roll 1: {len(used)} nodes, {len(cells)} cells ({nq} quadrilaterals, {len(cells) - nq} triangles), {len(tabs)} tabs")


if __name__ == "__main__":
    main()
