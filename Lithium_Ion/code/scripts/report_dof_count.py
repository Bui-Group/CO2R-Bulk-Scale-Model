#!/usr/bin/env python3
"""Count the reference model's degrees of freedom on the decoded mesh, per dependent variable.

Inputs (read-only): the mesh in 3D_prismatic_cell_compact.mph (mesh1.mphbin, decoded with
scripts/decode_mesh_geometry.py) and the shape-function selections printed in the COMSOL model report
(docs/comsol_report/Jelly Roll.html, "Shape functions" tables). Every field is linear Lagrange, so its
DOFs are the mesh vertices of the domains in its selection.

Check: the Current Distribution Initialization step solves phil2, phis2 and the two cycling globals
(I_cell, phis0); their sum must equal the 883,557 DOFs of the stationary solver log. The script stops
if it does not.

Estimate (derived, not printed by COMSOL: the stored transient log is truncated): the time-dependent
system adds cl2, T, and the particle concentrations on 11 extra-dimension nodes (10 linear elements)
per electrode vertex.

Usage:
    python3 scripts/report_dof_count.py
Writes data/comsol_dof_count.csv. Needs numpy.
"""
import csv
import os
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import decode_mesh_geometry as dm  # noqa: E402
from extract_comsol_report import Report  # noqa: E402

MPH = os.path.join(ROOT, "3D_prismatic_cell_compact.mph")
HTML = os.path.join(ROOT, "docs", "comsol_report", "Jelly Roll.html")
LOG_CDI_DOFS = 883557
N_PARTICLE_NODES = 11


def expand(s):
    out = set()
    for a, b in re.findall(r"(\d+)(?:–(\d+))?", s):
        a = int(a)
        out.update(range(a, (int(b) if b else a) + 1))
    return out


def selections():
    p = Report()
    with open(HTML, encoding="utf-8") as f:
        p.feed(f.read())
    sel = {}
    for b in p.blocks:
        if b["kind"] != "table":
            continue
        for r in b["rows"]:
            t = [c["text"] for c in r]
            # Name | Shape function | Unit | Description | Shape frame | Selection
            if len(t) == 6 and t[1].startswith("Lagrange") and t[5].startswith("Domains"):
                if t[0] == "T" and t[4] != "Spatial":
                    continue
                # drop the "; Extra dimension ...: {Domain 1}" suffix of the particle fields
                sel.setdefault(t[0], set()).update(expand(t[5][len("Domains"):].split(";")[0]))
    return sel


def main():
    sel = selections()
    with zipfile.ZipFile(MPH) as zf:
        b = zf.read("mesh1.mphbin")
    P = dm.read_vertices(b)
    blocks = {name: dm.element_block(b, name, dm.NDOM) for name in ("hex", "tet", "prism", "pyr")}

    def nodes_of(domains):
        parts = [nodes[np.isin(g, list(domains))].ravel() for nodes, g in blocks.values()]
        return int(np.unique(np.concatenate(parts)).size)

    n = {k: nodes_of(v) for k, v in sel.items()}
    ndom = {k: len(v) for k, v in sel.items()}
    cdi = n["phil2"] + n["phis2"] + 2
    if cdi != LOG_CDI_DOFS:
        raise SystemExit(f"CDI DOFs {cdi} != {LOG_CDI_DOFS} (solver log): selections or mesh decoding wrong")
    part = N_PARTICLE_NODES * (n["liion2.cs_pce1"] + n["liion2.cs_pce2"])
    transient = cdi + n["cl2"] + n["T"] + part
    out = os.path.join(ROOT, "data", "comsol_dof_count.csv")
    with open(out, "w", newline="") as f:
        f.write("# Degrees of freedom of the reference model, counted on the decoded mesh (scripts/report_dof_count.py)\n")
        f.write("# linear Lagrange: DOFs = vertices of the field's domains; particles: 11 nodes per electrode vertex\n")
        f.write(f"# check: phil2 + phis2 + 2 globals = {cdi} = stationary (CDI) solver log 883557\n")
        f.write("# the transient total is DERIVED (the stored transient log is truncated and does not print it)\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["field", "domains", "vertices", "dofs"])
        for k in ("phil2", "phis2", "cl2", "T", "liion2.cs_pce1", "liion2.cs_pce2"):
            dofs = n[k] * (N_PARTICLE_NODES if k.startswith("liion2.cs") else 1)
            w.writerow([k, ndom[k], n[k], dofs])
        w.writerow(["cycling globals solved in CDI (Icell, phis0)", "", "", 2])
        w.writerow(["CDI step total (check)", "", "", cdi])
        w.writerow(["time-dependent total (derived estimate)", "", "", transient])
    print(f"CDI {cdi} (log {LOG_CDI_DOFS}); transient estimate {transient}; "
          + ", ".join(f"{k} {n[k]} vertices" for k in sorted(n)))


if __name__ == "__main__":
    main()
