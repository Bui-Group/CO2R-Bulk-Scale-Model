"""
Stage 2 geometry data for the lumped energy balance, from the reference's decoded mesh (read-only):

    python3 scripts/stage2_thermal_data.py          # writes data/thermal_lumped.csv, data/convective_boundaries.csv

* the volume of every domain role of the cell (sum of the straight-sided element volumes, data/geometry_domains.csv;
  the reference integrates on these elements: its 3D geometry compiles with linear shape functions, guide A25);
* the area of the boundaries that carry the convective heat flux (Heat Flux 1, selection Explicit 12: the exterior
  boundaries of domains 1-2, 1606-1607, 1612-1613, 1617, 1653-1654, 1659; model report 2.5.10). Its "Applicable pair
  region" is "fallback and nonpair regions", so the flux is off where a boundary of the identity pair ap1 is in contact.
  Two listed boundaries belong to the pair, 7 (source) and 6472 (destination); they coincide (same plane, same area),
  so both are in contact everywhere and carry no flux.

Boundary elements (quadrilaterals and triangles) are decoded like the volume elements (scripts/decode_mesh_geometry.py);
their geometric-entity indices are 0-based (index + 1 = the boundary number of the report: checked on the terminal
faces 6527 and 6786, the tops of the two poles at z = 205 mm).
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

MPH = os.path.join(ROOT, "3D_prismatic_cell_compact.mph")


def boundary_elements(b):
    """(nodes, 0-based boundary index) for quads and triangles: the index block follows the node matrix and the
    per-element parameter values, prefixed by the element count."""
    out = {}
    for name in ("quad", "tri"):
        start, npe, ne = dm.find_type(b, name)
        nodes = np.stack([np.frombuffer(b, dtype="<i4", count=ne, offset=start + k * (4 * ne + 4)) for k in range(npe)], axis=1)
        o = start + npe * (4 * ne + 4)
        for p in range(o, o + 8 * 12 * ne + 4096, 4):
            if dm.i32(b, p) == ne:
                g = np.frombuffer(b, dtype="<i4", count=ne, offset=p + 4)
                if g.min() >= 0 and g.max() < 6812:
                    out[name] = (nodes, g.copy())
                    break
        if name not in out:
            raise SystemExit(f"boundary indices of {name} not found")
    return out


def tri_area(a, b, c):
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=-1)


def boundary_areas(P, el):
    """Area per 1-based boundary number. Quads: nodes in lexicographic order (0 00, 1 10, 2 01, 3 11)."""
    A = {}
    qn, qg = el["quad"]
    p = P[qn]
    aq = tri_area(p[:, 0], p[:, 1], p[:, 3]) + tri_area(p[:, 0], p[:, 3], p[:, 2])
    tn, tg = el["tri"]
    p = P[tn]
    at = tri_area(p[:, 0], p[:, 1], p[:, 2])
    for g, a in ((qg, aq), (tg, at)):
        s = np.bincount(g, weights=a, minlength=6812)
        for k in np.nonzero(s)[0]:
            A[int(k) + 1] = A.get(int(k) + 1, 0.0) + float(s[k])
    return A


def ranges(text):
    out = []
    for part in text.split(","):
        part = part.strip()
        if "–" in part:
            a, b = part.split("–")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    with zipfile.ZipFile(MPH) as zf:
        b = zf.read("mesh1.mphbin")
        x = zf.read("dmodel.xml").decode("utf-8", "replace")
    P = dm.read_vertices(b)
    el = boundary_elements(b)
    A = boundary_areas(P, el)
    # self-checks: the two terminal faces are the pole tops
    for bnum in (6527, 6786):
        e = bnum - 1
        tn, tg = el["tri"]
        z = P[tn[tg == e]][:, :, 2]
        if not np.allclose(z, 0.205):
            raise SystemExit(f"boundary {bnum} is not a pole top: indexing assumption broken")
    # Heat Flux 1 boundaries, as the report lists them (Explicit 12, output exterior)
    outline = open(os.path.join(ROOT, "docs", "comsol_report", "extracted", "report_outline.md"), encoding="utf-8").read()
    m = re.search(r"Output \[EXTERIOR\]: Domains [^;]*; Dimension 2: Boundaries ([0-9–, ]+)", outline)
    hf = ranges(m.group(1))
    # the identity pair ap1 (dmodel.xml): which listed boundaries belong to it
    i = x.find('tag="ap1"'); j = x.find("</Pair>", i); seg = x[i:j]
    src = [int(t) for t in re.search(r'<source.*?entities="([^"]*)"', seg, re.S).group(1).split(",")][2:]
    dst = [int(t) for t in re.search(r'<destination.*?entities="([^"]*)"', seg, re.S).group(1).split(",")][2:]
    paired = sorted(set(hf) & (set(src) | set(dst)))
    if paired != [7, 6472] or abs(A[7] - A[6472]) > 1e-9 * A[7]:
        raise SystemExit(f"pair boundaries in the convective selection changed: {paired}")
    in_contact = set(paired)                     # coincident: in contact over their whole area (checked above)
    rows = []
    for bnum in hf:
        rows.append((bnum, A[bnum], "pair ap1, in contact: no flux" if bnum in in_contact else "convective"))
    A_ext = sum(a for bn, a, s in rows if s == "convective")
    with open(os.path.join(ROOT, "data", "convective_boundaries.csv"), "w", newline="\n") as f:
        f.write("# Boundaries of Heat Flux 1 (convective, h = 5 W/(m2 K), 293.15 K), areas from the decoded mesh\n")
        f.write("# (scripts/stage2_thermal_data.py); boundaries 7 and 6472 are the identity pair ap1, in contact: no flux\n")
        f.write("boundary,area_m2,status\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.9e},{r[2]}\n")
    vol = {}
    with open(os.path.join(ROOT, "data", "geometry_domains.csv")) as f:
        for r in csv.DictReader(l for l in f if not l.startswith("#")):
            vol[r["role"]] = vol.get(r["role"], 0.0) + float(r["volume_m3"])
    with open(os.path.join(ROOT, "data", "thermal_lumped.csv"), "w", newline="\n") as f:
        f.write("# Stage 2 lumped energy balance: volume per domain role (decoded mesh, straight-sided elements) and the\n")
        f.write("# convective area (scripts/stage2_thermal_data.py). Properties per role come from data/parameters.csv.\n")
        f.write("quantity,value,unit\n")
        for k in sorted(vol):
            f.write(f"volume_{k},{vol[k]:.9e},m^3\n")
        f.write(f"area_convective,{A_ext:.9e},m^2\n")
    print(f"A_ext = {A_ext * 1e4:.4f} cm^2 over {sum(1 for r in rows if r[2] == 'convective')} boundaries; "
          f"in contact (no flux): {sorted(in_contact)} ({A[7] * 1e6:.3f} mm^2 each)")
    for k in sorted(vol):
        print(f"  {k:16s} {vol[k] * 1e6:10.4f} cm^3")


if __name__ == "__main__":
    main()
